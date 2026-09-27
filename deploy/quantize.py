"""Phase 1, steps 4 and 5: fp16 and int8 versions of the encoder, and their sizes.

    python -m deploy.quantize          (run deploy.export_models first)

WHAT QUANTISATION DOES
----------------------
Every weight in encoder_fp32.onnx is a 32-bit float. Quantisation re-stores
them with fewer bits:

    fp16   16-bit float. Same kind of number, half the precision and a much
           smaller range (largest value 65,504). Half the size.
    int8   8-bit integer plus one float "scale" per tensor, so a weight w is
           stored as round(w / scale) in [-128, 127] or [0, 255]. A quarter the
           size. "Dynamic" int8 means only the WEIGHTS are fixed in advance;
           the activations flowing through the network are quantised on the
           fly, per inference, from their observed range. It needs no
           calibration data, which is why the PRD suggests it.

WHAT IS DELIBERATELY LEFT IN fp32
---------------------------------
Not every part of the graph can tolerate reduced precision, and the parts that
cannot hold almost no weights, so keeping them in fp32 costs nothing in size.

  * The filterbank front-end. The power spectrum is |STFT|^2 over a 400-sample
    window, which for full-scale audio reaches about 400^2 = 160,000. That is
    past fp16's largest value, so in fp16 a loud clip would overflow to
    infinity before the network ever saw it. It then takes a log, where
    relative error matters most. It has one weight matrix (the 201 x 80 mel
    filterbank), about 64 KB.
  * The sentence mean normalisation straight after it.
  * ECAPA's first layer, blocks.0 (Conv, ReLU, BatchNorm). It is the one layer
    that still sees raw dB-scale features (up to about +-63), so its Conv
    outputs reach about 1,800, where fp16 can only step in units of 1. Its
    BatchNorm then subtracts running means of up to 132 and divides by
    standard deviations as small as 4, magnifying that rounding into errors
    of about 0.1 on outputs of about 7, across all 1,024 channels. In fp16
    this one layer alone dropped the embedding cosine to fp32 to 0.96 on
    LibriSpeech chunks (worst 0.85); kept fp32, the rest of the network in
    fp16 gives above 0.9999. It holds 410k weights, under 1 MB extra.
  * The attentive statistics pooling, which computes a weighted variance
    (sum of squares, subtract, square root). Subtracting two close fp16 sums
    loses most of the significant digits.
  * The final L2 normalisation.

In fp16, that is done by listing those nodes in `node_block_list`; the
converter inserts Cast nodes at the boundaries. The converter still turns
every weight tensor (ONNX "initializer") to fp16 even when all the nodes using
it are blocked, which silently rounds the log floor 1e-10 and the L2 epsilon
1e-12 to 0. So initializers used only by kept nodes are first moved into
blocked Constant nodes (`pin_fp32_initializers`). That is not enough on its
own: the converter also wraps every blocked node in a Cast to fp16 after it
and back to fp32 before the next, so values passing between two kept nodes,
the pinned constants included, still went through fp16. A 1-second chunk of
digital silence then gave a NaN embedding. `remove_round_trip_casts` deletes
those pairs after conversion, so the kept regions really are fp32. In int8 only Conv weights are
quantised in the first place, and the one Conv-free matrix multiply (the mel
filterbank) is excluded by name.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np

from src import config

OUT_DIR = config.ROOT / "deploy" / "models"
REF_DIR = config.ROOT / "deploy" / "reference"

FP32 = OUT_DIR / "encoder_fp32.onnx"
FP16 = OUT_DIR / "encoder_fp16.onnx"
INT8 = OUT_DIR / "encoder_int8.onnx"

# The model files in the order the results table lists them.
VARIANTS = {"fp32": FP32, "fp16": FP16, "int8": INT8}

# Module scopes that stay fp32 in the fp16 model; see the module docstring.
FP32_SCOPES = ("compute_features", "embedding_model.asp", "embedding_model.asp_bn")
# The fp16 region starts at ECAPA's second layer; blocks.0 stays fp32.
FIRST_FP16_SCOPE = "embedding_model.blocks.1"


def scopes_of(node) -> list[str]:
    """The PyTorch module path the dynamo exporter recorded for a node."""
    for prop in node.metadata_props:
        if prop.key == "pkg.torch.onnx.name_scopes":
            try:
                return [s for s in ast.literal_eval(prop.value) if s]
            except (ValueError, SyntaxError):
                return []
    return []


def fp32_nodes(model) -> list[str]:
    """Names of the nodes to keep in fp32 in the fp16 model.

    Everything up to and including ECAPA's first layer, blocks.0, is
    front-end (filterbank, the inlined mean normalisation, which carries no
    module scope of its own, and the first TDNN layer), and everything from
    the pooling layer on is statistics and normalisation.
    """
    keep: list[str] = []
    in_front_end = True
    for node in model.graph.node:
        sc = scopes_of(node)
        if in_front_end and any(s.startswith(FIRST_FP16_SCOPE) for s in sc):
            in_front_end = False
        tail = any(s.startswith(FP32_SCOPES[1]) for s in sc) or not any(
            s.startswith("embedding_model") for s in sc)
        if in_front_end or tail:
            keep.append(node.name)

    # A Constant node feeding a kept node must stay fp32 as well, or the
    # converter turns it into fp16 and the kept node is handed the wrong type
    # (ONNX Runtime refuses to load the model). This includes the -inf that the
    # pooling layer's masked_fill uses, which fp16 would clip to -10000.
    kept = set(keep)
    consumed = {i for n in model.graph.node if n.name in kept for i in n.input}
    keep += [n.name for n in model.graph.node
             if n.op_type == "Constant" and n.name not in kept
             and any(o in consumed for o in n.output)]
    return keep


def pin_fp32_initializers(model, block: list[str]) -> list[str]:
    """Move initializers used only by kept nodes into kept Constant nodes.

    Returns the names of the new Constant nodes, to add to the block list.
    Initializers shared with an fp16 node are left for the converter, which
    then casts them where a kept node consumes them.
    """
    import onnx
    from onnx import helper

    kept = set(block)
    users: dict[str, list[str]] = {}
    for node in model.graph.node:
        for name in node.input:
            users.setdefault(name, []).append(node.name)

    pinned = []
    for init in list(model.graph.initializer):
        used_by = users.get(init.name, [])
        if (init.data_type == onnx.TensorProto.FLOAT and used_by
                and all(u in kept for u in used_by)):
            name = f"fp32_const_{init.name}"
            model.graph.node.insert(0, helper.make_node(
                "Constant", [], [init.name], name=name, value=init))
            model.graph.initializer.remove(init)
            pinned.append(name)
    return pinned


def remove_round_trip_casts(model) -> int:
    """Delete every fp32 -> fp16 -> fp32 Cast pair; return how many.

    The converter wraps each blocked node in Casts, back to fp16 after it and
    to fp32 before it, as if its neighbours were always fp16. Where two kept
    nodes are adjacent, the value between them is therefore still squeezed
    through fp16 and back. That undoes the point of keeping them fp32: the
    1e-10 log floor round-trips to exactly 0, and a chunk of digital silence
    (all zeros, e.g. a muted microphone) then gives log(0) and a NaN embedding.
    Here the fp32 consumers are rewired to the original fp32 value and both
    Casts are dropped.
    """
    import onnx

    f16, f32 = onnx.TensorProto.FLOAT16, onnx.TensorProto.FLOAT
    graph_outputs = {o.name for o in model.graph.output}

    def cast_to(node) -> int | None:
        if node.op_type != "Cast":
            return None
        return next(a.i for a in node.attribute if a.name == "to")

    users: dict[str, list] = {}
    for node in model.graph.node:
        for name in node.input:
            users.setdefault(name, []).append(node)

    dead, rename = [], {}
    for node in model.graph.node:
        if cast_to(node) != f16:
            continue
        back = users.get(node.output[0], [])
        if (not back or any(cast_to(u) != f32 for u in back)
                or any(u.output[0] in graph_outputs for u in back)
                or node.output[0] in graph_outputs):
            continue
        for u in back:
            rename[u.output[0]] = node.input[0]
            dead.append(u)
        dead.append(node)

    for node in model.graph.node:
        for i, name in enumerate(node.input):
            if name in rename:
                node.input[i] = rename[name]
    dead_ids = {id(n) for n in dead}
    keep = [n for n in model.graph.node if id(n) not in dead_ids]
    del model.graph.node[:]
    model.graph.node.extend(keep)
    return len(dead) - len(rename)


def make_fp16() -> dict:
    import onnx
    from onnxconverter_common import float16

    model = onnx.load(str(FP32))
    block = fp32_nodes(model)
    n_nodes = len(model.graph.node)
    # Cast and Range build the pooling layer's length mask from integer shapes:
    # they carry no weights, and letting the converter retarget a Cast to fp16
    # hands a float16 tensor to a node that was kept fp32, which ONNX Runtime
    # refuses to load. They are blocked BY NAME, not by putting "Cast" in
    # op_block_list: the converter inserts new Cast nodes into the graph while
    # it walks it, and with "Cast" op-blocked each new Cast gets Casts of its
    # own inserted around it, forever.
    block += [n.name for n in model.graph.node
              if n.op_type in ("Cast", "Range") and n.name not in block]
    pinned = pin_fp32_initializers(model, block)
    block += pinned
    fp16 = float16.convert_float_to_float16(
        model, keep_io_types=True, node_block_list=block,
        # STFT's CPU kernel is float32 only; blocking by type as well as by
        # name is belt and braces.
        op_block_list=list(float16.DEFAULT_OP_BLOCK_LIST) + ["STFT", "Range"],
    )
    round_trips = remove_round_trip_casts(fp16)
    onnx.save_model(fp16, str(FP16))
    onnx.checker.check_model(str(FP16))
    return {"nodes_kept_fp32": len(block) - len(pinned), "nodes_total": n_nodes,
            "initializers_pinned_fp32": len(pinned),
            "fp16_round_trips_removed": round_trips}


def make_int8() -> dict:
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    model = onnx.load(str(FP32), load_external_data=False)
    mel = [n.name for n in model.graph.node
           if n.op_type == "MatMul" and any("compute_fbanks" in s for s in scopes_of(n))]
    quantize_dynamic(
        str(FP32), str(INT8),
        op_types_to_quantize=["Conv"],
        nodes_to_exclude=mel,
        # ONNX Runtime's CPU ConvInteger kernel takes unsigned 8-bit weights.
        weight_type=QuantType.QUInt8,
        per_channel=False,
    )
    q = onnx.load(str(INT8), load_external_data=False)
    n_q = sum(1 for n in q.graph.node if n.op_type == "ConvInteger")
    return {"conv_quantised": n_q, "excluded": mel}


def size_mb(path: Path) -> float:
    return round(path.stat().st_size / 1e6, 2)


def main() -> int:
    if not FP32.exists():
        print(f"{FP32} not found. Run: python -m deploy.export_models")
        return 1

    print("=" * 70)
    print("STEP 4: QUANTISE")
    print("=" * 70)
    info = {"fp16": make_fp16(), "int8": make_int8()}
    print(f"  fp16: {info['fp16']['nodes_kept_fp32']} of "
          f"{info['fp16']['nodes_total']} nodes kept fp32 (front-end, pooling, L2)")
    print(f"  int8: {info['int8']['conv_quantised']} Conv layers -> ConvInteger, "
          f"mel MatMul excluded: {info['int8']['excluded']}")

    print("\n" + "=" * 70)
    print("STEP 5: FILE SIZES")
    print("=" * 70)
    sizes = {k: size_mb(p) for k, p in VARIANTS.items()}
    for k, mb in sizes.items():
        print(f"  encoder_{k}.onnx  {mb:>7.2f} MB   ({mb / sizes['fp32']:.0%} of fp32)")

    # Every candidate must at least load and run in ONNX Runtime before it is
    # worth evaluating: a missing CPU kernel shows up here, not mid-evaluation.
    import onnxruntime as ort
    wav = (np.random.default_rng(0).standard_normal((1, config.CHUNK_SAMPLES))
           * 0.05).astype(np.float32)
    ref = None
    for k, p in VARIANTS.items():
        sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
        out = sess.run(None, {"waveform": wav})[0][0]
        ref = out if ref is None else ref
        print(f"  {k}: loads and runs, cosine to fp32 on noise "
              f"{float(np.dot(ref, out)):.6f}")

    (REF_DIR / "quantize.json").write_text(json.dumps(
        {"sizes_mb": sizes, **info}, indent=2), encoding="utf-8")
    print(f"\nwrote {REF_DIR / 'quantize.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
