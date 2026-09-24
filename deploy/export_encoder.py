"""Phase 1, step 1b: try PRD option A, feature extraction and encoder in one ONNX file.

    python -m deploy.export_encoder

WHAT ONNX IS, BRIEFLY
---------------------
ONNX is a portable file format for a trained neural network. Instead of shipping
Python and PyTorch to the phone, the model is recorded once as a graph of
mathematical operations (convolution, matrix multiply, and so on) plus its
weights, and a small runtime on the device replays that graph. "Exporting" means
running the model once while PyTorch records which operations it performed, then
writing that recording out as a .onnx file.

The catch is that only operations ONNX has a definition for can be recorded.
Anything that is really Python control flow, or a PyTorch op with no ONNX
equivalent, makes the export fail. That is exactly what this script tests for
the mel filterbank stage.

OPTION A vs OPTION B (PRD section 6, Phase 1.1)
-----------------------------------------------
    A.  one ONNX file: raw audio in, 192-d embedding out.
        The Android app only has to hand over 16,000 floats.
    B.  two pieces: the filterbank reimplemented in Java, and an ONNX file that
        takes an 80-bin feature matrix.
        More Java to write, and more ways for Android and Python to silently
        disagree, but it sidesteps any ONNX export limits on the STFT.

TWO EXPORTERS
-------------
PyTorch ships two ONNX exporters and they behave differently here:

    TorchScript (dynamo=False)  the old one, traces the model with torch.jit.
    dynamo      (dynamo=True)   the default since PyTorch 2.9, built on
                                torch.export.

Only the dynamo exporter can express this model, because the filterbank needs a
short-time Fourier transform and the TorchScript exporter has no symbolic rule
for the complex-valued form of it that SpeechBrain uses. Both are tried below so
the finding is on record rather than assumed.

TWO SPEECHBRAIN WORKAROUNDS ARE NEEDED FIRST
--------------------------------------------
Neither is an ONNX limitation. Both are collisions between SpeechBrain's
optional-dependency machinery and PyTorch's exporter. See `prepare_for_export`.
"""

from __future__ import annotations

# Import torch.onnx BEFORE anything pulls in speechbrain. See workaround 1 in
# prepare_for_export() for why the order matters.
import torch
import torch.onnx  # noqa: F401  (imported for its side effects, see above)

import json
import sys
import types
import warnings
from pathlib import Path

import numpy as np

from src import config, encoder  # config first: sets HF_HOME before speechbrain

OUT_DIR = config.ROOT / "deploy" / "models"
REF_DIR = config.ROOT / "deploy" / "reference"
CHUNK_SAMPLES = config.CHUNK_SAMPLES


# ---------------------------------------------------------------------------
# making the export possible at all
# ---------------------------------------------------------------------------

def prepare_for_export() -> list[str]:
    """Defuse SpeechBrain's lazy optional-dependency modules.

    WORKAROUND 1 (handled by the import order at the top of this file)
      `import torch.onnx` registers custom operators, and while doing so
      PyTorch calls inspect.getmodule(), which runs `hasattr(m, "__file__")`
      over everything in sys.modules. SpeechBrain puts placeholder "lazy"
      modules in there for optional extras such as k2. Touching an attribute on
      one makes it try the real import, which raises ImportError rather than
      AttributeError, and hasattr() does not catch ImportError. So importing
      torch.onnx AFTER speechbrain crashes. Importing it first avoids this.

    WORKAROUND 2 (this function)
      The dynamo exporter walks sys.modules again from deeper inside
      torch.export, after speechbrain is loaded, and hits the same problem. The
      fix is to replace every lazy placeholder that cannot import with an empty
      module object. Nothing in this project uses any of them: they are
      integrations for k2, spacy, flair, wordemb and HuggingFace transformers.

    Returns the names that were replaced, so the export report can show them.
    """
    replaced: list[str] = []
    for name, module in list(sys.modules.items()):
        if not name.startswith("speechbrain"):
            continue
        try:
            hasattr(module, "__file__")
        except Exception:                          # noqa: BLE001 - any import error
            sys.modules[name] = types.ModuleType(name)
            replaced.append(name)
    return replaced


# ---------------------------------------------------------------------------
# the wrapper being exported
# ---------------------------------------------------------------------------

class OptionAModel(torch.nn.Module):
    """Raw 1-second waveform in, L2-normalised 192-d embedding out.

    Stages, in the order src/encoder.py runs them:
      1. Fbank              80-bin log mel filterbank  (16000,) -> (101, 80)
      2. sentence mean norm subtract each mel bin's mean over the 101 frames
      3. ECAPA_TDNN         (101, 80) -> (192,)
      4. L2 normalise       so a dot product between two embeddings is their
                            cosine similarity, matching src/encoder.py

    `inline_norm=True` replaces SpeechBrain's InputNormalization module with the
    two-line arithmetic it actually performs for norm_type="sentence" and
    std_norm=False. That module carries running state and branches on its
    arguments, which is the sort of thing an export chokes on, and the
    arithmetic is verified identical by `check_inline_norm` below.
    """

    def __init__(self, mods, inline_norm: bool = True) -> None:
        super().__init__()
        self.compute_features = mods.compute_features
        self.mean_var_norm = mods.mean_var_norm
        self.embedding_model = mods.embedding_model
        self.inline_norm = inline_norm

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        # wav is (batch, 16000)
        lens = torch.ones(wav.shape[0], dtype=wav.dtype, device=wav.device)

        feats = self.compute_features(wav)                 # (batch, 101, 80)
        if self.inline_norm:
            # norm_type="sentence", std_norm=False: subtract the mean over the
            # time axis, per mel bin, per item in the batch. Nothing else.
            feats = feats - feats.mean(dim=1, keepdim=True)
        else:
            feats = self.mean_var_norm(feats, lens)

        emb = self.embedding_model(feats, lens)            # (batch, 1, 192)
        emb = emb.squeeze(1)                               # (batch, 192)
        return emb / emb.norm(dim=1, keepdim=True).clamp(min=1e-12)


# ---------------------------------------------------------------------------
# checks
# ---------------------------------------------------------------------------

def check_inline_norm(mods) -> dict:
    """Prove the inlined mean subtraction equals SpeechBrain's module."""
    rng = np.random.default_rng(1)
    wav = torch.from_numpy(
        (rng.standard_normal((2, CHUNK_SAMPLES)) * 0.05).astype(np.float32)
    )
    lens = torch.ones(2)
    with torch.no_grad():
        feats = mods.compute_features(wav)
        theirs = mods.mean_var_norm(feats, lens)
        mine = feats - feats.mean(dim=1, keepdim=True)
    diff = float((theirs - mine).abs().max())
    return {"max_abs_diff": diff, "identical": diff < 1e-6}


def onnx_stats(path: Path) -> dict:
    """Size, operator census and whether the weights sit in a side-car file."""
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    ops: dict[str, int] = {}
    for node in model.graph.node:
        ops[node.op_type] = ops.get(node.op_type, 0) + 1

    data_file = path.with_suffix(path.suffix + ".data")
    size = path.stat().st_size + (data_file.stat().st_size
                                  if data_file.exists() else 0)
    return {
        "total_mb": round(size / 1e6, 2),
        "graph_file_mb": round(path.stat().st_size / 1e6, 2),
        "external_data_file": data_file.name if data_file.exists() else None,
        "n_ops": len(model.graph.node),
        "has_stft_op": "STFT" in ops,
        "op_census": dict(sorted(ops.items(), key=lambda kv: -kv[1])),
    }


def compare_with_onnx(path: Path, wav: np.ndarray,
                      reference: np.ndarray) -> dict:
    """Run the exported file and compare against PyTorch."""
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    got = sess.run(None, {name: wav})[0]

    cos = [
        float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
        for a, b in zip(reference, got)
    ]
    return {
        "max_abs_diff": float(np.abs(reference - got).max()),
        "min_cosine": min(cos),
        # The PRD's Phase 1 acceptance bar for ONNX against PyTorch.
        "passes_0_999": min(cos) > 0.999,
    }


# ---------------------------------------------------------------------------
# export attempts
# ---------------------------------------------------------------------------

def attempt(label: str, path: Path, model: OptionAModel, wav: np.ndarray,
            **export_kwargs) -> dict:
    """One export attempt. Never raises; records what happened."""
    result: dict = {"label": label, "file": path.name, "ok": False}
    print("\n" + "-" * 70)
    print("ATTEMPT: {}".format(label))
    print("-" * 70)

    example = torch.from_numpy(wav)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            torch.onnx.export(
                model, (example,), str(path),
                input_names=["waveform"], output_names=["embedding"],
                **export_kwargs,
            )
        result["ok"] = True
    except Exception as exc:                      # noqa: BLE001 - report anything
        result["error_type"] = type(exc).__name__
        # Keep the first line, which is the actual reason; the rest is a dump
        # of the whole traced graph and is useless in a report.
        result["error"] = str(exc).strip().splitlines()[0][:400]
        print("  FAILED  {}: {}".format(result["error_type"], result["error"]))
        return result

    result["onnx"] = onnx_stats(path)
    print("  exported  {} MB total ({} graph + external data)".format(
        result["onnx"]["total_mb"], result["onnx"]["graph_file_mb"]))
    print("  {} operators, native ONNX STFT op present: {}".format(
        result["onnx"]["n_ops"], result["onnx"]["has_stft_op"]))

    try:
        with torch.no_grad():
            reference = model(example).numpy()
        result["parity"] = compare_with_onnx(path, wav, reference)
        p = result["parity"]
        print("  parity vs PyTorch: min cosine {:.9f}, max abs diff {:.3e}  [{}]".format(
            p["min_cosine"], p["max_abs_diff"],
            "PASS > 0.999" if p["passes_0_999"] else "FAIL"))
    except Exception as exc:                      # noqa: BLE001
        result["parity_error"] = "{}: {}".format(type(exc).__name__, str(exc)[:400])
        print("  ran but could not be verified: {}".format(result["parity_error"]))

    return result


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REF_DIR.mkdir(parents=True, exist_ok=True)
    config.ensure_dirs()

    enc = encoder.FrozenSpeakerEncoder()
    mods = enc.model.mods

    defused = prepare_for_export()

    print("\n" + "=" * 70)
    print("PREPARATION")
    print("=" * 70)
    print("  torch {}".format(torch.__version__))
    print("  speechbrain lazy modules replaced with inert stubs:")
    for name in defused:
        print("    {}".format(name))

    norm_check = check_inline_norm(mods)
    print("\n  inlined sentence normalisation vs SpeechBrain InputNormalization")
    print("    max abs diff {:.3e}  ({})".format(
        norm_check["max_abs_diff"],
        "identical, safe to inline" if norm_check["identical"]
        else "DIFFERENT, do not inline"))

    model = OptionAModel(mods, inline_norm=norm_check["identical"]).eval()

    rng = np.random.default_rng(7)
    wav = (rng.standard_normal((2, CHUNK_SAMPLES)) * 0.05).astype(np.float32)

    print("\n" + "=" * 70)
    print("OPTION A EXPORT ATTEMPTS  (raw audio in, 192-d embedding out)")
    print("=" * 70)

    results = []
    # Opset 17 is the first with a native ONNX STFT operator, which is what the
    # filterbank stage needs. Anything older has no way to express it at all.
    results.append(attempt(
        "TorchScript exporter, opset 17",
        OUT_DIR / "optionA_torchscript_op17.onnx", model, wav,
        opset_version=17, dynamo=False,
        dynamic_axes={"waveform": {0: "batch"}, "embedding": {0: "batch"}}))

    results.append(attempt(
        "dynamo exporter, opset 17",
        OUT_DIR / "optionA_dynamo_op17.onnx", model, wav,
        opset_version=17, dynamo=True))

    results.append(attempt(
        "dynamo exporter, opset 20",
        OUT_DIR / "optionA_dynamo_op20.onnx", model, wav,
        opset_version=20, dynamo=True))

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for r in results:
        if r["ok"]:
            p = r.get("parity", {})
            print("  OK      {:<34} {:>7} MB   min cosine {}".format(
                r["label"], r["onnx"]["total_mb"],
                "{:.9f}".format(p["min_cosine"]) if p else "unverified"))
        else:
            print("  FAILED  {:<34} {}".format(r["label"], r["error"]))

    out = REF_DIR / "optionA_export_attempts.json"
    out.write_text(json.dumps({
        "torch": torch.__version__,
        "speechbrain_lazy_modules_defused": defused,
        "inline_norm_check": norm_check,
        "attempts": results,
    }, indent=2), encoding="utf-8")
    print("\nwrote {}".format(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
