"""Phase 1, steps 2 and 3: export the shipping encoder and policy, then prove parity.

    python -m deploy.export_models

WHAT THIS PRODUCES
------------------
    deploy/models/encoder_fp32.onnx     raw audio in, 192-d embedding out
    deploy/models/policy_seed{S}.onnx   4 observation floats in, 3 logits out

`export_encoder.py` proved option A works, but with a fixed input of exactly two
1-second clips, because the dynamo exporter records the shapes it was shown
unless told otherwise. The shipping encoder needs two things that file lacks:

  * a BATCH OF ONE, which is what the app sends. A dynamic batch was tried
    first, but torch.export reports that ECAPA's code specialises the batch
    dimension to the example's size, so it cannot be left symbolic. Nothing on
    the device needs a batch, so the evaluation in step 6 simply loops;
  * a DYNAMIC LENGTH, so the same file embeds a 1-second verification chunk and
    a 5-second enrolment sample. Without it the app would need two encoders.

The weights are also folded into the .onnx file itself rather than a side-car
.onnx.data file, so the Android app has exactly one asset per model.

THE POLICY
----------
Stable-Baselines3 stores the PPO policy as an actor network, a critic network
and some bookkeeping. At run time only the actor matters: observation -> three
action logits, and `deterministic=True` in `model.predict` is just the argmax
of those logits. So only the actor is exported (4,675 of the 9,220 parameters;
the critic exists to help training and is never used to choose an action).

All three seeds are exported, since each is under 20 KB. Seed 11 is the one the
app ships, chosen because it is the MEDIAN seed on held-out balanced accuracy
(98.98%, between 98.62% and 99.10%). Picking the best seed on the evaluation set
would be quietly optimistic; picking the median is not.

PARITY (step 3)
---------------
The PRD bar is cosine above 0.999 between ONNX and PyTorch on 20 test clips.
The reference is the research code path itself, `FrozenSpeakerEncoder`, not
the export wrapper, so this checks the whole chain the LibriSpeech results were
produced with. The 20 clips are the first genuine trial of each of 10 held-out
speakers plus the first of each of 10 held-out impostor speakers, i.e. audio no
policy was trained on. Each is checked twice: as five 1-second chunks (what
verification uses) and as one 5-second clip (what enrolment uses).
"""

from __future__ import annotations

import torch
import torch.onnx  # noqa: F401  must precede speechbrain, see export_encoder.py

import json
import warnings
from pathlib import Path

import numpy as np

from src import config, encoder, p3_impostors, p4_baseline, p5_chunks, p6_env, splits
from deploy.export_encoder import OptionAModel, check_inline_norm, prepare_for_export

OUT_DIR = config.ROOT / "deploy" / "models"
REF_DIR = config.ROOT / "deploy" / "reference"

ENCODER_PATH = OUT_DIR / "encoder_fp32.onnx"
# The dynamo exporter builds opset 18 natively. Asking for 17 (the first opset
# with STFT) makes it try a down-conversion that fails on the Pad operator, so
# 18 is requested directly. ONNX Runtime has supported opset 18 since 1.14.
OPSET = 18
SHIP_SEED = 11                 # median held-out seed, see module docstring
PPO_SEEDS = (11, 22, 33)

# Shortest and longest input the exported encoder must accept. 0.5 s is below
# anything the app sends; 12 s covers the longest enrolment sample with margin.
MIN_SAMPLES = 8_000
MAX_SAMPLES = 192_000


def policy_path(seed: int) -> Path:
    return OUT_DIR / f"policy_seed{seed}.onnx"


# ---------------------------------------------------------------------------
# encoder
# ---------------------------------------------------------------------------

def fold_external_data(path: Path) -> None:
    """Rewrite an exported model with its weights inside the .onnx file."""
    import onnx

    model = onnx.load(str(path), load_external_data=True)
    side = path.with_suffix(path.suffix + ".data")
    onnx.save_model(model, str(path), save_as_external_data=False)
    if side.exists():
        side.unlink()
    onnx.checker.check_model(str(path))


def export_encoder(enc) -> dict:
    mods = enc.model.mods
    defused = prepare_for_export()
    norm = check_inline_norm(mods)
    if not norm["identical"]:
        raise RuntimeError("inlined sentence normalisation differs from SpeechBrain")

    model = OptionAModel(mods, inline_norm=True).eval()
    example = torch.zeros(1, 3 * config.CHUNK_SAMPLES)

    samples = torch.export.Dim("samples", min=MIN_SAMPLES, max=MAX_SAMPLES)

    print(f"exporting encoder, opset {OPSET}, batch 1, dynamic length ...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            model, (example,), str(ENCODER_PATH),
            input_names=["waveform"], output_names=["embedding"],
            opset_version=OPSET, dynamo=True,
            dynamic_shapes={"wav": {1: samples}},
        )
    fold_external_data(ENCODER_PATH)
    size_mb = ENCODER_PATH.stat().st_size / 1e6
    print(f"  wrote {ENCODER_PATH.name}  {size_mb:.2f} MB (weights folded in)")
    return {"file": ENCODER_PATH.name, "size_mb": round(size_mb, 2),
            "opset": OPSET, "lazy_modules_defused": defused,
            "input": "waveform float32 (1, samples), 16 kHz mono, "
                     f"{MIN_SAMPLES} <= samples <= {MAX_SAMPLES}",
            "output": "embedding float32 (1, 192), L2-normalised"}


# ---------------------------------------------------------------------------
# policy
# ---------------------------------------------------------------------------

class Actor(torch.nn.Module):
    """The acting half of an SB3 ActorCriticPolicy: obs (N, 4) -> logits (N, 3)."""

    def __init__(self, policy) -> None:
        super().__init__()
        self.body = policy.mlp_extractor.policy_net
        self.head = policy.action_net

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        # FlattenExtractor on a (N, 4) Box observation is the identity.
        return self.head(self.body(obs))


def export_policy(seed: int) -> dict:
    from stable_baselines3 import PPO
    from src.p7_train import model_path

    ppo = PPO.load(str(model_path(seed)), device="cpu")
    actor = Actor(ppo.policy).eval()
    n_params = sum(p.numel() for p in actor.parameters())

    path = policy_path(seed)
    # The policy is four Linear/Tanh layers; the legacy exporter handles it and
    # gives a single self-contained file with a dynamic batch axis.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            actor, (torch.zeros(1, p6_env.N_OBS),), str(path),
            input_names=["obs"], output_names=["logits"],
            opset_version=OPSET, dynamo=False,
            dynamic_axes={"obs": {0: "batch"}, "logits": {0: "batch"}},
        )
    return {"seed": seed, "file": path.name, "actor_parameters": n_params,
            "size_kb": round(path.stat().st_size / 1e3, 1), "ppo": ppo}


def policy_parity(ppo, path: Path) -> dict:
    """Same action as SB3's deterministic predict on 100,000 observations.

    Observations are drawn from the whole legal box, plus the exact grid the
    environment can produce for the progress feature (k/5), which is where a
    decision boundary would bite if one were subtly shifted.
    """
    import onnxruntime as ort

    rng = np.random.default_rng(3)
    n = 100_000
    obs = np.column_stack([
        rng.uniform(-1, 1, n), rng.uniform(-1, 1, n), rng.uniform(0, 0.5, n),
        rng.integers(1, config.MAX_CHUNKS + 1, n) / config.MAX_CHUNKS,
    ]).astype(np.float32)

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    logits = sess.run(None, {"obs": obs})[0]
    onnx_actions = logits.argmax(axis=1)
    sb3_actions, _ = ppo.predict(obs, deterministic=True)
    with torch.no_grad():
        torch_logits = ppo.policy.action_net(
            ppo.policy.mlp_extractor.policy_net(torch.from_numpy(obs))).numpy()

    return {
        "n_observations": n,
        "action_agreement": float((onnx_actions == sb3_actions).mean()),
        "max_abs_logit_diff": float(np.abs(torch_logits - logits).max()),
    }


# ---------------------------------------------------------------------------
# encoder parity on real clips
# ---------------------------------------------------------------------------

def parity_clips() -> list[tuple[str, Path]]:
    """20 held-out clips: 10 genuine speakers, 10 impostor speakers."""
    scores = p5_chunks.load_scores()
    split = p6_env.build_rl_split(scores, save=False)
    enrolled = splits.enrolled_speakers()
    manifest = p3_impostors.load_manifest()

    clips = []
    for i in split.eval_speakers:
        spk = scores["speakers"][i]
        clips.append((f"genuine/{spk}", enrolled[spk]["genuine"][0]))

    all_imp = [(spk, config.LIBRISPEECH_DIR / e["files"][0])
               for spk, e in manifest["speakers"].items()]
    per = config.N_UTTERANCES_PER_IMPOSTOR
    held_out_slots = sorted({int(u) // per for u in split.eval_impostors})
    for slot in held_out_slots[:10]:
        spk, path = all_imp[slot]
        clips.append((f"impostor/{spk}", path))
    return clips


def cos_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))


def encoder_parity(enc, path: Path) -> dict:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    clips = parity_clips()
    rows = []
    for label, p in clips:
        wav5 = p4_baseline.load_trimmed(p, config.TEMPLATE_DURATION)
        chunks = np.stack(p5_chunks.chunks_of(p))

        ref_chunks = enc.embed_batch(list(chunks))
        ref_full = enc.embed_one(wav5)[None]
        got_chunks = np.concatenate(
            [sess.run(None, {"waveform": c[None]})[0] for c in chunks])
        got_full = sess.run(None, {"waveform": wav5[None]})[0]

        rows.append({
            "clip": label,
            "file": str(p.relative_to(config.LIBRISPEECH_DIR)).replace("\\", "/"),
            "min_cos_1s_chunks": float(cos_rows(ref_chunks, got_chunks).min()),
            "cos_5s": float(cos_rows(ref_full, got_full)[0]),
            "max_abs_diff": float(max(np.abs(ref_chunks - got_chunks).max(),
                                      np.abs(ref_full - got_full).max())),
        })

    worst = min(min(r["min_cos_1s_chunks"], r["cos_5s"]) for r in rows)
    return {"n_clips": len(rows), "min_cosine": worst,
            "max_abs_diff": max(r["max_abs_diff"] for r in rows),
            "passes_0_999": worst > 0.999, "clips": rows}


# ---------------------------------------------------------------------------

def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REF_DIR.mkdir(parents=True, exist_ok=True)
    config.ensure_dirs()

    enc = encoder.FrozenSpeakerEncoder()

    print("=" * 70)
    print("STEP 2: EXPORT")
    print("=" * 70)
    enc_info = export_encoder(enc)

    pol_info = []
    for seed in PPO_SEEDS:
        info = export_policy(seed)
        info["parity"] = policy_parity(info.pop("ppo"), policy_path(seed))
        pol_info.append(info)
        p = info["parity"]
        print(f"  wrote {info['file']}  {info['size_kb']} KB, "
              f"{info['actor_parameters']:,} actor params, action agreement "
              f"{p['action_agreement']:.4%} on {p['n_observations']:,} obs, "
              f"max logit diff {p['max_abs_logit_diff']:.2e}")

    print("\n" + "=" * 70)
    print("STEP 3: ENCODER PARITY ON 20 HELD-OUT CLIPS")
    print("=" * 70)
    par = encoder_parity(enc, ENCODER_PATH)
    print(f"  {'clip':<22}{'min cos 1s':>14}{'cos 5s':>14}{'max abs diff':>14}")
    for r in par["clips"]:
        print(f"  {r['clip']:<22}{r['min_cos_1s_chunks']:>14.9f}"
              f"{r['cos_5s']:>14.9f}{r['max_abs_diff']:>14.2e}")
    print(f"\n  worst cosine {par['min_cosine']:.9f}  "
          f"[{'PASS > 0.999' if par['passes_0_999'] else 'FAIL'}]")

    out = REF_DIR / "export_parity.json"
    out.write_text(json.dumps({
        "torch": torch.__version__,
        "encoder": enc_info,
        "encoder_parity": par,
        "ship_seed": SHIP_SEED,
        "policies": pol_info,
    }, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")
    ok = par["passes_0_999"] and all(
        p["parity"]["action_agreement"] == 1.0 for p in pol_info)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
