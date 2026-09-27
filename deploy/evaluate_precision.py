"""Phase 1, step 6: re-run the LibriSpeech evaluation for each encoder precision.

    python -m deploy.evaluate_precision              all three precisions
    python -m deploy.evaluate_precision fp16 int8    just these
    python -m deploy.evaluate_precision --recompute  ignore cached embeddings

(run deploy.export_models and deploy.quantize first)

WHAT THIS DOES
--------------
Phase 5 embedded every template and every 1-second chunk once with the PyTorch
encoder and collapsed them to score tables; Phases 6-7 then read only those
tables. So "re-running the evaluation for a precision" means rebuilding the
same tables with an ONNX encoder in place of PyTorch, and pushing them through
the unchanged research harness:

    templates         (30, 192)       5-second template utterances, averaged
    genuine_scores    (30, 20, 5)     speaker x held-out utterance x chunk
    impostor_scores   (30, 1000, 5)   speaker x impostor utterance x chunk

The construction mirrors `src.p5_chunks.build` line for line: same files, same
5-second trim for templates, same 1-second chunks, same mean-then-L2 template.
Only the encoder differs, and it runs through ONNX Runtime one input at a time,
exactly as the app will.

The PPO policy is the exported ONNX actor as well (argmax of its logits, which
is what SB3's deterministic predict does). So each row measures the shipping
pair of files, not the research objects they came from.

THE PYTORCH ROW
---------------
The first row comes from the original Phase 5 score tables. The fp32 ONNX row
should reproduce it almost exactly; if it did not, the harness here would be
suspect, not the model. It is the end-to-end check on this script.

WHAT IS REPORTED
----------------
  EER            from the score tables, at 1 chunk and at the 5-chunk running
                 mean, pooled across speakers and per-speaker median
                 (as in results/tables/p5_eer_by_chunks.csv)
  PPO            on the 3200-episode held-out pool of Phase 7: balanced
                 accuracy, FAR, FRR and mean seconds of audio used, for every
                 seed and for the shipping seed on its own
"""

from __future__ import annotations

import torch  # noqa: F401  imported before speechbrain via src, see export_encoder.py

import argparse
import json
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import (config, encoder, metrics, p3_impostors, p4_baseline, p5_chunks,
                 p6_env, policies, splits)
from src.p7_train import PPO_SEEDS
from deploy import export_models, quantize

REF_DIR = config.ROOT / "deploy" / "reference"
CACHE_DIR = config.EMBED_DIR / "deploy"
TABLE_PATH = config.TABLES_DIR / "deploy_precision_eval.csv"
SHIP_SEED = export_models.SHIP_SEED


# ---------------------------------------------------------------------------
# ONNX encoder and policy
# ---------------------------------------------------------------------------

class OnnxEncoder:
    """ONNX Runtime encoder, one waveform per call, as on the device."""

    def __init__(self, path) -> None:
        import onnxruntime as ort
        self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    def embed(self, wav: np.ndarray) -> np.ndarray:
        x = np.asarray(wav, dtype=np.float32)[None]
        return self.sess.run(None, {"waveform": x})[0][0]


class OnnxPolicy(policies.Policy):
    """The exported PPO actor in the project's Policy interface."""

    def __init__(self, seed: int) -> None:
        import onnxruntime as ort
        self.seed = seed
        self.sess = ort.InferenceSession(str(export_models.policy_path(seed)),
                                         providers=["CPUExecutionProvider"])

    @property
    def name(self) -> str:
        return f"PPO seed {self.seed} (ONNX)"

    def act(self, obs: np.ndarray) -> int:
        x = np.asarray(obs, dtype=np.float32).reshape(1, -1)
        return int(self.sess.run(None, {"obs": x})[0][0].argmax())


# ---------------------------------------------------------------------------
# rebuilding the score tables
# ---------------------------------------------------------------------------

def rel(p) -> str:
    return str(p.relative_to(config.LIBRISPEECH_DIR)).replace("\\", "/")


def embed_cached(enc: OnnxEncoder, paths, tag: str, precision: str,
                 load, shape: tuple, recompute: bool) -> np.ndarray:
    """Embed each path with `load(path)` -> waveform(s), caching by file list."""
    cache = CACHE_DIR / f"{precision}_{tag}.npz"
    rels = [rel(p) for p in paths]
    if cache.exists() and not recompute:
        c = np.load(cache, allow_pickle=False)
        if list(c["files"]) == rels:
            print(f"    {tag:<9} {len(rels):5d} files (cached)")
            return c["emb"]

    out = np.zeros((len(paths), *shape), dtype=np.float32)
    t0 = time.perf_counter()
    for n, p in enumerate(paths):
        waves = load(p)
        out[n] = np.stack([enc.embed(w) for w in waves]).reshape(shape)
        if n % 25 == 0 or n == len(paths) - 1:
            print(f"\r    {tag:<9} {n + 1:5d}/{len(paths)} files  "
                  f"{time.perf_counter() - t0:6.0f} s", end="", flush=True)
    print()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(cache, files=np.array(rels), emb=out)
    return out


def build_scores(precision: str, recompute: bool) -> dict:
    """The Phase 5 score tables, rebuilt with one ONNX encoder."""
    enc = OnnxEncoder(quantize.VARIANTS[precision])

    manifest = p3_impostors.load_manifest()
    splits.assert_disjoint(splits.load_splits(), manifest)
    enrolled = splits.enrolled_speakers()
    speaker_ids = sorted(enrolled, key=int)

    impostor_paths = [config.LIBRISPEECH_DIR / r
                      for e in manifest["speakers"].values() for r in e["files"]]
    genuine_paths, genuine_owner, template_paths, template_owner = [], [], [], []
    for spk in speaker_ids:
        genuine_paths += enrolled[spk]["genuine"]
        genuine_owner += [spk] * len(enrolled[spk]["genuine"])
        template_paths += enrolled[spk]["template"]
        template_owner += [spk] * len(enrolled[spk]["template"])
    genuine_owner, template_owner = np.array(genuine_owner), np.array(template_owner)

    dim, k = config.EMBEDDING_DIM, config.MAX_CHUNKS
    template_emb = embed_cached(
        enc, template_paths, "template", precision,
        lambda p: [p4_baseline.load_trimmed(p, config.TEMPLATE_DURATION)],
        (dim,), recompute)
    genuine_chunks = embed_cached(enc, genuine_paths, "genuine", precision,
                                  p5_chunks.chunks_of, (k, dim), recompute)
    impostor_chunks = embed_cached(enc, impostor_paths, "impostor", precision,
                                   p5_chunks.chunks_of, (k, dim), recompute)

    templates = np.stack([
        encoder.l2_normalise(template_emb[template_owner == spk].mean(axis=0))
        for spk in speaker_ids]).astype(np.float32)
    genuine_scores = np.stack([
        genuine_chunks[genuine_owner == spk] @ templates[si]
        for si, spk in enumerate(speaker_ids)]).astype(np.float32)
    impostor_scores = np.einsum("nkd,sd->snk", impostor_chunks, templates,
                                dtype=np.float32)
    return {"speakers": speaker_ids, "templates": templates,
            "genuine_scores": genuine_scores, "impostor_scores": impostor_scores}


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------

@dataclass
class Row:
    precision: str
    size_mb: float | None
    eer: dict
    ppo: dict
    table_diff: float | None

    def flat(self) -> dict:
        return {"precision": self.precision, "size_mb": self.size_mb,
                **self.eer, **self.ppo,
                "max_abs_score_diff_vs_pytorch": self.table_diff}


def eer_metrics(scores: dict) -> dict:
    g, i = scores["genuine_scores"], scores["impostor_scores"]
    out = {}
    for k in (1, config.MAX_CHUNKS):
        g_run, i_run = g[:, :, :k].mean(axis=2), i[:, :, :k].mean(axis=2)
        per = np.array([metrics.compute(g_run[s], i_run[s]).eer
                        for s in range(g.shape[0])])
        out[f"eer_{k}chunk_pooled_pct"] = metrics.compute(g_run.ravel(),
                                                          i_run.ravel()).eer * 100
        out[f"eer_{k}chunk_median_pct"] = float(np.median(per)) * 100
    return out


def ppo_metrics(scores: dict) -> dict:
    split = p6_env.build_rl_split(scores, save=False)
    pool = p6_env.make_eval_pool(scores, split)
    outcomes = {}
    for seed in PPO_SEEDS:
        o = policies.evaluate(OnnxPolicy(seed), scores, split, pool)
        assert o.n == len(pool), f"ran {o.n} episodes, pool has {len(pool)}"
        outcomes[seed] = o

    ship = outcomes[SHIP_SEED]
    all_ = list(outcomes.values())
    sec = config.CHUNK_SECONDS
    return {
        "ship_balanced_acc_pct": ship.balanced_accuracy * 100,
        "ship_far_pct": ship.far * 100,
        "ship_frr_pct": ship.frr * 100,
        "ship_mean_audio_s": ship.mean_chunks * sec,
        "seeds_balanced_acc_mean_pct": float(np.mean([o.balanced_accuracy for o in all_])) * 100,
        "seeds_balanced_acc_std_pct": float(np.std([o.balanced_accuracy for o in all_], ddof=1)) * 100,
        "seeds_mean_audio_s": float(np.mean([o.mean_chunks for o in all_])) * sec,
        **{f"seed{s}_balanced_acc_pct": o.balanced_accuracy * 100
           for s, o in outcomes.items()},
    }


def table_diff(a: dict, b: dict) -> float:
    return float(max(np.abs(a["genuine_scores"] - b["genuine_scores"]).max(),
                     np.abs(a["impostor_scores"] - b["impostor_scores"]).max()))


# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("precisions", nargs="*", default=list(quantize.VARIANTS),
                    choices=list(quantize.VARIANTS))
    ap.add_argument("--recompute", action="store_true")
    args = ap.parse_args(argv)

    missing = [p for p in args.precisions if not quantize.VARIANTS[p].exists()]
    if missing:
        print(f"missing models for {missing}. Run deploy.export_models and deploy.quantize")
        return 1
    config.ensure_dirs()
    config.set_seeds()

    print("=" * 70)
    print("STEP 6: LIBRISPEECH EVALUATION PER PRECISION")
    print("=" * 70)

    reference = p5_chunks.load_scores()
    rows = [Row("pytorch", None, eer_metrics(reference), ppo_metrics(reference), 0.0)]

    for prec in args.precisions:
        print(f"\n  {prec}: embedding templates and chunks with ONNX Runtime")
        scores = build_scores(prec, args.recompute)
        if scores["speakers"] != reference["speakers"]:
            raise RuntimeError("speaker order differs from the Phase 5 tables")
        rows.append(Row(prec, quantize.size_mb(quantize.VARIANTS[prec]),
                        eer_metrics(scores), ppo_metrics(scores),
                        table_diff(scores, reference)))

    table = pd.DataFrame([r.flat() for r in rows])
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLE_PATH, index=False)
    (REF_DIR / "precision_eval.json").write_text(
        json.dumps({"ship_seed": SHIP_SEED, "rows": [r.flat() for r in rows]},
                   indent=2), encoding="utf-8")

    print("\n" + "=" * 70)
    print(f"RESULTS (PPO = shipping seed {SHIP_SEED}, held-out pool; "
          f"EER = all 30 speakers)")
    print("=" * 70)
    print(f"  {'precision':<10}{'MB':>8}{'EER 1ch':>9}{'EER 5ch':>9}"
          f"{'bal acc':>9}{'FAR':>7}{'FRR':>7}{'audio s':>9}{'3-seed bal acc':>17}")
    for r in rows:
        f = r.flat()
        mb = f"{f['size_mb']:.2f}" if f["size_mb"] else "-"
        print(f"  {f['precision']:<10}{mb:>8}"
              f"{f['eer_1chunk_pooled_pct']:>8.2f}%{f['eer_5chunk_pooled_pct']:>8.2f}%"
              f"{f['ship_balanced_acc_pct']:>8.2f}%{f['ship_far_pct']:>6.2f}%"
              f"{f['ship_frr_pct']:>6.2f}%{f['ship_mean_audio_s']:>9.3f}"
              f"{f['seeds_balanced_acc_mean_pct']:>10.2f}% +-{f['seeds_balanced_acc_std_pct']:.2f}")
    print("\n  max |score - PyTorch score| over all 90,000+ chunk scores:")
    for r in rows[1:]:
        print(f"    {r.precision:<6}{r.table_diff:.2e}")
    print(f"\nwrote {TABLE_PATH}")
    print(f"wrote {REF_DIR / 'precision_eval.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
