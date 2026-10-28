"""Phase 9 M4: VoxCeleb1-O standard protocol (PRD section 6.2).

    python -m src.p9_voxceleb            embed (cached), score, report
    python -m src.p9_voxceleb --embed    only build the embedding caches

Each of the 4,874 test files is embedded once per encoder variant and cached
in data/embeddings/p9_vox_<variant>.npz, keyed by file list, so M5 can reuse
it. Every trial is scored by cosine similarity, with no score normalisation.

Three encoder variants:
  pytorch_full     the research-pipeline PyTorch encoder on the whole file.
                   This is the primary result, the one set next to the
                   model card.
  pytorch_12s      the same encoder on the first 12 s of each file.
  onnx_fp16_12s    the fp16 ONNX encoder shipped on the watch, run on the
                   laptop with ONNX Runtime, on the first 12 s of each file.
                   The exported graph includes the feature extraction and
                   accepts at most 12 s (deploy/export_models.MAX_SAMPLES),
                   so 734 of the 4,874 files (15%) are cut to 12 s.

The PyTorch against ONNX comparison (PRD stop condition 4) is made between
pytorch_12s and onnx_fp16_12s, so both see exactly the same audio and any
difference is the conversion's. pytorch_full against pytorch_12s shows what
the cut alone costs.

Stop conditions checked here (PRD section 8): primary EER above 2%, and
PyTorch and ONNX fp16 EERs more than 0.2 percentage points apart. If either
triggers, the script says so and exits with code 2.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch.onnx  # noqa: F401  must load before speechbrain (see deploy/export_models.py)
import pandas as pd

from . import audio, config, p9_common, p9_metrics as m
from .encoder import l2_normalise

VOX_DIR = config.DATA_DIR / "voxceleb1"
WAV_DIR = VOX_DIR / "test" / "wav"
TRIAL_LISTS = {"cleaned": VOX_DIR / "veri_test2.txt",      # primary
               "original": VOX_DIR / "veri_test.txt"}      # secondary
CACHE_DIR = config.EMBED_DIR
ONNX_MAX_SAMPLES = 192_000                                 # 12 s, deploy/export_models.py
VARIANTS = ("pytorch_full", "pytorch_12s", "onnx_fp16_12s")
LABELS = {"pytorch_full": "PyTorch, full utterance",
          "pytorch_12s": "PyTorch, first 12 s",
          "onnx_fp16_12s": "ONNX fp16 (watch), first 12 s"}
CHECKPOINT_EVERY = 250

EER_STOP = 0.02
PARITY_STOP_PP = 0.2

# Quoted from the model card, not from memory. Fetched 27 October 2026.
MODEL_CARD = {
    "url": "https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb",
    "accessed": "2026-10-27",
    "eer_pct": 0.80,
    "quote_performance": "The model performance on Voxceleb1-test set(Cleaned) is: "
                         "Release 05-03-21, EER(%) 0.80",
    "quote_training": "It is trained on Voxceleb 1+ Voxceleb2 training data.",
    "quote_scoring": "Speaker Verification is performed using cosine distance "
                     "between speaker embeddings.",
    "trained_with": "SpeechBrain (aa018540)",
    "not_stated": "score normalisation, minDCF, test-time cropping",
}


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

def test_files() -> list[str]:
    return sorted(p.relative_to(WAV_DIR).as_posix() for p in WAV_DIR.rglob("*.wav"))


def load_trials(which: str) -> pd.DataFrame:
    rows = [ln.split() for ln in TRIAL_LISTS[which].read_text(encoding="utf-8").splitlines()
            if ln.strip()]
    df = pd.DataFrame(rows, columns=["label", "enrol", "test"])
    df["label"] = df["label"].astype(int)
    df["enrol_speaker"] = df["enrol"].str.split("/").str[0]
    return df


def training_speaker_check() -> dict:
    """Confirm no VoxCeleb1 test speaker is among the encoder's training classes.

    The classifier head's label encoder lists every speaker the model was
    trained to recognise. VoxCeleb1 test speakers are id10270 to id10309.
    """
    from glob import glob
    hits = glob(str(config.MODELS_DIR / "hub" / "models--speechbrain--spkrec-ecapa-voxceleb"
                    / "snapshots" / "*" / "label_encoder.txt"))
    if not hits:
        return {"checked": False, "reason": "label_encoder.txt not found"}
    text = Path(hits[0]).read_text(encoding="utf-8")
    ids = sorted({ln.split("'")[1] for ln in text.splitlines()
                  if ln.startswith("'id")})
    test_speakers = {f"id{n}" for n in range(10270, 10310)}
    overlap = sorted(test_speakers & set(ids))
    vox1 = [i for i in ids if i.startswith("id1")]
    vox2 = [i for i in ids if i.startswith("id0")]
    return {"checked": True, "n_training_speakers": len(ids),
            "voxceleb1_dev_speakers": len(vox1), "voxceleb2_dev_speakers": len(vox2),
            "test_speakers_in_training": overlap,
            "source": str(Path(hits[0]).relative_to(config.ROOT))}


# ---------------------------------------------------------------------------
# embeddings
# ---------------------------------------------------------------------------

def make_embedder(variant: str):
    if variant.startswith("pytorch"):
        from .encoder import FrozenSpeakerEncoder
        enc = FrozenSpeakerEncoder(verbose=False)
        return lambda w: enc.embed_one(w, normalise=False)
    from deploy import quantize
    from deploy.evaluate_precision import OnnxEncoder
    enc = OnnxEncoder(quantize.FP16)
    return enc.embed


def embed_variant(variant: str, files: list[str]) -> np.ndarray:
    """(N, 192) L2-normalised embeddings, cached and checkpointed."""
    cache = CACHE_DIR / f"p9_vox_{variant}.npz"
    partial = CACHE_DIR / f"p9_vox_{variant}.partial.npz"
    # Each np.load is closed straight away: on Windows an open .npz cannot be
    # deleted or overwritten, which would break the checkpoint clean-up below.
    if cache.exists():
        with np.load(cache, allow_pickle=False) as c:
            if list(c["files"]) == files:
                print(f"  {variant:<14} {len(files)} files (cached)")
                return c["emb"]
    emb = np.zeros((len(files), config.EMBEDDING_DIM), dtype=np.float32)
    start = 0
    if partial.exists():
        with np.load(partial, allow_pickle=False) as c:
            if list(c["files"]) == files:
                start = int(c["done"])
                emb[:start] = c["emb"][:start]
                print(f"  {variant:<14} resuming at file {start}")
    cut = variant.endswith("_12s")
    embed = make_embedder(variant)
    t0 = time.perf_counter()
    for n in range(start, len(files)):
        w = audio.load_audio(WAV_DIR / files[n])
        if cut:
            w = w[:ONNX_MAX_SAMPLES]
        emb[n] = embed(w)
        done = n + 1
        if done % CHECKPOINT_EVERY == 0 or done == len(files):
            np.savez(partial, files=np.array(files), emb=emb, done=done)
            rate = (time.perf_counter() - t0) / (done - start)
            print(f"  {variant:<14} {done:5d}/{len(files)}  "
                  f"{(time.perf_counter() - t0) / 60:5.1f} min, "
                  f"about {rate * (len(files) - done) / 60:4.0f} min left", flush=True)
    emb = l2_normalise(emb)
    np.savez(cache, files=np.array(files), emb=emb)
    partial.unlink(missing_ok=True)
    return emb


# ---------------------------------------------------------------------------
# scoring and metrics
# ---------------------------------------------------------------------------

def score_trials(trials: pd.DataFrame, files: list[str], emb: np.ndarray) -> np.ndarray:
    index = {f: i for i, f in enumerate(files)}
    a = emb[trials["enrol"].map(index).to_numpy()]
    b = emb[trials["test"].map(index).to_numpy()]
    return np.einsum("ij,ij->i", a, b)


def report_row(name: str, which: str, scores, trials, bootstrap: bool) -> dict:
    labels = trials["label"].to_numpy()
    s = m.score_metrics(scores, labels)
    row = {"system": name, "trial_list": which,
           "n_target": s["n_target"], "n_impostor": s["n_impostor"],
           "eer_pct": 100 * s["eer"]["eer"],
           "min_dcf_0.01": s["min_dcf"][0.01]["min_dcf"],
           "min_dcf_0.05": s["min_dcf"][0.05]["min_dcf"]}
    for far in (0.01, 0.001):
        r = s["frr_at_far"][far]
        row[f"frr_pct_at_far_{far:g}"] = 100 * r["frr"]["rate"] if r["measurable"] else None
        row[f"frr_errors_at_far_{far:g}"] = r["frr"]["errors"] if r["measurable"] else None
    if bootstrap:
        b = m.bootstrap_score_metrics(scores, labels, trials["enrol_speaker"].to_numpy(),
                                      p9_common.N_BOOTSTRAP, p9_common.SEED_BOOTSTRAP)
        row["eer_ci_pct"] = f"[{100 * b['eer']['low']:.2f}, {100 * b['eer']['high']:.2f}]"
        row["min_dcf_0.01_ci"] = f"[{b['min_dcf_0.01']['low']:.3f}, {b['min_dcf_0.01']['high']:.3f}]"
        row["min_dcf_0.05_ci"] = f"[{b['min_dcf_0.05']['low']:.3f}, {b['min_dcf_0.05']['high']:.3f}]"
        row["bootstrap_clusters"] = b["eer"]["n_clusters"]
    return row


def det_figure(scores: dict, labels: np.ndarray):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    floor = 0.0002
    fig, ax = plt.subplots(figsize=(6.0, 5.6), facecolor="white")
    m.setup_det_axes(ax, floor_pct=0.05, ceiling_pct=40)
    styles = {"pytorch_full": ("#0b0b0b", "-", 1.8),
              "pytorch_12s": ("#2a78d6", (0, (6, 2)), 1.6),
              "onnx_fp16_12s": ("#eb6834", ":", 2.0)}
    for v in VARIANTS:
        far, frr = m.det_curve(scores[v], labels)
        colour, style, lw = styles[v]
        e = m.eer(scores[v], labels)["eer"]
        ax.plot(m.probit(far, floor), m.probit(frr, floor), color=colour, linestyle=style,
                linewidth=lw, label=f"{LABELS[v]}, EER {e:.2%}")
    lim = ax.get_xlim()
    ax.plot(lim, lim, color="#b5b4ae", linewidth=0.7, zorder=0)
    ax.legend(fontsize=8, frameon=False, loc="upper right",
              title="VoxCeleb1-O cleaned, 37,611 trials, raw cosine", title_fontsize=8)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embed", action="store_true", help="only build the embedding caches")
    args = ap.parse_args(argv)

    p9_common.check_caches_on_f()
    p9_common.ensure_dirs()
    t_start = time.perf_counter()
    print("=" * 70)
    print("PHASE 9 M4: VOXCELEB1-O STANDARD PROTOCOL")
    print("=" * 70)

    files = test_files()
    assert len(files) == 4874, len(files)
    print("\n[1] embeddings")
    emb = {v: embed_variant(v, files) for v in VARIANTS}
    if args.embed:
        return 0

    print("\n[2] encoder training speakers")
    train = training_speaker_check()
    print(f"    {train}")

    print("\n[3] scoring")
    trials = {w: load_trials(w) for w in TRIAL_LISTS}
    scores = {w: {v: score_trials(trials[w], files, emb[v]) for v in VARIANTS} for w in trials}

    rows = []
    for w in trials:
        for v in VARIANTS:
            rows.append(report_row(LABELS[v], w, scores[w][v], trials[w], bootstrap=(w == "cleaned")))
            r = rows[-1]
            print(f"    {w:<8} {LABELS[v]:<32} EER {r['eer_pct']:.3f}%  "
                  f"minDCF0.01 {r['min_dcf_0.01']:.4f}  minDCF0.05 {r['min_dcf_0.05']:.4f}  "
                  f"{r.get('eer_ci_pct', '')}")
    table = pd.DataFrame(rows)
    ref = {"system": "model card (speechbrain/spkrec-ecapa-voxceleb)", "trial_list": "cleaned",
           "eer_pct": MODEL_CARD["eer_pct"]}
    standard = pd.concat([table, pd.DataFrame([ref])], ignore_index=True)
    p9_common.write_table(
        standard, "p9_voxceleb_standard",
        "VoxCeleb1-O, raw cosine scoring, no score normalisation. Each test file embedded "
        "once. 95% intervals (cleaned list only): bootstrap over the 40 enrolment speakers, "
        f"{p9_common.N_BOOTSTRAP} resamples, seed {p9_common.SEED_BOOTSTRAP}. ONNX fp16 and "
        "'first 12 s' rows cut every file to its first 12 s (the exported model's input "
        f"limit). Model card figure quoted from {MODEL_CARD['url']} (accessed "
        f"{MODEL_CARD['accessed']}): EER only; minDCF and normalisation not stated.")

    print("\n[4] parity and truncation")
    c = scores["cleaned"]
    labels = trials["cleaned"]["label"].to_numpy()
    eers = {v: 100 * m.eer(c[v], labels)["eer"] for v in VARIANTS}
    d_parity = eers["onnx_fp16_12s"] - eers["pytorch_12s"]
    d_cut = eers["pytorch_12s"] - eers["pytorch_full"]
    cos_pt_onnx = np.einsum("ij,ij->i", emb["pytorch_12s"], emb["onnx_fp16_12s"])
    score_diff = np.abs(c["onnx_fp16_12s"] - c["pytorch_12s"])
    durations = np.array([audio.duration_seconds(WAV_DIR / f) for f in files])
    n_cut = int((durations > ONNX_MAX_SAMPLES / config.SAMPLE_RATE).sum())
    parity = {
        "eer_pct": eers,
        "onnx_minus_pytorch_12s_pp": d_parity,
        "cut_minus_full_pytorch_pp": d_cut,
        "files_cut_to_12s": n_cut,
        "embedding_cosine_pytorch12_vs_onnx": {
            "min": float(cos_pt_onnx.min()), "mean": float(cos_pt_onnx.mean()),
            "p01": float(np.percentile(cos_pt_onnx, 1))},
        "trial_score_abs_diff": {"max": float(score_diff.max()),
                                 "mean": float(score_diff.mean())},
    }
    print(f"    ONNX fp16 minus PyTorch (both first 12 s): {d_parity:+.3f} pp")
    print(f"    first 12 s minus full (PyTorch):          {d_cut:+.3f} pp  ({n_cut} files cut)")
    print(f"    embedding cosine PyTorch vs ONNX: min {cos_pt_onnx.min():.5f}, "
          f"mean {cos_pt_onnx.mean():.6f}")
    print(f"    trial score difference: max {score_diff.max():.5f}, mean {score_diff.mean():.6f}")

    print("\n[5] figure")
    p9_common.save_figure(det_figure(c, labels), "p9_det_voxceleb")

    stops = []
    if eers["pytorch_full"] > 100 * EER_STOP:
        stops.append(f"primary EER {eers['pytorch_full']:.2f}% is above {100 * EER_STOP:.0f}% "
                     "(PRD stop condition 3)")
    if abs(d_parity) > PARITY_STOP_PP:
        stops.append(f"PyTorch and ONNX fp16 EERs differ by {abs(d_parity):.2f} pp, above "
                     f"{PARITY_STOP_PP} (PRD stop condition 4)")
    record = {"model_card": MODEL_CARD, "training_speakers": train, "parity": parity,
              "stops": stops, "trial_lists": {w: str(p.relative_to(config.ROOT))
                                              for w, p in TRIAL_LISTS.items()},
              "variants": LABELS, "minutes": (time.perf_counter() - t_start) / 60}
    (p9_common.PHASE9_DIR / "m4_run.json").write_text(json.dumps(record, indent=2),
                                                      encoding="utf-8")
    p9_common.write_environment("environment_m4.json")
    print("\n" + ("STOP: " + "; ".join(stops) if stops else "no stop condition triggered"))
    return 2 if stops else 0


if __name__ == "__main__":
    raise SystemExit(main())
