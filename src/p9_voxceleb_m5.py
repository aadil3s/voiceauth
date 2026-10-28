"""Phase 9 M5: VoxCeleb1-O duration and sequential evaluation (PRD 6.3, 6.4).

    python -m src.p9_voxceleb_m5        needs the M4 and M5 embedding caches

Duration (6.3). The enrolment side is the full enrolment utterance, as in the
standard protocol (PyTorch: whole file; ONNX fp16: first 12 s, its input
limit). The test side is cut to its first k seconds, k = 1..5, by the
pipeline's chunking code. Trials whose test file is shorter than k seconds
are left out at that k and counted. Because that changes the trial set
between k = 4 and k = 5, every k is also reported on one common set: the
trials whose test file is at least 5 s long. Two definitions, as on
LibriSpeech (M1): one embedding of the first k seconds (the literature's
curve) and the mean of k one-second chunk scores (what the sequential
methods see).

Sequential (6.4). Each trial on the common set streams its five PyTorch
chunk scores (cosine of chunk i against the full enrolment embedding) into
every policy through the same harness as Phase 7, with every parameter frozen
exactly as trained or tuned on LibriSpeech: PPO (3 seeds, loaded from disk),
the hand-tuned rule, the per-chunk rule, fixed k = 1..5, and SPRT with the
Gaussians fitted and alpha and beta tuned on the LibriSpeech training split.
Nothing is refitted on VoxCeleb. The environment code is unchanged: the
VoxCeleb trials are passed in as an EpisodePool, the same object the
LibriSpeech held-out pool is.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import torch.onnx  # noqa: F401  must load before speechbrain (see deploy/export_models.py)

from . import (config, p5_chunks, p6_env, p9_common, p9_librispeech as lib,
               p9_metrics as m, p9_sprt as sprt, p9_voxceleb as vox,
               p9_voxceleb_short as short, policies)
from .p7_train import PPO_SEEDS

K = config.MAX_CHUNKS
ENC_LABEL = {"pytorch": "PyTorch", "onnx_fp16": "ONNX fp16 (watch)"}
ENROL_VARIANT = {"pytorch": "pytorch_full", "onnx_fp16": "onnx_fp16_12s"}


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

def load_m4(variant: str) -> tuple[list[str], np.ndarray]:
    with np.load(config.EMBED_DIR / f"p9_vox_{variant}.npz", allow_pickle=False) as c:
        return list(c["files"]), c["emb"]


def trial_scores(trials: pd.DataFrame) -> dict:
    """Every score M5 needs, per encoder, for every cleaned-list trial."""
    out = {}
    for enc in short.ENCODERS:
        files, emb = load_m4(ENROL_VARIANT[enc])
        index = {f: i for i, f in enumerate(files)}
        enrol = emb[trials["enrol"].map(index).to_numpy()]
        test_full = emb[trials["test"].map(index).to_numpy()]
        s = short.load(enc)
        sidx = {f: i for i, f in enumerate(s["files"])}
        ti = trials["test"].map(sidx).to_numpy()
        prefix = s["prefix"][ti]                                   # (N, K, D)
        out[enc] = {"full": np.einsum("nd,nd->n", enrol, test_full),
                    "prefix": np.einsum("nd,nkd->nk", enrol, prefix),
                    "n_chunks": s["n_chunks"][ti]}
        if "chunk" in s:
            out[enc]["chunk"] = np.einsum("nd,nkd->nk", enrol, s["chunk"][ti])
    return out


# ---------------------------------------------------------------------------
# 6.3 duration
# ---------------------------------------------------------------------------

def metric_row(label, scores, labels, clusters, extra: dict) -> dict:
    assert np.isfinite(scores).all(), f"{label}: NaN scores (a too-short file slipped through)"
    s = m.score_metrics(scores, labels)
    b = m.bootstrap_score_metrics(scores, labels, clusters, p9_common.N_BOOTSTRAP,
                                  p9_common.SEED_BOOTSTRAP)
    return {"system": label, **extra, "n_target": s["n_target"], "n_impostor": s["n_impostor"],
            "eer_pct": 100 * s["eer"]["eer"],
            "eer_ci_low_pct": 100 * b["eer"]["low"], "eer_ci_high_pct": 100 * b["eer"]["high"],
            "min_dcf_0.01": s["min_dcf"][0.01]["min_dcf"],
            "min_dcf_0.01_ci_low": b["min_dcf_0.01"]["low"],
            "min_dcf_0.01_ci_high": b["min_dcf_0.01"]["high"],
            "min_dcf_0.05": s["min_dcf"][0.05]["min_dcf"],
            "min_dcf_0.05_ci_low": b["min_dcf_0.05"]["low"],
            "min_dcf_0.05_ci_high": b["min_dcf_0.05"]["high"]}


def duration_rows(sc: dict, trials: pd.DataFrame) -> list[dict]:
    labels = trials["label"].to_numpy()
    clusters = trials["enrol_speaker"].to_numpy()
    n_all = len(trials)
    common = sc["pytorch"]["n_chunks"] >= K
    rows = []
    for enc in short.ENCODERS:
        d = sc[enc]
        for k in range(1, K + 1):
            ok = d["n_chunks"] >= k
            rows.append(metric_row(
                f"{ENC_LABEL[enc]}, one embedding of first {k} s", d["prefix"][ok, k - 1],
                labels[ok], clusters[ok],
                {"encoder": enc, "definition": "single embedding", "seconds": k,
                 "trial_set": "all trials long enough",
                 "trials_excluded_too_short": int(n_all - ok.sum())}))
            print(f"    {rows[-1]['system']:<48} all  EER {rows[-1]['eer_pct']:.2f}%  "
                  f"({rows[-1]['trials_excluded_too_short']} trials too short)", flush=True)
        rows.append(metric_row(
            f"{ENC_LABEL[enc]}, full utterance", d["full"], labels, clusters,
            {"encoder": enc, "definition": "single embedding", "seconds": "full",
             "trial_set": "all trials long enough", "trials_excluded_too_short": 0}))
        for k in list(range(1, K + 1)) + ["full"]:
            s = d["full"] if k == "full" else d["prefix"][:, k - 1]
            rows.append(metric_row(
                f"{ENC_LABEL[enc]}, " + ("full utterance" if k == "full"
                                         else f"one embedding of first {k} s"),
                s[common], labels[common], clusters[common],
                {"encoder": enc, "definition": "single embedding", "seconds": k,
                 "trial_set": "test file at least 5 s",
                 "trials_excluded_too_short": int(n_all - common.sum())}))
            print(f"    {rows[-1]['system']:<48} >=5s EER {rows[-1]['eer_pct']:.2f}%", flush=True)
    ch = sc["pytorch"]["chunk"][common]
    for k in range(1, K + 1):
        rows.append(metric_row(
            f"PyTorch, mean of {k} chunk scores", ch[:, :k].mean(axis=1),
            labels[common], clusters[common],
            {"encoder": "pytorch", "definition": "chunk average", "seconds": k,
             "trial_set": "test file at least 5 s",
             "trials_excluded_too_short": int(n_all - common.sum())}))
        print(f"    {rows[-1]['system']:<48} >=5s EER {rows[-1]['eer_pct']:.2f}%", flush=True)
    return rows


def duration_figure(table: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.4), facecolor="white")
    x_full = 6.3
    series = [("pytorch", "single embedding", "all trials long enough",
               "PyTorch, one embedding, all trials", "#0b0b0b", "-", "o"),
              ("onnx_fp16", "single embedding", "all trials long enough",
               "ONNX fp16 (watch), one embedding, all trials", "#eb6834", ":", "s"),
              ("pytorch", "single embedding", "test file at least 5 s",
               "PyTorch, one embedding, test file at least 5 s", "#2a78d6", "--", "^"),
              ("pytorch", "chunk average", "test file at least 5 s",
               "PyTorch, mean of k chunk scores, test file at least 5 s", "#52514e", "-.", "D")]
    for enc, definition, tset, label, colour, style, marker in series:
        f = table[(table.encoder == enc) & (table.definition == definition)
                  & (table.trial_set == tset)]
        xs = [x_full if s == "full" else float(s) for s in f.seconds]
        order = np.argsort(xs)
        x = np.array(xs)[order]
        y = f.eer_pct.to_numpy()[order]
        lo = f.eer_ci_low_pct.to_numpy()[order]
        hi = f.eer_ci_high_pct.to_numpy()[order]
        ax.plot(x, y, color=colour, linestyle=style, marker=marker, markersize=5,
                markerfacecolor="white", linewidth=1.4, label=label)
        if enc == "pytorch" and definition == "single embedding" and tset.startswith("all"):
            ax.fill_between(x, lo, hi, color=colour, alpha=0.08, linewidth=0)
    ax.set_xticks([1, 2, 3, 4, 5, x_full])
    ax.set_xticklabels(["1", "2", "3", "4", "5", "full"])
    ax.set_xlabel("Test audio (s), enrolment side always the full utterance")
    ax.set_ylabel("EER (%)")
    ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 2, 5, 10, 20])
    ax.set_yticklabels(["0.5", "1", "2", "5", "10", "20"])
    ax.grid(True, color="#d8d7d2", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 6.4 sequential
# ---------------------------------------------------------------------------

def frozen_sprt(scores: dict, split) -> sprt.SPRTPolicy:
    """The M2 SPRT, rebuilt from the LibriSpeech training split and m2_run.json."""
    run = json.loads((p9_common.PHASE9_DIR / "m2_run.json").read_text(encoding="utf-8"))
    data = sprt.training_scores(scores, split)
    model = sprt.fit_gaussians(data["target"], data["impostor"],
                               per_index=run["density_model"] != "pooled")
    assert np.allclose(model.mu.ravel(), np.ravel(run["gaussians_primary"]["mu"]))
    t = run["tuned"]["primary"]
    return sprt.SPRTPolicy(model, t["alpha"], t["beta"], label="SPRT (pooled)")


def hysteresis_vec(cs: np.ndarray, lo: float, hi: float, final: float):
    """policies.Hysteresis, vectorised. Running mean in float32, as the env computes it."""
    n = len(cs)
    accepted = np.zeros(n, bool)
    chunks = np.full(n, K, np.int64)
    live = np.ones(n, bool)
    for k in range(1, K + 1):
        mean = np.mean(cs[:, :k], axis=1).astype(np.float32).astype(np.float64)
        if k == K:
            accepted[live] = mean[live] >= final
            break
        acc = live & (mean >= hi)
        rej = live & ~acc & (mean <= lo)
        accepted[acc] = True
        chunks[acc | rej] = k
        live &= ~(acc | rej)
    return accepted, chunks


def sweep_frame(rows, decide, pool) -> pd.DataFrame:
    labels = pool.is_genuine.astype(int)
    out = []
    for r in rows:
        acc, ch = decide(r)
        d = m.decision_metrics(acc, labels, ch, config.CHUNK_SECONDS, K)
        out.append({**r, "heldout_far": d["far"]["rate"], "heldout_frr": d["frr"]["rate"],
                    "heldout_balanced_error": 1 - d["balanced_accuracy"],
                    "heldout_mean_seconds": d["mean_seconds"]})
    return pd.DataFrame(out)


def score_shift(lib_train: dict, lib_eval: p6_env.EpisodePool, vox_pool) -> pd.DataFrame:
    rows = []
    sets = [("LibriSpeech training split", lib_train["target"], lib_train["impostor"]),
            ("LibriSpeech held-out pool", lib_eval.chunk_scores[lib_eval.is_genuine],
             lib_eval.chunk_scores[~lib_eval.is_genuine]),
            ("VoxCeleb1-O (test file at least 5 s)", vox_pool.chunk_scores[vox_pool.is_genuine],
             vox_pool.chunk_scores[~vox_pool.is_genuine])]
    for name, t, i in sets:
        for c in list(range(K)) + ["all"]:
            tt = t.ravel() if c == "all" else t[:, c]
            ii = i.ravel() if c == "all" else i[:, c]
            rows.append({"data": name, "chunk": "pooled" if c == "all" else c + 1,
                         "target_mean": float(tt.mean()), "target_sd": float(tt.std()),
                         "impostor_mean": float(ii.mean()), "impostor_sd": float(ii.std()),
                         "d_prime": float((tt.mean() - ii.mean())
                                          / np.sqrt((tt.var() + ii.var()) / 2))})
    return pd.DataFrame(rows)


def stopping_figure(lib_seq: pd.DataFrame, vox_seq: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = ["PPO seed 11", "PPO seed 22", "PPO seed 33", "SPRT (pooled)",
             "hysteresis (hand-tuned, 3 constants)", "per-chunk (hand-tuned, 10 constants)"]
    short_names = ["PPO 11", "PPO 22", "PPO 33", "SPRT", "hand-tuned", "per-chunk"]
    greys = ["#0b0b0b", "#52514e", "#8a8984", "#b5b4ae", "#e2e1dc"]
    hatches = ["", "//", "", "\\\\", ""]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8), facecolor="white", sharey=True)
    for ax, frame, title in ((axes[0], lib_seq, "LibriSpeech held-out pool"),
                             (axes[1], vox_seq, "VoxCeleb1-O, frozen policies")):
        left = np.zeros(len(names))
        for k in range(1, K + 1):
            vals = []
            for n in names:
                r = frame[frame.system == n].iloc[0]
                total = sum(float(r[f"stopped_at_{j}"]) for j in range(1, K + 1))
                vals.append(100 * float(r[f"stopped_at_{k}"]) / total)
            ax.barh(range(len(names)), vals, left=left, color=greys[k - 1], hatch=hatches[k - 1],
                    edgecolor="#0b0b0b", linewidth=0.5, label=f"chunk {k}")
            left += vals
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(short_names, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel(f"Trials decided at each chunk (%)\n{title}", fontsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    handles, labels_ = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels_, fontsize=7, frameon=False, loc="lower center", ncol=K,
               title="decided at", title_fontsize=7)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return fig


def main(argv: list[str] | None = None) -> int:
    t0 = time.perf_counter()
    p9_common.check_caches_on_f()
    p9_common.ensure_dirs()
    print("=" * 70)
    print("PHASE 9 M5: VOXCELEB1-O DURATION AND SEQUENTIAL EVALUATION")
    print("=" * 70)

    trials = vox.load_trials("cleaned")
    labels_all = trials["label"].to_numpy()
    sc = trial_scores(trials)
    n_all = len(trials)
    nch = sc["pytorch"]["n_chunks"]
    assert np.array_equal(nch, sc["onnx_fp16"]["n_chunks"])
    affected = {k: int((nch < k).sum()) for k in range(1, K + 1)}
    print(f"\n    trials whose test file is shorter than k s: {affected}")

    print("\n[1] duration (6.3)")
    dur = pd.DataFrame(duration_rows(sc, trials))
    p9_common.write_table(
        dur, "p9_voxceleb_duration",
        "VoxCeleb1-O cleaned list. Enrolment side: full utterance (ONNX fp16: first 12 s). "
        "Test side: first k seconds via the chunking code. 'all trials long enough' drops "
        "trials whose test file is shorter than k s (count in trials_excluded_too_short); "
        "'test file at least 5 s' is one common trial set for every k. 95% intervals: "
        f"bootstrap over the 40 enrolment speakers, {p9_common.N_BOOTSTRAP} resamples, "
        f"seed {p9_common.SEED_BOOTSTRAP}.")
    p9_common.save_figure(duration_figure(dur), "p9_eer_vs_duration_voxceleb")

    print("\n[2] sequential, zero-shot (6.4)")
    common = nch >= K
    t_common = trials[common].reset_index(drop=True)
    spk_ids = sorted(t_common["enrol_speaker"].unique())
    pool = p6_env.EpisodePool(
        chunk_scores=sc["pytorch"]["chunk"][common].astype(np.float32),
        is_genuine=t_common["label"].to_numpy().astype(bool),
        speaker_index=t_common["enrol_speaker"].map({s: i for i, s in enumerate(spk_ids)}).to_numpy())
    print(f"    {pool.describe()}")

    scores = p5_chunks.load_scores()
    split = p6_env.build_rl_split(scores, save=False)
    train_pool = p6_env.make_train_pool(scores, split)
    lib_eval = p6_env.make_eval_pool(scores, split)
    systems, _ = lib.decision_systems(train_pool)
    sprt_policy = frozen_sprt(scores, split)
    systems = systems[:5] + [("SPRT (pooled)", "sprt", sprt_policy)] + systems[5:]

    decisions = lib.run_decisions(systems, scores, split, pool)
    episodes = {name: policies.run_episodes(pol, scores, split, pool)
                for name, kind, pol in systems if kind in ("ppo", "rule", "sprt")}
    seq = pd.DataFrame(lib.decision_rows(decisions))
    rewards = {name: policies._balanced_reward(pool, ep["accepted"], ep["chunks"])
               for name, ep in episodes.items()}
    seq["mean_reward_balanced"] = seq["system"].map(rewards)
    p9_common.write_table(
        seq, "p9_voxceleb_sequential",
        f"VoxCeleb1-O cleaned list, trials whose test file is at least 5 s "
        f"({len(pool)} of {n_all}: {int(pool.is_genuine.sum())} target, "
        f"{int((~pool.is_genuine).sum())} impostor). Every policy frozen as trained or tuned "
        "on LibriSpeech; nothing refitted. PyTorch chunk scores against the full enrolment "
        "utterance. Reliability: fewer than 30 errors is flagged unreliable.")
    for _, r in seq.iterrows():
        if r["kind"] == "ppo summary":
            continue
        print(f"    {r.system:<40} bal acc {r.balanced_accuracy_pct:6.2f}%  FAR {r.far_pct:6.2f}% "
              f"({int(r.fa_errors)})  FRR {r.frr_pct:6.2f}% ({int(r.fr_errors)})  {r.mean_seconds:.3f} s")

    labels = pool.is_genuine.astype(int)
    diffs = []
    pairs = [(f"PPO seed {s}", "hysteresis (hand-tuned, 3 constants)") for s in PPO_SEEDS]
    pairs += [("SPRT (pooled)", f"PPO seed {s}") for s in PPO_SEEDS]
    pairs += [("SPRT (pooled)", "hysteresis (hand-tuned, 3 constants)")]
    for a, b in pairs:
        r = sprt.paired_bootstrap(episodes[a], episodes[b], labels, pool.speaker_index,
                                  p9_common.N_BOOTSTRAP, p9_common.SEED_BOOTSTRAP)
        diffs.append({"comparison": f"{a} minus {b}",
                      "d_balanced_accuracy_pp": r["d_balanced_accuracy_pp"],
                      "ci_low_pp": r["d_balanced_accuracy_ci_pp"][0],
                      "ci_high_pp": r["d_balanced_accuracy_ci_pp"][1],
                      "d_audio_s": r["d_audio_s"], "audio_ci_low_s": r["d_audio_ci_s"][0],
                      "audio_ci_high_s": r["d_audio_ci_s"][1]})
    diff_df = pd.DataFrame(diffs)
    p9_common.write_table(
        diff_df, "p9_voxceleb_paired_differences",
        "Paired differences on the same VoxCeleb1-O trials (test file at least 5 s). 95% "
        f"bootstrap over the 40 enrolment speakers, {p9_common.N_BOOTSTRAP} resamples, "
        f"seed {p9_common.SEED_BOOTSTRAP}.")
    print("\n    paired differences, 95% interval over enrolment speakers")
    for _, r in diff_df.iterrows():
        print(f"    {r.comparison:<52} accuracy {r.d_balanced_accuracy_pp:+.2f} pp "
              f"[{r.ci_low_pp:+.2f}, {r.ci_high_pp:+.2f}]  audio {r.d_audio_s:+.3f} s "
              f"[{r.audio_ci_low_s:+.3f}, {r.audio_ci_high_s:+.3f}]")

    print("\n[3] score shift, LibriSpeech against VoxCeleb")
    shift = score_shift(sprt.training_scores(scores, split), lib_eval, pool)
    p9_common.write_table(
        shift, "p9_score_shift_librispeech_voxceleb",
        "Per-chunk cosine scores. d' = (target mean - impostor mean) / sqrt of the mean of "
        "the two variances: how far apart the two groups sit, in standard deviations.")
    print(shift[shift.chunk == "pooled"].to_string(index=False))

    print("\n[4] trade-off sweeps on VoxCeleb (curves only, nothing chosen from them)")
    hyst = next(p for n, k, p in systems if n.startswith("hysteresis"))
    acc_v, ch_v = hysteresis_vec(pool.chunk_scores, hyst.lo, hyst.hi, hyst.final)
    ep_h = episodes["hysteresis (hand-tuned, 3 constants)"]
    assert np.array_equal(acc_v, ep_h["accepted"]) and np.array_equal(ch_v, ep_h["chunks"]), \
        "vectorised hand-tuned rule disagrees with the harness"
    acc_s, ch_s = sprt.simulate(sprt_policy.model.llr(pool.chunk_scores), sprt_policy.upper,
                                sprt_policy.lower)
    ep_s = episodes["SPRT (pooled)"]
    assert np.array_equal(acc_s, ep_s["accepted"]) and np.array_equal(ch_s, ep_s["chunks"]), \
        "vectorised SPRT disagrees with the harness"
    print("    vectorised rules match the harness exactly at the frozen operating points")
    sprt_rows = [{"alpha": float(a), "beta": float(b)} for a in sprt.GRID for b in sprt.GRID
                 if a + b < 1]
    sprt_sweep = sweep_frame(
        sprt_rows, lambda r: sprt.simulate(sprt_policy.model.llr(pool.chunk_scores),
                                           *sprt.wald_thresholds(r["alpha"], r["beta"])), pool)
    lows = np.linspace(pool.chunk_scores.min(), pool.chunk_scores.max(), sprt.GRID_N)
    hyst_rows = [{"lo": float(lo), "hi": float(hi)} for lo in lows for hi in lows if hi >= lo]
    hyst_sweep = sweep_frame(hyst_rows,
                             lambda r: hysteresis_vec(pool.chunk_scores, r["lo"], r["hi"],
                                                      hyst.final), pool)
    sprt_sweep.to_csv(p9_common.TABLES_DIR / "p9_sweep_sprt_voxceleb.csv", index=False)
    hyst_sweep.to_csv(p9_common.TABLES_DIR / "p9_sweep_hysteresis_voxceleb.csv", index=False)

    def pt(name):
        d = decisions[name]
        return (d["mean_seconds"], 100 * (1 - d["balanced_accuracy"]))
    points = {"fixed": [pt(f"fixed threshold, k={k}") for k in range(1, K + 1)],
              "ppo": [pt(f"PPO seed {s}") for s in PPO_SEEDS],
              "hyst": pt("hysteresis (hand-tuned, 3 constants)"),
              "perk": pt("per-chunk (hand-tuned, 10 constants)"),
              "sprt": pt("SPRT (pooled)")}
    points["ppo_mean"] = (float(np.mean([x for x, _ in points["ppo"]])),
                          float(np.mean([y for _, y in points["ppo"]])))
    ymax = max(y for _, y in points["fixed"] + points["ppo"]
               + [points["hyst"], points["perk"], points["sprt"]])
    sprt.tradeoff_figure(sprt_sweep, hyst_sweep, points, name="p9_tradeoff_voxceleb",
                         ylim=float(np.ceil(ymax * 1.15)), tuned_on="LibriSpeech")

    # Same systems on the LibriSpeech held-out pool, for the side-by-side
    # stopping figure (3,200 trials, seconds to run, identical to M1 and M2).
    lib_seq = pd.DataFrame(lib.decision_rows(lib.run_decisions(systems, scores, split, lib_eval)))
    p9_common.save_figure(stopping_figure(lib_seq, seq), "p9_stopping_chunks")

    run = {"trials_total": n_all, "trials_test_shorter_than_k": affected,
           "sequential_trials": len(pool), "sequential_target": int(pool.is_genuine.sum()),
           "sequential_impostor": int((~pool.is_genuine).sum()),
           "enrolment_speakers": len(spk_ids),
           "frozen_sprt": {"alpha": sprt_policy.alpha, "beta": sprt_policy.beta,
                           "upper_A": sprt_policy.upper, "lower_B": sprt_policy.lower},
           "frozen_hysteresis": {"lo": hyst.lo, "hi": hyst.hi, "final": hyst.final},
           "minutes": (time.perf_counter() - t0) / 60}
    (p9_common.PHASE9_DIR / "m5_run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    p9_common.write_environment("environment_m5.json")
    print(f"\ndone in {run['minutes']:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
