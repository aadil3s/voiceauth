"""Phase 9, M1: the LibriSpeech results re-reported with the Phase 9 metrics.

    python -m src.p9_librispeech
    python -m src.p9_librispeech --recompute     re-embed instead of using the cache

WHAT THIS DOES, IN ORDER
------------------------
1. CONSISTENCY CHECK. Re-runs every Phase 7 decision system -- the three PPO
   seeds, the hand-tuned rule, the per-chunk rule and the fixed-threshold
   rules -- on the stored Phase 5 chunk scores, and compares balanced accuracy,
   FAR, FRR and mean audio with the numbers Phase 7 published. Nothing is
   retrained: the PPO models are loaded from disk, and the rules are re-tuned
   by the same deterministic code on the same training split. If anything
   disagrees, the script stops (PRD section 8, stop condition 2).

2. SEQUENTIAL SYSTEMS. Their single operating point on the 3,200-trial
   held-out pool: FAR and FRR with error counts and reliability flags,
   balanced accuracy, mean audio, and the distribution of stopping chunks.

3. SCORE-BASED SYSTEMS on the same 3,200 trials, in three families:
     chunk average, k = 1..5   the mean of k separate one-second chunk scores.
                               This is exactly what the sequential systems see,
                               and what the fixed-threshold rules threshold.
     single embedding, k s     one embedding of the first k seconds, the way the
                               short-utterance literature measures duration.
     full utterance            one embedding of the whole test utterance.
   For each: EER, minDCF at P_target 0.01 and 0.05, FRR at FAR 1% and 0.1%,
   and 95% bootstrap intervals for EER and minDCF, resampled by enrolled
   speaker (10 clusters).

4. PHASE 4, ALL 30 SPEAKERS. The Phase 4 numbers (one embedding of 1 s and of
   5 s, every enrolled speaker against all 1,000 impostor utterances) with the
   new metrics added, labelled separately because that is a different, larger
   trial set. Its pooled EER is checked against Phase 4 as well.

THE TRIAL SET
-------------
The held-out pool is the one every Phase 7 policy was scored on: the 10
enrolled speakers held out from training, each with 20 genuine trials, and the
300 held-out impostor utterances scored against each of those 10 templates.
200 target and 3,000 impostor trials. Templates are the Phase 5 ones: the mean
of 10 five-second enrolment embeddings per speaker.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from . import (audio, config, encoder, p5_chunks, p6_env, p7_eval, p7c_perk_baseline,
               p9_common, p9_metrics as m, policies)
from .p7_train import PPO_SEEDS

SINGLE_SECONDS = (1, 2, 3, 4, 5)
EMBED_BATCH = 16
TOL_PCT = 0.005          # "to rounding": half of the last published decimal (0.01 pp)
TOL_CHUNKS = 0.0005      # half of the last published decimal (0.001 chunks)


# ---------------------------------------------------------------------------
# the held-out pool and its files
# ---------------------------------------------------------------------------

def speaker_of(rel: str) -> str:
    """Speaker id from a path relative to data/librispeech."""
    return rel.replace("\\", "/").split("/")[2]


def held_out_files(scores: dict, split: p6_env.RLSplit) -> dict:
    """The audio files behind every held-out trial, in eval-pool order.

    The Phase 5 caches store their file lists, in exactly the order the score
    tables were built from, so the files are read from there rather than
    reconstructed. The mapping is then proved by recomputing the stored chunk
    scores from the cached chunk embeddings.
    """
    gen = np.load(p5_chunks.CHUNK_CACHE["genuine"], allow_pickle=False)
    imp = np.load(p5_chunks.CHUNK_CACHE["impostor"], allow_pickle=False)
    gen_files, imp_files = [str(f) for f in gen["files"]], [str(f) for f in imp["files"]]
    gen_owner = np.array([speaker_of(f) for f in gen_files])

    templates = scores["templates"]
    for si, spk in enumerate(scores["speakers"]):
        mine = gen["emb"][gen_owner == spk]
        if not np.allclose(mine @ templates[si], scores["genuine_scores"][si], atol=1e-5):
            raise AssertionError(f"genuine file mapping broken for speaker {spk}")
    if not np.allclose(np.einsum("nkd,sd->snk", imp["emb"], templates),
                       scores["impostor_scores"], atol=1e-5):
        raise AssertionError("impostor file mapping broken")

    genuine = {int(s): [f for f, o in zip(gen_files, gen_owner)
                        if o == scores["speakers"][s]] for s in split.eval_speakers}
    impostor = [imp_files[i] for i in split.eval_impostors]
    return {"genuine": genuine, "impostor": impostor}


# ---------------------------------------------------------------------------
# step 1-2: decision systems and the consistency check
# ---------------------------------------------------------------------------

def decision_systems(train_pool: p6_env.EpisodePool) -> tuple[list, dict]:
    """Every Phase 7 decision system, rebuilt by the Phase 7 code."""
    baselines, tuning = policies.build_baselines(train_pool)
    hyst = next(p for p in baselines if isinstance(p, policies.Hysteresis))

    fixed = []
    for k in range(1, config.MAX_CHUNKS + 1):
        t, _ = policies.tune_fixed_k(train_pool, k)
        fixed.append(policies.FixedK(k, t, label=f"fixed threshold, k={k}"))
    # The rebuilt k=1, k=5 and best-k thresholds must be the published ones.
    by_k = {f.k: f.threshold for f in fixed}
    assert by_k[1] == tuning["threshold_k1"] and by_k[config.MAX_CHUNKS] == tuning["threshold_kmax"]
    assert by_k[tuning["best_k"]] == tuning["threshold_best_k"]

    systems = [(f"PPO seed {s}", "ppo", p7_eval.PPOPolicy(p7_eval.load_model(s), s))
               for s in PPO_SEEDS]
    systems += [("hysteresis (hand-tuned, 3 constants)", "rule", hyst),
                ("per-chunk (hand-tuned, 10 constants)", "rule",
                 p7c_perk_baseline.tuned_policy(train_pool))]
    systems += [(f.name, "fixed", f) for f in fixed]
    return systems, tuning


def run_decisions(systems, scores, split, eval_pool) -> dict[str, dict]:
    out = {}
    for name, kind, policy in systems:
        ep = policies.run_episodes(policy, scores, split, eval_pool)
        if not np.array_equal(ep["genuine"], eval_pool.is_genuine):
            raise AssertionError(f"{name}: episodes replayed out of order")
        out[name] = {"kind": kind,
                     **m.decision_metrics(ep["accepted"], ep["genuine"].astype(int),
                                          ep["chunks"], config.CHUNK_SECONDS,
                                          config.MAX_CHUNKS)}
    return out


def consistency_check(decisions: dict[str, dict]) -> pd.DataFrame:
    """Compare with the published Phase 7 / 7c tables. Every row must match."""
    t = config.TABLES_DIR
    ppo = pd.read_csv(t / "p7_ppo_eval.csv")
    demo = pd.read_csv(t / "demo_policy_comparison.csv")
    perk = pd.read_csv(t / "p7c_perk_eval.csv")

    expected: dict[str, tuple[pd.Series, str]] = {}
    for s in PPO_SEEDS:
        expected[f"PPO seed {s}"] = (ppo[ppo.seed.astype(str) == str(s)].iloc[0],
                                     "p7_ppo_eval.csv")
    named = {"hysteresis (hand-tuned, 3 constants)": "hysteresis (hand-tuned, 3 constants)",
             "fixed threshold, k=1": "fixed threshold, first chunk only",
             "fixed threshold, k=2": "fixed threshold, best k=2",
             "fixed threshold, k=5": "fixed threshold, all 5 chunks"}
    for ours, theirs in named.items():
        expected[ours] = (demo[demo.policy == theirs].iloc[0], "demo_policy_comparison.csv")
    expected["per-chunk (hand-tuned, 10 constants)"] = (perk.iloc[0], "p7c_perk_eval.csv")

    rows = []
    for name, (ref, source) in expected.items():
        d = decisions[name]
        for metric, ours, theirs, tol in (
                ("balanced accuracy (%)", 100 * d["balanced_accuracy"],
                 ref["balanced_accuracy_pct"], TOL_PCT),
                ("FAR (%)", 100 * d["far"]["rate"], ref["far_pct"], TOL_PCT),
                ("FRR (%)", 100 * d["frr"]["rate"], ref["frr_pct"], TOL_PCT),
                ("mean audio (chunks)", d["mean_chunks"], ref["mean_chunks"], TOL_CHUNKS)):
            diff = abs(float(ours) - float(theirs))
            rows.append({"system": name, "metric": metric, "published": float(theirs),
                         "recomputed": float(ours), "abs_difference": diff,
                         "tolerance": tol, "match": diff <= tol, "source": source})

    # PPO mean of seeds against its published row as well.
    ppo_rows = [decisions[f"PPO seed {s}"] for s in PPO_SEEDS]
    ref = ppo[ppo.seed.astype(str) == "mean of seeds"].iloc[0]
    for metric, ours, theirs, tol in (
            ("balanced accuracy (%)",
             100 * np.mean([d["balanced_accuracy"] for d in ppo_rows]),
             ref["balanced_accuracy_pct"], TOL_PCT),
            ("mean audio (chunks)", np.mean([d["mean_chunks"] for d in ppo_rows]),
             ref["mean_chunks"], TOL_CHUNKS)):
        diff = abs(float(ours) - float(theirs))
        rows.append({"system": "PPO mean of 3 seeds", "metric": metric,
                     "published": float(theirs), "recomputed": float(ours),
                     "abs_difference": diff, "tolerance": tol, "match": diff <= tol,
                     "source": "p7_ppo_eval.csv"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# step 3: score-based systems
# ---------------------------------------------------------------------------

def embed_files(enc, rels: list[str], seconds: float | None, tag: str,
                recompute: bool) -> np.ndarray:
    """One embedding per file: the first `seconds`, or the whole file if None.

    Cached under data/embeddings/ with its file list, and discarded if the
    list changes, as the Phase 4 and 5 caches are.
    """
    label = "full" if seconds is None else f"{seconds:g}s"
    path = config.EMBED_DIR / f"p9_librispeech_{tag}_{label}.npz"
    if path.exists() and not recompute:
        cached = np.load(path, allow_pickle=False)
        if list(cached["files"]) == rels:
            return cached["emb"]

    out = np.zeros((len(rels), config.EMBEDDING_DIM), dtype=np.float32)
    durations = np.zeros(len(rels))
    if seconds is None:
        for i, rel in enumerate(rels):
            wav = audio.load_audio(config.LIBRISPEECH_DIR / rel)
            durations[i] = len(wav) / config.SAMPLE_RATE
            out[i] = enc.embed_one(wav)
            print(f"\r    {tag:<8} {label:<5} {i + 1:4d}/{len(rels)}", end="", flush=True)
    else:
        n = int(seconds * config.SAMPLE_RATE)
        for start in range(0, len(rels), EMBED_BATCH):
            batch = []
            for rel in rels[start:start + EMBED_BATCH]:
                wav = audio.load_audio(config.LIBRISPEECH_DIR / rel, max_seconds=seconds)
                if len(wav) < n:
                    raise ValueError(f"{rel} is shorter than {seconds} s")
                batch.append(wav[:n])
            out[start:start + len(batch)] = enc.embed_batch(batch)
            durations[start:start + len(batch)] = seconds
            print(f"\r    {tag:<8} {label:<5} {start + len(batch):4d}/{len(rels)}",
                  end="", flush=True)
    print()
    config.EMBED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(path, files=np.array(rels), emb=out, seconds=durations)
    return out


def score_systems(scores: dict, split, eval_pool, files: dict,
                  recompute: bool) -> tuple[dict, dict]:
    """Per-trial scores for every score-based system, in eval-pool order."""
    systems: dict[str, dict] = {}
    for k in range(1, config.MAX_CHUNKS + 1):
        systems[f"chunk average, k={k}"] = {
            "family": "chunk average", "seconds": float(k),
            "scores": eval_pool.chunk_scores[:, :k].mean(axis=1)}

    enc = encoder.FrozenSpeakerEncoder()
    assert enc.n_parameters(trainable_only=True) == 0, "encoder is not frozen"
    templates = scores["templates"]
    gen_rels = [f for s in split.eval_speakers for f in files["genuine"][int(s)]]
    imp_rels = files["impostor"]
    n_g = config.N_GENUINE_TRIALS

    durations = {}
    print("  embedding the held-out utterances (cached after the first run)")
    for seconds in list(SINGLE_SECONDS) + [None]:
        g = embed_files(enc, gen_rels, seconds, "genuine", recompute)
        i = embed_files(enc, imp_rels, seconds, "impostor", recompute)
        parts = []
        for j, s in enumerate(split.eval_speakers):
            parts.append(g[j * n_g:(j + 1) * n_g] @ templates[s])
            parts.append(i @ templates[s])
        trial_scores = np.concatenate(parts)
        label = "full utterance" if seconds is None else f"single embedding, {seconds} s"
        if seconds is None:
            secs = np.concatenate([np.load(config.EMBED_DIR / f"p9_librispeech_{t}_full.npz")
                                   ["seconds"] for t in ("genuine", "impostor")])
            durations = {"min": float(secs.min()), "median": float(np.median(secs)),
                         "mean": float(secs.mean()), "max": float(secs.max())}
        systems[label] = {"family": "full utterance" if seconds is None else "single embedding",
                          "seconds": float("nan") if seconds is None else float(seconds),
                          "scores": trial_scores.astype(np.float64)}

    # Mapping check: one embedding of the first second is the same audio as
    # chunk 1, so its scores must reproduce the stored chunk-1 scores.
    diff = np.abs(systems["single embedding, 1 s"]["scores"] - eval_pool.chunk_scores[:, 0])
    if diff.max() > 1e-4:
        raise AssertionError(f"1 s single-embedding scores differ from chunk 1 by {diff.max():.2e}")
    return systems, {"max_abs_diff_1s_vs_chunk1": float(diff.max()), "full_seconds": durations}


def score_rows(systems: dict, labels: np.ndarray, clusters: np.ndarray) -> list[dict]:
    rows = []
    for name, sysd in systems.items():
        r = m.score_metrics(sysd["scores"], labels)
        ci = m.bootstrap_score_metrics(sysd["scores"], labels, clusters,
                                       p9_common.N_BOOTSTRAP, p9_common.SEED_BOOTSTRAP)
        row = {"system": name, "family": sysd["family"], "test_audio_s": sysd["seconds"],
               "n_target": r["n_target"], "n_impostor": r["n_impostor"],
               "eer_pct": 100 * r["eer"]["eer"],
               "eer_ci_low_pct": 100 * ci["eer"]["low"], "eer_ci_high_pct": 100 * ci["eer"]["high"]}
        for p in m.DEFAULT_P_TARGETS:
            row[f"min_dcf_p{p:g}"] = r["min_dcf"][p]["min_dcf"]
            row[f"min_dcf_p{p:g}_ci_low"] = ci[f"min_dcf_{p:g}"]["low"]
            row[f"min_dcf_p{p:g}_ci_high"] = ci[f"min_dcf_{p:g}"]["high"]
        for f in m.DEFAULT_FAR_TARGETS:
            x = r["frr_at_far"][f]
            key = f"far{f * 100:g}pct"
            row[f"frr_at_{key}_measurable"] = x["measurable"]
            if x["measurable"]:
                row[f"frr_at_{key}_pct"] = 100 * x["frr"]["rate"]
                row[f"frr_at_{key}_fr_errors"] = x["frr"]["errors"]
                row[f"frr_at_{key}_fa_errors"] = x["far"]["errors"]
                row[f"frr_at_{key}_frr_reliable"] = x["frr"]["reliable"]
                row[f"frr_at_{key}_far_reliable"] = x["far"]["reliable"]
            row[f"frr_at_{key}_note"] = x["note"]
        row["dcf_params"] = "C_miss=1, C_fa=1"
        row["ci"] = (f"95% percentile bootstrap, {ci['eer']['n_resamples']} resamples of "
                     f"{ci['eer']['n_clusters']} enrolled-speaker clusters, seed {ci['eer']['seed']}")
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# step 4: Phase 4, all 30 speakers
# ---------------------------------------------------------------------------

def phase4_all_speakers(scores: dict) -> list[dict]:
    templates, speakers = scores["templates"], scores["speakers"]
    p4 = pd.read_csv(config.TABLES_DIR / "p4_summary.csv")
    rows = []
    for seconds in (5, 1):
        g = np.load(config.EMBED_DIR / f"p4_genuine_{seconds}s.npz", allow_pickle=False)
        i = np.load(config.EMBED_DIR / f"p4_impostor_{seconds}s.npz", allow_pickle=False)
        owner = np.array([speaker_of(str(f)) for f in g["files"]])
        sc, lab, clu = [], [], []
        for si, spk in enumerate(speakers):
            gs = g["emb"][owner == spk] @ templates[si]
            ims = i["emb"] @ templates[si]
            sc += [gs, ims]
            lab += [np.ones(len(gs), int), np.zeros(len(ims), int)]
            clu += [np.full(len(gs) + len(ims), si)]
        sc, lab, clu = map(np.concatenate, (sc, lab, clu))
        r = m.score_metrics(sc, lab)
        ci = m.bootstrap_score_metrics(sc, lab, clu, p9_common.N_BOOTSTRAP,
                                       p9_common.SEED_BOOTSTRAP)
        published = float(p4[p4.duration_s == float(seconds)].pooled_eer_pct.iloc[0])
        row = {"system": f"single embedding, {seconds} s (Phase 4, all 30 speakers)",
               "n_target": r["n_target"], "n_impostor": r["n_impostor"],
               "eer_pct": 100 * r["eer"]["eer"], "phase4_published_eer_pct": published,
               "eer_matches_phase4": abs(100 * r["eer"]["eer"] - published) <= TOL_PCT,
               "eer_ci_low_pct": 100 * ci["eer"]["low"], "eer_ci_high_pct": 100 * ci["eer"]["high"]}
        for p in m.DEFAULT_P_TARGETS:
            row[f"min_dcf_p{p:g}"] = r["min_dcf"][p]["min_dcf"]
            row[f"min_dcf_p{p:g}_ci_low"] = ci[f"min_dcf_{p:g}"]["low"]
            row[f"min_dcf_p{p:g}_ci_high"] = ci[f"min_dcf_{p:g}"]["high"]
        for f in m.DEFAULT_FAR_TARGETS:
            x = r["frr_at_far"][f]
            key = f"far{f * 100:g}pct"
            row[f"frr_at_{key}_pct"] = 100 * x["frr"]["rate"] if x["measurable"] else np.nan
            row[f"frr_at_{key}_fr_errors"] = x["frr"]["errors"] if x["measurable"] else np.nan
            row[f"frr_at_{key}_fa_errors"] = x["far"]["errors"] if x["measurable"] else np.nan
            row[f"frr_at_{key}_note"] = x["note"]
        row["ci"] = f"95% bootstrap, {ci['eer']['n_resamples']} resamples of {ci['eer']['n_clusters']} speakers"
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------

def decision_rows(decisions: dict) -> list[dict]:
    rows = []
    for name, d in decisions.items():
        row = {"system": name, "kind": d["kind"],
               "balanced_accuracy_pct": 100 * d["balanced_accuracy"],
               "far_pct": 100 * d["far"]["rate"], "fa_errors": d["far"]["errors"],
               "n_impostor": d["n_impostor"], "far_reliable": d["far"]["reliable"],
               "frr_pct": 100 * d["frr"]["rate"], "fr_errors": d["frr"]["errors"],
               "n_target": d["n_target"], "frr_reliable": d["frr"]["reliable"],
               "mean_chunks": d["mean_chunks"], "mean_seconds": d["mean_seconds"]}
        for k, n in d["stopping_chunks"].items():
            row[f"stopped_at_{k}"] = n
        rows.append(row)

    ppo = [r for r in rows if r["kind"] == "ppo"]
    mean = {"system": "PPO mean of 3 seeds (+/- std in the std row)", "kind": "ppo summary"}
    std = {"system": "PPO std of 3 seeds", "kind": "ppo summary"}
    for key in ("balanced_accuracy_pct", "far_pct", "frr_pct", "mean_chunks", "mean_seconds"):
        vals = np.array([r[key] for r in ppo])
        mean[key], std[key] = float(vals.mean()), float(vals.std(ddof=1))
    return rows + [mean, std]


def fmt_ci(v, lo, hi, pct: bool) -> str:
    return f"{v:.2f} [{lo:.2f}, {hi:.2f}]" if pct else f"{v:.3f} [{lo:.3f}, {hi:.3f}]"


def compact_score_table(rows: list[dict]) -> pd.DataFrame:
    out = []
    for r in rows:
        def frr(key: str) -> str:
            if not r.get(f"frr_at_{key}_measurable", True) or pd.isna(r.get(f"frr_at_{key}_pct")):
                return "unmeasurable"
            flag = "" if (r[f"frr_at_{key}_frr_reliable"] and r[f"frr_at_{key}_far_reliable"]) \
                else " (unreliable)"
            return (f"{r[f'frr_at_{key}_pct']:.2f}% ({r[f'frr_at_{key}_fr_errors']}/"
                    f"{r['n_target']} FR, {r[f'frr_at_{key}_fa_errors']}/{r['n_impostor']} FA){flag}")
        out.append({
            "system": r["system"],
            "EER % [95% CI]": fmt_ci(r["eer_pct"], r["eer_ci_low_pct"], r["eer_ci_high_pct"], True),
            "minDCF P=0.01 [95% CI]": fmt_ci(r["min_dcf_p0.01"], r["min_dcf_p0.01_ci_low"],
                                             r["min_dcf_p0.01_ci_high"], False),
            "minDCF P=0.05 [95% CI]": fmt_ci(r["min_dcf_p0.05"], r["min_dcf_p0.05_ci_low"],
                                             r["min_dcf_p0.05_ci_high"], False),
            "FRR at FAR 1%": frr("far1pct"),
            "FRR at FAR 0.1%": frr("far0.1pct"),
        })
    return pd.DataFrame(out)


def compact_decision_table(rows: list[dict]) -> pd.DataFrame:
    out = []
    for r in rows:
        if r["kind"] == "ppo summary":
            continue
        out.append({
            "system": r["system"],
            "bal. acc. %": f"{r['balanced_accuracy_pct']:.2f}",
            "FAR": f"{r['far_pct']:.2f}% ({r['fa_errors']}/{r['n_impostor']})"
                   + ("" if r["far_reliable"] else " *"),
            "FRR": f"{r['frr_pct']:.2f}% ({r['fr_errors']}/{r['n_target']})"
                   + ("" if r["frr_reliable"] else " *"),
            "mean audio": f"{r['mean_seconds']:.3f} s",
            "stopped at 1/2/3/4/5": "/".join(str(r[f"stopped_at_{k}"]) for k in range(1, 6)),
        })
    mean = next(r for r in rows if r["system"].startswith("PPO mean"))
    std = next(r for r in rows if r["system"].startswith("PPO std"))
    out.insert(3, {"system": "PPO, mean +/- std of 3 seeds",
                   "bal. acc. %": f"{mean['balanced_accuracy_pct']:.2f} +/- {std['balanced_accuracy_pct']:.2f}",
                   "FAR": f"{mean['far_pct']:.2f}% +/- {std['far_pct']:.2f}",
                   "FRR": f"{mean['frr_pct']:.2f}% +/- {std['frr_pct']:.2f}",
                   "mean audio": f"{mean['mean_seconds']:.3f} +/- {std['mean_seconds']:.3f} s",
                   "stopped at 1/2/3/4/5": ""})
    return pd.DataFrame(out)


def main_comparison(score_rows_: list[dict], decision_rows_: list[dict]) -> pd.DataFrame:
    """PRD table 1 (M1 version; SPRT is added in M2)."""
    scores = {r["system"]: r for r in score_rows_}
    dec = {r["system"]: r for r in decision_rows_}
    mean = dec["PPO mean of 3 seeds (+/- std in the std row)"]
    std = dec["PPO std of 3 seeds"]
    rows = [{
        "method": "PPO (mean +/- std, 3 seeds)", "type": "sequential",
        "balanced_accuracy_pct": f"{mean['balanced_accuracy_pct']:.2f} +/- {std['balanced_accuracy_pct']:.2f}",
        "far_pct": f"{mean['far_pct']:.2f} +/- {std['far_pct']:.2f}",
        "frr_pct": f"{mean['frr_pct']:.2f} +/- {std['frr_pct']:.2f}",
        "mean_audio_s": f"{mean['mean_seconds']:.3f} +/- {std['mean_seconds']:.3f}",
        "eer_pct": "n/a (decides, does not score)", "min_dcf_p0.01": "n/a", "min_dcf_p0.05": "n/a"}]
    for name in ("hysteresis (hand-tuned, 3 constants)", "per-chunk (hand-tuned, 10 constants)"):
        d = dec[name]
        rows.append({"method": name, "type": "sequential",
                     "balanced_accuracy_pct": f"{d['balanced_accuracy_pct']:.2f}",
                     "far_pct": f"{d['far_pct']:.2f}", "frr_pct": f"{d['frr_pct']:.2f}",
                     "mean_audio_s": f"{d['mean_seconds']:.3f}",
                     "eer_pct": "n/a (decides, does not score)", "min_dcf_p0.01": "n/a",
                     "min_dcf_p0.05": "n/a"})
    rows.append({"method": "SPRT", "type": "sequential", "balanced_accuracy_pct": "added in M2",
                 "far_pct": "", "frr_pct": "", "mean_audio_s": "", "eer_pct": "",
                 "min_dcf_p0.01": "", "min_dcf_p0.05": ""})
    for k in range(1, config.MAX_CHUNKS + 1):
        d, s = dec[f"fixed threshold, k={k}"], scores[f"chunk average, k={k}"]
        rows.append({"method": f"fixed {k} chunk{'s' if k > 1 else ''}", "type": "fixed length",
                     "balanced_accuracy_pct": f"{d['balanced_accuracy_pct']:.2f}",
                     "far_pct": f"{d['far_pct']:.2f}", "frr_pct": f"{d['frr_pct']:.2f}",
                     "mean_audio_s": f"{d['mean_seconds']:.3f}",
                     "eer_pct": f"{s['eer_pct']:.2f}", "min_dcf_p0.01": f"{s['min_dcf_p0.01']:.3f}",
                     "min_dcf_p0.05": f"{s['min_dcf_p0.05']:.3f}"})
    f = scores["full utterance"]
    rows.append({"method": "full utterance", "type": "score only",
                 "balanced_accuracy_pct": "n/a (no tuned threshold)", "far_pct": "n/a",
                 "frr_pct": "n/a", "mean_audio_s": "full test utterance",
                 "eer_pct": f"{f['eer_pct']:.2f}", "min_dcf_p0.01": f"{f['min_dcf_p0.01']:.3f}",
                 "min_dcf_p0.05": f"{f['min_dcf_p0.05']:.3f}"})
    return fill_sprt_row(pd.DataFrame(rows))


SPRT_OPERATING_POINT = p9_common.TABLES_DIR / "p9_sprt_operating_point.csv"
MAIN_TABLE_NOTE = ("PRD table 1. Held-out pool: 10 enrolled speakers x (20 genuine + 300 impostor) "
                   "= 200 target and 3,000 impostor trials. EER and minDCF (C_miss = C_fa = 1) only "
                   "apply to systems that output a score; sequential systems decide and are given "
                   "by their operating point. Fixed-length rows: the decision columns are the "
                   "tuned threshold rule, the EER/minDCF columns the mean of k chunk scores.")


def fill_sprt_row(table: pd.DataFrame) -> pd.DataFrame:
    """Put the tuned SPRT's held-out operating point into the SPRT row, if M2 has run."""
    if not SPRT_OPERATING_POINT.exists():
        return table
    op = pd.read_csv(SPRT_OPERATING_POINT)
    r = op[op.role == "primary"].iloc[0]
    values = {"method": f"{r['system']}, alpha {r['alpha']:.3g}, beta {r['beta']:.3g}",
              "type": "sequential",
              "balanced_accuracy_pct": f"{r['balanced_accuracy_pct']:.2f}",
              "far_pct": f"{r['far_pct']:.2f}", "frr_pct": f"{r['frr_pct']:.2f}",
              "mean_audio_s": f"{r['mean_seconds']:.3f}",
              "eer_pct": "n/a (decides, does not score)", "min_dcf_p0.01": "n/a",
              "min_dcf_p0.05": "n/a"}
    table = table.copy()
    idx = table.index[table["method"].astype(str).str.startswith("SPRT")]
    for col, v in values.items():
        table.loc[idx, col] = v
    return table


def det_figure(systems: dict, labels, decisions: dict) -> tuple:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # A probit axis has no place for a rate of exactly 0, and every sequential
    # system here rejects 0 of the 200 genuine trials. Clipping them all onto
    # the bottom edge piles them on top of each other, so they get their own
    # strip under the DET axes instead, at their true FAR. Any system with a
    # non-zero FRR would be drawn in the main axes.
    floor = 0.0002
    fig, (ax, strip) = plt.subplots(
        2, 1, figsize=(6.6, 7.4), facecolor="white", sharex=True,
        gridspec_kw={"height_ratios": [5, 1.6], "hspace": 0.08})
    m.setup_det_axes(ax, floor_pct=0.02, ceiling_pct=50)
    ax.set_xlabel("")
    ax.tick_params(labelbottom=False)        # the strip below carries the FAR axis

    curves = [("chunk average, k=1", "1 chunk (1 s)", "#eb6834", (0, (6, 2))),
              ("chunk average, k=2", "2 chunks (2 s)", "#1baf7a", "-."),
              ("chunk average, k=3", "3 chunks (3 s)", "#2a78d6", ":"),
              ("chunk average, k=4", "4 chunks (4 s)", "#52514e", (0, (3, 1, 1, 1, 1, 1))),
              ("chunk average, k=5", "5 chunks (5 s)", "#4a3aa7", (0, (8, 2, 1, 2)))]
    for key, label, colour, style in curves:
        far, frr = m.det_curve(systems[key]["scores"], labels)
        ax.plot(m.probit(far, floor), m.probit(frr, floor), color=colour, linestyle=style,
                linewidth=1.6, label=f"{label}, EER {m.eer(systems[key]['scores'], labels)['eer']:.2%}")
    full_eer = m.eer(systems["full utterance"]["scores"], labels)["eer"]
    ax.text(0.985, 0.03,
            "\n".join([
                "Full utterance, one embedding:",
                f"EER {full_eer:.2%}, no errors at",
                "any threshold, so its curve",
                "lies on the axes, as do single",
                "embeddings of 3 s or more."]),
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5, color="#52514e")
    ax.legend(fontsize=7.5, frameon=False, loc="upper right",
              title="Fixed length, mean of k one-second chunk scores", title_fontsize=7.5)

    points = [("PPO seed 11", "o"), ("PPO seed 22", "s"), ("PPO seed 33", "^"),
              ("PPO mean", "*"),
              ("hysteresis (hand-tuned, 3 constants)", "D"),
              ("per-chunk (hand-tuned, 10 constants)", "P")]
    ppo = [decisions[f"PPO seed {s}"] for s in PPO_SEEDS]
    mean = {"far": {"rate": float(np.mean([d["far"]["rate"] for d in ppo]))},
            "frr": {"rate": float(np.mean([d["frr"]["rate"] for d in ppo]))},
            "mean_seconds": float(np.mean([d["mean_seconds"] for d in ppo]))}
    strip_rows = []
    for name, marker in points:
        d = mean if name == "PPO mean" else decisions[name]
        x, y = d["far"]["rate"], d["frr"]["rate"]
        label = f"{name.split(' (')[0]}  ({d['mean_seconds']:.2f} s)"
        style = dict(marker=marker, linestyle="none", markersize=13 if marker == "*" else 8,
                     markerfacecolor="#0b0b0b" if marker == "*" else "white",
                     markeredgecolor="#0b0b0b", markeredgewidth=1.4)
        if y > 0:
            ax.plot(m.probit(x, floor), m.probit(y, floor), label=label, **style)
        else:
            row = len(strip_rows)
            strip.plot(m.probit(x, floor), row, **style)
            strip_rows.append(label)

    strip.set_yticks(range(len(strip_rows)))
    strip.set_yticklabels(strip_rows, fontsize=7.5)
    strip.set_ylim(len(strip_rows) - 0.4, -0.6)
    strip.set_xlabel("False accept rate (%)")
    strip.grid(True, axis="x", color="#d8d7d2", linewidth=0.6)
    strip.set_axisbelow(True)
    for side in ("top", "right"):
        strip.spines[side].set_visible(False)
    strip.text(0.0, 1.02, "Sequential systems: one operating point each. All have FRR = 0 "
               "(0 of 200 genuine trials rejected).", transform=strip.transAxes,
               fontsize=7.5, color="#52514e", va="bottom")
    paths = p9_common.save_figure(fig, "p9_det_librispeech")
    plt.close(fig)
    return paths


# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 9 M1: LibriSpeech re-report.")
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args(argv)

    config.set_seeds()
    p9_common.ensure_dirs()
    caches = p9_common.check_caches_on_f()
    env_path = p9_common.write_environment()
    print("=" * 76)
    print("PHASE 9, M1: LIBRISPEECH RE-REPORT")
    print("=" * 76)
    print(f"caches on F:   {caches}")
    print(f"environment    {env_path}")

    scores = p5_chunks.load_scores()
    split = p6_env.build_rl_split(scores, save=False)
    train_pool = p6_env.make_train_pool(scores, split)
    eval_pool = p6_env.make_eval_pool(scores, split)
    assert len(eval_pool) == 3200 and int(eval_pool.is_genuine.sum()) == 200
    labels = eval_pool.is_genuine.astype(int)
    clusters = eval_pool.speaker_index
    print(f"held-out pool  {eval_pool.describe()}, "
          f"{len(np.unique(clusters))} enrolled-speaker clusters")

    # -- 1-2: decisions and the consistency check --------------------------
    print("\n[1] re-running the Phase 7 decision systems (nothing retrained)")
    systems, tuning = decision_systems(train_pool)
    decisions = run_decisions(systems, scores, split, eval_pool)
    check = consistency_check(decisions)
    p9_common.write_table(check, "p9_librispeech_consistency",
                          "Recomputed against the published Phase 7 / 7c numbers.")
    bad = check[~check.match]
    for _, r in check.iterrows():
        print(f"    {'OK ' if r.match else 'BAD'} {r.system:<40} {r.metric:<22} "
              f"published {r.published:9.4f}  recomputed {r.recomputed:9.4f}")
    if len(bad):
        print(f"\nSTOP (PRD section 8, condition 2): {len(bad)} value(s) do not match Phase 7.")
        return 1
    print(f"    all {len(check)} values match Phase 7 to rounding")

    # -- 3: score-based systems ---------------------------------------------
    print("\n[2] score-based systems on the same held-out trials")
    files = held_out_files(scores, split)
    score_sys, info = score_systems(scores, split, eval_pool, files, args.recompute)
    print(f"    1 s single-embedding scores reproduce stored chunk-1 scores "
          f"(max difference {info['max_abs_diff_1s_vs_chunk1']:.1e})")
    print(f"    full test utterances: {info['full_seconds']}")
    print(f"    bootstrap: {p9_common.N_BOOTSTRAP} resamples by enrolled speaker, "
          f"seed {p9_common.SEED_BOOTSTRAP}")
    srows = score_rows(score_sys, labels, clusters)
    drows = decision_rows(decisions)

    # -- 4: Phase 4, all 30 speakers -----------------------------------------
    print("\n[3] Phase 4 single-embedding numbers, all 30 speakers")
    p4rows = phase4_all_speakers(scores)
    for r in p4rows:
        print(f"    {r['system']:<52} EER {r['eer_pct']:.3f}% "
              f"(Phase 4 published {r['phase4_published_eer_pct']:.3f}%) "
              f"{'OK' if r['eer_matches_phase4'] else 'MISMATCH'}")
    if not all(r["eer_matches_phase4"] for r in p4rows):
        print("\nSTOP: Phase 4 pooled EER not reproduced.")
        return 1

    # -- output ------------------------------------------------------------
    note = ("Held-out pool: 10 enrolled speakers x (20 genuine + 300 impostor) = "
            "200 target and 3,000 impostor trials. minDCF with C_miss = C_fa = 1. "
            "Intervals: 95% percentile bootstrap, 1,000 resamples of the 10 enrolled "
            f"speakers, seed {p9_common.SEED_BOOTSTRAP}. 'unreliable' = fewer than 30 "
            "errors behind the rate (Doddington's rule of 30).")
    p9_common.write_table(pd.DataFrame(srows), "p9_librispeech_score_based_full")
    p9_common.write_table(compact_score_table(srows), "p9_librispeech_score_based", note)
    p9_common.write_table(pd.DataFrame(drows), "p9_librispeech_sequential_full")
    p9_common.write_table(compact_decision_table(drows), "p9_librispeech_sequential",
                          note.split(" minDCF")[0] + " * = fewer than 30 errors (unreliable).")
    p9_common.write_table(main_comparison(srows, drows), "p9_librispeech_main_comparison",
                          MAIN_TABLE_NOTE)
    p9_common.write_table(pd.DataFrame(p4rows), "p9_librispeech_phase4_all_speakers",
                          "Phase 4 trial set (all 30 enrolled speakers x 1,000 impostor "
                          "utterances), with the Phase 9 metrics added. A different, larger "
                          "trial set from the held-out pool above.")
    det_paths = det_figure(score_sys, labels, decisions)
    (p9_common.PHASE9_DIR / "m1_run.json").write_text(json.dumps({
        "held_out_pool": {"n_target": 200, "n_impostor": 3000, "clusters": 10},
        "tuning_thresholds": {k: v for k, v in tuning.items()},
        "checks": {"consistency_rows": int(len(check)), "all_match": True,
                   "max_abs_diff_1s_single_vs_chunk1": info["max_abs_diff_1s_vs_chunk1"]},
        "full_utterance_seconds": info["full_seconds"],
        "bootstrap": {"n": p9_common.N_BOOTSTRAP, "seed": p9_common.SEED_BOOTSTRAP,
                      "cluster": "enrolled speaker"},
    }, indent=2, default=float), encoding="utf-8")

    print("\n[4] tables and figure written to", p9_common.PHASE9_DIR)
    print(compact_score_table(srows).to_string(index=False))
    print()
    print(compact_decision_table(drows).to_string(index=False))
    print(f"\n    {det_paths[0].name}, {det_paths[1].name}")
    print("\n" + "=" * 76)
    print("M1 COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
