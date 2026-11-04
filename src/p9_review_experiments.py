"""Phase 9 M8: three experiments suggested by the literature review.

    python -m src.p9_review_experiments

No retraining: PPO is loaded from disk, every rule is tuned on the LibriSpeech
training split only, and everything runs on cached chunk scores.

1. Decision time per class. Mean, median and 95th-percentile seconds of audio,
   separately for genuine and impostor attempts, for every adaptive method.

2. A confidence-interval stopping rule in the spirit of Vogt and Sridharan
   (ICB 2009): after k chunks with running mean m, stop when the interval
   m +/- z * sigma / sqrt(k) lies wholly above (accept) or below (reject) a
   threshold t; at chunk 5, accept if m >= t. sigma is the within-utterance
   spread of chunk scores, measured once on the training split, so the band
   narrows as 1 / sqrt(k) exactly as a confidence interval does. (The observed
   spread cannot be used: after one chunk it is 0 and the rule would always
   stop.) t and z are tuned on the training split by the same reward as every
   other method.

3. Matched audio. Each rule family (hand-tuned, SPRT, confidence rule) is
   re-tuned on the training split to use no more audio than PPO does on the
   training split, choosing the most accurate configuration within that
   budget. Then all are compared with PPO at (nearly) the same audio.

Evaluated on three trial sets: the LibriSpeech held-out pool, VoxCeleb1-O
zero-shot (M5 common set) and VoxCeleb1-O recalibrated (M7 evaluation half,
impostor-statistics map). Outputs: results/phase9/tables/p9_review_*.csv and
results/phase9/m8_run.json. Nothing earlier is overwritten.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch.onnx  # noqa: F401  must load before speechbrain (see deploy/export_models.py)

from . import (config, p5_chunks, p6_env, p9_common, p9_librispeech as lib,
               p9_metrics as m, p9_sprt as sprt, p9_voxceleb as vox,
               p9_voxceleb_m5 as m5, p9_voxceleb_m7 as m7, policies)
from .p6_env import ACTION_ACCEPT, ACTION_REJECT, ACTION_REQUEST
from .p7_train import PPO_SEEDS

K = config.MAX_CHUNKS
GRID_N = policies.HYSTERESIS_N_GRID
Z_GRID = np.linspace(0.0, 5.0, GRID_N)


# ---------------------------------------------------------------------------
# the confidence-interval rule
# ---------------------------------------------------------------------------

@dataclass
class ConfidenceRule(policies.Policy):
    threshold: float
    z: float
    sigma: float
    label: str = "confidence-interval rule"

    @property
    def name(self) -> str:
        return self.label

    def act(self, obs: np.ndarray) -> int:
        mean = float(obs[0])
        k = int(round(float(obs[3]) * K))
        if k >= K:
            return ACTION_ACCEPT if mean >= self.threshold else ACTION_REJECT
        half = self.z * self.sigma / np.sqrt(k)
        if mean - half >= self.threshold:
            return ACTION_ACCEPT
        if mean + half <= self.threshold:
            return ACTION_REJECT
        return ACTION_REQUEST


def running_means(cs: np.ndarray) -> np.ndarray:
    """Running mean after each chunk, in float32 as the environment computes it."""
    return np.stack([np.mean(cs[:, :k], axis=1).astype(np.float32).astype(np.float64)
                     for k in range(1, K + 1)], axis=1)


def confidence_vec(means: np.ndarray, t: float, z: float, sigma: float):
    n = len(means)
    accepted = np.zeros(n, bool)
    chunks = np.full(n, K, np.int64)
    live = np.ones(n, bool)
    for k in range(1, K + 1):
        mk = means[:, k - 1]
        if k == K:
            accepted[live] = mk[live] >= t
            break
        half = z * sigma / np.sqrt(k)
        acc = live & (mk - half >= t)
        rej = live & ~acc & (mk + half <= t)
        accepted[acc] = True
        chunks[acc | rej] = k
        live &= ~(acc | rej)
    return accepted, chunks


def hysteresis_from_means(means: np.ndarray, lo: float, hi: float, final: float):
    n = len(means)
    accepted = np.zeros(n, bool)
    chunks = np.full(n, K, np.int64)
    live = np.ones(n, bool)
    for k in range(1, K + 1):
        mk = means[:, k - 1]
        if k == K:
            accepted[live] = mk[live] >= final
            break
        acc = live & (mk >= hi)
        rej = live & ~acc & (mk <= lo)
        accepted[acc] = True
        chunks[acc | rej] = k
        live &= ~(acc | rej)
    return accepted, chunks


def within_utterance_sigma(pool: p6_env.EpisodePool) -> float:
    """Within-trial sd of chunk scores, averaged over genuine and impostor 50/50."""
    v = pool.chunk_scores.var(axis=1, ddof=1)
    g = pool.is_genuine
    return float(np.sqrt((v[g].mean() + v[~g].mean()) / 2))


def balanced_accuracy(accepted, genuine) -> float:
    return float((accepted[genuine].mean() + (~accepted[~genuine]).mean()) / 2)


# ---------------------------------------------------------------------------
# grids, evaluated on the training split
# ---------------------------------------------------------------------------

def family_grid(train: p6_env.EpisodePool, hyst_final: float, sigma: float,
                sprt_model) -> pd.DataFrame:
    """Every configuration of the three rule families, scored on the training split."""
    means = running_means(train.chunk_scores)
    lo_s, hi_s = train.chunk_scores.min(), train.chunk_scores.max()
    rows = []
    for lo in np.linspace(lo_s, hi_s, GRID_N):
        for hi in np.linspace(lo_s, hi_s, GRID_N):
            if hi < lo:
                continue
            a, c = hysteresis_from_means(means, lo, hi, hyst_final)
            rows.append({"family": "hand-tuned rule", "p1": float(lo), "p2": float(hi), "a": a, "c": c})
    for t in np.linspace(lo_s, hi_s, GRID_N):
        for z in Z_GRID:
            a, c = confidence_vec(means, t, z, sigma)
            rows.append({"family": "confidence-interval rule", "p1": float(t), "p2": float(z), "a": a, "c": c})
    llr = sprt_model.llr(train.chunk_scores)
    for al in sprt.GRID:
        for be in sprt.GRID:
            if al + be >= 1:
                continue
            a, c = sprt.simulate(llr, *sprt.wald_thresholds(al, be))
            rows.append({"family": "SPRT", "p1": float(al), "p2": float(be), "a": a, "c": c})
    out = []
    for r in rows:
        out.append({"family": r["family"], "p1": r["p1"], "p2": r["p2"],
                    "train_reward": policies._balanced_reward(train, r["a"], r["c"]),
                    "train_balanced_accuracy": balanced_accuracy(r["a"], train.is_genuine),
                    "train_mean_chunks": float(r["c"].mean())})
    return pd.DataFrame(out)


def make_policy(family: str, p1: float, p2: float, hyst_final: float, sigma: float,
                sprt_model, label: str):
    if family == "hand-tuned rule":
        return policies.Hysteresis(p1, p2, hyst_final, label=label)
    if family == "confidence-interval rule":
        return ConfidenceRule(p1, p2, sigma, label=label)
    return sprt.SPRTPolicy(sprt_model, p1, p2, label=label)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def episodes_and_rows(systems, scores, split, pools) -> tuple[dict, list[dict], list[dict]]:
    eps, op_rows, time_rows = {}, [], []
    for pool_name, pool in pools.items():
        for name, pol in systems:
            ep = policies.run_episodes(pol, scores, split, pool)
            assert np.array_equal(ep["genuine"], pool.is_genuine)
            eps[(pool_name, name)] = ep
            d = m.decision_metrics(ep["accepted"], ep["genuine"].astype(int), ep["chunks"],
                                   config.CHUNK_SECONDS, K)
            op_rows.append({"trial_set": pool_name, "system": name,
                            "balanced_accuracy_pct": 100 * d["balanced_accuracy"],
                            "far_pct": 100 * d["far"]["rate"], "fa_errors": d["far"]["errors"],
                            "far_reliable": d["far"]["reliable"],
                            "frr_pct": 100 * d["frr"]["rate"], "fr_errors": d["frr"]["errors"],
                            "frr_reliable": d["frr"]["reliable"],
                            "mean_seconds": d["mean_seconds"],
                            "mean_reward_balanced": policies._balanced_reward(pool, ep["accepted"], ep["chunks"]),
                            "n_target": d["n_target"], "n_impostor": d["n_impostor"]})
            for cls, mask in (("genuine", ep["genuine"]), ("impostor", ~ep["genuine"])):
                sec = ep["chunks"][mask] * config.CHUNK_SECONDS
                time_rows.append({"trial_set": pool_name, "system": name, "attempts": cls,
                                  "n": int(mask.sum()), "mean_s": float(sec.mean()),
                                  "median_s": float(np.median(sec)),
                                  "p95_s": float(np.percentile(sec, 95)),
                                  "max_s": float(sec.max()),
                                  "share_decided_at_1s_pct": 100 * float((sec == 1).mean())})
    return eps, op_rows, time_rows


def main(argv: list[str] | None = None) -> int:
    t0 = time.perf_counter()
    p9_common.check_caches_on_f()
    print("=" * 70)
    print("PHASE 9 M8: LITERATURE-REVIEW EXPERIMENTS")
    print("=" * 70)

    scores = p5_chunks.load_scores()
    split = p6_env.build_rl_split(scores, save=False)
    train = p6_env.make_train_pool(scores, split)
    lib_eval = p6_env.make_eval_pool(scores, split)
    base, _ = lib.decision_systems(train)
    by_name = {n: p for n, k, p in base}
    hyst = by_name["hysteresis (hand-tuned, 3 constants)"]
    sprt_pol = m5.frozen_sprt(scores, split)

    # trial sets
    trials = vox.load_trials("cleaned")
    sc = m5.trial_scores(trials)
    common = sc["pytorch"]["n_chunks"] >= K
    t_common = trials[common].reset_index(drop=True)
    vox_cs = sc["pytorch"]["chunk"][common]
    vox_pool = m7.make_pool(vox_cs, t_common)
    t_common["test_speaker"] = t_common["test"].str.split("/").str[0]
    cal_spk, eval_spk = m7.speaker_halves(list(t_common["enrol_speaker"].unique()))
    in_cal = (t_common.enrol_speaker.isin(cal_spk) & t_common.test_speaker.isin(cal_spk)).to_numpy()
    in_eval = (t_common.enrol_speaker.isin(eval_spk) & t_common.test_speaker.isin(eval_spk)).to_numpy()
    lib_train = sprt.training_scores(scores, split)
    a_map, b_map = m7.fit_maps(vox_cs[in_cal], t_common.label.to_numpy()[in_cal] == 1,
                               lib_train["target"], lib_train["impostor"])["impostor statistics"]
    recal_pool = m7.make_pool(np.clip(a_map * vox_cs[in_eval] + b_map, -1, 1),
                              t_common[in_eval].reset_index(drop=True))
    pools = {"LibriSpeech held-out": lib_eval,
             "VoxCeleb1-O zero-shot": vox_pool,
             "VoxCeleb1-O recalibrated (eval half)": recal_pool}
    for n, p in pools.items():
        print(f"    {n:<40} {p.describe()}")

    # experiment 2: confidence-interval rule, tuned by the reward
    print("\n[1] tuning on the LibriSpeech training split")
    sigma = within_utterance_sigma(train)
    grid = family_grid(train, hyst.final, sigma, sprt_pol.model)
    print(f"    within-utterance sigma = {sigma:.4f};  {len(grid)} configurations")
    ci = grid[grid.family == "confidence-interval rule"].sort_values(
        ["train_reward", "train_mean_chunks"], ascending=[False, True]).iloc[0]
    ci_pol = ConfidenceRule(ci.p1, ci.p2, sigma, label="confidence-interval rule (reward-tuned)")
    print(f"    confidence rule, reward-tuned: t = {ci.p1:.4f}, z = {ci.p2:.2f}, "
          f"train reward {ci.train_reward:.4f}, train audio {ci.train_mean_chunks:.3f} s")
    # the vectorised grid must decide exactly as the policy does through the harness
    for pool_name, pool in pools.items():
        ep = policies.run_episodes(ci_pol, scores, split, pool)
        a, c = confidence_vec(running_means(pool.chunk_scores), ci.p1, ci.p2, sigma)
        assert np.array_equal(a, ep["accepted"]) and np.array_equal(c, ep["chunks"]), pool_name
    print("    vectorised confidence rule matches the harness on all three trial sets")

    # experiment 3: matched audio
    ppo_train_chunks = []
    for s in PPO_SEEDS:
        ep = policies.run_episodes(by_name[f"PPO seed {s}"], scores, split, train)
        ppo_train_chunks.append(float(ep["chunks"].mean()))
    budget = float(np.mean(ppo_train_chunks))
    print(f"    PPO audio on the training split: {ppo_train_chunks} -> budget {budget:.3f} s")
    matched = {}
    for fam in ("hand-tuned rule", "confidence-interval rule", "SPRT"):
        g = grid[(grid.family == fam) & (grid.train_mean_chunks <= budget + 1e-9)]
        best = g.sort_values(["train_balanced_accuracy", "train_mean_chunks"],
                             ascending=[False, True]).iloc[0]
        label = f"{fam}, matched to PPO audio"
        matched[label] = make_policy(fam, best.p1, best.p2, hyst.final, sigma, sprt_pol.model, label)
        print(f"    {label:<46} p = ({best.p1:.4g}, {best.p2:.4g})  train acc "
              f"{100 * best.train_balanced_accuracy:.2f}%  train audio {best.train_mean_chunks:.3f} s")
        matched[label]._train = best

    # evaluate everything
    print("\n[2] evaluating")
    systems = [(f"PPO seed {s}", by_name[f"PPO seed {s}"]) for s in PPO_SEEDS]
    systems += [("hand-tuned rule (reward-tuned)", hyst),
                ("per-chunk rule (reward-tuned)", by_name["per-chunk (hand-tuned, 10 constants)"]),
                ("SPRT (reward-tuned)", sprt_pol), (ci_pol.name, ci_pol)]
    systems += list(matched.items())
    eps, op_rows, time_rows = episodes_and_rows(systems, scores, split, pools)
    ops = pd.DataFrame(op_rows)
    for pool_name in pools:
        print(f"\n    {pool_name}")
        for _, r in ops[ops.trial_set == pool_name].iterrows():
            print(f"      {r.system:<44} {r.balanced_accuracy_pct:6.2f}%  FAR {r.far_pct:5.2f}%  "
                  f"FRR {r.frr_pct:5.2f}%  {r.mean_seconds:.3f} s")

    # paired differences against each PPO seed
    diffs = []
    others = [ci_pol.name] + list(matched)
    for pool_name, pool in pools.items():
        labels = pool.is_genuine.astype(int)
        for o in others:
            for s in PPO_SEEDS:
                d = sprt.paired_bootstrap(eps[(pool_name, o)], eps[(pool_name, f"PPO seed {s}")],
                                          labels, pool.speaker_index, p9_common.N_BOOTSTRAP,
                                          p9_common.SEED_BOOTSTRAP)
                diffs.append({"trial_set": pool_name, "comparison": f"{o} minus PPO seed {s}",
                              "d_balanced_accuracy_pp": d["d_balanced_accuracy_pp"],
                              "ci_low_pp": d["d_balanced_accuracy_ci_pp"][0],
                              "ci_high_pp": d["d_balanced_accuracy_ci_pp"][1],
                              "d_audio_s": d["d_audio_s"], "audio_ci_low_s": d["d_audio_ci_s"][0],
                              "audio_ci_high_s": d["d_audio_ci_s"][1]})
    diff_df = pd.DataFrame(diffs)

    note_sets = ("Trial sets: LibriSpeech held-out pool (200 target, 3,000 impostor); VoxCeleb1-O "
                 "zero-shot (27,536 trials, test file >= 5 s); VoxCeleb1-O recalibrated (M7 "
                 "evaluation half, impostor-statistics map; not the official protocol). All rules "
                 "tuned on the LibriSpeech training split only; PPO loaded, not retrained.")
    p9_common.write_table(ops, "p9_review_operating_points", note_sets)
    p9_common.write_table(pd.DataFrame(time_rows), "p9_review_decision_time",
                          "Seconds of audio per attempt, genuine and impostor separately. " + note_sets)
    p9_common.write_table(diff_df, "p9_review_paired_differences",
                          "Each new rule minus each PPO seed on the same trials; 95% paired bootstrap "
                          f"over enrolled speakers, {p9_common.N_BOOTSTRAP} resamples, seed "
                          f"{p9_common.SEED_BOOTSTRAP}. " + note_sets)
    grid.to_csv(p9_common.TABLES_DIR / "p9_review_training_grid.csv", index=False)

    run = {"sigma_within_utterance": sigma, "z_grid": [float(Z_GRID[0]), float(Z_GRID[-1]), GRID_N],
           "confidence_rule_reward_tuned": {"threshold": float(ci.p1), "z": float(ci.p2),
                                            "train_reward": float(ci.train_reward),
                                            "train_mean_chunks": float(ci.train_mean_chunks)},
           "ppo_train_mean_chunks_per_seed": ppo_train_chunks, "audio_budget_chunks": budget,
           "matched": {k: {"p1": float(v._train.p1), "p2": float(v._train.p2),
                           "train_balanced_accuracy": float(v._train.train_balanced_accuracy),
                           "train_mean_chunks": float(v._train.train_mean_chunks)}
                       for k, v in matched.items()},
           "matched_selection": "highest training balanced accuracy with training mean audio <= PPO's",
           "recalibration_map": {"a": a_map, "b": b_map},
           "minutes": (time.perf_counter() - t0) / 60}
    (p9_common.PHASE9_DIR / "m8_run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    print(f"\ndone in {run['minutes']:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
