"""Phase 10 (reviewer experiments E3, E4): evaluation on the LibriSpeech held-out pool.

    python -m src.p10_eval E3                      10 PPO seeds, original reward
    python -m src.p10_eval E4 --setting swapped     FA -2, FR -1
    python -m src.p10_eval E4 --setting security    FA -5, FR -1
    python -m src.p10_eval E4 --setting original    reference row, recomputed

Reward weights: the environment and policies._balanced_reward read
config.REWARD_FALSE_ACCEPT / REWARD_FALSE_REJECT at call time, so for a
setting they are set in config for the whole process (this file only; no
source file is edited). With the original weights this script reproduces the
published Phase 9 tuning (asserted).

Classical rules, tuned on the training split by the setting's reward, with the
existing Phase 7/9 code and grids:
  hand-tuned two-threshold rule   policies.tune_fixed_k(k=5) then tune_hysteresis
  truncated SPRT                  pooled Gaussian model (M2), sprt.tune
  confidence-interval rule        p9_review_experiments.family_grid (M8 selection)
  fixed length, best k            policies.choose_best_k
Outputs go to results/phase10/ only.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch.onnx  # noqa: F401  (same import order as the Phase 9 scripts)

from . import config, p5_chunks, p6_env, p7_eval, p9_common, policies
from . import p9_metrics as m
from . import p9_review_experiments as rev
from . import p9_sprt as sprt
from .p10_train import PHASE10_MODELS, PHASE10_RESULTS

K = config.MAX_CHUNKS
SETTINGS = {"original": (-1.0, -2.0), "swapped": (-2.0, -1.0), "security": (-5.0, -1.0)}
TAGS = {"original": "original", "swapped": "swapped_fa2_fr1", "security": "security_fa5_fr1"}
ORIGINAL_SEEDS = (11, 22, 33)
E3_NEW_SEEDS = (44, 55, 66, 77, 88, 99, 110)


def set_reward(fa: float, fr: float) -> None:
    config.REWARD_FALSE_ACCEPT = float(fa)
    config.REWARD_FALSE_REJECT = float(fr)


def load_ppo(setting: str, seed: int):
    from stable_baselines3 import PPO
    if setting == "original" and seed in ORIGINAL_SEEDS:
        path = p7_eval.model_path(seed)              # the published models, read only
    else:
        path = PHASE10_MODELS / TAGS[setting] / f"ppo_seed{seed}.zip"
    return p7_eval.PPOPolicy(PPO.load(str(path), device="cpu"), seed), str(path)


def tune_rules(train: p6_env.EpisodePool, scores, split) -> tuple[dict, dict]:
    """All classical rules, tuned on the training split by the CURRENT reward."""
    t5, r5 = policies.tune_fixed_k(train, K)
    lo, hi, rh = policies.tune_hysteresis(train, final_threshold=t5)
    hyst = policies.Hysteresis(lo, hi, t5, label="hand-tuned rule")
    best_k, tk, rk = policies.choose_best_k(train)
    fixed = policies.FixedK(best_k, tk, label=f"fixed length (best k={best_k})")

    data = sprt.training_scores(scores, split)
    model = sprt.fit_gaussians(data["target"], data["impostor"], per_index=False)
    best, _ = sprt.tune(train, model)
    sp = sprt.SPRTPolicy(model, best["alpha"], best["beta"], label="SPRT")

    sigma = rev.within_utterance_sigma(train)
    grid = rev.family_grid(train, t5, sigma, model)
    ci = grid[grid.family == "confidence-interval rule"].sort_values(
        ["train_reward", "train_mean_chunks"], ascending=[False, True]).iloc[0]
    conf = rev.ConfidenceRule(ci.p1, ci.p2, sigma, label="confidence rule")

    rules = {"hand-tuned rule": hyst, "SPRT": sp, "confidence rule": conf, fixed.name: fixed}
    tuning = {"fixed_k5_threshold": t5, "hand_tuned": {"lo": lo, "hi": hi, "final": t5, "train_reward": rh},
              "fixed_best": {"k": best_k, "threshold": tk, "train_reward": rk},
              "sprt": {k: float(v) for k, v in best.items()},
              "confidence": {"threshold": float(ci.p1), "z": float(ci.p2), "sigma": sigma,
                             "train_reward": float(ci.train_reward),
                             "train_mean_chunks": float(ci.train_mean_chunks)}}
    return rules, tuning, grid, (t5, sigma, model)


def check_original_tuning(tuning: dict) -> None:
    """With the original weights the tuning must equal what Phase 9 published."""
    m2 = json.loads((p9_common.PHASE9_DIR / "m2_run.json").read_text(encoding="utf-8"))
    m8 = json.loads((p9_common.PHASE9_DIR / "m8_run.json").read_text(encoding="utf-8"))
    assert np.isclose(tuning["sprt"]["alpha"], m2["tuned"]["primary"]["alpha"])
    assert np.isclose(tuning["sprt"]["beta"], m2["tuned"]["primary"]["beta"])
    assert np.isclose(tuning["confidence"]["threshold"], m8["confidence_rule_reward_tuned"]["threshold"])
    assert np.isclose(tuning["confidence"]["z"], m8["confidence_rule_reward_tuned"]["z"])


def op_row(name, ep, pool, kind, seed=None) -> dict:
    d = m.decision_metrics(ep["accepted"], ep["genuine"].astype(int), ep["chunks"],
                           config.CHUNK_SECONDS, K)
    g = ep["genuine"]
    return {"system": name, "kind": kind, "seed": seed,
            "balanced_accuracy_pct": 100 * d["balanced_accuracy"],
            "far_pct": 100 * d["far"]["rate"], "fa_errors": d["far"]["errors"],
            "far_reliable_30": d["far"]["reliable"],
            "frr_pct": 100 * d["frr"]["rate"], "fr_errors": d["frr"]["errors"],
            "frr_reliable_30": d["frr"]["reliable"],
            "mean_seconds": d["mean_seconds"],
            "p95_seconds": float(np.percentile(ep["chunks"], 95)) * config.CHUNK_SECONDS,
            "max_seconds": float(ep["chunks"].max()) * config.CHUNK_SECONDS,
            "mean_reward_balanced": float((ep["reward"][g].mean() + ep["reward"][~g].mean()) / 2),
            "n_target": d["n_target"], "n_impostor": d["n_impostor"]}


def bootstrap_mean_vs(ppo_eps: list[dict], other: dict, labels, clusters,
                      n=p9_common.N_BOOTSTRAP, seed=p9_common.SEED_BOOTSTRAP) -> dict:
    """(mean over PPO seeds) minus `other`, balanced accuracy and audio.

    Same resampling as p9_sprt.paired_bootstrap (enrolled speakers with
    replacement, same seed and count); within each resample the PPO value is
    the mean of the per-seed values on the identical resampled trials.
    """
    ids = np.unique(clusters)
    members = [np.flatnonzero(clusters == c) for c in ids]
    rng = np.random.default_rng(seed)

    def bal(acc, lab):
        t = lab == 1
        return ((acc[t]).mean() + (~acc[~t]).mean()) / 2

    def diff(idx):
        lab = labels[idx]
        pa = np.mean([bal(e["accepted"][idx], lab) for e in ppo_eps])
        pc = np.mean([e["chunks"][idx].mean() for e in ppo_eps])
        return pa - bal(other["accepted"][idx], lab), pc - other["chunks"][idx].mean()

    da, dc = [], []
    while len(da) < n:
        idx = np.concatenate([members[j] for j in rng.integers(len(ids), size=len(ids))])
        if labels[idx].min() == labels[idx].max():
            continue
        a, c = diff(idx)
        da.append(a)
        dc.append(c)
    pa, pc = diff(np.arange(len(labels)))
    s = config.CHUNK_SECONDS
    return {"d_balanced_accuracy_pp": 100 * pa,
            "acc_ci_low_pp": 100 * float(np.percentile(da, 2.5)),
            "acc_ci_high_pp": 100 * float(np.percentile(da, 97.5)),
            "d_audio_s": float(pc) * s,
            "audio_ci_low_s": float(np.percentile(dc, 2.5)) * s,
            "audio_ci_high_s": float(np.percentile(dc, 97.5)) * s,
            "n_resamples": n, "bootstrap_seed": seed, "n_clusters": int(len(ids))}


def summarise_ppo(rows: pd.DataFrame) -> dict:
    cols = ["balanced_accuracy_pct", "far_pct", "frr_pct", "fa_errors", "fr_errors",
            "mean_seconds", "p95_seconds", "max_seconds", "mean_reward_balanced"]
    out = {}
    for c in cols:
        v = rows[c].astype(float)
        out[c] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                  "min": float(v.min()), "max": float(v.max())}
    return out


def run(setting: str, seeds: tuple[int, ...], prefix: str) -> dict:
    t0 = time.perf_counter()
    p9_common.check_caches_on_f()
    PHASE10_RESULTS.mkdir(parents=True, exist_ok=True)
    fa, fr = SETTINGS[setting]
    set_reward(fa, fr)
    print(f"== {prefix}  setting {setting}: correct +1, FA {fa}, FR {fr}, chunk {config.REWARD_PER_CHUNK}")

    scores = p5_chunks.load_scores()
    split = p6_env.build_rl_split(scores, save=False)
    train = p6_env.make_train_pool(scores, split)
    pool = p6_env.make_eval_pool(scores, split)
    print("   train", train.describe(), "| held-out", pool.describe())

    rules, tuning, grid, (t5, sigma, model) = tune_rules(train, scores, split)
    if setting == "original":
        check_original_tuning(tuning)
        print("   original tuning reproduces Phase 9 (SPRT alpha/beta, confidence t/z)")
    print("   tuning:", json.dumps(tuning, default=float))

    rows, eps, ppo_eps, train_audio, paths = [], {}, [], {}, {}
    for s in seeds:
        pol, path = load_ppo(setting, s)
        paths[s] = path
        ep = policies.run_episodes(pol, scores, split, pool)
        assert np.array_equal(ep["genuine"], pool.is_genuine)
        ppo_eps.append(ep)
        rows.append(op_row(f"PPO seed {s}", ep, pool, "ppo", s))
        tr = policies.run_episodes(pol, scores, split, train)
        train_audio[s] = float(tr["chunks"].mean()) * config.CHUNK_SECONDS
        print(f"   PPO seed {s}: {rows[-1]['balanced_accuracy_pct']:.2f}%  "
              f"FAR {rows[-1]['far_pct']:.2f}  FRR {rows[-1]['frr_pct']:.2f}  "
              f"{rows[-1]['mean_seconds']:.3f} s  max {rows[-1]['max_seconds']:.0f}  train audio {train_audio[s]:.3f}")
    ppo_df = pd.DataFrame(rows)
    ppo_summary = summarise_ppo(ppo_df)
    budget = float(np.mean(list(train_audio.values())))

    # matched-audio rules at this PPO's training-split audio (M8 selection rule)
    matched = {}
    for fam, short in (("hand-tuned rule", "hand-tuned rule"), ("confidence-interval rule", "confidence rule"),
                       ("SPRT", "SPRT")):
        g = grid[(grid.family == fam) & (grid.train_mean_chunks <= budget / config.CHUNK_SECONDS + 1e-9)]
        b = g.sort_values(["train_balanced_accuracy", "train_mean_chunks"], ascending=[False, True]).iloc[0]
        lab = f"{short}, matched to PPO audio"
        matched[lab] = rev.make_policy(fam, b.p1, b.p2, t5, sigma, model, lab)
        tuning.setdefault("matched", {})[lab] = {"p1": float(b.p1), "p2": float(b.p2),
                                                 "train_balanced_accuracy": float(b.train_balanced_accuracy),
                                                 "train_mean_chunks": float(b.train_mean_chunks)}

    rule_rows = []
    for name, pol in list(rules.items()) + list(matched.items()):
        ep = policies.run_episodes(pol, scores, split, pool)
        assert np.array_equal(ep["genuine"], pool.is_genuine)
        eps[name] = ep
        rule_rows.append(op_row(name, ep, pool, "matched" if "matched" in name else "rule"))
        r = rule_rows[-1]
        print(f"   {name:<40} {r['balanced_accuracy_pct']:.2f}%  FAR {r['far_pct']:.2f} ({r['fa_errors']})  "
              f"FRR {r['frr_pct']:.2f} ({r['fr_errors']})  {r['mean_seconds']:.3f} s  max {r['max_seconds']:.0f}  "
              f"reward {r['mean_reward_balanced']:.4f}")

    mean_row = {"system": f"PPO mean of {len(seeds)} seeds", "kind": "ppo_mean", "seed": None}
    for c, v in ppo_summary.items():
        mean_row[c] = v["mean"]
    ops = pd.concat([ppo_df, pd.DataFrame([mean_row]), pd.DataFrame(rule_rows)], ignore_index=True)
    ops.insert(0, "reward_setting", setting)

    labels = pool.is_genuine.astype(int)
    diffs = []
    for name, ep in eps.items():
        d = bootstrap_mean_vs(ppo_eps, ep, labels, pool.speaker_index)
        diffs.append({"reward_setting": setting, "comparison": f"PPO {len(seeds)}-seed mean minus {name}", **d})
        print(f"   PPO mean - {name:<36} acc {d['d_balanced_accuracy_pp']:+.2f} pp "
              f"[{d['acc_ci_low_pp']:+.2f}, {d['acc_ci_high_pp']:+.2f}]  audio {d['d_audio_s']:+.3f} s "
              f"[{d['audio_ci_low_s']:+.3f}, {d['audio_ci_high_s']:+.3f}]")
    diff_df = pd.DataFrame(diffs)

    ops.to_csv(PHASE10_RESULTS / f"{prefix}_operating_points.csv", index=False)
    diff_df.to_csv(PHASE10_RESULTS / f"{prefix}_paired_bootstrap.csv", index=False)
    out = {"reward_setting": setting, "weights": {"correct": config.REWARD_CORRECT, "false_accept": fa,
                                                    "false_reject": fr, "per_chunk": config.REWARD_PER_CHUNK},
           "seeds": list(seeds), "model_paths": paths, "tuning_on_training_split": tuning,
           "ppo_train_split_mean_audio_s_per_seed": train_audio,
           "ppo_train_split_mean_audio_s_mean": budget, "ppo_heldout_summary": ppo_summary,
           "held_out_pool": pool.describe(), "train_pool": train.describe(),
           "bootstrap": {"n": p9_common.N_BOOTSTRAP, "seed": p9_common.SEED_BOOTSTRAP,
                         "unit": "held-out enrolled speaker (10)"},
           "minutes": (time.perf_counter() - t0) / 60}
    (PHASE10_RESULTS / f"{prefix}_run.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(f"   done in {out['minutes']:.1f} min")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=["E3", "E4"])
    ap.add_argument("--setting", default="original", choices=list(SETTINGS))
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    a = ap.parse_args(argv)
    if a.exp == "E3":
        seeds = tuple(a.seeds) if a.seeds else ORIGINAL_SEEDS + E3_NEW_SEEDS
        run("original", seeds, "E3" if not a.seeds else "E3_partial")
    else:
        seeds = tuple(a.seeds) if a.seeds else ORIGINAL_SEEDS
        run(a.setting, seeds, f"E4_{a.setting}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
