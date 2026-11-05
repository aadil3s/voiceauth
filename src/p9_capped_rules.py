"""Phase 9 M9: classical stopping rules capped at three chunks.

    python -m src.p9_capped_rules

M8 found that PPO's one distinctive property is a short worst case: it never
uses the fifth chunk, while every classical rule sends some attempts to 5 s.
The draft's discussion suggests a classical rule could get the same property
by being capped at three chunks. This tests that.

Each classical rule (hand-tuned, SPRT, confidence-interval rule) is capped at
CAP = 3 chunks: if it has not decided by then, it must decide at chunk 3 by
its own final rule (hand-tuned: the fixed 3-chunk threshold, tuned on the
training split as Phase 7 tuned the 5-chunk one; SPRT: the sign of the summed
log-likelihood ratio; confidence rule: running mean against its threshold).
The cap lives inside each rule; the environment is unchanged. Each capped rule
is tuned on the LibriSpeech training split twice, as in M8: by the reward, and
to the most accurate configuration within PPO's training audio (1.126 s).
Nothing is retrained. Evaluated on the same three trial sets as M8.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch.onnx  # noqa: F401  must load before speechbrain (see deploy/export_models.py)

from . import (config, p5_chunks, p6_env, p9_common, p9_librispeech as lib,
               p9_sprt as sprt, p9_voxceleb as vox, p9_voxceleb_m5 as m5,
               p9_voxceleb_m7 as m7, policies, p9_review_experiments as m8)
from .p6_env import ACTION_ACCEPT, ACTION_REJECT, ACTION_REQUEST
from .p7_train import PPO_SEEDS

K = config.MAX_CHUNKS
CAP = 3
GRID_N = policies.HYSTERESIS_N_GRID


# ---------------------------------------------------------------------------
# capped rules: harness versions
# ---------------------------------------------------------------------------

def chunks_heard(obs) -> int:
    return int(round(float(obs[3]) * K))


@dataclass
class CappedHysteresis(policies.Policy):
    lo: float
    hi: float
    final: float
    label: str = "hand-tuned rule, capped at 3"

    @property
    def name(self) -> str:
        return self.label

    def act(self, obs):
        mean, k = float(obs[0]), chunks_heard(obs)
        if k >= CAP:
            return ACTION_ACCEPT if mean >= self.final else ACTION_REJECT
        if mean >= self.hi:
            return ACTION_ACCEPT
        if mean <= self.lo:
            return ACTION_REJECT
        return ACTION_REQUEST


@dataclass
class CappedConfidence(policies.Policy):
    threshold: float
    z: float
    sigma: float
    label: str = "confidence-interval rule, capped at 3"

    @property
    def name(self) -> str:
        return self.label

    def act(self, obs):
        mean, k = float(obs[0]), chunks_heard(obs)
        if k >= CAP:
            return ACTION_ACCEPT if mean >= self.threshold else ACTION_REJECT
        half = self.z * self.sigma / np.sqrt(k)
        if mean - half >= self.threshold:
            return ACTION_ACCEPT
        if mean + half <= self.threshold:
            return ACTION_REJECT
        return ACTION_REQUEST


class CappedSPRT(policies.Policy):
    def __init__(self, model, alpha, beta, label="SPRT, capped at 3"):
        self.model, self.alpha, self.beta, self.label = model, alpha, beta, label
        self.upper, self.lower = sprt.wald_thresholds(alpha, beta)
        self.total = 0.0

    @property
    def name(self) -> str:
        return self.label

    def reset(self) -> None:
        self.total = 0.0

    def act(self, obs):
        k = chunks_heard(obs)
        self.total += self.model.llr_one(float(obs[1]), k - 1)
        if k >= CAP:
            return ACTION_ACCEPT if self.total >= 0 else ACTION_REJECT
        if self.total >= self.upper:
            return ACTION_ACCEPT
        if self.total <= self.lower:
            return ACTION_REJECT
        return ACTION_REQUEST


# ---------------------------------------------------------------------------
# capped rules: vectorised versions (for the grids; checked against the harness)
# ---------------------------------------------------------------------------

def _hyst(means, lo, hi, final):
    n = len(means)
    acc = np.zeros(n, bool)
    ch = np.full(n, CAP, np.int64)
    live = np.ones(n, bool)
    for k in range(1, CAP + 1):
        mk = means[:, k - 1]
        if k == CAP:
            acc[live] = mk[live] >= final
            break
        a = live & (mk >= hi)
        r = live & ~a & (mk <= lo)
        acc[a] = True
        ch[a | r] = k
        live &= ~(a | r)
    return acc, ch


def conf_vec(means, t, z, sigma):
    n = len(means)
    acc = np.zeros(n, bool)
    ch = np.full(n, CAP, np.int64)
    live = np.ones(n, bool)
    for k in range(1, CAP + 1):
        mk = means[:, k - 1]
        if k == CAP:
            acc[live] = mk[live] >= t
            break
        half = z * sigma / np.sqrt(k)
        a = live & (mk - half >= t)
        r = live & ~a & (mk + half <= t)
        acc[a] = True
        ch[a | r] = k
        live &= ~(a | r)
    return acc, ch


def sprt_vec(llr, upper, lower):
    return sprt.simulate(llr[:, :CAP], upper, lower)   # truncation by sign at chunk CAP


# ---------------------------------------------------------------------------

def grid_rows(train, final3, sigma, model):
    means = m8.running_means(train.chunk_scores)
    llr = model.llr(train.chunk_scores)
    lo_s, hi_s = train.chunk_scores.min(), train.chunk_scores.max()
    out = []

    def add(fam, p1, p2, a, c):
        out.append({"family": fam, "p1": float(p1), "p2": float(p2),
                    "train_reward": policies._balanced_reward(train, a, c),
                    "train_balanced_accuracy": m8.balanced_accuracy(a, train.is_genuine),
                    "train_mean_chunks": float(c.mean())})

    for lo in np.linspace(lo_s, hi_s, GRID_N):
        for hi in np.linspace(lo_s, hi_s, GRID_N):
            if hi >= lo:
                add("hand-tuned rule", lo, hi, *_hyst(means, lo, hi, final3))
    for t in np.linspace(lo_s, hi_s, GRID_N):
        for z in m8.Z_GRID:
            add("confidence-interval rule", t, z, *conf_vec(means, t, z, sigma))
    for al in sprt.GRID:
        for be in sprt.GRID:
            if al + be < 1:
                add("SPRT", al, be, *sprt_vec(llr, *sprt.wald_thresholds(al, be)))
    return pd.DataFrame(out)


def make(fam, p1, p2, final3, sigma, model, label):
    if fam == "hand-tuned rule":
        return CappedHysteresis(p1, p2, final3, label=label)
    if fam == "confidence-interval rule":
        return CappedConfidence(p1, p2, sigma, label=label)
    return CappedSPRT(model, p1, p2, label=label)


def vec_of(pol, pool, model):
    means = m8.running_means(pool.chunk_scores)
    if isinstance(pol, CappedHysteresis):
        return _hyst(means, pol.lo, pol.hi, pol.final)
    if isinstance(pol, CappedConfidence):
        return conf_vec(means, pol.threshold, pol.z, pol.sigma)
    return sprt_vec(model.llr(pool.chunk_scores), pol.upper, pol.lower)


def main(argv: list[str] | None = None) -> int:
    t0 = time.perf_counter()
    p9_common.check_caches_on_f()
    print("=" * 70)
    print(f"PHASE 9 M9: CLASSICAL RULES CAPPED AT {CAP} CHUNKS")
    print("=" * 70)

    scores = p5_chunks.load_scores()
    split = p6_env.build_rl_split(scores, save=False)
    train = p6_env.make_train_pool(scores, split)
    lib_eval = p6_env.make_eval_pool(scores, split)
    base, _ = lib.decision_systems(train)
    by_name = {n: p for n, k, p in base}
    model = m5.frozen_sprt(scores, split).model
    final3, _ = policies.tune_fixed_k(train, CAP)
    sigma = m8.within_utterance_sigma(train)

    # the same three trial sets as M8
    trials = vox.load_trials("cleaned")
    sc = m5.trial_scores(trials)
    common = sc["pytorch"]["n_chunks"] >= K
    tc = trials[common].reset_index(drop=True)
    vcs = sc["pytorch"]["chunk"][common]
    tc["test_speaker"] = tc["test"].str.split("/").str[0]
    cal, ev = m7.speaker_halves(list(tc["enrol_speaker"].unique()))
    in_cal = (tc.enrol_speaker.isin(cal) & tc.test_speaker.isin(cal)).to_numpy()
    in_ev = (tc.enrol_speaker.isin(ev) & tc.test_speaker.isin(ev)).to_numpy()
    lt = sprt.training_scores(scores, split)
    a_map, b_map = m7.fit_maps(vcs[in_cal], tc.label.to_numpy()[in_cal] == 1,
                               lt["target"], lt["impostor"])["impostor statistics"]
    pools = {"LibriSpeech held-out": lib_eval,
             "VoxCeleb1-O zero-shot": m7.make_pool(vcs, tc),
             "VoxCeleb1-O recalibrated (eval half)": m7.make_pool(
                 np.clip(a_map * vcs[in_ev] + b_map, -1, 1), tc[in_ev].reset_index(drop=True))}

    print(f"\n[1] tuning on the training split (final 3-chunk threshold {final3:.4f}, sigma {sigma:.4f})")
    grid = grid_rows(train, final3, sigma, model)
    ppo_train = [float(policies.run_episodes(by_name[f"PPO seed {s}"], scores, split, train)["chunks"].mean())
                 for s in PPO_SEEDS]
    budget = float(np.mean(ppo_train))
    chosen = {}
    for fam in ("hand-tuned rule", "SPRT", "confidence-interval rule"):
        g = grid[grid.family == fam]
        r = g.sort_values(["train_reward", "train_mean_chunks"], ascending=[False, True]).iloc[0]
        chosen[f"{fam}, capped at 3 (reward-tuned)"] = r
        gm = g[g.train_mean_chunks <= budget + 1e-9]
        r = gm.sort_values(["train_balanced_accuracy", "train_mean_chunks"], ascending=[False, True]).iloc[0]
        chosen[f"{fam}, capped at 3, matched to PPO audio"] = r
    for name, r in chosen.items():
        print(f"    {name:<58} p = ({r.p1:.4g}, {r.p2:.4g})  train reward {r.train_reward:.4f}  "
              f"acc {100 * r.train_balanced_accuracy:.2f}%  audio {r.train_mean_chunks:.3f}")

    systems = [(f"PPO seed {s}", by_name[f"PPO seed {s}"]) for s in PPO_SEEDS]
    capped = [(n, make(r.family, r.p1, r.p2, final3, sigma, model, n)) for n, r in chosen.items()]
    systems += capped

    # vectorised and harness must agree for every capped rule on every trial set
    for pool_name, pool in pools.items():
        for n, pol in capped:
            ep = policies.run_episodes(pol, scores, split, pool)
            a, c = vec_of(pol, pool, model)
            assert np.array_equal(a, ep["accepted"]) and np.array_equal(c, ep["chunks"]), (pool_name, n)
            assert ep["chunks"].max() <= CAP, (pool_name, n)
    print("    vectorised capped rules match the harness on all three trial sets; none exceeds 3 chunks")

    print("\n[2] evaluating")
    eps, op_rows, time_rows = m8.episodes_and_rows(systems, scores, split, pools)
    ops = pd.DataFrame(op_rows)
    for pool_name in pools:
        print(f"\n    {pool_name}")
        for _, r in ops[ops.trial_set == pool_name].iterrows():
            print(f"      {r.system:<58} {r.balanced_accuracy_pct:6.2f}%  FAR {r.far_pct:5.2f}%  "
                  f"FRR {r.frr_pct:5.2f}%  {r.mean_seconds:.3f} s")

    diffs = []
    for pool_name, pool in pools.items():
        labels = pool.is_genuine.astype(int)
        for n, _ in capped:
            for s in PPO_SEEDS:
                d = sprt.paired_bootstrap(eps[(pool_name, n)], eps[(pool_name, f"PPO seed {s}")], labels,
                                          pool.speaker_index, p9_common.N_BOOTSTRAP, p9_common.SEED_BOOTSTRAP)
                diffs.append({"trial_set": pool_name, "comparison": f"{n} minus PPO seed {s}",
                              "d_balanced_accuracy_pp": d["d_balanced_accuracy_pp"],
                              "ci_low_pp": d["d_balanced_accuracy_ci_pp"][0],
                              "ci_high_pp": d["d_balanced_accuracy_ci_pp"][1],
                              "d_audio_s": d["d_audio_s"], "audio_ci_low_s": d["d_audio_ci_s"][0],
                              "audio_ci_high_s": d["d_audio_ci_s"][1]})

    note = (f"Classical rules capped at {CAP} chunks, tuned on the LibriSpeech training split only "
            "(reward-tuned, or most accurate within PPO's training audio of "
            f"{budget:.3f} s); PPO loaded, not retrained. Trial sets as in M8.")
    p9_common.write_table(ops, "p9_capped_operating_points", note)
    p9_common.write_table(pd.DataFrame(time_rows), "p9_capped_decision_time",
                          "Seconds of audio per attempt, genuine and impostor separately. " + note)
    p9_common.write_table(pd.DataFrame(diffs), "p9_capped_paired_differences",
                          "Each capped rule minus each PPO seed on the same trials; 95% paired "
                          f"bootstrap over enrolled speakers, {p9_common.N_BOOTSTRAP} resamples, seed "
                          f"{p9_common.SEED_BOOTSTRAP}. " + note)
    grid.to_csv(p9_common.TABLES_DIR / "p9_capped_training_grid.csv", index=False)
    run = {"cap_chunks": CAP, "final_threshold_3_chunks": float(final3), "sigma": sigma,
           "ppo_train_mean_chunks_per_seed": ppo_train, "audio_budget_chunks": budget,
           "chosen": {n: {"family": r.family, "p1": float(r.p1), "p2": float(r.p2),
                          "train_reward": float(r.train_reward),
                          "train_balanced_accuracy": float(r.train_balanced_accuracy),
                          "train_mean_chunks": float(r.train_mean_chunks)} for n, r in chosen.items()},
           "minutes": (time.perf_counter() - t0) / 60}
    (p9_common.PHASE9_DIR / "m9_run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    print(f"\ndone in {run['minutes']:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
