"""Phase 10 shared plumbing: the frozen decision systems, a fast exact replay of
the evaluation harness, a minimum-evidence wrapper, and speaker bootstraps.

Nothing is retrained or re-tuned. PPO is loaded from models/; the fixed-k,
hand-tuned and per-chunk rules are rebuilt by the Phase 7 deterministic code
(p9_librispeech.decision_systems asserts the published thresholds); SPRT is
rebuilt by p9_voxceleb_m5.frozen_sprt (asserts m2_run.json); the confidence,
matched-audio and capped rules are instantiated from the parameters stored in
results/phase9/m8_run.json and m9_run.json.
"""

from __future__ import annotations

import json

from . import config  # noqa: F401
import numpy as np
import torch.onnx  # noqa: F401  must load before speechbrain

from . import (p5_chunks, p6_env, p9_common, p9_librispeech as lib, p9_review_experiments as m8,
               p9_capped_rules as m9, p9_sprt as sprt, p9_voxceleb_m5 as m5, policies)
from .p6_env import ACTION_ACCEPT, ACTION_REJECT, ACTION_REQUEST
from .p7_eval import PPOPolicy
from .p7_train import PPO_SEEDS

K = config.MAX_CHUNKS
PHASE10_DIR = config.RESULTS_DIR / "phase10"
SEED_BOOT = p9_common.SEED_BOOTSTRAP      # 1346
N_BOOT = p9_common.N_BOOTSTRAP            # 1000


def load_systems():
    """[(name, kind, policy)] for every frozen system."""
    scores = p5_chunks.load_scores()
    split = p6_env.build_rl_split(scores, save=False)
    train = p6_env.make_train_pool(scores, split)
    base, _ = lib.decision_systems(train)
    by = {n: p for n, k, p in base}
    sprt_pol = m5.frozen_sprt(scores, split)
    model = sprt_pol.model
    r8 = json.loads((p9_common.PHASE9_DIR / "m8_run.json").read_text())
    r9 = json.loads((p9_common.PHASE9_DIR / "m9_run.json").read_text())
    sigma = m8.within_utterance_sigma(train)
    assert abs(sigma - r8["sigma_within_utterance"]) < 1e-12
    hyst = by["hysteresis (hand-tuned, 3 constants)"]

    out = [(f"fixed {k} s", "fixed", by[f"fixed threshold, k={k}"]) for k in (1, 3, 5)]
    out += [("hand-tuned rule", "rule", hyst),
            ("per-chunk rule", "rule", by["per-chunk (hand-tuned, 10 constants)"]),
            ("SPRT", "rule", sprt_pol)]
    ci = r8["confidence_rule_reward_tuned"]
    out.append(("confidence rule", "rule", m8.ConfidenceRule(ci["threshold"], ci["z"], sigma)))
    for lab, p in r8["matched"].items():
        fam = lab.split(",")[0]
        short = {"hand-tuned rule": "hand-tuned", "confidence-interval rule": "confidence",
                 "SPRT": "SPRT"}[fam]
        out.append((f"{short}, matched audio", "matched",
                    m8.make_policy(fam, p["p1"], p["p2"], hyst.final, sigma, model, lab)))
    for lab, p in r9["chosen"].items():
        short = {"hand-tuned rule": "hand-tuned", "confidence-interval rule": "confidence",
                 "SPRT": "SPRT"}[p["family"]]
        tag = "capped 3, matched audio" if "matched" in lab else "capped 3, reward-tuned"
        out.append((f"{short}, {tag}", "capped",
                    m9.make(p["family"], p["p1"], p["p2"], r9["final_threshold_3_chunks"],
                            sigma, model, lab)))
    out += [(f"PPO seed {s}", "ppo", by[f"PPO seed {s}"]) for s in PPO_SEEDS]
    return out, scores, split, train


# ---------------------------------------------------------------------------
# exact fast replay of policies.run_episodes
# ---------------------------------------------------------------------------

def observations(chunk_scores: np.ndarray) -> np.ndarray:
    """(n, K, 4) observations exactly as VerificationEnv._observe builds them."""
    cs = chunk_scores.astype(np.float32)
    n = len(cs)
    obs = np.zeros((n, K, 4), np.float32)
    for k in range(1, K + 1):
        h = cs[:, :k]
        obs[:, k - 1, 0] = np.mean(h, axis=1)
        obs[:, k - 1, 1] = h[:, -1]
        obs[:, k - 1, 2] = np.std(h, axis=1) if k > 1 else 0.0
        obs[:, k - 1, 3] = np.float32(k / K)
    return obs


def simulate(policy, chunk_scores: np.ndarray, min_accept_chunk: int = 1,
             obs: np.ndarray | None = None) -> dict:
    """Replay a policy on every trial. An accept before `min_accept_chunk` is
    replaced by 'request another chunk' (rejects unaffected). A request at
    chunk K is a forced reject, as in the environment."""
    obs = observations(chunk_scores) if obs is None else obs
    n = len(obs)
    accepted = np.zeros(n, bool)
    chunks = np.full(n, K, np.int64)
    forced = np.zeros(n, bool)
    raw_accept_k1 = np.zeros(n, bool)       # what the unconstrained policy did at chunk 1
    if isinstance(policy, PPOPolicy):
        live = np.ones(n, bool)
        for k in range(1, K + 1):
            idx = np.flatnonzero(live)
            if len(idx) == 0:
                break
            a, _ = policy.model.predict(obs[idx, k - 1], deterministic=True)
            a = np.asarray(a).astype(int)
            if k == 1:
                raw_accept_k1[idx] = a == ACTION_ACCEPT
            a = np.where((a == ACTION_ACCEPT) & (k < min_accept_chunk), ACTION_REQUEST, a)
            dec = a != ACTION_REQUEST
            if k == K:
                forced[idx[~dec]] = True
                dec = np.ones_like(dec)
            accepted[idx[dec]] = a[dec] == ACTION_ACCEPT
            chunks[idx[dec]] = k
            live[idx[dec]] = False
    else:
        for i in range(n):
            policy.reset()
            for k in range(1, K + 1):
                a = policy.act(obs[i, k - 1])
                if k == 1:
                    raw_accept_k1[i] = a == ACTION_ACCEPT
                if a == ACTION_ACCEPT and k < min_accept_chunk:
                    a = ACTION_REQUEST
                if a != ACTION_REQUEST:
                    accepted[i] = a == ACTION_ACCEPT
                    chunks[i] = k
                    break
                if k == K:
                    forced[i] = True
    return {"accepted": accepted, "chunks": chunks, "forced": forced,
            "raw_accept_k1": raw_accept_k1}


def check_against_harness(systems, scores, split, pool) -> None:
    obs = observations(pool.chunk_scores)
    for name, _, pol in systems:
        ep = policies.run_episodes(pol, scores, split, pool)
        sim = simulate(pol, pool.chunk_scores, 1, obs)
        assert np.array_equal(ep["accepted"], sim["accepted"]), name
        assert np.array_equal(ep["chunks"], sim["chunks"]), name


# ---------------------------------------------------------------------------
# metrics and speaker bootstraps (via per-speaker sufficient statistics)
# ---------------------------------------------------------------------------

def point(acc, chunks, genuine) -> dict:
    g = genuine
    fr = int((~acc[g]).sum())
    fa = int(acc[~g].sum())
    frr, far = fr / g.sum(), fa / (~g).sum()
    return {"balanced_accuracy_pct": 100 * (1 - (frr + far) / 2), "far_pct": 100 * far,
            "fa_errors": fa, "frr_pct": 100 * frr, "fr_errors": fr,
            "mean_seconds": float(chunks.mean()) * config.CHUNK_SECONDS,
            "n_genuine": int(g.sum()), "n_impostor": int((~g).sum())}


def resample_counts(clusters: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED_BOOT) -> np.ndarray:
    """(n_boot, n_clusters) multiplicities, drawn exactly as p9_sprt.paired_bootstrap draws."""
    ids = np.unique(clusters)
    rng = np.random.default_rng(seed)
    out = np.zeros((n_boot, len(ids)), np.int64)
    for b in range(n_boot):
        out[b] = np.bincount(rng.integers(len(ids), size=len(ids)), minlength=len(ids))
    return out


def speaker_stats(acc, chunks, genuine, clusters) -> np.ndarray:
    """per cluster: [n_gen, gen_rejected, n_imp, imp_accepted, n, sum_chunks]"""
    ids, inv = np.unique(clusters, return_inverse=True)
    s = np.zeros((len(ids), 6))
    np.add.at(s[:, 0], inv, genuine)
    np.add.at(s[:, 1], inv, genuine & ~acc)
    np.add.at(s[:, 2], inv, ~genuine)
    np.add.at(s[:, 3], inv, ~genuine & acc)
    np.add.at(s[:, 4], inv, 1)
    np.add.at(s[:, 5], inv, chunks)
    return s


def boot_metrics(stats: np.ndarray, w: np.ndarray) -> dict:
    t = w @ stats
    frr = t[:, 1] / t[:, 0]
    far = t[:, 3] / t[:, 2]
    return {"bal": 100 * (1 - (frr + far) / 2), "far": 100 * far, "frr": 100 * frr,
            "sec": t[:, 5] / t[:, 4] * config.CHUNK_SECONDS}


def ci(x) -> tuple[float, float]:
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))
