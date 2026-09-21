"""Phase 7, step 3: evaluate the trained PPO policies on the held-out pool.

    python -m src.p7_eval
    python -m src.p7_eval --self-test    prove the collapse detector actually fires

WHAT THIS MEASURES
------------------
Each trained model is run over exactly the same 3200 held-out episodes the
hand-written baselines were scored on, from 10 speakers that never appeared in
training. Same episodes, same harness, same order -- so any difference in the
numbers is the policy, not the sample.

Actions are chosen deterministically (`deterministic=True`). During training
PPO samples from its action distribution to explore; at evaluation time that
sampling would add noise that belongs to the exploration process, not to the
policy being measured.

WHY THE COLLAPSE CHECK EXISTS
-----------------------------
The held-out pool is 93.8% impostor, because it enumerates every impostor
utterance against every held-out speaker. A policy that simply always rejects
therefore scores 93.75% raw accuracy while being completely useless. A policy
that always accepts scores 6.25%, which at least looks obviously broken -- the
always-reject failure is the dangerous one, because it looks like success.

So this script explicitly tests for three degenerate outcomes and prints a
warning banner if any fires. `--self-test` runs the detector against policies
that are degenerate by construction, because a detector that never fires is
indistinguishable from one that is broken.

WHY THE TRAINING AND EVALUATION DISTRIBUTIONS DIFFER
----------------------------------------------------
Training samples roughly 50% genuine episodes; evaluation is 6.2% genuine.
That mismatch is deliberate. Training on the realistic prevalence would reward
"always reject" heavily enough that the policy might never learn anything else.
Evaluating on it is what makes the FAR and FRR numbers meaningful. The
consequence is that training `ep_rew_mean` and evaluation reward are NOT
comparable, and only the numbers here should be quoted.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, p5_chunks, p6_env, policies
from .p7_train import PPO_SEEDS, model_path

# A policy is called collapsed if it crosses one of these.
COLLAPSE_FRR = 0.99          # always-reject
COLLAPSE_FAR = 0.99          # always-accept
NEVER_REQUEST_CHUNKS = 1.0   # never spends a second chunk


class PPOPolicy(policies.Policy):
    """Wraps a trained Stable-Baselines3 model in the project's Policy interface.

    Wrapping rather than writing a separate evaluation loop is deliberate: the
    learned policy is then scored by exactly the same `policies.evaluate` code
    as every baseline, so the comparison cannot drift because two loops counted
    something differently.
    """

    def __init__(self, model, seed: int) -> None:
        self.model = model
        self.seed = seed

    @property
    def name(self) -> str:
        return f"PPO seed {self.seed}"

    def act(self, obs: np.ndarray) -> int:
        action, _ = self.model.predict(obs, deterministic=True)
        return int(action)


def load_model(seed: int):
    from stable_baselines3 import PPO

    path = model_path(seed)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Train first:\n    python -m src.p7_train"
        )
    return PPO.load(str(path), device="cpu")


# ---------------------------------------------------------------------------
# collapse detection
# ---------------------------------------------------------------------------

def detect_collapse(outcome: policies.Outcome) -> list[str]:
    """Return a list of human-readable collapse warnings. Empty means healthy."""
    warnings: list[str] = []

    if outcome.frr >= COLLAPSE_FRR:
        warnings.append(
            f"ALWAYS-REJECT COLLAPSE: FRR {outcome.frr:.2%} -- the policy rejects "
            f"essentially every genuine user. Raw accuracy {outcome.accuracy:.2%} "
            f"looks high only because the pool is "
            f"{1 - outcome.n_genuine / outcome.n:.1%} impostor."
        )
    if outcome.far >= COLLAPSE_FAR:
        warnings.append(
            f"ALWAYS-ACCEPT COLLAPSE: FAR {outcome.far:.2%} -- the policy accepts "
            f"essentially every impostor."
        )
    if outcome.mean_chunks <= NEVER_REQUEST_CHUNKS:
        warnings.append(
            f"NEVER-REQUEST: mean chunks {outcome.mean_chunks:.4f} -- the policy "
            f"never pays for a second chunk, so the adaptive action is unused and "
            f"this is a fixed-k=1 rule in disguise."
        )
    elif outcome.mean_chunks < 1.05:
        warnings.append(
            f"NEAR NEVER-REQUEST: mean chunks {outcome.mean_chunks:.4f} -- the "
            f"request action is used on under 5% of episodes."
        )
    return warnings


def print_warnings(label: str, warnings: list[str]) -> None:
    if not warnings:
        print(f"  {label}: no collapse detected")
        return
    print()
    print("  " + "!" * 66)
    print(f"  !! COLLAPSE WARNING -- {label}")
    for w in warnings:
        print(f"  !! {w}")
    print("  " + "!" * 66)


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------

def evaluate_seed(seed: int, scores: dict, split: p6_env.RLSplit,
                  pool: p6_env.EpisodePool) -> policies.Outcome:
    model = load_model(seed)
    outcome = policies.evaluate(PPOPolicy(model, seed), scores, split, pool)

    # The environment wraps its cursor with `idx = self._cursor % len(pool)`,
    # so running even one episode too many would silently replay episode 0 and
    # skew every metric. Assert rather than trust.
    assert outcome.n == len(pool), (
        f"expected exactly {len(pool)} episodes, ran {outcome.n}"
    )
    assert outcome.n_genuine == int(pool.is_genuine.sum()), (
        "genuine episode count does not match the pool"
    )
    return outcome


def ppo_row(scores: dict, split: p6_env.RLSplit, pool: p6_env.EpisodePool,
            seeds: tuple[int, ...] = PPO_SEEDS) -> policies.Outcome | None:
    """One aggregated PPO row for the comparison table, or None if untrained.

    Returns None rather than raising so the comparison table still renders its
    other rows on a machine where training has not been run.
    """
    if any(not model_path(s).exists() for s in seeds):
        return None
    outcomes = [evaluate_seed(s, scores, split, pool) for s in seeds]
    return policies.aggregate(outcomes, f"PPO (mean of {len(seeds)} seeds)")


def summarise(outcomes: list[policies.Outcome]) -> dict[str, tuple[float, float]]:
    """Mean and sample standard deviation across seeds, per metric.

    The standard deviation is the point of running three seeds. A difference
    from the hand-tuned rule only means something if it is larger than the
    spread between seeds of the same algorithm.
    """
    def stats(values: list[float]) -> tuple[float, float]:
        arr = np.asarray(values, dtype=np.float64)
        return float(arr.mean()), float(arr.std(ddof=1)) if arr.size > 1 else 0.0

    return {
        "balanced_accuracy": stats([o.balanced_accuracy for o in outcomes]),
        "accuracy": stats([o.accuracy for o in outcomes]),
        "far": stats([o.far for o in outcomes]),
        "frr": stats([o.frr for o in outcomes]),
        "mean_chunks": stats([o.mean_chunks for o in outcomes]),
        "reward": stats([o.mean_reward_balanced for o in outcomes]),
        "reward_pool": stats([o.mean_reward_pool for o in outcomes]),
        "forced": stats([o.forced_fraction for o in outcomes]),
    }


def write_csv(outcomes: list[policies.Outcome], seeds: tuple[int, ...],
              summary: dict[str, tuple[float, float]]) -> Path:
    rows = []
    for seed, o in zip(seeds, outcomes):
        rows.append({
            "seed": seed,
            "n_episodes": o.n,
            "n_genuine": o.n_genuine,
            "balanced_accuracy_pct": o.balanced_accuracy * 100,
            "accuracy_pct": o.accuracy * 100,
            "far_pct": o.far * 100,
            "frr_pct": o.frr * 100,
            "mean_chunks": o.mean_chunks,
            "mean_reward_balanced": o.mean_reward_balanced,
            "mean_reward_pool": o.mean_reward_pool,
            "forced_pct": o.forced_fraction * 100,
            "collapse_warnings": " | ".join(detect_collapse(o)) or "none",
        })

    rows.append({
        "seed": "mean of seeds",
        "n_episodes": outcomes[0].n,
        "n_genuine": outcomes[0].n_genuine,
        "balanced_accuracy_pct": summary["balanced_accuracy"][0] * 100,
        "accuracy_pct": summary["accuracy"][0] * 100,
        "far_pct": summary["far"][0] * 100,
        "frr_pct": summary["frr"][0] * 100,
        "mean_chunks": summary["mean_chunks"][0],
        "mean_reward_balanced": summary["reward"][0],
        "mean_reward_pool": summary["reward_pool"][0],
        "forced_pct": summary["forced"][0] * 100,
        "collapse_warnings": "",
    })
    rows.append({
        "seed": "std of seeds",
        "n_episodes": "",
        "n_genuine": "",
        "balanced_accuracy_pct": summary["balanced_accuracy"][1] * 100,
        "accuracy_pct": summary["accuracy"][1] * 100,
        "far_pct": summary["far"][1] * 100,
        "frr_pct": summary["frr"][1] * 100,
        "mean_chunks": summary["mean_chunks"][1],
        "mean_reward_balanced": summary["reward"][1],
        "mean_reward_pool": summary["reward_pool"][1],
        "forced_pct": summary["forced"][1] * 100,
        "collapse_warnings": "",
    })

    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.TABLES_DIR / "p7_ppo_eval.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


# ---------------------------------------------------------------------------
# self-test for the collapse detector
# ---------------------------------------------------------------------------

def self_test(scores: dict, split: p6_env.RLSplit,
              pool: p6_env.EpisodePool) -> int:
    """Run the detector against policies that are degenerate by construction.

    A collapse check that never fires is indistinguishable from a broken one,
    so this proves each branch triggers on a policy known to exhibit it.
    """
    print("=" * 70)
    print("COLLAPSE DETECTOR SELF-TEST")
    print("=" * 70)
    print("Each policy below is degenerate on purpose. The detector must catch it.\n")

    cases = [
        (policies.AlwaysReject(), "ALWAYS-REJECT"),
        (policies.AlwaysAccept(), "ALWAYS-ACCEPT"),
        (policies.FixedK(1, 0.3, label="fixed k=1"), "NEVER-REQUEST"),
    ]

    passed = 0
    for policy, expected in cases:
        outcome = policies.evaluate(policy, scores, split, pool)
        warnings = detect_collapse(outcome)
        hit = any(expected in w for w in warnings)
        print(f"  {'PASS' if hit else 'FAIL'}  {policy.name:<22} expected {expected}")
        for w in warnings:
            print(f"        caught: {w[:96]}")
        passed += hit

    # A healthy policy must NOT trigger anything, or the detector is useless
    # in the other direction.
    train_pool = p6_env.make_train_pool(scores, split)
    baselines, _ = policies.build_baselines(train_pool)
    healthy = next(p for p in baselines if "hysteresis" in p.name)
    outcome = policies.evaluate(healthy, scores, split, pool)
    warnings = detect_collapse(outcome)
    ok = not warnings
    print(f"  {'PASS' if ok else 'FAIL'}  {healthy.name:<22} expected NO warning")
    if warnings:
        for w in warnings:
            print(f"        unexpectedly caught: {w[:96]}")
    passed += ok

    print(f"\n{passed}/{len(cases) + 1} detector checks passed")
    return 0 if passed == len(cases) + 1 else 1


# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate trained PPO policies on the held-out pool."
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help=f"which seeds to evaluate (default {list(PPO_SEEDS)})")
    parser.add_argument("--self-test", action="store_true",
                        help="prove the collapse detector fires, then exit")
    args = parser.parse_args(argv)

    config.ensure_dirs()
    config.set_seeds()

    scores = p5_chunks.load_scores()
    split = p6_env.build_rl_split(scores, save=False)
    pool = p6_env.make_eval_pool(scores, split)

    if args.self_test:
        return self_test(scores, split, pool)

    seeds = tuple(args.seeds) if args.seeds else PPO_SEEDS

    print("=" * 70)
    print("PHASE 7: PPO EVALUATION")
    print("=" * 70)
    print(f"held-out pool     {pool.describe()}")
    print(f"held-out speakers {[split.speaker_ids[i] for i in split.eval_speakers]}")
    print(f"seeds             {list(seeds)}")
    print(f"action selection  deterministic")

    missing = [s for s in seeds if not model_path(s).exists()]
    if missing:
        print(f"\nERROR: no trained model for seed(s) {missing}.")
        print("Train first:\n    python -m src.p7_train")
        return 1

    outcomes = []
    for seed in seeds:
        print(f"\n--- seed {seed} " + "-" * 54)
        outcome = evaluate_seed(seed, scores, split, pool)
        outcomes.append(outcome)
        print(f"  episodes          {outcome.n} (asserted == pool size)")
        print(f"  balanced accuracy {outcome.balanced_accuracy:>8.2%}")
        print(f"  raw accuracy      {outcome.accuracy:>8.2%}")
        print(f"  FAR               {outcome.far:>8.2%}   (impostor episodes only)")
        print(f"  FRR               {outcome.frr:>8.2%}   (genuine episodes only)")
        print(f"  mean chunks       {outcome.mean_chunks:>8.3f}")
        print(f"  mean reward       {outcome.mean_reward_balanced:>8.3f}   (balanced)")
        print(f"  forced rejects    {outcome.forced_fraction:>8.2%}   "
              f"({int(outcome.forced_fraction * outcome.n)} episodes hit the chunk limit)")
        print(f"  chunk usage       "
              + ", ".join(f"{k}:{v}" for k, v in sorted(outcome.chunk_histogram.items())))
        print_warnings(f"seed {seed}", detect_collapse(outcome))

    summary = summarise(outcomes)

    print("\n" + "=" * 70)
    print("ACROSS SEEDS")
    print("=" * 70)
    print(f"  {'metric':<20}{'mean':>12}{'std':>12}")
    for label, key, scale, suffix in [
        ("balanced accuracy", "balanced_accuracy", 100, "%"),
        ("raw accuracy", "accuracy", 100, "%"),
        ("FAR", "far", 100, "%"),
        ("FRR", "frr", 100, "%"),
        ("mean chunks", "mean_chunks", 1, ""),
        ("reward (balanced)", "reward", 1, ""),
        ("forced rejects", "forced", 100, "%"),
    ]:
        mean, std = summary[key]
        print(f"  {label:<20}{mean * scale:>11.3f}{suffix}{std * scale:>11.3f}{suffix}")

    path = write_csv(outcomes, seeds, summary)
    print(f"\nwrote {path}")

    print("\n" + "=" * 70)
    print("PHASE 7 EVALUATION COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
