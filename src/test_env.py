"""Validation tests for the verification environment.

    python -m src.test_env

WHY THESE MATTER
----------------
A bug in the reward function does not crash anything. PPO will happily optimise
a wrong reward and produce a confident, meaningless policy, and the Phase 7
comparison would look fine while measuring nothing. So every reward path is
checked against a hand-computed value, using synthetic score tables where the
right answer is known by construction.
"""

from __future__ import annotations

import numpy as np

from . import config, p6_env
from .p6_env import ACTION_ACCEPT, ACTION_REJECT, ACTION_REQUEST


def synthetic_scores(n_speakers: int = 4, n_impostor: int = 40) -> dict:
    """A tiny fake Phase 5 table: genuine scores high, impostor scores low."""
    rng = np.random.default_rng(0)
    k = config.MAX_CHUNKS
    return {
        "speakers": [str(1000 + i) for i in range(n_speakers)],
        "templates": rng.normal(size=(n_speakers, config.EMBEDDING_DIM)).astype(np.float32),
        "genuine_scores": rng.uniform(0.4, 0.8, (n_speakers, config.N_GENUINE_TRIALS, k)
                                      ).astype(np.float32),
        "impostor_scores": rng.uniform(-0.1, 0.2, (n_speakers, n_impostor, k)
                                       ).astype(np.float32),
    }


def make_env(is_genuine: bool, scores_row: np.ndarray) -> p6_env.VerificationEnv:
    """An environment pinned to one known episode."""
    scores = synthetic_scores()
    split = p6_env.build_rl_split(scores, save=False)
    pool = p6_env.EpisodePool(
        chunk_scores=np.array([scores_row], dtype=np.float32),
        is_genuine=np.array([is_genuine]),
        speaker_index=np.array([0]),
    )
    env = p6_env.VerificationEnv(scores, split, train=False, pool=pool)
    env.reset(seed=0)
    return env


def check(name: str, got, want, tol: float = 1e-6) -> bool:
    ok = abs(got - want) <= tol if isinstance(want, float) else got == want
    print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    if not ok:
        print(f"        got {got!r}, want {want!r}")
    return ok


def main() -> int:
    print("=" * 70)
    print("ENVIRONMENT TESTS")
    print("=" * 70)
    results: list[bool] = []
    row = np.array([0.5, 0.6, 0.7, 0.8, 0.9], dtype=np.float32)
    C, P = config.REWARD_CORRECT, config.REWARD_PER_CHUNK

    # -- gymnasium's own API conformance check ----------------------------
    print("\ngymnasium API conformance")
    try:
        from gymnasium.utils.env_checker import check_env
        scores = synthetic_scores()
        split = p6_env.build_rl_split(scores, save=False)
        check_env(p6_env.VerificationEnv(scores, split, train=True),
                  skip_render_check=True)
        print("  PASS  check_env")
        results.append(True)
    except Exception as exc:                       # noqa: BLE001
        print(f"  FAIL  check_env -> {type(exc).__name__}: {exc}")
        results.append(False)

    # -- observation at reset ---------------------------------------------
    print("\nobservation after reset (one chunk heard)")
    env = make_env(True, row)
    obs = env._observe()
    results.append(check("running mean = first score", float(obs[0]), 0.5, 1e-6))
    results.append(check("last score = first score", float(obs[1]), 0.5, 1e-6))
    results.append(check("std = 0 with one sample", float(obs[2]), 0.0))
    results.append(check("progress = 1/5", float(obs[3]), 1 / config.MAX_CHUNKS, 1e-6))
    results.append(check("observation inside declared space",
                         env.observation_space.contains(obs), True))

    # -- the four decision outcomes ---------------------------------------
    print("\ndecision rewards (chunk 1's cost is charged on the first step)")

    env = make_env(True, row)
    _, r, term, _, info = env.step(ACTION_ACCEPT)
    results.append(check("genuine + accept = correct", r, C + P))
    results.append(check("  terminates", term, True))
    results.append(check("  marked correct", info["correct"], True))

    env = make_env(False, row)
    _, r, _, _, info = env.step(ACTION_ACCEPT)
    results.append(check("impostor + accept = FALSE ACCEPT",
                         r, config.REWARD_FALSE_ACCEPT + P))
    results.append(check("  flagged false_accept", info["false_accept"], True))

    env = make_env(True, row)
    _, r, _, _, info = env.step(ACTION_REJECT)
    results.append(check("genuine + reject = FALSE REJECT",
                         r, config.REWARD_FALSE_REJECT + P))
    results.append(check("  flagged false_reject", info["false_reject"], True))
    results.append(check("  false reject is heavier than false accept",
                         config.REWARD_FALSE_REJECT < config.REWARD_FALSE_ACCEPT, True))

    env = make_env(False, row)
    _, r, _, _, _ = env.step(ACTION_REJECT)
    results.append(check("impostor + reject = correct", r, C + P))

    # -- requesting chunks -------------------------------------------------
    print("\nrequesting more audio")
    env = make_env(True, row)
    obs, r, term, _, _ = env.step(ACTION_REQUEST)
    results.append(check("request costs one chunk (plus chunk 1)", r, 2 * P))
    results.append(check("  does not terminate", term, False))
    results.append(check("  now 2 chunks used", float(obs[3]), 2 / config.MAX_CHUNKS, 1e-6))
    results.append(check("  running mean of 0.5, 0.6", float(obs[0]), 0.55, 1e-6))
    results.append(check("  last score is chunk 2", float(obs[1]), 0.6, 1e-5))
    results.append(check("  std now non-zero", float(obs[2]) > 0, True))

    # -- accumulated cost over a full episode ------------------------------
    print("\ncost accounting over a whole episode")
    env = make_env(True, row)
    total = 0.0
    for _ in range(config.MAX_CHUNKS - 1):
        _, r, _, _, _ = env.step(ACTION_REQUEST)
        total += r
    _, r, _, _, info = env.step(ACTION_ACCEPT)
    total += r
    expected = config.MAX_CHUNKS * P + C
    results.append(check(f"5 chunks then accept = {expected:+.2f}", total, expected))
    results.append(check("  chunks_used reported as 5", info["chunks_used"],
                         config.MAX_CHUNKS))

    # -- the forced decision ----------------------------------------------
    print("\nforced decision at the chunk limit (fail closed)")
    env = make_env(True, row)
    for _ in range(config.MAX_CHUNKS - 1):
        env.step(ACTION_REQUEST)
    _, r, term, _, info = env.step(ACTION_REQUEST)          # no audio left
    results.append(check("request at limit terminates", term, True))
    results.append(check("  becomes a reject", info["decision"], "reject"))
    results.append(check("  flagged as forced", info["forced"], True))
    results.append(check("  genuine -> counted as false reject",
                         info["false_reject"], True))
    results.append(check("  reward is the false-reject penalty",
                         r, config.REWARD_FALSE_REJECT))
    results.append(check("  no 6th chunk was charged", info["chunks_used"],
                         config.MAX_CHUNKS))

    env = make_env(False, row)
    for _ in range(config.MAX_CHUNKS - 1):
        env.step(ACTION_REQUEST)
    _, r, _, _, info = env.step(ACTION_REQUEST)
    results.append(check("impostor forced reject is CORRECT", info["correct"], True))
    results.append(check("  reward is +1", r, config.REWARD_CORRECT))

    # -- episode balance in sampling mode ---------------------------------
    print("\nsampling mode")
    scores = synthetic_scores()
    split = p6_env.build_rl_split(scores, save=False)
    env = p6_env.VerificationEnv(scores, split, train=True)
    genuine = 0
    n = 3000
    for i in range(n):
        env.reset(seed=i if i == 0 else None)
        genuine += env._is_genuine
    frac = genuine / n
    results.append(check(f"roughly half genuine (got {frac:.3f})",
                         abs(frac - config.GENUINE_EPISODE_PROB) < 0.03, True))

    # -- replay mode is deterministic and exhaustive ----------------------
    print("\nreplay mode (evaluation)")
    pool = p6_env.EpisodePool(
        chunk_scores=np.arange(15, dtype=np.float32).reshape(3, 5) / 15.0,
        is_genuine=np.array([True, False, True]),
        speaker_index=np.zeros(3, dtype=int),
    )
    env = p6_env.VerificationEnv(scores, split, train=False, pool=pool)
    seen = []
    for _ in range(6):                      # two full passes
        env.reset()
        seen.append(env._is_genuine)
    results.append(check("walks the pool in order, then repeats",
                         seen, [True, False, True, True, False, True]))

    # -- the real split has no leaks --------------------------------------
    print("\nreal RL split")
    try:
        from . import p5_chunks
        real = p5_chunks.load_scores()
        rs = p6_env.build_rl_split(real, save=False)
        overlap_s = set(rs.train_speakers) & set(rs.eval_speakers)
        overlap_i = set(rs.train_impostors) & set(rs.eval_impostors)
        results.append(check("no enrolled speaker in both", len(overlap_s), 0))
        results.append(check("no impostor utterance in both", len(overlap_i), 0))
        results.append(check("all 30 speakers accounted for",
                             len(rs.train_speakers) + len(rs.eval_speakers), 30))
    except FileNotFoundError:
        print("  SKIP  Phase 5 scores not found")

    passed, total_n = sum(results), len(results)
    print("\n" + "=" * 70)
    print(f"{passed}/{total_n} checks passed")
    return 0 if passed == total_n else 1


if __name__ == "__main__":
    raise SystemExit(main())
