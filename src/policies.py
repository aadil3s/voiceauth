"""Decision policies and the evaluation harness they share.

A POLICY is just a function from the four-number observation to one of the
three actions. That is all PPO will produce too, so the hand-written policies
here and the learned one in Phase 7 are interchangeable and are scored by
exactly the same code on exactly the same held-out episodes.

The policies here are the baselines the learned policy has to beat:

  AlwaysReject      the "do nothing" floor. On a 6% genuine evaluation pool
                    this scores 94% raw accuracy while being useless, which is
                    why raw accuracy is reported alongside balanced accuracy.
  FixedK            listen to exactly k chunks, then threshold the running
                    mean. k=1 is "decide immediately", k=5 is "always listen
                    to everything", and best-k is chosen on training data.
  Hysteresis        a hand-written adaptive rule: accept if the running mean is
                    clearly high, reject if clearly low, otherwise pay for
                    another chunk. This is the obvious non-learned way to do
                    what the RL policy is supposed to learn, so if PPO cannot
                    beat it, that is worth knowing.

THRESHOLD SELECTION, AND WHY IT IS NOT THE EER THRESHOLD
--------------------------------------------------------
PPO maximises the environment's reward, which is asymmetric: a false reject
costs -2.0 and a false accept only -1.0. The threshold that maximises that
reward is therefore deliberately permissive, and is NOT the EER threshold
(where the two error rates are equal by definition). Giving the fixed baselines
EER thresholds would have them optimising a different objective from the
learned policy, and RL would "win" by construction. So every threshold here is
chosen by maximising the same expected reward, on TRAINING episodes only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import config, p6_env
from .p6_env import ACTION_ACCEPT, ACTION_REJECT, ACTION_REQUEST


# ---------------------------------------------------------------------------
# policies
# ---------------------------------------------------------------------------

class Policy:
    """Base class. `act` maps one observation to one action."""

    name = "policy"

    def act(self, obs: np.ndarray) -> int:            # pragma: no cover
        raise NotImplementedError

    def reset(self) -> None:
        pass


class AlwaysAccept(Policy):
    name = "always accept"

    def act(self, obs: np.ndarray) -> int:
        return ACTION_ACCEPT


class AlwaysReject(Policy):
    name = "always reject"

    def act(self, obs: np.ndarray) -> int:
        return ACTION_REJECT


class RandomPolicy(Policy):
    name = "random"

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, obs: np.ndarray) -> int:
        return int(self.rng.integers(3))


@dataclass
class FixedK(Policy):
    """Listen to exactly k chunks, then threshold the running mean."""

    k: int
    threshold: float
    label: str | None = None

    @property
    def name(self) -> str:
        return self.label or f"fixed k={self.k}"

    def act(self, obs: np.ndarray) -> int:
        chunks_used = int(round(obs[3] * config.MAX_CHUNKS))
        if chunks_used < self.k:
            return ACTION_REQUEST
        return ACTION_ACCEPT if obs[0] >= self.threshold else ACTION_REJECT


@dataclass
class Hysteresis(Policy):
    """Adaptive: decide early when the evidence is clear, otherwise listen on.

    accept  if running mean >= hi
    reject  if running mean <= lo
    else    request another chunk

    At the chunk limit there is no "listen on" option, so it falls back to a
    single threshold. Setting lo == hi == final collapses this to FixedK(1),
    and setting hi = +inf, lo = -inf collapses it to FixedK(5), so the tuned
    version cannot be worse than either on the data it was tuned on.
    """

    lo: float
    hi: float
    final: float
    label: str = "hysteresis (hand-tuned, 3 constants)"

    @property
    def name(self) -> str:
        return self.label

    def act(self, obs: np.ndarray) -> int:
        mean = float(obs[0])
        chunks_used = int(round(obs[3] * config.MAX_CHUNKS))
        if chunks_used >= config.MAX_CHUNKS:
            return ACTION_ACCEPT if mean >= self.final else ACTION_REJECT
        if mean >= self.hi:
            return ACTION_ACCEPT
        if mean <= self.lo:
            return ACTION_REJECT
        return ACTION_REQUEST


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------

@dataclass
class Outcome:
    """What a policy did over one pool of episodes."""

    name: str
    n: int
    n_genuine: int
    accuracy: float
    balanced_accuracy: float
    far: float
    frr: float
    mean_chunks: float
    mean_reward_pool: float
    mean_reward_balanced: float
    forced_fraction: float
    accept_rate: float
    chunk_histogram: dict[int, int] = field(default_factory=dict)
    # Populated only for rows that average several runs (the PPO row averages
    # three seeds). Keys match the attribute names they describe.
    std: dict[str, float] | None = None
    n_runs: int = 1

    def row(self) -> dict:
        out = {
            "policy": self.name,
            "n_runs": self.n_runs,
            "accuracy_pct": self.accuracy * 100,
            "balanced_accuracy_pct": self.balanced_accuracy * 100,
            "far_pct": self.far * 100,
            "frr_pct": self.frr * 100,
            "mean_chunks": self.mean_chunks,
            "mean_reward_balanced": self.mean_reward_balanced,
            "mean_reward_pool": self.mean_reward_pool,
            "forced_pct": self.forced_fraction * 100,
        }
        for key in ("balanced_accuracy", "far", "frr", "mean_chunks",
                    "mean_reward_balanced"):
            scale = 1.0 if "chunks" in key or "reward" in key else 100.0
            out[f"{key}_std"] = (self.std or {}).get(key, np.nan)
            if not np.isnan(out[f"{key}_std"]):
                out[f"{key}_std"] *= scale
        return out


def aggregate(outcomes: list[Outcome], name: str) -> Outcome:
    """Average several runs of the same policy into one row carrying spread.

    The standard deviation is the point of running more than one seed: a gap
    between two policies only means something if it is larger than the gap
    between two runs of the same policy.
    """
    if not outcomes:
        raise ValueError("nothing to aggregate")

    fields = ["accuracy", "balanced_accuracy", "far", "frr", "mean_chunks",
              "mean_reward_pool", "mean_reward_balanced", "forced_fraction",
              "accept_rate"]
    mean = {f: float(np.mean([getattr(o, f) for o in outcomes])) for f in fields}
    # ddof=1: these are a sample of possible seeds, not the whole population.
    spread = {f: (float(np.std([getattr(o, f) for o in outcomes], ddof=1))
                  if len(outcomes) > 1 else 0.0) for f in fields}
    spread["mean_reward_balanced"] = spread["mean_reward_balanced"]

    merged: dict[int, int] = {}
    for o in outcomes:
        for k, v in o.chunk_histogram.items():
            merged[k] = merged.get(k, 0) + v

    return Outcome(
        name=name,
        n=outcomes[0].n,
        n_genuine=outcomes[0].n_genuine,
        chunk_histogram=merged,
        std=spread,
        n_runs=len(outcomes),
        **{f: mean[f] for f in fields},
    )


def run_episodes(policy: Policy, scores: dict, split: p6_env.RLSplit,
                 pool: p6_env.EpisodePool) -> dict[str, np.ndarray]:
    """Run `policy` over every episode in `pool` and return per-episode arrays.

    Stepping the environment rather than computing the answer analytically is
    deliberate: it means the reported numbers exercise the same code PPO trains
    against, so an environment bug shows up here too.

    `evaluate` summarises these arrays; `p7_analysis` needs them episode by
    episode to compare two policies' decisions. Both go through this one loop,
    so a summary and a per-episode comparison can never disagree.
    """
    env = p6_env.VerificationEnv(scores, split, train=False, pool=pool)

    rewards, chunks, correct, genuine = [], [], [], []
    accepted, forced_flags = [], []

    for _ in range(len(pool)):
        obs, _ = env.reset()
        policy.reset()
        total = 0.0
        while True:
            action = policy.act(obs)
            obs, reward, terminated, _, info = env.step(action)
            total += reward
            if terminated:
                break
        rewards.append(total)
        chunks.append(info["chunks_used"])
        correct.append(info["correct"])
        genuine.append(info["is_genuine"])
        accepted.append(info["decision"] == "accept")
        forced_flags.append(info["forced"])

    return {
        "reward": np.array(rewards, dtype=np.float64),
        "chunks": np.array(chunks, dtype=np.int64),
        "correct": np.array(correct, dtype=bool),
        "genuine": np.array(genuine, dtype=bool),
        "accepted": np.array(accepted, dtype=bool),
        "forced": np.array(forced_flags, dtype=bool),
    }


def evaluate(policy: Policy, scores: dict, split: p6_env.RLSplit,
             pool: p6_env.EpisodePool) -> Outcome:
    """Run `policy` over every episode in `pool` and summarise the result."""
    ep = run_episodes(policy, scores, split, pool)

    rewards, chunks = ep["reward"], ep["chunks"]
    correct, genuine, accepted = ep["correct"], ep["genuine"], ep["accepted"]

    false_accepts = int((accepted & ~genuine).sum())
    false_rejects = int((~accepted & genuine).sum())
    forced = int(ep["forced"].sum())
    accepts = int(accepted.sum())

    n_gen = int(genuine.sum())
    n_imp = len(genuine) - n_gen

    far = false_accepts / n_imp if n_imp else float("nan")
    frr = false_rejects / n_gen if n_gen else float("nan")

    # Balanced figures weight the genuine and impostor groups equally, which
    # is the prevalence the policy was trained under and the only fair way to
    # compare on a pool that is 6% genuine.
    acc_gen = correct[genuine].mean() if n_gen else float("nan")
    acc_imp = correct[~genuine].mean() if n_imp else float("nan")
    rew_gen = rewards[genuine].mean() if n_gen else float("nan")
    rew_imp = rewards[~genuine].mean() if n_imp else float("nan")

    hist = {int(k): int(v) for k, v in
            zip(*np.unique(chunks, return_counts=True))}

    return Outcome(
        name=policy.name,
        n=len(pool),
        n_genuine=n_gen,
        accuracy=float(correct.mean()),
        balanced_accuracy=float((acc_gen + acc_imp) / 2),
        far=float(far),
        frr=float(frr),
        mean_chunks=float(chunks.mean()),
        mean_reward_pool=float(rewards.mean()),
        mean_reward_balanced=float((rew_gen + rew_imp) / 2),
        forced_fraction=float(forced / len(pool)),
        accept_rate=float(accepts / len(pool)),
        chunk_histogram=hist,
    )


# ---------------------------------------------------------------------------
# tuning, on training episodes only
# ---------------------------------------------------------------------------

def _balanced_reward(pool: p6_env.EpisodePool, accepted: np.ndarray,
                     chunks: np.ndarray) -> float:
    """Expected reward of a set of decisions, weighting genuine 50 / impostor 50."""
    genuine = pool.is_genuine
    reward = chunks * config.REWARD_PER_CHUNK
    reward = reward + np.where(
        accepted,
        np.where(genuine, config.REWARD_CORRECT, config.REWARD_FALSE_ACCEPT),
        np.where(genuine, config.REWARD_FALSE_REJECT, config.REWARD_CORRECT),
    )
    return float((reward[genuine].mean() + reward[~genuine].mean()) / 2)


def tune_fixed_k(pool: p6_env.EpisodePool, k: int,
                 n_grid: int = 400) -> tuple[float, float]:
    """Best threshold for a fixed-k policy. Returns (threshold, balanced reward)."""
    means = pool.chunk_scores[:, :k].mean(axis=1)
    grid = np.linspace(means.min() - 1e-3, means.max() + 1e-3, n_grid)
    chunks = np.full(len(pool), k)

    best_t, best_r = grid[0], -np.inf
    for t in grid:
        r = _balanced_reward(pool, means >= t, chunks)
        if r > best_r:
            best_t, best_r = float(t), r
    return best_t, best_r


def choose_best_k(pool: p6_env.EpisodePool) -> tuple[int, float, float]:
    """Pick the fixed k with the highest tuned reward. Training data only."""
    best = (1, 0.0, -np.inf)
    for k in range(1, config.MAX_CHUNKS + 1):
        t, r = tune_fixed_k(pool, k)
        if r > best[2]:
            best = (k, t, r)
    return best


# Grid resolution per threshold axis for every hand-tuned policy. Promoted
# from a bare default argument to a named constant so that Phase 7c's
# per-chunk policy searches at exactly the same resolution: whichever policy
# got the finer grid would win on search budget rather than on design.
HYSTERESIS_N_GRID = 26


def tune_hysteresis(pool: p6_env.EpisodePool, final_threshold: float,
                    n_grid: int = HYSTERESIS_N_GRID) -> tuple[float, float, float]:
    """Grid search (lo, hi) for the adaptive rule. Returns (lo, hi, reward).

    Simulated in closed form rather than by stepping the environment: the rule
    is deterministic given the score sequence, so the outcome can be computed
    directly, which makes a 26x26 grid cheap.
    """
    scores = pool.chunk_scores
    running = np.cumsum(scores, axis=1) / np.arange(1, scores.shape[1] + 1)

    lows = np.linspace(scores.min(), scores.max(), n_grid)
    highs = np.linspace(scores.min(), scores.max(), n_grid)

    best = (0.0, 0.0, -np.inf)
    for lo in lows:
        for hi in highs:
            if hi < lo:
                continue
            decided = np.zeros(len(pool), dtype=bool)
            accepted = np.zeros(len(pool), dtype=bool)
            chunks = np.full(len(pool), config.MAX_CHUNKS)

            for k in range(config.MAX_CHUNKS):
                mean_k = running[:, k]
                if k < config.MAX_CHUNKS - 1:
                    hit_hi = (~decided) & (mean_k >= hi)
                    hit_lo = (~decided) & (mean_k <= lo)
                    for mask, verdict in ((hit_hi, True), (hit_lo, False)):
                        accepted[mask] = verdict
                        chunks[mask] = k + 1
                        decided[mask] = True
                else:
                    accepted[~decided] = mean_k[~decided] >= final_threshold
                    chunks[~decided] = config.MAX_CHUNKS

            r = _balanced_reward(pool, accepted, chunks)
            if r > best[2]:
                best = (float(lo), float(hi), r)
    return best


def build_baselines(train_pool: p6_env.EpisodePool) -> tuple[list[Policy], dict]:
    """Every non-learned policy, with thresholds tuned on TRAINING episodes."""
    t1, r1 = tune_fixed_k(train_pool, 1)
    tmax, rmax = tune_fixed_k(train_pool, config.MAX_CHUNKS)
    best_k, tbest, rbest = choose_best_k(train_pool)
    lo, hi, rhyst = tune_hysteresis(train_pool, final_threshold=tmax)

    policies: list[Policy] = [
        AlwaysReject(),
        AlwaysAccept(),
        RandomPolicy(seed=config.SEED),
        FixedK(1, t1, label="fixed threshold, first chunk only"),
        FixedK(config.MAX_CHUNKS, tmax, label=f"fixed threshold, all {config.MAX_CHUNKS} chunks"),
        FixedK(best_k, tbest, label=f"fixed threshold, best k={best_k}"),
        Hysteresis(lo, hi, tmax),
    ]

    tuning = {
        "threshold_k1": t1, "train_reward_k1": r1,
        "threshold_kmax": tmax, "train_reward_kmax": rmax,
        "best_k": best_k, "threshold_best_k": tbest, "train_reward_best_k": rbest,
        "hysteresis_lo": lo, "hysteresis_hi": hi, "train_reward_hysteresis": rhyst,
    }
    return policies, tuning


def format_table(outcomes: list[Outcome]) -> str:
    """A fixed-width comparison table.

    Rows that average several runs show mean +/- standard deviation in the
    three columns where the spread changes how the number should be read.
    """
    head = (f"  {'policy':<40}{'bal.acc':>16}{'FAR':>8}{'FRR':>8}"
            f"{'chunks':>15}{'reward':>17}")
    lines = [head, "  " + "-" * (len(head) - 2)]

    for o in outcomes:
        s = o.std or {}

        def cell(value: float, key: str, width: int, pct: bool, dp: int) -> str:
            sd = s.get(key)
            unit = "%" if pct else ""
            scale = 100.0 if pct else 1.0
            if sd is None:
                return f"{value * scale:.{dp}f}{unit}".rjust(width)
            # ASCII "+/-" rather than the ± glyph: the Windows console uses
            # cp1252 and renders it as a replacement character.
            return f"{value * scale:.{dp}f}+/-{sd * scale:.{dp}f}{unit}".rjust(width)

        lines.append(
            f"  {o.name:<40}"
            + cell(o.balanced_accuracy, "balanced_accuracy", 16, True, 2)
            + f"{o.far * 100:>7.2f}%{o.frr * 100:>7.2f}%"
            + cell(o.mean_chunks, "mean_chunks", 15, False, 3)
            + cell(o.mean_reward_balanced, "mean_reward_balanced", 17, False, 3)
        )
    return "\n".join(lines)
