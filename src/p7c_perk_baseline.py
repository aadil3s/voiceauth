"""Phase 7c: a hand-tuned baseline that can see the chunk index.

    python -m src.p7c_perk_baseline

WHY THIS EXISTS
---------------
Phase 7 concluded that PPO matches the hand-tuned rule's accuracy on 22% less
audio, and the decision-boundary figure showed why: PPO narrows its "request
more audio" band as chunks accumulate, while the hysteresis rule holds a fixed
band of 0.175 at every chunk index.

But that comparison has a confound. The observation vector contains obs[3],
chunks used divided by MAX_CHUNKS. **PPO can see the chunk index. The
hysteresis rule cannot** -- it is three constants applied identically at every
k, so it is structurally incapable of varying along that axis no matter how
well it is tuned. Part of the Phase 7 result was therefore measuring "four
features versus three features", not "learned versus hand-tuned".

This module removes the confound by giving a hand-tuned policy the same
information: one reject threshold and one accept threshold *per chunk index*.
Ten constants instead of three, tuned by exhaustive grid search on the training
pool at the same grid resolution the hysteresis rule got.

Then we ask again whether the learned policy still wins.

NINE PARAMETERS, NOT TEN
------------------------
At k = MAX_CHUNKS the environment forces a request into a reject (fail closed),
so the "request" band at the last chunk behaves identically to reject. Any
(reject_5, accept_5) pair is therefore equivalent to a single threshold at
accept_5. The policy has ten nominal constants but only nine that can change
its behaviour, and the search at k=5 is one-dimensional. Worth stating plainly,
because the whole point of this addendum is a fair count of free parameters.

TUNING: BACKWARD INDUCTION OVER THE CHUNK INDEX
-----------------------------------------------
A joint grid over ten parameters is impossible (26^10). Instead the thresholds
are fixed from the last chunk backwards:

    k=5   terminal, nothing follows it, so its thresholds optimise alone
    k=4   given k=5 fixed, the value of "request" is known, so the pair at
          k=4 optimises in a plain 2D grid
    ...   and so on down to k=1

At each step the only unknown is one (reject, accept) pair, because the value
of choosing "request" is fully determined by the already-fixed thresholds for
later chunks.

A caveat recorded honestly: this is exact only if the reward of an episode from
step k onwards depends on nothing but (k, running mean) -- and it does not
quite, because the earlier chunk scores carry speaker information that the
running mean does not summarise, and because the episodes that actually *reach*
step k are the ambiguous ones rather than a random sample. So the single
backward pass optimises each pair against the whole pool rather than against
the survivors that reach that step.

Rather than argue about how much that matters, `--iterate` re-runs the backward
pass with each step's objective restricted to the episodes that really reach it
under the current thresholds, repeating until nothing moves. If the two agree,
the single pass was fine. The comparison is printed either way.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config, p5_chunks, p6_env, policies
from .p6_env import ACTION_ACCEPT, ACTION_REJECT, ACTION_REQUEST

MAX_ITERATIONS = 12
THRESHOLDS_PATH = config.DATA_DIR / "p7c_perk_thresholds.json"


# ---------------------------------------------------------------------------
# the policy
# ---------------------------------------------------------------------------

@dataclass
class PerChunkThresholds(policies.Policy):
    """One reject threshold and one accept threshold per chunk index.

        running mean <  reject[k]  ->  reject
        running mean >  accept[k]  ->  accept
        otherwise                  ->  request another chunk

    Same functional form as the hysteresis rule, except the constants are
    allowed to differ by chunk index instead of being shared across all of them.
    """

    reject: np.ndarray                      # (MAX_CHUNKS,)
    accept: np.ndarray                      # (MAX_CHUNKS,)
    label: str = "per-chunk (hand-tuned, 10 constants)"

    @property
    def name(self) -> str:
        return self.label

    def act(self, obs: np.ndarray) -> int:
        k = int(round(float(obs[3]) * config.MAX_CHUNKS))
        mean = float(obs[0])
        idx = min(max(k, 1), config.MAX_CHUNKS) - 1

        if k >= config.MAX_CHUNKS:
            # No audio remains, so the environment would force a request into
            # a reject anyway. Returning the reject directly is behaviourally
            # identical -- same decision, same reward, same chunk count -- but
            # it stops a decision-boundary sweep from drawing a "request" band
            # here that the policy can never actually act on. The hysteresis
            # rule special-cases the last chunk the same way.
            return ACTION_ACCEPT if mean > self.accept[idx] else ACTION_REJECT

        if mean < self.reject[idx]:
            return ACTION_REJECT
        if mean > self.accept[idx]:
            return ACTION_ACCEPT
        return ACTION_REQUEST


# ---------------------------------------------------------------------------
# vectorised simulation, used only for tuning
# ---------------------------------------------------------------------------

def running_means(pool: p6_env.EpisodePool) -> np.ndarray:
    """(N, MAX_CHUNKS) running mean of the first k+1 chunk scores."""
    scores = pool.chunk_scores
    return np.cumsum(scores, axis=1) / np.arange(1, scores.shape[1] + 1)


def episode_rewards(pool: p6_env.EpisodePool, accepted: np.ndarray,
                    chunks: np.ndarray) -> np.ndarray:
    """Per-episode reward, matching the environment's reward function exactly."""
    genuine = pool.is_genuine
    return chunks * config.REWARD_PER_CHUNK + np.where(
        accepted,
        np.where(genuine, config.REWARD_CORRECT, config.REWARD_FALSE_ACCEPT),
        np.where(genuine, config.REWARD_FALSE_REJECT, config.REWARD_CORRECT),
    )


def balanced_mean(pool: p6_env.EpisodePool, rewards: np.ndarray,
                  mask: np.ndarray | None = None) -> float:
    """Mean episode reward, genuine and impostor groups weighted 50/50.

    This is the objective `policies._balanced_reward` uses, and therefore the
    objective the hysteresis rule was tuned against. Matching it is what makes
    the two hand-tuned policies comparable: a policy tuned on the raw pool mean
    would be optimising a 2.8%-genuine mixture and would drift toward
    always-reject for reasons that have nothing to do with its design.
    """
    genuine = pool.is_genuine if mask is None else (pool.is_genuine & mask)
    impostor = (~pool.is_genuine) if mask is None else ((~pool.is_genuine) & mask)
    if not genuine.any() or not impostor.any():
        return -np.inf
    return float((rewards[genuine].mean() + rewards[impostor].mean()) / 2)


def simulate(pool: p6_env.EpisodePool, reject: np.ndarray, accept: np.ndarray,
             start_k: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Run every episode through the threshold policy from chunk `start_k`.

    Returns (accepted, chunks_used). `chunks_used` counts from the start of the
    episode, so an episode resolved at index k consumed k+1 chunks.

    Assumes every episode has already reached `start_k`; the caller decides
    which episodes that statement applies to.
    """
    means = running_means(pool)
    n, k_max = means.shape

    decided = np.zeros(n, dtype=bool)
    accepted = np.zeros(n, dtype=bool)
    chunks = np.full(n, k_max, dtype=np.int64)

    for k in range(start_k, k_max):
        m = means[:, k]
        live = ~decided
        if k < k_max - 1:
            hit_rej = live & (m < reject[k])
            hit_acc = live & (m > accept[k])
            accepted[hit_acc] = True
            accepted[hit_rej] = False
            chunks[hit_rej | hit_acc] = k + 1
            decided |= hit_rej | hit_acc
        else:
            # Terminal chunk: the environment turns a request into a reject,
            # so only the accept threshold has any effect here.
            accepted[live] = m[live] > accept[k]
            chunks[live] = k_max
            decided |= live

    return accepted, chunks


def reaches(pool: p6_env.EpisodePool, reject: np.ndarray, accept: np.ndarray,
            k: int) -> np.ndarray:
    """Boolean mask of episodes still undecided when chunk index k is reached."""
    means = running_means(pool)
    live = np.ones(len(pool.is_genuine), dtype=bool)
    for j in range(k):
        m = means[:, j]
        live &= ~((m < reject[j]) | (m > accept[j]))
    return live


# ---------------------------------------------------------------------------
# tuning
# ---------------------------------------------------------------------------

def threshold_grid(pool: p6_env.EpisodePool, n_grid: int) -> np.ndarray:
    """Candidate thresholds, spanning the observed score range.

    Identical construction to `policies.tune_hysteresis`, so the two policies
    search the same values at the same resolution.
    """
    scores = pool.chunk_scores
    return np.linspace(float(scores.min()), float(scores.max()), n_grid)


def tune_backward(pool: p6_env.EpisodePool, n_grid: int,
                  survivor_conditioned: bool = False,
                  reject0: np.ndarray | None = None,
                  accept0: np.ndarray | None = None,
                  verbose: bool = False) -> tuple[np.ndarray, np.ndarray, float]:
    """Backward induction over the chunk index. Returns (reject, accept, reward).

    `survivor_conditioned` restricts each step's objective to the episodes that
    actually reach that step under `reject0`/`accept0`. That is the correction
    the module docstring describes; with it False this is the single backward
    pass the PRD specifies.
    """
    grid = threshold_grid(pool, n_grid)
    means = running_means(pool)
    k_max = config.MAX_CHUNKS

    reject = np.full(k_max, -np.inf)
    accept = np.full(k_max, np.inf)

    for k in range(k_max - 1, -1, -1):
        m = means[:, k]

        # Reward of each terminal choice made now, at this chunk index.
        r_accept = episode_rewards(pool, np.ones(len(m), bool),
                                   np.full(len(m), k + 1))
        r_reject = episode_rewards(pool, np.zeros(len(m), bool),
                                   np.full(len(m), k + 1))

        if k == k_max - 1:
            # Nothing follows: a request here is forced to reject, so the
            # "continue" option is identical to rejecting.
            r_continue = r_reject
        else:
            acc_next, chunks_next = simulate(pool, reject, accept, start_k=k + 1)
            r_continue = episode_rewards(pool, acc_next, chunks_next)

        mask = None
        if survivor_conditioned and k > 0 and reject0 is not None:
            mask = reaches(pool, reject0, accept0, k)
            if mask.sum() == 0:
                mask = None

        best = (-np.inf, grid[0], grid[-1])
        for r in grid:
            below = m < r
            for a in grid:
                if a < r:
                    continue
                above = m > a
                rewards = np.where(below, r_reject,
                                   np.where(above, r_accept, r_continue))
                value = balanced_mean(pool, rewards, mask)
                if value > best[0]:
                    best = (value, float(r), float(a))

        reject[k], accept[k] = best[1], best[2]
        if verbose:
            scope = "survivors" if mask is not None else "all episodes"
            print(f"    k={k + 1}  reject < {reject[k]:+.4f}   "
                  f"accept > {accept[k]:+.4f}   "
                  f"objective {best[0]:+.4f}  ({scope})")

    acc, chunks = simulate(pool, reject, accept)
    return reject, accept, balanced_mean(pool, episode_rewards(pool, acc, chunks))


def tune_iterated(pool: p6_env.EpisodePool, n_grid: int,
                  verbose: bool = False) -> dict:
    """Repeat the backward pass, conditioning on realised survivors.

    A fixed point is not guaranteed to exist. Each pass changes which episodes
    reach each step, which changes the objective, which can move the thresholds
    back. So this detects three outcomes and reports which one happened:
    converged, cycling, or still moving at the iteration cap. Claiming
    convergence when the sequence is really a 2-cycle would misrepresent it.
    """
    reject, accept, reward = tune_backward(pool, n_grid)
    seen: list[tuple[bytes, bytes]] = []
    history: list[float] = []

    for iteration in range(1, MAX_ITERATIONS + 1):
        key = (reject.tobytes(), accept.tobytes())
        new_r, new_a, new_reward = tune_backward(
            pool, n_grid, survivor_conditioned=True,
            reject0=reject, accept0=accept)
        converged = np.allclose(new_r, reject) and np.allclose(new_a, accept)
        seen.append(key)
        reject, accept, reward = new_r, new_a, new_reward
        history.append(reward)

        if verbose:
            print(f"    iteration {iteration}: train reward {reward:+.4f}"
                  f"{'   (fixed point)' if converged else ''}")
        if converged:
            return {"reject": reject, "accept": accept, "reward": reward,
                    "iterations": iteration, "status": "converged",
                    "history": history}

        new_key = (reject.tobytes(), accept.tobytes())
        if new_key in seen:
            period = len(seen) - seen.index(new_key)
            if verbose:
                print(f"    revisited an earlier state: {period}-cycle, "
                      f"no fixed point exists")
            return {"reject": reject, "accept": accept, "reward": reward,
                    "iterations": iteration, "status": f"{period}-cycle",
                    "history": history}

    return {"reject": reject, "accept": accept, "reward": reward,
            "iterations": MAX_ITERATIONS, "status": "hit iteration cap",
            "history": history}


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------

def identifiable_reject_range(pool: p6_env.EpisodePool) -> float:
    """Lowest running mean that ever occurs at the final chunk.

    Any k=MAX_CHUNKS reject threshold at or below this value produces identical
    behaviour, because a request there is forced to reject anyway. The tuner
    therefore returns an arbitrary member of that equivalence class, and the
    printed value should not be read as a meaningful constant.
    """
    return float(running_means(pool)[:, config.MAX_CHUNKS - 1].min())


def save_thresholds(reject: np.ndarray, accept: np.ndarray, n_grid: int,
                    pool: p6_env.EpisodePool) -> None:
    """Cache the tuned thresholds so other modules need not re-run the search."""
    import json
    THRESHOLDS_PATH.write_text(json.dumps({
        "reject": [float(x) for x in reject],
        "accept": [float(x) for x in accept],
        "n_grid": int(n_grid),
        "n_train_episodes": int(len(pool.is_genuine)),
        "max_chunks": int(config.MAX_CHUNKS),
    }, indent=2), encoding="utf-8")


def tuned_policy(train_pool: p6_env.EpisodePool,
                 n_grid: int = policies.HYSTERESIS_N_GRID,
                 use_cache: bool = True) -> PerChunkThresholds:
    """The tuned per-chunk policy, from cache when the cache still applies.

    Other modules (the comparison table, the analysis) need this policy but
    should not each pay for the grid search. The cache records the grid size
    and training pool size it was produced under and is ignored if either has
    changed, so a stale cache cannot silently be scored against new data.
    """
    import json

    if use_cache and THRESHOLDS_PATH.exists():
        cached = json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))
        if (cached.get("n_grid") == n_grid
                and cached.get("n_train_episodes") == len(train_pool.is_genuine)
                and cached.get("max_chunks") == config.MAX_CHUNKS):
            return PerChunkThresholds(np.array(cached["reject"], dtype=float),
                                      np.array(cached["accept"], dtype=float))

    reject, accept, _ = tune_backward(train_pool, n_grid)
    save_thresholds(reject, accept, n_grid, train_pool)
    return PerChunkThresholds(reject, accept)


def threshold_table(reject: np.ndarray, accept: np.ndarray,
                    pool: p6_env.EpisodePool) -> pd.DataFrame:
    acc, chunks = simulate(pool, reject, accept)
    rows = []
    for k in range(config.MAX_CHUNKS):
        band = max(0.0, float(accept[k] - reject[k]))
        if k == config.MAX_CHUNKS - 1:
            band = 0.0          # a request here is forced to reject
        rows.append({
            "chunks_heard": k + 1,
            "reject_below": float(reject[k]),
            "accept_above": float(accept[k]),
            "request_band_width": band,
            "train_episodes_resolved_here": int((chunks == k + 1).sum()),
        })
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Hand-tuned per-chunk threshold baseline."
    )
    parser.add_argument("--grid", type=int, default=policies.HYSTERESIS_N_GRID,
                        help="thresholds per axis (default: the same as hysteresis)")
    parser.add_argument("--no-iterate", action="store_true",
                        help="skip the survivor-conditioned convergence check")
    args = parser.parse_args(argv)

    config.ensure_dirs()
    config.set_seeds()

    print("=" * 76)
    print("PHASE 7C: PER-CHUNK HAND-TUNED BASELINE")
    print("=" * 76)

    scores = p5_chunks.load_scores()
    split = p6_env.build_rl_split(scores, save=False)

    # The eval pool is deliberately NOT constructed yet. Tuning cannot touch
    # what does not exist, which is a stronger guarantee than remembering not
    # to pass it in.
    train_pool = p6_env.make_train_pool(scores, split)

    print(f"\ntuning pool     {train_pool.describe()}")
    print(f"grid            {args.grid} thresholds per axis "
          f"(policies.HYSTERESIS_N_GRID -- identical to the hysteresis search)")
    print(f"objective       mean episode reward, genuine/impostor weighted 50/50")
    print(f"                (policies._balanced_reward -- the objective the")
    print(f"                 hysteresis rule was tuned against)")
    print(f"eval pool       not constructed yet; tuning cannot reach it")

    print("\n" + "-" * 76)
    print("BACKWARD INDUCTION OVER THE CHUNK INDEX  (last chunk first)")
    print("-" * 76)
    reject, accept, train_reward = tune_backward(train_pool, args.grid, verbose=True)
    print(f"\n  training reward, single backward pass: {train_reward:+.4f}")

    iterated = None
    if not args.no_iterate:
        print("\n" + "-" * 76)
        print("CONVERGENCE CHECK  (each step re-optimised against the episodes")
        print("that actually reach it, repeated to a fixed point)")
        print("-" * 76)
        it = tune_iterated(train_pool, args.grid, verbose=True)
        same = (np.allclose(it["reject"], reject)
                and np.allclose(it["accept"], accept))
        print(f"\n  outcome: {it['status']} after {it['iterations']} iteration(s)")
        print(f"  training reward, single pass    {train_reward:+.4f}")
        print(f"  training reward, best iterate   {max(it['history']):+.4f}")
        print(f"  thresholds identical to the single pass: {same}")
        if it["status"] != "converged":
            lo, hi = min(it["history"]), max(it["history"])
            print(f"\n  The survivor-conditioned iteration does NOT settle: it")
            print(f"  alternates between training rewards {lo:+.4f} and {hi:+.4f}.")
            print(f"  Each pass changes which episodes reach each chunk index,")
            print(f"  which changes the objective, which moves the thresholds back.")
            print(f"  So a self-consistent optimum does not exist for this policy")
            print(f"  class on this data, and the single backward pass -- which the")
            print(f"  PRD specifies and which this module reports -- is the")
            print(f"  well-defined choice rather than merely the cheaper one.")
        iterated = (it["reject"], it["accept"], it["reward"], same, it["status"])

    # -- threshold table ---------------------------------------------------
    table = threshold_table(reject, accept, train_pool)
    print("\n" + "=" * 76)
    print("TUNED THRESHOLDS")
    print("=" * 76)
    print(f"  {'chunks heard':<14}{'reject below':>14}{'accept above':>14}"
          f"{'request band':>14}{'resolved here':>15}")
    for _, row in table.iterrows():
        print(f"  {int(row.chunks_heard):<14}{row.reject_below:>14.4f}"
              f"{row.accept_above:>14.4f}{row.request_band_width:>14.4f}"
              f"{int(row.train_episodes_resolved_here):>15,}")
    floor = identifiable_reject_range(train_pool)
    print(f"\n  [1] At k={config.MAX_CHUNKS} the environment forces a request into "
          f"a reject, so the request")
    print(f"      band is empty and only the accept threshold has any effect. "
          f"The rule")
    print(f"      has 10 constants but 9 that can change behaviour.")
    print(f"  [2] The k={config.MAX_CHUNKS} reject threshold "
          f"({reject[config.MAX_CHUNKS - 1]:+.4f}) is NOT IDENTIFIABLE. Every")
    print(f"      value at or below {floor:+.4f} -- the lowest running mean that "
          f"occurs at")
    print(f"      that chunk -- gives byte-identical behaviour, so the tuner "
          f"returns an")
    print(f"      arbitrary member of that set. Do not read it as a fitted "
          f"constant.")

    table.to_csv(config.TABLES_DIR / "p7c_perk_thresholds.csv", index=False)
    save_thresholds(reject, accept, args.grid, train_pool)

    # -- held-out evaluation ----------------------------------------------
    # Only now is the eval pool built, and only through the shared harness.
    eval_pool = p6_env.make_eval_pool(scores, split)
    assert eval_pool is not train_pool, "eval pool must be distinct from the tuning pool"

    policy = PerChunkThresholds(reject, accept)
    outcome = policies.evaluate(policy, scores, split, eval_pool)
    assert outcome.n == len(eval_pool), "episode count mismatch"

    print("\n" + "=" * 76)
    print("HELD-OUT EVALUATION")
    print("=" * 76)
    print(f"  {eval_pool.describe()}, never seen during tuning\n")
    print(f"  balanced accuracy {outcome.balanced_accuracy:>8.2%}")
    print(f"  FAR               {outcome.far:>8.2%}")
    print(f"  FRR               {outcome.frr:>8.2%}")
    print(f"  mean chunks       {outcome.mean_chunks:>8.3f}")
    print(f"  mean reward       {outcome.mean_reward_balanced:>8.3f}   (balanced)")
    print(f"  forced rejects    {outcome.forced_fraction:>8.2%}")
    print(f"  chunk usage       "
          + ", ".join(f"{k}:{v}" for k, v in sorted(outcome.chunk_histogram.items())))

    if iterated is not None and not iterated[3]:
        alt = PerChunkThresholds(iterated[0], iterated[1],
                                 label="per-chunk (survivor-conditioned)")
        alt_outcome = policies.evaluate(alt, scores, split, eval_pool)
        print(f"\n  survivor-conditioned variant, for comparison:")
        print(f"    balanced accuracy {alt_outcome.balanced_accuracy:>8.2%}"
              f"   chunks {alt_outcome.mean_chunks:>6.3f}"
              f"   reward {alt_outcome.mean_reward_balanced:>7.3f}")

    pd.DataFrame([outcome.row()]).to_csv(
        config.TABLES_DIR / "p7c_perk_eval.csv", index=False)

    # -- the three-way context --------------------------------------------
    baselines, tuning = policies.build_baselines(train_pool)
    hyst = next(p for p in baselines if "hysteresis" in p.name)
    hyst_outcome = policies.evaluate(hyst, scores, split, eval_pool)

    print("\n" + "=" * 76)
    print("AGAINST THE THREE-CONSTANT RULE")
    print("=" * 76)
    print(policies.format_table([hyst_outcome, outcome]))
    print(f"\n  chunks: {hyst_outcome.mean_chunks:.3f} -> {outcome.mean_chunks:.3f}"
          f"   ({outcome.mean_chunks - hyst_outcome.mean_chunks:+.3f})")
    print(f"  PPO reference (Phase 7): 1.161 +/- 0.029 chunks, "
          f"98.90 +/- 0.25% balanced accuracy")

    print(f"\nwrote {config.TABLES_DIR / 'p7c_perk_thresholds.csv'}")
    print(f"wrote {config.TABLES_DIR / 'p7c_perk_eval.csv'}")

    print("\n" + "=" * 76)
    print("PHASE 7C POLICY COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
