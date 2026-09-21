"""A runnable dry run of the whole pipeline, before any training happens.

    python -m src.demo

Two things:

  1. A STEP-BY-STEP TRACE of a few individual episodes, so you can see exactly
     what the agent sees and what it earns. This is the clearest way to check
     that the environment does what the design says.

  2. THE FULL POLICY COMPARISON across every policy, hand-written and learned,
     on identical held-out episodes. The PPO row appears automatically once
     Phase 7 has been trained; without trained models the table still renders
     and says so, rather than crashing.

The hand-tuned adaptive rule is the baseline that matters. It already reaches
the all-chunks accuracy at a lower chunk cost with no learning at all, so that,
not the fixed-threshold baseline, is what the learned policy has to beat.
"""

from __future__ import annotations

import numpy as np

from . import config, p5_chunks, p6_env, policies
from .p6_env import ACTION_NAMES


def trace_episode(env: p6_env.VerificationEnv, policy: policies.Policy,
                  title: str) -> None:
    obs, _ = env.reset()
    policy.reset()
    print(f"\n  {title}")
    print(f"    truth: {'GENUINE' if env._is_genuine else 'IMPOSTOR'}  "
          f"(the agent is not told this)")
    print(f"    all five chunk scores: "
          f"{np.array2string(env._episode_scores, precision=3, floatmode='fixed')}"
          f"   (revealed one at a time)")
    print(f"    {'step':<6}{'mean':>8}{'last':>8}{'std':>8}{'used':>7}"
          f"   {'action':<9}{'reward':>8}")

    total, step = 0.0, 0
    while True:
        step += 1
        action = policy.act(obs)
        shown = (f"    {step:<6}{obs[0]:>8.3f}{obs[1]:>8.3f}{obs[2]:>8.3f}"
                 f"{obs[3] * config.MAX_CHUNKS:>7.0f}   {ACTION_NAMES[action]:<9}")
        obs, reward, terminated, _, info = env.step(action)
        total += reward
        print(f"{shown}{reward:>8.2f}")
        if terminated:
            break

    verdict = "CORRECT" if info["correct"] else "WRONG"
    extra = " (forced at the chunk limit)" if info["forced"] else ""
    print(f"    -> {info['decision'].upper()} after {info['chunks_used']} chunk(s): "
          f"{verdict}{extra}.  total reward {total:+.2f}")


def main() -> int:
    config.ensure_dirs()
    config.set_seeds()

    print("=" * 78)
    print("DRY RUN: the pipeline end to end, with hand-written policies")
    print("=" * 78)

    scores = p5_chunks.load_scores()
    split = p6_env.build_rl_split(scores, save=False)
    train_pool = p6_env.make_train_pool(scores, split)
    eval_pool = p6_env.make_eval_pool(scores, split)

    print(f"\nheld-out episodes: {eval_pool.describe()}")
    print(f"training episodes: {train_pool.describe()}")
    print(f"held-out speakers: "
          f"{[split.speaker_ids[i] for i in split.eval_speakers]}")

    # -- tune the baselines on TRAINING episodes only ---------------------
    print("\n" + "=" * 78)
    print("TUNING (training episodes only -- the held-out set is not touched)")
    print("=" * 78)
    baselines, tuning = policies.build_baselines(train_pool)

    print(f"\n  first chunk only    threshold {tuning['threshold_k1']:+.4f}"
          f"   train reward {tuning['train_reward_k1']:+.3f}")
    print(f"  all {config.MAX_CHUNKS} chunks         threshold {tuning['threshold_kmax']:+.4f}"
          f"   train reward {tuning['train_reward_kmax']:+.3f}")
    print(f"  best fixed k = {tuning['best_k']}      threshold {tuning['threshold_best_k']:+.4f}"
          f"   train reward {tuning['train_reward_best_k']:+.3f}")
    print(f"  hysteresis          reject <= {tuning['hysteresis_lo']:+.4f}, "
          f"accept >= {tuning['hysteresis_hi']:+.4f}"
          f"   train reward {tuning['train_reward_hysteresis']:+.3f}")
    print("\n  Thresholds maximise the environment's own reward, not EER. Because a")
    print("  false reject costs twice a false accept, they sit deliberately permissive.")

    # -- traces ------------------------------------------------------------
    print("\n" + "=" * 78)
    print("WHAT ONE EPISODE LOOKS LIKE")
    print("=" * 78)

    hysteresis = baselines[-1]
    genuine_idx = int(np.flatnonzero(eval_pool.is_genuine)[0])
    impostor_idx = int(np.flatnonzero(~eval_pool.is_genuine)[0])

    # A hard case: the genuine episode with the lowest first-chunk score.
    genuine_rows = np.flatnonzero(eval_pool.is_genuine)
    hard_idx = int(genuine_rows[np.argmin(eval_pool.chunk_scores[genuine_rows, 0])])

    for idx, title in [
        (genuine_idx, "a typical GENUINE attempt"),
        (impostor_idx, "a typical IMPOSTOR attempt"),
        (hard_idx, "the HARDEST genuine attempt (lowest opening chunk score)"),
    ]:
        one = p6_env.EpisodePool(
            chunk_scores=eval_pool.chunk_scores[idx:idx + 1],
            is_genuine=eval_pool.is_genuine[idx:idx + 1],
            speaker_index=eval_pool.speaker_index[idx:idx + 1],
        )
        env = p6_env.VerificationEnv(scores, split, train=False, pool=one)
        trace_episode(env, hysteresis, title)

    # -- the comparison ----------------------------------------------------
    print("\n" + "=" * 78)
    print("POLICY COMPARISON ON HELD-OUT EPISODES")
    print("=" * 78)
    print(f"  {len(eval_pool)} episodes from {len(split.eval_speakers)} speakers the")
    print("  policies have never seen. Identical episodes for every policy.\n")

    outcomes = [policies.evaluate(p, scores, split, eval_pool) for p in baselines]

    # The per-chunk hand-tuned policy (Phase 7c), inserted directly after the
    # hysteresis row so the two hand-tuned rules sit together and the reader
    # can compare 3 constants against 10 at a glance.
    perk = None
    try:
        from . import p7c_perk_baseline
        perk = policies.evaluate(
            p7c_perk_baseline.tuned_policy(train_pool), scores, split, eval_pool)
        after_hyst = 1 + max(i for i, o in enumerate(outcomes)
                             if "hysteresis" in o.name)
        outcomes.insert(after_hyst, perk)
    except Exception as exc:                                  # noqa: BLE001
        print(f"  (per-chunk baseline unavailable: {type(exc).__name__}: {exc})")

    # The learned policy, if it has been trained. Imported lazily and guarded,
    # so this table still renders on a machine where Phase 7 has not been run.
    ppo = None
    try:
        from . import p7_eval
        ppo = p7_eval.ppo_row(scores, split, eval_pool)
    except Exception as exc:                                  # noqa: BLE001
        print(f"  (could not load PPO models: {type(exc).__name__}: {exc})")
    if ppo is not None:
        outcomes.append(ppo)

    print(policies.format_table(outcomes))
    if ppo is None:
        print("\n  NOTE: PPO has not been trained on this machine, so the learned")
        print("  policy row is missing. Train it with:  python -m src.p7_train")
    else:
        print(f"\n  The PPO row averages {ppo.n_runs} seeds; +/- is the standard")
        print("  deviation across them. A gap between policies only means")
        print("  something if it is larger than that spread.")

    import pandas as pd
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = config.TABLES_DIR / "demo_policy_comparison.csv"
    pd.DataFrame([o.row() for o in outcomes]).to_csv(out_csv, index=False)
    print(f"\n  wrote {out_csv}")

    floor = next(o for o in outcomes if o.name == "always reject")
    print(f"\n  Read 'acc' with care: the pool is {eval_pool.describe().split(': ')[1]},")
    print(f"  so ALWAYS REJECT scores {floor.accuracy * 100:.2f}% raw accuracy while being")
    print("  useless. Balanced accuracy and reward are the columns that mean something.")

    # -- how the adaptive policy spends its budget -------------------------
    hyst = next(o for o in outcomes if "hysteresis" in o.name)
    print("\n" + "=" * 78)
    print("HOW THE ADAPTIVE POLICY SPENDS AUDIO")
    print("=" * 78)
    for row in ([hyst, ppo] if ppo is not None else [hyst]):
        # An aggregated row sums its histogram over every run, so normalise by
        # n_runs * n rather than n, or the percentages exceed 100.
        total = row.n * row.n_runs
        print(f"\n  {row.name}, over {row.n} held-out episodes"
              + (f" x {row.n_runs} seeds" if row.n_runs > 1 else "") + ":")
        for k in sorted(row.chunk_histogram):
            n = row.chunk_histogram[k]
            bar = "#" * int(52 * n / total)
            print(f"    {k} chunk{'s' if k > 1 else ' '}  {n:>6}  "
                  f"{n / total:>6.1%}  {bar}")
        print(f"    mean {row.mean_chunks:.3f} chunks vs {config.MAX_CHUNKS:.2f} "
              f"for always-listen  "
              f"({100 * (1 - row.mean_chunks / config.MAX_CHUNKS):.0f}% less audio)")

    # -- what this means for Phase 7 ---------------------------------------
    all_chunks = next(o for o in outcomes if "all" in o.name)
    best_k = next(o for o in outcomes if "best k" in o.name)
    print("\n" + "=" * 78)
    print("THE COMPARISON THAT MATTERS")
    print("=" * 78)
    contenders = [all_chunks, best_k, hyst] + ([ppo] if ppo is not None else [])
    print(policies.format_table(contenders))
    print()
    if ppo is None:
        print("  A learned policy is only interesting if it lands ABOVE these on reward,")
        print("  or matches their accuracy at a lower chunk cost. Beating only")
        print("  'first chunk only' or 'always reject' would not be a result.")
    else:
        d_acc = (ppo.balanced_accuracy - hyst.balanced_accuracy) * 100
        sd_acc = (ppo.std or {}).get("balanced_accuracy", 0.0) * 100
        d_chunks = hyst.mean_chunks - ppo.mean_chunks
        sd_chunks = (ppo.std or {}).get("mean_chunks", 0.0)
        print(f"  PPO vs the hand-tuned rule:")
        print(f"    balanced accuracy  {d_acc:+.2f} points, seed spread "
              f"{sd_acc:.2f}  -> "
              f"{'inside the noise' if abs(d_acc) < sd_acc else 'outside the noise'}")
        print(f"    audio saved        {d_chunks:+.3f} chunks, seed spread "
              f"{sd_chunks:.3f}  -> "
              f"{'inside the noise' if abs(d_chunks) < sd_chunks else 'outside the noise'}")
        print(f"    audio vs always-listen  "
              f"{100 * (1 - ppo.mean_chunks / config.MAX_CHUNKS):.0f}% less")

    print("\n" + "=" * 78)
    print("COMPARISON COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
