"""Phase 7, step 1: train PPO on the verification environment.

    python -m src.p7_train --smoke     one seed, 20k steps, to prove the wiring
    python -m src.p7_train             all three seeds, 200k steps each
    python -m src.p7_train --timesteps 50000 --seeds 11

WHAT PPO IS DOING HERE
----------------------
PPO (Proximal Policy Optimization) is a reinforcement learning algorithm. It
runs the policy in the environment, watches which actions earned reward, and
nudges the network towards the ones that did. "Proximal" means each update is
deliberately small: a large jump can destroy a working policy, so PPO clips how
far the new behaviour may drift from the old one per update.

The thing being trained is tiny -- a network reading four numbers and choosing
between three actions. It is NOT learning to recognise voices. The frozen
encoder already did that, and none of it is touched here. All the policy learns
is *when it has heard enough*: accept now, reject now, or spend another second
of battery.

WHAT TO WATCH
-------------
`ep_rew_mean` in the training output is the average reward over the last 100
episodes, and it is the single number that says whether learning is happening.
Useful reference points from the environment:

    +0.95   best possible episode (correct decision on one chunk)
    -2.25   worst possible (false reject after five chunks)
    +0.908  what the hand-tuned hysteresis rule scores on held-out data

Note that ep_rew_mean here is measured on the TRAINING distribution, which is
~50% genuine, whereas evaluation uses the realistic 6.2%-genuine pool. The two
numbers are not directly comparable, and that mismatch is intentional: training
on a balanced stream stops the policy from learning "always reject", which
would score 93.75% on the evaluation prevalence while being useless.

TRAINING NEVER SEES THE HELD-OUT SPEAKERS. The environment is built with
train=True, so it samples only from the 20 training speakers and their impostor
utterances. The 10 evaluation speakers are untouched until p7_eval.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from . import config, p5_chunks, p6_env

# Distinct from config.SEED (1337) and config.SEED_RL_SPLIT (1340) on purpose:
# policy initialisation variance must be independent of which speakers landed
# in the training split, or the three runs would not be independent.
PPO_SEEDS: tuple[int, ...] = (11, 22, 33)
TOTAL_TIMESTEPS: int = 200_000
SMOKE_TIMESTEPS: int = 20_000
SMOKE_SEED: int = PPO_SEEDS[0]


def model_path(seed: int) -> Path:
    return config.MODELS_DIR / f"ppo_seed{seed}.zip"


def monitor_stem(seed: int) -> Path:
    """Monitor appends '.monitor.csv' to whatever stem it is given."""
    return config.MONITOR_DIR / f"ppo_seed{seed}"


def make_train_env(scores: dict, split: p6_env.RLSplit, seed: int):
    """Sampling-mode training environment, wrapped so episodes are logged.

    Monitor records the reward and length of every finished episode to a CSV.
    Without it, Stable-Baselines3 has no episode statistics to report, so
    `ep_rew_mean` never appears and the learning curves are empty.
    """
    from stable_baselines3.common.monitor import Monitor

    env = p6_env.VerificationEnv(scores, split, train=True, pool=None)
    env.reset(seed=seed)
    return Monitor(env, filename=str(monitor_stem(seed)))


def read_monitor(seed: int) -> np.ndarray:
    """Episode rewards, in order, from the Monitor CSV.

    The first line is a JSON header comment, hence skiprows=1.
    """
    import pandas as pd

    path = Path(str(monitor_stem(seed)) + ".monitor.csv")
    if not path.exists():
        return np.zeros(0, dtype=np.float64)
    return pd.read_csv(path, skiprows=1)["r"].to_numpy(dtype=np.float64)


def rolling_mean(rewards: np.ndarray, window: int = 100) -> np.ndarray:
    """The same statistic Stable-Baselines3 prints as ep_rew_mean."""
    if rewards.size == 0:
        return rewards
    out = np.empty(rewards.size, dtype=np.float64)
    for i in range(rewards.size):
        out[i] = rewards[max(0, i - window + 1): i + 1].mean()
    return out


def train_one(scores: dict, split: p6_env.RLSplit, seed: int,
              timesteps: int, verbose: int = 1) -> dict:
    """Train a single seed and save the model. Returns a summary dict."""
    from stable_baselines3 import PPO

    print("\n" + "=" * 70)
    print(f"SEED {seed}   {timesteps:,} timesteps")
    print("=" * 70)

    env = make_train_env(scores, split, seed)

    # Stable-Baselines3 defaults throughout, per the PRD: no hyperparameter
    # tuning. MlpPolicy's default architecture is already two hidden layers of
    # 64 units, which matches what the brief asked for.
    model = PPO(
        "MlpPolicy",
        env,
        seed=seed,
        verbose=verbose,
        tensorboard_log=str(config.TENSORBOARD_DIR),
    )

    started = time.perf_counter()
    model.learn(total_timesteps=timesteps, tb_log_name=f"ppo_seed{seed}")
    elapsed = time.perf_counter() - started

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(str(model_path(seed)))

    rewards = read_monitor(seed)
    curve = rolling_mean(rewards)
    final = float(curve[-1]) if curve.size else float("nan")

    print(f"\nseed {seed} finished in {elapsed:.1f}s "
          f"({timesteps / max(elapsed, 1e-9):,.0f} steps/s)")
    print(f"  episodes completed   {rewards.size:,}")
    print(f"  final ep_rew_mean    {final:+.4f}")
    print(f"  model saved          {model_path(seed)}")
    print(f"  episode log          {monitor_stem(seed)}.monitor.csv")

    return {
        "seed": seed,
        "timesteps": timesteps,
        "seconds": elapsed,
        "n_episodes": int(rewards.size),
        "final_ep_rew_mean": final,
        "rewards": rewards,
        "curve": curve,
    }


def print_progression(result: dict, n_points: int = 10) -> None:
    """Show ep_rew_mean at intervals through training, not just at the end.

    A single final number cannot distinguish "learned steadily" from "collapsed
    early and never recovered", which is exactly what a smoke run needs to rule
    out.
    """
    curve = result["curve"]
    if curve.size == 0:
        print("  no episodes recorded -- Monitor wiring is broken")
        return

    print(f"\n  ep_rew_mean progression (rolling mean of last 100 episodes)")
    print(f"  {'episode':>9}{'~timestep':>12}{'ep_rew_mean':>14}")
    steps_per_episode = result["timesteps"] / max(curve.size, 1)
    for i in np.linspace(0, curve.size - 1, min(n_points, curve.size)).astype(int):
        approx_step = int((i + 1) * steps_per_episode)
        bar = "#" * max(0, int((curve[i] + 2.25) / 3.2 * 34))
        print(f"  {i + 1:>9,}{approx_step:>12,}{curve[i]:>14.4f}   {bar}")

    first = float(curve[min(99, curve.size - 1)])
    last = float(curve[-1])
    print(f"\n  first 100 episodes   {first:+.4f}")
    print(f"  final 100 episodes   {last:+.4f}")
    print(f"  change               {last - first:+.4f}"
          f"   {'(learning)' if last > first else '(NOT improving)'}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train PPO on the verification environment."
    )
    parser.add_argument("--smoke", action="store_true",
                        help=f"one seed at {SMOKE_TIMESTEPS:,} steps, to check the wiring")
    parser.add_argument("--timesteps", type=int, default=None,
                        help=f"override the per-seed step count (default {TOTAL_TIMESTEPS:,})")
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help=f"override the seeds (default {' '.join(map(str, PPO_SEEDS))})")
    parser.add_argument("--quiet", action="store_true",
                        help="suppress Stable-Baselines3 per-rollout output")
    args = parser.parse_args(argv)

    config.ensure_dirs()
    config.set_seeds()

    if args.smoke:
        seeds = (SMOKE_SEED,)
        timesteps = args.timesteps or SMOKE_TIMESTEPS
    else:
        seeds = tuple(args.seeds) if args.seeds else PPO_SEEDS
        timesteps = args.timesteps or TOTAL_TIMESTEPS

    print("=" * 70)
    print("PHASE 7: PPO TRAINING" + ("  [SMOKE RUN]" if args.smoke else ""))
    print("=" * 70)

    scores = p5_chunks.load_scores()
    split = p6_env.build_rl_split(scores, save=False)

    print(f"training speakers    {len(split.train_speakers)} "
          f"({len(split.train_impostors)} impostor utterances)")
    print(f"held-out speakers    {len(split.eval_speakers)} "
          f"-- NOT touched during training")
    print(f"genuine sampling     {config.GENUINE_EPISODE_PROB:.0%} of training episodes")
    print(f"seeds                {list(seeds)}")
    print(f"timesteps per seed   {timesteps:,}")
    print(f"tensorboard          {config.TENSORBOARD_DIR}")
    print(f"models               {config.MODELS_DIR}")

    results = []
    for seed in seeds:
        result = train_one(scores, split, seed, timesteps,
                           verbose=0 if args.quiet else 1)
        print_progression(result)
        results.append(result)

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  {'seed':>6}{'episodes':>11}{'final ep_rew_mean':>20}{'seconds':>10}")
    for r in results:
        print(f"  {r['seed']:>6}{r['n_episodes']:>11,}"
              f"{r['final_ep_rew_mean']:>20.4f}{r['seconds']:>10.1f}")

    print(f"\n  for reference, on HELD-OUT episodes (different distribution):")
    print(f"    hand-tuned hysteresis rule scores +0.908")
    print(f"    best possible single episode      +0.95")

    if args.smoke:
        print("\n  Smoke run only -- these models are undertrained by design.")
        print("  Run without --smoke for the full three-seed training.")

    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
