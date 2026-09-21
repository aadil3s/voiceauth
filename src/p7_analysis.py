"""Phase 7, step 5: what the learned policy actually does.

    python -m src.p7_analysis

The evaluation in `p7_eval` says PPO reaches 98.90% balanced accuracy on 1.161
chunks. That is a number, not a finding. This script asks what rule the network
arrived at, which is the part that can be written up and argued about.

THREE QUESTIONS
---------------
1. WHAT SHAPE IS THE LEARNED RULE? The policy is a black box: four numbers in,
   one of three actions out. But it is only four numbers, so the whole input
   space can be swept and the chosen action recorded at every point. If the
   result is "accept above X, reject below Y, ask for more in between", then
   PPO independently rediscovered the structure the hand-tuned rule encodes --
   which is a much stronger claim than any accuracy figure, because it says the
   two policies agree on the FORM of the solution and not merely its score.

2. DID IT LEARN STEADILY? A final reward can hide a policy that collapsed early
   and recovered, or one that is still improving when training stopped. The
   learning curves show which.

3. WHERE DO THE TWO POLICIES DISAGREE? Two policies with near-identical
   accuracy can still behave differently on individual episodes. The agreement
   rate separates "the same rule" from "different rules that happen to score
   alike".

A NOTE ON THE SWEEP
-------------------
The observation has four components, so a full sweep would be four-dimensional.
Three of them are not free: the running mean and the last score are strongly
coupled (the mean IS the average of the scores, of which the last is one), and
the standard deviation is a consequence of the scores heard. So the sweep fixes
last = mean and sets the standard deviation to the median actually observed at
that chunk count in the held-out data, rather than an invented value. The
resulting map is a slice through the real operating region, not the whole
space, and it is labelled as such.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, p5_chunks, p6_env, policies
from .p6_env import ACTION_ACCEPT, ACTION_REJECT, ACTION_REQUEST
from .p7_train import PPO_SEEDS, model_path, monitor_stem, rolling_mean

# Categorical slots 1-3 of the project palette, validated for colour-vision
# deficiency on all pairs. Mapped so the semantics read naturally: aqua for
# go, orange for stop, blue for the neutral "keep listening".
C_ACCEPT = "#1baf7a"
C_REJECT = "#eb6834"
C_REQUEST = "#2a78d6"
C_INK = "#0b0b0b"
C_MUTED = "#52514e"
C_GRID = "#d8d7d2"

ACTION_COLOURS = {
    ACTION_ACCEPT: C_ACCEPT,
    ACTION_REJECT: C_REJECT,
    ACTION_REQUEST: C_REQUEST,
}
ACTION_LABELS = {
    ACTION_ACCEPT: "accept",
    ACTION_REJECT: "reject",
    ACTION_REQUEST: "request more audio",
}

SWEEP_LO, SWEEP_HI, SWEEP_N = -0.2, 0.9, 441


def _style_axes(ax) -> None:
    """Recessive grid and axes, matching p4_baseline's figures."""
    ax.set_facecolor("white")
    ax.grid(True, color=C_GRID, linewidth=0.6, alpha=0.9)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(C_GRID)
    ax.tick_params(colors=C_MUTED, labelsize=9)
    ax.xaxis.label.set_color(C_MUTED)
    ax.yaxis.label.set_color(C_MUTED)


# ---------------------------------------------------------------------------
# decision boundary sweep
# ---------------------------------------------------------------------------

def representative_stds(pool: p6_env.EpisodePool) -> dict[int, float]:
    """Median standard deviation actually seen after k chunks, per k.

    Measured rather than invented: a sweep at an unrealistic spread would map
    a region of the observation space the policy never encounters.
    """
    out: dict[int, float] = {}
    for k in range(1, config.MAX_CHUNKS + 1):
        if k == 1:
            out[k] = 0.0          # zero by construction with one sample
        else:
            out[k] = float(np.median(pool.chunk_scores[:, :k].std(axis=1)))
    return out


def sweep_policy(policy: policies.Policy, stds: dict[int, float]) -> np.ndarray:
    """Chosen action over (chunk index) x (running mean). Returns (K, N) ints."""
    means = np.linspace(SWEEP_LO, SWEEP_HI, SWEEP_N)
    grid = np.zeros((config.MAX_CHUNKS, SWEEP_N), dtype=np.int64)

    for ki, k in enumerate(range(1, config.MAX_CHUNKS + 1)):
        for mi, mean in enumerate(means):
            obs = np.array([mean, mean, stds[k], k / config.MAX_CHUNKS],
                           dtype=np.float32)
            grid[ki, mi] = policy.act(obs)
    return grid


def describe_bands(grid: np.ndarray) -> list[dict]:
    """Turn each row of the sweep into contiguous action bands."""
    means = np.linspace(SWEEP_LO, SWEEP_HI, SWEEP_N)
    rows = []
    for ki in range(grid.shape[0]):
        row = grid[ki]
        start = 0
        for mi in range(1, len(row) + 1):
            if mi == len(row) or row[mi] != row[start]:
                rows.append({
                    "chunks_used": ki + 1,
                    "action": ACTION_LABELS[int(row[start])],
                    "score_from": float(means[start]),
                    "score_to": float(means[mi - 1]),
                })
                start = mi
    return rows


def plot_boundaries(grids: dict[int, np.ndarray], hyst: policies.Hysteresis,
                    stds: dict[int, float],
                    perk: policies.Policy | None = None) -> Path:
    """One row per chunk count, coloured by the action the policy chooses.

    The per-chunk baseline sits between the PPO seeds and the hysteresis rule.
    That ordering is the point of the figure: hysteresis is flat along the
    y-axis by construction, the per-chunk rule is not, and the reader can see
    what each policy does with the chunk index once both can see it.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    means = np.linspace(SWEEP_LO, SWEEP_HI, SWEEP_N)
    seeds = sorted(grids)

    hyst_grid = sweep_policy(hyst, stds)
    panels = [(f"PPO seed {s}", grids[s]) for s in seeds]
    if perk is not None:
        panels.append((perk.name, sweep_policy(perk, stds)))
    panels.append(("hysteresis (hand-tuned, 3 constants)", hyst_grid))

    n_rows = len(panels)
    fig, axes = plt.subplots(n_rows, 1, figsize=(9.5, 2.05 * n_rows),
                             sharex=True, facecolor="white")
    axes = np.atleast_1d(axes)

    for ax, (title, grid) in zip(axes, panels):
        for ki in range(grid.shape[0]):
            row = grid[ki]
            start = 0
            for mi in range(1, len(row) + 1):
                if mi == len(row) or row[mi] != row[start]:
                    ax.barh(ki + 1, means[mi - 1] - means[start],
                            left=means[start], height=0.74,
                            color=ACTION_COLOURS[int(row[start])],
                            edgecolor="white", linewidth=0.8)
                    # Direct label inside wide bands. Required, not decorative:
                    # the aqua step sits below 3:1 contrast on white, so
                    # identity must not rest on colour alone.
                    if means[mi - 1] - means[start] > 0.12:
                        ax.text((means[start] + means[mi - 1]) / 2, ki + 1,
                                ACTION_LABELS[int(row[start])].split()[0],
                                ha="center", va="center", fontsize=8,
                                color="white", fontweight="bold")
                    start = mi

        # The hand-tuned rule's constants, for direct comparison.
        for value, label in ((hyst.lo, "reject below"), (hyst.hi, "accept above")):
            ax.axvline(value, color=C_INK, linewidth=1.1, linestyle=":", zorder=5)

        ax.set_title(title, fontsize=10, color=C_INK, loc="left")
        ax.set_yticks(range(1, config.MAX_CHUNKS + 1))
        ax.set_ylabel("chunks heard")
        ax.set_ylim(0.4, config.MAX_CHUNKS + 0.6)
        ax.set_xlim(SWEEP_LO, SWEEP_HI)
        _style_axes(ax)

    axes[-1].set_xlabel("running mean cosine score")

    # Lay out the panels first, then place the title block in the gap the
    # rect leaves free -- setting them before tight_layout lets the two
    # collide once the number of panels changes.
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.text(0.012, 0.975, "What each policy does at every point of the score range",
             fontsize=13, color=C_INK, ha="left", va="top")
    fig.text(0.012, 0.938,
             f"dotted lines = the hand-tuned rule's thresholds "
             f"({hyst.lo:+.3f} reject / {hyst.hi:+.3f} accept).  "
             f"Note how the blue request band narrows as chunks accumulate.",
             fontsize=9, color=C_MUTED, ha="left", va="top")
    path = config.FIGURES_DIR / "p7_decision_boundaries.png"
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# learning curves
# ---------------------------------------------------------------------------

def plot_learning_curves(seeds: tuple[int, ...]) -> Path | None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = [C_REQUEST, C_REJECT, C_ACCEPT]
    dashes = ["-", "--", "-."]

    fig, ax = plt.subplots(figsize=(8.2, 4.8), facecolor="white")
    plotted = 0

    for i, seed in enumerate(seeds):
        path = Path(str(monitor_stem(seed)) + ".monitor.csv")
        if not path.exists():
            continue
        frame = pd.read_csv(path, skiprows=1)
        # Timesteps are the cumulative episode lengths, which is what the x
        # axis must be: episodes are not equal-cost, so episode index would
        # distort the comparison between seeds.
        steps = frame["l"].to_numpy().cumsum()
        rewards = frame["r"].to_numpy(dtype=np.float64)
        colour = colours[i % len(colours)]

        # Two passes over the same data. The 100-episode window is the
        # statistic SB3 prints, but across ~176,000 episodes it renders as a
        # solid noise band, so it goes underneath at low opacity to show the
        # true variance. The heavier window on top carries the trend.
        fine = rolling_mean(rewards, window=100)
        coarse = rolling_mean(rewards, window=4000)
        ax.plot(steps, fine, color=colour, linewidth=0.6, alpha=0.16)
        ax.plot(steps, coarse, color=colour,
                linestyle=dashes[i % len(dashes)], linewidth=1.9,
                label=f"seed {seed}  (final {fine[-1]:+.3f})")
        plotted += 1

    if plotted == 0:
        plt.close(fig)
        return None

    ax.axhline(0.95, color=C_MUTED, linewidth=0.9, linestyle=":")
    ax.annotate("best possible episode (+0.95)", xy=(0, 0.95), xytext=(6, 5),
                textcoords="offset points", fontsize=8, color=C_MUTED)

    ax.set_xlabel("timesteps")
    ax.set_ylabel("ep_rew_mean")
    # pad leaves room for the caption line, which sits between the title and
    # the axes rather than on top of the title.
    ax.set_title("PPO learning curves, three seeds", fontsize=12,
                 color=C_INK, loc="left", pad=26)
    ax.text(0.0, 1.012,
            "bold = 4000-episode mean (trend);  faint = 100-episode mean "
            "(the statistic SB3 prints, showing true variance)",
            transform=ax.transAxes, fontsize=8.5, color=C_MUTED, va="bottom")
    ax.legend(frameon=False, fontsize=9, labelcolor=C_MUTED, loc="lower right")
    _style_axes(ax)
    fig.tight_layout()

    path = config.FIGURES_DIR / "p7_learning_curves.png"
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# agreement
# ---------------------------------------------------------------------------

def agreement(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> dict:
    """How often two policies make the same call on the same episodes."""
    same_decision = a["accepted"] == b["accepted"]
    same_chunks = a["chunks"] == b["chunks"]
    return {
        "decision_agreement": float(same_decision.mean()),
        "chunk_agreement": float(same_chunks.mean()),
        "both": float((same_decision & same_chunks).mean()),
        "n_decision_differs": int((~same_decision).sum()),
        "a_more_chunks": int((a["chunks"] > b["chunks"]).sum()),
        "b_more_chunks": int((b["chunks"] > a["chunks"]).sum()),
    }


# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Describe what the learned policy does."
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    args = parser.parse_args(argv)

    config.ensure_dirs()
    config.set_seeds()

    seeds = tuple(args.seeds) if args.seeds else PPO_SEEDS

    print("=" * 74)
    print("PHASE 7: POLICY BEHAVIOUR ANALYSIS")
    print("=" * 74)

    missing = [s for s in seeds if not model_path(s).exists()]
    if missing:
        print(f"\nERROR: no trained model for seed(s) {missing}.")
        print("Train first:\n    python -m src.p7_train")
        return 1

    from . import p7_eval

    scores = p5_chunks.load_scores()
    split = p6_env.build_rl_split(scores, save=False)
    train_pool = p6_env.make_train_pool(scores, split)
    eval_pool = p6_env.make_eval_pool(scores, split)

    baselines, tuning = policies.build_baselines(train_pool)
    hyst = next(p for p in baselines if "hysteresis" in p.name)

    # Phase 7c: the hand-tuned rule that CAN see the chunk index.
    from . import p7c_perk_baseline
    perk = p7c_perk_baseline.tuned_policy(train_pool)

    stds = representative_stds(eval_pool)
    print(f"\nsweep uses the median observed spread at each chunk count:")
    print("  " + "  ".join(f"k={k}: {v:.3f}" for k, v in stds.items()))

    # -- 1. decision boundaries -------------------------------------------
    print("\n" + "=" * 74)
    print("LEARNED DECISION STRUCTURE")
    print("=" * 74)

    grids: dict[int, np.ndarray] = {}
    band_rows: list[dict] = []
    for seed in seeds:
        model = p7_eval.load_model(seed)
        grid = sweep_policy(p7_eval.PPOPolicy(model, seed), stds)
        grids[seed] = grid
        for row in describe_bands(grid):
            band_rows.append({"policy": f"PPO seed {seed}", **row})
    for row in describe_bands(sweep_policy(hyst, stds)):
        band_rows.append({"policy": "hysteresis", **row})

    # Where does each policy switch from reject to something else, and from
    # something else to accept, after one chunk? That is the comparable
    # summary of a two-threshold rule.
    means = np.linspace(SWEEP_LO, SWEEP_HI, SWEEP_N)
    print(f"\n  thresholds after ONE chunk (the decision that matters most,")
    print(f"  because that is where ~87% of episodes end)")
    print(f"  {'policy':<38}{'rejects below':>15}{'accepts above':>15}"
          f"{'request band':>15}")
    for label, grid in ([(f"PPO seed {s}", grids[s]) for s in seeds]
                        + [(perk.name, sweep_policy(perk, stds)),
                           ("hysteresis (hand-tuned, 3 constants)",
                            sweep_policy(hyst, stds))]):
        row = grid[0]
        rej = means[row == ACTION_REJECT]
        acc = means[row == ACTION_ACCEPT]
        req = means[row == ACTION_REQUEST]
        rej_hi = f"{rej.max():+.3f}" if rej.size else "never"
        acc_lo = f"{acc.min():+.3f}" if acc.size else "never"
        band = f"{req.max() - req.min():.3f}" if req.size else "none"
        print(f"  {label:<38}{rej_hi:>15}{acc_lo:>15}{band:>15}")

    two_threshold = []
    for seed in seeds:
        row = grids[seed][0]
        # A two-threshold rule reads reject ... request ... accept, left to
        # right, with no interleaving.
        changes = [int(row[0])] + [int(v) for i, v in enumerate(row[1:], 1)
                                   if v != row[i - 1]]
        two_threshold.append(changes == [ACTION_REJECT, ACTION_REQUEST, ACTION_ACCEPT]
                             or changes == [ACTION_REJECT, ACTION_ACCEPT])
        print(f"\n  seed {seed} action order across the score range: "
              + " -> ".join(ACTION_LABELS[c].split()[0] for c in changes))

    print(f"\n  monotone two-threshold structure: "
          f"{sum(two_threshold)}/{len(seeds)} seeds")
    if all(two_threshold):
        print("  Every seed converged to the same SHAPE of rule as the")
        print("  hand-tuned baseline: reject low, accept high, ask in between.")
        print("  PPO was not given that structure -- it rediscovered it.")

    # -- where the two differ: the width of the undecided band -------------
    # The hand-tuned rule applies ONE (lo, hi) pair regardless of how much
    # audio it has already heard, because that is all three constants can
    # express. PPO has a chunk-count input, so it can widen or narrow its
    # undecided band as evidence accumulates. Measuring that width per chunk
    # count is what separates the two designs.
    print("\n" + "-" * 74)
    print("  WIDTH OF THE 'REQUEST MORE AUDIO' BAND, BY CHUNKS ALREADY HEARD")
    print("-" * 74)
    step = means[1] - means[0]
    print(f"  {'policy':<38}" + "".join(f"{'k=' + str(k):>9}"
                                        for k in range(1, config.MAX_CHUNKS + 1)))
    width_rows = []
    band_panels = ([(f"PPO seed {s}", grids[s]) for s in seeds]
                   + [(perk.name, sweep_policy(perk, stds)),
                      ("hysteresis (hand-tuned, 3 constants)",
                       sweep_policy(hyst, stds))])
    for label, grid in band_panels:
        widths = [(grid[ki] == ACTION_REQUEST).sum() * step
                  for ki in range(config.MAX_CHUNKS)]
        print(f"  {label:<38}" + "".join(f"{w:>9.3f}" for w in widths))
        width_rows.append({"policy": label,
                           **{f"request_band_k{k + 1}": w
                              for k, w in enumerate(widths)}})
    pd.DataFrame(width_rows).to_csv(
        config.TABLES_DIR / "p7_request_band_widths.csv", index=False)

    print()
    print("  The three-constant rule holds ONE undecided band at every k, because")
    print("  three constants cannot express anything else. Both PPO and the")
    print("  per-chunk rule narrow theirs as evidence accumulates -- so the shape")
    print("  is reachable by hand once the rule can see the chunk index. What")
    print("  differs is where each one opens: compare the k=1 column.")

    pd.DataFrame(band_rows).to_csv(
        config.TABLES_DIR / "p7_decision_bands.csv", index=False)

    fig1 = plot_boundaries(grids, hyst, stds, perk=perk)

    # -- 2. learning curves -----------------------------------------------
    fig2 = plot_learning_curves(seeds)

    # -- 3. agreement ------------------------------------------------------
    print("\n" + "=" * 74)
    print("AGREEMENT WITH THE HAND-TUNED RULE")
    print("=" * 74)
    print(f"  on the same {len(eval_pool)} held-out episodes\n")

    references = {
        "hysteresis (3 constants)": policies.run_episodes(
            hyst, scores, split, eval_pool),
        "per-chunk (10 constants)": policies.run_episodes(
            perk, scores, split, eval_pool),
    }

    agree_rows = []
    for ref_name, ref_eps in references.items():
        print(f"  vs {ref_name}")
        for seed in seeds:
            model = p7_eval.load_model(seed)
            ppo_eps = policies.run_episodes(p7_eval.PPOPolicy(model, seed),
                                            scores, split, eval_pool)
            a = agreement(ppo_eps, ref_eps)
            agree_rows.append({"reference": ref_name, "seed": seed, **a})
            print(f"    seed {seed}:  same decision {a['decision_agreement']:>7.2%}"
                  f"   same chunk count {a['chunk_agreement']:>7.2%}")
            print(f"             decisions differ on {a['n_decision_differs']} "
                  f"episodes;  PPO listened LONGER on {a['a_more_chunks']}, "
                  f"shorter on {a['b_more_chunks']}")
        print()

    frame = pd.DataFrame(agree_rows)
    frame.to_csv(config.TABLES_DIR / "p7_agreement.csv", index=False)

    for ref_name in references:
        sub = frame[frame.reference == ref_name]
        print(f"  mean vs {ref_name:<26} decision {sub.decision_agreement.mean():.2%}"
              f"   chunks {sub.chunk_agreement.mean():.2%}")

    # -- strict dominance, re-run against the stronger baseline -------------
    print("\n" + "-" * 74)
    print("  STRICT DOMINANCE ON CHUNKS USED")
    print("-" * 74)
    print("  Phase 7 reported that PPO never listened longer than the")
    print("  three-constant rule on any episode. That check is only meaningful")
    print("  against the strongest available baseline, so it is re-run here")
    print("  against the per-chunk rule as well.\n")
    for ref_name in references:
        sub = frame[frame.reference == ref_name]
        longer = int(sub.a_more_chunks.sum())
        total = int(len(eval_pool) * len(seeds))
        verdict = ("STRICT: never listened longer on any episode" if longer == 0
                   else f"NOT strict: listened longer on {longer} episode(s)")
        print(f"  vs {ref_name:<26} {longer:>5} / {total:,} episodes   {verdict}")

    print("\n" + "=" * 74)
    print("OUTPUTS")
    print("=" * 74)
    print(f"  {fig1}")
    if fig2:
        print(f"  {fig2}")
    else:
        print("  (no learning curves: Monitor CSVs not found)")
    print(f"  {config.TABLES_DIR / 'p7_decision_bands.csv'}")
    print(f"  {config.TABLES_DIR / 'p7_agreement.csv'}")

    print("\n" + "=" * 74)
    print("PHASE 7 ANALYSIS COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
