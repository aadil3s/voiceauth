"""Phase 9: the PPO action map (decision boundaries) as a paper-ready figure.

    python -m src.p9_action_map

Redraws results/figures/p7_decision_boundaries.png, which Phase 7 saved as PNG
only and with a title baked into the image. The panels are computed by the
Phase 7 code itself (p7_analysis.sweep_policy over the same score range, the
same representative spreads, the same loaded PPO models and tuned rules), so
the content is identical; only the output changes: no baked-in title (the
caption carries it), and PNG plus vector PDF in results/phase9/figures/.
The Phase 7 figure is not touched.
"""

from __future__ import annotations

import numpy as np
import torch.onnx  # noqa: F401  must load before speechbrain (see deploy/export_models.py)

from . import (config, p5_chunks, p6_env, p7_analysis as a7, p7_eval,
               p7c_perk_baseline, p9_common, policies)
from .p7_train import PPO_SEEDS


def main(argv: list[str] | None = None) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p9_common.check_caches_on_f()
    scores = p5_chunks.load_scores()
    split = p6_env.build_rl_split(scores, save=False)
    train_pool = p6_env.make_train_pool(scores, split)
    eval_pool = p6_env.make_eval_pool(scores, split)
    baselines, _ = policies.build_baselines(train_pool)
    hyst = next(p for p in baselines if "hysteresis" in p.name)
    perk = p7c_perk_baseline.tuned_policy(train_pool)
    stds = a7.representative_stds(eval_pool)

    panels = [(f"PPO seed {s}", a7.sweep_policy(p7_eval.PPOPolicy(p7_eval.load_model(s), s), stds))
              for s in PPO_SEEDS]
    panels += [(perk.name, a7.sweep_policy(perk, stds)),
               ("hysteresis (hand-tuned, 3 constants)", a7.sweep_policy(hyst, stds))]
    means = np.linspace(a7.SWEEP_LO, a7.SWEEP_HI, a7.SWEEP_N)

    fig, axes = plt.subplots(len(panels), 1, figsize=(9.5, 2.0 * len(panels)),
                             sharex=True, facecolor="white")
    for ax, (title, grid) in zip(axes, panels):
        for ki in range(grid.shape[0]):
            row, start = grid[ki], 0
            for mi in range(1, len(row) + 1):
                if mi == len(row) or row[mi] != row[start]:
                    ax.barh(ki + 1, means[mi - 1] - means[start], left=means[start],
                            height=0.74, color=a7.ACTION_COLOURS[int(row[start])],
                            edgecolor="white", linewidth=0.8)
                    if means[mi - 1] - means[start] > 0.12:
                        ax.text((means[start] + means[mi - 1]) / 2, ki + 1,
                                a7.ACTION_LABELS[int(row[start])].split()[0],
                                ha="center", va="center", fontsize=8,
                                color="white", fontweight="bold")
                    start = mi
        for value in (hyst.lo, hyst.hi):
            ax.axvline(value, color=a7.C_INK, linewidth=1.1, linestyle=":", zorder=5)
        ax.set_title(title, fontsize=10, color=a7.C_INK, loc="left")
        ax.set_yticks(range(1, config.MAX_CHUNKS + 1))
        ax.set_ylabel("chunks heard")
        ax.set_ylim(0.4, config.MAX_CHUNKS + 0.6)
        ax.set_xlim(a7.SWEEP_LO, a7.SWEEP_HI)
        a7._style_axes(ax)
    axes[-1].set_xlabel("Running mean cosine score")
    fig.tight_layout()
    png, pdf = p9_common.save_figure(fig, "p9_action_map_librispeech")
    plt.close(fig)
    print(f"wrote {png.name} and {pdf.name}; hand-tuned thresholds "
          f"{hyst.lo:+.3f} / {hyst.hi:+.3f} (dotted lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
