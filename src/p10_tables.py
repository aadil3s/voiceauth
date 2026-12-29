"""Phase 10: print markdown tables from results/phase10 CSV/JSON (for the summary)."""

from __future__ import annotations

import json
import sys

import pandas as pd

from .p10_train import PHASE10_RESULTS as R


def flag(errors, reliable) -> str:
    return "" if bool(reliable) else "*"


def ops_table(prefix: str, ppo_rows: bool = True) -> str:
    df = pd.read_csv(R / f"{prefix}_operating_points.csv")
    lines = ["| system | bal. acc % | FAR % (errors) | FRR % (errors) | mean audio s | p95 s | max s | reward |",
             "|---|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        if r.kind == "ppo" and not ppo_rows:
            continue
        if r.kind == "ppo_mean":
            lines.append(f"| **{r.system}** | {r.balanced_accuracy_pct:.2f} | {r.far_pct:.2f} ({r.fa_errors:.1f}) | "
                         f"{r.frr_pct:.2f} ({r.fr_errors:.1f}) | {r.mean_seconds:.3f} | {r.p95_seconds:.1f} | "
                         f"{r.max_seconds:.1f} | {r.mean_reward_balanced:.4f} |")
            continue
        fa = f"{r.far_pct:.2f} ({int(r.fa_errors)}){flag(r.fa_errors, r.far_reliable_30)}"
        fr = f"{r.frr_pct:.2f} ({int(r.fr_errors)}){flag(r.fr_errors, r.frr_reliable_30)}"
        lines.append(f"| {r.system} | {r.balanced_accuracy_pct:.2f} | {fa} | {fr} | {r.mean_seconds:.3f} | "
                     f"{r.p95_seconds:.0f} | {r.max_seconds:.0f} | {r.mean_reward_balanced:.4f} |")
    return "\n".join(lines)


def boot_table(prefix: str) -> str:
    df = pd.read_csv(R / f"{prefix}_paired_bootstrap.csv")
    lines = ["| comparison | d bal. acc (pp) [95% CI] | d audio (s) [95% CI] |", "|---|---|---|"]
    for _, r in df.iterrows():
        lines.append(f"| {r.comparison} | {r.d_balanced_accuracy_pp:+.2f} [{r.acc_ci_low_pp:+.2f}, {r.acc_ci_high_pp:+.2f}] | "
                     f"{r.d_audio_s:+.3f} [{r.audio_ci_low_s:+.3f}, {r.audio_ci_high_s:+.3f}] |")
    return "\n".join(lines)


def ppo_summary(prefix: str) -> str:
    run = json.loads((R / f"{prefix}_run.json").read_text(encoding="utf-8"))
    s = run["ppo_heldout_summary"]
    lines = ["| metric | mean | sd | min | max |", "|---|---|---|---|---|"]
    for k, v in s.items():
        lines.append(f"| {k} | {v['mean']:.3f} | {v['sd']:.3f} | {v['min']:.3f} | {v['max']:.3f} |")
    tr = run["ppo_train_split_mean_audio_s_per_seed"]
    lines.append("")
    lines.append("Training-split mean audio per seed (s): " +
                 ", ".join(f"{k}: {v:.3f}" for k, v in tr.items()) +
                 f"; mean {run['ppo_train_split_mean_audio_s_mean']:.3f}")
    return "\n".join(lines)


if __name__ == "__main__":
    p = sys.argv[1]
    print(ops_table(p)); print(); print(boot_table(p)); print(); print(ppo_summary(p))
