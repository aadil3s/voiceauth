"""Analyse the own-voice enrolment experiment and the live verifications.

    python -m deploy.pull_personal            (copy the CSVs off the device)
    python -m deploy.enrolment_experiment     (latest pull)
    python -m deploy.enrolment_experiment results/personal/<folder>

THE QUESTION (PRD, enrolment experiment)
----------------------------------------
Does enrolling with more samples from the same microphone make the template
better at recognising the user, or does it mostly teach the template what
that microphone sounds like? If it is the microphone, then adding samples
raises the scores of OTHER people on the same device (impostors) about as
much as the user's own, and the gap between them does not grow. And samples
spread over several sessions (other rooms, distances, times of day) should
give a template that holds up better in new conditions than the same number
of samples from one sitting.

WHAT THE APP RECORDED
---------------------
Each trial on the Trial screen is one five-second recording, labelled
genuine (the enrolled user) or impostor (someone else on the same device),
scored against several templates built from subsets of the stored samples
(app/TrialScorer.java):

    first_N          the first N samples ever recorded, N = 3, 5, 10
    one_session_N    N samples all from one session
    multi_session_N  N samples spread across sessions
    all              every stored sample: what the app actually uses

A variant only exists once there are enough samples to build it, so early
trials have fewer rows. The first_N templates never change once N samples
exist; "all" grows as enrolment grows.

WHAT THIS REPORTS, per variant
------------------------------
    trials         genuine and impostor trials scored with it
    mean score     genuine and impostor mean five-second cosine score
    gap, d'        genuine minus impostor mean, and that gap in units of the
                   pooled standard deviation (d' of 2 or more separates well)
    EER            equal error rate on the five-second scores, only when there
                   are genuine AND impostor trials. With tens of trials it is
                   coarse: one trial moves it by several points.
    policy         what the stopping policy decided with that template:
                   genuine accept rate, impostor accept rate (FAR), and mean
                   seconds of audio used

and then the two comparisons the question needs (more samples; one session
against several), and genuine scores by recording condition. The live
Verify attempts, which have no genuine/impostor label, are summarised
separately: policy against the hand-tuned rule on the same audio.

Everything written goes to the same gitignored results/personal/ folder as
the input. These are the developer's own voice results; they stay out of
git and out of the LibriSpeech tables.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src import config, metrics

PERSONAL = config.ROOT / "results" / "personal"
VARIANT_ORDER = ["first_3", "first_5", "first_10",
                 "one_session_3", "one_session_5", "one_session_10",
                 "multi_session_3", "multi_session_5", "multi_session_10", "all"]


def latest_folder() -> Path | None:
    dirs = [d for d in PERSONAL.glob("*") if d.is_dir()] if PERSONAL.exists() else []
    return max(dirs, key=lambda d: d.stat().st_mtime) if dirs else None


def d_prime(g: np.ndarray, i: np.ndarray) -> float:
    if len(g) < 2 or len(i) < 2:
        return float("nan")
    pooled = np.sqrt((g.var(ddof=1) + i.var(ddof=1)) / 2)
    return float((g.mean() - i.mean()) / pooled) if pooled > 0 else float("nan")


def per_variant(trials: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for variant in [v for v in VARIANT_ORDER if v in set(trials["variant"])]:
        t = trials[trials["variant"] == variant]
        g = t[t["label"] == "genuine"]
        i = t[t["label"] == "impostor"]
        gs, is_ = g["score_5s"].to_numpy(float), i["score_5s"].to_numpy(float)
        eer = (metrics.compute(gs, is_).eer * 100) if len(gs) and len(is_) else float("nan")
        rows.append({
            "variant": variant,
            "n_samples": int(t["n_samples"].max()),
            "sessions": int(t["n_sessions"].max()),
            "genuine_trials": len(g),
            "impostor_trials": len(i),
            "genuine_mean": gs.mean() if len(gs) else float("nan"),
            "impostor_mean": is_.mean() if len(is_) else float("nan"),
            "gap": (gs.mean() - is_.mean()) if len(gs) and len(is_) else float("nan"),
            "d_prime": d_prime(gs, is_),
            "eer_pct": eer,
            "genuine_accept_pct": (g["decision"] == "accept").mean() * 100 if len(g) else float("nan"),
            "impostor_accept_pct": (i["decision"] == "accept").mean() * 100 if len(i) else float("nan"),
            "mean_seconds": t["seconds_used"].mean(),
        })
    return pd.DataFrame(rows)


def sample_count_effect(table: pd.DataFrame) -> list[str]:
    """How means move as the first_N template grows."""
    out = []
    base = table[table["variant"] == "first_3"]
    if base.empty:
        return ["  (needs at least 3 enrolment samples)"]
    b = base.iloc[0]
    for n in (5, 10):
        r = table[table["variant"] == f"first_{n}"]
        if r.empty:
            out.append(f"  first_{n}: not enough samples yet")
            continue
        r = r.iloc[0]
        dg = r["genuine_mean"] - b["genuine_mean"]
        di = r["impostor_mean"] - b["impostor_mean"]
        line = f"  3 -> {n} samples: genuine mean {dg:+.3f}, impostor mean {di:+.3f}"
        if np.isfinite(dg) and np.isfinite(di):
            if di >= dg * 0.8 and dg > 0:
                line += "  (impostors rose nearly as much: points to the microphone)"
            elif dg > di:
                line += "  (gap widened: more samples helped)"
        out.append(line)
    return out


def session_effect(table: pd.DataFrame) -> list[str]:
    out = []
    for n in (3, 5, 10):
        one = table[table["variant"] == f"one_session_{n}"]
        multi = table[table["variant"] == f"multi_session_{n}"]
        if one.empty or multi.empty:
            continue
        o, m = one.iloc[0], multi.iloc[0]
        out.append(f"  N={n}: one session gap {o['gap']:.3f} (d' {o['d_prime']:.2f}), "
                   f"several sessions gap {m['gap']:.3f} (d' {m['d_prime']:.2f})")
    return out or ["  (needs samples from at least two sessions, and enough of them)"]


def by_condition(trials: pd.DataFrame) -> pd.DataFrame:
    g = trials[(trials["label"] == "genuine") & (trials["variant"] == "all")]
    if g.empty:
        return pd.DataFrame()
    return (g.groupby("condition")["score_5s"]
             .agg(trials="count", mean_score="mean", min_score="min")
             .reset_index())


def verifications(v: pd.DataFrame) -> list[str]:
    n = len(v)
    agree = (v["policy_decision"] == v["rule_decision"]).mean() * 100
    silent = (v["policy_speech_seconds"] == 0).sum()
    return [
        f"  attempts {n} ({silent} with no speech at all)",
        f"  policy accepted {(v['policy_decision'] == 'accept').sum()}, "
        f"mean {v['policy_seconds'].mean():.2f} s",
        f"  rule   accepted {(v['rule_decision'] == 'accept').sum()}, "
        f"mean {v['rule_seconds'].mean():.2f} s",
        f"  same decision on {agree:.0f}% of attempts",
    ]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Analyse the enrolment experiment.")
    ap.add_argument("folder", nargs="?", help="a results/personal/<device>_<date> folder")
    args = ap.parse_args(argv)
    folder = Path(args.folder) if args.folder else latest_folder()
    if folder is None or not folder.exists():
        print("no pulled results. Run: python -m deploy.pull_personal")
        return 1
    print(f"results from {folder}")

    tpath = folder / "phase3_trials.csv"
    if tpath.exists():
        trials = pd.read_csv(tpath)
        print(f"\n{trials['trial'].nunique()} trials "
              f"({(trials.drop_duplicates('trial')['label'] == 'genuine').sum()} genuine, "
              f"{(trials.drop_duplicates('trial')['label'] == 'impostor').sum()} impostor)")
        table = per_variant(trials)
        with pd.option_context("display.width", 160, "display.max_columns", 20,
                               "display.float_format", "{:.3f}".format):
            print("\nper template variant (five-second scores; policy decisions)")
            print(table.to_string(index=False))
        print("\nmore samples (first_N):")
        print("\n".join(sample_count_effect(table)))
        print("\none session against several:")
        print("\n".join(session_effect(table)))
        cond = by_condition(trials)
        if not cond.empty:
            print("\ngenuine trials by condition (template 'all'):")
            print(cond.to_string(index=False, float_format="{:.3f}".format))
        table.to_csv(folder / "enrolment_experiment_summary.csv", index=False)
        if not cond.empty:
            cond.to_csv(folder / "enrolment_experiment_by_condition.csv", index=False)
        if (trials["label"] == "impostor").sum() == 0:
            print("\nno impostor trials yet: EER, gap and d' need them")
    else:
        print("\nno phase3_trials.csv yet (Trial screen)")

    vpath = folder / "phase4_verifications.csv"
    if vpath.exists():
        v = pd.read_csv(vpath)
        print("\nlive verifications (Verify screen; unlabelled):")
        print("\n".join(verifications(v)))

    print(f"\nwrote summaries next to the input in {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
