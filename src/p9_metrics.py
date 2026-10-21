"""Phase 9 reporting metrics: one module every later Phase 9 step uses.

    import src.p9_metrics as m
    m.score_metrics(scores, labels)           EER, minDCF, FRR at fixed FAR
    m.bootstrap_score_metrics(...)            95% intervals, resampled by speaker
    m.decision_metrics(accepted, labels, ...) for systems that decide, not score

Convention throughout: labels are 1 for a target trial (the claimed speaker
really is speaking) and 0 for an impostor trial. "Accept" means score >=
threshold, exactly as in src/metrics.py.

TWO KINDS OF SYSTEM
-------------------
A SCORE-BASED system produces a number per trial (a cosine similarity). Any
threshold can be applied afterwards, so it has a whole curve of operating
points, and curve summaries -- EER, minDCF, the DET curve -- describe it.

A SEQUENTIAL system (PPO, the hand-tuned rules, SPRT) listens chunk by chunk
and stops with a hard accept or reject. There is no score left to threshold,
so it has exactly one operating point. EER and minDCF do not apply to it; it
is described by its FAR, FRR, balanced accuracy and how much audio it used.
`decision_metrics` handles that case.

THE METRICS
-----------
EER   The error rate where FAR equals FRR. Computed by src.metrics.compute,
      the same function Phase 4 used, so the definition is unchanged: the
      empirical FAR and FRR curves are evaluated at every observed score, and
      the crossing is linearly interpolated between the two thresholds that
      straddle it.

minDCF  The detection cost function, the other standard summary:
          DCF = C_miss * P_miss * P_target + C_fa * P_fa * (1 - P_target)
        normalised by min(C_miss * P_target, C_fa * (1 - P_target)), then
        minimised over thresholds. P_target is the assumed prior that a trial
        is a target. Papers use different values, so the parameters are always
        returned next to the number. C_miss = C_fa = 1 here.

FRR at fixed FAR  The FRR at the most permissive threshold whose FAR does
        not exceed the target. Below 1/N impostor trials a FAR target cannot be
        resolved at all, and that is reported as unmeasurable, as in Phase 4.

RELIABILITY (Doddington's rule of 30)
-------------------------------------
An error rate estimated from a handful of errors is mostly noise: 2 errors in
200 trials reads as 1.0%, but the true rate could plausibly be anywhere from
about 0.1% to 3.6%. The rule of 30 says a rate is only trustworthy once it
rests on at least 30 errors. Every FAR and FRR this module returns carries its
raw error count, its trial count, and a `reliable` flag.

BOOTSTRAP INTERVALS
-------------------
Trials from the same speaker are not independent: one hard-to-verify speaker
contributes many errors at once. Resampling individual trials would pretend
there is more independent evidence than there is, and give intervals that are
too narrow. So the bootstrap resamples whole speakers (clusters) with
replacement, carrying all of each speaker's trials, and recomputes the
statistic each time. The 2.5th and 97.5th percentiles give the 95% interval.
With few speakers the interval is wide and moves in steps; that is honest, not
a defect.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.stats import norm

from . import metrics

DODDINGTON_MIN_ERRORS = 30
DEFAULT_P_TARGETS = (0.01, 0.05)
DEFAULT_FAR_TARGETS = (0.01, 0.001)
EER_METHOD = ("linear interpolation between the two thresholds straddling the "
              "FAR = FRR crossing of the empirical FAR/FRR curves (src.metrics.compute)")


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------

def split_by_label(scores, labels) -> tuple[np.ndarray, np.ndarray]:
    """(target scores, impostor scores) from parallel arrays."""
    scores = np.asarray(scores, dtype=np.float64).ravel()
    labels = np.asarray(labels).ravel().astype(int)
    if scores.shape != labels.shape:
        raise ValueError(f"{scores.size} scores but {labels.size} labels")
    if not set(np.unique(labels)) <= {0, 1}:
        raise ValueError("labels must be 1 (target) or 0 (impostor)")
    target, impostor = scores[labels == 1], scores[labels == 0]
    if target.size == 0 or impostor.size == 0:
        raise ValueError("need at least one target and one impostor trial")
    return target, impostor


def error_count(errors: int, trials: int) -> dict:
    """A rate with the evidence behind it and the rule-of-30 flag."""
    errors, trials = int(errors), int(trials)
    return {
        "rate": errors / trials if trials else float("nan"),
        "errors": errors,
        "trials": trials,
        "reliable": errors >= DODDINGTON_MIN_ERRORS,
    }


# ---------------------------------------------------------------------------
# score-based metrics
# ---------------------------------------------------------------------------

def eer(scores, labels) -> dict:
    target, impostor = split_by_label(scores, labels)
    rates = metrics.compute(target, impostor)
    return _eer_from_rates(rates)


def _eer_from_rates(rates: metrics.ErrorRates) -> dict:
    # Errors at the threshold nearest the crossing, for the reliability flag.
    i = int(np.argmin(np.abs(rates.far - rates.frr)))
    return {
        "eer": rates.eer,
        "threshold": rates.eer_threshold,
        "method": EER_METHOD,
        "far_near_eer": error_count(round(rates.far[i] * rates.n_impostor), rates.n_impostor),
        "frr_near_eer": error_count(round(rates.frr[i] * rates.n_genuine), rates.n_genuine),
    }


def min_dcf(scores, labels, p_target: float, c_miss: float = 1.0,
            c_fa: float = 1.0) -> dict:
    target, impostor = split_by_label(scores, labels)
    return _min_dcf_from_rates(metrics.compute(target, impostor), p_target, c_miss, c_fa)


def _min_dcf_from_rates(rates: metrics.ErrorRates, p_target: float,
                        c_miss: float = 1.0, c_fa: float = 1.0) -> dict:
    if not 0.0 < p_target < 1.0:
        raise ValueError("p_target must be strictly between 0 and 1")
    dcf = c_miss * rates.frr * p_target + c_fa * rates.far * (1.0 - p_target)
    normaliser = min(c_miss * p_target, c_fa * (1.0 - p_target))
    dcf = dcf / normaliser
    i = int(np.argmin(dcf))
    return {
        "min_dcf": float(dcf[i]),
        "threshold": float(rates.thresholds[i]),
        "p_miss": float(rates.frr[i]),
        "p_fa": float(rates.far[i]),
        "params": {"p_target": p_target, "c_miss": c_miss, "c_fa": c_fa},
        "label": f"minDCF(P_target={p_target:g}, C_miss={c_miss:g}, C_fa={c_fa:g})",
    }


def frr_at_far(scores, labels, target_far: float) -> dict:
    target, impostor = split_by_label(scores, labels)
    return _frr_at_far_from_rates(metrics.compute(target, impostor), target_far)


def _frr_at_far_from_rates(rates: metrics.ErrorRates, target_far: float) -> dict:
    floor = 1.0 / rates.n_impostor
    base = {"target_far": target_far, "far_floor": floor,
            "n_target": rates.n_genuine, "n_impostor": rates.n_impostor}
    if target_far < floor:
        return {**base, "measurable": False, "frr": None, "far": None,
                "threshold": None,
                "note": (f"FAR {target_far:.3%} is below the resolution of "
                         f"{rates.n_impostor} impostor trials (smallest non-zero FAR "
                         f"{floor:.3%})")}
    ok = np.nonzero(rates.far <= target_far)[0]
    i = int(ok[0])          # thresholds ascend: first hit is the most permissive
    fa = round(rates.far[i] * rates.n_impostor)
    fr = round(rates.frr[i] * rates.n_genuine)
    far, frr = error_count(fa, rates.n_impostor), error_count(fr, rates.n_genuine)
    notes = []
    if not far["reliable"]:
        notes.append(f"FAR rests on {fa} false accepts (< {DODDINGTON_MIN_ERRORS})")
    if not frr["reliable"]:
        notes.append(f"FRR rests on {fr} false rejects (< {DODDINGTON_MIN_ERRORS})")
    return {**base, "measurable": True, "frr": frr, "far": far,
            "threshold": float(rates.thresholds[i]),
            "note": "; ".join(notes) or "reliable"}


def score_metrics(scores, labels, p_targets=DEFAULT_P_TARGETS,
                  far_targets=DEFAULT_FAR_TARGETS) -> dict:
    """Everything a score-based system is reported with, from one sweep."""
    target, impostor = split_by_label(scores, labels)
    rates = metrics.compute(target, impostor)
    return {
        "n_target": rates.n_genuine,
        "n_impostor": rates.n_impostor,
        "eer": _eer_from_rates(rates),
        "min_dcf": {p: _min_dcf_from_rates(rates, p) for p in p_targets},
        "frr_at_far": {f: _frr_at_far_from_rates(rates, f) for f in far_targets},
    }


# ---------------------------------------------------------------------------
# bootstrap
# ---------------------------------------------------------------------------

def cluster_bootstrap(scores, labels, clusters,
                      statistic: Callable[[np.ndarray, np.ndarray], float],
                      n_resamples: int, seed: int) -> dict:
    """95% percentile interval of `statistic`, resampling whole clusters.

    `clusters` gives each trial's speaker. A resample draws as many clusters as
    exist, with replacement, and keeps every trial of each drawn cluster. If a
    resample happens to contain no target or no impostor trial, it is redrawn
    and counted, so the report says how often that happened.
    """
    scores = np.asarray(scores, dtype=np.float64).ravel()
    labels = np.asarray(labels).ravel().astype(int)
    clusters = np.asarray(clusters).ravel()
    ids = np.unique(clusters)
    members = [np.flatnonzero(clusters == c) for c in ids]
    rng = np.random.default_rng(seed)

    values, redrawn = [], 0
    while len(values) < n_resamples:
        pick = rng.integers(len(ids), size=len(ids))
        idx = np.concatenate([members[j] for j in pick])
        lab = labels[idx]
        if lab.min() == lab.max():
            redrawn += 1
            if redrawn > 10 * n_resamples:
                raise RuntimeError("almost every resample lacks one class")
            continue
        values.append(statistic(scores[idx], lab))

    arr = np.asarray(values)
    return {
        "low": float(np.percentile(arr, 2.5)),
        "high": float(np.percentile(arr, 97.5)),
        "n_resamples": n_resamples,
        "n_clusters": int(len(ids)),
        "seed": seed,
        "redrawn": redrawn,
    }


def bootstrap_score_metrics(scores, labels, clusters, n_resamples: int, seed: int,
                            p_targets=DEFAULT_P_TARGETS) -> dict:
    """Intervals for EER and minDCF, one bootstrap per statistic, same seed.

    Using the same seed for every statistic means they are computed on the
    same resampled sets, so the intervals are mutually consistent.
    """
    out = {"eer": cluster_bootstrap(scores, labels, clusters,
                                    lambda s, l: eer(s, l)["eer"], n_resamples, seed)}
    for p in p_targets:
        out[f"min_dcf_{p:g}"] = cluster_bootstrap(
            scores, labels, clusters, lambda s, l, p=p: min_dcf(s, l, p)["min_dcf"],
            n_resamples, seed)
    return out


# ---------------------------------------------------------------------------
# decision-based (sequential) systems
# ---------------------------------------------------------------------------

def decision_metrics(accepted, labels, chunks_used, chunk_seconds: float = 1.0,
                     max_chunks: int = 5) -> dict:
    """The single operating point of a system that outputs accept / reject."""
    accepted = np.asarray(accepted).ravel().astype(bool)
    labels = np.asarray(labels).ravel().astype(int)
    chunks = np.asarray(chunks_used).ravel().astype(int)
    target = labels == 1
    n_t, n_i = int(target.sum()), int((~target).sum())
    fa = int((accepted & ~target).sum())
    fr = int((~accepted & target).sum())
    far, frr = error_count(fa, n_i), error_count(fr, n_t)
    stops = {k: int((chunks == k).sum()) for k in range(1, max_chunks + 1)}
    return {
        "n_target": n_t,
        "n_impostor": n_i,
        "far": far,
        "frr": frr,
        "balanced_accuracy": ((1 - frr["rate"]) + (1 - far["rate"])) / 2,
        "mean_chunks": float(chunks.mean()),
        "mean_seconds": float(chunks.mean() * chunk_seconds),
        "stopping_chunks": stops,
    }


# ---------------------------------------------------------------------------
# DET curves
# ---------------------------------------------------------------------------

DET_TICKS_PCT = (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 40)


def probit(rate, floor: float = 1e-4, ceiling: float = 0.5):
    """Normal deviate of a rate, clipped so that 0 and 1 stay plottable.

    A DET curve plots FAR against FRR on normal-deviate (probit) axes, on which
    two Gaussian score distributions give a straight line. A rate of exactly 0
    has no normal deviate, so it is clipped to the axis edge; callers should
    say so wherever a point sits there.
    """
    r = np.clip(np.asarray(rate, dtype=np.float64), floor, ceiling)
    return norm.ppf(r)


def det_curve(scores, labels) -> tuple[np.ndarray, np.ndarray]:
    """(FAR, FRR) along the full threshold sweep."""
    target, impostor = split_by_label(scores, labels)
    rates = metrics.compute(target, impostor)
    return rates.far, rates.frr


def setup_det_axes(ax, floor_pct: float = 0.02, ceiling_pct: float = 50.0) -> None:
    ticks = [t for t in DET_TICKS_PCT if floor_pct <= t <= ceiling_pct]
    for axis, setter, lim in ((ax.xaxis, ax.set_xticks, ax.set_xlim),
                              (ax.yaxis, ax.set_yticks, ax.set_ylim)):
        setter(norm.ppf(np.array(ticks) / 100))
        lim(norm.ppf(floor_pct / 100), norm.ppf(ceiling_pct / 100))
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.set_yticklabels([f"{t:g}" for t in ticks])
    ax.set_xlabel("False accept rate (%)")
    ax.set_ylabel("False reject rate (%)")
    ax.grid(True, color="#d8d7d2", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
