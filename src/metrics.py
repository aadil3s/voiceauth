"""Verification error rates: FAR, FRR, EER, and FRR at a fixed FAR.

THE DECISION RULE
-----------------
A verification system compares a score against a THRESHOLD:

    score >= threshold  ->  accept
    score <  threshold  ->  reject

Every metric here is a function of where you put that threshold. There is no
single "accuracy" -- there is a curve, and choosing a point on it is a policy
decision about which mistake you would rather make.

THE TWO ERRORS
--------------
    FAR  false accept rate = fraction of IMPOSTOR scores >= threshold
                             (letting the wrong person in)
    FRR  false reject rate = fraction of GENUINE scores <  threshold
                             (locking the right person out)

Raising the threshold makes the system suspicious: FAR falls, FRR rises.
Lowering it makes the system permissive: the reverse. They trade off strictly
against each other, which is why "near-zero false negatives" is only a
meaningful goal once you say at what FAR.

    EER  equal error rate = the point where FAR == FRR.

EER is a single number summarising the whole curve, useful for comparing
systems. It is NOT an operating point anybody would deploy -- it is just where
the two curves cross.

RESOLUTION, WHICH MATTERS MORE THAN IT SOUNDS
---------------------------------------------
FAR is a fraction of a finite number of impostor trials. With N impostor
trials, the only FAR values you can OBSERVE are 0/N, 1/N, 2/N, ... So the
smallest non-zero FAR you can measure is 1/N. Asking for FAR = 0.01% from 1000
trials is asking a question the data cannot answer: every threshold that gives
"0 false accepts out of 1000" is consistent with a true FAR anywhere from 0% to
roughly 0.3%. Reporting a number there would be false precision.

The same applies to FRR with the number of genuine trials, and that floor is
usually much coarser because genuine trials are scarcer.

This module therefore refuses to report below its own resolution.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


# ---------------------------------------------------------------------------
# resolution
# ---------------------------------------------------------------------------

def resolution_floor(n_trials: int) -> float:
    """Smallest observable non-zero rate given `n_trials`."""
    return 1.0 / n_trials if n_trials > 0 else float("inf")


# ---------------------------------------------------------------------------
# the sweep
# ---------------------------------------------------------------------------

@dataclass
class ErrorRates:
    """FAR/FRR evaluated at every candidate threshold, plus derived numbers."""

    thresholds: np.ndarray
    far: np.ndarray
    frr: np.ndarray
    n_genuine: int
    n_impostor: int
    eer: float
    eer_threshold: float
    genuine_scores: np.ndarray = field(repr=False, default=None)
    impostor_scores: np.ndarray = field(repr=False, default=None)

    @property
    def far_floor(self) -> float:
        return resolution_floor(self.n_impostor)

    @property
    def frr_floor(self) -> float:
        return resolution_floor(self.n_genuine)


def compute(genuine: np.ndarray, impostor: np.ndarray) -> ErrorRates:
    """Sweep the threshold across the full score range and compute FAR/FRR.

    Uses searchsorted rather than comparing every score against every
    threshold: the naive version builds an (n_thresholds x n_scores) boolean
    array, which for 30,000 impostor scores is ~900 million entries.
    """
    genuine = np.asarray(genuine, dtype=np.float64).ravel()
    impostor = np.asarray(impostor, dtype=np.float64).ravel()
    if genuine.size == 0 or impostor.size == 0:
        raise ValueError("need at least one genuine and one impostor score")

    gen_sorted = np.sort(genuine)
    imp_sorted = np.sort(impostor)

    # Candidate thresholds: every distinct score, plus endpoints just outside
    # the range so the curve reaches FAR=0 and FRR=0 exactly.
    scores = np.unique(np.concatenate([gen_sorted, imp_sorted]))
    span = float(scores[-1] - scores[0]) or 1.0
    thresholds = np.concatenate([
        [scores[0] - 0.01 * span],
        scores,
        [scores[-1] + 0.01 * span],
    ])

    # accept if score >= threshold
    n_imp, n_gen = imp_sorted.size, gen_sorted.size
    far = (n_imp - np.searchsorted(imp_sorted, thresholds, side="left")) / n_imp
    frr = np.searchsorted(gen_sorted, thresholds, side="left") / n_gen

    eer_value, eer_thr = _equal_error_rate(thresholds, far, frr)

    return ErrorRates(
        thresholds=thresholds,
        far=far,
        frr=frr,
        n_genuine=n_gen,
        n_impostor=n_imp,
        eer=eer_value,
        eer_threshold=eer_thr,
        genuine_scores=genuine,
        impostor_scores=impostor,
    )


def _equal_error_rate(thresholds: np.ndarray, far: np.ndarray,
                      frr: np.ndarray) -> tuple[float, float]:
    """Find where FAR and FRR cross, interpolating between the two thresholds
    that straddle the crossing.

    Without interpolation the EER would be quantised to the step size of
    whichever curve is coarser, which with few genuine trials is very coarse.
    """
    diff = far - frr                      # positive at low thresholds
    below = np.nonzero(diff <= 0)[0]
    if below.size == 0:                   # curves never cross
        i = int(np.argmin(np.abs(diff)))
        return float((far[i] + frr[i]) / 2.0), float(thresholds[i])

    i = int(below[0])
    if i == 0:
        return float((far[0] + frr[0]) / 2.0), float(thresholds[0])

    d0, d1 = diff[i - 1], diff[i]
    w = 0.0 if d0 == d1 else float(d0 / (d0 - d1))   # fraction of the way
    far_at_cross = far[i - 1] + w * (far[i] - far[i - 1])
    frr_at_cross = frr[i - 1] + w * (frr[i] - frr[i - 1])
    thr = thresholds[i - 1] + w * (thresholds[i] - thresholds[i - 1])
    return float((far_at_cross + frr_at_cross) / 2.0), float(thr)


# ---------------------------------------------------------------------------
# operating points
# ---------------------------------------------------------------------------

@dataclass
class OperatingPoint:
    target_far: float
    measurable: bool
    frr: float | None
    threshold: float | None
    achieved_far: float | None
    note: str

    def format_frr(self) -> str:
        if not self.measurable:
            return "unmeasurable"
        return f"{self.frr * 100:.2f}%"


def frr_at_far(rates: ErrorRates, target_far: float,
               far_floor: float | None = None) -> OperatingPoint:
    """FRR at the strictest threshold whose FAR still meets `target_far`.

    Returns measurable=False when `target_far` is below the resolution floor
    of the impostor set. In that case no honest number exists: a threshold
    showing "0 false accepts out of N" is equally consistent with a true FAR
    of 0 or of nearly 1/N, so quoting an FRR there implies a precision the
    data does not have.

    `far_floor` overrides the floor implied by the raw score count. This is
    needed whenever scores are not independent. Pooling 30 speakers x 1000
    impostor utterances yields 30,000 SCORES but only 1,000 distinct impostor
    RECORDINGS -- the same audio re-scored against 30 templates. The count of
    distinct recordings is what limits resolution, so the caller passes it in
    rather than letting the raw score count imply a precision that is not
    there.
    """
    floor = rates.far_floor if far_floor is None else far_floor

    if target_far < floor:
        return OperatingPoint(
            target_far=target_far,
            measurable=False,
            frr=None,
            threshold=None,
            achieved_far=None,
            note=(f"target FAR {target_far:.2%} is below the resolution floor "
                  f"{floor:.3%}"),
        )

    # thresholds ascend, so FAR is non-increasing: the FIRST index that meets
    # the target is the most permissive one, which is also the lowest FRR.
    ok = np.nonzero(rates.far <= target_far)[0]
    if ok.size == 0:
        return OperatingPoint(
            target_far=target_far,
            measurable=False,
            frr=None,
            threshold=None,
            achieved_far=None,
            note="no threshold achieves this FAR",
        )

    i = int(ok[0])
    return OperatingPoint(
        target_far=target_far,
        measurable=True,
        frr=float(rates.frr[i]),
        threshold=float(rates.thresholds[i]),
        achieved_far=float(rates.far[i]),
        note="",
    )


def frr_at_far_table(rates: ErrorRates, targets: tuple[float, ...],
                     far_floor: float | None = None) -> list[OperatingPoint]:
    return [frr_at_far(rates, t, far_floor=far_floor) for t in targets]


# ---------------------------------------------------------------------------
# summarising across speakers
# ---------------------------------------------------------------------------

def summarise(values: np.ndarray) -> dict[str, float]:
    """Median and spread. The spread is the point of a multi-speaker design.

    Median rather than mean because a single badly-enrolled speaker can drag a
    mean a long way, and with 30 speakers that is not a rare event. The
    interquartile range says how much the system varies BETWEEN users, which is
    the thing a single-speaker experiment cannot tell you at all.
    """
    values = np.asarray(values, dtype=np.float64)
    q1, q3 = np.percentile(values, [25, 75])
    return {
        "n": int(values.size),
        "median": float(np.median(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(q3 - q1),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }
