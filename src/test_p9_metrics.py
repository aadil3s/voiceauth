"""Tests for the Phase 9 metrics module.

    python -m src.test_p9_metrics

Each check uses a case whose right answer is known in advance: perfectly
separated scores, identical distributions, small examples worked out by hand,
or an independent implementation (scikit-learn's ROC curve). A metric that
passes only its own example proves little, so every value here is compared
against something computed a different way.
"""

from __future__ import annotations

import numpy as np

from . import p9_metrics as m

results: list[bool] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append(bool(ok))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"   ({detail})" if detail else ""))


def labelled(target, impostor):
    scores = np.concatenate([target, impostor])
    labels = np.concatenate([np.ones(len(target), int), np.zeros(len(impostor), int)])
    return scores, labels


def sklearn_eer(scores, labels) -> float:
    """EER from scikit-learn's ROC, interpolated where FPR crosses FNR."""
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1 - tpr
    d = fpr - fnr
    i = int(np.flatnonzero(d >= 0)[0])
    if i == 0 or d[i] == 0:
        return float((fpr[i] + fnr[i]) / 2)
    w = d[i - 1] / (d[i - 1] - d[i])
    return float(((fpr[i - 1] + w * (fpr[i] - fpr[i - 1]))
                  + (fnr[i - 1] + w * (fnr[i] - fnr[i - 1]))) / 2)


def main() -> int:
    rng = np.random.default_rng(0)
    print("=" * 70)
    print("PHASE 9 METRICS TESTS")
    print("=" * 70)

    print("\nEER")
    s, l = labelled([0.8, 0.9, 1.0], [0.0, 0.1, 0.2])
    check("perfectly separated scores give EER 0", m.eer(s, l)["eer"] == 0.0)

    x = rng.normal(0, 1, 40000)
    s, l = labelled(x[:20000], x[20000:])
    e = m.eer(s, l)["eer"]
    check("identical distributions give EER of about 50%", abs(e - 0.5) < 0.02, f"{e:.4f}")

    s, l = labelled([0.5, 0.6, 0.7, 0.8], [0.1, 0.2, 0.55, 0.65])
    check("hand-checked case gives EER 25%", abs(m.eer(s, l)["eer"] - 0.25) < 1e-12)

    for trial in range(3):
        t = rng.normal(1.5, 1, 1500 + 400 * trial)
        i = rng.normal(0, 1.2, 2500)
        s, l = labelled(t, i)
        ours, ref = m.eer(s, l)["eer"], sklearn_eer(s, l)
        tol = 1.0 / min(len(t), len(i))
        check(f"matches scikit-learn ROC EER, random set {trial + 1}",
              abs(ours - ref) <= tol, f"ours {ours:.5f}, sklearn {ref:.5f}, tol {tol:.5f}")

    print("\nminDCF, worked by hand")
    # targets 0.9 0.8 0.3, impostors 0.1 0.2 0.7. Accept if score >= threshold.
    # The best threshold for P_target = 0.01 sits in (0.7, 0.8]: one miss of 3,
    # no false accepts. DCF = 0.01 * 1/3 / min(0.01, 0.99) = 1/3.
    s, l = labelled([0.9, 0.8, 0.3], [0.1, 0.2, 0.7])
    d = m.min_dcf(s, l, 0.01)
    check("P_target 0.01 gives 1/3", abs(d["min_dcf"] - 1 / 3) < 1e-12, f"{d['min_dcf']:.6f}")
    check("  at P_miss 1/3, P_fa 0", abs(d["p_miss"] - 1 / 3) < 1e-12 and d["p_fa"] == 0)
    d = m.min_dcf(s, l, 0.05)
    check("P_target 0.05 gives 1/3", abs(d["min_dcf"] - 1 / 3) < 1e-12)
    # At P_target 0.5 the normaliser is min(0.5, 0.5) and DCF = P_miss + P_fa,
    # whose minimum here is 1/3 (either 1 miss and 0 false accepts, or 0 and 1).
    check("P_target 0.5 gives 1/3", abs(m.min_dcf(s, l, 0.5)["min_dcf"] - 1 / 3) < 1e-12)
    # Unnormalised all-accept cost for P_target 0.01 is 0.99; normalised 99.
    # The minimum can never exceed the cost of the trivial "always reject",
    # which is exactly 1 after normalisation for P_target <= 0.5.
    x = rng.normal(0, 1, 4000)
    s, l = labelled(x[:2000], x[2000:])
    d = m.min_dcf(s, l, 0.01)
    check("useless system scores at most 1 (the always-reject cost)",
          d["min_dcf"] <= 1.0 + 1e-12, f"{d['min_dcf']:.4f}")
    check("parameters are reported with the value",
          d["params"] == {"p_target": 0.01, "c_miss": 1.0, "c_fa": 1.0} and "0.01" in d["label"])

    print("\nFRR at fixed FAR, worked by hand")
    # 5 targets, 10 impostors at 0.0 .. 0.9. For FAR <= 10% the most permissive
    # threshold is 0.85: only the 0.9 impostor passes (1 of 10), and targets
    # 0.6 and 0.4 fall below it (2 of 5 rejected, FRR 40%).
    s, l = labelled([0.95, 0.9, 0.85, 0.6, 0.4], np.arange(10) / 10)
    r = m.frr_at_far(s, l, 0.10)
    check("FRR 40% at FAR 10%", r["measurable"] and abs(r["frr"]["rate"] - 0.4) < 1e-12)
    check("  with 2 false rejects of 5 and 1 false accept of 10",
          r["frr"]["errors"] == 2 and r["frr"]["trials"] == 5
          and r["far"]["errors"] == 1 and r["far"]["trials"] == 10)
    check("  both flagged unreliable (under 30 errors)",
          not r["frr"]["reliable"] and not r["far"]["reliable"])
    r = m.frr_at_far(s, l, 0.05)
    check("FAR 5% with 10 impostors is unmeasurable", r["measurable"] is False and r["frr"] is None)

    print("\nrule of 30")
    check("29 errors flagged unreliable", m.error_count(29, 1000)["reliable"] is False)
    check("30 errors accepted", m.error_count(30, 1000)["reliable"] is True)

    print("\nbootstrap")
    t = rng.normal(1.5, 1, 600)
    i = rng.normal(0, 1, 3000)
    s, l = labelled(t, i)
    spk = np.concatenate([np.repeat(np.arange(10), 60), np.repeat(np.arange(10), 300)])
    a = m.bootstrap_score_metrics(s, l, spk, 200, seed=7)
    b = m.bootstrap_score_metrics(s, l, spk, 200, seed=7)
    c = m.bootstrap_score_metrics(s, l, spk, 200, seed=8)
    check("same seed reproduces the interval exactly", a == b)
    check("a different seed gives a different interval", a["eer"] != c["eer"])
    point = m.eer(s, l)["eer"]
    check("interval contains the point estimate",
          a["eer"]["low"] <= point <= a["eer"]["high"],
          f"{a['eer']['low']:.4f} <= {point:.4f} <= {a['eer']['high']:.4f}")
    check("interval reports its cluster count", a["eer"]["n_clusters"] == 10)
    one = m.cluster_bootstrap(s, l, np.zeros(len(s)), lambda x, y: m.eer(x, y)["eer"], 50, 1)
    check("one cluster: every resample is the full set, so the interval has width 0",
          one["low"] == one["high"] == point)

    print("\ndecision-based systems, worked by hand")
    acc = np.array([1, 1, 0, 1, 0, 0, 0, 1], bool)
    lab = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    ch = np.array([1, 2, 5, 1, 1, 3, 1, 1])
    d = m.decision_metrics(acc, lab, ch)
    check("FRR 1/4, FAR 1/4", d["frr"]["rate"] == 0.25 and d["far"]["rate"] == 0.25)
    check("balanced accuracy 75%", abs(d["balanced_accuracy"] - 0.75) < 1e-12)
    check("mean audio 1.875 chunks", abs(d["mean_chunks"] - 1.875) < 1e-12)
    check("stopping distribution {1:5, 2:1, 3:1, 4:0, 5:1}",
          d["stopping_chunks"] == {1: 5, 2: 1, 3: 1, 4: 0, 5: 1})

    print("\nDET axes")
    check("probit of 50% is 0", abs(float(m.probit(0.5))) < 1e-12)
    check("a rate of 0 is clipped, not infinite", np.isfinite(m.probit(0.0)))

    passed, total = sum(results), len(results)
    print("\n" + "=" * 70)
    print(f"{passed}/{total} passed")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
