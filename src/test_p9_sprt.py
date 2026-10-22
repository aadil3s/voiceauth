"""Tests for the Phase 9 SPRT baseline.

    python -m src.test_p9_sprt

What is checked, and why:
  * The threshold formulas and the log-likelihood ratio, against values
    worked out by hand.
  * Wald's guarantee on data that meets Wald's assumptions: with independent
    Gaussian scores and a fitted (not given) density, and enough chunks that
    truncation never bites, the measured FAR and FRR must come out close to
    the nominal alpha and beta. If they did not, the implementation would be
    wrong, and the gap seen on LibriSpeech could not be blamed on the data.
  * Truncation: when no threshold is ever reached, every trial must still get
    a decision at the final chunk, by the documented rule.
  * Leakage: fitting must refuse held-out speakers.
  * The vectorised simulation used for tuning and the policy that runs
    through the shared harness must decide every trial identically.
"""

from __future__ import annotations

import numpy as np

from . import p5_chunks, p6_env, p9_sprt as s, policies

results: list[bool] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append(bool(ok))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"   ({detail})" if detail else ""))


def main() -> int:
    rng = np.random.default_rng(0)
    print("=" * 70)
    print("PHASE 9 SPRT TESTS")
    print("=" * 70)

    print("\nWald thresholds, by hand")
    a, b = s.wald_thresholds(0.05, 0.10)
    check("A = ln(0.90 / 0.05) = ln 18 = 2.890372", abs(a - np.log(18)) < 1e-12, f"{a:.6f}")
    check("B = ln(0.10 / 0.95) = -2.251292", abs(b - np.log(0.10 / 0.95)) < 1e-12, f"{b:.6f}")
    try:
        s.wald_thresholds(0.6, 0.6)
        check("alpha + beta > 1 is refused", False)
    except ValueError:
        check("alpha + beta > 1 is refused", True)

    print("\nlog-likelihood ratio, by hand")
    model = s.GaussianModel(mu=np.array([[0.0], [1.0]]), sd=np.array([[1.0], [1.0]]),
                            per_index=False)
    # Equal variances: LLR = (mu1 - mu0) / sd^2 * (s - (mu1 + mu0) / 2).
    check("score halfway between the means gives LLR 0", abs(model.llr_one(0.5, 0)) < 1e-12)
    check("score 1.0 gives LLR 0.5", abs(model.llr_one(1.0, 0) - 0.5) < 1e-12)
    check("vector and single-score forms agree",
          abs(model.llr(np.array([[1.0, 0.5]]))[0, 0] - 0.5) < 1e-12)

    print("\nWald's guarantee on data that meets its assumptions")
    # Independent Gaussian chunk scores, densities fitted from a training
    # sample, and 200 chunks so that truncation essentially never happens.
    alpha = beta = 0.05
    k = 200
    train_t = rng.normal(0.5, 1.0, (4000, 5))
    train_i = rng.normal(-0.5, 1.0, (4000, 5))
    fitted = s.fit_gaussians(train_t, train_i, per_index=False)
    up, lo = s.wald_thresholds(alpha, beta)
    test_t = rng.normal(0.5, 1.0, (20000, k))
    test_i = rng.normal(-0.5, 1.0, (20000, k))
    acc_t, ch_t = s.simulate(fitted.llr(test_t), up, lo)
    acc_i, ch_i = s.simulate(fitted.llr(test_i), up, lo)
    far, frr = acc_i.mean(), 1 - acc_t.mean()
    # Wald's bound: measured alpha' <= alpha / (1 - beta). Overshoot of the
    # thresholds usually makes it somewhat smaller than alpha, never larger.
    bound = alpha / (1 - beta) + 3 * np.sqrt(alpha * (1 - alpha) / 20000)
    check("FAR is close to nominal alpha (within Wald's bound, above alpha / 3)",
          alpha / 3 <= far <= bound, f"FAR {far:.4f}, alpha {alpha}, bound {bound:.4f}")
    check("FRR is close to nominal beta (within Wald's bound, above beta / 3)",
          beta / 3 <= frr <= bound, f"FRR {frr:.4f}, beta {beta}, bound {bound:.4f}")
    check("truncation did not bite (under 0.1% of trials reached the limit)",
          max((ch_t == k).mean(), (ch_i == k).mean()) < 0.001)

    print("\ntruncation forces a decision at the final chunk")
    x = rng.normal(0, 1, (500, 5))
    llr = model.llr(x)
    tiny = 1e-300
    up, lo = s.wald_thresholds(tiny, tiny)          # thresholds no trial can reach
    acc, ch = s.simulate(llr, up, lo, truncation="sign")
    check("every trial is decided at chunk 5", bool((ch == 5).all()))
    check("by the sign of L_5", bool(np.array_equal(acc, llr.sum(axis=1) >= 0)))
    acc_r, _ = s.simulate(llr, up, lo, truncation="reject")
    check("the 'reject' rule fails closed when no threshold was reached", not acc_r.any())

    print("\nleakage guard (real splits)")
    scores = p5_chunks.load_scores()
    split = p6_env.build_rl_split(scores, save=False)
    data = s.training_scores(scores, split)
    held_out = {scores["speakers"][i] for i in split.eval_speakers}
    check("fitting data contains no held-out enrolled speaker",
          not held_out & set(data["enrolled_speaker_ids"]))
    check("fitting data is the 20 training speakers", len(data["enrolled_speaker_ids"]) == 20)
    try:
        s.assert_no_held_out(list(held_out)[:1] + data["enrolled_speaker_ids"], split, scores)
        check("a held-out speaker in the fit raises", False)
    except AssertionError:
        check("a held-out speaker in the fit raises", True)
    s.assert_no_held_out(data["enrolled_speaker_ids"], split, scores)
    check("the training speakers alone pass", True)

    print("\nvectorised simulation and the harness agree")
    eval_pool = p6_env.make_eval_pool(scores, split)
    fitted = s.fit_gaussians(data["target"], data["impostor"], per_index=False)
    for a_, b_ in ((0.0071, 0.0035), (0.05, 0.05), (1e-6, 0.2)):
        pol = s.SPRTPolicy(fitted, a_, b_)
        ep = policies.run_episodes(pol, scores, split, eval_pool)
        acc_v, ch_v = s.simulate(fitted.llr(eval_pool.chunk_scores), pol.upper, pol.lower)
        check(f"alpha {a_:g}, beta {b_:g}: identical decisions and chunk counts on 3,200 trials",
              np.array_equal(acc_v, ep["accepted"]) and np.array_equal(ch_v, ep["chunks"]))

    passed, total = sum(results), len(results)
    print("\n" + "=" * 70)
    print(f"{passed}/{total} passed")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
