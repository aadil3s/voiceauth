# Phase 9 results

Reporting metrics, an SPRT baseline, and a VoxCeleb1-O evaluation, added to the
finished Phase 1-8 work. Written milestone by milestone; this file is completed
in M6.

Nothing from Phases 1-8 was changed. All Phase 9 code is in `src/p9_*.py`, its
tests in `src/test_p9_*.py`, and every output in `results/phase9/`.

---

## M1: metrics module and the LibriSpeech re-report (22 October 2026)

```
python -m src.test_p9_metrics     29 checks
python -m src.p9_librispeech      the re-report (about 25 min first run, seconds after)
```

### What was built

`src/p9_metrics.py` is the module every later Phase 9 step uses. Given scores
and labels (1 = target, 0 = impostor) it returns:

| Metric | How it is computed |
|---|---|
| EER | By `src.metrics.compute`, the function Phase 4 used, so the definition is unchanged: FAR and FRR evaluated at every observed score, and the FAR = FRR crossing linearly interpolated between the two thresholds either side of it. Checked against scikit-learn's ROC curve in the tests. |
| minDCF | `C_miss * P_miss * P_target + C_fa * P_fa * (1 - P_target)`, divided by `min(C_miss * P_target, C_fa * (1 - P_target))`, minimised over thresholds. Reported at P_target = 0.01 and 0.05, with C_miss = C_fa = 1. |
| FRR at fixed FAR | FRR at the most permissive threshold whose FAR does not exceed 1% (or 0.1%). A FAR target below 1 / (number of impostor trials) is reported as unmeasurable. |
| Reliability | Every FAR and FRR carries its raw error count and trial count, and is flagged unreliable if it rests on fewer than 30 errors (Doddington's rule of 30). |
| 95% intervals | Bootstrap for EER and minDCF, resampling enrolled speakers (with all their trials), 1,000 resamples, seed 1346. |
| DET curves | FAR against FRR on normal-deviate (probit) axes. |

### Trial set

Everything is on the **held-out pool every Phase 7 policy was scored on**: the
10 enrolled speakers held out from training, 20 genuine trials each, and 300
held-out impostor utterances scored against each of their templates. That is
200 target trials and 3,000 impostor trials. Templates are unchanged: the mean
of 10 five-second enrolment embeddings per speaker.

### Check 1: Phase 7 reproduces exactly

The PPO models were loaded from disk, not retrained, and the hand-tuned,
per-chunk and fixed-threshold rules were rebuilt by the Phase 7 code on the same
training split. All 34 published values (balanced accuracy, FAR, FRR and mean
audio for 9 systems, plus the PPO mean) reproduce with a difference of 0.
Phase 4's pooled EERs on all 30 speakers also reproduce (0.500% at 5 s, 4.167%
at 1 s).

### Sequential systems (one operating point each)

| System | Bal. acc. | FAR | FRR | Mean audio |
|---|---|---|---|---|
| PPO, mean ± std of 3 seeds | 98.90 ± 0.25% | 2.20 ± 0.50% | 0.00% | 1.161 ± 0.029 s |
| hand-tuned rule (3 constants) | 98.67% | 2.67% (80 / 3,000) | 0.00% (0 / 200) | 1.497 s |
| per-chunk rule (10 constants) | 98.58% | 2.83% (85 / 3,000) | 0.00% (0 / 200) | 1.553 s |
| fixed threshold, 1 chunk | 94.55% | 10.40% (312 / 3,000) | 0.50% (1 / 200) | 1 s |
| fixed threshold, 2 chunks | 97.63% | 4.73% (142 / 3,000) | 0.00% | 2 s |
| fixed threshold, 3 chunks | 99.07% | 1.87% (56 / 3,000) | 0.00% | 3 s |
| fixed threshold, 4 chunks | 98.52% | 2.97% (89 / 3,000) | 0.00% | 4 s |
| fixed threshold, 5 chunks | 98.68% | 2.63% (79 / 3,000) | 0.00% | 5 s |

Every FAR here rests on 54 or more false accepts, so the FARs pass the rule of
30. Every FRR rests on 0 or 1 false reject, so **every FRR is flagged
unreliable**.

### Score-based systems (EER and minDCF, 95% intervals)

| System | EER | minDCF (P = 0.01) | minDCF (P = 0.05) |
|---|---|---|---|
| 1 s (one chunk) | 2.40% [1.50, 3.13] | 0.278 [0.178, 0.329] | 0.191 [0.119, 0.237] |
| mean of 2 chunks | 0.50% [0.00, 1.50] | 0.068 [0.000, 0.144] | 0.039 [0.000, 0.068] |
| mean of 3 chunks | 0.13% [0.00, 0.40] | 0.020 [0.000, 0.035] | 0.020 [0.000, 0.035] |
| mean of 4 chunks | 0.03% [0.00, 0.10] | 0.015 [0.000, 0.030] | 0.006 [0.000, 0.015] |
| mean of 5 chunks | 0.07% [0.00, 0.20] | 0.010 [0.000, 0.020] | 0.010 [0.000, 0.015] |
| one embedding of 2 s | 0.13% [0.00, 0.33] | 0.038 [0.000, 0.076] | 0.011 [0.000, 0.034] |
| one embedding of 3, 4 or 5 s | 0.00% | 0.000 | 0.000 |
| full utterance (median 11.6 s) | 0.00% | 0.000 | 0.000 |

Full tables, including FRR at FAR 1% and 0.1% with error counts, are in
`results/phase9/tables/`.

### What these numbers mean

**The reproduction is exact.** Every method in Phase 9 sees exactly the scores
Phase 7 saw, which is what makes later comparisons (SPRT in M2) fair.

**On this held-out pool, LibriSpeech is too easy to separate the systems at
3 seconds or more.** One embedding of 3 s or more, and the full utterance,
make no errors at all on these 3,200 trials: every genuine score is above every
impostor score. Their EER and minDCF are exactly 0, and so are their intervals.
That is a ceiling, not a measurement of how good they are. It means this trial
set cannot tell those systems apart, and it is the strongest argument for the
VoxCeleb1-O evaluation in M3 onwards.

**Most low error rates rest on too few errors to trust.** With 200 genuine
trials, the FRRs in these tables come from 0 to 39 false rejects, and most from
0 to 4. Every FRR-at-fixed-FAR value is flagged, because at least one side of it
rests on fewer than 30 errors: at FAR = 0.1% the FAR side is only 3 false
accepts out of 3,000, and that applies even to the one FRR (39 rejects, at 1 s)
that is itself large enough. A FRR of 0.00% means "0 of 200 genuine trials were
rejected", which is consistent with a true rate anywhere up to about 1.5%.

**The intervals are wide because they rest on 10 speakers.** Resampling by
speaker is the honest choice (one difficult speaker produces many errors at
once), but with 10 held-out speakers the interval for the 1 s EER runs from
1.50% to 3.13%. Intervals that touch 0 do so because some resamples happen to
contain only easy speakers.

**The held-out 10 speakers are easier than the full 30.** The 1 s EER is 2.40%
here and 4.17% over all 30 speakers in Phase 4; at 5 s it is 0.00% here and
0.50% over all 30. Phase 4 already found that per-speaker EER at 1 s ranges
from 0% to 15%, so which speakers land in a test set moves the number a lot.
Both sets are reported and labelled; neither should be quoted without saying
which it is.

**Averaging chunk scores is weaker than one longer embedding.** At 2 s, the
mean of two 1-second chunk scores gives 0.50% EER; one embedding of the same
2 seconds gives 0.13%. The encoder does better when it sees the audio together.
This is the gap Phase 5 found, and it is a limit on every sequential method
here, which only ever sees per-chunk scores.

**Two things to say plainly about the sequential results.**

1. The fixed 3-chunk rule has the highest balanced accuracy of any system
   (99.07%, against PPO's 98.90%). That is 0.17 points, inside the spread
   between PPO seeds (0.25), so it is not a meaningful difference, and it costs
   3.0 s of audio against PPO's 1.16 s. It does not change the Phase 7 claim,
   which was always matched accuracy at lower audio cost. Phase 7 did not
   publish the fixed 3- and 4-chunk rules; they are new rows here, tuned by the
   same Phase 7 code on the training split.
2. All sequential systems have FRR = 0, so on a DET plot they sit on the
   bottom edge. The figure draws them in a separate strip under the DET axes, at
   their true FAR, rather than stacking them on the edge.

### Outputs

| File | Contents |
|---|---|
| `tables/p9_librispeech_consistency.*` | the 34 reproduced Phase 7 values |
| `tables/p9_librispeech_main_comparison.*` | PRD table 1 (SPRT added in M2) |
| `tables/p9_librispeech_score_based.*` | EER, minDCF, FRR at fixed FAR, intervals (`_full` has every column) |
| `tables/p9_librispeech_sequential.*` | operating points and stopping-chunk counts |
| `tables/p9_librispeech_phase4_all_speakers.*` | the Phase 4 30-speaker numbers with the new metrics |
| `figures/p9_det_librispeech.{png,pdf}` | DET curves, sequential systems in a strip below |
| `environment.json` | package versions, hardware, cache locations |
