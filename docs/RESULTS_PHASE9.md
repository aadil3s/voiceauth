# Phase 9 results

Reporting metrics, an SPRT baseline, and a VoxCeleb1-O evaluation, added to the
finished Phase 1-8 work, 22 October to 5 November 2026.

Nothing from Phases 1-8 was changed, and neither the encoder nor the PPO
policies were retrained. All Phase 9 code is in `src/p9_*.py`, its tests in
`src/test_p9_*.py` (77 checks), and every output in `results/phase9/`. The
summary comes first; the milestone sections after it hold the detail behind
every number.

## Summary

### What was run, on what data

| Step | Data | What |
|---|---|---|
| M1 | LibriSpeech held-out pool: 10 unseen enrolled speakers, 200 target and 3,000 impostor trials | standard metrics (EER, minDCF at P_target 0.01 and 0.05, FRR at fixed FAR, DET), 95% intervals by resampling speakers (1,000 resamples, seed 1346) |
| M2 | same pool; tuned on the Phase 7 training split only | Wald's SPRT on 1-second chunk scores, alpha and beta chosen by the same reward as the hand-tuned rule |
| M3-M4 | VoxCeleb1-O cleaned list, 40 speakers, 37,611 trials | data check; standard protocol, raw cosine, PyTorch and watch (ONNX fp16) encoders |
| M5 | same, test side cut to 1-5 s; sequential test on the 27,536 trials with a test file of at least 5 s | duration curve; every policy frozen from LibriSpeech (zero-shot) |
| M7 | VoxCeleb split into two speaker-disjoint halves of 20 | one score map fitted on one half, applied to every method, evaluated on the other (not the official protocol) |
| M8 | LibriSpeech, VoxCeleb zero-shot and recalibrated | experiments the literature review asks for: a confidence-interval stopping rule, every rule re-tuned to PPO's audio, decision time per class |
| M9 | same three trial sets | every classical rule capped at three chunks, reward-tuned and matched to PPO's audio |

### The key numbers

| Question | Answer |
|---|---|
| VoxCeleb1-O EER, full utterance, PyTorch / watch fp16 | 0.90% [0.64, 1.18] / 0.91% [0.65, 1.18] |
| minDCF (P = 0.01 / 0.05), PyTorch | 0.110 / 0.069 |
| VoxCeleb1-O EER at 1 s / 2 s / 3 s of test audio | 7.71% / 2.48% / 1.54% |
| PPO against SPRT, LibriSpeech held-out | PPO 98.90 ± 0.25% at 1.16 s; SPRT 99.35% at 1.42 s; tied on reward (0.922) |
| Does PPO's 22% saving over the hand-tuned rule carry to VoxCeleb? | The audio saving does (23% zero-shot, 17% recalibrated); matched accuracy does not (3.4-4.5 points behind zero-shot, about 1.5 recalibrated) |
| At the same audio as PPO, LibriSpeech (M8) | PPO 98.90%; SPRT 99.22%, confidence-interval rule 99.42% (not significantly different); hand-tuned rule 98.17% (significantly lower) |
| Capped at 3 chunks and at PPO's audio, LibriSpeech (M9) | hand-tuned 99.00%, SPRT 99.05%, confidence rule 99.63%, all waiting at most 3 s against PPO's 3-4 s |

### Our VoxCeleb1-O number against the model card

The model card reports 0.80% EER on the cleaned VoxCeleb1 test list with
cosine scoring; we measure 0.90%. The card does not say whether scores were
normalised, but SpeechBrain's own evaluation recipe for this model switches on
s-norm score normalisation by default, and we, by design, use raw cosine. That
is the most likely reason for the 0.1-point gap. It could not be confirmed here
(s-norm needs VoxCeleb training audio as its cohort), and 0.80% lies inside our
interval, so the two are statistically consistent.

### Does SPRT close the gap to PPO?

Yes, and more. On LibriSpeech, SPRT is more accurate than PPO (99.35% against
98.90%, mostly fewer false accepts) and PPO is cheaper (1.16 s against 1.42 s).
The paired intervals exclude 0 for both differences against two of the three
PPO seeds. On the reward both were tuned for, they are level. SPRT also beats
the hand-tuned rule on both accuracy and audio, so it is the strongest
classical baseline in the project. Neither SPRT nor PPO dominates: they are two
points on one accuracy-against-audio trade-off. On VoxCeleb, SPRT stays 1.1 to
2.4 points more accurate than PPO in every condition, at 0.17 to 0.51 s more
audio.

### Does the efficiency result transfer from LibriSpeech to VoxCeleb?

Partly. PPO still uses noticeably less audio than the hand-tuned rule on
VoxCeleb (23% zero-shot, 17% after recalibration), so it still learned to
decide early. It no longer does so at matched accuracy: zero-shot it is 3.4 to
4.5 points behind, and after recalibration about 1.5 behind, every interval
excluding 0. The main cause of the zero-shot failure is shared by every
method: VoxCeleb genuine scores sit about 0.18 lower, so all LibriSpeech
thresholds over-reject. One score map fitted on impostor scores alone recovers
5 to 8 points for every method. The methods with the most freedom to fit
LibriSpeech (PPO, SPRT) transfer worst; the simple per-chunk rule transfers
best.

The fair statement for the thesis: on LibriSpeech, PPO matches the hand-tuned
rule's accuracy with 22% less audio, and sits beside SPRT on the same
trade-off; on VoxCeleb, PPO keeps a 17-23% audio saving but gives up 1.5 to 4.5
points of accuracy. M8 adds that classical sequential rules (SPRT, a
confidence-interval rule) re-tuned to PPO's audio match its accuracy on
LibriSpeech, so the saving comes from sequential stopping rather than from
learning. M9 then shows that a classical rule capped at three chunks matches
PPO's short worst-case wait too, at the same or better accuracy, so PPO has no
remaining advantage over classical sequential rules in this system.

### Limitations

* **SPRT's independence assumption fails.** Chunk scores from one utterance
  are correlated (0.36 genuine, 0.43 impostor), so Wald's error guarantee does
  not hold: measured error rates ran up to 7 times the nominal ones. alpha and
  beta are tuning knobs here, not guarantees.
* **Single enrolment against a template.** VoxCeleb1-O enrols from one
  utterance per trial; the LibriSpeech pipeline used a template averaged over
  10 five-second embeddings. The two sets of numbers are not directly
  comparable, and this difference is part of why VoxCeleb scores are lower.
* **Low-FAR and low-FRR figures are unreliable where errors are few.** On
  LibriSpeech every FRR rests on 0 or 1 false reject of 200 and is flagged; on
  VoxCeleb most frozen-method FARs rest on fewer than 30 false accepts and are
  flagged. Every such figure carries its count.
* **In-domain against cross-domain.** The encoder was trained on VoxCeleb, so
  VoxCeleb1-O is its home ground and the in-domain check; every LibriSpeech
  result is, for the encoder, cross-domain.
* **LibriSpeech is near a ceiling at 3 s or more.** With 10 held-out speakers
  the trial set cannot separate the stronger systems; intervals are wide
  because they rest on 10 speakers.
* **Sequential VoxCeleb results use 73% of the trials** (test file at least
  5 s), because the policies were built for five 1-second chunks.
* **M7 is not the official protocol.** It uses half the speakers for
  calibration, and a deployed system would not have labelled VoxCeleb data;
  the impostor-only map is the realistic version.
* **Chunk scores are weaker than one embedding of the same audio** (2.20%
  against 1.54% EER at 3 s on VoxCeleb), a limit on every sequential method
  in this design.

### Numbers from outside this repository

Every figure below is quoted, not computed here. Check each before citing.

| Number or fact | Source |
|---|---|
| EER 0.80% on "Voxceleb1-test set(Cleaned)", release 05-03-21; "trained on Voxceleb 1+ Voxceleb2 training data"; "cosine distance between speaker embeddings"; trained with SpeechBrain (aa018540) | SpeechBrain model card, https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb, accessed 27 October 2026 |
| SpeechBrain's verification recipe for this model uses `score_norm: s-norm`, `cohort_size: 20000`, and the cleaned list `veri_test2.txt` | `recipes/VoxCeleb/SpeakerRec/hparams/verification_ecapa.yaml`, SpeechBrain GitHub, develop branch, accessed 28 October 2026 |
| Cleaned VoxCeleb1 list: 37,611 trials (18,802 target, 18,809 non-target); original: 37,720 (18,860 / 18,860) | PRD section 6.1 and the PaddleSpeech VoxCeleb documentation; both confirmed by counting the files themselves (M3) |
| The cleaned list is `meta/veri_test2.txt` on the official VoxCeleb1 page | https://www.robots.ox.ac.uk/~vgg/data/voxceleb/vox1.html |
| OpenSLR SLR49 `voxceleb1_test_v2.txt` is labelled "the new version of VoxCeleb1"; it is the original 37,720-trial list | https://www.openslr.org/49/, and M3 (the file has 37,720 trials and the cleaned list is a strict subset of it) |
| The encoder's 7,205 training speakers (1,211 VoxCeleb1 and 5,994 VoxCeleb2) exclude all 40 test speakers | the model's own `label_encoder.txt`, checked in M4 and in `test_p9_voxceleb` |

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

---

## M2: SPRT baseline on LibriSpeech (22 October 2026)

```
python -m src.test_p9_sprt        19 checks
python -m src.p9_sprt             fit, tune, evaluate, sweep (about 20 min)
python -m src.p9_sprt --no-sweep  the same without the trade-off sweep (about 6 min)
```

### What SPRT is, in one paragraph

Wald's sequential probability ratio test is the textbook answer to "when have
I heard enough?". After each 1-second chunk it asks how much more likely that
chunk's score is if the speaker is genuine than if they are an impostor, takes
the log of that ratio, and adds it to a running total. If the total climbs
above an upper threshold it accepts; if it falls below a lower one it rejects;
otherwise it listens to another chunk. The two thresholds come from two
numbers you choose: alpha (the false-accept rate you are willing to allow) and
beta (the false-reject rate). If the chunk scores really were independent and
followed the assumed distributions, Wald proved the real error rates would be
at or below alpha and beta. At chunk 5 the test is cut off and decides by
whichever side of zero the total is on.

It is the right comparison for PPO because it is the classical, mathematically
grounded way of doing exactly what PPO learned to do, with only two numbers to
tune.

### How it was made fair

* **Same data as PPO.** The score distributions were fitted, and alpha and
  beta tuned, on the Phase 7 training split only: the 20 training enrolled
  speakers and 700 impostor utterances. A check in the code refuses to run if
  any held-out speaker or utterance appears in the fitting data, and a test
  confirms that it refuses.
* **Same objective as PPO.** alpha and beta were chosen from a 26 x 26 grid
  (1e-8 to 0.5, log-spaced) by the reward the hand-tuned rules were tuned on in
  Phase 7: +1 for a correct decision, -1 for a false accept, -2 for a false
  reject, -0.05 per chunk, genuine and impostor trials weighted equally.
* **Same harness.** The tuned SPRT runs through the same episode code as PPO,
  on the same 3,200 held-out trials. A test confirms the fast version used for
  tuning and the harness version give identical decisions on all 3,200 trials.

### Fitting the score distributions

| Chunk | Genuine mean | Genuine sd | Impostor mean | Impostor sd |
|---|---|---|---|---|
| 1 | 0.475 | 0.124 | 0.079 | 0.090 |
| 2 to 5 | 0.542 to 0.553 | 0.108 to 0.120 | 0.076 to 0.080 | 0.090 to 0.091 |
| all chunks pooled | 0.533 | 0.119 | 0.078 | 0.090 |

The first chunk of a genuine utterance scores lower than the rest. Why is
unknown: the obvious explanation, leading silence, was tested in Phase 4 and
rejected (chunk 1 is on average the loudest chunk).
That shift is real (ANOVA p = 6e-26 for genuine scores), so two models were
fitted: one pair of bell curves for all chunks ("pooled"), and a separate pair
per chunk position ("per chunk index").

The choice between them was made **in advance, by BIC on the training split**,
a standard rule that rewards fit but charges for extra parameters. BIC chose
the pooled model (-140,790 against -140,777; lower is better). The per-chunk
model fits chunk 1 better but needs 16 more parameters to do it, and BIC judged
that not worth it. The pooled model is the primary result. The per-chunk model
is reported beside it, and was not swapped in afterwards because it did better
on the held-out set (see below).

The genuine and impostor curves have different widths, which makes the
log-likelihood ratio a curve rather than a straight line, and in principle a
very low score could start to look genuine again. That reversal only happens
below a score of -1.38. The lowest chunk score anywhere in the data is -0.32,
so it never happens.

### Held-out result

| | Bal. acc. | FAR | FRR | Mean audio | Held-out reward |
|---|---|---|---|---|---|
| **SPRT (pooled), alpha 0.0071, beta 0.0035** | **99.35%** | 1.30% (39 / 3,000) | 0.00% (0 / 200) | 1.421 s | 0.922 |
| PPO, mean ± std of 3 seeds | 98.90 ± 0.25% | 2.20 ± 0.50% | 0.00% | 1.161 ± 0.029 s | 0.922 ± 0.004 |
| hand-tuned rule (3 constants) | 98.67% | 2.67% (80 / 3,000) | 0.00% (0 / 200) | 1.497 s | |
| SPRT (per chunk index), not chosen | 99.47% | 1.07% (32 / 3,000) | 0.00% (0 / 200) | 1.323 s | 0.927 |

SPRT decided at chunk 1, 2, 3, 4 and 5 in 2,254, 700, 142, 52 and 52 trials.
The FARs rest on 32 or more errors and pass the rule of 30; every FRR is 0 of
200 and is flagged unreliable, as in M1.

**Are the differences real, or an accident of which 10 speakers were held
out?** The table below resamples the 10 held-out speakers 1,000 times and
recomputes both systems on exactly the same resampled trials each time
(paired bootstrap, seed 1346). An interval that does not include 0 means the
difference holds up across those resamples.

| SPRT minus | Balanced accuracy | Mean audio |
|---|---|---|
| PPO seed 11 | +0.37 pp [+0.08, +0.72] | +0.233 s [+0.190, +0.282] |
| PPO seed 22 | +0.73 pp [+0.35, +1.22] | +0.291 s [+0.236, +0.352] |
| PPO seed 33 | +0.25 pp [-0.05, +0.58] | +0.257 s [+0.211, +0.309] |
| hand-tuned rule | +0.68 pp [+0.28, +1.25] | -0.075 s [-0.112, -0.037] |

### Does SPRT keep Wald's promise?

| | Nominal (chosen) | Measured, training split | Measured, held-out |
|---|---|---|---|
| FAR (alpha) | 0.71% | 0.56% (78 / 14,000) | 1.30% (39 / 3,000) |
| FRR (beta) | 0.35% | 2.50% (10 / 400) | 0.00% (0 / 200) |

Not reliably. On the training data it was tuned on, the false-reject rate is
about 7 times what Wald's formula promises; on the held-out set the
false-accept rate is about 1.8 times. The test suite shows the implementation
is not the cause: on synthetic data that meets Wald's assumptions, the
measured rates come out *below* the nominal ones, as the theory says (FAR
2.8% and FRR 3.0% for alpha = beta = 5%). The gap on real data comes from
three assumptions that do not hold:

1. **Chunks are not independent.** Within one utterance, chunk scores are
   correlated (0.36 for genuine, 0.43 for impostor). SPRT treats each chunk
   as fresh evidence, so it becomes confident too quickly and stops early on
   trials that a few more seconds would have corrected.
2. **Genuine scores are not bell-shaped.** They have a long tail of low scores
   (skew -0.94). A genuine speaker on a bad chunk looks more like an impostor
   than the bell curve expects.
3. **Truncation.** Wald's guarantee assumes the test can run as long as it
   needs. Here it is forced to decide at chunk 5, which happened in 52 trials.

So in this system alpha and beta are **tuning knobs, not guarantees**. That is
a useful finding in itself: the one method here with a theoretical error
guarantee does not deliver it on real chunk scores.

### What these numbers mean

**SPRT is a strong baseline, and the honest summary is "neither dominates".**
On the objective every method was tuned for, SPRT and PPO are tied (held-out
reward 0.922 against 0.922 ± 0.004). They reach it differently: SPRT is more
accurate (99.35% against 98.90%), mainly through fewer false accepts (1.30%
against 2.20%), and PPO is cheaper (1.16 s against 1.42 s of audio). The
paired intervals say both differences are larger than the choice of test
speakers alone would produce, except the accuracy difference against PPO
seed 33, whose interval includes 0. The audio difference is clear for all
three seeds: SPRT listens about a quarter of a second longer.

**SPRT beats the hand-tuned rule outright.** It is more accurate (+0.68 points)
and uses less audio (0.075 s less), and both intervals exclude 0. With only two
tuning numbers, it is a better classical baseline than the Phase 7 hand-tuned
rule, and it should be the comparison PPO is judged against.

**What this does to the Phase 7 claim.** Phase 7 claimed PPO matched the
hand-tuned rule's accuracy with less audio. That still stands. Against SPRT
the claim has to be narrower: PPO uses about 18% less audio than SPRT for
about 0.45 points less balanced accuracy, and on the tuning objective the two
are level. PPO does not beat a properly tuned SPRT; it sits at a different
point on the same trade-off.

**The trade-off curve.** `figures/p9_tradeoff_librispeech` sweeps SPRT over
all 676 (alpha, beta) pairs and the hand-tuned rule over its own grid, all on
the held-out set, and draws the best error achievable at each amount of audio.
SPRT's curve sits below the hand-tuned rule's across the range. These curves
are drawn on held-out data and show what each method *can* reach, not what
tuning picks; only the marked tuned points are fair comparisons.

**Why the per-chunk-index model is not the headline.** It does slightly better
on the held-out set (99.47% at 1.32 s, reward 0.927). But the rule (BIC on the
training split) was fixed before any held-out result existed, and it chose
the pooled model. Switching now because the
held-out number is better would be choosing the model on the test data, which
is exactly the overfitting the fair-tuning rules exist to prevent. It is
reported so a reader can see the choice made little difference.

**The usual caveat.** These are 10 held-out speakers on LibriSpeech, which M1
showed is close to a ceiling. The differences are a fraction of a point.
VoxCeleb1-O (M3 onwards) is a harder test and may separate the methods more
clearly.

### Outputs

| File | Contents |
|---|---|
| `tables/p9_sprt_operating_point.*` | tuned SPRT on the held-out pool, both density models |
| `tables/p9_sprt_nominal_vs_measured.*` | alpha and beta next to measured FAR and FRR |
| `tables/p9_sprt_paired_differences.*` | SPRT minus PPO (each seed) and minus the hand-tuned rule, with paired intervals |
| `tables/p9_sprt_score_shift.*` | chunk-score means and spreads by chunk position |
| `tables/p9_sprt_tuning_grid.csv` | training reward for all 676 (alpha, beta) pairs, both models |
| `tables/p9_sweep_*_heldout.csv` | held-out sweeps behind the trade-off figure |
| `tables/p9_librispeech_main_comparison.*` | PRD table 1, now with the SPRT row |
| `figures/p9_sprt_score_histograms.{png,pdf}` | chunk scores with both fitted models |
| `figures/p9_tradeoff_librispeech.{png,pdf}` | audio against error, all systems |
| `m2_run.json`, `environment_m2.json` | BIC values, fitted parameters, tuned thresholds, versions |

---

## M3: VoxCeleb1-O data check (27 October 2026)

```
python -m src.p9_voxceleb_check   14 checks, about 1 min
```

The audio and trial lists are local only, under `data/voxceleb1/` (ignored by
git). The audio was supplied by Aadil, MD5-verified against the official
checksum. The cleaned trial list was downloaded from the official VoxCeleb1
page (VGG, Oxford, `meta/veri_test2.txt`).

| Check | Result |
|---|---|
| Speakers | 40 (id10270 to id10309) |
| Wav files | 4,874, all readable |
| Format | all 16 kHz, all mono |
| Cleaned list (`veri_test2.txt`, primary) | 37,611 trials: 18,802 target, 18,809 non-target; 4,708 files referenced, 0 missing |
| Original list (`veri_test.txt`, secondary) | 37,720 trials: 18,860 target, 18,860 non-target; 4,715 files referenced, 0 missing |
| Free space on F: | 514 GB |

The cleaned list is exactly the original list with 109 trials removed (58
target, 51 non-target); it adds nothing new.

**A correction to the PRD.** The PRD says the cleaned list is also on OpenSLR
SLR49 as `voxceleb1_test_v2.txt`. It is not. That file is the *original*
37,720-trial list; its "v2" refers to the second version of the VoxCeleb1
dataset (id-style folder names instead of celebrity names), not to the
cleaning. The cleaned list is only on the official VoxCeleb1 page. The check
script accepts OpenSLR's file only as the original list.

### Utterance durations

| min | median | mean | max | total |
|---|---|---|---|---|
| 3.96 s | 6.48 s | 8.28 s | 69.04 s | 11.2 h |

Two numbers matter for what comes next:

* **1,316 of 4,874 files (27%) are shorter than 5 s.** The sequential systems
  were built for exactly five 1-second chunks. How to handle the short files
  in M5 has to be decided before M5 starts (for example, evaluating the
  sequential systems only on trials where both files are at least 5 s long,
  and reporting how many trials that leaves).
* **734 files (15%) are longer than 12 s**, the input limit of the exported
  ONNX encoder. This affects the PyTorch against ONNX comparison in M4.

Output: `results/phase9/m3_data_check.json`.

---

## M4: VoxCeleb1-O standard protocol (27 October 2026)

```
python -m src.p9_voxceleb     embed (about 2 h first run, cached after), score, report
```

### What was run

Every one of the 4,874 test files was embedded once and each of the 37,611
cleaned-list trials scored by raw cosine similarity, with no score
normalisation. Three encoder variants:

1. **PyTorch, full utterance**: the research-pipeline encoder on the whole
   file. This is the primary result.
2. **PyTorch, first 12 s**: the same encoder, every file cut to its first 12 s.
3. **ONNX fp16 (watch), first 12 s**: the exact model file shipped on the
   watch, run on the laptop with ONNX Runtime. It accepts at most 12 s of
   audio, so 734 files (15%) are cut.

Variants 2 and 3 see identical audio, so comparing them isolates the effect of
the conversion. Comparing 1 and 2 isolates the effect of the cut.

### Results (cleaned list, 95% intervals over the 40 enrolment speakers)

| Encoder | EER | minDCF (P = 0.01) | minDCF (P = 0.05) |
|---|---|---|---|
| **PyTorch, full utterance** | **0.90% [0.64, 1.18]** | 0.110 [0.072, 0.140] | 0.069 [0.049, 0.090] |
| PyTorch, first 12 s | 0.91% [0.65, 1.18] | 0.107 [0.073, 0.137] | 0.069 [0.048, 0.090] |
| ONNX fp16 (watch), first 12 s | 0.91% [0.65, 1.18] | 0.107 [0.073, 0.137] | 0.069 [0.048, 0.090] |
| Model card (published) | 0.80% | not stated | not stated |

On the original 37,720-trial list the same three give 1.04%, 1.05% and 1.05%.
At FAR = 1%, the full-utterance FRR is 0.79% (148 of 18,802 genuine trials
rejected); at FAR = 0.1% it is 5.5% (1,036). Both rest on well over 30 errors,
so unlike LibriSpeech these low-FAR figures are reliable.

### Checks

* **Sanity check passed.** The primary EER, 0.90%, is well under the PRD's 2%
  stop limit, so preprocessing matches what the encoder expects.
* **The watch model matches PyTorch.** On identical audio, the ONNX fp16 EER
  equals the PyTorch EER to three decimal places (difference +0.000
  percentage points; the stop limit was 0.2). Every one of the 4,874
  embeddings has cosine similarity above 0.99999 with its PyTorch
  counterpart, and no trial score moves by more than 0.0005. This confirms the
  deployment parity results on 4,874 files the deployment work never saw.
* **The 12 s cut costs almost nothing**: +0.016 percentage points of EER, well
  inside the interval.
* **The test speakers were not in training.** The model card says the encoder
  was "trained on Voxceleb 1+ Voxceleb2 training data". Its own label encoder
  lists the 7,205 speakers it was trained on (1,211 VoxCeleb1 development and
  5,994 VoxCeleb2 development speakers), and none of the 40 VoxCeleb1 test
  speakers (id10270 to id10309) is among them.

### Our 0.90% against the model card's 0.80%

The model card says: "The model performance on Voxceleb1-test set(Cleaned) is:
Release 05-03-21, EER(%) 0.80", with verification "performed using cosine
distance between speaker embeddings". It does not say whether scores were
normalised.

SpeechBrain's own evaluation recipe for this model
(`recipes/VoxCeleb/SpeakerRec/hparams/verification_ecapa.yaml`, develop
branch) uses the same cleaned list and has `score_norm: s-norm` switched on,
with a cohort of 20,000 training utterances. Score normalisation typically
lowers EER a little. So the most likely explanation for the 0.1-point gap is
that the published figure used s-norm and ours, by design, does not. This
could not be confirmed here: s-norm needs the VoxCeleb development audio for
its cohort, which is not on this machine. The gap is in any case inside our
interval (0.64% to 1.18%), so the two figures are statistically consistent.

### What these numbers mean

**The encoder performs on VoxCeleb as published.** Below 1% EER means that, at
the threshold where both errors are equal, fewer than 1 in 100 genuine
attempts is rejected and fewer than 1 in 100 impostor attempts accepted, on
full-length utterances (median 6.5 s).

**This is the encoder's home ground, and LibriSpeech is not.** The encoder was
trained on VoxCeleb (celebrity interviews from YouTube). LibriSpeech
(audiobook readings) is a different domain. So this result is the in-domain
check; every LibriSpeech result in this project is, for the encoder,
cross-domain. That LibriSpeech nonetheless looks easier (M1) says more about
LibriSpeech's clean read speech, and the small held-out set, than about the
encoder.

**The model on the watch is as accurate as the research model.** The fp16
conversion changed nothing measurable on 37,611 trials. Any accuracy
difference later seen on the watch would come from the microphone or the
recording conditions, not from the conversion.

### Outputs

| File | Contents |
|---|---|
| `tables/p9_voxceleb_standard.*` | PRD table 2: all three encoders on both lists, intervals, model card row |
| `figures/p9_det_voxceleb.{png,pdf}` | DET curves, the three encoders |
| `m4_run.json` | model card quotes and source, training-speaker check, parity details |
| `environment_m4.json` | package versions and hardware |

Embeddings are cached in `data/embeddings/p9_vox_*.npz` (not committed) for M5.

---

## M5: VoxCeleb1-O duration and zero-shot sequential evaluation (28 October 2026)

```
python -m src.p9_voxceleb_short   short-segment embeddings (about 3 h, cached, resumable)
python -m src.p9_voxceleb_m5      duration table, sequential test, figures (about 7 min)
```

### Protocol, and how it differs from LibriSpeech

* **Enrolment.** VoxCeleb1-O enrols with **one utterance per trial**, used in
  full (median 6.5 s; the ONNX encoder sees its first 12 s). The LibriSpeech
  pipeline enrolled each speaker with a **template, the mean of 10 five-second
  embeddings**. A template averages out one bad recording; a single utterance
  does not. This alone makes VoxCeleb harder, and it is one reason the two
  sets of numbers cannot be compared directly.
* **Test side.** The first k seconds, k = 1 to 5, cut with the pipeline's
  chunking code. A trial whose test file is shorter than k seconds is left out
  at that k, the rule the pipeline already uses: 592 trials at k = 4 and
  10,075 at k = 5 (none at k = 1 to 3). Because the trial set changes, every k
  is also reported on one common set: the 27,536 trials whose test file is at
  least 5 s long.

### Duration: EER against test length (cleaned list, 95% intervals)

| Test audio | PyTorch, one embedding | ONNX fp16 (watch) | PyTorch, mean of k chunk scores* |
|---|---|---|---|
| 1 s | 7.71% [7.01, 8.51] | 7.77% | 7.77% |
| 2 s | 2.48% [2.01, 2.93] | 2.49% | 3.50% |
| 3 s | 1.54% [1.18, 1.89] | 1.56% | 2.20% |
| 4 s | 1.15% [0.85, 1.43] | 1.16% | 1.70% |
| 5 s | 1.01% [0.71, 1.32] | 1.00% | 1.48% |
| full utterance | 0.90% [0.64, 1.18] | 0.91% | |

\* On the common set of trials with a test file of at least 5 s. On that set
the one-embedding column is within 0.06 points of the figures above at every
k, so the changing trial set does not distort the curve.

minDCF follows the same shape (P = 0.01: 0.53 at 1 s, 0.18 at 3 s, 0.11 for
the full utterance). Every figure rests on hundreds of errors or more, so all
are reliable.

**What this means.** On VoxCeleb, cutting the test side to 1 second makes
errors 8.6 times more frequent than with the full utterance. Most of the loss
is recovered by 3 seconds (1.5%), and beyond 4 seconds there is little left
to gain. The watch's fp16 encoder tracks PyTorch at every length (largest gap
0.06 points). Adding up 1-second chunk scores is clearly worse than one
embedding of the same audio (2.20% against 1.54% at 3 s), confirming on
in-domain data the gap M1 found on LibriSpeech: every sequential method here
works from chunk scores and pays that price.

### Zero-shot sequential test

27,536 trials (13,796 target, 13,740 impostor), each streaming five PyTorch
chunk scores into every method through the Phase 7 harness. **Every parameter
frozen exactly as trained or tuned on LibriSpeech.**

| Method | Bal. acc. | FAR | FRR | Mean audio |
|---|---|---|---|---|
| PPO, mean ± std of 3 seeds | 86.14 ± 0.62% | 0.09% | 27.6% | 1.244 ± 0.049 s |
| hand-tuned rule (3 constants) | 89.99% | 0.10% (14) | 19.9% (2,749) | 1.615 s |
| per-chunk rule (10 constants) | 91.44% | 0.09% (13) | 17.0% (2,350) | 1.562 s |
| SPRT (pooled) | 87.85% | 0.04% (6) | 24.3% (3,347) | 1.607 s |
| fixed threshold, 1 chunk | 88.65% | 0.90% (124) | 21.8% (3,006) | 1 s |
| fixed threshold, 3 chunks | 87.93% | 0.04% (6) | 24.1% (3,324) | 3 s |
| fixed threshold, 5 chunks | 93.48% | 0.10% (14) | 12.9% (1,784) | 5 s |

Most FARs here rest on fewer than 30 false accepts and are flagged unreliable;
every FRR rests on thousands of errors and is solid. This is the reverse of
LibriSpeech.

Paired differences, same trials, 95% intervals over the 40 enrolment speakers:

| Comparison | Balanced accuracy | Mean audio |
|---|---|---|
| PPO (each seed) minus hand-tuned rule | -3.4 to -4.5 pp, every interval below 0 | -0.34 to -0.43 s, every interval below 0 |
| SPRT minus PPO (each seed) | +1.2 to +2.4 pp, every interval above 0 | +0.33 to +0.42 s |
| SPRT minus hand-tuned rule | -2.1 pp [-2.9, -1.5] | -0.01 s [-0.03, +0.01] |

### Why every method does worse: the scores moved

| Per-chunk cosine scores | Genuine mean (sd) | Impostor mean (sd) | Separation d' |
|---|---|---|---|
| LibriSpeech training split | 0.533 (0.119) | 0.078 (0.090) | 4.32 |
| LibriSpeech held-out pool | 0.545 (0.098) | 0.091 (0.094) | 4.74 |
| **VoxCeleb1-O** | **0.357 (0.131)** | **0.012 (0.083)** | **3.15** |

Two things changed at once. Genuine scores dropped by about 0.18 (one
enrolment utterance instead of a template, and harder, more varied audio), and
the two groups moved closer together (d' 3.15 against 4.3). The thresholds
learned on LibriSpeech now sit too high. For example, the hand-tuned rule
rejects at chunk 1 if the score is at or below 0.168. On LibriSpeech that
happens to 2% of genuine chunk-1 scores in the training split and to none
in the held-out pool; on VoxCeleb it happens to 12.9%, about one in eight. So every frozen method rejects
far too many genuine speakers (FRR 13 to 29%) and almost never accepts an
impostor (FAR at or below 0.1% for every adaptive method). It is a calibration
failure common to all methods, not a failure of any one of them, and it is the
result the PRD asked to check for.

### What these numbers mean

**Did the 22% audio saving carry over? Half of it.** PPO again uses about a
quarter less audio than the hand-tuned rule (1.24 s against 1.62 s, 23% less,
and all three seeds' intervals exclude 0). But on LibriSpeech it did so at
matched accuracy; on VoxCeleb it is 3.4 to 4.5 points *less* accurate, and the
intervals exclude 0. So the claim "same accuracy, less audio" does not
transfer zero-shot. PPO learned to stop very early (it decides at chunk 1 in
80 to 85% of trials and never waits for chunk 5), which suited LibriSpeech's
well-separated scores and costs it on VoxCeleb, where a genuine speaker's
first chunk is often ambiguous.

**Ranking under transfer.** The per-chunk rule transfers best (91.4% at
1.56 s), then the hand-tuned rule (90.0%), SPRT (87.9%) and PPO (86.1%).
The methods with the most freedom to fit LibriSpeech (PPO's network, SPRT's
fitted densities) lose most when the scores move. A fixed 5-chunk rule is the
most accurate of all (93.5%) because averaging five scores dilutes the
miscalibration, but it always uses 5 s.

**The trade-off figure shows the loss is calibration, not the idea of
stopping early.** `figures/p9_tradeoff_voxceleb` sweeps the hand-tuned rule
over thresholds spread across VoxCeleb's own score range. With thresholds
placed for VoxCeleb, it could reach 3.7% balanced error using at most 1.5 s,
against 10% with its frozen LibriSpeech thresholds. That curve is drawn on the test
data itself, so it is an upper bound on what recalibration could achieve, not
a result. The SPRT curve cannot reach as far because its grid moves only
alpha and beta, not the frozen densities.

**Implication.** A fair zero-shot comparison was the PRD's requirement and is
what is reported here. The results show a clear score shift, which is exactly
the condition the PRD set for the optional recalibrated transfer (M7): one
score normalisation fitted on half of the VoxCeleb speakers and applied to
every method alike, evaluated on the other half. That needs Aadil's approval.

### Outputs

| File | Contents |
|---|---|
| `tables/p9_voxceleb_duration.*` | PRD table 3: EER, minDCF and intervals for 1-5 s and full, both encoders, both trial sets, chunk averages |
| `tables/p9_voxceleb_sequential.*` | PRD table 4: every frozen method, with stopping distributions and reward |
| `tables/p9_voxceleb_paired_differences.*` | PPO against the hand-tuned rule, SPRT against both |
| `tables/p9_score_shift_librispeech_voxceleb.*` | per-chunk score statistics on both corpora |
| `tables/p9_sweep_*_voxceleb.csv` | sweeps behind the trade-off figure |
| `figures/p9_eer_vs_duration_voxceleb.{png,pdf}` | PRD figure 5 |
| `figures/p9_tradeoff_voxceleb.{png,pdf}` | PRD figure 2 |
| `figures/p9_stopping_chunks.{png,pdf}` | PRD figure 7, both corpora |
| `m5_run.json`, `environment_m5.json` | trial counts, frozen parameters, versions |

---

## M7 (optional, approved): recalibrated transfer (28 October 2026)

```
python -m src.p9_voxceleb_m7      about 3 min, uses the M4/M5 caches
```

**This is not the official VoxCeleb1-O protocol.** It asks one question: if
the VoxCeleb scores are put back on the scale the methods were tuned for, does
PPO's LibriSpeech advantage return?

### How it was kept fair

* The 40 test speakers were split once into a calibration half and an
  evaluation half of 20 each (seed 1347). A trial counts for a half only if
  both its speakers are in it, so no speaker appears in both. That leaves
  10,901 calibration trials and 9,580 evaluation trials (6,479 target); 7,055
  trials that mix the halves are dropped. Only trials with a test file of at
  least 5 s are used, as in M5.
* One affine score map, s' = a * s + b, is fitted on the calibration half and
  applied to the chunk scores fed to **every** method. No method is changed or
  retuned: PPO, the two rules, fixed k and SPRT all keep their LibriSpeech
  parameters. Every number below is from the evaluation half only.
* Two maps were fixed in advance:
  * **primary, impostor statistics** (the PRD's suggestion): shift and scale so
    VoxCeleb impostor scores have the LibriSpeech training impostors' mean and
    spread. s' = 1.091 s + 0.065. It needs only impostor recordings, which a
    real deployment could collect without knowing who the user is.
  * **secondary, both class means**: map the VoxCeleb impostor and genuine
    means onto LibriSpeech's. s' = 1.348 s + 0.062. It needs labelled genuine
    trials, so it is less realistic. 68 of 47,900 mapped chunk scores went
    above 1 and were clipped to 1, the top of the cosine range.
* An affine map does not change any EER. It only moves where the frozen
  thresholds fall relative to the scores.

After the primary map the evaluation half's genuine chunk scores average 0.46
(LibriSpeech 0.53) and impostors 0.074 (LibriSpeech 0.078): the impostor side
now matches, the genuine side is still a little low because the two groups
are closer together on VoxCeleb. The secondary map brings the genuine mean to
0.56.

### Results (evaluation half, 9,580 trials)

| Method | Uncalibrated | Recalibrated, primary | Recalibrated, secondary |
|---|---|---|---|
| PPO, mean of 3 seeds | 87.1% at 1.30 s | 95.0% at 1.20 s | 96.0% at 1.14 s |
| hand-tuned rule | 90.6% at 1.75 s | 96.5% at 1.44 s | 96.7% at 1.31 s |
| per-chunk rule | 91.8% at 1.68 s | 97.4% at 1.44 s | 97.3% at 1.32 s |
| SPRT (pooled) | 88.9% at 1.75 s | 96.5% at 1.49 s | 97.4% at 1.33 s |
| fixed 3 chunks | 88.8% | 96.9% | 98.2% |
| fixed 5 chunks | 93.9% | 98.6% | 98.6% |

(balanced accuracy at mean audio used)

Paired differences on the evaluation half, 95% intervals over its 20
speakers:

| Comparison | Uncalibrated | Primary map | Secondary map |
|---|---|---|---|
| PPO minus hand-tuned, accuracy | -3.0 to -4.1 pp | -1.4 to -1.7 pp | -0.4 to -0.8 pp |
| PPO minus hand-tuned, audio | -0.41 to -0.52 s | -0.22 to -0.29 s | -0.15 to -0.20 s |
| SPRT minus PPO, accuracy | +1.2 to +2.4 pp | +1.4 to +1.7 pp | +1.1 to +1.5 pp |

(range across the three PPO seeds; every interval excludes 0)

### What these numbers mean

**Recalibration fixes most of the damage, for every method.** One two-number
map, fitted on other speakers, lifts balanced accuracy by 5 to 8 points
across the board, mostly by cutting false rejects (PPO's FRR falls from
25.6% to 9.3% with the primary map). The M5 collapse was mostly a scale
problem, not a sign that the policies learned nothing useful.

**PPO's gap to the hand-tuned rule shrinks but does not close.** It goes from
about 3.5 points behind to about 1.5 (primary map) and about 0.7 (secondary
map), and every interval still excludes 0. PPO keeps a real audio saving: 17%
less than the hand-tuned rule with the primary map (1.20 s against 1.44 s)
and 13% with the secondary (1.14 s against 1.31 s). So on VoxCeleb, even
recalibrated, PPO trades a little accuracy for less audio. It does not match
the hand-tuned rule's accuracy as it did on LibriSpeech.

**SPRT stays ahead of PPO on accuracy** by 1.1 to 1.7 points under either map,
using 0.17 to 0.33 s more audio: the same trade-off as on LibriSpeech.

**The per-chunk rule is the most robust adaptive method** in every condition.
And with enough audio, a fixed rule does best (98.6% at 5 s), but at four
times PPO's audio.

**Limits of this test.** The evaluation half has 20 speakers, so the
intervals are wider than in M5. The map is fitted on VoxCeleb speakers, which
a deployed system would not have; the primary map's impostor-only
requirement is the realistic version. PPO was not retrained, by design.

---

## M8: experiments suggested by the literature review (5 November 2026)

```
python -m src.p9_review_experiments     about 7 min, cached scores only
```

The literature review (`Adaptive-Length Voice Authentication on Smartwatches`)
predicts the question reviewers will ask most: why a learned policy, when a
simple confidence rule or SPRT might do as well? It asks for three things,
all run here without retraining anything. Every rule is tuned on the
LibriSpeech training split only; PPO is loaded from disk. Each is evaluated on
three trial sets: the LibriSpeech held-out pool, VoxCeleb1-O zero-shot (M5),
and VoxCeleb1-O recalibrated (M7 evaluation half).

### 1. A confidence-interval stopping rule (after Vogt and Sridharan, 2009)

After k chunks with running mean m, the rule accepts if m - z·σ/√k ≥ t,
rejects if m + z·σ/√k ≤ t, and otherwise listens on; at chunk 5 it accepts
if m ≥ t. σ = 0.084 is the within-utterance spread of chunk scores, measured
once on the training split. (The spread observed within the attempt cannot be
used: after one chunk it is 0, and the rule would always stop.) The band
narrows as 1/√k, the way a confidence interval does. Two tuned numbers:
t = 0.257, z = 1.20, chosen from a 26 x 26 grid by the same reward as every
other method. A test checks the fast version against the shared harness.

| Trial set | Confidence rule | PPO, mean of 3 seeds | Hand-tuned rule |
|---|---|---|---|
| LibriSpeech held-out | 98.95% at 1.44 s | 98.90% at 1.16 s | 98.67% at 1.50 s |
| VoxCeleb1-O zero-shot | 89.80% at 1.56 s | 86.14% at 1.24 s | 89.99% at 1.62 s |
| VoxCeleb1-O recalibrated | 96.71% at 1.42 s | 94.95% at 1.20 s | 96.52% at 1.44 s |

On LibriSpeech the confidence rule matches PPO's accuracy (paired differences
-0.15 to +0.33 points; two of three intervals include 0) and uses 0.25 to
0.31 s more audio. On VoxCeleb it is 3.2 to 4.4 points more accurate than PPO
zero-shot and 1.6 to 1.9 points after recalibration, again with more audio.
Its behaviour is close to the hand-tuned rule's in every setting.

### 2. Matched audio

Each rule family was re-tuned on the training split to use **no more audio
than PPO uses on the training split** (1.126 s, the mean of the three seeds),
choosing the most accurate configuration within that budget.

**LibriSpeech held-out pool** (paired differences against each PPO seed):

| Rule, matched to PPO's audio | Bal. acc. | Mean audio | Minus PPO, accuracy |
|---|---|---|---|
| PPO, mean of 3 seeds | 98.90% | 1.161 s | — |
| hand-tuned rule | 98.17% | 1.159 s | -0.45 to -0.93 pp, every interval below 0 |
| SPRT | 99.22% | 1.162 s | +0.12 to +0.60 pp, every interval includes 0 |
| confidence-interval rule | 99.42% | 1.172 s | +0.32 to +0.80 pp, one interval of three above 0 |

The matched rules each make 1 false reject out of 200 (PPO makes none).
The matched SPRT and confidence rule make fewer false accepts than PPO
(1.07% and 0.67% against 2.20%); the matched hand-tuned rule makes more
(3.17%).

**VoxCeleb1-O.** A budget fixed on LibriSpeech does not transfer as a
budget: zero-shot, the matched SPRT and confidence rule use 0.12 to 0.31 s
*more* audio than PPO and are 1.2 to 4.1 points *less* accurate; the matched
hand-tuned rule uses about the same audio as PPO and is 0.9 to 2.0 points
more accurate. After recalibration the matched hand-tuned rule ties PPO
(every interval includes 0), and the matched SPRT and confidence rule are
0.5 to 1.4 points less accurate with more audio.

### 3. Decision time by class

`tables/p9_review_decision_time.csv` gives the mean, median, 95th percentile
and maximum seconds for genuine and impostor attempts separately. The median
is 1 s for almost every method everywhere. The tails differ:

| 95th-percentile audio | LibriSpeech genuine | LibriSpeech impostor | VoxCeleb genuine | VoxCeleb impostor |
|---|---|---|---|---|
| PPO (seeds 11 / 22 / 33) | 2 / 1 / 2 s | 2 s | 3 s | 1 s |
| hand-tuned rule | 2 s | 5 s | 5 s | 1 s |
| per-chunk rule | 2 s | 4 s | 4 s | 2 s |
| SPRT | 2 s | 3 s | 5 s | 2 s |
| confidence-interval rule | 2 s | 4 s | 5 s | 1 s |

PPO never listens to the fifth chunk on LibriSpeech or VoxCeleb (M5), so its
longest attempt is 4 s and 95% of attempts end within 3 s. The rules'
95th percentiles reach 4 s (per-chunk rule) or the full 5 s (hand-tuned,
SPRT, confidence rule) for at least one class of attempt. On VoxCeleb all methods
spend their extra time on genuine speakers (whose scores dropped) and decide
impostors at once.

### What these numbers mean

**The reviewers' question has a clear answer, and it narrows the claim
again.** At the same audio, on LibriSpeech, PPO beats the three-constant
hand-tuned rule (by 0.5 to 0.9 points, every interval excluding 0), but a
classical rule with a principled stopping band, SPRT or the confidence
interval rule, re-tuned to the same budget, is at least as accurate as PPO
(0.1 to 0.8 points higher, not significant in most comparisons). So PPO's
LibriSpeech saving over the hand-tuned rule is real, but it is a saving any
well-shaped sequential rule can also achieve once it is tuned to that
budget. The learned policy does not find something a two-parameter classical
rule cannot.

**Where PPO is genuinely different is the tail.** It almost never makes a
user wait: 95% of its decisions take at most 2 s on LibriSpeech and 3 s on
VoxCeleb, and none takes 5 s. The classical rules all send some attempts to
the full 5 s, and three of the four send at least 5% of one class there. For a wearable, where a long wait is what a user notices, that is
a usable property, though it comes from the reward and training, not from
anything a rule could not be tuned to do.

**Transfer favours simple rules.** Budgets and thresholds chosen on
LibriSpeech move unpredictably on VoxCeleb; the simplest rule (hand-tuned)
transferred best, consistent with M5.

**The claim, as it should now be stated.** A learned stopping policy over a
frozen encoder achieves the audio savings that sequential decision rules
offer, with a shorter worst case; tuned classical sequential rules (SPRT, a
confidence-interval rule) match its accuracy at the same audio
in-distribution. The contribution is the evaluation (standard metrics,
matched-audio comparison, corpus shift, on-watch deployment), not a learned
policy that outperforms classical sequential testing.

### Outputs

| File | Contents |
|---|---|
| `tables/p9_review_operating_points.*` | every method on the three trial sets: accuracy, FAR, FRR with counts and reliability, mean audio, reward |
| `tables/p9_review_paired_differences.*` | confidence rule and the three matched rules, each minus each PPO seed, 95% paired intervals |
| `tables/p9_review_decision_time.*` | mean, median, 95th percentile and maximum audio, genuine and impostor separately |
| `tables/p9_review_training_grid.csv` | all 1,702 rule configurations on the training split (reward, accuracy, audio) |
| `m8_run.json` | σ, tuned parameters, PPO's training audio, the budget, matched selections |

---

## M9: classical rules capped at three chunks (5 November 2026)

```
python -m src.p9_capped_rules     about 3 min, cached scores only
```

M8 left PPO one distinctive property: a short worst case. It never used the
fifth chunk, while every classical rule sent some attempts to 5 s. The draft's
discussion suggested a classical rule could get the same property by being
capped at three chunks. This tests that.

**Set-up.** The hand-tuned rule, SPRT and the confidence-interval rule are each
capped at 3 chunks: if a rule has not decided by chunk 3, it must decide
there by its own final rule (hand-tuned: a 3-chunk threshold, 0.277, tuned on
the training split the way Phase 7 tuned its 5-chunk threshold; SPRT: the sign
of the summed log-likelihood ratio; confidence rule: running mean against its
threshold). The cap lives inside each rule; the environment is unchanged. Each
capped rule is tuned on the LibriSpeech training split twice, as in M8: by the
reward, and as the most accurate configuration within PPO's training audio
(1.126 s). Nothing is retrained. Tests confirm the fast versions match the
harness and that no capped rule ever passes chunk 3.

### Worst-case wait

| Longest attempt | LibriSpeech | VoxCeleb zero-shot | VoxCeleb recalibrated |
|---|---|---|---|
| PPO (seeds 11 / 22 / 33) | 4 / 3 / 4 s | 4 / 3 / 4 s | 4 / 3 / 4 s |
| every capped rule | 3 s | 3 s | 3 s |

The capped rules now wait no longer than PPO; two of the three PPO seeds wait
longer than any of them.

### LibriSpeech held-out pool, matched to PPO's audio

| Capped at 3, matched to PPO's audio | Bal. acc. | Mean audio | Minus PPO (3 seeds), accuracy |
|---|---|---|---|
| PPO, mean of 3 seeds | 98.90% | 1.161 s | — |
| hand-tuned rule | 99.00% | 1.173 s | -0.10 to +0.38 pp, all intervals include 0 |
| SPRT | 99.05% | 1.159 s | -0.05 to +0.43 pp, 1 of 3 intervals above 0 |
| confidence-interval rule | 99.63% | 1.171 s | +0.53 to +1.02 pp, 2 of 3 intervals above 0 |

Reward-tuned versions use more audio (1.33 to 1.57 s) at 98.57 to 99.12%.

### VoxCeleb1-O

* **Reward-tuned capped rules** are more accurate than PPO, zero-shot (87.21 to
  89.20% against 86.14%; +0.6 to +3.8 points, every interval above 0) and
  recalibrated (96.06 to 96.46% against 94.95%; +0.9 to +1.7 points), using
  0.11 to 0.28 s more audio.
* **The capped SPRT matched to PPO's audio** behaves almost exactly like PPO:
  zero-shot 85.74% at 1.262 s against PPO's 86.14% at 1.244 s (differences
  -0.88 to +0.30 points, mixed by seed); recalibrated 94.85% at 1.212 s
  against 94.95% at 1.197 s (-0.30 to +0.05 points, two of three intervals
  include 0).
* **The capped confidence rule matched to PPO's audio** breaks under the
  shift (75.40% zero-shot, 90.46% recalibrated): to fit the audio budget on
  LibriSpeech it chose a high threshold (0.345) and a wide band, and on
  VoxCeleb's lower genuine scores that rejects about half of all genuine
  attempts zero-shot. The matched capped hand-tuned rule is 0.5 to 1.9 points
  below PPO under transfer.

### What these numbers mean

**PPO's last distinctive property is reproduced by a classical rule.** Capped
at three chunks, every classical rule waits no longer than PPO (3 s against
PPO's 3-4 s), and at PPO's audio budget on LibriSpeech each is at least as
accurate (99.00 to 99.63% against 98.90%). A capped SPRT matched to PPO's
audio is close to PPO in every setting tested, including under the corpus
shift. So in this system the learned policy does not buy anything a
two-parameter classical sequential rule cannot match: not the audio saving
(M8), not accuracy at that saving (M8), and not the short worst-case wait
(M9).

**What remains true about PPO.** It learned, without being told, the stopping
structure the classical rules encode by hand (Phase 7: the narrowing band), and it
reaches classical performance from reward alone. That is a reasonable result
for the method, but it is not an advantage over the classical baselines.

**Caution on the budget-matched rules under shift.** Configurations chosen to
squeeze into a LibriSpeech audio budget can be fragile when the score scale
moves (the capped confidence rule loses half its genuine users zero-shot).
The reward-tuned versions are the robust ones; budget matching is a fair
in-distribution comparison, not a deployment recipe.

**The claim, final form.** On LibriSpeech, a small PPO stopping policy over a
frozen encoder matches a tuned threshold rule's accuracy with 22% less audio.
Classical sequential rules (SPRT, a confidence-interval rule, even the
threshold rule itself) tuned to the same audio budget and capped at three
chunks match its accuracy and its worst-case wait, so every benefit observed
comes from sequential stopping, not from learning. Across a corpus shift,
calibration, not the stopping rule, decides accuracy.

### Outputs

| File | Contents |
|---|---|
| `tables/p9_capped_operating_points.*` | PPO and the six capped rules on the three trial sets |
| `tables/p9_capped_paired_differences.*` | each capped rule minus each PPO seed, 95% paired intervals |
| `tables/p9_capped_decision_time.*` | mean, median, 95th percentile and maximum audio, by class |
| `tables/p9_capped_training_grid.csv` | every capped configuration on the training split |
| `m9_run.json` | the 3-chunk threshold, σ, budget and chosen parameters |
