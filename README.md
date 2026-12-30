# Variable-Length Speaker Verification on Wearables

Code and results for the paper **"Variable-Length Speaker Verification on
Wearables: Reinforcement Learning and Sequential Stopping Baselines"**,
A. Shah and F. Ahamed, Western Sydney University, accepted at IEEE ICCA 2026.

A frozen speaker encoder scores each second of speech, and a stopping policy
decides when it has heard enough: a learned PPO policy, compared with
two-threshold, SPRT and confidence-interval stopping rules tuned on the same
reward. Developed during an INFO3017 research placement.

If you use this code, please cite the paper (see [Citation](#citation)).

## The idea in three sentences

A frozen speaker encoder turns each second of audio into an embedding, and
cosine similarity against an enrolled template gives a score. A small policy
looks at that score after each second and decides whether to accept, reject, or
listen for another second. Listening longer is more accurate but costs battery,
so the research question is whether a learned policy can match full-length
accuracy while using less audio.

```
  audio ---> [ frozen ECAPA encoder ] ---> embedding (192 numbers)
              20,767,552 parameters              |
                   0 trainable                   v
                                       cosine similarity against
                                        the enrolled template
                                                 |
                                                 v
                          [ policy ]  accept / reject / listen longer
                           9,220 parameters (PPO), or 3 hand-set constants
```

## Status

All eight phases complete, plus Phase 9 (standard metrics, an SPRT baseline
and a VoxCeleb1-O evaluation; see [Phase 9](#phase-9-standard-metrics-sprt-and-voxceleb1-o))
and Phase 10 (the robustness checks requested in peer review; see
[Phase 10](#phase-10-robustness-checks-requested-in-review)).

1. Environment and encoder smoke test: the frozen ECAPA encoder loads, embeds,
   and reports 0 trainable parameters.
2. Personal recording path: built, then deliberately dropped. Enrolment moved to
   LibriSpeech to remove the recording-condition confound. The script is kept,
   unused.
3. Impostor pool: 50 speaker-disjoint impostors, 20 utterances each, drawn from
   LibriSpeech.
4. Baseline verifier: speaker-disjoint splits over 30 enrolled speakers, then
   FAR, FRR, EER and FRR-at-fixed-FAR at 1 s and 5 s. This is the priority
   deliverable.
5. Chunk-level score tables: EER as a function of how many 1-second chunks have
   been consumed.
6. Gymnasium verification environment, with every reward path hand-checked by a
   36-case test.
7. PPO training over three seeds, evaluation on a held-out pool of unseen
   speakers, and analysis of the learned decision boundaries. Phase 7c then
   added a per-chunk hand-tuned baseline to remove a feature-count confound.
8. Parameter, memory and compute accounting against the 1M parameter budget.
9. Standard reporting metrics (EER, minDCF, DET, bootstrap intervals), a Wald
   SPRT baseline, and evaluation on VoxCeleb1-O: the standard protocol, a
   duration curve, a zero-shot transfer of every policy, and a recalibrated
   transfer. Full write-up in `docs/RESULTS_PHASE9.md`.
10. Robustness checks requested in peer review: a 50-speaker held-out pool, ten
   PPO seeds, two reward weightings that make false accepts costlier, a
   minimum-evidence (anti-replay) constraint, and a label-free VoxCeleb
   recalibration. Summaries in `results/phase10/`.

## Headline results

Three PPO seeds were evaluated on 3,200 held-out episodes each, drawn from 10
speakers no policy has ever seen. The learned policy reaches the same accuracy
as the hand-tuned rule while asking for noticeably less audio.

![PPO decision boundaries, by chunks heard](results/figures/p7_decision_boundaries.png)

| Policy | Balanced accuracy | FAR | FRR | Mean chunks |
|---|---|---|---|---|
| always reject | 50.00% | 0.00% | 100.00% | 1.000 |
| fixed threshold, first chunk only | 94.55% | 10.40% | 0.50% | 1.000 |
| fixed threshold, all 5 chunks | 98.68% | 2.63% | 0.00% | 5.000 |
| fixed threshold, best k=2 | 97.63% | 4.73% | 0.00% | 2.000 |
| hysteresis, hand-tuned, 3 constants | 98.67% | 2.67% | 0.00% | 1.497 |
| per-chunk, hand-tuned, 10 constants | 98.58% | 2.83% | 0.00% | 1.553 |
| PPO, mean of 3 seeds | 98.90 +/- 0.25% | 2.20% | 0.00% | 1.161 +/- 0.029 |

Source: `results/tables/demo_policy_comparison.csv` and
`results/tables/p7_ppo_eval.csv`.

The honest claim is matched accuracy at 22% less audio, not better accuracy.

- The audio saving is real. 1.161 chunks against 1.497 is a gap of 0.34 against
  a seed spread of 0.029, about twelve standard deviations. Across all 9,600
  runs, 3,200 episodes times 3 seeds, PPO never once listened longer than
  either hand-tuned baseline on any individual episode. That is strict
  dominance on audio cost, not an average hiding a trade.
- The accuracy difference is not real. 98.90% against 98.67% is 0.23 points
  against a seed spread of 0.252, which is inside one standard deviation, and
  seed 22 scored 98.62%, below the hand-tuned rule. Treat the accuracy as
  matched.

Against always listening for the full five seconds, PPO uses 77% less audio at
the same balanced accuracy.

## The finding

The mechanism behind the saving is a decision band that narrows as evidence
accumulates. All three seeds independently converged on a monotone two-threshold
rule, reject below, accept above, request more audio in between, which is
exactly the structure the hysteresis baseline encodes by hand and which PPO was
never given. The difference is that PPO shrinks the undecided band as the chunk
index rises and closes it entirely by chunk three or four, so it stops paying
for audio once it already has some, while a three-constant rule cannot vary with
chunk index at all.

| Request-band width | k=1 | k=2 | k=3 | k=4 |
|---|---|---|---|---|
| PPO seed 11 | 0.153 | 0.103 | 0.040 | 0.000 |
| per-chunk, 10 constants | 0.220 | 0.175 | 0.090 | 0.045 |
| hysteresis, 3 constants | 0.175 | 0.175 | 0.175 | 0.175 |

Source: `results/tables/p7_request_band_widths.csv`. The figure above shows the
same thing as bands, one panel per chunk index.

Phase 7c tested whether this was merely a feature-count advantage, since PPO can
see the chunk index and a three-constant rule cannot. A hand-tuned rule was
given the same information, 10 constants with one threshold pair per chunk,
fitted by exhaustive grid search on the training data at the same resolution. It
did not close the gap: 1.553 chunks against PPO's 1.161. The narrowing shape is
reachable by hand; choosing it well is not.

## Phase 9: standard metrics, SPRT and VoxCeleb1-O

Phase 9 puts the project next to the speaker-verification literature and tests
the Phase 7 claim against a stronger baseline and a harder corpus. Nothing from
Phases 1-8 was changed or retrained. Full plain-language write-up, limitations
and external sources: `docs/RESULTS_PHASE9.md`; every table and figure:
`results/phase9/`.

**A stronger classical baseline.** Wald's sequential probability ratio test,
fitted and tuned on the same LibriSpeech training split as every other method,
reaches 99.35% balanced accuracy at 1.42 s on the held-out pool, against PPO's
98.90% at 1.16 s. On the reward both were tuned for they tie (0.922 each).
SPRT beats the hand-tuned rule on both accuracy and audio. So the Phase 7
claim narrows: PPO uses about 18% less audio than SPRT for about 0.45 points
less accuracy; it sits at a different point on the same trade-off.

**VoxCeleb1-O, the encoder's home ground** (cleaned list, 37,611 trials, raw
cosine):

| | EER | minDCF (0.01) |
|---|---|---|
| PyTorch encoder, full utterance | 0.90% [0.64, 1.18] | 0.110 |
| ONNX fp16 encoder shipped on the watch | 0.91% | 0.107 |
| model card, published | 0.80% | not stated |
| PyTorch, first 1 s / 2 s / 3 s of the test side | 7.71% / 2.48% / 1.54% | |

The watch model equals PyTorch to three decimals on identical audio.

**Zero-shot transfer fails for every method, and recalibration mostly fixes
it.** With every parameter frozen from LibriSpeech, all methods over-reject on
VoxCeleb because genuine scores sit about 0.18 lower (balanced accuracy 86%
for PPO, 90% for the hand-tuned rule). PPO keeps its audio saving (23% less
than the hand-tuned rule) but not its accuracy. One affine score map, fitted
on a speaker-disjoint half of VoxCeleb from impostor scores alone and applied
to every method, lifts all of them by 5 to 8 points; PPO then trails the
hand-tuned rule by about 1.5 points while using 17% less audio. On VoxCeleb,
PPO's advantage is less audio, not matched accuracy.

**At matched audio, classical sequential rules do as well as PPO.** Re-tuned
on the training split to use no more audio than PPO, a truncated SPRT and a
confidence-interval stopping rule (after Vogt and Sridharan, 2009) reach
99.22% and 99.42% balanced accuracy on the LibriSpeech held-out pool at
1.16-1.17 s, against PPO's 98.90% at 1.16 s; the hand-tuned rule re-tuned the
same way falls to 98.17%. So PPO's saving over the hand-tuned rule is real,
but it is the saving that sequential stopping gives, not something only
learning finds. PPO's one remaining difference was its short worst-case wait
(never the fifth second), but capped at three chunks the classical rules wait
no longer (3 s against PPO's 3-4 s) and stay at least as accurate at PPO's
audio (99.00-99.63% on LibriSpeech). In this system every benefit comes from
sequential stopping itself, which PPO learned from reward alone.

## Phase 10: robustness checks requested in review

The paper's reviewers asked whether the LibriSpeech comparison survives more
speakers, more seeds and different error costs, and what early stopping does to
replay risk. Every check reuses the frozen encoder, split and evaluation code;
intervals are 95% speaker-level paired bootstraps (1,000 resamples).

- **50 held-out speakers** (E1): the 10 original held-out speakers plus 40
  unused train-clean-100 speakers, 1,000 genuine and 40,000 impostor trials,
  policies frozen. PPO 99.08% at 1.12 s, the least audio of the reward-tuned
  rules, as accurate as the hand-tuned rule (99.03% at 1.36 s); SPRT is
  significantly more accurate (99.42%, +0.34 points). FRR rests on 3-8 errors.
- **Ten PPO seeds** (E3): 98.89% +/- 0.22 at 1.156 s; every seed decides
  within three or four chunks. The seed spread (0.70 points) is as large as most
  PPO-rule gaps.
- **Reward weights** (E4): false accept -2 / false reject -1, and -5 / -1, with
  PPO retrained and every classical rule re-tuned. PPO keeps the audio lead
  (about 1.15 s against 1.34-1.53 s); once a false accept costs at least as much
  as a false reject, the hand-tuned and confidence rules are more accurate.
- **No accept before the second or third chunk** (E2): classical rules lose
  almost nothing (SPRT 99.40-99.43%); frozen PPO drops to 98.76% and 97.47% as
  its FRR rises to 4.43%, because it never met those states in training.
- **Label-free recalibration** (E5): the impostor-statistics map fitted from
  10,901 different-speaker pairs without reading trial labels gives a = 1.093,
  b = 0.065 (labelled map 1.091, 0.065); every policy stays within 0.05 points.

Summaries: `results/phase10/SUMMARY_E1_E2_E5.md`, `SUMMARY_E3_E4.md`,
`tables_all.md`.

## On the watch

The encoder and the PPO policy were exported to ONNX and run on a Samsung
Galaxy Watch (SM-L325F, Wear OS 6). The scripts are in `deploy/`; the full
write-up, including how to rebuild the exports, is `deploy/README.md`.

- **Precision.** Half precision (fp16) halves the encoder to 46.51 MB and
  changes none of the 3,200 held-out decisions of the shipped policy (seed 11);
  int8 (21.87 MB) would flip 15 and raise FAR from 2.03% to 2.33%. On all ten
  benchmark clips the watch makes the same decision as Python.
- **Latency.** Median 434 ms per one-second chunk for the encoder (90th
  percentile 440 ms) and 0.4 ms for the policy, so it keeps up with real time;
  two 10-minute runs on battery stayed at 433-435 ms.
- **Energy (estimates).** About 0.28-0.32 J per chunk, giving 0.35 J per PPO
  decision, 0.45 J for the hand-tuned rule and 1.50 J for always listening for
  five seconds. These cover computation only: the benchmark used a synthetic
  signal, excludes the microphone, and relies on an irregularly updated
  battery counter.
- **Noise.** With DEMAND noise mixed in at 5 dB SNR, FRR reaches 7.5%.

Device results: `results/benchmarks/`. Reference inputs and outputs for the
on-device parity checks: `deploy/reference/` (LibriSpeech clips and DEMAND
noise only).

## How to run it

Set up the environment. The project was developed on Windows with Python 3.14
and CPU-only PyTorch (see the note at the top of `requirements.txt`).

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -r deploy/requirements-deploy.txt   # only for the deploy/ scripts
```

The LibriSpeech corpus is not included in this repository, and neither are the
cached embeddings derived from it. Download `dev-clean` and `train-clean-100`
from https://www.openslr.org/12/ and extract them so the layout is:

```
data/librispeech/LibriSpeech/dev-clean/<speaker>/<chapter>/<utterance>.flac
data/librispeech/LibriSpeech/train-clean-100/<speaker>/<chapter>/<utterance>.flac
```

The `data/*.json` manifests in this repository record exactly which speakers and
utterances were used, so the splits are reproducible once the corpus is in
place.

The quickest look at the results:

```
python -m src.demo          full policy comparison table, about 8 s
python -m src.p4_baseline   the baseline verifier, the priority deliverable
python -m src.p8_params     parameter, memory and compute accounting
```

The full pipeline, in order:

```
python -m src.p1_smoke_test       environment and encoder check, about 90 s
python -m src.p3_impostors        impostor pool, about 21 s
python -m src.splits              speaker-disjoint splits and pool rebuild
python -m src.p4_baseline         FAR, FRR, EER at 1 s and 5 s
python -m src.p5_chunks           chunk embeddings and score tables
python -m src.p6_env              RL environment and train/eval split
python -m src.p7_train            three seeds, 200k timesteps each, about 16 min
python -m src.p7_eval             score the seeds on the held-out pool
python -m src.p7_analysis         decision boundaries, curves, agreement
python -m src.p7c_perk_baseline   the per-chunk hand-tuned baseline
python -m src.p8_params           parameter and compute accounting
```

Phase 9, in order (VoxCeleb steps need the data below):

```
python -m src.p9_librispeech        metrics re-report on the held-out pool, about 25 min
python -m src.p9_sprt               SPRT baseline, fit, tune, sweep, about 20 min
python -m src.p9_voxceleb_check     VoxCeleb1-O data check, about 1 min
python -m src.p9_voxceleb           standard protocol, about 2 h first run
python -m src.p9_voxceleb_short     short-segment embeddings, about 3 h first run
python -m src.p9_voxceleb_m5        duration and zero-shot sequential test, about 7 min
python -m src.p9_voxceleb_m7        recalibrated transfer, about 3 min
python -m src.p9_review_experiments confidence rule, matched audio, decision time, about 7 min
python -m src.p9_action_map         the PPO action map as PNG and PDF, about 1 min
python -m src.p9_capped_rules       classical rules capped at three chunks, about 3 min
```

Phase 10 (needs the Phase 5-9 caches; trained policies go to `models/phase10/`):

```
python -m src.p10_build_pool                       E1 extended 50-speaker pool
python -m src.p10_e1_e2                            E1 evaluation and E2 minimum-evidence constraint
python -m src.p10_train --seed 44                  one extra PPO seed (repeat for 44-110)
python -m src.p10_train --seed 11 --fa -2 --fr -1 --tag swapped_fa2_fr1   reward-weight run
python -m src.p10_eval E3                          ten PPO seeds
python -m src.p10_eval E4 --setting swapped        reward weights (also: security, original)
python -m src.p10_e5                               E5 label-free VoxCeleb recalibration
python -m src.p10_tables                           markdown tables for the summaries
```

Long runs cache their embeddings and resume after an interruption. VoxCeleb1
is not included. Place the official test audio and trial lists as:

```
data/voxceleb1/test/wav/id10270/<video>/<utterance>.wav    (40 speakers, 4,874 files)
data/voxceleb1/veri_test2.txt    cleaned list, 37,611 trials (official VoxCeleb1 page)
data/voxceleb1/veri_test.txt     original list, 37,720 trials (optional)
```

OpenSLR's `voxceleb1_test_v2.txt` is the original list, not the cleaned one.

Tests:

```
python -m src.test_splits           the leak detectors actually fire, 5 checks
python -m src.test_env              every reward path is correct, 36 checks
python -m src.p7_eval --self-test   the collapse detector fires, 4 checks
python -m src.test_p9_metrics       Phase 9 metrics against hand-worked cases, 29 checks
python -m src.test_p9_sprt          SPRT formulas, Wald's guarantee, leakage, 19 checks
python -m src.test_p9_voxceleb      VoxCeleb data, scoring, frozen methods, confidence and capped rules, 29 checks
python -m deploy.test_deploy        deployment exports and parity, 16 checks
```

The three trained PPO policies are included, as `models/ppo_seed11.zip`,
`models/ppo_seed22.zip` and `models/ppo_seed33.zip`, so `python -m src.p7_eval`
and `python -m src.p7_analysis` reproduce the Phase 7 numbers without retraining.
They regenerate from scratch with `python -m src.p7_train`, about 16 minutes on
CPU. The ECAPA encoder weights are not included; speechbrain downloads them into
`models/` on first run.

Configuration: every path, seed and constant lives in `src/config.py`, and
nothing else in the codebase hardcodes one. Paths derive from the file's own
location, so the project runs from wherever it is cloned. `src/config.py` also
points `HF_HOME` and `TORCH_HOME` at `models/` before speechbrain is imported,
which is why it has to be imported first. Set those environment variables
yourself if you want the encoder weights cached elsewhere.

## Repository layout

```
src/
  config.py              every path, seed and constant
  audio.py               loading, resampling, chunking, loudness
  encoder.py             the frozen ECAPA encoder, cosine similarity
  librispeech.py         indexes LibriSpeech's nested speaker folders
  metrics.py             FAR, FRR, EER, FRR at fixed FAR, with a resolution floor
  policies.py            hand-written baseline policies and the eval harness
  splits.py              speaker-disjoint enrolled and impostor splits

  p1_smoke_test.py       phase 1, environment and encoder
  p3_impostors.py        phase 3, impostor pool
  p4_baseline.py         phase 4, the baseline verifier
  p5_chunks.py           phase 5, chunk-level score tables
  p6_env.py              phase 6, the Gymnasium verification environment
  p7_train.py            phase 7, PPO training over three seeds
  p7_eval.py             phase 7, held-out evaluation and collapse detection
  p7_analysis.py         phase 7, decision boundaries and agreement analysis
  p7c_perk_baseline.py   phase 7c, the per-chunk hand-tuned baseline
  p8_params.py           phase 8, parameter and compute accounting
  demo.py                the full policy comparison table

  p9_common.py           phase 9 output folders, environment log, cache checks
  p9_metrics.py          EER, minDCF, FRR at fixed FAR, DET, speaker bootstrap
  p9_librispeech.py      phase 9 M1, LibriSpeech re-report
  p9_sprt.py             phase 9 M2, the SPRT baseline
  p9_voxceleb_check.py   phase 9 M3, VoxCeleb1-O data check
  p9_voxceleb.py         phase 9 M4, standard protocol, PyTorch and ONNX fp16
  p9_voxceleb_short.py   phase 9 M5, short-segment embeddings
  p9_voxceleb_m5.py      phase 9 M5, duration curve and zero-shot transfer
  p9_voxceleb_m7.py      phase 9 M7, recalibrated transfer
  p9_review_experiments.py  phase 9 M8, confidence-interval rule, matched audio, decision time
  p9_action_map.py       the PPO action map redrawn for the paper (PNG + PDF)
  p9_capped_rules.py     phase 9 M9, classical rules capped at three chunks
  p10_common.py          phase 10 frozen systems, fast replay, bootstraps
  p10_build_pool.py      phase 10 E1, the extended 50-speaker held-out pool
  p10_e1_e2.py           phase 10 E1 and E2, extended pool and minimum evidence
  p10_train.py           phase 10, one PPO seed with optional reward weights
  p10_eval.py            phase 10 E3 and E4, ten seeds and reward weights
  p10_e5.py              phase 10 E5, label-free VoxCeleb recalibration
  p10_repro_check.py     phase 10, retrained seed 11 against the published one
  p10_tables.py          phase 10 summary tables

  test_splits.py         leak detectors, 5 checks
  test_env.py            reward paths and Gymnasium conformance, 36 checks
  test_p9_*.py           phase 9 tests: metrics 29, SPRT 19, VoxCeleb 29
  p2_record.py           phase 2, personal recording. Unused, kept for reference.

deploy/                  ONNX export, fp16/int8 precision checks, parity reference
                         data, noise evaluation and the watch benchmarks
                         (see deploy/README.md)
models/ppo_seed*.zip     the three trained PPO policies, one per seed
data/*.json              speaker and utterance manifests, public LibriSpeech IDs
results/tables/          every numeric result as CSV, plus all_tables.md
results/figures/         the figures this README and the write-up use
results/phase9/          every Phase 9 table, figure, run record and environment log
results/phase10/         every Phase 10 result as CSV/JSON plus the summaries
results/benchmarks/      on-device latency, energy and parity results
docs/                    walkthrough and lab notes (below)
```

The files in `docs/` are working notes kept as a record of how the project
developed; dated statements in them reflect the time they were written.
`docs/GUIDE.md` is a step-by-step walkthrough of every phase with expected
runtimes and outputs. `docs/PROGRESS_SUMMARY.md` is the state of the argument
as of September 2026. `docs/RESULTS_LOG.md` is the phase-by-phase lab notebook,
with dated results and the design decisions behind them.
`docs/RESULTS_PHASE9.md` is the full Phase 9 write-up.

## Limitations

These matter more than the headline number, and they are why the claim above is
phrased narrowly.

- LibriSpeech is clean read speech, studio-quality audiobook narration. Real
  wearable audio is noisier, more spontaneous, and further from the microphone.
  These numbers are an optimistic ceiling.
- No personal voice recordings were collected or used. The watch tests used
  LibriSpeech clips and a synthetic signal, so the watch microphone itself is
  untested.
- Raw accuracy is misleading here. The evaluation pool is 6.2% genuine, so
  "always reject" scores 93.75% while being useless. Balanced accuracy is the
  figure to read.
- FRR of 0.00% sits at the resolution floor. It is real, 0 of 200 genuine
  trials, but the smallest measurable non-zero FRR is 0.5%, and three policies
  tie there.
- FAR of 0.01% is unmeasurable with 1,000 impostors. The resolution floor is
  0.1%, so "0 false accepts in 1,000" is consistent with a true FAR anywhere
  from 0% to about 0.3%. It is reported as unmeasurable rather than as a number.
  Measuring it honestly needs about 10 times more impostors.
- The 5-second baseline is saturated. 27 of 30 speakers hit exactly 0.00% EER,
  which is a ceiling from clean audio rather than a result. The pooled 0.50% is
  the more trustworthy figure.
- 20 genuine trials per speaker puts the per-speaker FRR floor at 5%.
- Impostors span two LibriSpeech subsets, 10 from `dev-clean` and 40 from
  `train-clean-100`. Both are clean, but it is not one homogeneous pool.
- A possible demographic gap, not established. At 1 s, female speakers had a
  median EER of 4.20% against 1.40% for male speakers, and 4 of the 5 worst
  speakers were female, but Mann-Whitney gives p = 0.056 at n = 15 + 15. Worth
  following up, not worth claiming.
- A chunk-position effect with no explanation. Chunk 1 scores lower than chunks
  2 to 5 for genuine trials while impostor scores stay flat. The obvious
  explanation, leading silence, was tested and rejected: chunk 1 is on average
  the loudest chunk.
- The encoder is 20.8 times over the 1M parameter budget, at 20,767,552
  parameters for the inference backbone, and was left untouched on purpose. The
  learned policy is 9,220 parameters, so whatever is decided about the RL layer
  barely moves the budget. The encoder decides it.
- Whether the project is inside budget at all depends on whether the budget
  counts the frozen encoder. Trained components only gives 9,220; everything
  that ships gives 20,776,772. The two readings differ by a factor of 2,253.

## A note on tooling

The implementation was built with the help of Claude Code under my direction.
The design decisions, methodology and analysis are mine, and every result
reported here is produced by the code in this repository and checked by the test
suite.

## Citation

```
A. Shah and F. Ahamed, "Variable-Length Speaker Verification on Wearables:
Reinforcement Learning and Sequential Stopping Baselines," in Proc. IEEE
ICCA, 2026.
```

Machine-readable details are in `CITATION.cff`.

## License

The code is released under the MIT License (see `LICENSE`).

Data are not included and keep their own licences: LibriSpeech (CC BY 4.0,
https://www.openslr.org/12/), VoxCeleb1 (see the official VoxCeleb page) and
DEMAND (https://zenodo.org/records/1227121). The short reference clips in
`deploy/reference/` are derived from LibriSpeech and DEMAND. The pretrained
ECAPA-TDNN encoder is SpeechBrain's `speechbrain/spkrec-ecapa-voxceleb`,
downloaded on first run under its own licence.
