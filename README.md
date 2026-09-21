# Adaptive voice authentication for smartwatches

A learned policy that decides when it has heard enough.

Aadil Shah, INFO3017 research placement.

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

All eight phases complete.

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

## How to run it

Set up the environment. The project was developed on Windows with CPU-only
PyTorch.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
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

Tests:

```
python -m src.test_splits           the leak detectors actually fire, 5 checks
python -m src.test_env              every reward path is correct, 36 checks
python -m src.p7_eval --self-test   the collapse detector fires, 4 checks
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

  test_splits.py         leak detectors, 5 checks
  test_env.py            reward paths and Gymnasium conformance, 36 checks
  p2_record.py           phase 2, personal recording. Unused, kept for reference.

models/ppo_seed*.zip     the three trained PPO policies, one per seed
data/*.json              speaker and utterance manifests, public LibriSpeech IDs
results/tables/          every numeric result as CSV, plus all_tables.md
results/figures/         the figures this README and the write-up use
```

`GUIDE.md` is a step-by-step walkthrough of every phase with expected runtimes
and outputs. `PROGRESS_SUMMARY.md` is the current state of the argument, the
four findings, and the open questions. `RESULTS_LOG.md` is the phase-by-phase
lab notebook, with dated results and the design decisions behind them.

## Limitations

These matter more than the headline number, and they are why the claim above is
phrased narrowly.

- LibriSpeech is clean read speech, studio-quality audiobook narration. Real
  wearable audio is noisier, more spontaneous, and further from the microphone.
  These numbers are an optimistic ceiling.
- No personal or wearable audio was used at all. The watch microphone question
  is untested, and ethics approval for voice collection is still outstanding.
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

## License

Academic research project, not licensed for reuse.
