# Project guide: what is built, and how to test it

Aadil Shah, INFO3017 · updated 25 August 2026

This document covers two things: **what every piece of the system does**, and a
**step-by-step guide to running and testing each part yourself**.

If you only read one section, read [Quick start](#1-quick-start).

---

## Contents

1. [Quick start](#1-quick-start)
2. [What the system is](#2-what-the-system-is)
3. [The code, file by file](#3-the-code-file-by-file)
4. [Step-by-step testing guide](#4-step-by-step-testing-guide)
5. [Reading the results](#5-reading-the-results)
6. [Data and generated files](#6-data-and-generated-files)
7. [Changing things safely](#7-changing-things-safely)
8. [Troubleshooting](#8-troubleshooting)
9. [What is not built yet](#9-what-is-not-built-yet)

---

## 1. Quick start

Open a terminal (cmd or PowerShell) and run these **two lines**:

```
cd "path/to/voiceauth"
.venv\Scripts\python.exe -m src.demo
```

That runs the entire pipeline end to end and prints the policy comparison. It
takes about **8 seconds** and changes nothing on disk except one CSV.

Three rules that will save you time:

- **Always `cd` to `path/to/voiceauth` first.** Every command is run
  from the project root, because `-m src.x` needs to find the `src` folder.
- **Don't type `cd` in front of the python command.** `cd` only changes folders.
- **You don't need to "activate" anything.** Calling
  `.venv\Scripts\python.exe` directly does the same job and avoids
  PowerShell's execution-policy problems.

---

## 2. What the system is

A three-layer speaker verification pipeline. Only the top layer would ever be
trained.

```
  audio  ──►  [ frozen ECAPA encoder ]  ──►  embedding (192 numbers)
             20,767,552 params (backbone)            │
                  0 trainable                        │
                                                     ▼
                                        cosine similarity against
                                        the enrolled template
                                                     │
                                                     ▼
                              [ policy ]  accept / reject / listen longer
                               ~10k params
```

### The vocabulary, in plain terms

**Embedding.** The encoder turns any length of audio into 192 numbers that
describe *who* is speaking rather than *what* they said. Same person → similar
numbers.

**Cosine similarity.** The angle between two 192-number vectors, expressed as a
number from −1 to +1. +1 means identical direction, 0 means unrelated. This is
the "score".

**Template.** Your enrolled voice: the average of 10 enrolment embeddings,
rescaled to unit length. Verification compares a new recording against it.

**Threshold.** The score above which you accept. Everything depends on where
you put it.

**FAR** (false accept rate) — how often an impostor is wrongly let in.
**FRR** (false reject rate) — how often the real user is wrongly locked out.
Raising the threshold lowers FAR and raises FRR. They trade off strictly.

**EER** (equal error rate) — the point where FAR and FRR are equal. One number
summarising the whole trade-off curve. Nobody deploys at the EER point; it is a
comparison figure.

**Chunk.** One second of audio. The policy sees them one at a time, up to 5.

**Episode.** One verification attempt, from the first chunk to the accept or
reject decision.

### The research question

Listening longer is more accurate but costs battery. Can a *learned* policy
decide when it has heard enough — matching the accuracy of always listening to
5 seconds, while usually spending less?

---

## 3. The code, file by file

### Shared modules (no `main`, imported by everything)

| File | What it does |
|---|---|
| `src/config.py` | **Every** path, seed and constant. Nothing else hardcodes one. Also sets `HF_HOME`/`TORCH_HOME` so model weights never land on the full C: drive — which is why it must be imported before speechbrain. |
| `src/audio.py` | Loading, resampling, chunking, loudness. `load_audio(..., max_seconds=5)` decodes only what is needed. |
| `src/encoder.py` | Wraps the frozen ECAPA model. Frozen three ways: `eval()`, `requires_grad_(False)`, and `torch.no_grad()`. Also `cosine_similarity` and `l2_normalise`. |
| `src/librispeech.py` | Indexes LibriSpeech's nested folders. Speaker ID is the *first* path component, not the leaf folder — getting this wrong would make each "speaker" a book chapter. |
| `src/metrics.py` | FAR/FRR/EER and FRR-at-fixed-FAR. Refuses to report below its own resolution. |
| `src/policies.py` | The hand-written baseline policies and the shared evaluation harness. |

### Runnable phases

| Command | Phase | Runtime |
|---|---|---|
| `python -m src.p1_smoke_test` | Environment + encoder check | ~90 s |
| `python -m src.p2_record` | Recording (**unused** — see below) | interactive |
| `python -m src.p3_impostors` | Impostor pool | ~21 s |
| `python -m src.splits` | Speaker-disjoint splits + pool rebuild | ~11 s |
| `python -m src.p4_baseline` | **The main deliverable**: FAR/FRR/EER | ~23 s cached |
| `python -m src.p5_chunks` | Chunk embeddings + score tables | ~10 s cached |
| `python -m src.p6_env` | RL environment + train/eval split | ~6 s |
| `python -m src.demo` | Full dry run with hand-written policies | ~8 s |

### Tests

| Command | What it proves | Runtime |
|---|---|---|
| `python -m src.test_splits` | The leak detectors actually fire (5 checks) | ~1 s |
| `python -m src.test_env` | Every reward path is correct (36 checks) | ~5 s |

### Why `p2_record.py` is unused

The original design enrolled **one** speaker using personal recordings. That was
dropped on 24 August. Enrolment now comes from LibriSpeech, which removes the
recording-condition confound (personal audio and LibriSpeech differ in
microphone and room, so some apparent separation would be equipment, not voice)
and allows 30 enrolled speakers instead of 1 — giving a *distribution* of EER
rather than a single number.

The script still works if you ever want it. It is just not part of the pipeline.

---

## 4. Step-by-step testing guide

Run these in order. Each is independent of the ones after it.

### Step 0 — prove the environment works

```
cd "path/to/voiceauth"
.venv\Scripts\python.exe -m src.p1_smoke_test
```

**Expect:** ~90 seconds, ending in `Phase 1 PASSED`.

**What it proves:** the frozen encoder separates speakers on this machine. Two
utterances from the same person score ~+0.67; two from different people score
~+0.08. It repeats over 30 speaker pairs, because one pair passing could be
luck. It touches no personal audio.

**If this fails, nothing downstream is meaningful.** Everything else assumes the
encoder works.

---

### Step 1 — prove the leak detectors work

```
.venv\Scripts\python.exe -m src.test_splits
```

**Expect:** ~1 second, `5/5 tests passed`.

**What it proves:** this is the most important test in the project. A speaker
used to build a template must never also appear as an impostor, or the false
accept rate is partly measured against the enrolled person themself.

But a check that passes tells you nothing on its own — a function that always
returns `True` passes too. So this test **deliberately corrupts** a copy of the
split in four ways and fails if the detector misses any of them. You should see
it *catch* each planted leak:

```
PASS  detects enrolled speaker in pool
      caught: SPEAKER LEAK: 1 speaker(s) are both enrolled and impostors: ['251']
```

---

### Step 2 — inspect the data splits

```
.venv\Scripts\python.exe -m src.splits --verify
```

**Expect:** `VERIFY PASSED`, with every count reading 0.

**What it proves:** 30 enrolled speakers (15 M / 15 F), 50 impostor speakers
(25 M / 25 F), zero overlap, no utterance used as both template and trial, and
every file present.

To rebuild from scratch (~11 s): drop `--verify`. It is seeded, so two runs
select identical speakers and identical files.

---

### Step 3 — the main deliverable

```
.venv\Scripts\python.exe -m src.p4_baseline
```

**Expect:** ~23 seconds with cached embeddings (**~40 minutes the first time**,
or if you pass `--recompute`).

**What you get:** per-speaker and pooled FAR/FRR/EER at 5 s and 1 s, the
FRR-at-fixed-FAR table, three figures and three CSVs.

Look for:

- **Per-speaker EER median 0.00% at 5 s, 1.95% at 1 s**
- **Pooled EER 0.50% at 5 s, 4.17% at 1 s**
- The `unmeasurable` entries at FAR = 0.01% — see [section 5](#5-reading-the-results)

Then open the figures:

```
results\figures\p4_score_distributions.png
results\figures\p4_det_curves.png
results\figures\p4_eer_distribution.png
```

The first one is the clearest picture of the whole project: at 5 s the genuine
and impostor score distributions have a clean gap; at 1 s they overlap.

---

### Step 4 — the chunk tables

```
.venv\Scripts\python.exe -m src.p5_chunks
```

**Expect:** ~10 seconds cached (~15 minutes the first time).

**What it proves:** the accuracy-vs-audio curve, which is the entire motivation
for the adaptive layer:

| Chunks | Pooled EER |
|---|---|
| 1 | 4.17% |
| 2 | 1.70% |
| 3 | 1.00% |
| 4 | 1.00% |
| 5 | 1.02% |

Note the curve **flattens at 3 chunks** — 4 and 5 buy nothing.

---

### Step 5 — prove the reward function is correct

```
.venv\Scripts\python.exe -m src.test_env
```

**Expect:** ~5 seconds, `36/36 checks passed`.

**What it proves:** a wrong reward function does not crash. Training would run
happily and produce a confident, meaningless policy, and the final comparison
would look fine while measuring nothing. So every reward path is checked
against a hand-computed value: all four decision outcomes, the cost of a full
5-chunk episode (exactly +0.75), the forced fail-closed reject at the limit,
observation bounds, and Gymnasium's own API conformance check.

---

### Step 6 — see the environment

```
.venv\Scripts\python.exe -m src.p6_env
```

**Expect:** ~6 seconds. Prints the observation, actions, reward table, the
train/eval split, and the best/worst possible episode reward (+0.95 / −2.25).

---

### Step 7 — the full dry run

```
.venv\Scripts\python.exe -m src.demo
```

**Expect:** ~8 seconds. This is the most interesting thing to run.

It traces three individual episodes step by step so you can see exactly what
the agent sees, then evaluates every hand-written policy on 3,200 held-out
episodes from 10 speakers none of them have seen.

Watch the third trace — the hardest genuine attempt in the held-out set:

```
step      mean    last     std   used   action     reward
1        0.207   0.207   0.000      1   request     -0.10
2        0.342   0.478   0.135      2   request     -0.05
3        0.436   0.624   0.173      3   accept       1.00
-> ACCEPT after 3 chunk(s): CORRECT.  total reward +0.85
```

It opens with an impostor-looking score of 0.207, correctly declines to decide,
listens twice more as the running mean climbs, and accepts. That is the whole
project in one trace.

---

## 5. Reading the results

### The headline table (from `src.demo`)

| Policy | bal. acc | FAR | FRR | chunks | reward |
|---|---|---|---|---|---|
| always reject | 50.00% | 0.00% | 100.00% | 1.00 | −0.550 |
| fixed, first chunk only | 94.55% | 10.40% | 0.50% | 1.00 | 0.838 |
| fixed, all 5 chunks | 98.68% | 2.63% | 0.00% | 5.00 | 0.724 |
| fixed, best k=2 | 97.63% | 4.73% | 0.00% | 2.00 | 0.853 |
| **hysteresis (hand-tuned)** | **98.67%** | 2.67% | 0.00% | **1.50** | **0.908** |

### Four things to be careful about

**1. Ignore the raw accuracy column.** The evaluation pool is 6.2% genuine, so
**"always reject" scores 93.75% raw accuracy** while being completely useless.
Balanced accuracy and reward are the columns that mean anything.

**2. `unmeasurable` is not a bug.** With 1000 impostor utterances, the smallest
FAR you can *observe* is 1/1000 = 0.1%. Asking for FAR = 0.01% asks a question
the data cannot answer — every threshold giving "0 false accepts out of 1000"
is consistent with a true FAR anywhere from 0% to about 0.3%. Printing a number
there would be false precision. Measuring it honestly needs ~10× more
impostors. **This is a good thing to raise with Farhad**, because it sharpens
his own "near-zero FNR — at what FAR?" question back at him.

**3. FRR = 0.00% sits at the resolution floor.** It is real (zero false rejects
out of 200 genuine trials) but the smallest non-zero FRR measurable with 200
trials is 0.5%.

**4. Per-speaker EER and pooled EER measure different systems.** Per-speaker
(0.00% at 5 s) assumes each user gets their own calibrated threshold. Pooled
(0.50%) assumes one global threshold for everybody. Real devices usually ship a
global threshold, so pooled is the more realistic figure. The gap between them
is the price of not calibrating per user.

### The finding that reframes the project

A three-parameter hand-tuned rule **already matches the all-chunks accuracy
(98.67% vs 98.68%) using 1.50 chunks instead of 5** — 70% less audio, with no
learning at all.

That is exactly what the build plan hoped reinforcement learning would deliver.
So the remaining question is not "can adaptive beat fixed?" but **"can a
learned policy beat a hand-tuned rule?"** If PPO merely ties it, the honest
conclusion is that RL is unnecessary at this scale — a legitimate negative
result, and per the build plan's own advice, worth more than a vague positive
claim.

---

## 6. Data and generated files

### Inputs (not generated by this project)

```
data/librispeech/LibriSpeech/dev-clean/          40 speakers   — enrolment
data/librispeech/LibriSpeech/train-clean-100/   251 speakers   — impostor top-up
```

The two `.tar.gz` files (6.3 GB combined) are redundant now that both are
extracted, and can be deleted to reclaim space.

### Generated

| File | Contents |
|---|---|
| `data/splits.json` | Which 30 speakers are enrolled, and each one's 10 template + 20 genuine utterances |
| `data/impostor_manifest.json` | The 50 impostor speakers × 20 utterances, with provenance recording which enrolled speakers were excluded |
| `data/rl_split.json` | Which 20 speakers train the policy, which 10 are held out |
| `data/librispeech_durations.json` | Cached file durations (avoids re-reading 31k headers) |
| `data/embeddings/*.npz` | Cached embeddings; `p5_scores.npz` is the score table the environment reads |
| `results/tables/*.csv` | All numeric results |
| `results/figures/*.png` | All plots |

Everything under `data/` and `models/` is disposable — delete it and re-run the
phases to regenerate identically, because everything is seeded.

### Privacy

There is **no git repository** here. Nothing can be committed or pushed.
`.gitignore` was still written first, as a tripwire in case anyone ever runs
`git init` in this folder. `data/personal/` contains 0 files.

---

## 7. Changing things safely

Everything tunable lives in `src/config.py`. The most useful knobs:

| Constant | Currently | Effect of changing it |
|---|---|---|
| `MAX_CHUNKS` | 5 | Longest episode. Requires re-running `p5_chunks`. |
| `N_ENROLLED_SPEAKERS` | 30 | More enrolled speakers = fewer impostors available from dev-clean. |
| `REWARD_FALSE_REJECT` | −2.0 | How much worse a lockout is than a break-in. Drives how permissive the tuned thresholds become. |
| `REWARD_PER_CHUNK` | −0.05 | The energy cost. **Set this to 0 and the whole problem disappears** — the optimal policy becomes "always listen to everything". |
| `TARGET_FARS` | 1%, 0.1%, 0.01% | The operating points in the FRR table. |
| `SEED` | 1337 | Everything reseeds off this. Change it to check results are not a fluke of one draw. |

**After changing anything that affects data selection**, re-run in this order:

```
.venv\Scripts\python.exe -m src.splits
.venv\Scripts\python.exe -m src.p4_baseline
.venv\Scripts\python.exe -m src.p5_chunks
.venv\Scripts\python.exe -m src.demo
```

The embedding caches detect a changed file list automatically and recompute, so
you cannot accidentally score a new split with old vectors.

**A good experiment to try:** set `REWARD_PER_CHUNK = 0.0`, re-run `src.demo`,
and watch the hysteresis rule collapse into "always listen to 5 chunks". That
demonstrates the energy term is what creates the problem.

---

## 8. Troubleshooting

**`No module named 'src'`**
You are not in the project root. Run `cd "path/to/voiceauth"` first. Your
prompt must read `path/to/voiceauth>` before you run the python command.

**`cd : Cannot find path 'activate'`**
You typed `cd` in front of a command that is not a folder. `cd` only changes
directories. Drop it.

**`activate` does nothing in PowerShell**
`activate` is a cmd.exe script. PowerShell needs `.\.venv\Scripts\Activate.ps1`,
which execution policy often blocks. Just call `.venv\Scripts\python.exe`
directly instead — it works identically and needs no activation.

**`OSError: [WinError 1] Incorrect function`** during encoder load
Already fixed in `src/encoder.py` via `local_strategy=LocalStrategy.COPY`.
SpeechBrain defaults to symlinking model weights, which Windows blocks without
Developer Mode. If you see this again, that setting has been lost.

**`REFUSING TO REBUILD` from `p3_impostors`**
Working as intended. Once `splits.json` exists, the impostor pool must exclude
the enrolled speakers, and rebuilding it standalone would silently drop that.
Run `python -m src.splits` instead, which rebuilds both together.

**Results changed between runs**
They should not — everything is seeded. If they did, either `config.SEED`
changed or a cache was rebuilt from different data. Run
`python -m src.splits --verify` and `python -m src.test_env`.

**First run of a phase is very slow**
Expected. `p4_baseline` embeds ~3,500 utterances (~40 min) and `p5_chunks`
embeds 8,000 chunks (~15 min) on first run. Both cache to
`data/embeddings/`, and later runs take seconds.

---

## 9. Phase status

**Every phase in the build plan is now complete.** Phases 1-8 all run; see the
matching sections of `README.md` for the numbers behind each.

| Phase | Status |
|---|---|
| 1-6. Pipeline, baseline verifier, environment | **done** |
| 7. PPO training + four-way comparison | **done** (2026-09-07) |
| 7c. Per-chunk hand-tuned baseline | **done** (2026-09-12) |
| 8. Parameter accounting | **done** (2026-09-12) |

To run the later phases yourself:

```
python -m src.p7_train              three seeds x 200k timesteps (~16 min)
python -m src.p7_eval               score them on the held-out pool
python -m src.p7_eval --self-test   prove the collapse detector fires (~40 s)
python -m src.p7_analysis           decision boundaries, curves, agreement
python -m src.demo                  the full comparison table
python -m src.p7c_perk_baseline     the per-chunk hand-tuned baseline
python -m src.p8_params             parameter, memory and compute accounting
```

Headline: PPO reached 98.90 +/- 0.25% balanced accuracy on 1.161 +/- 0.029
chunks, against 98.67% on 1.497 chunks for the hand-tuned rule. The audio
saving is real (twelve seed-standard-deviations); the accuracy difference is
not (inside one). All three seeds independently rediscovered the same
two-threshold decision structure the hand-tuned rule encodes by hand.

Phase 7c then removed the feature-count confound by giving a hand-tuned rule
the chunk index too (10 constants instead of 3). It did **not** close the gap
(1.553 chunks vs PPO's 1.161), which strengthens the claim.

Phase 8: the encoder's **inference backbone** is 20,767,552 parameters against a
1M budget; the learned policy is 9,220. (The downloaded checkpoint totals
22,150,912, but 1,383,360 of that is a VoxCeleb speaker-ID classifier that is
never called during verification and would not ship.) Whether the project is
inside budget depends entirely on whether the budget counts the frozen encoder
-- the two readings differ by a factor of 2,253. An ECAPA at 0.188x width would
fit at 981,240 parameters.

### Known limitations to state in any write-up

- **LibriSpeech is clean read speech.** Studio-quality audiobook narration. Real
  wearable audio is noisier, more spontaneous and further from the microphone.
  These numbers are an optimistic ceiling.
- **20 genuine trials per speaker** puts the per-speaker FRR resolution floor at
  5%, so per-speaker EER is coarsely quantised.
- **FAR = 0.01% is unmeasurable** with 1000 impostors.
- **A possible demographic gap, not established.** At 1 s, female speakers had a
  median EER of 4.20% against 1.40% for male speakers, but with 15 per group
  this does not reach significance (Mann-Whitney, p = 0.056). Worth following
  up with more speakers; not worth claiming yet.
- **A chunk-position effect with no explanation.** Chunk 1 scores systematically
  lower than chunks 2–5 for genuine trials (0.481 vs ~0.55) while impostor
  scores stay flat. The obvious explanation — leading silence — was tested and
  rejected: chunk 1 is the *loudest* chunk on average.
- **The encoder is 20.8× over the 1M parameter budget.** Its inference backbone
  is 20,767,552 parameters, 0 trainable. (The downloaded checkpoint is
  22,150,912; the extra 1,383,360 is a speaker-ID classifier that never runs at
  verification time.) No data or policy decision changes this; only swapping the
  encoder would, and that is explicitly a later task.

### Open questions for Farhad

1. Does the 1M budget cover the frozen encoder, or only trained components? If
   only trained components, the policy at ~10k is comfortably inside it.
2. Near-zero FNR at what FAR? The 0.01% operating point cannot be measured with
   1000 impostors — it needs ~10× more.
3. Is 1M a parameter count or a memory ceiling? INT8 quantisation changes the
   answer by 4×.
4. Given a hand-tuned rule already achieves the adaptive result, is the RL
   framing still the right one for this project?
