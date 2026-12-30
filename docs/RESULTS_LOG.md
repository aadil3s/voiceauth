# RL voice authentication prototype

INFO3017 research placement. Everything runs locally: no cloud APIs, no uploads,
no telemetry. Model weights download once from HuggingFace, then the pipeline is
fully offline.

## Design change (2026-08-24): enrolment moved to LibriSpeech

The original design enrolled **one** speaker from personal recordings. That is
dropped. Enrolment now comes from LibriSpeech `dev-clean`, the same corpus
family as the impostors.

Two reasons:

1. **It removes the recording-condition confound.** Personal audio and
   LibriSpeech differ in microphone, room and codec, so some of the apparent
   speaker separation would have been recording setup rather than voice.
2. **It allows many enrolled speakers instead of one.** Phase 4 now reports a
   *distribution* of EER across 30 speakers — a median and a spread — rather
   than a single number from a single voice. The spread is the finding a
   one-speaker experiment cannot produce at all.

`src/p2_record.py` and the `data/personal/` tree are kept but unused, in case
personal recordings are revisited later. The privacy rules below still stand.

## Privacy rules

- Personal recordings live in `data/personal/` and never leave this machine.
- `.gitignore` was written before any other file in this project and excludes
  all audio, all embeddings, all model weights, and all trained policies.
- There is deliberately **no git repository** here. Nothing is version
  controlled and nothing can be pushed anywhere.
- Ask Farhad about WSU ethics approval for voice collection — including your
  own voice — before recording, and definitely before recording anyone else.

## Running things

From this directory (`path/to/voiceauth`):

```
.venv\Scripts\activate
python -m src.p1_smoke_test
```

The `-m` flag matters. It runs `src/p1_smoke_test.py` *as part of the `src`
package*, which is what makes `from . import config` work. Running
`python src\p1_smoke_test.py` directly would fail with a relative import error,
because Python would not know the file belongs to a package.

## Layout

```
data/personal/     your recordings          (enrol / test / varied)
data/librispeech/  impostor pool
data/embeddings/   precomputed chunk embeddings
models/            cached encoder weights, trained PPO policies
results/figures/   plots
results/tables/    CSVs
src/               all code
```

`src/config.py` holds every path, seed and constant. Nothing else hardcodes a
path. Import it before anything that touches HuggingFace, because it sets
`HF_HOME` and `TORCH_HOME` so weights stay off the nearly-full C: drive.

## Phases

| Phase | Script | Status |
|-------|--------|--------|
| 1. Environment + encoder smoke test | `src/p1_smoke_test.py` | done |
| 2. Recording | `src/p2_record.py` | **unused** — superseded by the design change |
| 3. LibriSpeech impostor extraction | `src/p3_impostors.py` | done |
| 4a. Speaker-disjoint splits | `src/splits.py` | done |
| 4a. Leak detector tests | `src/test_splits.py` | done, 5/5 passing |
| 4b. Baseline verifier (FAR/FRR/EER) | `src/p4_baseline.py` | done |
| — Shared metrics | `src/metrics.py` | done |
| 5. Chunk embedding precomputation | `src/p5_chunks.py` | done |
| 6. Gymnasium environment | `src/p6_env.py` | done |
| 6. Environment tests | `src/test_env.py` | done, 36/36 passing |
| 7. PPO training (3 seeds) | `src/p7_train.py` | done |
| 7. PPO evaluation + collapse detection | `src/p7_eval.py` | done, 4/4 detector checks |
| 7. Policy behaviour analysis | `src/p7_analysis.py` | done |
| 7c. Per-chunk hand-tuned baseline | `src/p7c_perk_baseline.py` | done |
| 8. Parameter accounting | `src/p8_params.py` | done |

Phase 4 is the priority deliverable. If time runs out, it gets cut from the end.

## Design decisions recorded here so they are not lost

**Encoder is frozen.** `speechbrain/spkrec-ecapa-voxceleb`, 0 trainable. Never
fine-tuned. Two counts, which must not be conflated: the **checkpoint total** is
22,150,912, but the **inference backbone** -- what actually runs and what would
ship -- is 20,767,552. The 1,383,360 difference is a VoxCeleb speaker-ID
classifier that is never called during verification. Against the 1M budget the
backbone is **20.77x over**. It is a stand-in so the pipeline can be built;
Phase 8 quantifies this.

**Chunking.** 1.0 s, no overlap, maximum 5 per episode. Chunks are always taken
from the START of an utterance so that episode length is identical for genuine
and impostor trials — otherwise the RL agent could read the label off the
episode length rather than off the voice.

**Reward.** Correct +1.0, false accept -1.0, false reject -2.0 (heavier, not
additive), and -0.05 per chunk consumed. The per-chunk cost is the entire reason
the RL layer is interesting: without it the optimal policy is to always listen
to everything.

**Episode start.** Chunk 1 is revealed automatically and charged, because the
observation (running mean, last score, standard deviation, chunks used) is
undefined with zero chunks. Standard deviation is 0.0 at one chunk.

**Forced decision.** If the policy requests another chunk at the maximum, it is
treated as a reject — fail-closed, the security convention.

**Utterance length.** Only utterances of at least 5.0 s are used, so every one
can supply a full set of 5 chunks.

**Seeds.** Base seed 1337 pins `random`, `numpy` and `torch`. PPO uses seeds
11, 22, 33, deliberately distinct from the data-split seeds so that policy
initialisation variance is independent of which speakers landed in training.

## Known limitations

- **Only 20 genuine trials per speaker.** That puts the per-speaker FRR
  resolution floor at 1/20 = 5%, so per-speaker EER is quantised at roughly
  that scale. This is an argument for reading the across-speaker distribution
  rather than any individual speaker's number.
- **The pooled FAR floor is optimistic.** Pooling 30 speakers x 1000 impostor
  utterances gives 30,000 impostor scores, but they reuse the same 1000
  utterances against 30 different templates, so they are not 30,000
  independent samples. Both the naive floor and this caveat are printed.
- **FAR = 0.01% is unmeasurable.** With 1000 impostor utterances per speaker
  the resolution floor is 0.1%. That row is reported as `unmeasurable` rather
  than given a number. Measuring it honestly needs ~10x more impostors.
- **LibriSpeech is clean read speech.** Studio-quality audio from people
  reading audiobooks. Real wearable audio is noisier, more spontaneous and
  further from the microphone, so these numbers are an optimistic ceiling.
- **Impostors span two subsets.** 10 from `dev-clean`, 40 from
  `train-clean-100`. Both are "clean" LibriSpeech recorded the same way, and
  the two groups' FARs can be compared as a check, but it is not a single
  homogeneous pool.
- **No personal or wearable audio.** The watch microphone question is untested.
- **Encoder is 20.8x over the parameter budget** (inference backbone, 20,767,552 parameters).

## Phase 1 result (2026-08-20)

LibriSpeech `dev-clean`, 40 speakers, 1585 utterances of at least 5 s.

| Comparison | mean cosine |
|---|---|
| Same speaker, 5 s | +0.6698 |
| Different speaker, 5 s | +0.0828 |
| Same speaker, 1 s chunk | +0.3322 |
| Different speaker, 1 s chunk | +0.0561 |

Same-speaker and different-speaker score ranges do not overlap at 5 s
(P(same > different) = 1.0000 over 900 pairings). At 1 s they do overlap
(0.9589), which is the trade-off the RL layer exists to manage.

Read that 1.0000 with suspicion: both sides are LibriSpeech, so the corpus and
recording conditions match. It is the easy case, not a forecast of Phase 4.

## Phase 2: recording (2026-08-20)

```
python -m src.p2_record --list-devices
python -m src.p2_record --set enrol
python -m src.p2_record --set test    --device 1
python -m src.p2_record --set varied  --note "kitchen, fan on"
```

Targets: 20 enrolment, 20 test (separate session), 10 varied. 5 s each,
16 kHz mono, saved as 16-bit PCM WAV.

**Check the device first.** This machine exposes a "Voice Changer Virtual Audio
Device", a "Steam Streaming Microphone" and "Stereo Mix" as selectable inputs.
Recording through any of them would silently invalidate every result. The
script flags them as `[NOT A REAL MIC]` and demands explicit confirmation
before using one. The correct device here is the Realtek Microphone Array,
which is also the system default.

Each take is checked for clipping, low level, excessive silence, and
specifically for **a silent first second** — that first second is exactly what
the RL agent sees as chunk 1, and a take that sounds fine overall can still
have a useless opening chunk. Press ENTER to keep, `r` to redo, `q` to stop.
Re-running resumes numbering rather than overwriting.

`data/personal/<set>/session_log.json` records the timestamp, device, prompt
and level stats for each take. It contains no audio. Phase 4 reads the
timestamps to verify enrolment and test really were separate sessions.

## Phase 3 result (2026-08-20)

LibriSpeech `train-clean-100`: 251 speakers, 28,539 utterances scanned.

| | |
|---|---|
| Selected | 50 speakers x 20 utterances = **1000** |
| Sex balance | 25 F / 25 M |
| Total audio | 220.3 minutes (mean 13.2 s per utterance) |
| Manifest | `data/impostor_manifest.json` |

Selection is seeded and verified reproducible — two runs pick the identical 50
speakers and identical 1000 files.

The pool is balanced by sex because the false accept rate depends on who is in
it; a pool of voices unlike yours yields a flatteringly low FAR that describes
the pool rather than the system.

Audio is **not copied**. The manifest stores paths relative to
`data/librispeech/`, so the 1000 FLACs are read in place.

**FAR resolution:** with 1000 impostor samples, the smallest observable
non-zero FAR is 1/1000 = 0.1%. The 0.01% row of the Phase 4 table is therefore
*below the resolution of this dataset* and is reported as `unmeasurable`, not
given a number. Worth raising with Farhad — measuring 0.01% honestly needs
~10x more impostors.

## Phase 4a: speaker-disjoint splits (2026-08-24)

```
python -m src.splits           build splits + regenerate the impostor pool
python -m src.splits --verify  check an existing split
python -m src.test_splits      prove the leak detectors actually fire
```

| | |
|---|---|
| ENROLLED | 30 speakers from `dev-clean`, 15 M / 15 F |
| Per speaker | 10 template + 20 held-out genuine utterances |
| Genuine trials | 600 |
| IMPOSTOR | 50 speakers (10 leftover `dev-clean` + 40 `train-clean-100`), 25 M / 25 F |
| Impostor trials | 1000 |
| Speaker overlap | **0**, asserted at build and at every load |

Reproducible: two runs select identical speakers, identical template files and
identical genuine files.

`src/test_splits.py` deliberately corrupts a copy of the split in four ways and
fails if the detector misses any of them — a check that always passes is worth
nothing. 5/5 passing.

## Phase 4b result (2026-08-24)

### Per-speaker EER across 30 enrolled speakers

| Duration | median | IQR | range | pooled |
|---|---|---|---|---|
| 5 s | **0.00%** | 0.00–0.00 | 0.00–0.70 | 0.50% |
| 1 s | **1.95%** | 0.82–5.00 | 0.00–15.00 | 4.17% |

### FRR at fixed FAR, pooled

| Target FAR | FRR at 5 s | FRR at 1 s |
|---|---|---|
| 1% | 0.17% | 9.00% |
| 0.1% | 1.33% | 22.67% |
| 0.01% | unmeasurable | unmeasurable |

This is the table that answers "near-zero false negatives, at what FAR?".
At 5 s, demanding FAR = 0.1% costs 1.33% of legitimate attempts. At 1 s the
same demand costs **22.67%** — nearly a quarter of genuine users rejected.

### Three things worth arguing about

**5 s is saturated.** 27 of 30 speakers have a per-speaker EER of exactly
0.00%. That is a ceiling, not a result: LibriSpeech is clean read audiobook
speech, and with only 20 genuine trials the FRR granularity is 5%. The 5 s
column mostly says "this task is too easy for this data", and the pooled 0.50%
is the more trustworthy 5 s figure.

**Per-speaker EER and pooled EER measure different systems.** Per-speaker EER
(0.00% at 5 s) assumes each user gets their own calibrated threshold. Pooled
EER (0.50%) assumes ONE global threshold for everybody, so a genuine score for
a quiet speaker can fall below an impostor score for a loud one. Real devices
usually ship a global threshold. The gap between the two — 0.00 vs 0.50 at 5 s,
1.95 vs 4.17 at 1 s — is the price of not calibrating per user, and it is
roughly a doubling at 1 s.

**Possible demographic gap, not established.** At 1 s, female speakers had a
median EER of 4.20% against 1.40% for male speakers, and 4 of the 5 worst
speakers were female. But with 15 speakers per group this does **not** reach
significance (Mann-Whitney U, p = 0.056 at 1 s, p = 0.080 at 5 s). It is worth
following up with more speakers, and worth *not* claiming until then. The
impostor pool is sex-balanced, so pool composition does not explain it.

### The duration gap — why the RL layer exists

Median per-speaker EER rises from 0.00% to 1.95%, and pooled EER from 0.50% to
4.17%, when the decision is made on 1 s instead of 5 s. That is roughly **8x
worse pooled**. One chunk is cheap but ambiguous; five are expensive but
decisive. Phase 6-7 ask whether a policy can spend the second, third or fourth
chunk only when the first was inconclusive, and so land near the 5 s accuracy
at well under 5 chunks of cost.

Outputs: `results/tables/p4_{per_speaker,summary,frr_at_far}.csv`,
`results/figures/p4_{score_distributions,det_curves,eer_distribution}.png`.

Per-speaker DET curves are deliberately not plotted: with 20 genuine trials
each, per-speaker FRR moves in 5% steps and the curves are mostly quantisation
staircase. The between-speaker spread is shown in the EER box plot instead.

## Phase 5 result (2026-08-24)

```
python -m src.p5_chunks
```

8,000 chunk embeddings (600 genuine + 1000 impostor utterances x 5 chunks),
collapsed to the only thing the environment reads — cosine score per chunk
against the enrolled template:

```
templates         (30, 192)
genuine_scores    (30,   20, 5)     speaker x held-out utterance x chunk
impostor_scores   (30, 1000, 5)     speaker x impostor utterance x chunk
```

Stored at `data/embeddings/p5_scores.npz`. Phase 6's environment is a table
lookup into these, which is what makes PPO take minutes instead of hours.

### EER by number of chunks consumed (running mean of chunk scores)

| Chunks | Audio | median EER | IQR | pooled EER |
|---|---|---|---|---|
| 1 | 1 s | 1.95% | 0.82–5.00 | 4.17% |
| 2 | 2 s | 0.00% | 0.00–0.40 | **1.70%** |
| 3 | 3 s | 0.00% | 0.00–0.00 | **1.00%** |
| 4 | 4 s | 0.00% | 0.00–0.00 | 1.00% |
| 5 | 5 s | 0.00% | 0.00–0.00 | 1.02% |

**The curve flattens at 3 chunks.** Chunks 4 and 5 buy nothing — pooled EER is
1.00%, 1.00%, 1.02%. Almost all the gain is in the first extra chunk
(4.17% → 1.70%).

This reshapes the Phase 7 experiment. The build plan's comparison was
"first chunk only" vs "all chunks" vs RL, and the hoped-for result was RL
matching all-chunks accuracy at lower cost. But a *fixed* policy of always
using 3 chunks already matches all-chunks accuracy at 60% of the cost, with no
learning at all. **A third fixed baseline — best fixed k — must be in the
comparison**, or the RL policy will be credited with beating a straw man.
The real question becomes whether an adaptive policy can average *below* 3
chunks without losing accuracy, by deciding early on easy trials.

### Ceiling correction for Phase 7

Phase 4 measured 5 s as **one embedding of 5 s of audio**. The RL agent never
gets that — it averages the *scores* of five separate 1 s embeddings, which is
a weaker operation because the encoder cannot pool across the whole utterance.

| | median | pooled |
|---|---|---|
| One 5 s embedding (Phase 4) | 0.00% | **0.50%** |
| Mean of 5 x 1 s scores (Phase 5) | 0.00% | **1.02%** |
| One 1 s embedding (Phase 4) | 1.95% | 4.17% |
| One 1 s chunk (Phase 5, k=1) | 1.95% | 4.17% |

Chunk-averaging costs **+0.52 points** of pooled EER. Phase 7's "all chunks"
baseline must be compared against 1.02%, not 0.50%, or the policy is measured
against a target it structurally cannot reach. (The k=1 rows agreeing exactly
across phases is a useful consistency check on the chunk pipeline.)

### Chunk position effect — observed, unexplained

Mean genuine score by chunk position: 0.481, 0.556, 0.556, 0.549, 0.542. The
impostor mean is flat (~0.080) throughout, so the genuine-impostor gap is
noticeably narrower for chunk 1 (0.397) than for chunks 2–5 (~0.47).

The obvious explanation — leading silence before speech onset — was tested and
**rejected**: chunk 1 is the *loudest* chunk on average (−23.8 dBFS vs −25.2
dBFS at chunk 5) and is the quietest chunk only 14.7% of the time, below the
20% chance rate. The mechanism is currently unknown.

Practical consequence: the agent's first observation is systematically weaker
than its later ones, so "first chunk only" is handicapped by position as well
as by duration. This is worth stating in the write-up rather than quietly
absorbing into the duration story.

## Phase 6 result (2026-08-24)

```
python -m src.p6_env      build the split, describe the environment
python -m src.test_env    validate it — 36/36 checks passing
```

One episode = one verification attempt. Observation is four numbers (running
mean of chunk scores, most recent chunk score, standard deviation of scores
heard, chunks used / max). Actions are accept / reject / request. Reward is
+1.0 correct, −1.0 false accept, −2.0 false reject, −0.05 per chunk.

Best possible episode **+0.95** (correct on one chunk); worst **−2.25** (false
reject after five).

Note what the observation does *not* contain: no speaker identity, no utterance
identity, no label. The policy reads four floats, so it cannot memorise
recordings — it can only learn a decision rule over score statistics.

### RL split — speaker-disjoint again

| | Train | Eval |
|---|---|---|
| Enrolled speakers | 20 | **10 (held out)** |
| Impostor utterances | 700 | **300 (held out)** |
| Episodes | sampled 50/50 | 3200, enumerated exhaustively |

Split by speaker, not utterance, for both roles. Phase 4 found per-speaker EER
at 1 s ranging 0–15%, so speakers differ a lot in separability; holding out
whole speakers tests whether the learned rule transfers to a user it has never
seen. The eval pool is enumerated rather than sampled, so every policy in
Phase 7 is scored on exactly the same trials.

### Two traps this sets up for Phase 7

**Raw accuracy is misleading on the eval pool.** Exhaustive enumeration makes
it 6.2% genuine (200 genuine vs 3000 impostor trials). A policy that simply
**always rejects scores 93.75% accuracy** while being completely useless. Phase
7 must report FAR, FRR and balanced accuracy, and quote the always-reject
number as the floor any result has to clear.

**The fixed-threshold baselines must be tuned on the same objective as the RL
policy.** PPO optimises the reward above, which is asymmetric (a false reject
costs twice a false accept), so its reward-optimal threshold sits deliberately
permissive — nowhere near the EER threshold. If the fixed baselines were given
EER thresholds instead, they would be optimising a different objective and the
comparison would be rigged in RL's favour before it started. Phase 7 therefore
chooses each fixed baseline's threshold by maximising the *same* expected
reward, on training episodes only.

Best fixed k is likewise chosen on training episodes only, never on the
held-out set.

## Dry run before Phase 7 (2026-08-25)

```
python -m src.demo
```

`src/demo.py` runs the complete pipeline with **hand-written** policies — the
same evaluation harness Phase 7 will use, the same held-out episodes, just no
learned policy yet. It also traces individual episodes step by step, which is
the clearest way to see what the agent actually sees.

### Result on 3200 held-out episodes (10 unseen speakers)

| Policy | bal. acc | FAR | FRR | mean chunks | reward |
|---|---|---|---|---|---|
| always reject | 50.00% | 0.00% | 100.00% | 1.00 | −0.550 |
| always accept | 50.00% | 100.00% | 0.00% | 1.00 | −0.050 |
| random | 51.68% | 50.63% | 46.00% | 1.47 | −0.269 |
| fixed threshold, first chunk only | 94.55% | 10.40% | 0.50% | 1.00 | 0.838 |
| fixed threshold, all 5 chunks | 98.68% | 2.63% | 0.00% | 5.00 | 0.724 |
| fixed threshold, best k=2 | 97.63% | 4.73% | 0.00% | 2.00 | 0.853 |
| **hysteresis (hand-tuned)** | **98.67%** | 2.67% | 0.00% | **1.50** | **0.908** |

### This reframes the research question

**A three-parameter hand-tuned rule already matches the all-chunks accuracy
(98.67% vs 98.68%) using 1.50 chunks instead of 5 — 70% less audio.** That is
precisely the outcome the project hypothesised RL would deliver, achieved with
no learning at all.

So the honest question for Phase 7 is no longer "can an adaptive policy beat a
fixed threshold?" — that is now demonstrated and cheap. It is **"can a learned
policy beat a hand-tuned hysteresis rule?"** If PPO merely matches it, the
correct conclusion is that RL is unnecessary for this problem at this scale,
and that is a legitimate finding worth reporting rather than hiding.

How the adaptive rule spends its budget: 80.9% of episodes decided on one
chunk, 8.5% run to five.

Also note the all-chunks policy has the *second worst* reward of the sensible
policies (0.724) despite the best accuracy — five chunks costs −0.25 against
−0.05 for one. The energy term is doing real work, exactly as intended.

FRR of 0.00% for three policies is genuine (zero false rejects out of 200) but
sits at the resolution floor: with 200 genuine trials the smallest measurable
non-zero FRR is 0.5%.

## Phase 7 result (2026-09-07): the learned policy

```
python -m src.p7_train              three seeds x 200k timesteps  (~16 min)
python -m src.p7_eval               score them on the held-out pool
python -m src.p7_eval --self-test   prove the collapse detector fires
python -m src.p7_analysis           what the learned policy actually does
python -m src.demo                  the full comparison table
```

PPO from Stable-Baselines3, defaults untuned, seeds 11/22/33 at 200,000
timesteps each. Training samples ~50% genuine episodes; evaluation uses the
realistic 6.2%-genuine held-out pool. That mismatch is deliberate — training at
the evaluation prevalence would reward "always reject" heavily enough that the
policy might never learn anything else — so training `ep_rew_mean` and
evaluation reward are **not** comparable numbers.

### Four-way comparison, 3200 held-out episodes, 10 unseen speakers

| Policy | bal. acc | FAR | FRR | chunks | reward |
|---|---|---|---|---|---|
| always reject | 50.00% | 0.00% | 100.00% | 1.000 | −0.550 |
| fixed, first chunk only | 94.55% | 10.40% | 0.50% | 1.000 | 0.838 |
| fixed, all 5 chunks | 98.68% | 2.63% | 0.00% | 5.000 | 0.724 |
| fixed, best k=2 | 97.63% | 4.73% | 0.00% | 2.000 | 0.853 |
| hysteresis (hand-tuned) | 98.67% | 2.67% | 0.00% | 1.497 | 0.908 |
| **PPO (mean of 3 seeds)** | **98.90 ±0.25%** | **2.20%** | **0.00%** | **1.161 ±0.029** | **0.922 ±0.004** |

No collapse warnings fired on any seed. Every seed ran exactly 3200 episodes,
asserted.

### What the result supports, and what it does not

**The efficiency win is real.** 1.161 vs 1.497 chunks is a 0.34 gap against a
seed spread of 0.029 — about twelve standard deviations. PPO uses 77% less
audio than always-listening and 22% less than the hand-tuned rule.

**The accuracy win is not.** 98.90% vs 98.67% is 0.23 points against a seed
spread of 0.252 — inside one standard deviation. **Seed 22 scored 98.62%,
below the hand-tuned rule.** One run in three lost on accuracy. The defensible
claim is that PPO *matched* the hand-tuned accuracy while spending less audio,
not that it beat it.

### PPO rediscovered the hand-tuned rule's structure

Sweeping the whole observation space (`p7_decision_boundaries.png`), all three
seeds converged to a monotone two-threshold rule — reject below, accept above,
request in between — which is exactly the form the hysteresis baseline encodes
by hand. PPO was never given that structure.

Thresholds after one chunk, where ~87% of episodes end:

| Policy | rejects below | accepts above |
|---|---|---|
| PPO seed 11 | +0.185 | +0.340 |
| PPO seed 22 | +0.195 | +0.317 |
| PPO seed 33 | +0.193 | +0.340 |
| hysteresis (hand-tuned) | +0.167 | +0.345 |

### The mechanism behind the saving

Width of the "request more audio" band, by chunks already heard:

| Policy | k=1 | k=2 | k=3 | k=4 | k=5 |
|---|---|---|---|---|---|
| PPO seed 11 | 0.153 | 0.103 | 0.040 | 0.000 | 0.000 |
| PPO seed 22 | 0.120 | 0.060 | 0.000 | 0.000 | 0.000 |
| PPO seed 33 | 0.145 | 0.095 | 0.030 | 0.000 | 0.000 |
| hysteresis (hand-tuned) | 0.175 | 0.175 | 0.175 | 0.175 | 0.000 |

**This is the finding.** The hand-tuned rule holds one undecided band at every
k, because three constants cannot express anything else. PPO *narrows* its band
as evidence accumulates and closes it entirely by k=3 or k=4 — it stops paying
for audio once it already has some. That behaviour is not available to the
baseline's functional form at all, which is why the learned policy wins on cost
rather than on accuracy.

### Agreement with the hand-tuned rule

| | mean across seeds |
|---|---|
| Same final decision | **98.73%** |
| Same number of chunks | **84.23%** |

The two policies almost always reach the same verdict; they differ in how long
they take to get there. **Across all 3200 episodes and all three seeds, PPO
never once listened longer than the hand-tuned rule** — the chunk saving is a
strict dominance, not an average that hides a trade.

Outputs: `results/tables/p7_ppo_eval.csv`, `p7_agreement.csv`,
`p7_decision_bands.csv`, `p7_request_band_widths.csv`;
`results/figures/p7_decision_boundaries.png`, `p7_learning_curves.png`.

### Caveats for the write-up

- **FRR = 0.00% is at the resolution floor.** Zero false rejects out of 200
  genuine trials is real, but the smallest measurable non-zero FRR with 200
  trials is 0.5%. Three policies now sit at 0.00% and cannot be told apart on
  FRR at this sample size.
- **The reward margin is small in absolute terms.** 0.922 vs 0.908 is 0.014,
  defensible at 3.5 seed-std but worth stating plainly rather than inflating.
- **The hand-tuned baseline was tuned fairly.** Refining its grid search from
  26x26 to 201x201 improved its *training* reward (0.8848 → 0.8925) but made
  its held-out reward slightly *worse* (0.9080 → 0.9044), so PPO's advantage is
  not an artefact of giving the baseline a smaller tuning budget.
- **Both policies were tuned against the same objective.** Fixed thresholds
  maximise the environment's own asymmetric reward, not EER. Giving them EER
  thresholds would have them optimising a different objective and PPO would win
  by construction.

## Phase 7c (2026-09-12): removing the feature-count confound

```
python -m src.p7c_perk_baseline     tune and evaluate the per-chunk rule
python -m src.demo                  the comparison table, now with both baselines
python -m src.p7_analysis           five-panel boundary figure, extended band table
```

### The confound

The observation vector contains `obs[3]`, chunks used / MAX_CHUNKS. **PPO can
see the chunk index; the hysteresis rule cannot** — it is three constants
applied identically at every k, structurally unable to vary along that axis no
matter how well tuned. So part of the Phase 7 result was measuring *four
features versus three*, not *learned versus hand-tuned*.

Phase 7c gives a hand-tuned rule the same information: one reject and one
accept threshold **per chunk index**, tuned by grid search on the training pool
only, at the same 26-per-axis resolution hysteresis got
(`policies.HYSTERESIS_N_GRID`, promoted from a bare default so both policies
provably share it).

### Tuned thresholds

| chunks heard | reject below | accept above | request band | train episodes resolved |
|---|---|---|---|---|
| 1 | 0.1242 | 0.3447 | 0.2205 | 10,398 |
| 2 | 0.1683 | 0.3447 | 0.1764 | 2,425 |
| 3 | 0.2124 | 0.3006 | 0.0882 | 1,034 |
| 4 | 0.2124 | 0.2565 | 0.0441 | 249 |
| 5 | −0.3167 † | 0.2565 | 0.0000 | 294 |

**† The k=5 reject threshold is not identifiable.** At the final chunk the
environment forces a request into a reject, so the request band is empty and
only the accept threshold has any effect. Every value at or below the lowest
running mean occurring at that chunk produces byte-identical behaviour; the
tuner returns an arbitrary member of that equivalence class. Read it as "some
value low enough to be inert", not as a fitted constant. The rule therefore has
**10 constants but 9 that can change its behaviour**, and the k=5 search is
one-dimensional.

### Result: the gap does not close

| Policy | bal. acc | FAR | FRR | chunks | reward |
|---|---|---|---|---|---|
| hysteresis (hand-tuned, 3 constants) | 98.67% | 2.67% | 0.00% | 1.497 | 0.908 |
| per-chunk (hand-tuned, 10 constants) | 98.58% | 2.83% | 0.00% | **1.553** | 0.905 |
| PPO (mean of 3 seeds) | 98.90 ±0.25% | 2.20% | 0.00% | **1.161 ±0.029** | 0.922 ±0.004 |

This is PRD §7's second outcome. Giving the hand-tuned rule the chunk index did
**not** buy the audio saving — it landed at 1.553 chunks against PPO's 1.161.
The Phase 7 result was therefore not merely "four features versus three", and
the claim strengthens: PPO extracts something from the score statistics that
exhaustive grid search over the same inputs, on the same data, at the same
resolution, does not.

### On the training/held-out difference

The 10-constant rule beats the 3-constant one on **training** reward
(+0.8883 vs +0.8848) — as it must, since it strictly contains hysteresis as a
special case, which confirms the search is not handicapped. On **held-out** data
it is marginally behind (0.905 vs 0.908 reward; 1.553 vs 1.497 chunks).

That difference is too small to attribute confidently. Both are deterministic
policies scored once on one fixed pool, so there is no spread estimate to
compare it against, and 200 genuine trials put the FRR resolution floor at 0.5%.
The honest reading is **"the extra parameters bought no measurable held-out
benefit"**, not a demonstrated overfitting effect.

### Request-band width by chunks heard

| Policy | k=1 | k=2 | k=3 | k=4 | k=5 |
|---|---|---|---|---|---|
| PPO seed 11 | 0.153 | 0.103 | 0.040 | 0.000 | 0.000 |
| PPO seed 22 | 0.120 | 0.060 | 0.000 | 0.000 | 0.000 |
| PPO seed 33 | 0.145 | 0.095 | 0.030 | 0.000 | 0.000 |
| per-chunk (10 constants) | 0.220 | 0.175 | 0.090 | 0.045 | 0.000 |
| hysteresis (3 constants) | 0.175 | 0.175 | 0.175 | 0.175 | 0.000 |

The narrowing shape **is** reachable by hand once the rule can see the chunk
index — the per-chunk rule finds it too. What differs is where each policy
opens: PPO's k=1 band is 0.120–0.153 wide, the per-chunk rule's is 0.220. Since
~87% of episodes end at k=1, that opening width is most of the cost difference.
The mechanism is available to a hand-tuned rule; choosing it well is not.

### Agreement and strict dominance

| PPO vs | same decision | same chunk count |
|---|---|---|
| hysteresis (3 constants) | 98.73% | 84.23% |
| per-chunk (10 constants) | 98.61% | 70.91% |

**Strict dominance holds against both baselines.** Across 3200 episodes × 3
seeds = 9,600 comparisons, PPO listened longer than the hysteresis rule on **0**
episodes, and longer than the per-chunk rule on **0** episodes. The audio saving
is a strict dominance, not an average concealing a trade.

### A note on the tuning procedure

The PRD specifies backward induction over the chunk index and calls it exact.
It is the right procedure, but "exact" overstates it: `(k, running mean)` is not
a sufficient statistic for the future (earlier chunk scores carry speaker
information the mean does not summarise), and each step's thresholds are
optimised against the whole pool rather than against the episodes that actually
reach that step.

`p7c_perk_baseline` therefore also runs a survivor-conditioned variant, which
re-optimises each step against the episodes that really reach it and repeats.
**It does not converge — it enters a 2-cycle**, alternating between training
rewards +0.8783 and +0.8931, because each pass changes which episodes reach each
step, which changes the objective, which moves the thresholds back. No
self-consistent fixed point exists for this policy class on this data. The
single backward pass is therefore the well-defined choice rather than merely the
cheaper one, and it is what the reported row uses.

## Phase 8 result (2026-09-12): parameter accounting

```
python -m src.p8_params                 full accounting (~40 s, includes timing)
python -m src.p8_params --no-latency    skip the timing runs
```

### The asymmetry

### Two encoder counts, and which one matters

| Encoder component | Parameters | Ships? |
|---|---|---|
| Checkpoint total (the downloaded file) | 22,150,912 | — |
| — **inference backbone** (`ECAPA_TDNN`) | **20,767,552** | **yes** |
| — classifier (VoxCeleb speaker-ID head) | 1,383,360 | **no** |

The 1,383,360 difference is **entirely the classifier**: a single 7205 × 192
weight matrix, one row per VoxCeleb training speaker, left over from pretraining
the encoder as a speaker-ID task. Verification never uses it. That is measured,
not assumed — hooking every module during a real `embed_one()` call, the only
inference path this project has:

```
    module                type                        params   at inference
    compute_features      Fbank                            0      1 call(s)
    mean_var_norm         InputNormalization               0      1 call(s)
    embedding_model       ECAPA_TDNN              20,767,552      1 call(s)
    mean_var_norm_emb     InputNormalization               0     NOT CALLED
    classifier            Classifier               1,383,360     NOT CALLED
                                                ------------
    checkpoint total                              22,150,912
```

`20,767,552 + 1,383,360 = 22,150,912` — exact, no residual. **Every budget,
memory and compression figure below uses the backbone**, because that is what a
device would carry.

### The asymmetry

| Component | Parameters | Trainable | vs 1M budget |
|---|---|---|---|
| ECAPA inference backbone | **20,767,552** | 0 | **20.77× over** |
| PPO policy (per seed) | **9,220** | 9,220 | 0.92% of it |
| hysteresis (hand-tuned) | 3 | 0 | — |
| per-chunk (hand-tuned) | 10 | 0 | — |

The learned policy is **2,252× smaller** than the backbone it sits on. Almost
half the backbone's weight is in a single layer: `mfa.conv` holds 9,440,256
parameters, **45.5%** of it. Compression work belongs there and nowhere else —
shrinking the policy is arithmetically pointless.

### The budget depends entirely on which reading applies

| Reading | Counted | Verdict |
|---|---|---|
| A: trained components only | 9,220 | **within budget** (0.92%) |
| B: everything shipped on device | 20,776,772 | **20.78× over** |

Reading B is backbone (20,767,552) + policy (9,220). The classifier is excluded:
it is in the downloaded checkpoint but never runs, so it would not ship.

The two differ by a factor of **2,253**. This is the first question for Farhad,
and no amount of work on the policy changes reading B.

### Memory — why "count or ceiling" is a real question

| Precision | Encoder | Policy | Total |
|---|---|---|---|
| float32 | 83.1 MB | 36.9 KB | 83.1 MB |
| float16 | 41.5 MB | 18.4 KB | 41.6 MB |
| int8 | 20.8 MB | 9.2 KB | 20.8 MB |

(Encoder column is the inference backbone, 20,767,552 parameters.)

INT8 cuts the footprint 4× while leaving the parameter *count* untouched. If the
budget is a memory ceiling, quantisation is most of the answer; if it is a
parameter count, quantisation buys nothing at all.

### Compute, measured on this machine (CPU)

| | MACs | Latency (indicative) |
|---|---|---|
| Encoder, one 1 s chunk | **1,895 M** | ~110–160 ms |
| Policy, one decision | **4.5 K** | ~0.3–0.6 ms |

MACs are deterministic; **latency is not** — repeated runs on this machine gave
medians between 110 and 160 ms depending on load. Quote MACs; treat latency as
an order of magnitude only.

The policy costs **417,000× fewer MACs** than a single encoder call. Deciding
whether to listen is free; listening is what costs. Which makes the Phase 7
result a compute result:

| Policy | chunks | MACs per attempt |
|---|---|---|
| fixed threshold, all 5 chunks | 5.000 | 9,475 M |
| hysteresis (3 constants) | 1.497 | 2,837 M |
| per-chunk (10 constants) | 1.553 | 2,943 M |
| **PPO (mean of 3 seeds)** | **1.161** | **2,200 M** |

PPO cuts encoder compute per verification by **77%** against always-listening
and **22%** against the three-constant rule.

MACs count Conv1d and Linear only, so treat them as a close lower bound —
BatchNorm, activations and pooling are elementwise and comparatively cheap.

### What would fit under 1M

ECAPA-TDNN instantiated at reduced channel width and counted on this machine,
**not cited from literature**. The shipped checkpoint uses
`channels [1024, 1024, 1024, 1024, 3072]` — *not* the `ECAPA_TDNN` constructor
default of `[512, …, 1536]`, which is 3.7× smaller and would have anchored this
sweep to a model we do not use. Rebuilding at scale 1.0 reproduces 20,767,552
parameters exactly, matching the **inference backbone** — not the full
checkpoint, since the classifier is not part of what a replacement encoder would
replace.

| Scale | Channels | Parameters | vs 1M | Fits |
|---|---|---|---|---|
| 1.000 | [1024, 1024, 1024, 1024, 3072] | 20,767,552 | 20.77× | no |
| 0.750 | [768, 768, 768, 768, 2304] | 11,990,688 | 11.99× | no |
| 0.500 | [512, 512, 512, 512, 1536] | 5,603,840 | 5.60× | no |
| 0.375 | [384, 384, 384, 384, 1152] | 3,306,672 | 3.31× | no |
| 0.250 | [256, 256, 256, 256, 768] | 1,607,008 | 1.61× | no |
| **0.188** | **[192, 192, 192, 192, 576]** | **981,240** | **0.98×** | **yes** |
| 0.125 | [128, 128, 128, 128, 384] | 504,848 | 0.50× | yes |

The widest configuration that fits is scale 0.188 — **981,240 parameters,
roughly 21× smaller** than the backbone that ships today. These are untrained; the open
question is what accuracy survives at that width, and that is the natural next
experiment.

Width reduction is one option among several. Others, in rough order of effort:
INT8 quantisation (4× memory, no parameter change), knowledge distillation from
this encoder into a narrow student, and architectures designed for the
constraint rather than scaled down into it. **Choose between them on
parameters, MACs per second and measured latency together** — the three tables
above — rather than on architecture family.

Outputs: `results/tables/p8_parameter_budget.csv`, `p8_encoder_breakdown.csv`,
`p8_compute_cost.csv`, `p8_encoder_variants.csv`.
