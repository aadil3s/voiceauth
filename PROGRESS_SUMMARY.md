# RL Voice Authentication — Progress Summary

**Aadil Shah, INFO3017** · Updated 12 September 2026
**Status: all eight phases complete.**

---

## 1. What the system is

A three-layer speaker verification pipeline. Only the top layer is trained.

```
  audio ──► [ frozen ECAPA encoder ] ──► embedding (192 numbers)
           20,767,552 params (backbone)          │
                0 trainable                      ▼
                                    cosine similarity vs the
                                     enrolled template
                                                 │
                                                 ▼
                       [ policy ]  accept / reject / listen longer
                        9,220 params (PPO)  or  3 constants (hand-tuned)
```

**Research question.** Listening longer is more accurate but costs battery.
Can a learned policy decide when it has heard enough — matching the accuracy of
always listening, while usually spending less?

**Answer: yes, and the saving is large — but it is an *efficiency* result, not
an accuracy one.**

---

## 2. Headline results

### The baseline verifier (Phase 4) — the priority deliverable

30 enrolled speakers from LibriSpeech `dev-clean`, 50 impostor speakers, all
speaker-disjoint.

| Duration | median EER | IQR | range | pooled EER |
|---|---|---|---|---|
| 5 s | 0.00% | 0.00–0.00 | 0.00–0.70 | **0.50%** |
| 1 s | 1.95% | 0.82–5.00 | 0.00–15.00 | **4.17%** |

**FRR at fixed FAR** — the table that answers "near-zero false negatives, at
what FAR?":

| Target FAR | FRR at 5 s | FRR at 1 s |
|---|---|---|
| 1% | 0.17% | 9.00% |
| 0.1% | 1.33% | **22.67%** |
| 0.01% | *unmeasurable* | *unmeasurable* |

At 1 s, demanding FAR = 0.1% rejects nearly a quarter of legitimate attempts.

### The policy comparison (Phases 7 and 7c)

3200 held-out episodes, 10 speakers no policy has ever seen.

| Policy | bal. acc | FAR | FRR | chunks | reward |
|---|---|---|---|---|---|
| always reject | 50.00% | 0.00% | 100.00% | 1.000 | −0.550 |
| fixed, first chunk only | 94.55% | 10.40% | 0.50% | 1.000 | 0.838 |
| fixed, all 5 chunks | 98.68% | 2.63% | 0.00% | 5.000 | 0.724 |
| fixed, best k=2 | 97.63% | 4.73% | 0.00% | 2.000 | 0.853 |
| hysteresis (hand-tuned, 3 constants) | 98.67% | 2.67% | 0.00% | 1.497 | 0.908 |
| per-chunk (hand-tuned, 10 constants) | 98.58% | 2.83% | 0.00% | 1.553 | 0.905 |
| **PPO (mean of 3 seeds)** | **98.90 ±0.25%** | **2.20%** | **0.00%** | **1.161 ±0.029** | **0.922 ±0.004** |

### The parameter budget (Phase 8)

| Component | Parameters | vs 1M budget |
|---|---|---|
| ECAPA **inference backbone** (what ships) | 20,767,552 | **20.77× over** |
| PPO policy | 9,220 | 0.92% of it |

The downloaded checkpoint totals 22,150,912; the extra 1,383,360 is a classifier
that never runs at verification. See §4.4 — the two must not be conflated.

---

## 3. What can and cannot be claimed

**Can be claimed.** PPO matched the hand-tuned rule's accuracy while using
**1.161 chunks against 1.497** — a 0.34 gap against a seed spread of 0.029,
about twelve standard deviations. Against always-listening it uses 77% less
audio. Across 3200 episodes × 3 seeds it **never once listened longer** than
either hand-tuned baseline: strict dominance, not an average hiding a trade.

**Cannot be claimed.** The accuracy difference is 0.23 points against a seed
spread of 0.252 — inside one standard deviation, and **seed 22 scored 98.62%,
below the hand-tuned rule**. The honest headline is *matched accuracy at lower
audio cost*, never "beat on accuracy".

---

## 4. The four findings worth presenting

### 4.1 PPO rediscovered the hand-tuned rule's structure

Sweeping the whole observation space, all three seeds converged to a monotone
two-threshold rule — reject below, accept above, request in between — which is
exactly the form the hysteresis baseline encodes by hand. PPO was never given
that structure.

| Policy | rejects below | accepts above |
|---|---|---|
| PPO seed 11 | +0.185 | +0.340 |
| PPO seed 22 | +0.195 | +0.317 |
| PPO seed 33 | +0.193 | +0.340 |
| hysteresis | +0.167 | +0.345 |

### 4.2 The mechanism: a narrowing undecided band

Width of the "request more audio" band as evidence accumulates:

| Policy | k=1 | k=2 | k=3 | k=4 |
|---|---|---|---|---|
| PPO seed 11 | 0.153 | 0.103 | 0.040 | 0.000 |
| per-chunk (10 constants) | 0.220 | 0.175 | 0.090 | 0.045 |
| hysteresis (3 constants) | 0.175 | 0.175 | 0.175 | 0.175 |

Three constants cannot vary with chunk index at all. PPO narrows its band and
closes it by k=3–4, so it stops paying for audio once it already has some.

### 4.3 The confound was tested and did not explain the result

The observation includes the chunk index, which PPO can see and the
three-constant rule cannot — so part of Phase 7 risked measuring *four features
versus three*. Phase 7c gave a hand-tuned rule the same information (10
constants, one threshold pair per chunk, exhaustive grid search on training data
at the same resolution).

**It did not close the gap: 1.553 chunks against PPO's 1.161.** The narrowing
shape *is* reachable by hand, but the per-chunk rule opens much wider at k=1
(0.220 vs 0.120–0.153), and ~87% of episodes end at k=1. The mechanism is
available to a hand-tuned rule; choosing it well is not. This strengthens the
claim rather than weakening it.

### 4.4 The budget question is decisive, and unresolved

**First, two encoder counts that must not be conflated.**

| Encoder component | Parameters | Ships? |
|---|---|---|
| Checkpoint total (the downloaded file) | 22,150,912 | — |
| — **inference backbone** (`ECAPA_TDNN`) | **20,767,552** | **yes** |
| — classifier (VoxCeleb speaker-ID head) | 1,383,360 | **no** |

The 1,383,360 difference is **entirely the classifier**: a single 7205 × 192
weight matrix, one row per VoxCeleb training speaker, left from pretraining the
encoder as a speaker-ID task. `20,767,552 + 1,383,360 = 22,150,912` — exact, no
residual.

It plays no part in verification. That is measured, not asserted — hooking every
module during a real `embed_one()` call, the only inference path this project
has:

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

**All budget, memory and compression figures in this document use the
20,767,552 backbone**, because that is what a device would carry.

**Now the budget.**

| Reading | Counted | Verdict |
|---|---|---|
| A: trained components only | 9,220 | **within budget** |
| B: everything shipped on device | 20,776,772 | **20.78× over** |

Reading B is backbone + policy; the classifier is excluded because it does not
ship. The two readings differ by a factor of **2,253**. No work on the policy
changes reading B. **45.5%** of the backbone sits in one layer (`mfa.conv`,
9,440,256 parameters), so compression work belongs there and nowhere else.

---

## 5. Compute, not just parameters

Measured on this machine (CPU):

| | MACs | Latency (indicative) |
|---|---|---|
| Encoder, one 1 s chunk | **1,895 M** | ~110–160 ms |
| Policy, one decision | **4.5 K** | ~0.3–0.6 ms |

MACs are deterministic and reproducible; **latency is not** — it varied between
110 and 160 ms across repeated runs on this machine depending on load, so quote
MACs as the figure and latency only as an order of magnitude.

The policy costs **417,000× fewer MACs** than one encoder call. Deciding whether
to listen is free; listening is what costs. So the Phase 7 result is a compute
result:

| Policy | chunks | MACs per attempt |
|---|---|---|
| all 5 chunks | 5.000 | 9,475 M |
| hysteresis | 1.497 | 2,837 M |
| **PPO** | **1.161** | **2,200 M** |

Memory (inference backbone): 83.1 MB at fp32, **20.8 MB at INT8** — with the
parameter *count* unchanged. That is exactly why "is 1M a count or a memory ceiling?" matters.

### What would fit under 1M

ECAPA instantiated at reduced width and counted on this machine, not cited from
literature. Rebuilding at scale 1.0 reproduces 20,767,552 parameters exactly,
confirming the sweep is anchored to the **inference backbone** — not the full
checkpoint, since the classifier is not part of what a replacement encoder would
replace.

| Scale | Channels | Parameters | Fits |
|---|---|---|---|
| 1.000 | [1024, …, 3072] | 20,767,552 | no |
| 0.250 | [256, …, 768] | 1,607,008 | no |
| **0.188** | **[192, …, 576]** | **981,240** | **yes** |
| 0.125 | [128, …, 384] | 504,848 | yes |

Widest that fits: **0.188× width, ~21× smaller than the backbone**. Untrained — what accuracy
survives is the natural next experiment.

---

## 6. Design changes made along the way

**Enrolment moved from personal recordings to LibriSpeech (24 Aug).** The
original plan enrolled one speaker from own-voice recordings. Dropped, for two
reasons: it removes the recording-condition confound (personal audio and
LibriSpeech differ in microphone and room, so some apparent separation would
have been equipment rather than voice), and it allows 30 enrolled speakers
instead of 1 — giving a *distribution* of EER, which is the finding a
one-speaker study cannot produce. `src/p2_record.py` still works but is unused.
No personal audio was ever recorded; `data/personal/` holds 0 files.

**A fourth baseline was added.** Phase 5 found the EER curve flattens at 3
chunks (pooled 4.17 / 1.70 / 1.00 / 1.00 / 1.02 for k=1..5), so "always use
k=3" already matches all-chunks accuracy at 60% of the cost with no learning.
Comparing only against k=1 and k=5 would have credited the policy with beating a
straw man.

**Fixed baselines are tuned on the same objective as PPO.** The reward is
asymmetric (false reject −2.0, false accept −1.0), so its optimal threshold is
deliberately permissive and nowhere near the EER threshold. Giving the baselines
EER thresholds would have had them optimising a different objective, and RL
would have "won" by construction.

---

## 7. Honesty notes for the write-up

- **Raw accuracy is misleading here.** The eval pool is 6.2% genuine, so
  "always reject" scores 93.75% while being useless. Report balanced accuracy.
- **FAR = 0.01% is unmeasurable.** With 1000 impostors the resolution floor is
  0.1%; a threshold showing "0 false accepts in 1000" is consistent with a true
  FAR anywhere from 0% to ~0.3%. Reported as `unmeasurable`, not as a number.
  Measuring it honestly needs ~10× more impostors.
- **FRR = 0.00% sits at the resolution floor.** Real (0 of 200 genuine trials)
  but the smallest measurable non-zero FRR is 0.5%; three policies tie there.
- **5 s is saturated.** 27 of 30 speakers hit exactly 0.00% EER — a ceiling from
  clean audiobook speech, not a result. The pooled 0.50% is more trustworthy.
- **Per-speaker and pooled EER measure different systems.** Per-speaker assumes
  each user gets a calibrated threshold; pooled assumes one global threshold.
  Real devices ship global. The gap is the price of not calibrating per user.
- **A possible demographic gap, not established.** At 1 s, female speakers had
  median EER 4.20% vs 1.40% for male, and 4 of the 5 worst were female — but
  Mann-Whitney gives p = 0.056 at n=15+15. Worth following up, not claiming.
- **A chunk-position effect with no explanation.** Chunk 1 scores lower than
  chunks 2–5 for genuine trials (0.481 vs ~0.55) while impostor scores stay
  flat. The obvious explanation, leading silence, was tested and rejected —
  chunk 1 is the *loudest* chunk on average.
- **The per-chunk baseline's extra parameters bought no measurable held-out
  benefit** (0.905 vs 0.908 reward). Too small to attribute: both are
  deterministic policies scored once on one fixed pool, so there is no spread to
  compare against. Not a demonstrated overfitting effect.
- **The k=5 reject threshold is unidentifiable.** At the final chunk a request
  is forced to reject, so only the accept threshold has any effect; the tuner
  returns an arbitrary value from an equivalence class. 10 constants, 9 that can
  change behaviour.
- **Backward induction is not strictly "exact".** `(k, running mean)` is not a
  sufficient statistic for the future. The survivor-conditioned alternative was
  built and **does not converge — it enters a 2-cycle**, so no self-consistent
  optimum exists and the single backward pass is the well-defined choice.

---

## 8. Verification

Nothing in this project reports a number that has not been checked.

| Check | Result |
|---|---|
| Leak detectors (`test_splits`) | **5/5** — deliberately corrupts splits four ways and fails if undetected |
| Environment reward paths (`test_env`) | **36/36** — every reward path hand-computed, plus Gymnasium API conformance |
| Collapse detector (`p7_eval --self-test`) | **4/4** — fires on three degenerate policies, silent on a healthy one |
| Metrics module | Validated on five known-answer cases before use |
| Speaker disjointness | 0 overlap, asserted at build and every load |
| Reproducibility | Every table diff-identical across reruns |
| Encoder frozen | 0 trainable parameters, asserted at every use |
| Phase 8 anchoring | Rebuilt encoder matches the loaded inference backbone exactly (20,767,552) |
| Phase 8 classifier exclusion | Hook trace over a real `embed_one()`: classifier 0 calls |

---

## 9. Questions for Farhad

1. **Does the 1M budget cover the frozen encoder, or only trained components?**
   Under reading A (trained components only) the project counts **9,220** and is
   comfortably inside — 0.92% of the budget. Under reading B (everything that
   ships) it counts **20,776,772**, which is **20.77× over**, and only encoder
   work can fix it. The two differ by a factor of **2,253**. Note this uses the
   inference backbone of 20,767,552, not the 22,150,912 checkpoint total: the
   1,383,360-parameter classifier never runs and would not ship.
2. **Is 1M a parameter count or a memory ceiling?** INT8 changes the answer by
   4× (83.1 MB → 20.8 MB) without changing the count at all.
3. **Near-zero FNR at what FAR?** The 0.01% operating point cannot be measured
   with 1000 impostors. Measuring it needs ~10× more.
4. **Is the RL framing still right?** A three-constant rule reaches within 0.014
   reward of PPO. The learned policy's advantage is real and strictly dominant
   on audio cost, but modest — and worth weighing against the cost of shipping a
   learned component. Scale matters here: the policy is 9,220 parameters against
   a 20,767,552-parameter backbone, so it is **0.04% of what ships**. Whatever is
   decided about the RL layer barely moves the budget; the encoder decides it.
5. **Ethics approval** for voice collection remains outstanding. Not currently
   blocking, since no personal audio is used, but it blocks any return to
   own-voice or multi-speaker recording.

---

## 10. Limitations

- **LibriSpeech is clean read speech.** Studio-quality audiobook narration. Real
  wearable audio is noisier, more spontaneous and further from the microphone.
  These numbers are an optimistic ceiling.
- **20 genuine trials per speaker** puts the per-speaker FRR floor at 5%.
- **No personal or wearable audio.** The watch microphone question is untested.
- **Impostors span two LibriSpeech subsets** (10 `dev-clean` + 40
  `train-clean-100`), both clean but not one homogeneous pool.
- **The encoder is 20.8× over budget** (inference backbone, 20,767,552
  parameters) and untouched — deliberately, per the build plan's instruction not
  to attempt the swap yet.

---

## 11. Running it

```
cd "path/to/voiceauth"
.venv\Scripts\python.exe -m src.demo          full comparison table, ~8 s
.venv\Scripts\python.exe -m src.p4_baseline   the priority deliverable
.venv\Scripts\python.exe -m src.p8_params     parameter and compute accounting
```

`GUIDE.md` has a step-by-step walkthrough of every phase with expected runtimes
and outputs. `README.md` has the full result sections. All results are in
`results/tables/` and `results/figures/`.

**Privacy:** no git repository exists, nothing can be pushed, and
`data/personal/` holds 0 files. Everything ran locally; the only network use was
a one-time model-weights and corpus download.
