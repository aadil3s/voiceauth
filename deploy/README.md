# deploy/

Offline work for the on-device deployment phase: exporting the Phase 1-8 models
to ONNX, compressing them, and checking that compression has not quietly broken
anything.

Nothing in here modifies the Phase 1-8 research code. It imports `src/` read
only, so the LibriSpeech results stay exactly as published.

The Android app itself lives in a separate repository, `F:\1. Research\voiceauth-android`.

## Setup

The deployment work needs three packages on top of `requirements.txt`:

```
.venv\Scripts\python.exe -m pip install -r deploy\requirements-deploy.txt
```

- **onnx** is the file format and its graph checker.
- **onnxruntime** runs an ONNX model on the desktop, which is how exports are
  checked against PyTorch.
- **onnxconverter-common** provides the fp16 conversion used in Phase 1.

`onnxscript` is pulled in as a dependency and is required: PyTorch's modern ONNX
exporter will not run without it.

## What is here

| File | What it does |
|---|---|
| `inspect_features.py` | Reads the real feature settings off the live encoder |
| `export_encoder.py` | Tries the PRD option A export and reports what happened |
| `FEATURES.md` | The feature specification, written from the above |
| `export_models.py` | Exports the shipping encoder and the PPO policies, proves parity (steps 2, 3) |
| `quantize.py` | Builds the fp16 and int8 encoders and records their sizes (steps 4, 5) |
| `evaluate_precision.py` | Re-runs the LibriSpeech evaluation for each precision (step 6) |
| `make_reference.py` | Writes the 10-clip reference set for the Android parity test (step 7) |
| `export_baselines.py` | Phase 4: the hand-tuned rule's constants and the observation contract for the app |
| `noise.py` | Phase 5: noise mixing at a set SNR, and the app's filter (reference for its Java port) |
| `noise_eval.py` | Phase 5: EER and policy results per noise option and SNR, with DEMAND noise |
| `pull_personal.py` | Copies the app's personal result CSVs off the device into `results/personal/` (gitignored) |
| `pull_benchmark.py` | Copies the app's Benchmark results off the device into `results/benchmarks/` and summarises them |
| `enrolment_experiment.py` | Analyses the own-voice enrolment experiment (3/5/10 samples, one session vs several) and the live verifications |
| `test_deploy.py` | Checks every shippable model against the research code |
| `reference/` | JSON records of every measurement, for the write-up |
| `models/` | Exported ONNX files. Gitignored, regenerate with the scripts |

Run order:

```
python -m deploy.inspect_features     about 30 s
python -m deploy.export_encoder       about 4 min
python -m deploy.export_models        about 5 min
python -m deploy.quantize             about 1 min
python -m deploy.test_deploy          about 2 min
python -m deploy.evaluate_precision   about 25 min (embeddings cached after)
python -m deploy.make_reference       about 1 min
python -m deploy.export_baselines     about 1 min
python -m deploy.noise                seconds (writes the filter reference)
python -m deploy.noise_eval           about 70 min (needs data/noise/demand)
```

## Two concepts, briefly

**ONNX.** A portable file format for a trained network. Rather than shipping
Python and PyTorch to a watch, the model is recorded once as a graph of
mathematical operations plus its weights, and a small runtime on the device
replays that graph. Exporting means running the model once while PyTorch watches
which operations it performs, then writing that recording out.

**Quantisation.** The weights are stored as 32-bit floating point numbers. Most
of that precision is not needed for inference, so they can be re-stored as
16-bit floats (half the size) or 8-bit integers (a quarter), trading a small
amount of accuracy for a much smaller file. Phase 1 measures what that trade
actually costs on LibriSpeech rather than assuming it is negligible.

## Phase 1 step 1 result: option A works

The PRD offered two ways to handle feature extraction:

- **A.** one ONNX file, raw audio in, embedding out
- **B.** the filterbank reimplemented in Java, ONNX for the encoder alone

**Option A succeeded and is the recommendation.** One file takes 16,000 floats
and returns a 192-dimensional L2-normalised embedding, with the mel filterbank,
the sentence normalisation, ECAPA-TDNN and the L2 normalisation all inside the
graph.

| Exporter | Opset | Result |
|---|---|---|
| TorchScript (`dynamo=False`) | 17 | Fails: `STFT does not currently support complex types` |
| dynamo (`dynamo=True`) | 17 | Works, 84.04 MB, min cosine 1.000000000 |
| dynamo (`dynamo=True`) | 20 | Works, 84.04 MB, min cosine 1.000000000 |

Max absolute difference against PyTorch was 5.394e-06, which clears the PRD's
Phase 1 bar of cosine above 0.999 by a wide margin. The graph contains 246
operators including one native ONNX `STFT`.

The 84.04 MB splits as a 0.61 MB graph file plus an 83.43 MB `.onnx.data`
side-car holding the weights, which is how the exporter stores large tensors by
default. That is fp32 and over the 60 MB budget, as the PRD expected. Compression
is Phase 1 steps 4 to 8.

### Three problems had to be solved to get there

The first two are not ONNX limitations at all. They are collisions between
SpeechBrain's optional-dependency machinery and PyTorch's exporter, and they are
written up here because the error messages point nowhere near the cause.

1. **`import torch.onnx` after speechbrain raises `ImportError: Lazy import of
   LazyModule(...k2_fsa) failed`.** Importing `torch.onnx` registers custom
   operators, and in doing so PyTorch calls `inspect.getmodule()`, which runs
   `hasattr(m, "__file__")` over everything in `sys.modules`. SpeechBrain puts
   placeholder "lazy" modules there for optional extras such as k2. Touching an
   attribute makes one attempt the real import, which raises `ImportError`, and
   `hasattr` only swallows `AttributeError`. Fix: import `torch.onnx` before
   anything pulls in speechbrain.

2. **The dynamo exporter hits the same thing again from deeper inside
   `torch.export`.** Fix: `prepare_for_export()` in `export_encoder.py` replaces
   every lazy placeholder that cannot import with an empty module. Five are
   replaced, all integrations this project does not use (k2, wordemb, spacy,
   flair, HuggingFace transformers).

3. **The old TorchScript exporter genuinely cannot express this model.**
   SpeechBrain's STFT calls `torch.stft(..., return_complex=True)`, and the
   TorchScript exporter has no symbolic rule for the complex-valued form. This
   is a real limitation and is why the dynamo exporter is required. It has been
   PyTorch's default since 2.9, so this is the normal path, not a workaround.

One deliberate substitution was made. SpeechBrain's `InputNormalization` module
carries running state and branches on its arguments, which does not export
cleanly, so it is replaced by the arithmetic it actually performs for
`norm_type="sentence", std_norm=False`: subtract the per-chunk mean of each mel
bin over time. `check_inline_norm()` verifies this against the real module on
every run, and the difference is 0.0 exactly.

### Why A rather than B

- Parity is already proven at 1.0 cosine. Option B would mean reimplementing the
  filterbank in Java and then trying to reach that same number, with the
  periodic Hamming window, the `center=True` padding and the 80 dB dynamic-range
  clamp each being a plausible place to diverge. See `FEATURES.md`.
- It removes a whole class of silent Android-versus-Python disagreement, which
  the PRD lists as a risk in section 8.
- It is less Java to write and less to explain in the thesis.

### The one risk carried forward

The graph uses the native ONNX `STFT` operator. The desktop ONNX Runtime
implements it, which is what the parity check above proves, but **it is not yet
confirmed that ONNX Runtime on Android implements it**. The full
`onnxruntime-android` package should, since it ships the complete CPU kernel
set; a reduced or ORT-format mobile build might not.

This is the first thing to check in Phase 2, before any other Android work. If
`STFT` turns out to be missing, the fallback is not option B: it is to replace
the STFT with an equivalent fixed matrix multiply (a precomputed 201x400 real
and imaginary DFT basis, which for a fixed 16,000-sample input is exact), and
keep everything else inside the graph. That keeps option A's parity guarantee.
Option B stays in reserve behind that.

## Phase 1 steps 2 to 5: the shipping models

`export_models.py` re-exports the encoder in the form the app needs: a batch
of one (torch.export pins ECAPA's batch axis, so it cannot be left dynamic,
and the app never batches), a dynamic length from 0.5 to 12 seconds (one file
for 1-second verification chunks and 5-second enrolment clips), and the
weights folded into the single `.onnx` file. The PPO policy ships as its
actor network alone: four floats in, three logits out, argmax to act. Seed 11
ships because it is the median seed on held-out balanced accuracy.

Parity on 20 held-out clips, each as five 1-second chunks and one 5-second
clip: worst cosine 0.9999991 against the research `FrozenSpeakerEncoder`. The
ONNX policies choose the same action as Stable-Baselines3 on 100,000
observations, for every seed.

| Encoder | Size | Cosine to fp32, 100 held-out chunks |
|---|---|---|
| fp32 | 84.05 MB | 1 |
| fp16 | 46.51 MB | mean 0.999997, worst 0.999935 |
| int8 (dynamic) | 21.87 MB | mean 0.992, worst 0.971 |

### fp16 needed three fixes, all found by measuring

The first fp16 model loaded and ran without complaint and returned embeddings
with cosine 0.964 to fp32 on average and 0.851 at worst. Nothing crashed. The
causes, each in `quantize.py` with its explanation:

1. **ECAPA's first layer cannot run in fp16.** `blocks.0` is the one layer
   that still sees raw dB-scale features. Its convolution outputs reach about
   1,800, where fp16 counts in steps of 1, and its BatchNorm then divides by
   standard deviations as small as 4, which magnifies the rounding. Bisecting
   the network one region at a time showed this single layer caused all of the
   loss. It now stays fp32, which costs under 1 MB.
2. **The converter rounds constants that belong to fp32 nodes.**
   onnxconverter-common turns every stored weight to fp16 even when every node
   using it is marked fp32, so the 1e-10 log floor and the 1e-12 epsilon
   became 0.
3. **The converter round-trips values between fp32 nodes through fp16.** It
   wraps each fp32 node in casts as if its neighbours were fp16, so 40 values
   inside the fp32 regions, the fixed constants included, were still squeezed
   through fp16 and back. The visible symptom: **a 1-second chunk of digital
   silence (all zeros, as from a muted microphone) gave a NaN embedding.**
   LibriSpeech never contains exact silence, so the evaluation alone would
   never have shown it. The round trips are now removed after conversion.

Along the way, putting `"Cast"` in the converter's `op_block_list` makes it
loop forever: it inserts new Cast nodes while walking the graph, and each one
matches the block list. Cast nodes are blocked by name instead.

`test_deploy.py` now guards all of this, including the silent-chunk case for
every precision.

## Phase 1 step 6: LibriSpeech results per precision

Each encoder rebuilt the Phase 5 score tables (300 template clips, 8,000
one-second chunks) through ONNX Runtime, one input at a time as on the
device, and the exported ONNX policies were then scored by the unchanged
Phase 7 harness on the 3,200-episode held-out pool. The PyTorch row is the
original research tables; fp32 ONNX reproducing it checks the harness itself.

| Precision | Size | EER, 1 chunk | EER, 5 chunks | Balanced acc. (seed 11) | FAR | FRR | Mean audio |
|---|---|---|---|---|---|---|---|
| PyTorch | - | 4.17% | 1.02% | 98.98% | 2.03% | 0.00% | 1.188 s |
| fp32 | 84.05 MB | 4.17% | 1.01% | 98.98% | 2.03% | 0.00% | 1.188 s |
| fp16 | 46.51 MB | 4.17% | 1.01% | 98.98% | 2.03% | 0.00% | 1.188 s |
| int8 | 21.87 MB | 4.17% | 1.13% | 98.83% | 2.33% | 0.00% | 1.192 s |

EER is pooled over all 30 speakers. Across the three seeds, balanced accuracy
is 98.90 +- 0.25 (fp32), 98.89 +- 0.26 (fp16) and 98.77 +- 0.21 (int8).
Full table: `results/tables/deploy_precision_eval.csv`.

Decision by decision on the held-out pool, against fp32:

- **fp16** makes the same decision after the same number of chunks on all
  3,200 episodes.
- **int8** changes the decision on 15 episodes (0.47%): 12 impostors newly
  accepted, 3 newly rejected, so false accepts rise from 61 to 70. It changes
  the decision or the number of chunks on 3.7% of episodes.

## Phase 1 step 7: Android parity reference

`reference/android_parity/` holds 10 held-out clips as 16-bit WAVs (gitignored,
regenerate with `make_reference.py`), their log-mel features, and a
`manifest.json` with, per precision, every chunk embedding, the 5-second
embedding, the chunk scores and each policy step's observation, logits and
action. The clips cover each branch the Java loop must get right: accepted or
rejected on chunk 1, decided after 2 or 4 chunks, and a false accept. The
policy makes no false rejects on the held-out pool, so none is included.
Clips decided by a near-tie in the logits (margin under 0.1) are excluded, so
tiny device-to-desktop differences cannot make the test flaky.

## Phase 1 step 8: what ships

**fp16 encoder (46.51 MB) plus policy seed 11 (0.02 MB), 46.53 MB in total**,
under the 60 MB budget. Recorded in `reference/shipping.json`.

fp16 is the smallest version with no measurable change in behaviour: it makes
the same decision after the same number of chunks as fp32 on every held-out
episode. int8 is half the size again and also meets the PRD's suggested rule
(EER no more than 0.5 points worse than fp32; it is 0.12 worse), but it lets
in 9 more impostors out of 3,000, raising FAR from 2.03% to 2.33%. For an
authentication system that is the error that matters most, and 46.5 MB
already fits. int8 stays the fallback if the watch proves memory- or
latency-bound in Phase 6. The 0.5-point threshold is still to be confirmed
with Farhad.

## Android Phase 4: the hand-tuned rule and the observation contract

`export_baselines.py` writes `reference/baselines.json`, which the Android
build copies into the app and its tests.

- **The hand-tuned rule.** The thesis compares PPO with a hysteresis rule of
  three constants (accept once the running mean reaches `hi`, reject once it
  falls to `lo`, else listen on; at chunk 5 decide on `final`). Phase 7 tuned
  them on the training speakers inside `src.policies.build_baselines` on
  every run and never saved them. This re-tunes them with the same code on
  the same tables: lo 0.168320, hi 0.344698, final 0.248169. On the held-out
  pool that reproduces the published row of `demo_policy_comparison.csv`
  exactly (balanced accuracy 98.67%, FAR 2.67%, FRR 0%, 1.4966 chunks), and
  the script fails if it ever stops doing so. The app runs this rule next to
  the policy on the same audio, for comparison.
- **The rule on the 10 parity clips**, so Android can be checked against it.
  On clips 08 and 09 (impostors) it listens all five chunks and accepts;
  PPO rejects both after four.
- **The observation contract.** 200 random score sequences stepped through
  `src.p6_env.VerificationEnv` itself, with all 617 observations it produced.
  The app's unit test must reproduce every one to 1e-6, which guards the PRD's
  "common silent failure" of a policy input built differently from training.

## Android Phase 5: noise handling

**Options.** Sankar has not yet confirmed what the "Eurokit" toolkit is, so
no toolkit is in this round (RNNoise, the PRD's fallback, is skipped with it).
Three options remain: no processing; Android's built-in `NoiseSuppressor`;
and the app's own filter (`noise.py`, ported to Java). The filter is a
Wiener-style spectral gain: 32 ms frames at 50% overlap, noise power per
frequency from the 20th percentile of that frequency's power across the
segment (scaled by 4.48 to the mean it implies for noise), gain
`max(1 - noise/power, 0.1)`, overlap-add with a square-root Hann window. It is
stateless per one-second chunk, reconstructs its input exactly when every
gain is 1, and the Java port matches it to 1e-5 on four reference cases.

**Noise.** Six DEMAND environments (CC BY 4.0), one per category, channel 1
at 16 kHz, in `data/noise/demand` (gitignored). Each test utterance gets one
environment and one five-second stretch of it, fixed by a checksum of its
file name, so every option and SNR sees the same noise. Enrolment templates
stay clean; with the filter on they are filtered too, as the app would.

**Results** (fp16 encoder, 30 speakers for EER, the 3,200-episode held-out
pool for the policy; `results/tables/deploy_noise_eval.csv`):

| Filter | SNR | EER 1 chunk | EER 5 chunks | PPO bal. acc. | FAR | FRR | Audio |
|---|---|---|---|---|---|---|---|
| none | clean | 4.17% | 1.01% | 98.98% | 2.03% | 0.00% | 1.19 s |
| none | 20 dB | 4.33% | 1.00% | 98.82% | 1.87% | 0.50% | 1.16 s |
| none | 10 dB | 5.17% | 1.33% | 97.98% | 1.53% | 2.50% | 1.14 s |
| none | 5 dB | 6.49% | 1.80% | 95.45% | 1.60% | 7.50% | 1.13 s |
| app filter | clean | 4.67% | 1.17% | 98.45% | 3.10% | 0.00% | 1.23 s |
| app filter | 20 dB | 5.19% | 1.15% | 98.57% | 2.87% | 0.00% | 1.21 s |
| app filter | 10 dB | 5.67% | 1.50% | 98.33% | 2.33% | 1.00% | 1.17 s |
| app filter | 5 dB | 6.67% | 1.94% | 95.53% | 1.93% | 7.00% | 1.17 s |

The clean, unfiltered row reproduces Phase 1 step 6 exactly.

- Noise mostly costs genuine users: at 5 dB the policy rejects 7.5% of them,
  while its false accepts barely move.
- The filter does not lower EER at any SNR; it is slightly worse everywhere,
  by 0.1 to 0.9 points. It removes some speaker detail along with the noise,
  which is the outcome the PRD said to report either way.
- Its better policy accuracy at 10 dB is a trade, not a gain: fewer genuine
  rejections, more impostors accepted (FAR 3.10% against 2.03% on clean
  speech). For an authentication system that is the wrong direction.
- By environment (`deploy_noise_by_environment.csv`), cafeteria noise, which
  is other people talking, is the hardest (5-chunk EER 1.9-2.8%); car and
  kitchen noise barely matter. Per-environment figures rest on about 100
  genuine trials each, so small differences there are noise.

**Latency.** The filter costs 1.0 ms per one-second chunk on the desktop and
6.8 ms (p90 12.7) on the Wear OS 5 emulator, about 4% on top of the encoder;
38.9 ms per five-second enrolment sample. Android's `NoiseSuppressor` runs
inside the audio system, before the app receives samples, so its cost is not
measurable from an app; `isAvailable()` is false on the emulator. It can
only be tried, and its accuracy only judged live, on the Galaxy Watch 4.

**Recommendation.** Leave noise handling off by default. The app keeps the
filter as a Settings option for the live comparison on the watch.

## The own-voice enrolment experiment

The app's Trial screen scores each five-second recording, labelled genuine
or impostor, against templates built from the first 3, 5 and 10 enrolment
samples, from one session and from several, and logs the scores and the
policy's decision. To analyse:

```
python -m deploy.pull_personal            copies the CSVs off the phone or watch
python -m deploy.enrolment_experiment     analyses the latest pull
```

Both work in `results/personal/`, which is gitignored: these are the
developer's own voice results and never mix with the LibriSpeech numbers.
The analysis reports, per template, genuine and impostor mean scores, their
gap and d', EER (only once there are impostor trials; coarse with tens of
trials), and the policy's accept rates, then answers the PRD's question
directly: when samples are added, do impostor scores rise as much as genuine
ones (the template learning the microphone)? It was checked on synthetic
CSVs with a known answer, including the genuine-only case. Impostor trials
record other people's voices and wait for the ethics question to be settled.

## Deploy Phase 6, steps 1 to 3: the real watch (12 October 2026)

`watch_info.py` checks the ADB connection and records what the device is in
`results/benchmarks/watch/device_info.json`. The watch supplied reports itself
as **SM-L325F**, not as a Galaxy Watch 4 (product name to be confirmed):
Android 16 (API 36, Wear OS 6), chip `s5e5535` with 5 cores and a top speed of
1,600 MHz, 1,751 MB of memory, and an ABI list of `armeabi-v7a, armeabi`. It
runs 32-bit apps only, so the 32-bit APK was chosen from that list rather than
from the chip being 64-bit.

| Step | Result | Record |
|---|---|---|
| Device facts | recorded from the device itself | `device_info.json` |
| APK for the right ABI | `armeabi-v7a`, 77,758,321 bytes; the same on the watch (native library not extracted) | `install.json` |
| Instrumented tests on the watch | 14 of 14 pass | `parity.json`, `instrument_raw.txt` |
| 10 reference clips vs Python | 10 of 10 same decision after the same number of chunks; worst embedding cosine 1.000000 | `parity.json`, `parity_log.txt` |
| 617 policy observations vs `src/p6_env.py` | all within 1e-6; worst difference 6.0e-8 | `parity.json` |

Until now parity had only been shown on the x86 emulator. It now holds on
32-bit ARM hardware, with ONNX Runtime's `armeabi-v7a` build running the same
fp16 graph, native STFT included.

Plain `adb install` failed twice on this watch (empty error, connection offline
after 39 s; cause not identified). Copying the APK with `adb push` and running
`pm install` on the watch worked. See `voiceauth-android/WATCH_SETUP.md`.

Not measured yet: load time, latency, memory and battery on the watch
(Phase 6 steps 4 and 5).

## Deploy Phase 6, steps 4 and 5: performance and energy on the watch (8 November 2026)

Full record: `results/benchmarks/watch/watch_performance_2026-11-08.md`.

| Measure | Result |
|---|---|
| encoder, one 1-second chunk (3 Quick runs) | median 434-435 ms, 90th percentile about 440 ms |
| policy, one decision | median 0.4-0.5 ms |
| model load | 621-673 ms |
| memory | 284-287 MB resident, peak 519-522 MB |
| 10-minute sustained runs | 1,376 and 1,260 s of audio; median 433 / 435 ms per second |
| energy, computation only, net of idle | about 0.30 J per one-second chunk (0.28-0.32 J) |
| energy per decision | PPO 0.35 J, hand-tuned 0.45 J, always 5 s 1.50 J |

The watch keeps up with real time (0.44 s of computing per second of audio).
Energy uses `deploy/watch_energy.py`: battery voltage and an idle baseline read
over adb, subtracted from the app's sustained-run charge. It excludes the
microphone (synthetic input). The adb Wi-Fi link dropped several times during
long runs; `watch_energy.py idle` now reconnects over mDNS for its end reading.
