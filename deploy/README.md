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
| `reference/` | JSON records of every measurement, for the write-up |
| `models/` | Exported ONNX files. Gitignored, regenerate with the scripts |

Run order:

```
python -m deploy.inspect_features     about 30 s
python -m deploy.export_encoder       about 4 min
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
