# How the voiceauth pipeline builds ECAPA features

Phase 1, step 1. Written 24 September 2026.

Every number on this page was read off the live SpeechBrain objects that
`src/encoder.py` actually constructs, not copied from documentation. The script
that reads them is `deploy/inspect_features.py`, and its raw output is saved as
`deploy/reference/feature_settings.json`.

This matters because `models/spkrec-ecapa-voxceleb/hyperparams.yaml` sets only
one thing, `n_mels: 80`. Everything else on this page is a SpeechBrain default,
and defaults are exactly the sort of thing that changes between library versions
and then silently changes your results. The Android implementation has to match
what is written here, not what the current SpeechBrain docs happen to say.

Versions this was measured against: speechbrain 1.1.0, torch 2.13.0+cpu.

## The pipeline in one line

```
16,000 float samples  ->  STFT  ->  power spectrum  ->  80 mel filters
  ->  log (dB)  ->  subtract per-chunk mean  ->  ECAPA-TDNN  ->  192 numbers
  ->  L2 normalise
```

Shapes at each stage, for one 1-second chunk:

| Stage | Shape | Note |
|---|---|---|
| waveform | `(1, 16000)` | float32, mono, roughly in [-1, 1] |
| after Fbank | `(1, 101, 80)` | 101 time frames, 80 mel bins |
| after mean normalisation | `(1, 101, 80)` | unchanged shape |
| embedding | `(1, 1, 192)` | squeezed to `(192,)` |

The frame count is `floor(16000 / 160) + 1 = 101`, which holds because the STFT
pads the signal at both ends (`center=True`, see below).

## 1. Audio input

| Setting | Value |
|---|---|
| Sample rate | 16,000 Hz |
| Channels | 1 (mono; stereo is averaged down in `src/audio.py`) |
| Sample format | float32, roughly in [-1, 1] |
| Chunk length | 1.0 s = 16,000 samples, no overlap |
| Max chunks per verification | 5 |

Source: `src/config.py`. On Android, `AudioRecord` gives 16-bit signed integer
PCM, so each sample must be divided by 32768.0 to reach the same scale. Getting
that constant wrong is the most likely single cause of a parity failure in
Phase 2, because the result still looks like speech, just at the wrong
amplitude, and the log step turns an amplitude error into a constant offset.

## 2. Short-time Fourier transform

A "short-time Fourier transform" cuts the signal into short overlapping windows
and reports, for each one, how much energy sits at each frequency. It is the
step that turns a wall of samples into something with frequency structure.

| Setting | Value |
|---|---|
| `n_fft` | 400 |
| Window length | 400 samples = 25 ms |
| Hop length | 160 samples = 10 ms |
| Window function | Hamming, **periodic** |
| `center` | `True` |
| `pad_mode` | `"constant"` (pad with zeros) |
| `onesided` | `True`, so 201 frequency bins |
| `normalized` | `False` |

Two details that are easy to get wrong in a reimplementation:

- **The window is periodic, not symmetric.** `torch.hamming_window(400)`
  defaults to `periodic=True`, which computes `0.54 - 0.46*cos(2*pi*n/400)`,
  dividing by `N` rather than the `N-1` a symmetric window uses. The first five
  values are `0.08000001, 0.08005676, 0.08022702, 0.08051068, 0.08090773`. Any
  Java implementation should be checked against those numbers directly.
- **`center=True` pads the signal with 200 zeros at each end** before framing,
  so frame `t` is centred on sample `t*160` rather than starting there. Without
  it you get 98 frames instead of 101, and every frame is offset.

## 3. Magnitude

SpeechBrain calls `spectral_magnitude(stft)` with the default `power=1`. That
function computes `real^2 + imag^2` first and *then* raises the result to
`power`, so `power=1` yields a **power spectrogram**, `|X|^2`, not a magnitude
spectrogram. The argument name is misleading; `power=0.5` would be the magnitude.

## 4. Mel filterbank

The mel scale spaces frequency bands the way human hearing does: finer at low
frequencies, coarser at high ones. Eighty triangular filters are laid across the
201 frequency bins and each one's output is the weighted sum of the bins beneath
it.

| Setting | Value |
|---|---|
| Number of filters | 80 |
| `f_min` | 0 Hz |
| `f_max` | 8000 Hz (Nyquist) |
| Filter shape | triangular |
| Mel formula | `mel = 2595 * log10(1 + hz / 700)` |

The filter centres are spaced evenly in mel and converted back to Hz, giving
centres from 22.1201 Hz up to 7733.501 Hz. The first three are
`22.1201, 44.9391, 68.4793` and the last three are
`7224.7407, 7475.1636, 7733.501`. These are good check values for a Java port.

Note that the triangles are built from `f_central` and `band` arrays, where
`band[i] = hz[i+1] - hz[i]`, and each filter is
`max(0, min((f - f_central)/band + 1, -(f - f_central)/band + 1))`. This is not
quite the same construction as librosa's or torchaudio's mel filterbank, so
those cannot be substituted without checking.

## 5. Log compression, and the part that is easy to miss

```
x_db = 10 * log10(clamp(x, min=1e-10))
x_db = x_db - 10 * log10(max(1e-10, 1.0))      # = 0.0 here, so a no-op
x_db = max(x_db, x_db.amax() - 80.0)
```

| Setting | Value |
|---|---|
| Multiplier | 10 (because the input is a power spectrogram) |
| `amin` | 1e-10 |
| `ref_value` | 1.0, so the `db_multiplier` term is exactly 0.0 |
| `top_db` | 80.0 |

**The last line is the one to watch.** It clamps everything to within 80 dB of
the loudest value *in that chunk*, taking the maximum over both time and
frequency. It is therefore sequence-dependent: the same audio processed as part
of a different chunk gets a different floor. A Java implementation that omits it
will match on loud speech and diverge on quiet chunks, which is the worst kind
of bug because the parity test might pass on the clips you happen to try.

## 6. Normalisation

`InputNormalization(norm_type="sentence", std_norm=False)`.

For each chunk and each of the 80 mel bins, subtract that bin's mean over the
101 frames. Do **not** divide by the standard deviation. That is the entire
operation, and `deploy/export_encoder.py` verifies against the real module that
the two-line version is bit-identical (max absolute difference 0.0).

Because the mean is per chunk, each one-second chunk is normalised
independently. That is consistent between training and deployment here, since
Phase 5 embedded each chunk separately too.

## 7. Encoder and what happens after it

| Setting | Value |
|---|---|
| Model | `ECAPA_TDNN` |
| Input width | 80 |
| Channels | `[1024, 1024, 1024, 1024, 3072]` |
| Output dimension | 192 |
| Parameters | 20,767,552 |

Two things about the output are worth stating explicitly, because both are
invisible in `hyperparams.yaml`:

- **`mean_var_norm_emb` is never applied.** The checkpoint ships a global
  embedding normaliser, and `hyperparams.yaml` loads it, but
  `EncoderClassifier.encode_batch` only uses it when called with
  `normalize=True`. `src/encoder.py` uses the default, `False`. Including it in
  the Android pipeline would be a plausible-looking mistake that changes every
  score.
- **L2 normalisation is applied**, in `src/encoder.py` immediately after
  `encode_batch`, so a dot product between two embeddings is exactly their
  cosine similarity. The exported ONNX model does this inside the graph.

Deltas and context frames are both off, so the feature matrix is exactly 80
columns wide.

## 8. Verification that this decomposition is real

`deploy/inspect_features.py` runs one random waveform through
`enc.embed_one(...)` and separately through the three stages written out by
hand, and compares:

```
max absolute difference   0.0
cosine similarity         1.0000001
```

So the stage-by-stage description above is not a reconstruction; it is what the
code does.

## What this means for Android

Phase 1's option A export succeeded (see `deploy/README.md`), so the app hands
over 16,000 floats and the ONNX graph does sections 2 to 7 itself. If option A
ever has to be abandoned, this page is the specification for the Java
filterbank, and the three things most likely to go wrong are, in order:

1. the periodic Hamming window,
2. the `center=True` zero padding,
3. the 80 dB dynamic-range clamp in section 5.
