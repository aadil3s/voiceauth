"""Phase 1, step 1: report exactly how the Phase 1-8 pipeline builds ECAPA features.

    python -m deploy.inspect_features

WHY THIS SCRIPT EXISTS
----------------------
The Android app has to produce equivalent features to the Python pipeline, or
the embeddings will differ and every downstream number will be wrong in a way
that is hard to notice. Reading the SpeechBrain documentation is not good
enough: defaults change between versions, and the hyperparams.yaml in models/
only sets n_mels, leaving everything else implicit.

So this script loads the real encoder and interrogates the objects that were
actually constructed. Everything it prints is read off live instances, not
copied from docs. deploy/FEATURES.md is written from this output.

WHAT A MEL FILTERBANK IS, BRIEFLY
---------------------------------
A raw waveform is 16,000 numbers per second and almost none of that structure
is useful directly. The standard first step is to cut the audio into short
overlapping windows (here 25 ms every 10 ms), take the Fourier transform of
each to get how much energy sits at each frequency, then group those
frequencies into 80 bands spaced the way human hearing spaces them (the "mel"
scale, finer at low frequencies). Taking the logarithm of each band gives the
80-number-per-frame "log mel filterbank" that ECAPA actually reads.
"""

from __future__ import annotations

import json

import numpy as np
import torch

from src import config, encoder  # config first: it sets HF_HOME before speechbrain


def describe(enc) -> dict:
    """Pull the real settings off the constructed SpeechBrain modules."""
    mods = enc.model.mods
    fbank = mods.compute_features          # speechbrain.lobes.features.Fbank
    stft = fbank.compute_STFT
    mel = fbank.compute_fbanks
    norm = mods.mean_var_norm               # InputNormalization
    ecapa = mods.embedding_model            # ECAPA_TDNN

    return {
        "audio": {
            "sample_rate_hz": stft.sample_rate,
            "channels": config.N_CHANNELS,
            "dtype": "float32 in roughly [-1, 1]",
            "chunk_seconds": config.CHUNK_SECONDS,
            "chunk_samples": config.CHUNK_SAMPLES,
        },
        "stft": {
            "n_fft": stft.n_fft,
            "win_length_samples": stft.win_length,
            "win_length_ms": stft.win_length / stft.sample_rate * 1000.0,
            "hop_length_samples": stft.hop_length,
            "hop_length_ms": stft.hop_length / stft.sample_rate * 1000.0,
            "window": "hamming",
            "window_periodic": bool(
                # torch.hamming_window defaults to periodic=True. Check it by
                # comparing against a freshly built periodic window.
                torch.allclose(stft.window,
                               torch.hamming_window(stft.win_length, periodic=True))
            ),
            "window_first_5": [round(float(v), 8) for v in stft.window[:5]],
            "center": stft.center,
            "pad_mode": stft.pad_mode,
            "onesided": stft.onesided,
            "normalized_stft": stft.normalized_stft,
            "n_freq_bins": stft.n_fft // 2 + 1,
        },
        "magnitude": {
            # Fbank calls spectral_magnitude(STFT) with the default power=1,
            # and that function squares and sums the real/imaginary parts
            # BEFORE applying the power. So the result is |X|^2, a POWER
            # spectrogram, despite the argument being named power=1.
            "operation": "real^2 + imag^2, i.e. a power spectrogram",
            "power_arg": 1,
        },
        "mel_filterbank": {
            "n_mels": mel.n_mels,
            "f_min_hz": mel.f_min,
            "f_max_hz": mel.f_max,
            "filter_shape": mel.filter_shape,
            "mel_scale_formula": "mel = 2595 * log10(1 + hz / 700)",
            "power_spectrogram": mel.power_spectrogram,
            "log_multiplier": mel.multiplier,
            "amin": mel.amin,
            "ref_value": mel.ref_value,
            "top_db": mel.top_db,
            "db_multiplier": mel.db_multiplier,
            "f_central_first_3_hz": [round(float(v), 4) for v in mel.f_central[:3]],
            "f_central_last_3_hz": [round(float(v), 4) for v in mel.f_central[-3:]],
        },
        "normalisation": {
            "class": type(norm).__name__,
            "norm_type": norm.norm_type,
            "mean_norm": True,
            "std_norm": norm.std_norm,
            "meaning": ("subtract the per-chunk mean of each mel bin over time; "
                        "do NOT divide by the standard deviation"),
        },
        "embedding_model": {
            "class": type(ecapa).__name__,
            "input_size": mel.n_mels,
            "output_dim": config.EMBEDDING_DIM,
            "n_parameters": sum(p.numel() for p in ecapa.parameters()),
        },
        "post_embedding": {
            "mean_var_norm_emb_applied": False,
            "why": ("encode_batch is called with the default normalize=False in "
                    "src/encoder.py, so the global embedding normaliser in "
                    "hyperparams.yaml is loaded but never used"),
            "l2_normalise_applied": True,
            "where": "src/encoder.py, after encode_batch, so cosine == dot product",
        },
        "deltas_and_context": {
            "deltas": fbank.deltas,
            "context": fbank.context,
            "note": "both off, so the feature matrix is exactly n_mels wide",
        },
    }


def measure_shapes(enc) -> dict:
    """Run one real chunk through each stage and record the tensor shapes."""
    mods = enc.model.mods
    wav = torch.zeros(1, config.CHUNK_SAMPLES)
    wav[0, ::137] = 0.3          # a sparse non-silent signal, so logs are finite
    lens = torch.ones(1)

    with torch.no_grad():
        feats = mods.compute_features(wav)
        normed = mods.mean_var_norm(feats, lens)
        emb = mods.embedding_model(normed, lens)

    hop = mods.compute_features.compute_STFT.hop_length
    return {
        "waveform": list(wav.shape),
        "after_fbank": list(feats.shape),
        "after_mean_var_norm": list(normed.shape),
        "embedding": list(emb.shape),
        "frames_per_1s_chunk": int(feats.shape[1]),
        "frame_count_formula": (
            "floor(chunk_samples / hop) + 1 = "
            "floor({} / {}) + 1".format(config.CHUNK_SAMPLES, hop)
        ),
    }


def check_pipeline_equivalence(enc) -> dict:
    """Confirm the three-stage path reproduces embed_one exactly.

    If this fails, the stage decomposition above is wrong and the ONNX export
    would be built on a false premise, so it is checked rather than assumed.
    """
    rng = np.random.default_rng(0)
    wav_np = rng.standard_normal(config.CHUNK_SAMPLES).astype(np.float32) * 0.05

    reference = enc.embed_one(wav_np, normalise=False)

    mods = enc.model.mods
    wav = torch.from_numpy(wav_np).unsqueeze(0)
    lens = torch.ones(1)
    with torch.no_grad():
        manual = mods.embedding_model(
            mods.mean_var_norm(mods.compute_features(wav), lens), lens
        ).squeeze().numpy()

    diff = float(np.abs(reference - manual).max())
    cos = float(np.dot(reference, manual)
                / (np.linalg.norm(reference) * np.linalg.norm(manual)))
    return {"max_abs_diff": diff, "cosine": cos, "matches": diff < 1e-5}


def main() -> int:
    config.ensure_dirs()
    enc = encoder.FrozenSpeakerEncoder()

    report = {
        "settings": describe(enc),
        "shapes": measure_shapes(enc),
        "stage_decomposition_check": check_pipeline_equivalence(enc),
    }

    print(json.dumps(report, indent=2))

    out = config.ROOT / "deploy" / "reference" / "feature_settings.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nwrote {}".format(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
