"""Phase 5 building blocks: mixing noise at a target SNR, and the app's filter.

MIXING
------
`mix(speech, noise, snr_db)` scales a noise segment so that

    10 * log10( power(speech) / power(scaled noise) ) = snr_db

and adds it. Power is the mean square over the whole segment. 20 dB is a
quiet office, 10 dB a busy one, 5 dB a cafe or a street right next to you.

THE FILTER
----------
`wiener(audio)` is the noise reduction the Android app offers (Settings,
"Noise handling"), written twice, here and in Java
(voiceauth-android: audio/NoiseFilter.java), so that its effect on accuracy
can be measured on LibriSpeech here and its latency on the device. The two
must agree number for number; the Android build checks that against a
reference this module writes.

How it works, briefly. The audio is cut into 32 ms frames that overlap by
half, and each frame is split into frequencies with an FFT. For each
frequency the noise power is estimated as a low percentile of that
frequency's power over all the frames of the segment: speech comes and goes,
so the quietest frames at a frequency are mostly noise. Each frequency in
each frame is then scaled by the Wiener-style gain

    gain = max(1 - noise / power, FLOOR)

so frequencies where the noise dominates are turned down, those where speech
dominates are left almost untouched, and nothing is turned down by more than
FLOOR (-20 dB), which limits the "musical noise" artefacts of this kind of
filter. The frames are put back together by overlap-add with a square-root
Hann window, which reconstructs the input exactly when every gain is 1.

It needs no noise-only lead-in and keeps no state between calls: each
one-second chunk is filtered on its own, which is what makes it simple to
reproduce exactly on the device.
"""

from __future__ import annotations

import numpy as np

FRAME = 512                 # 32 ms at 16 kHz
HOP = FRAME // 2            # 50% overlap
NOISE_PERCENTILE = 20.0     # low percentile of each bin's power = noise estimate
FLOOR = 0.1                 # minimum gain, -20 dB

# The power of noise in one FFT bin is exponentially distributed, so its 20th
# percentile is only -ln(1 - 0.2) = 0.223 times its mean. Dividing by that
# turns the percentile into an unbiased estimate of the mean noise power.
# Without it the filter underestimated the noise by 4.5x and barely acted.
PERCENTILE_TO_MEAN = 1.0 / -np.log(1.0 - NOISE_PERCENTILE / 100.0)

# sqrt-Hann (periodic): analysis x synthesis = Hann, and periodic Hann at 50%
# overlap sums to exactly 1, so the filter is transparent when every gain is 1.
_WINDOW = np.sqrt(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(FRAME) / FRAME)).astype(np.float64)


def power(x: np.ndarray) -> float:
    return float(np.mean(np.asarray(x, dtype=np.float64) ** 2))


def mix(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """speech + noise scaled to the SNR. Both the same length."""
    ps, pn = power(speech), power(noise)
    scale = np.sqrt(ps / (pn * 10 ** (snr_db / 10))) if pn > 0 else 0.0
    return (speech.astype(np.float64) + scale * noise).astype(np.float32)


def _frames(n: int) -> int:
    return 1 + max(0, int(np.ceil((n - FRAME) / HOP)))


def wiener(audio: np.ndarray) -> np.ndarray:
    """The app's noise filter on one segment. Same length out as in."""
    x = np.asarray(audio, dtype=np.float64)
    n = len(x)
    n_frames = _frames(n)
    padded = np.zeros((n_frames - 1) * HOP + FRAME + 2 * HOP)
    # HOP of zeros in front and behind, so the first and last samples are
    # covered by two frames like every other sample.
    padded[HOP:HOP + n] = x
    n_frames = 1 + (len(padded) - FRAME) // HOP

    idx = np.arange(FRAME)[None, :] + HOP * np.arange(n_frames)[:, None]
    spec = np.fft.rfft(padded[idx] * _WINDOW, axis=1)          # (frames, 257)
    p = spec.real ** 2 + spec.imag ** 2
    noise = np.percentile(p, NOISE_PERCENTILE, axis=0, method="lower") * PERCENTILE_TO_MEAN
    with np.errstate(divide="ignore", invalid="ignore"):
        gain = np.where(p > 0, 1.0 - noise / p, 1.0)
    gain = np.maximum(gain, FLOOR)
    frames = np.fft.irfft(spec * gain, n=FRAME, axis=1) * _WINDOW

    out = np.zeros(len(padded))
    for f in range(n_frames):
        out[f * HOP:f * HOP + FRAME] += frames[f]
    return out[HOP:HOP + n].astype(np.float32)


# ---------------------------------------------------------------------------
# reference for the Java port
# ---------------------------------------------------------------------------

REF_DIR_NAME = "noise_filter"


def write_reference() -> None:
    """Inputs and Python outputs the Java filter must reproduce.

        python -m deploy.noise

    Four cases: one second of LibriSpeech speech with cafeteria noise at
    10 dB, one second of that noise alone, one second of digital silence (the
    filter must pass it through as silence, not NaN), and five seconds of the
    noisy speech (the enrolment length). Written as float32 little-endian
    files plus a JSON index, under deploy/reference/noise_filter/.
    """
    import json

    import soundfile as sf

    from src import config
    from deploy.export_models import parity_clips
    from src import p5_chunks

    out_dir = config.ROOT / "deploy" / "reference" / REF_DIR_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    cafe, _ = sf.read(str(config.DATA_DIR / "noise" / "demand" / "PCAFETER_ch01.wav"),
                      dtype="float32")
    _, path = parity_clips()[0]
    speech5 = np.concatenate(p5_chunks.chunks_of(path))
    noisy5 = mix(speech5, cafe[48_000:48_000 + len(speech5)], 10.0)
    cases = {
        "speech_cafe_10db_1s": noisy5[:16_000],
        "cafe_noise_1s": cafe[200_000:216_000].astype(np.float32),
        "silence_1s": np.zeros(16_000, dtype=np.float32),
        "speech_cafe_10db_5s": noisy5,
    }
    index = {"frame": FRAME, "hop": HOP, "noise_percentile": NOISE_PERCENTILE,
             "floor": FLOOR, "percentile_to_mean": PERCENTILE_TO_MEAN, "cases": []}
    for name, x in cases.items():
        y = wiener(x)
        x.astype("<f4").tofile(out_dir / f"{name}_in.f32")
        y.astype("<f4").tofile(out_dir / f"{name}_out.f32")
        index["cases"].append({"name": name, "samples": len(x),
                               "in_power": power(x), "out_power": power(y)})
        print(f"  {name:<22} {len(x):>6} samples, power {power(x):.2e} -> {power(y):.2e}")
    (out_dir / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    write_reference()
