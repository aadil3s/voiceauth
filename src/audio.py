"""Audio loading and chunking helpers.

TERMINOLOGY, briefly
--------------------
A recording is stored as a *waveform*: a long 1-D array of numbers, one per
"sample". At 16 kHz there are 16,000 samples per second, each a float roughly
in [-1, 1] describing air pressure at that instant. That is all audio is at
this level -- there is no speech-specific structure yet. Turning that array
into something that represents *who is speaking* is the encoder's job
(see encoder.py).

"Mono" means one channel (one microphone signal). "Stereo" would be two, and
we average them down to one, because the speaker encoder expects mono.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from . import config


def load_audio(path: Path | str, target_sr: int = config.SAMPLE_RATE,
               max_seconds: float | None = None) -> np.ndarray:
    """Load an audio file as a mono float32 waveform at `target_sr` Hz.

    Handles WAV and FLAC (LibriSpeech ships FLAC). Returns a 1-D numpy array.

    `max_seconds` decodes only the first N seconds instead of the whole file.
    LibriSpeech utterances average 13 s but we only ever use the first 5, so
    decoding the rest is wasted work -- and it is not a rounding error: Phase 5
    embeds 8000 chunks, and decoding whole files would roughly triple the
    audio actually decompressed.

    Resampling is done only if needed. Both LibriSpeech and our own recordings
    are already 16 kHz, so in practice this is a no-op -- but a file recorded
    at 44.1 kHz would otherwise be interpreted as 2.75x too fast, and the
    embedding would be garbage, so we check rather than assume.
    """
    path = Path(path)

    frames = -1  # -1 means "read everything"
    if max_seconds is not None:
        # Frames are counted at the FILE's sample rate, not the target rate.
        # Using the target rate here would silently truncate a 44.1 kHz file.
        frames = int(max_seconds * sf.info(str(path)).samplerate)

    waveform, sr = sf.read(str(path), frames=frames, dtype="float32",
                           always_2d=False)

    # Downmix to mono by averaging channels.
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)

    if sr != target_sr:
        # Imported lazily: librosa is slow to import and most calls skip this.
        import librosa
        waveform = librosa.resample(waveform, orig_sr=sr, target_sr=target_sr)

    return np.ascontiguousarray(waveform, dtype=np.float32)


def duration_seconds(path: Path | str) -> float:
    """Duration of an audio file, without decoding the whole thing.

    soundfile reads the header only, so this is fast enough to run over
    thousands of LibriSpeech files when we filter by length.
    """
    info = sf.info(str(path))
    return float(info.frames) / float(info.samplerate)


def chunk_waveform(
    waveform: np.ndarray,
    chunk_samples: int = config.CHUNK_SAMPLES,
    max_chunks: int = config.MAX_CHUNKS,
) -> list[np.ndarray]:
    """Split a waveform into consecutive fixed-length chunks, no overlap.

    Returns at most `max_chunks` chunks, taken from the START of the recording.
    Any trailing audio that does not fill a whole chunk is discarded.

    Why the start rather than a random offset: episode length must not vary
    between genuine and impostor trials. If genuine utterances (exactly 5 s)
    always yielded 5 chunks while impostor utterances yielded a random number,
    the RL agent could learn to read the label off the episode length instead
    of off the voice, and the whole experiment would be measuring nothing.
    Taking the first N chunks from every utterance keeps that constant.
    """
    chunks: list[np.ndarray] = []
    for i in range(max_chunks):
        start = i * chunk_samples
        end = start + chunk_samples
        if end > len(waveform):
            break
        chunks.append(waveform[start:end])
    return chunks


def is_long_enough(path: Path | str) -> bool:
    """True if the file can supply a full set of MAX_CHUNKS chunks."""
    return duration_seconds(path) >= config.MIN_UTTERANCE_SECONDS


def rms_dbfs(waveform: np.ndarray) -> float:
    """Loudness of a waveform in dBFS (decibels relative to full scale).

    0 dBFS is the loudest a digital signal can be without clipping; everything
    else is negative. Speech recorded sensibly sits around -30 to -15 dBFS.
    Much quieter than -45 usually means the mic gain was too low, and much
    louder than -3 means it is probably clipping. The recording script uses
    this to warn you before you record 20 unusable takes.
    """
    if waveform.size == 0:
        return -np.inf
    rms = float(np.sqrt(np.mean(np.square(waveform, dtype=np.float64))))
    if rms <= 0.0:
        return -np.inf
    return 20.0 * float(np.log10(rms))
