"""Phase 9 M5, step 1: short-segment embeddings of the VoxCeleb1-O test side.

    python -m src.p9_voxceleb_short            both encoders (cached, resumable)
    python -m src.p9_voxceleb_short pytorch    one encoder only

For every distinct test-side file of the cleaned list (4,706 files):
  prefix k   one embedding of the first k seconds, k = 1..5    (both encoders)
  chunk i    one embedding of the i-th 1-second chunk, i = 1..5 (PyTorch only;
             chunk 1 is the same audio as prefix 1)

Segments come from src.audio.chunk_waveform, the pipeline's chunking code:
1-second chunks from the start, no overlap, a trailing partial chunk dropped.
"First k seconds" is chunks 1..k joined. A file shorter than k seconds has no
k-second prefix and no chunk k; those entries are NaN, and the trials that
use them are left out at that k (the existing pipeline's rule: Phase 5 only
used utterances long enough to fill every chunk). The analysis reports how
many trials that removes at each k.

Only the PyTorch encoder gets per-chunk embeddings, because the sequential
policies were trained and tuned on PyTorch chunk scores. The ONNX fp16
encoder is used for the duration table only, as the PRD asks.

Caches: data/embeddings/p9_vox_short_<encoder>.npz, checkpointed every 250
files so an interruption (or a dropped drive) loses little.
"""

from __future__ import annotations

import sys
import time

import numpy as np
import torch.onnx  # noqa: F401  must load before speechbrain (see deploy/export_models.py)

from . import audio, config, p9_common, p9_voxceleb as vox

ENCODERS = ("pytorch", "onnx_fp16")
K = config.MAX_CHUNKS
CHECKPOINT_EVERY = 250


def test_side_files() -> list[str]:
    return sorted(vox.load_trials("cleaned")["test"].unique())


def cache_path(encoder: str):
    return config.EMBED_DIR / f"p9_vox_short_{encoder}.npz"


def load(encoder: str) -> dict:
    with np.load(cache_path(encoder), allow_pickle=False) as c:
        return {k: c[k] for k in c.files}


def make_embedders(encoder: str):
    """(embed one waveform, embed a list of equal-length waveforms), unnormalised."""
    if encoder == "pytorch":
        from .encoder import FrozenSpeakerEncoder
        enc = FrozenSpeakerEncoder(verbose=False)
        return (lambda w: enc.embed_one(w, normalise=False),
                lambda ws: enc.embed_batch(ws, normalise=False))
    from deploy import quantize
    from deploy.evaluate_precision import OnnxEncoder
    enc = OnnxEncoder(quantize.FP16)
    return enc.embed, lambda ws: np.stack([enc.embed(w) for w in ws])


def embed(encoder: str, files: list[str]) -> None:
    final, partial = cache_path(encoder), cache_path(encoder).with_suffix(".partial.npz")
    if final.exists():
        with np.load(final, allow_pickle=False) as c:
            if list(c["files"]) == files:
                print(f"  {encoder:<10} {len(files)} files (cached)")
                return
    n, d = len(files), config.EMBEDDING_DIM
    prefix = np.full((n, K, d), np.nan, dtype=np.float32)
    chunk = np.full((n, K, d), np.nan, dtype=np.float32) if encoder == "pytorch" else None
    n_chunks = np.zeros(n, dtype=np.int64)
    start = 0
    if partial.exists():
        with np.load(partial, allow_pickle=False) as c:
            if list(c["files"]) == files:
                start = int(c["done"])
                prefix[:start], n_chunks[:start] = c["prefix"][:start], c["n_chunks"][:start]
                if chunk is not None:
                    chunk[:start] = c["chunk"][:start]
                print(f"  {encoder:<10} resuming at file {start}")
    one, batch = make_embedders(encoder)
    t0 = time.perf_counter()
    for i in range(start, n):
        wav = audio.load_audio(vox.WAV_DIR / files[i], max_seconds=K * config.CHUNK_SECONDS + 1)
        chunks = audio.chunk_waveform(wav)
        n_chunks[i] = len(chunks)
        for k in range(1, len(chunks) + 1):
            prefix[i, k - 1] = one(np.concatenate(chunks[:k]))
        if chunk is not None:
            chunk[i, 0] = prefix[i, 0]
            if len(chunks) > 1:
                chunk[i, 1:len(chunks)] = batch(chunks[1:])
        done = i + 1
        if done % CHECKPOINT_EVERY == 0 or done == n:
            extra = {"chunk": chunk} if chunk is not None else {}
            np.savez(partial, files=np.array(files), prefix=prefix, n_chunks=n_chunks,
                     done=done, **extra)
            rate = (time.perf_counter() - t0) / (done - start)
            print(f"  {encoder:<10} {done:5d}/{n}  {(time.perf_counter() - t0) / 60:5.1f} min, "
                  f"about {rate * (n - done) / 60:4.0f} min left", flush=True)

    def normalise(x):
        return x / np.linalg.norm(x, axis=-1, keepdims=True)      # NaN rows stay NaN

    out = {"files": np.array(files), "prefix": normalise(prefix), "n_chunks": n_chunks}
    if chunk is not None:
        out["chunk"] = normalise(chunk)
    np.savez(final, **out)
    partial.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    p9_common.check_caches_on_f()
    files = test_side_files()
    print(f"PHASE 9 M5: short-segment embeddings, {len(files)} test-side files")
    for encoder in (argv or ENCODERS):
        embed(encoder, files)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
