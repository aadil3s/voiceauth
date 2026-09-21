"""Phase 1: environment check and encoder smoke test.

Run before recording anything:

    python -m src.p1_smoke_test

WHAT THIS PROVES
----------------
That the frozen encoder actually separates speakers on this machine, using
LibriSpeech audio only -- no personal recordings involved. Concretely: two
utterances from the SAME person should score a higher cosine similarity than
two utterances from DIFFERENT people.

If that fails, nothing downstream can work, and you would rather find out now
than after recording 50 takes. If it passes, the pipeline is sound and the only
open question is how well it does on your voice specifically.

The script does the minimal check the brief asks for (one same-speaker pair vs
one different-speaker pair), then repeats it across many speaker pairs, because
a single pair passing could be luck.
"""

from __future__ import annotations

import random
import sys

import numpy as np

from . import audio, config, encoder, librispeech

N_PAIRS = 30          # how many random pairs for the broader check
SNIPPET_SECONDS = 5.0  # trim every utterance to this, so comparisons are fair


def rule(title: str = "") -> None:
    print("\n" + "=" * 68)
    if title:
        print(title)
        print("=" * 68)


def check_environment() -> None:
    rule("ENVIRONMENT")
    import matplotlib
    import scipy
    import sklearn
    import soundfile
    import speechbrain
    import torch

    print(f"python         {sys.version.split()[0]}")
    for name, mod in [
        ("torch", torch), ("speechbrain", speechbrain), ("numpy", np),
        ("scipy", scipy), ("sklearn", sklearn), ("soundfile", soundfile),
        ("matplotlib", matplotlib),
    ]:
        print(f"{name:<15}{getattr(mod, '__version__', '?')}")

    print()
    print(config.describe())

    # Confirm the space-and-dot path resolved correctly rather than being split.
    assert config.ROOT.is_dir(), f"project root does not exist: {config.ROOT}"
    assert config.ROOT.name == "voiceauth", f"unexpected root: {config.ROOT}"
    print("\npath handling  OK (space and dot in project path resolved correctly)")


def check_audio_io() -> tuple[dict[str, list], int]:
    rule("LIBRISPEECH")
    subset = librispeech.require_subset()
    speakers = librispeech.index_speakers(subset)
    print(librispeech.summarise(subset))
    print(f"located at     {subset}")

    # Show the nested structure explicitly so the layout is obvious.
    first_spk = next(iter(speakers))
    example = speakers[first_spk][0]
    print(f"\nexample file   {example.relative_to(subset)}")
    print(f"  speaker id   {first_spk}   (first path component, not the leaf folder)")
    print(f"  chapter      {example.parent.name}")

    wav = audio.load_audio(example)
    print(f"\nloaded         {len(wav)} samples = {len(wav)/config.SAMPLE_RATE:.2f}s "
          f"@ {config.SAMPLE_RATE} Hz, dtype {wav.dtype}")
    print(f"loudness       {audio.rms_dbfs(wav):.1f} dBFS")

    chunks = audio.chunk_waveform(wav)
    print(f"chunked        {len(chunks)} x {config.CHUNK_SECONDS}s "
          f"({config.CHUNK_SAMPLES} samples each), no overlap")
    assert all(len(c) == config.CHUNK_SAMPLES for c in chunks), "ragged chunk length"

    # Filter to utterances long enough for a fair fixed-length comparison, and
    # to speakers who still have >=2 of them (we need a same-speaker pair).
    print(f"\nfiltering to utterances >= {SNIPPET_SECONDS}s ...")
    usable = librispeech.filter_by_duration(
        speakers, min_seconds=SNIPPET_SECONDS, min_utterances=2
    )
    n_usable = sum(len(v) for v in usable.values())
    print(f"usable         {len(usable)} speakers, {n_usable} utterances "
          f"(dropped {len(speakers) - len(usable)} speakers, "
          f"{sum(len(v) for v in speakers.values()) - n_usable} short utterances)")
    return usable, len(usable)


def load_snippet(path, seconds: float = SNIPPET_SECONDS) -> np.ndarray:
    """Load exactly the first `seconds` of a file.

    Every comparison uses the same duration. Embedding a 3 s clip and a 15 s
    clip and comparing them introduces a length effect that has nothing to do
    with speaker identity. Callers must pass files already filtered to be long
    enough (see librispeech.filter_by_duration).
    """
    wav = audio.load_audio(path)
    n = int(seconds * config.SAMPLE_RATE)
    assert len(wav) >= n, f"{path.name} is shorter than {seconds}s; filter first"
    return wav[:n]


def minimal_check(enc, speakers: dict, rng: random.Random) -> bool:
    """The exact check the brief specifies: 2 same-speaker, 2 different-speaker."""
    rule("MINIMAL CHECK (the one the brief asks for)")

    spk_a, spk_b = rng.sample(sorted(speakers), 2)

    a1 = load_snippet(speakers[spk_a][0])
    a2 = load_snippet(speakers[spk_a][1])
    b1 = load_snippet(speakers[spk_b][0])

    e_a1, e_a2, e_b1 = enc.embed_batch([a1, a2, b1])

    same = encoder.cosine_similarity(e_a1, e_a2)
    diff = encoder.cosine_similarity(e_a1, e_b1)

    print(f"speaker {spk_a} utt0 vs speaker {spk_a} utt1   (same)      cos = {same:+.4f}")
    print(f"speaker {spk_a} utt0 vs speaker {spk_b} utt0   (different) cos = {diff:+.4f}")
    print(f"margin                                                    {same - diff:+.4f}")

    ok = same > diff
    print("\nRESULT         " + ("PASS" if ok else "FAIL"))
    return ok


def broad_check(enc, speakers: dict, rng: random.Random) -> bool:
    """Repeat over many pairs. One pair passing could be luck; 30 could not."""
    rule(f"BROADER CHECK ({N_PAIRS} random pairs of each kind)")

    speaker_ids = sorted(speakers)

    same_scores: list[float] = []
    diff_scores: list[float] = []

    for _ in range(N_PAIRS):
        spk_a, spk_b = rng.sample(speaker_ids, 2)
        f_a1, f_a2 = rng.sample(speakers[spk_a], 2)
        f_b1 = rng.choice(speakers[spk_b])

        w_a1, w_a2, w_b1 = (load_snippet(f) for f in (f_a1, f_a2, f_b1))
        e_a1, e_a2, e_b1 = enc.embed_batch([w_a1, w_a2, w_b1])
        same_scores.append(encoder.cosine_similarity(e_a1, e_a2))
        diff_scores.append(encoder.cosine_similarity(e_a1, e_b1))

    same_arr, diff_arr = np.array(same_scores), np.array(diff_scores)
    print(f"same speaker       n={len(same_arr):3d}  "
          f"mean {same_arr.mean():+.4f}  sd {same_arr.std():.4f}  "
          f"min {same_arr.min():+.4f}")
    print(f"different speaker  n={len(diff_arr):3d}  "
          f"mean {diff_arr.mean():+.4f}  sd {diff_arr.std():.4f}  "
          f"max {diff_arr.max():+.4f}")
    print(f"gap between means                    {same_arr.mean() - diff_arr.mean():+.4f}")

    # How often does a same-speaker pair outscore a different-speaker pair?
    # This is the AUC, and it is the cleanest one-number summary of separation.
    wins = (same_arr[:, None] > diff_arr[None, :]).mean()
    print(f"P(same > different) over all pairings  {wins:.4f}   (1.00 = perfect)")

    overlap = same_arr.min() <= diff_arr.max()
    print(f"\nranges overlap                       {'yes' if overlap else 'no'}"
          + ("   <- normal, this is why a threshold is needed" if overlap else ""))

    ok = same_arr.mean() > diff_arr.mean()
    print("\nRESULT         " + ("PASS" if ok else "FAIL"))
    return ok


def chunk_check(enc, speakers: dict, rng: random.Random) -> None:
    """Sanity check on 1-second chunks specifically.

    The RL layer will score ONE SECOND at a time, which is much less evidence
    than 5 seconds. This shows how much separation survives at that length --
    if 1 s chunks were useless, the whole RL premise would be in trouble.
    """
    rule("ONE-SECOND CHUNK CHECK (what the RL layer will actually see)")

    speaker_ids = sorted(speakers)
    same_scores, diff_scores = [], []

    for _ in range(N_PAIRS):
        spk_a, spk_b = rng.sample(speaker_ids, 2)
        f_a1, f_a2 = rng.sample(speakers[spk_a], 2)
        f_b1 = rng.choice(speakers[spk_b])

        w_a1, w_a2, w_b1 = (load_snippet(f) for f in (f_a1, f_a2, f_b1))

        # First 1-second chunk of each.
        c_a1, c_a2, c_b1 = (audio.chunk_waveform(w)[0] for w in (w_a1, w_a2, w_b1))
        e_a1, e_a2, e_b1 = enc.embed_batch([c_a1, c_a2, c_b1])
        same_scores.append(encoder.cosine_similarity(e_a1, e_a2))
        diff_scores.append(encoder.cosine_similarity(e_a1, e_b1))

    same_arr, diff_arr = np.array(same_scores), np.array(diff_scores)
    wins = (same_arr[:, None] > diff_arr[None, :]).mean()
    print(f"1s chunks   same mean {same_arr.mean():+.4f}   "
          f"diff mean {diff_arr.mean():+.4f}   "
          f"gap {same_arr.mean() - diff_arr.mean():+.4f}")
    print(f"            P(same > different) = {wins:.4f}")
    print("\nCompare against the 5s numbers above. Shorter audio means a weaker,")
    print("noisier score -- that trade-off is exactly what the RL agent manages.")


def main() -> int:
    config.ensure_dirs()
    config.set_seeds()
    rng = random.Random(config.SEED)

    check_environment()
    speakers, n_speakers = check_audio_io()

    rule("ENCODER")
    enc = encoder.FrozenSpeakerEncoder()
    n_params = enc.n_parameters()
    n_train = enc.n_parameters(trainable_only=True)
    print(f"parameters     {n_params:,}")
    print(f"trainable      {n_train:,}   (must be 0 -- the encoder is frozen)")
    print(f"budget         {n_params / 1_000_000:.1f}x over the 1M target "
          f"(expected; see Phase 8)")
    assert n_train == 0, "encoder is NOT frozen -- gradients are still enabled"

    ok_min = minimal_check(enc, speakers, rng)
    ok_broad = broad_check(enc, speakers, rng)
    chunk_check(enc, speakers, rng)

    rule("PHASE 1 SUMMARY")
    print(f"minimal check (2 same vs 2 different)   {'PASS' if ok_min else 'FAIL'}")
    print(f"broad check ({N_PAIRS} pairs)                  {'PASS' if ok_broad else 'FAIL'}")
    print(f"encoder frozen                          PASS")
    print(f"no personal audio touched               PASS (LibriSpeech only)")

    if ok_min and ok_broad:
        print("\nPhase 1 PASSED. The pipeline separates speakers. Safe to record.")
        return 0
    print("\nPhase 1 FAILED. Do not proceed to recording until this is resolved.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
