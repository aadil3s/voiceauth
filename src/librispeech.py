"""Locating and indexing LibriSpeech audio.

LibriSpeech is distributed as nested directories, which trips people up:

    LibriSpeech/dev-clean/1272/128104/1272-128104-0000.flac
                          ^^^^  ^^^^^^ ^^^^^^^^^^^^^^^^^^
                          |     |      utterance file
                          |     chapter id (a book chapter)
                          speaker id

So the speaker ID is the FIRST path component under the subset directory, NOT
the folder immediately containing the file. One speaker reads several chapters,
and each chapter is split into many short utterances. If you naively treat each
leaf folder as a speaker you get chapters, not people, and every impostor
"speaker" would actually be several recordings of the same person -- which
would quietly corrupt the whole evaluation.
"""

from __future__ import annotations

from pathlib import Path

from . import config


def find_subsets() -> dict[str, Path]:
    """Return every downloaded LibriSpeech subset, keyed by name.

    e.g. {"dev-clean": Path(.../LibriSpeech/dev-clean), "train-clean-100": ...}
    """
    root = config.LIBRISPEECH_DIR / "LibriSpeech"
    if not root.is_dir():
        return {}
    return {p.name: p for p in sorted(root.iterdir()) if p.is_dir()}


def require_subset(preferred: tuple[str, ...] = ("train-clean-100", "dev-clean")) -> Path:
    """Return the best available subset, preferring the larger one.

    Raises a clear error rather than a confusing empty result if nothing is
    downloaded yet.
    """
    subsets = find_subsets()
    if not subsets:
        raise FileNotFoundError(
            f"No LibriSpeech data found under {config.LIBRISPEECH_DIR}.\n"
            "Download a subset from https://www.openslr.org/12/ and extract it there."
        )
    for name in preferred:
        if name in subsets:
            return subsets[name]
    return next(iter(subsets.values()))


def index_speakers(subset_dir: Path) -> dict[str, list[Path]]:
    """Map speaker id -> sorted list of that speaker's FLAC files.

    Walks the nested chapter directories and groups by speaker, so each key is
    genuinely one person.
    """
    speakers: dict[str, list[Path]] = {}
    for speaker_dir in sorted(subset_dir.iterdir()):
        if not speaker_dir.is_dir():
            continue
        # rglob descends through every chapter folder under this speaker.
        files = sorted(speaker_dir.rglob("*.flac"))
        if files:
            speakers[speaker_dir.name] = files
    return speakers


def index_subsets(names: tuple[str, ...]) -> tuple[dict[str, list[Path]], dict[str, str]]:
    """Index several subsets at once.

    Returns (speaker -> files, speaker -> subset name).

    Safe to merge subsets because LibriSpeech speaker IDs are GLOBAL: an ID
    identifies one person across the whole corpus, and the subsets are disjoint
    by construction (verified: dev-clean and train-clean-100 share 0 speakers).
    So merging cannot silently collide two different people under one key.
    """
    subsets = find_subsets()
    speakers: dict[str, list[Path]] = {}
    source: dict[str, str] = {}
    for name in names:
        if name not in subsets:
            raise FileNotFoundError(
                f"LibriSpeech subset '{name}' not found under {config.LIBRISPEECH_DIR}. "
                f"Available: {sorted(subsets) or 'none'}"
            )
        for spk, files in index_speakers(subsets[name]).items():
            if spk in speakers:
                raise AssertionError(
                    f"speaker {spk} appears in both '{source[spk]}' and '{name}'; "
                    "LibriSpeech subsets are supposed to be disjoint"
                )
            speakers[spk] = files
            source[spk] = name
    return speakers, source


def require_subset_dir(name: str) -> Path:
    """Return one specific subset directory, by name, or fail clearly.

    Use this rather than require_subset() wherever the subset matters:
    require_subset() returns whichever of its preferred names it finds first,
    which is right for "any data will do" and wrong for "must be dev-clean".
    """
    subsets = find_subsets()
    if name not in subsets:
        raise FileNotFoundError(
            f"LibriSpeech subset '{name}' not found under {config.LIBRISPEECH_DIR}. "
            f"Available: {sorted(subsets) or 'none'}"
        )
    return subsets[name]


def filter_by_duration(
    speakers: dict[str, list[Path]],
    min_seconds: float,
    min_utterances: int = 1,
) -> dict[str, list[Path]]:
    """Keep only utterances of at least `min_seconds`, and speakers who still
    have at least `min_utterances` left.

    Filtering UP FRONT rather than skipping short files at sampling time
    matters: if you sample first and skip afterwards, your actual sample size
    silently shrinks and you end up reporting a number computed on far fewer
    pairs than you think. Reading durations costs one header read per file.
    """
    from . import audio

    out: dict[str, list[Path]] = {}
    for speaker, files in speakers.items():
        keep = [f for f in files if audio.duration_seconds(f) >= min_seconds]
        if len(keep) >= min_utterances:
            out[speaker] = keep
    return out


def summarise(subset_dir: Path) -> str:
    speakers = index_speakers(subset_dir)
    n_files = sum(len(v) for v in speakers.values())
    return f"{subset_dir.name}: {len(speakers)} speakers, {n_files} utterances"
