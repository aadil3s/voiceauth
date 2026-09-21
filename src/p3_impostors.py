"""Phase 3: build the impostor pool from LibriSpeech.

    python -m src.p3_impostors
    python -m src.p3_impostors --rescan       # force re-reading durations

WHAT AN IMPOSTOR POOL IS FOR
----------------------------
To measure how often the system wrongly ACCEPTS someone who is not you (the
false accept rate), you need recordings of many people who are not you. Each
one is scored against your enrolment template and should ideally score low.

Sample size sets the resolution of that measurement. With 1000 impostor
samples, the smallest non-zero false accept rate you can observe is 1/1000 =
0.1%. That is why the brief asks for 20 utterances from each of 50 speakers,
and it is worth knowing when you read the FAR=0.01% row of the Phase 4 table:
that row is BELOW the resolution of this pool and is an extrapolation, not a
measurement. Phase 4 will say so explicitly.

WHY 50 SPEAKERS x 20 RATHER THAN 1000 UTTERANCES FROM ANYONE
------------------------------------------------------------
Utterances from the same person are not independent evidence. 1000 utterances
from 5 people would tell you about 5 voices, not 1000. Spreading across 50
speakers is what makes the FAR estimate meaningful.

OUTPUT
------
A manifest at data/impostor_manifest.json listing which files were chosen. The
audio is NOT copied -- it already exists under data/librispeech/ and
duplicating 1000 FLACs would waste disk for no benefit. The manifest records
paths relative to data/librispeech/ so it stays valid if the folder moves.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import sys
from pathlib import Path

from . import audio, config, librispeech

MANIFEST_PATH = config.DATA_DIR / "impostor_manifest.json"
DURATION_CACHE = config.DATA_DIR / "librispeech_durations.json"


# ---------------------------------------------------------------------------
# speaker metadata
# ---------------------------------------------------------------------------

def read_speaker_metadata() -> dict[str, dict]:
    """Parse LibriSpeech's SPEAKERS.TXT.

    Format is pipe-delimited with ';' comment lines:
        ID  | SEX | SUBSET | MINUTES | NAME
    We use it for the sex field so the impostor pool can be balanced.
    """
    path = config.LIBRISPEECH_DIR / "LibriSpeech" / "SPEAKERS.TXT"
    if not path.exists():
        return {}

    meta: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(";") or not line.strip():
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 4:
            continue
        meta[parts[0]] = {
            "sex": parts[1],
            "subset": parts[2],
            "minutes": float(parts[3]) if parts[3] else None,
        }
    return meta


# ---------------------------------------------------------------------------
# duration scanning (cached: reading 28k file headers is slow to repeat)
# ---------------------------------------------------------------------------

def scan_durations(speakers: dict[str, list[Path]], rescan: bool) -> dict[str, float]:
    """Map relative file path -> duration in seconds, cached on disk."""
    cache: dict[str, float] = {}
    if DURATION_CACHE.exists() and not rescan:
        cache = json.loads(DURATION_CACHE.read_text(encoding="utf-8"))

    all_files = [f for files in speakers.values() for f in files]
    todo = [f for f in all_files
            if str(f.relative_to(config.LIBRISPEECH_DIR)).replace("\\", "/") not in cache]

    if todo:
        print(f"reading durations for {len(todo)} files "
              f"({len(all_files) - len(todo)} already cached) ...")
        for i, f in enumerate(todo, 1):
            key = str(f.relative_to(config.LIBRISPEECH_DIR)).replace("\\", "/")
            cache[key] = audio.duration_seconds(f)
            if i % 2000 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}")
        DURATION_CACHE.write_text(json.dumps(cache), encoding="utf-8")
    else:
        print(f"durations for {len(all_files)} files loaded from cache")

    return cache


# ---------------------------------------------------------------------------
# selection
# ---------------------------------------------------------------------------

def select_speakers(
    eligible: dict[str, list[Path]],
    meta: dict[str, dict],
    n_speakers: int,
    rng: random.Random,
    forced: set[str] | None = None,
) -> list[str]:
    """Choose `n_speakers`, balanced by sex where the metadata allows it.

    `forced` speakers are always included and count toward the sex quotas, so
    the pool is topped up AROUND them rather than replacing them.

    WHY BALANCE: the false accept rate depends on who is in the impostor pool.
    A pool made mostly of voices very unlike the enrolled speakers produces a
    flatteringly low FAR that says more about the pool than about the system.
    An even split is the neutral choice and is one fewer thing a reviewer can
    object to.
    """
    forced = {s for s in (forced or set()) if s in eligible}

    def sex_of(spk: str) -> str:
        return meta.get(spk, {}).get("sex", "?")

    by_sex: dict[str, list[str]] = {}
    for spk in sorted(eligible):
        if spk not in forced:
            by_sex.setdefault(sex_of(spk), []).append(spk)

    male = sorted(by_sex.get("M", []))
    female = sorted(by_sex.get("F", []))

    if not male or not female:
        print("  ! sex metadata unavailable or single-sex pool; selecting without balancing")
        pool = sorted(set(eligible) - forced)
        extra = rng.sample(pool, min(n_speakers - len(forced), len(pool)))
        return sorted(forced) + extra

    # Quotas count the forced speakers already in hand.
    half = n_speakers // 2
    have_m = sum(1 for s in forced if sex_of(s) == "M")
    have_f = sum(1 for s in forced if sex_of(s) == "F")

    take_m = max(0, min(half - have_m, len(male)))
    take_f = max(0, min(n_speakers - len(forced) - take_m, len(female)))

    # If one side ran short, top up from the other so the pool still reaches
    # n_speakers -- an unbalanced pool beats an undersized one.
    shortfall = n_speakers - len(forced) - take_m - take_f
    if shortfall > 0:
        if len(male) - take_m >= shortfall:
            take_m += shortfall
        else:
            take_f += min(shortfall, len(female) - take_f)

    chosen = sorted(forced) + rng.sample(male, take_m) + rng.sample(female, take_f)
    rng.shuffle(chosen)
    return chosen


def build_manifest(
    rescan: bool = False,
    subsets: tuple[str, ...] | None = None,
    allowed_speakers: set[str] | None = None,
    forced_speakers: set[str] | None = None,
    excluded_speakers: set[str] | None = None,
) -> dict:
    """Select the impostor pool and write the manifest.

    subsets           which LibriSpeech subsets to draw from
    allowed_speakers  if given, only these speakers may be selected
    forced_speakers   these are always included (the pool is topped up around them)
    excluded_speakers recorded in the manifest as provenance; must not appear

    The exclusion argument exists so the manifest carries proof of WHY a speaker
    is absent. Phase 4 enrols speakers, and any of them appearing here would
    mean measuring the false accept rate partly against the enrolled speaker
    themself, which would quietly flatter the result.
    """
    config.ensure_dirs()
    config.set_seeds()
    rng = random.Random(config.SEED_IMPOSTOR_SELECT)

    print("=" * 70)
    print("PHASE 3: IMPOSTOR POOL")
    print("=" * 70)

    if subsets is None:
        subset = librispeech.require_subset()
        speakers = librispeech.index_speakers(subset)
        source = {s: subset.name for s in speakers}
        subset_label = subset.name
    else:
        speakers, source = librispeech.index_subsets(subsets)
        subset_label = "+".join(subsets)

    print(f"subset         {subset_label}")
    print(f"found          {len(speakers)} speakers, "
          f"{sum(len(v) for v in speakers.values())} utterances")

    excluded_speakers = set(excluded_speakers or ())
    forced_speakers = set(forced_speakers or ())
    if excluded_speakers:
        before = len(speakers)
        speakers = {s: f for s, f in speakers.items() if s not in excluded_speakers}
        print(f"excluded       {before - len(speakers)} enrolled speaker(s) "
              f"-- ENROLLED and IMPOSTOR must stay disjoint")
    if allowed_speakers is not None:
        speakers = {s: f for s, f in speakers.items() if s in allowed_speakers}
        print(f"restricted     to {len(speakers)} allowed speaker(s)")

    assert not (set(speakers) & excluded_speakers), \
        "excluded speakers survived filtering"

    if len(speakers) < config.N_IMPOSTOR_SPEAKERS:
        print(f"\n  ! only {len(speakers)} speakers available but "
              f"{config.N_IMPOSTOR_SPEAKERS} requested.")

    meta = read_speaker_metadata()
    print(f"metadata       {'SPEAKERS.TXT parsed, ' + str(len(meta)) + ' entries' if meta else 'SPEAKERS.TXT not found'}")

    durations = scan_durations(speakers, rescan)

    # Keep only utterances long enough to supply a full set of chunks.
    eligible: dict[str, list[Path]] = {}
    for spk, files in speakers.items():
        keep = []
        for f in files:
            key = str(f.relative_to(config.LIBRISPEECH_DIR)).replace("\\", "/")
            if durations.get(key, 0.0) >= config.MIN_UTTERANCE_SECONDS:
                keep.append(f)
        if len(keep) >= config.N_UTTERANCES_PER_IMPOSTOR:
            eligible[spk] = sorted(keep)

    print(f"\nafter filtering to >= {config.MIN_UTTERANCE_SECONDS}s and "
          f">= {config.N_UTTERANCES_PER_IMPOSTOR} utterances/speaker:")
    print(f"eligible       {len(eligible)} speakers")

    if len(eligible) < config.N_IMPOSTOR_SPEAKERS:
        raise SystemExit(
            f"\nERROR: need {config.N_IMPOSTOR_SPEAKERS} eligible speakers, found "
            f"{len(eligible)}. Download train-clean-100 from https://www.openslr.org/12/"
        )

    missing_forced = forced_speakers - set(eligible)
    if missing_forced:
        print(f"  ! {len(missing_forced)} forced speaker(s) are not eligible and "
              f"will be skipped: {sorted(missing_forced)}")

    chosen = select_speakers(eligible, meta, config.N_IMPOSTOR_SPEAKERS, rng,
                             forced=forced_speakers)

    entries: dict[str, dict] = {}
    for spk in sorted(chosen, key=int):
        files = rng.sample(eligible[spk], config.N_UTTERANCES_PER_IMPOSTOR)
        files = sorted(files)
        rels = [str(f.relative_to(config.LIBRISPEECH_DIR)).replace("\\", "/") for f in files]
        entries[spk] = {
            "sex": meta.get(spk, {}).get("sex", "?"),
            "subset": source.get(spk, "?"),
            "n_utterances": len(rels),
            "total_seconds": round(sum(durations[r] for r in rels), 2),
            "files": rels,
        }

    n_total = sum(e["n_utterances"] for e in entries.values())
    sex_counts: dict[str, int] = {}
    for e in entries.values():
        sex_counts[e["sex"]] = sex_counts.get(e["sex"], 0) + 1
    total_seconds = sum(e["total_seconds"] for e in entries.values())

    subset_counts: dict[str, int] = {}
    for e in entries.values():
        subset_counts[e["subset"]] = subset_counts.get(e["subset"], 0) + 1

    manifest = {
        "created": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "subset": subset_label,
        "subset_counts": subset_counts,
        "seed": config.SEED_IMPOSTOR_SELECT,
        "min_utterance_seconds": config.MIN_UTTERANCE_SECONDS,
        "n_speakers": len(entries),
        "n_utterances_per_speaker": config.N_UTTERANCES_PER_IMPOSTOR,
        "n_utterances_total": n_total,
        "sex_balance": sex_counts,
        "total_audio_seconds": round(total_seconds, 1),
        "audio_root": "data/librispeech",
        # Provenance: proof that no enrolled speaker can appear in this pool.
        "excluded_enrolled_speakers": sorted(excluded_speakers, key=int),
        "forced_speakers": sorted(forced_speakers & set(entries), key=int),
        "speakers": entries,
    }

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\n" + "-" * 70)
    print(f"selected       {len(entries)} speakers x "
          f"{config.N_UTTERANCES_PER_IMPOSTOR} = {n_total} impostor utterances")
    print(f"sex balance    {sex_counts}")
    print(f"by subset      {subset_counts}")
    print(f"total audio    {total_seconds/60:.1f} minutes "
          f"(mean {total_seconds/n_total:.1f}s per utterance)")
    print(f"manifest       {MANIFEST_PATH}")
    print(f"\nFAR resolution: smallest observable non-zero FAR is 1/{n_total} = "
          f"{100.0/n_total:.3f}%.")
    print(f"The 0.01% row of the Phase 4 table is below this and will be flagged")
    print(f"as an extrapolation rather than a measurement.")
    return manifest


# ---------------------------------------------------------------------------
# loading, for later phases
# ---------------------------------------------------------------------------

def load_manifest() -> dict:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"{MANIFEST_PATH} not found. Run: python -m src.p3_impostors"
        )
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def impostor_files() -> list[tuple[str, Path]]:
    """Return [(speaker_id, absolute_path), ...] for the whole pool."""
    manifest = load_manifest()
    out: list[tuple[str, Path]] = []
    for spk, entry in manifest["speakers"].items():
        for rel in entry["files"]:
            out.append((spk, config.LIBRISPEECH_DIR / rel))
    return out


def verify() -> bool:
    """Check every file in the manifest still exists and is long enough."""
    print("\nverifying manifest ...")
    files = impostor_files()
    missing = [p for _, p in files if not p.exists()]
    if missing:
        print(f"  ! {len(missing)} file(s) missing, e.g. {missing[0]}")
        return False

    speakers = {spk for spk, _ in files}
    short = [p for _, p in files
             if audio.duration_seconds(p) < config.MIN_UTTERANCE_SECONDS]
    print(f"  {len(files)} files present, {len(speakers)} distinct speakers")
    print(f"  {len(short)} shorter than {config.MIN_UTTERANCE_SECONDS}s "
          f"(expected 0)")
    return not short


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the LibriSpeech impostor pool.")
    parser.add_argument("--rescan", action="store_true",
                        help="ignore the cached durations and re-read every file header")
    parser.add_argument("--verify-only", action="store_true",
                        help="check an existing manifest without rebuilding it")
    parser.add_argument("--standalone", action="store_true",
                        help="rebuild the Phase 3 pool alone, ignoring src/splits.py "
                             "(this will NOT respect the enrolled/impostor split)")
    args = parser.parse_args(argv)

    if args.verify_only:
        return 0 if verify() else 1

    # Guard: once Phase 4a exists, the impostor pool is no longer independent
    # of it -- it must exclude the enrolled speakers and force-include the
    # leftover dev-clean ones. Rebuilding it from here would silently drop both
    # constraints and produce a pool that looks fine and is wrong.
    if config.SPLITS_PATH.exists() and not args.standalone:
        print("=" * 70)
        print("REFUSING TO REBUILD")
        print("=" * 70)
        print(f"{config.SPLITS_PATH.name} exists, so the impostor pool is tied to it:")
        print("  - it must EXCLUDE the 30 enrolled speakers")
        print("  - it must INCLUDE the leftover enrolled-subset speakers")
        print("Rebuilding from here would drop both and corrupt the evaluation.")
        print("\nRun this instead, which rebuilds both together:")
        print("    python -m src.splits")
        print("\nOr pass --standalone if you really want the Phase 3 pool alone.")
        return 1

    build_manifest(rescan=args.rescan)
    ok = verify()
    print("\n" + "=" * 70)
    print("PHASE 3 " + ("COMPLETE" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
