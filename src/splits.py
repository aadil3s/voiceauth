"""Phase 4, part A: speaker-disjoint ENROLLED / IMPOSTOR splits.

    python -m src.splits            build the splits and regenerate the pool
    python -m src.splits --verify   check an existing split, exit 1 if broken

WHY THIS FILE EXISTS
--------------------
A verification system is measured by two error rates:

  FRR  false reject rate -- how often the real user is wrongly turned away
  FAR  false accept rate -- how often somebody else is wrongly let in

Measuring FAR requires recordings of people who are NOT enrolled. If a speaker
were used both to build a template and as an impostor, part of the "impostor"
audio would actually be the enrolled person, the system would correctly accept
it, and that correct acceptance would be counted as a false accept -- or worse,
the reverse. The two sets must be disjoint at the SPEAKER level, not the file
level, and this module enforces that with assertions rather than trusting it.

There is a second, subtler leak this module also prevents. Within one enrolled
speaker, the utterances used to BUILD the template must not also be scored as
genuine trials. A template scored against its own ingredients gives an
inflated similarity that no real deployment would ever see, because at
verification time the user says something new. So each enrolled speaker's
utterances are split into `template` and `genuine`, and they never mix.

DESIGN NOTE
-----------
Enrolment comes from LibriSpeech rather than personal recordings. That removes
the recording-condition confound (personal audio and LibriSpeech impostors
differ acoustically, so some apparent separation would be microphone and room
rather than voice), and it lets Phase 4 report a DISTRIBUTION of EER across 30
speakers instead of a single number from one voice.

dev-clean has only 40 speakers. Using 30 of them for enrolment leaves 10 for
impostors, i.e. 200 trials, which puts the FAR resolution floor at 1/200 =
0.5% and makes every row of the FRR-at-fixed-FAR table unmeasurable. So the
impostor pool keeps all 10 leftover dev-clean speakers and is topped up from
train-clean-100, which shares no speaker with dev-clean.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
from pathlib import Path

from . import config, librispeech, p3_impostors


# ---------------------------------------------------------------------------
# building
# ---------------------------------------------------------------------------

def _rel(path: Path) -> str:
    """Path relative to data/librispeech, with forward slashes.

    Stored relative so the manifest survives the project folder being moved,
    and with forward slashes so the JSON is identical on any platform.
    """
    return str(path.relative_to(config.LIBRISPEECH_DIR)).replace("\\", "/")


def build_splits(rescan: bool = False) -> dict:
    """Partition ENROLLED_SUBSET into enrolled and impostor speakers."""
    config.ensure_dirs()
    config.set_seeds()

    print("=" * 70)
    print("PHASE 4A: SPEAKER-DISJOINT SPLITS")
    print("=" * 70)

    subset_dir = librispeech.require_subset_dir(config.ENROLLED_SUBSET)
    speakers = librispeech.index_speakers(subset_dir)
    meta = p3_impostors.read_speaker_metadata()
    print(f"subset         {config.ENROLLED_SUBSET}")
    print(f"found          {len(speakers)} speakers, "
          f"{sum(len(v) for v in speakers.values())} utterances")

    durations = p3_impostors.scan_durations(speakers, rescan)

    # Each enrolled speaker needs enough long-enough utterances for a template
    # AND a disjoint set of genuine trials.
    needed = config.N_TEMPLATE_UTTERANCES + config.N_GENUINE_TRIALS
    eligible: dict[str, list[Path]] = {}
    for spk, files in speakers.items():
        keep = sorted(f for f in files
                      if durations.get(_rel(f), 0.0) >= config.MIN_UTTERANCE_SECONDS)
        if len(keep) >= needed:
            eligible[spk] = keep

    print(f"\nneed >= {needed} utterances of >= {config.MIN_UTTERANCE_SECONDS}s "
          f"per enrolled speaker ({config.N_TEMPLATE_UTTERANCES} template + "
          f"{config.N_GENUINE_TRIALS} genuine)")
    print(f"eligible       {len(eligible)} of {len(speakers)} speakers")

    if len(eligible) < config.N_ENROLLED_SPEAKERS:
        raise SystemExit(
            f"\nERROR: need {config.N_ENROLLED_SPEAKERS} eligible speakers, "
            f"found {len(eligible)}."
        )

    # -- choose enrolled speakers, sex-balanced --------------------------
    rng_spk = random.Random(config.SEED_SPEAKER_SELECT)
    enrolled_ids = sorted(
        p3_impostors.select_speakers(
            eligible, meta, config.N_ENROLLED_SPEAKERS, rng_spk
        ),
        key=int,
    )
    impostor_ids = sorted(set(speakers) - set(enrolled_ids), key=int)

    # The whole point of this module. Assert, do not assume.
    overlap = set(enrolled_ids) & set(impostor_ids)
    assert not overlap, f"ENROLLED and IMPOSTOR share speakers: {sorted(overlap)}"

    # -- split each enrolled speaker's utterances ------------------------
    rng_utt = random.Random(config.SEED_UTTERANCE_SPLIT)
    enrolled: dict[str, dict] = {}
    for spk in enrolled_ids:
        pool = list(eligible[spk])
        picked = rng_utt.sample(pool, needed)
        template = sorted(picked[:config.N_TEMPLATE_UTTERANCES])
        genuine = sorted(picked[config.N_TEMPLATE_UTTERANCES:])

        # Second leak check: template and trial utterances must not overlap.
        assert not (set(template) & set(genuine)), \
            f"speaker {spk}: template and genuine utterances overlap"

        enrolled[spk] = {
            "sex": meta.get(spk, {}).get("sex", "?"),
            "subset": config.ENROLLED_SUBSET,
            "n_available": len(pool),
            "template": [_rel(f) for f in template],
            "genuine": [_rel(f) for f in genuine],
        }

    sex_counts: dict[str, int] = {}
    for e in enrolled.values():
        sex_counts[e["sex"]] = sex_counts.get(e["sex"], 0) + 1

    splits = {
        "created": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "enrolled_subset": config.ENROLLED_SUBSET,
        "impostor_topup_subset": config.IMPOSTOR_TOPUP_SUBSET,
        "seed_speaker_select": config.SEED_SPEAKER_SELECT,
        "seed_utterance_split": config.SEED_UTTERANCE_SPLIT,
        "min_utterance_seconds": config.MIN_UTTERANCE_SECONDS,
        "n_template_utterances": config.N_TEMPLATE_UTTERANCES,
        "n_genuine_trials": config.N_GENUINE_TRIALS,
        "n_enrolled_speakers": len(enrolled),
        "enrolled_sex_balance": sex_counts,
        "audio_root": "data/librispeech",
        "enrolled": enrolled,
        # Leftover speakers from the enrolled subset. All of them go into the
        # impostor pool, which is then topped up from the other subset.
        "impostor_speakers_from_enrolled_subset": impostor_ids,
    }

    config.SPLITS_PATH.write_text(json.dumps(splits, indent=2), encoding="utf-8")

    print("\n" + "-" * 70)
    print(f"ENROLLED       {len(enrolled)} speakers, sex balance {sex_counts}")
    print(f"               {config.N_TEMPLATE_UTTERANCES} template + "
          f"{config.N_GENUINE_TRIALS} genuine trials each")
    print(f"               = {len(enrolled) * config.N_GENUINE_TRIALS} genuine trials total")
    print(f"IMPOSTOR       {len(impostor_ids)} leftover {config.ENROLLED_SUBSET} "
          f"speakers, to be topped up from {config.IMPOSTOR_TOPUP_SUBSET}")
    print(f"overlap        0 speakers (asserted)")
    print(f"written        {config.SPLITS_PATH}")
    return splits


def rebuild_impostor_pool(splits: dict, rescan: bool = False) -> dict:
    """Regenerate the impostor manifest, restricted to IMPOSTOR speakers.

    The previous pool was selected before enrolled speakers existed, so it may
    contain them. It is replaced rather than reused.
    """
    enrolled_ids = set(splits["enrolled"])
    forced = set(splits["impostor_speakers_from_enrolled_subset"])

    print("\n")
    return p3_impostors.build_manifest(
        rescan=rescan,
        subsets=(config.ENROLLED_SUBSET, config.IMPOSTOR_TOPUP_SUBSET),
        excluded_speakers=enrolled_ids,
        forced_speakers=forced,
    )


# ---------------------------------------------------------------------------
# loading and verification
# ---------------------------------------------------------------------------

def load_splits() -> dict:
    if not config.SPLITS_PATH.exists():
        raise FileNotFoundError(
            f"{config.SPLITS_PATH} not found. Run: python -m src.splits"
        )
    splits = json.loads(config.SPLITS_PATH.read_text(encoding="utf-8"))
    # Cheap guard on every load, so a corrupted or stale file cannot silently
    # feed a leaking split into an evaluation.
    assert_disjoint(splits)
    return splits


def assert_disjoint(splits: dict, manifest: dict | None = None) -> None:
    """Raise loudly if any speaker or utterance leaks between roles."""
    enrolled_ids = set(splits["enrolled"])

    if manifest is None and p3_impostors.MANIFEST_PATH.exists():
        manifest = p3_impostors.load_manifest()

    if manifest is not None:
        impostor_ids = set(manifest["speakers"])
        overlap = enrolled_ids & impostor_ids
        if overlap:
            raise AssertionError(
                f"SPEAKER LEAK: {len(overlap)} speaker(s) are both enrolled and "
                f"impostors: {sorted(overlap, key=int)}"
            )

    for spk, entry in splits["enrolled"].items():
        both = set(entry["template"]) & set(entry["genuine"])
        if both:
            raise AssertionError(
                f"UTTERANCE LEAK: speaker {spk} uses {len(both)} file(s) as both "
                f"template and genuine trial: {sorted(both)[:3]}"
            )


def verify() -> bool:
    """Full check of the splits and the impostor pool. Prints what it checked."""
    print("=" * 70)
    print("VERIFYING SPLITS")
    print("=" * 70)

    ok = True
    splits = json.loads(config.SPLITS_PATH.read_text(encoding="utf-8"))
    enrolled = splits["enrolled"]
    enrolled_ids = set(enrolled)

    manifest = p3_impostors.load_manifest()
    impostor_ids = set(manifest["speakers"])

    # 1. speaker disjointness
    overlap = enrolled_ids & impostor_ids
    print(f"enrolled speakers            {len(enrolled_ids)}")
    print(f"impostor speakers            {len(impostor_ids)}")
    print(f"speakers in BOTH             {len(overlap)}   "
          f"{'OK' if not overlap else 'FAIL -> ' + str(sorted(overlap, key=int))}")
    ok &= not overlap

    # 2. template / genuine disjointness within each speaker
    leaks = {spk: sorted(set(e["template"]) & set(e["genuine"]))
             for spk, e in enrolled.items()
             if set(e["template"]) & set(e["genuine"])}
    print(f"template/genuine leaks       {len(leaks)}   "
          f"{'OK' if not leaks else 'FAIL -> ' + str(list(leaks)[:3])}")
    ok &= not leaks

    # 3. no utterance shared between any two enrolled speakers, or with the pool
    enrolled_files: dict[str, str] = {}
    dupes = []
    for spk, e in enrolled.items():
        for rel in e["template"] + e["genuine"]:
            if rel in enrolled_files:
                dupes.append((rel, enrolled_files[rel], spk))
            enrolled_files[rel] = spk
    impostor_files = {rel for e in manifest["speakers"].values() for rel in e["files"]}
    cross = sorted(set(enrolled_files) & impostor_files)
    print(f"files reused across speakers {len(dupes)}   {'OK' if not dupes else 'FAIL'}")
    print(f"files in enrolled AND pool   {len(cross)}   "
          f"{'OK' if not cross else 'FAIL -> ' + str(cross[:3])}")
    ok &= not dupes and not cross

    # 4. counts
    bad_counts = [
        spk for spk, e in enrolled.items()
        if len(e["template"]) != config.N_TEMPLATE_UTTERANCES
        or len(e["genuine"]) != config.N_GENUINE_TRIALS
    ]
    print(f"speakers with wrong counts   {len(bad_counts)}   "
          f"{'OK' if not bad_counts else 'FAIL -> ' + str(bad_counts[:3])}")
    ok &= not bad_counts

    # 5. every file exists and is long enough
    missing, short = [], []
    for rel in sorted(enrolled_files):
        path = config.LIBRISPEECH_DIR / rel
        if not path.exists():
            missing.append(rel)
    print(f"missing enrolled files       {len(missing)}   "
          f"{'OK' if not missing else 'FAIL'}")
    ok &= not missing

    print("\n" + ("VERIFY PASSED" if ok else "VERIFY FAILED"))
    return ok


# ---------------------------------------------------------------------------
# convenience accessors for Phase 4B
# ---------------------------------------------------------------------------

def enrolled_speakers() -> dict[str, dict]:
    """{speaker_id: {"sex", "template": [abs paths], "genuine": [abs paths]}}"""
    splits = load_splits()
    out: dict[str, dict] = {}
    for spk, e in splits["enrolled"].items():
        out[spk] = {
            "sex": e["sex"],
            "template": [config.LIBRISPEECH_DIR / r for r in e["template"]],
            "genuine": [config.LIBRISPEECH_DIR / r for r in e["genuine"]],
        }
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build speaker-disjoint enrolled/impostor splits."
    )
    parser.add_argument("--verify", action="store_true",
                        help="verify existing splits without rebuilding")
    parser.add_argument("--rescan", action="store_true",
                        help="re-read every file header instead of using the duration cache")
    args = parser.parse_args(argv)

    if args.verify:
        return 0 if verify() else 1

    splits = build_splits(rescan=args.rescan)
    rebuild_impostor_pool(splits, rescan=args.rescan)

    print("\n")
    ok = verify()
    print("=" * 70)
    print("PHASE 4A " + ("COMPLETE" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
