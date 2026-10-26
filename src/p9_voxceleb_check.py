"""Phase 9 M3: VoxCeleb1-O data check (PRD section 6.1).

    python -m src.p9_voxceleb_check

Must pass before any VoxCeleb evaluation. Checks, in order:
  * the audio folder exists, with 40 speakers and 4,874 wav files;
  * every file is 16 kHz mono (read from the header, not decoded);
  * the duration distribution, and how many files are under 5 s;
  * the cleaned trial list (veri_test2.txt, from the official VoxCeleb page) exists,
    has 37,611 trials (18,802 target, 18,809 non-target), and every path in
    it exists; the original list (veri_test.txt, 37,720) is checked if present.
    Note: OpenSLR SLR49's voxceleb1_test_v2.txt is the ORIGINAL 37,720-trial
    list with current id-style paths ("v2" is the dataset version), not the
    cleaned list, so it is accepted only as the original;
  * free space on F:.

Nothing is downloaded, nothing outside data/voxceleb1 is read, and the
result is written to results/phase9/m3_data_check.json. Exit code 0 only if
every required check passes.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf

from . import config, p9_common

VOX_DIR = config.DATA_DIR / "voxceleb1"
WAV_DIR = VOX_DIR / "test" / "wav"
CLEANED_NAMES = ("veri_test2.txt",)
ORIGINAL_NAMES = ("veri_test.txt", "voxceleb1_test_v2.txt")

EXPECTED_SPEAKERS = 40
EXPECTED_FILES = 4874
EXPECTED_CLEANED = (37611, 18802, 18809)     # total, target, non-target
EXPECTED_ORIGINAL = 37720
MIN_FREE_GB = 10

checks: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    checks.append({"check": name, "passed": bool(ok), "detail": detail})
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"   ({detail})" if detail else ""))
    return ok


def find_list(names: tuple[str, ...]) -> Path | None:
    for name in names:
        hits = sorted(VOX_DIR.rglob(name))
        if hits:
            return hits[0]
    return None


def check_trials(path: Path, expected: tuple[int, ...] | int, label: str) -> dict:
    lines = [ln.split() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    bad = [ln for ln in lines if len(ln) != 3 or ln[0] not in ("0", "1")]
    check(f"{label}: every line is '<0|1> <enrol> <test>'", not bad,
          f"{len(bad)} malformed" if bad else f"{len(lines)} lines")
    n = len(lines)
    n_target = sum(ln[0] == "1" for ln in lines if len(ln) == 3)
    n_non = n - n_target
    if isinstance(expected, tuple):
        check(f"{label}: {expected[0]:,} trials, {expected[1]:,} target, {expected[2]:,} non-target",
              (n, n_target, n_non) == expected, f"found {n:,} / {n_target:,} / {n_non:,}")
    else:
        check(f"{label}: {expected:,} trials", n == expected, f"found {n:,}")
    paths = {p for ln in lines if len(ln) == 3 for p in ln[1:]}
    missing = sorted(p for p in paths if not (WAV_DIR / p).is_file())
    check(f"{label}: every path exists under test/wav", not missing,
          f"{len(paths):,} distinct files referenced, {len(missing)} missing"
          + (f", e.g. {missing[:3]}" if missing else ""))
    return {"path": str(path.relative_to(config.ROOT)), "trials": n, "target": n_target,
            "non_target": n_non, "distinct_files": len(paths), "missing_files": len(missing)}


def main() -> int:
    print("=" * 70)
    print("PHASE 9 M3: VOXCELEB1-O DATA CHECK")
    print("=" * 70)
    report: dict = {"wav_dir": str(WAV_DIR.relative_to(config.ROOT))}

    print("\naudio")
    if not check("audio folder exists", WAV_DIR.is_dir(), str(WAV_DIR)):
        return finish(report)
    speakers = sorted(p.name for p in WAV_DIR.iterdir() if p.is_dir())
    files = sorted(WAV_DIR.rglob("*.wav"))
    check(f"{EXPECTED_SPEAKERS} speakers", len(speakers) == EXPECTED_SPEAKERS,
          f"found {len(speakers)}, {speakers[0]} to {speakers[-1]}")
    check(f"{EXPECTED_FILES:,} wav files", len(files) == EXPECTED_FILES, f"found {len(files):,}")

    rates, channels, durations, unreadable = {}, {}, [], []
    for f in files:
        try:
            info = sf.info(str(f))
        except RuntimeError:
            unreadable.append(str(f.relative_to(WAV_DIR)))
            continue
        rates[info.samplerate] = rates.get(info.samplerate, 0) + 1
        channels[info.channels] = channels.get(info.channels, 0) + 1
        durations.append(info.frames / info.samplerate)
    check("every file readable", not unreadable, f"{len(unreadable)} unreadable")
    check("sample rate 16 kHz", set(rates) == {config.SAMPLE_RATE}, f"rates found {rates}")
    check("mono", set(channels) == {1}, f"channel counts found {channels}")

    d = np.array(durations)
    short = int((d < config.MIN_UTTERANCE_SECONDS).sum())
    over12 = int((d > 12.0).sum())
    report["durations_s"] = {
        "n": int(len(d)), "min": float(d.min()), "p05": float(np.percentile(d, 5)),
        "median": float(np.median(d)), "mean": float(d.mean()),
        "p95": float(np.percentile(d, 95)), "max": float(d.max()),
        "total_hours": float(d.sum() / 3600),
        "under_5s": short, "over_12s_onnx_limit": over12}
    print(f"\n  durations: min {d.min():.2f} s, median {np.median(d):.2f} s, "
          f"max {d.max():.2f} s, total {d.sum() / 3600:.1f} h")
    print(f"  under 5 s: {short} of {len(d)} ({100 * short / len(d):.1f}%)")
    print(f"  over 12 s (the exported ONNX model's input limit): {over12} ({100 * over12 / len(d):.1f}%)")
    report["speakers"] = len(speakers)
    report["wav_files"] = len(files)
    report["sample_rates"] = {str(k): v for k, v in rates.items()}
    report["channels"] = {str(k): v for k, v in channels.items()}

    print("\ntrial lists")
    cleaned = find_list(CLEANED_NAMES)
    if check("cleaned trial list present (veri_test2.txt)",
             cleaned is not None,
             str(cleaned.relative_to(config.ROOT)) if cleaned else
             f"not found anywhere under {VOX_DIR.relative_to(config.ROOT)}"):
        report["cleaned_list"] = check_trials(cleaned, EXPECTED_CLEANED, "cleaned list")
    original = find_list(ORIGINAL_NAMES)
    if original is None:
        print("  note  original veri_test.txt not present (optional)")
        report["original_list"] = None
    else:
        report["original_list"] = check_trials(original, EXPECTED_ORIGINAL, "original list")

    print("\ndisk")
    free_gb = shutil.disk_usage(config.ROOT).free / 1e9
    check(f"free space on F: at least {MIN_FREE_GB} GB", free_gb >= MIN_FREE_GB, f"{free_gb:.0f} GB free")
    report["free_gb"] = round(free_gb, 1)
    return finish(report)


def finish(report: dict) -> int:
    passed = sum(c["passed"] for c in checks)
    report["checks"] = checks
    report["all_passed"] = passed == len(checks)
    p9_common.PHASE9_DIR.mkdir(parents=True, exist_ok=True)
    out = p9_common.PHASE9_DIR / "m3_data_check.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n" + "=" * 70)
    print(f"{passed}/{len(checks)} checks passed   -> {out.relative_to(config.ROOT)}")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
