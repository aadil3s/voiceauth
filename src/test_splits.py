"""Negative tests for the split leak detectors.

    python -m src.test_splits

WHY THIS EXISTS
---------------
`splits.verify()` passing tells you nothing on its own. A check that always
returns True passes too. These tests deliberately CORRUPT a copy of the splits
in each of the ways that matter, and fail if the detector does not catch it.

Nothing here touches the real splits.json or impostor_manifest.json -- every
test works on an in-memory copy.
"""

from __future__ import annotations

import copy
import json
import sys

from . import config, p3_impostors, splits


def _load() -> tuple[dict, dict]:
    s = json.loads(config.SPLITS_PATH.read_text(encoding="utf-8"))
    m = p3_impostors.load_manifest()
    return s, m


def expect_raises(name: str, fn) -> bool:
    """Run fn; the test PASSES only if it raises AssertionError."""
    try:
        fn()
    except AssertionError as exc:
        first_line = str(exc).splitlines()[0]
        print(f"  PASS  {name}")
        print(f"        caught: {first_line[:88]}")
        return True
    print(f"  FAIL  {name}")
    print(f"        no AssertionError raised -- the detector is blind to this")
    return False


def expect_ok(name: str, fn) -> bool:
    """Run fn; the test PASSES only if it does NOT raise."""
    try:
        fn()
    except AssertionError as exc:
        print(f"  FAIL  {name}\n        unexpectedly raised: {exc}")
        return False
    print(f"  PASS  {name}")
    return True


def main() -> int:
    print("=" * 70)
    print("LEAK DETECTOR TESTS")
    print("=" * 70)

    good_splits, good_manifest = _load()
    results: list[bool] = []

    print("\nbaseline")
    results.append(expect_ok(
        "clean splits pass",
        lambda: splits.assert_disjoint(good_splits, good_manifest),
    ))

    print("\nspeaker-level leak (enrolled speaker also in the impostor pool)")

    def speaker_leak() -> None:
        s, m = copy.deepcopy(good_splits), copy.deepcopy(good_manifest)
        victim = next(iter(s["enrolled"]))
        # Clone an existing impostor entry under the enrolled speaker's id.
        donor = next(iter(m["speakers"]))
        m["speakers"][victim] = copy.deepcopy(m["speakers"][donor])
        splits.assert_disjoint(s, m)

    results.append(expect_raises("detects enrolled speaker in pool", speaker_leak))

    print("\nutterance-level leak (template utterance reused as a genuine trial)")

    def utterance_leak() -> None:
        s, m = copy.deepcopy(good_splits), copy.deepcopy(good_manifest)
        victim = next(iter(s["enrolled"]))
        # Score the template against one of its own ingredients.
        s["enrolled"][victim]["genuine"][0] = s["enrolled"][victim]["template"][0]
        splits.assert_disjoint(s, m)

    results.append(expect_raises("detects template/genuine overlap", utterance_leak))

    print("\nmultiple simultaneous leaks")

    def both_leaks() -> None:
        s, m = copy.deepcopy(good_splits), copy.deepcopy(good_manifest)
        ids = list(s["enrolled"])
        donor = next(iter(m["speakers"]))
        for victim in ids[:3]:
            m["speakers"][victim] = copy.deepcopy(m["speakers"][donor])
            s["enrolled"][victim]["genuine"][0] = s["enrolled"][victim]["template"][0]
        splits.assert_disjoint(s, m)

    results.append(expect_raises("detects 3 speakers leaking at once", both_leaks))

    print("\nsubset disjointness (the assumption Option C depends on)")

    def subset_check() -> None:
        from . import librispeech
        _, source = librispeech.index_subsets(
            (config.ENROLLED_SUBSET, config.IMPOSTOR_TOPUP_SUBSET)
        )
        # index_subsets raises if a speaker id appears in two subsets.
        assert len(source) > 0, "no speakers indexed"

    results.append(expect_ok(
        f"{config.ENROLLED_SUBSET} and {config.IMPOSTOR_TOPUP_SUBSET} share no speaker",
        subset_check,
    ))

    passed, total = sum(results), len(results)
    print("\n" + "=" * 70)
    print(f"{passed}/{total} tests passed")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
