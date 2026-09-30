"""Copy the app's benchmark results off the watch (or emulator) and summarise.

    python -m deploy.pull_benchmark

The app's Benchmark screen writes benchmark_<id>.csv (one row per
measurement) and benchmark_<id>.json (the summary) under benchmark/ in its
external files folder. This pulls every one into
results/benchmarks/<device>_<date>/ and prints the summaries as one table.

Unlike results/personal/, this folder is NOT gitignored: the benchmark uses
a fixed synthetic test signal, never anyone's voice, so its results can be
committed alongside the other result tables.
"""

from __future__ import annotations

import datetime as dt
import json
import subprocess
from pathlib import Path

from src import config
from deploy.pull_personal import PACKAGE, adb

DEVICE_DIR = f"/sdcard/Android/data/{PACKAGE}/files/benchmark"
OUT_ROOT = config.ROOT / "results" / "benchmarks"

ROWS = [("model_load_ms", "model load"), ("embed_1s_ms", "encoder, 1 s"),
        ("policy_ms", "policy"), ("speech_check_ms", "speech check"),
        ("noise_filter_ms", "noise filter"), ("pipeline_1s_ms", "per second, total"),
        ("embed_5s_ms", "encoder, 5 s"), ("sustained_1s_ms", "sustained, per second")]


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([adb(), *args], capture_output=True, text=True, timeout=120)


def summarise(path: Path) -> None:
    s = json.loads(path.read_text(encoding="utf-8"))
    d = s["device"]
    print(f"\n{path.name}: {d['manufacturer']} {d['model']}, Android {d['android']} "
          f"(API {d['api']}), {d['abi']}, {d['cores']} cores, {d.get('ram_mb', '?')} MB RAM, "
          f"mode {s['mode']}")
    for key, label in ROWS:
        if key in s:
            v = s[key]
            print(f"  {label:<24} median {v['median']:8.1f} ms   p90 {v['p90']:8.1f} ms   n={v['n']}")
    print(f"  memory now {s['rss_mb']:.0f} MB, peak {s['peak_rss_mb']:.0f} MB")
    if "sustained_drift_pct" in s:
        print(f"  drift over the sustained run {s['sustained_drift_pct']:+.1f}%")
    if "charge_per_verification_uah" in s:
        print(f"  battery about {s['charge_per_verification_uah']:.1f} uAh per verification "
              f"(upper bound: includes screen and system draw)")
    after = s.get("state_after", {})
    print(f"  battery {after.get('battery_pct')}%{' (charging)' if after.get('charging') else ''}, "
          f"{after.get('battery_temp_c')} C, thermal status {after.get('thermal_status')}")


def main() -> int:
    devices = [l.split("\t")[0] for l in run("devices").stdout.splitlines()[1:]
               if l.strip().endswith("device")]
    if len(devices) != 1:
        print(f"need exactly one connected device, found {devices or 'none'}")
        return 1
    listing = run("shell", "ls", DEVICE_DIR)
    names = [n.strip() for n in listing.stdout.split() if n.strip().startswith("benchmark_")]
    if not names:
        print("no benchmark results on the device yet (Benchmark screen)")
        return 1
    model = run("shell", "getprop", "ro.product.model").stdout.strip() or devices[0]
    out = OUT_ROOT / f"{model.replace(' ', '_')}_{dt.date.today().isoformat()}"
    out.mkdir(parents=True, exist_ok=True)
    for n in names:
        run("pull", f"{DEVICE_DIR}/{n}", str(out / n))
    print(f"pulled {len(names)} file(s) into {out}")
    for j in sorted(out.glob("benchmark_*.json")):
        summarise(j)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
