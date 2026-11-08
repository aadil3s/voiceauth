"""Energy per decision on the watch: idle baseline, voltage and the report.

    python -m deploy.watch_energy snapshot LABEL      battery state now (charge, voltage, ...)
    python -m deploy.watch_energy idle --minutes 10   idle baseline with the screen kept on
    python -m deploy.watch_energy report              combine with the app's sustained run

The app's Benchmark screen (Sustained mode, 10 min) runs the per-second
pipeline continuously and records the battery charge counter before and
after. That figure includes everything the watch draws meanwhile: screen,
radios, system. This script adds the two things a paper figure needs:

  * an IDLE BASELINE: the same watch, the same screen state (kept on, as the
    benchmark keeps it on), the app open but not computing, for the same
    length of time; its drain rate is subtracted;
  * the BATTERY VOLTAGE, read with `adb shell dumpsys battery`, to turn charge
    (microamp-hours) into energy (millijoules): 1 uAh at V volts = 3.6 V mJ.

Energy per one-second chunk = (benchmark charge - idle rate x benchmark
duration) / chunks processed, converted at the mean voltage. Energy per
decision = energy per chunk x mean chunks per decision, for each method,
using the held-out means measured in Phases 7 and 9.

What it does NOT include: the microphone and audio capture (the benchmark
feeds a synthetic signal), so it is the cost of the computation per decision.
Snapshots go to results/benchmarks/watch/energy/ (no audio, no identifiers).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import subprocess
import time
from pathlib import Path

from src import config
from deploy.pull_personal import adb

OUT = config.ROOT / "results" / "benchmarks" / "watch" / "energy"
BENCH_ROOT = config.ROOT / "results" / "benchmarks"

# Mean one-second chunks per decision on the LibriSpeech held-out pool
# (results/tables/demo_policy_comparison.csv, results/phase9/tables/*).
MEAN_CHUNKS = {
    "PPO, mean of 3 seeds": 1.161,
    "hand-tuned rule (3 constants)": 1.497,
    "per-chunk rule (10 constants)": 1.553,
    "SPRT (reward-tuned)": 1.421,
    "SPRT, capped at 3, matched to PPO audio": 1.159,
    "fixed, 1 chunk": 1.0,
    "fixed, 3 chunks": 3.0,
    "fixed, 5 chunks": 5.0,
}


def shell(*args: str) -> str:
    r = subprocess.run([adb(), "shell", *args], capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        raise RuntimeError(f"adb shell {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout


def parse_dumpsys(text: str) -> dict:
    """The fields of `dumpsys battery` this script uses."""
    def num(key):
        m = re.search(rf"^\s*{key}:\s*(-?\d+)", text, re.MULTILINE | re.IGNORECASE)
        return int(m.group(1)) if m else None
    plugged = any(re.search(rf"^\s*{k} powered:\s*true", text, re.MULTILINE | re.IGNORECASE)
                  for k in ("AC", "USB", "Wireless", "Dock"))
    return {"level_pct": num("level"), "voltage_mv": num("voltage"),
            "temperature_dc": num("temperature"), "charge_counter_uah": num("Charge counter"),
            "plugged": plugged}


def snapshot(label: str) -> dict:
    s = parse_dumpsys(shell("dumpsys", "battery"))
    s.update({"label": label, "time": dt.datetime.now().isoformat(timespec="seconds"),
              "unix": time.time()})
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"snapshot_{dt.datetime.now():%Y%m%d_%H%M%S}_{label}.json"
    path.write_text(json.dumps(s, indent=2), encoding="utf-8")
    print(f"  {label}: {s['level_pct']}%, {s['voltage_mv']} mV, charge {s['charge_counter_uah']} uAh, "
          f"{'PLUGGED IN' if s['plugged'] else 'on battery'}  -> {path.name}")
    return s


def reconnect() -> bool:
    """Find the watch again over mDNS and connect; True if a device is attached."""
    for _ in range(12):
        r = subprocess.run([adb(), "mdns", "services"], capture_output=True, text=True, timeout=30)
        m = re.search(r"_adb-tls-connect\._tcp\s+(\S+:\d+)", r.stdout)
        if m:
            subprocess.run([adb(), "connect", m.group(1)], capture_output=True, text=True, timeout=30)
        d = subprocess.run([adb(), "devices"], capture_output=True, text=True, timeout=30).stdout
        if any(l.strip().endswith("device") for l in d.splitlines()[1:]):
            return True
        time.sleep(15)
    return False


def idle(minutes: float) -> int:
    """Idle baseline: nothing computing, screen kept on as far as possible.

    The watch's Wi-Fi debugging link drops at times, so the screen-wake key is
    best effort: a failed wake is counted, not fatal. The charge counter keeps
    counting on the watch whatever the link does, so the end reading is valid
    as long as it is taken; before it the watch is found again over mDNS.
    """
    first = snapshot("idle_start")
    if first["plugged"]:
        print("the watch is on its charger: unplug it, then start again")
        return 1
    end = time.time() + minutes * 60
    wakes = failed = 0
    while time.time() < end:
        try:
            shell("input", "keyevent", "KEYCODE_WAKEUP")
            wakes += 1
        except (RuntimeError, subprocess.TimeoutExpired):
            failed += 1
        time.sleep(20)
    print(f"  screen wakes sent {wakes}, failed {failed}")
    if not reconnect():
        print("  could not reach the watch for the end reading: turn Wireless debugging on, "
              "then run: python -m deploy.watch_energy snapshot idle_end")
        return 1
    last = snapshot("idle_end")
    d = first["charge_counter_uah"] - last["charge_counter_uah"]
    secs = last["unix"] - first["unix"]
    print(f"  idle: {d} uAh over {secs:.0f} s = {d / secs:.3f} uAh/s")
    return 0


def energy_per_chunk(bench_charge_uah: float, bench_seconds: float, chunks: int,
                     idle_charge_uah: float, idle_seconds: float, voltage_v: float) -> dict:
    """Net energy per one-second chunk, in millijoules, after the idle baseline."""
    idle_rate = idle_charge_uah / idle_seconds                  # uAh per second
    net = bench_charge_uah - idle_rate * bench_seconds          # uAh due to the computation
    per_chunk_uah = net / chunks
    return {"idle_rate_uah_per_s": idle_rate, "net_charge_uah": net,
            "per_chunk_uah": per_chunk_uah, "per_chunk_mj": per_chunk_uah * voltage_v * 3.6,
            "gross_per_chunk_mj": bench_charge_uah / chunks * voltage_v * 3.6}


def latest(pattern: str, root: Path) -> Path | None:
    hits = sorted(root.glob(pattern), key=lambda p: p.stat().st_mtime)
    return hits[-1] if hits else None


def report() -> int:
    bench = latest("SM-L325F_*/benchmark_*.json", BENCH_ROOT)
    bench_runs = [json.loads(p.read_text(encoding="utf-8"))
                  for p in sorted(BENCH_ROOT.glob("SM-L325F_*/benchmark_*.json"))]
    sustained = [b for b in bench_runs if b.get("mode") == "SUSTAINED"]
    if not sustained:
        print("no Sustained benchmark pulled yet: run it on the watch, then python -m deploy.pull_benchmark")
        return 1
    snaps = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT.glob("snapshot_*.json"))]
    starts = [s for s in snaps if s["label"] == "idle_start"]
    ends = [s for s in snaps if s["label"] == "idle_end"]
    if not starts or not ends:
        print("no idle baseline yet: python -m deploy.watch_energy idle --minutes 10")
        return 1
    i0, i1 = starts[-1], ends[-1]
    idle_q, idle_t = i0["charge_counter_uah"] - i1["charge_counter_uah"], i1["unix"] - i0["unix"]
    # The charge counter publishes in irregular jumps, so an earlier idle_start
    # with the same counter value is an equally valid start: report that window
    # too, as the sensitivity range.
    same = [s for s in starts if s["charge_counter_uah"] == i0["charge_counter_uah"]]
    idle_t_long = i1["unix"] - same[0]["unix"]
    # Voltage while the sustained runs were drawing current, if recorded.
    sus = [s["voltage_mv"] for s in snaps
           if s["label"].startswith(("sustained_", "after_sustained")) and s.get("voltage_mv")]
    volts = sus or [s["voltage_mv"] for s in snaps if s.get("voltage_mv")]
    v = sum(volts) / len(volts) / 1000

    rows = []
    for b in sustained:
        e = energy_per_chunk(b["sustained_charge_used_uah"], 600.0, b["sustained_seconds_processed"],
                             idle_q, idle_t, v)
        rows.append(e)
        print(f"\nsustained run {b.get('id', '?')}: {b['sustained_seconds_processed']} chunks, "
              f"{b['sustained_charge_used_uah']} uAh; gross {e['gross_per_chunk_mj']:.1f} mJ per chunk, "
              f"net of idle {e['per_chunk_mj']:.1f} mJ per chunk")
    per_chunk = sum(r["per_chunk_mj"] for r in rows) / len(rows)
    alt = [energy_per_chunk(b["sustained_charge_used_uah"], 600.0, b["sustained_seconds_processed"],
                            idle_q, idle_t_long, v)["per_chunk_mj"] for b in sustained]
    per_chunk_long = sum(alt) / len(alt)
    print(f"\nmean voltage {v:.3f} V; idle {idle_q} uAh over {idle_t:.0f} s "
          f"(or {idle_t_long:.0f} s from the earlier reading with the same counter value: "
          f"{per_chunk_long:.1f} mJ per chunk)")
    print(f"energy per one-second chunk (net, mean of {len(rows)} run(s)): {per_chunk:.1f} mJ\n")
    table = {name: per_chunk * c for name, c in MEAN_CHUNKS.items()}
    for name, mj in table.items():
        print(f"  {name:<44} {MEAN_CHUNKS[name]:.3f} chunks   {mj:7.1f} mJ per decision")
    record = {"runs": rows, "idle": {"charge_uah": idle_q, "seconds": idle_t,
                                     "seconds_longer_window": idle_t_long},
              "mean_voltage_v": v, "per_chunk_mj": per_chunk,
              "per_chunk_mj_longer_idle_window": per_chunk_long,
              "per_decision_mj": table, "mean_chunks_source": "LibriSpeech held-out pool",
              "excludes": "microphone and audio capture (synthetic input)"}
    (OUT / "energy_report.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"\nwrote {(OUT / 'energy_report.json').relative_to(config.ROOT)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("snapshot"); s.add_argument("label")
    i = sub.add_parser("idle"); i.add_argument("--minutes", type=float, default=10)
    sub.add_parser("report")
    a = ap.parse_args(argv)
    if a.cmd == "snapshot":
        snapshot(a.label)
        return 0
    if a.cmd == "idle":
        return idle(a.minutes)
    return report()


if __name__ == "__main__":
    raise SystemExit(main())
