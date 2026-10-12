"""Check the connection to the watch and record what the device is.

    python -m deploy.watch_info
    python -m deploy.watch_info --allow-emulator     for trying the script out

Run this once the watch is connected (voiceauth-android/WATCH_SETUP.md). It
writes results/benchmarks/watch/device_info.json and prints the same facts.

WHY THESE FACTS
---------------
Every on-watch number in the thesis is only meaningful next to what produced
it, so they are recorded once, from the device itself, before anything is
installed:

  CPU types (the "ABI list")  Which kinds of native code the system will run.
                              The Galaxy Watch 4's chip is 64-bit ARM, but
                              that does not settle it: a Wear OS build can
                              still run 32-bit apps only. The APK is chosen
                              from this list, not from the chip.
  Memory                      The watch has about 1.5 GB shared with the
                              system; the app used over 400 MB on the
                              emulator, so this is the tightest limit.
  CPU cores and top speed     What the latency figures are measured on.
  Battery level, temperature  The starting state for every later run. A hot
                              or nearly flat watch slows itself down.

Nothing here is guessed. A fact the device will not give (some files are
closed to adb on production devices) is recorded as null with the reason,
rather than filled in from a specification sheet.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import subprocess

from src import config
from deploy.pull_personal import adb

OUT_DIR = config.ROOT / "results" / "benchmarks" / "watch"
OUT_PATH = OUT_DIR / "device_info.json"

# Wear OS versions are built on fixed Android versions. This is the published
# pairing, used only to label the Android API level the device reports.
WEAR_OS_BY_API = {30: "Wear OS 3 (Android 11)", 33: "Wear OS 4 (Android 13)",
                  34: "Wear OS 5 (Android 14)", 35: "Wear OS 6 (Android 16)",
                  36: "Wear OS 6 (Android 16)"}

PROPS = {
    "manufacturer": "ro.product.manufacturer",
    "model": "ro.product.model",
    "device": "ro.product.device",
    "android_release": "ro.build.version.release",
    "api_level": "ro.build.version.sdk",
    "build_id": "ro.build.display.id",
    "one_ui_version_code": "ro.build.version.oneui",
    "abilist": "ro.product.cpu.abilist",
    "abilist32": "ro.product.cpu.abilist32",
    "abilist64": "ro.product.cpu.abilist64",
    "primary_abi": "ro.product.cpu.abi",
    "soc_model": "ro.soc.model",
    "hardware": "ro.hardware",
    "is_emulator": "ro.kernel.qemu",
    "characteristics": "ro.build.characteristics",
}


def run(*args: str, serial: str | None = None,
        timeout: int = 30) -> subprocess.CompletedProcess:
    cmd = [adb()] + (["-s", serial] if serial else []) + list(args)
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def shell(serial: str, command: str) -> str:
    """Output of one shell command on the device, or '' if it failed."""
    done = run("shell", command, serial=serial)
    return done.stdout.strip() if done.returncode == 0 else ""


# ---------------------------------------------------------------------------
# parsing. Pure functions, so they can be checked without a device.
# ---------------------------------------------------------------------------

def parse_devices(text: str) -> list[tuple[str, str]]:
    """[(serial, state)] from `adb devices`."""
    out = []
    for line in text.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 2:
            out.append((parts[0], parts[1]))
    return out


def parse_meminfo(text: str) -> dict[str, float | None]:
    """Total and available memory in MB from /proc/meminfo."""
    def mb(key: str) -> float | None:
        hit = re.search(rf"^{key}:\s+(\d+)\s+kB", text, re.M)
        return round(int(hit.group(1)) / 1024, 1) if hit else None
    return {"total_mb": mb("MemTotal"), "available_mb": mb("MemAvailable")}


def parse_battery(text: str) -> dict:
    """Level, temperature and power source from `dumpsys battery`."""
    def number(key: str) -> int | None:
        hit = re.search(rf"^\s*{key}:\s*(-?\d+)", text, re.M)
        return int(hit.group(1)) if hit else None

    def flag(key: str) -> bool | None:
        hit = re.search(rf"^\s*{key}:\s*(true|false)", text, re.M)
        return None if not hit else hit.group(1) == "true"

    level, scale = number("level"), number("scale") or 100
    temp = number("temperature")           # tenths of a degree Celsius
    powered = {k: flag(f"{k} powered") for k in ("AC", "USB", "Wireless")}
    return {
        "level_pct": None if level is None else round(100 * level / scale),
        "temperature_c": None if temp is None else temp / 10.0,
        "voltage_mv": number("voltage"),
        "charge_counter_uah": number("Charge counter"),
        "on_charger": any(v for v in powered.values() if v),
        "powered_by": [k for k, v in powered.items() if v],
    }


def parse_max_freqs(text: str) -> list[int | None]:
    """Per-core top speed in MHz from lines of 'cpuN <kHz or blank>'."""
    out = []
    for line in text.splitlines():
        parts = line.split()
        if parts and parts[0].startswith("cpu"):
            out.append(int(parts[1]) // 1000 if len(parts) > 1 and parts[1].isdigit()
                       else None)
    return out


def parse_storage(text: str) -> dict[str, float | None]:
    """Size and free space of /data in MB from `df -k /data`."""
    for line in text.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 4 and parts[1].isdigit() and parts[3].isdigit():
            return {"data_total_mb": round(int(parts[1]) / 1024),
                    "data_free_mb": round(int(parts[3]) / 1024)}
    return {"data_total_mb": None, "data_free_mb": None}


def choose_apk_abi(abilist: list[str]) -> tuple[str | None, str]:
    """Which watch APK to install, and why, from the device's own list.

    Android installs the first entry of its list that the APK set provides, so
    the choice follows the device's order rather than a preference for 64-bit.
    """
    built = ("arm64-v8a", "armeabi-v7a", "x86_64")
    for abi in abilist:
        if abi in built:
            return abi, f"first entry of the device's list that an APK exists for ({abi})"
    return None, f"none of the built APKs ({', '.join(built)}) is in the device's list"


# ---------------------------------------------------------------------------

def collect(serial: str) -> dict:
    props = {name: shell(serial, f"getprop {prop}") or None
             for name, prop in PROPS.items()}
    api = int(props["api_level"]) if (props["api_level"] or "").isdigit() else None
    abilist = [a for a in (props["abilist"] or "").split(",") if a]

    cores_text = shell(serial, "ls -d /sys/devices/system/cpu/cpu[0-9]*")
    n_cores = len(cores_text.split()) if cores_text else None
    freq_text = shell(
        serial,
        "for c in /sys/devices/system/cpu/cpu[0-9]*; do "
        "echo $(basename $c) $(cat $c/cpufreq/cpuinfo_max_freq 2>/dev/null); done")
    freqs = parse_max_freqs(freq_text)
    readable = [f for f in freqs if f is not None]
    cpuinfo = shell(serial, "cat /proc/cpuinfo")
    cpu_hardware = re.search(r"^Hardware\s*:\s*(.+)$", cpuinfo, re.M)

    wear_app = shell(serial, "dumpsys package com.google.android.wearable.app "
                             "| grep -m1 versionName")
    abi, why = choose_apk_abi(abilist)

    return {
        "recorded": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        # The ADB serial is deliberately not recorded: over Wi-Fi it contains
        # the watch's hardware serial number, and this file is committed.
        "connection": "emulator" if serial.startswith("emulator-") else "adb over Wi-Fi",
        "is_emulator": props["is_emulator"] == "1" or serial.startswith("emulator-"),
        "device": {
            "manufacturer": props["manufacturer"],
            "model": props["model"],
            "device_code": props["device"],
            "build_id": props["build_id"],
            "characteristics": props["characteristics"],
        },
        "os": {
            "android_release": props["android_release"],
            "api_level": api,
            "wear_os": WEAR_OS_BY_API.get(api),
            "wear_os_source": "labelled from the API level the device reports",
            "one_ui_version_code": props["one_ui_version_code"],
            "wear_os_app_version": wear_app.split("=")[-1] if "=" in wear_app else None,
        },
        "cpu": {
            "abilist": abilist,
            "abilist32": [a for a in (props["abilist32"] or "").split(",") if a],
            "abilist64": [a for a in (props["abilist64"] or "").split(",") if a],
            "primary_abi": props["primary_abi"],
            "runs_64bit_apps": bool(props["abilist64"]),
            "soc_model": props["soc_model"],
            "hardware": cpu_hardware.group(1).strip() if cpu_hardware else props["hardware"],
            "cores": n_cores,
            "max_freq_mhz_per_core": freqs,
            "max_freq_mhz": max(readable) if readable else None,
            "max_freq_note": None if readable else
                "cpuinfo_max_freq was not readable over adb on this device",
        },
        "memory": parse_meminfo(shell(serial, "cat /proc/meminfo")),
        "storage": parse_storage(shell(serial, "df -k /data")),
        "battery": parse_battery(shell(serial, "dumpsys battery")),
        "apk_choice": {"abi": abi, "why": why},
    }


def report(info: dict) -> None:
    d, o, c = info["device"], info["os"], info["cpu"]
    m, s, b = info["memory"], info["storage"], info["battery"]
    print(f"device         {d['manufacturer']} {d['model']} ({d['device_code']})")
    print(f"system         Android {o['android_release']}, API {o['api_level']}"
          f" -> {o['wear_os'] or 'Wear OS version not in the table'}")
    print(f"               One UI code {o['one_ui_version_code']}, build {d['build_id']}")
    print(f"CPU types      {', '.join(c['abilist']) or 'not reported'}")
    print(f"               64-bit apps: {'yes' if c['runs_64bit_apps'] else 'NO, 32-bit only'}")
    print(f"chip           {c['soc_model'] or c['hardware']}, {c['cores']} cores, "
          f"top speed {c['max_freq_mhz'] or 'not readable'} MHz")
    print(f"memory         {m['total_mb']} MB total, {m['available_mb']} MB available now")
    print(f"storage        {s['data_free_mb']} MB free of {s['data_total_mb']} MB")
    print(f"battery        {b['level_pct']}%, {b['temperature_c']} C, "
          f"{'on charger (' + ', '.join(b['powered_by']) + ')' if b['on_charger'] else 'on battery'}")
    a = info["apk_choice"]
    print(f"\nAPK to install {a['abi'] or 'NONE'}: {a['why']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Record what the connected watch is.")
    parser.add_argument("--allow-emulator", action="store_true",
                        help="accept an emulator (writes device_info_emulator.json)")
    args = parser.parse_args(argv)

    listed = parse_devices(run("devices").stdout)
    ready = [serial for serial, state in listed if state == "device"]
    if len(ready) != 1:
        print(f"need exactly one connected device, found: {listed or 'none'}")
        for serial, state in listed:
            if state == "unauthorized":
                print(f"  {serial} is unauthorized: pair again (WATCH_SETUP.md step 4)")
            elif state == "offline":
                print(f"  {serial} is offline: wake the watch and adb connect again")
        if not listed:
            print("  see voiceauth-android/WATCH_SETUP.md, steps 4 and 5")
        return 1

    info = collect(ready[0])
    out_path = OUT_PATH
    if info["is_emulator"]:
        if not args.allow_emulator:
            print(f"{ready[0]} is an emulator, not the watch. Close it, or pass "
                  f"--allow-emulator to try the script out.")
            return 1
        out_path = OUT_DIR / "device_info_emulator.json"

    report(info)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
