"""Copy the app's personal result files off the phone or watch.

    python -m deploy.pull_personal

The app writes two CSVs into its external files folder on the device:

    personal/phase3_trials.csv          enrolment experiment trials (Trial screen)
    personal/phase4_verifications.csv   every verification attempt (Verify screen)

This pulls them with adb into results/personal/<device>_<date>/, which is
gitignored: personal voice results never reach git, and never mix with the
LibriSpeech research numbers (PRD section 3). The CSVs hold scores and
decisions only, never audio or voiceprints.

adb is found through ANDROID_SDK_ROOT (F:\\Android on the development
machine). Exactly one device or emulator must be connected.
"""

from __future__ import annotations

import datetime as dt
import os
import subprocess
from pathlib import Path

from src import config

PACKAGE = "au.edu.westernsydney.voiceauth"
DEVICE_DIR = f"/sdcard/Android/data/{PACKAGE}/files/personal"
FILES = ("phase3_trials.csv", "phase4_verifications.csv")
OUT_ROOT = config.ROOT / "results" / "personal"


def adb() -> str:
    sdk = os.environ.get("ANDROID_SDK_ROOT", r"F:\Android")
    return str(Path(sdk) / "platform-tools" / "adb.exe")


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([adb(), *args], capture_output=True, text=True, timeout=60)


def main() -> int:
    devices = [l.split("\t")[0] for l in run("devices").stdout.splitlines()[1:]
               if l.strip().endswith("device")]
    if len(devices) != 1:
        print(f"need exactly one connected device, found {devices or 'none'}")
        return 1
    model = run("shell", "getprop", "ro.product.model").stdout.strip() or devices[0]
    out = OUT_ROOT / f"{model.replace(' ', '_')}_{dt.date.today().isoformat()}"
    out.mkdir(parents=True, exist_ok=True)

    got = 0
    for name in FILES:
        r = run("pull", f"{DEVICE_DIR}/{name}", str(out / name))
        if r.returncode == 0:
            rows = max(0, len((out / name).read_text(encoding="utf-8").splitlines()) - 1)
            print(f"  {name:<28} {rows:>4} rows")
            got += 1
        else:
            print(f"  {name:<28} not on the device yet")
    print(f"{got} file(s) in {out}")
    return 0 if got else 1


if __name__ == "__main__":
    raise SystemExit(main())
