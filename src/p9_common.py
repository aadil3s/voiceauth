"""Shared plumbing for Phase 9: where results go, and the guards every script runs.

Phase 9 adds reporting metrics, an SPRT baseline and a VoxCeleb1-O evaluation
on top of the finished Phase 1-8 work. Nothing here changes a Phase 1-8 file
or result. Every Phase 9 output goes under results/phase9/, so the earlier
tables and figures stay exactly as published.

THE GUARDS
----------
  check_caches_on_f()   The C: drive on this machine is nearly full, and the
                        PRD forbids caching anything there. Hugging Face and
                        torch hub only point at F: because src/config.py sets
                        them when it is imported, so this checks the resolved
                        paths at run time instead of trusting that it happened.
  environment_record()  Package versions and hardware, saved next to the
                        results, so every number can be traced to what
                        produced it.
"""

from __future__ import annotations

import ctypes
import datetime as dt
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import pandas as pd

from . import config

PHASE9_DIR = config.RESULTS_DIR / "phase9"
TABLES_DIR = PHASE9_DIR / "tables"
FIGURES_DIR = PHASE9_DIR / "figures"

# Phase 9 seeds. Distinct from the data-split seeds (1337-1340) and the PPO
# seeds (11, 22, 33), so resampling can never line up with a split by accident.
SEED_BOOTSTRAP = config.SEED + 9
N_BOOTSTRAP = 1000


def ensure_dirs() -> None:
    for d in (TABLES_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)


def check_caches_on_f() -> dict[str, str]:
    """Resolve every cache location and refuse to continue if one is on C:."""
    import huggingface_hub.constants as hf
    import torch

    pip_dir = os.environ.get("PIP_CACHE_DIR")
    if not pip_dir:
        done = subprocess.run([sys.executable, "-m", "pip", "cache", "dir"],
                              capture_output=True, text=True, timeout=60)
        pip_dir = done.stdout.strip() or "unknown"

    paths = {
        "huggingface_hub_cache": str(hf.HF_HUB_CACHE),
        "torch_hub": str(torch.hub.get_dir()),
        "speechbrain_savedir": str(config.ENCODER_SAVEDIR),
        "pip_cache": pip_dir,
    }
    bad = {k: v for k, v in paths.items() if not v.upper().startswith("F:")}
    if bad:
        raise RuntimeError(f"cache locations not on F:, refusing to continue: {bad}")
    return paths


def _total_ram_gb() -> float | None:
    """Physical memory, from the Windows API (no extra package needed)."""
    if os.name != "nt":
        return None

    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                    ("total_phys", ctypes.c_ulonglong), ("avail_phys", ctypes.c_ulonglong),
                    ("total_page", ctypes.c_ulonglong), ("avail_page", ctypes.c_ulonglong),
                    ("total_virtual", ctypes.c_ulonglong), ("avail_virtual", ctypes.c_ulonglong),
                    ("avail_ext", ctypes.c_ulonglong)]

    status = MemoryStatus()
    status.length = ctypes.sizeof(MemoryStatus)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return round(status.total_phys / 1024 ** 3, 1)


def environment_record() -> dict:
    from importlib.metadata import PackageNotFoundError, version

    packages = {}
    for name in ("numpy", "scipy", "pandas", "scikit-learn", "matplotlib", "torch",
                 "torchaudio", "speechbrain", "stable-baselines3", "gymnasium",
                 "onnxruntime", "soundfile"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None

    return {
        "recorded": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "ram_gb": _total_ram_gb(),
        "torch_threads": __import__("torch").get_num_threads(),
        "packages": packages,
        "caches": check_caches_on_f(),
    }


def write_environment(name: str = "environment.json") -> Path:
    ensure_dirs()
    path = PHASE9_DIR / name
    path.write_text(json.dumps(environment_record(), indent=2), encoding="utf-8")
    return path


def _markdown(frame: pd.DataFrame) -> str:
    """A plain markdown table, without needing the optional tabulate package."""
    def cell(v) -> str:
        if isinstance(v, float):
            return "" if pd.isna(v) else f"{v:.4g}"
        return str(v)

    cols = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(cell(v) for v in row.tolist()) + " |")
    return "\n".join(lines)


def write_table(frame: pd.DataFrame, name: str, note: str = "") -> tuple[Path, Path]:
    """Write a table as CSV and as markdown, side by side."""
    ensure_dirs()
    csv_path = TABLES_DIR / f"{name}.csv"
    md_path = TABLES_DIR / f"{name}.md"
    frame.to_csv(csv_path, index=False)
    body = (note.strip() + "\n\n" if note else "") + _markdown(frame) + "\n"
    md_path.write_text(body, encoding="utf-8")
    return csv_path, md_path


def save_figure(fig, name: str) -> tuple[Path, Path]:
    """PNG for quick viewing and PDF (vector) for the thesis."""
    ensure_dirs()
    png = FIGURES_DIR / f"{name}.png"
    pdf = FIGURES_DIR / f"{name}.pdf"
    fig.savefig(png, dpi=200, facecolor="white", bbox_inches="tight")
    fig.savefig(pdf, facecolor="white", bbox_inches="tight")
    return png, pdf
