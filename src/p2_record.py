"""Phase 2: record enrolment and test audio.

    python -m src.p2_record --list-devices
    python -m src.p2_record --set enrol
    python -m src.p2_record --set test
    python -m src.p2_record --set varied --note "kitchen, extractor fan on"

WHAT GETS RECORDED AND WHY
--------------------------
  enrol   20 utterances -> averaged into ONE template vector. This is "your
          registered voice". Quiet room, normal speaking voice.
  test    20 utterances -> genuine verification attempts. MUST be a separate
          session, ideally a different day.
  varied  10 utterances -> harder conditions: different room, background
          noise, quieter voice, different distance from the mic.

The separate session for `test` is not a nicety. If you record enrolment and
test back to back, the microphone position, room acoustics and even your voice
warmth are identical, and the encoder picks up on all of that. Your results
would look excellent and would be measuring the recording session rather than
your identity. A different day is the honest version.

PRIVACY
-------
Files are written only to data/personal/, which never leaves this machine and
is excluded by .gitignore. Nothing is uploaded. There is no network call in
this script at all.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

from . import audio, config

# Device names containing any of these are NOT real microphones. Recording
# through a voice changer or a loopback would silently invalidate everything.
SUSPICIOUS_DEVICE_MARKERS = (
    "voice changer", "stereo mix", "steam streaming", "virtual",
    "sound mapper", "loopback", "what u hear", "cable",
)

# Level thresholds, in dBFS (see audio.rms_dbfs for what dBFS means).
GOOD_RMS_RANGE = (-32.0, -12.0)
TOO_QUIET_RMS = -45.0
CLIPPING_PEAK = 0.99
SILENCE_AMPLITUDE = 0.005      # below this counts as silence
MAX_SILENCE_FRACTION = 0.60

SET_TARGETS = {
    "enrol": config.N_ENROL,
    "test": config.N_TEST,
    "varied": config.N_VARIED,
}
SET_DIRS = {
    "enrol": config.ENROL_DIR,
    "test": config.TEST_DIR,
    "varied": config.VARIED_DIR,
}

# Phonetically varied prompts (Harvard sentences, public domain). Reading
# different text each time keeps the encoder from latching onto one phrase --
# speaker verification here is text-INDEPENDENT, meaning it should work
# regardless of what you say.
PROMPTS = [
    "The birch canoe slid on the smooth planks.",
    "Glue the sheet to the dark blue background.",
    "It's easy to tell the depth of a well.",
    "These days a chicken leg is a rare dish.",
    "Rice is often served in round bowls.",
    "The juice of lemons makes fine punch.",
    "The box was thrown beside the parked truck.",
    "The hogs were fed chopped corn and garbage.",
    "Four hours of steady work faced us.",
    "A large size in stockings is hard to sell.",
    "The boy was there when the sun rose.",
    "A rod is used to catch pink salmon.",
    "The source of the huge river is the clear spring.",
    "Kick the ball straight and follow through.",
    "Help the woman get back to her feet.",
    "A pot of tea helps to pass the evening.",
    "Smoky fires lack flame and heat.",
    "The soft cushion broke the man's fall.",
    "The salt breeze came across from the sea.",
    "The girl at the booth sold fifty bonds.",
    "The small pup gnawed a hole in the sock.",
    "The fish twisted and turned on the bent hook.",
    "Press the pants and sew a button on the vest.",
    "The swan dive was far short of perfect.",
    "The beauty of the view stunned the young boy.",
    "Two blue fish swam in the tank.",
    "Her purse was full of useless trash.",
    "The colt reared and threw the tall rider.",
    "It snowed, rained, and hailed the same morning.",
    "Read verse out loud for pleasure.",
]


# ---------------------------------------------------------------------------
# device handling
# ---------------------------------------------------------------------------

def list_devices() -> None:
    print("\nINPUT DEVICES\n" + "-" * 70)
    devices = sd.query_devices()
    default_in = sd.default.device[0]
    for i, d in enumerate(devices):
        if d["max_input_channels"] < 1:
            continue
        marker = " <- system default" if i == default_in else ""
        warn = "  [NOT A REAL MIC]" if is_suspicious(d["name"]) else ""
        print(f"  {i:3d}  {d['name']:<50s} {d['max_input_channels']}ch{marker}{warn}")
    print("-" * 70)
    print("Devices marked [NOT A REAL MIC] are virtual or loopback devices.")
    print("Recording through one would invalidate the experiment.")
    print("\nPick one with:  python -m src.p2_record --set enrol --device <N>\n")


def is_suspicious(name: str) -> bool:
    lowered = name.lower()
    return any(marker in lowered for marker in SUSPICIOUS_DEVICE_MARKERS)


def resolve_device(device: int | None) -> tuple[int, str]:
    """Return (index, name) of the device to record from, refusing virtual ones."""
    if device is None:
        device = sd.default.device[0]
        if device is None or device < 0:
            raise SystemExit("No default input device. Use --list-devices and pass --device N.")

    info = sd.query_devices(device)
    if info["max_input_channels"] < 1:
        raise SystemExit(f"Device {device} ({info['name']}) has no input channels.")

    name = info["name"]
    if is_suspicious(name):
        print(f"\n  !!  Device {device} is '{name}'.")
        print("      That looks like a virtual or loopback device, not a physical")
        print("      microphone. Recording through a voice changer or Stereo Mix")
        print("      would make every result in this project meaningless.")
        answer = input("      Type 'yes' if you are certain this is correct: ").strip().lower()
        if answer != "yes":
            raise SystemExit("Aborted. Use --list-devices to pick a real microphone.")
    return int(device), name


# ---------------------------------------------------------------------------
# quality checks
# ---------------------------------------------------------------------------

def assess(waveform: np.ndarray) -> tuple[bool, list[str], dict]:
    """Judge one take. Returns (acceptable, messages, stats)."""
    peak = float(np.max(np.abs(waveform))) if waveform.size else 0.0
    rms = audio.rms_dbfs(waveform)
    silence_fraction = float(np.mean(np.abs(waveform) < SILENCE_AMPLITUDE))

    # The FIRST second matters more than the rest: it is exactly what the RL
    # agent sees as its first chunk. If you start speaking late, chunk 1 is
    # room tone and the agent's opening observation is meaningless noise.
    first_chunk = waveform[:config.CHUNK_SAMPLES]
    first_chunk_rms = audio.rms_dbfs(first_chunk)

    stats = {
        "peak": round(peak, 4),
        "rms_dbfs": round(rms, 2),
        "first_chunk_rms_dbfs": round(first_chunk_rms, 2),
        "silence_fraction": round(silence_fraction, 3),
    }

    problems: list[str] = []
    if peak >= CLIPPING_PEAK:
        problems.append(f"CLIPPING (peak {peak:.3f}) - move back or lower mic gain")
    if rms < TOO_QUIET_RMS:
        problems.append(f"TOO QUIET ({rms:.1f} dBFS) - move closer or raise mic gain")
    if silence_fraction > MAX_SILENCE_FRACTION:
        problems.append(f"MOSTLY SILENCE ({silence_fraction:.0%}) - speak for the whole take")
    if first_chunk_rms < TOO_QUIET_RMS:
        problems.append(
            f"FIRST SECOND IS SILENT ({first_chunk_rms:.1f} dBFS) - start speaking "
            "immediately; the RL agent's first chunk comes from here"
        )

    notes: list[str] = []
    if not problems and not (GOOD_RMS_RANGE[0] <= rms <= GOOD_RMS_RANGE[1]):
        notes.append(f"level {rms:.1f} dBFS is usable but outside the ideal "
                     f"{GOOD_RMS_RANGE[0]:.0f}..{GOOD_RMS_RANGE[1]:.0f} dBFS band")

    return (not problems), problems + notes, stats


def level_bar(rms: float, width: int = 30) -> str:
    """Crude text VU meter, -60..0 dBFS."""
    frac = max(0.0, min(1.0, (rms + 60.0) / 60.0))
    filled = int(frac * width)
    return "[" + "#" * filled + "." * (width - filled) + "]"


# ---------------------------------------------------------------------------
# recording
# ---------------------------------------------------------------------------

def record_once(seconds: float, device: int) -> np.ndarray:
    """Record `seconds` of mono audio at 16 kHz. Blocks until finished."""
    frames = int(seconds * config.SAMPLE_RATE)
    data = sd.rec(
        frames,
        samplerate=config.SAMPLE_RATE,
        channels=config.N_CHANNELS,
        dtype="float32",
        device=device,
    )
    sd.wait()
    return np.ascontiguousarray(data[:, 0], dtype=np.float32)


def countdown(n: int = 3) -> None:
    import time
    for i in range(n, 0, -1):
        print(f"  {i}...", end="", flush=True)
        time.sleep(0.7)
    print("  SPEAK NOW", flush=True)


def next_index(set_dir: Path, set_name: str) -> int:
    """Resume numbering rather than overwriting existing takes."""
    existing = sorted(set_dir.glob(f"{set_name}_*.wav"))
    if not existing:
        return 1
    return max(int(p.stem.split("_")[-1]) for p in existing) + 1


def save_take(path: Path, waveform: np.ndarray) -> None:
    """Write 16-bit PCM WAV at 16 kHz mono.

    PCM_16 rather than float32: it is half the size, universally readable, and
    the quantisation is far below anything the encoder is sensitive to.
    """
    sf.write(str(path), waveform, config.SAMPLE_RATE, subtype="PCM_16")


def append_session_log(set_dir: Path, record: dict) -> None:
    """Record what was captured, when, and on which device.

    Phase 4 reads the timestamps back to check that enrolment and test really
    were separate sessions -- the single most common way this kind of result
    gets accidentally inflated. Contains no audio.
    """
    log_path = set_dir / "session_log.json"
    entries = []
    if log_path.exists():
        entries = json.loads(log_path.read_text(encoding="utf-8"))
    entries.append(record)
    log_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# main flow
# ---------------------------------------------------------------------------

def ethics_banner() -> None:
    print("=" * 70)
    print("PHASE 2: RECORDING")
    print("=" * 70)
    print("Recordings are written only to data/personal/ on this machine.")
    print("Nothing is uploaded. This script makes no network calls.")
    print()
    print("Per the build plan: confirm WSU ethics approval with Farhad for voice")
    print("collection INCLUDING YOUR OWN VOICE, and do not record anyone else")
    print("until you have it.")
    print("=" * 70)


def run_set(set_name: str, count: int, seconds: float, device: int,
            device_name: str, note: str) -> int:
    set_dir = SET_DIRS[set_name]
    set_dir.mkdir(parents=True, exist_ok=True)

    start_index = next_index(set_dir, set_name)
    already = start_index - 1
    if already:
        print(f"\nFound {already} existing take(s) in {set_name}. Continuing from "
              f"{set_name}_{start_index:03d}.")

    remaining = max(0, count - already)
    if remaining == 0:
        print(f"\n'{set_name}' already has {already} takes (target {count}). Nothing to do.")
        return 0

    print(f"\nRecording {remaining} more take(s) of {seconds:.0f}s into {set_dir}")
    print(f"Device: [{device}] {device_name}")
    if set_name == "test":
        print("\nREMINDER: this set must be a DIFFERENT SESSION from enrolment.")
        print("If you recorded enrolment in the last few minutes, stop and come back later.")
    if set_name == "varied":
        print("\nREMINDER: vary the conditions deliberately - different room, some")
        print("background noise, quieter voice, further from the mic.")
        if not note:
            print("Consider passing --note to describe the conditions.")

    print("\nControls after each take:  ENTER = keep,  r = redo,  q = save and quit\n")

    saved = 0
    index = start_index
    while saved < remaining:
        prompt = PROMPTS[(index - 1) % len(PROMPTS)]
        print("-" * 70)
        print(f"Take {index:03d}   ({saved + 1} of {remaining})")
        print(f"Read aloud:  \"{prompt}\"")
        try:
            input("Press ENTER when ready... ")
        except (EOFError, KeyboardInterrupt):
            print("\nStopped.")
            return saved

        countdown()
        waveform = record_once(seconds, device)
        ok, messages, stats = assess(waveform)

        print(f"  level {level_bar(stats['rms_dbfs'])} "
              f"{stats['rms_dbfs']:+.1f} dBFS   peak {stats['peak']:.3f}")
        for m in messages:
            print(f"  ! {m}")
        if ok and not messages:
            print("  quality OK")

        default_action = "keep" if ok else "redo"
        try:
            choice = input(f"  [ENTER]=keep  r=redo  q=quit  (suggested: {default_action}): ")
        except (EOFError, KeyboardInterrupt):
            print("\nStopped.")
            return saved
        choice = choice.strip().lower()

        if choice == "q":
            print("\nStopped by request.")
            return saved
        if choice == "r":
            print("  discarded, retrying\n")
            continue

        path = set_dir / f"{set_name}_{index:03d}.wav"
        save_take(path, waveform)
        append_session_log(set_dir, {
            "file": path.name,
            "set": set_name,
            "recorded_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "seconds": seconds,
            "sample_rate": config.SAMPLE_RATE,
            "device_index": device,
            "device_name": device_name,
            "prompt": prompt,
            "note": note,
            **stats,
        })
        print(f"  saved {path.name}\n")
        saved += 1
        index += 1

    return saved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Record enrolment / test audio.")
    parser.add_argument("--set", choices=sorted(SET_TARGETS), help="which set to record")
    parser.add_argument("--count", type=int, default=None,
                        help="how many takes (default: the target for that set)")
    parser.add_argument("--seconds", type=float, default=config.UTTERANCE_SECONDS)
    parser.add_argument("--device", type=int, default=None, help="input device index")
    parser.add_argument("--note", default="", help="free text describing conditions")
    parser.add_argument("--list-devices", action="store_true")
    args = parser.parse_args(argv)

    config.ensure_dirs()

    if args.list_devices:
        list_devices()
        return 0
    if not args.set:
        parser.print_help()
        print("\nStart with:  python -m src.p2_record --list-devices")
        return 1

    if args.seconds < config.MIN_UTTERANCE_SECONDS:
        print(f"ERROR: --seconds {args.seconds} is below the {config.MIN_UTTERANCE_SECONDS}s "
              f"needed for {config.MAX_CHUNKS} x {config.CHUNK_SECONDS}s chunks.")
        return 1

    ethics_banner()
    device, device_name = resolve_device(args.device)
    count = args.count if args.count is not None else SET_TARGETS[args.set]

    saved = run_set(args.set, count, args.seconds, device, device_name, args.note)

    set_dir = SET_DIRS[args.set]
    total = len(list(set_dir.glob(f"{args.set}_*.wav")))
    print("=" * 70)
    print(f"Saved {saved} take(s) this session. '{args.set}' now has {total}/"
          f"{SET_TARGETS[args.set]}.")
    print(f"Location: {set_dir}")
    if total < SET_TARGETS[args.set]:
        print(f"Run again to record the remaining {SET_TARGETS[args.set] - total}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
