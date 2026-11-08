# On-watch performance, 8 November 2026

Device: Samsung SM-L325F (Wear OS 6 / Android 16, API 36, 32-bit ARM
`armeabi-v7a`, 5 cores up to 1.6 GHz, 1,751 MB RAM), app as installed on
12 October 2026 (fp16 encoder + PPO seed 11). Connected over adb Wi-Fi. Watch
on battery throughout (87% at the start). Input: the app's fixed synthetic
signal (speech-level noise), never a voice, so these files may be committed.

Raw results: `results/benchmarks/SM-L325F_2026-11-08/` (3 Quick, 2 Sustained
runs), battery readings `results/benchmarks/watch/energy/snapshot_*.json`,
calculation `deploy/watch_energy.py` -> `energy/energy_report.json`.

## Latency and memory (3 Quick runs, 100 one-second chunks each)

| Measurement | Median | 90th percentile |
|---|---|---|
| encoder, one 1-second chunk | 434.3-434.8 ms | 439.7-440.9 ms |
| policy, one decision | 0.4-0.5 ms | 1.4-2.4 ms |
| speech check | 0.3 ms | 0.9-1.2 ms |
| whole pipeline per second of audio | 435.6-436.5 ms | 441.0-442.4 ms |
| encoder, one 5-second clip (enrolment sample) | 1,870-1,886 ms | 1,895-1,956 ms |
| model load (encoder + policy) | 621-673 ms | 684-755 ms |
| memory | 284-287 MB resident, peak 519-522 MB | |

Thermal status 0 (none) throughout. A run from 12 October 2026 (filed under
`SM-L325F_2026-10-12/`) gave 435 ms per second of audio: the earlier
informal figure, now reproduced.

## Sustained runs (10 minutes of continuous processing each)

| | Run 1 (`mw73xqmc`) | Run 2 (`mw74f895`) |
|---|---|---|
| seconds of audio processed | 1,376 | 1,260 |
| per second, median / 90th pct | 432.9 / 449.8 ms | 435.1 / 704.3 ms |
| drift, last tenth vs first tenth | -0.0% | +2.9% |
| battery charge used | 32,944 uAh | 32,944 uAh |
| battery at end, temperature | 70%, 39.9 C | 54%, 40.4 C |

Run 2 had a slower tail (90th percentile 704 ms) and processed 8% fewer
seconds; it followed run 1 directly (40.4 C at the end, thermal status still
0) and overlapped a Wi-Fi debugging drop. Both are reported. The identical
charge figures are a coincidence that was checked: the counter read 233,448 ->
200,504 and 189,712 -> 156,768, each exactly 116 steps of 284 uAh.

## Energy

Idle baseline: the app open on its Benchmark screen, nothing computing, screen
kept on by a wake key every 20 s (27 of 30 wakes delivered). Charge counter
152,792 -> 140,580 uAh. The counter publishes in irregular jumps (it can lag by
minutes), so two windows are possible: 1,107 s (11.03 uAh/s) or 1,383 s
(8.83 uAh/s). Voltage over the sustained runs: 4.220 -> 3.907 V, mean 4.06 V.

| Energy per one-second chunk | Run 1 | Run 2 | Mean |
|---|---|---|---|
| gross (everything the watch drew) | 350 mJ | 382 mJ | 366 mJ |
| net of idle, idle window 1,107 s | 280 mJ | 306 mJ | 293 mJ |
| net of idle, idle window 1,383 s | 294 mJ | 321 mJ | 307 mJ |

**Result: about 0.30 J of computation per one-second chunk (range 0.28-0.32 J),
about 0.69 W above idle while processing.** One counter step is 0.9% of a run's
charge.

Energy per decision = 0.30 J x mean chunks per decision (LibriSpeech held-out
pool):

| Method | Mean chunks | Energy per decision |
|---|---|---|
| PPO, mean of 3 seeds | 1.161 | 0.35 J |
| SPRT capped at 3, matched to PPO's audio | 1.159 | 0.35 J |
| SPRT (reward-tuned) | 1.421 | 0.43 J |
| hand-tuned rule | 1.497 | 0.45 J |
| per-chunk rule | 1.553 | 0.47 J |
| fixed 1 / 3 / 5 chunks | 1 / 3 / 5 | 0.30 / 0.90 / 1.50 J |

## Limits

* Computation only: the synthetic input bypasses the microphone and audio
  capture, whose energy is not included.
* The battery gauge updates irregularly; the range above covers the two
  defensible idle windows and the two runs.
* The idle screen condition matched the benchmark for 27 of 30 checks.
* Run 2 was warmer and slower; averaging the two runs includes that.
* One watch, one session, one app build.
