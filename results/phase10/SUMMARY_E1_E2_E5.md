# Phase 10: reviewer experiments E1, E2, E5 (no training, no re-tuning)

All systems are frozen. PPO seeds 11/22/33 are loaded from `models/`. Fixed-k, hand-tuned and per-chunk rules are rebuilt by the deterministic Phase 7 code, which asserts the published thresholds. SPRT is rebuilt from `m2_run.json`. The confidence, matched-audio and capped-at-3 rules are built from the parameters stored in `results/phase9/m8_run.json` and `m9_run.json`. Every system was run through a vectorised replay (`src/p10_common.py`). On the original 3,200-trial held-out pool that replay gives the same per-trial accept/reject and stopping chunk as the Phase 9 evaluation harness for all 19 systems, and the script asserts this. Phase 9 VoxCeleb numbers (zero-shot and M7/M8/M9 recalibrated) are reproduced to every published digit.

Bootstrap settings: 95% intervals by resampling enrolled speakers, 1,000 resamples, seed 1346 (the same draws as `p9_sprt.paired_bootstrap`; one comparison is cross-checked against that function in code). In the tables, "PPO mean" is the mean of the three seeds. Its interval comes from averaging the three seeds inside each resample, and the "sd" is the spread across seeds.

Code: `src/p10_build_pool.py`, `src/p10_common.py`, `src/p10_e1_e2.py`, `src/p10_e5.py`. Embedding cache: `data/embeddings/p10_pool.npz` and `.json`.

---

## E1. Larger held-out LibriSpeech evaluation

**Pool.**
- **Enrolled speakers.** The 10 original held-out dev-clean speakers are kept, with their stored templates and scores. 40 new train-clean-100 speakers are added (seed 1347). None of the new speakers was ever enrolled, used as an impostor, or used in training.
  - **Deviation from the brief:** there were no unused dev-clean speakers. Dev-clean has 40 speakers: 30 are enrolled, and the other 10 were already "forced" into the 50-speaker impostor pool in Phase 3. So all 40 new speakers come from train-clean-100.
  - The 50 enrolled speakers are 25 M / 25 F, balanced using SPEAKERS.TXT.
- **Protocol (same as before).** Each speaker has 30 utterances of at least 5 s: 10 five-second enrolment embeddings are averaged into the template, and 20 are test utterances. Each test is 5 one-second chunk cosine scores from the frozen ECAPA.
- **Impostors.** 40 impostor speakers, 20 M / 20 F, 20 utterances each, 800 utterances in total:
  - the 15 original held-out impostor speakers (300 utterances, cached embeddings);
  - 25 extra unused train-clean-100 speakers (500 utterances).
  - None of these is an enrolled speaker. Every enrolled speaker is scored against all 800 impostor utterances.
- **Trial counts.**
  - Extended pool (50 speakers): 1,000 genuine / 40,000 impostor.
  - Original pool: 200 genuine / 3,000 impostor.
  - The 40 new speakers alone: 800 genuine / 32,000 impostor.
- **Cost.** Encoding took 15.4 min (well under the 35-minute limit), so the count was not reduced.

**Operating points.** Each cell gives the value with its 95% CI. Counts of false accepts (FA) and false rejects (FR) are in parentheses.

| System | Orig. 10 spk BA % | **Ext. 50 spk BA %** | Ext. FAR % (FA/40,000) | Ext. FRR % (FR/1,000) | Ext. mean audio s |
|---|---|---|---|---|---|
| fixed 1 s | 94.55 [93.35, 95.83] | 96.42 [95.81, 96.97] | 6.86 [5.87, 7.92] (2743) | 0.30 [0.00, 0.70] (3) | 1.000 |
| fixed 3 s | 99.07 [98.35, 99.67] | 99.12 [98.68, 99.50] | 1.05 [0.74, 1.41] (422) | 0.70 [0.10, 1.40] (7) | 3.000 |
| fixed 5 s | 98.68 [97.82, 99.45] | 99.00 [98.54, 99.36] | 1.60 [1.18, 2.08] (639) | 0.40 [0.00, 1.00] (4) | 5.000 |
| hand-tuned | 98.67 [97.87, 99.37] | 99.03 [98.58, 99.36] | 1.64 [1.24, 2.11] (656) | 0.30 [0.00, 0.90] (3) | 1.363 [1.313, 1.416] |
| per-chunk | 98.58 [97.75, 99.32] | 98.99 [98.53, 99.33] | 1.72 [1.30, 2.21] (689) | 0.30 [0.00, 0.90] (3) | 1.446 [1.400, 1.496] |
| SPRT | 99.35 [98.78, 99.77] | **99.42 [99.06, 99.70]** | 0.85 [0.58, 1.16] (340) | 0.30 [0.00, 0.90] (3) | 1.330 [1.293, 1.368] |
| confidence rule | 98.95 [98.28, 99.53] | 99.17 [98.75, 99.48] | 1.36 [1.00, 1.75] (543) | 0.30 [0.00, 0.90] (3) | 1.331 [1.288, 1.376] |
| hand-tuned, matched audio | 98.17 [97.47, 98.85] | 98.78 [98.37, 99.12] | 2.04 [1.62, 2.52] (815) | 0.40 [0.00, 0.90] (4) | 1.114 [1.096, 1.133] |
| confidence, matched audio | 99.42 [98.82, 99.88] | 99.36 [98.91, 99.71] | 0.48 [0.31, 0.68] (193) | 0.80 [0.20, 1.70] (8) | 1.112 [1.094, 1.133] |
| SPRT, matched audio | 99.22 [98.58, 99.78] | 99.33 [98.95, 99.65] | 0.73 [0.50, 0.99] (292) | 0.60 [0.10, 1.30] (6) | 1.108 [1.091, 1.126] |
| hand-tuned, capped 3, reward-tuned | 98.92 [98.13, 99.57] | 99.22 [98.81, 99.52] | 1.26 [0.92, 1.64] (503) | 0.30 [0.00, 0.90] (3) | 1.481 [1.437, 1.529] |
| hand-tuned, capped 3, matched | 99.00 [98.28, 99.63] | 99.15 [98.73, 99.50] | 1.00 [0.71, 1.33] (401) | 0.70 [0.10, 1.40] (7) | 1.115 [1.098, 1.134] |
| SPRT, capped 3, reward-tuned | 99.12 [98.48, 99.67] | 99.26 [98.88, 99.55] | 1.09 [0.77, 1.45] (435) | 0.40 [0.00, 1.00] (4) | 1.296 [1.266, 1.327] |
| SPRT, capped 3, matched | 99.05 [98.43, 99.58] | 99.21 [98.82, 99.51] | 1.18 [0.87, 1.53] (473) | 0.40 [0.00, 1.00] (4) | 1.118 [1.102, 1.135] |
| confidence, capped 3, reward-tuned | 98.57 [97.82, 99.23] | 98.94 [98.50, 99.30] | 1.72 [1.31, 2.18] (688) | 0.40 [0.00, 1.00] (4) | 1.260 [1.230, 1.291] |
| confidence, capped 3, matched | 99.63 [99.12, 100.00] | 98.88 [98.27, 99.44] | 0.15 [0.07, 0.24] (59) | 2.10 [1.00, 3.30] (21) | 1.111 [1.096, 1.127] |
| PPO seed 11 | 98.98 [98.40, 99.48] | 99.14 [98.73, 99.47] | 1.32 [0.96, 1.70] (527) | 0.40 [0.00, 1.00] (4) | 1.143 [1.124, 1.164] |
| PPO seed 22 | 98.62 [97.98, 99.15] | 98.97 [98.56, 99.30] | 1.65 [1.28, 2.07] (661) | 0.40 [0.00, 1.00] (4) | 1.102 [1.088, 1.116] |
| PPO seed 33 | 99.10 [98.57, 99.55] | 99.14 [98.67, 99.50] | 1.13 [0.83, 1.47] (452) | 0.60 [0.00, 1.50] (6) | 1.123 [1.106, 1.142] |
| **PPO mean ± sd** | 98.90 ± 0.25 [98.32, 99.39] | **99.08 ± 0.09 [98.65, 99.43]** | 1.37 ± 0.26 [1.02, 1.73] | 0.47 ± 0.12 [0.00, 1.17] | 1.123 ± 0.020 [1.106, 1.141] |

- **How many errors the FRR rests on.** On the extended pool, every system's FRR rests on 3–8 false rejects out of 1,000 genuine trials (21 for the capped matched confidence rule). Two consequences:
  - Differences in FRR between systems are not resolvable.
  - Balanced-accuracy differences are driven mainly by FAR, which rests on hundreds of false accepts.
- **Original pool.** On the original 10-speaker pool, most systems have 0 false rejects out of 200, so the FRR interval there is the degenerate [0, 0].
- **Robustness check.** The 40-new-speakers-only subset (in `E1_operating_points.csv`) gives the same ordering. Examples:
  - PPO mean: 99.12 % at 1.112 s;
  - SPRT: 99.46 % at 1.306 s;
  - SPRT, matched audio: 99.39 % at 1.096 s.

**Paired differences: PPO mean minus each rule**, on the extended pool (50 speakers). A `*` marks a 95% CI that excludes 0. Per-seed results are in `E1_paired_differences.csv`.

| Rule | ΔBA pp, ext. 50 | Δaudio s, ext. 50 | ΔBA pp, orig. 10 (for comparison) |
|---|---|---|---|
| fixed 1 s | +2.66 [+2.28, +3.06]* | +0.123 | +4.35 [+3.44, +5.33]* |
| fixed 3 s | −0.04 [−0.26, +0.20] | −1.877 | −0.17 [−0.35, +0.05] |
| fixed 5 s | +0.08 [−0.07, +0.24] | −3.877 | +0.22 [−0.14, +0.62] |
| hand-tuned | +0.05 [−0.07, +0.15] | −0.241* | +0.23 [−0.04, +0.53] |
| per-chunk | +0.09 [−0.03, +0.20] | −0.324* | +0.32 [+0.01, +0.63]* |
| SPRT | **−0.34 [−0.48, −0.23]*** | −0.207* | −0.45 [−0.84, −0.13]* |
| confidence rule | −0.09 [−0.21, +0.01] | −0.209* | −0.05 [−0.26, +0.19] |
| hand-tuned, matched audio | +0.30 [+0.15, +0.47]* | +0.009* | +0.73 [+0.36, +1.26]* |
| confidence, matched audio | **−0.28 [−0.44, −0.09]*** | +0.010* | −0.52 [−1.19, +0.17] |
| SPRT, matched audio | **−0.25 [−0.41, −0.08]*** | +0.015* | −0.32 [−0.90, +0.36] |
| hand-tuned, capped 3, reward | −0.14 [−0.27, −0.05]* | −0.359* | −0.02 [−0.21, +0.22] |
| hand-tuned, capped 3, matched | −0.07 [−0.22, +0.11] | +0.007* | −0.10 [−0.51, +0.49] |
| SPRT, capped 3, reward | −0.17 [−0.34, −0.01]* | −0.173* | −0.22 [−0.41, +0.01] |
| SPRT, capped 3, matched | −0.13 [−0.19, −0.08]* | +0.005* | −0.15 [−0.21, −0.07]* |
| confidence, capped 3, reward | +0.14 [−0.03, +0.30] | −0.137* | +0.33 [+0.10, +0.57]* |
| confidence, capped 3, matched | +0.21 [−0.24, +0.68] | +0.012* | −0.73 [−1.41, −0.07]* |

**What this means for the paper.**
- The fivefold larger held-out set (50 speakers, 41,000 trials) confirms the Phase 9 picture with much tighter intervals:
  - The BA interval for PPO narrows from about ±0.5 pp to about ±0.4 pp, and its FAR interval from [1.21, 3.36] to [1.02, 1.73].
  - PPO reaches about 99.1 % balanced accuracy at about 1.12 s. That is as accurate as fixed 3 s or 5 s, at a quarter to a fifth of the audio.
- PPO is not more accurate than the best classical rules:
  - SPRT is more accurate by 0.34 pp, at 0.21 s more audio.
  - At matched audio (within 0.015 s), SPRT and the confidence rule are significantly more accurate than PPO, by 0.25–0.28 pp. These differences were not significant on 10 speakers.
  - PPO beats only fixed 1 s and the matched hand-tuned rule.
- The paper should therefore claim **comparable accuracy with the shortest audio among the reward-tuned methods**, not superiority. The paper's FRR claims rest on single-digit error counts and cannot separate the methods.

---

## E2. Minimum-evidence constraint (replay mitigation), no training

**Method.** Each frozen policy was replayed with one change: an *accept* at chunk 1 (or at chunks 1–2) is replaced by *listen*. Rejects are still allowed, and the policy's own later decisions are used unchanged. No PPO run hit a forced reject at chunk 5.

**How the columns are defined.**
- "Gen acc @1 s": the share of genuine trials the unconstrained policy accepts at chunk 1.
- "FA @1 s": false accepts at chunk 1 as a share of all false accepts.

Each constraint cell reads: BA % / FAR % / FRR % / mean audio s.

**Extended LibriSpeech pool (50 speakers; 1,000 genuine / 40,000 impostor)**

| System | Gen acc @1 s | FA @1 s | unconstrained | no accept before 2 s | no accept before 3 s |
|---|---|---|---|---|---|
| hand-tuned | 93.1 % | 202/656 (30.8 %) | 99.03/1.64/0.30/1.36 | 99.06/1.48/0.40/1.40 | 99.07/1.46/0.40/1.43 |
| SPRT | 84.6 % | 74/340 (21.8 %) | 99.42/0.85/0.30/1.33 | 99.40/0.80/0.40/1.35 | 99.43/0.74/0.40/1.38 |
| confidence rule | 90.8 % | 151/543 (27.8 %) | 99.17/1.36/0.30/1.33 | 99.17/1.25/0.40/1.36 | 99.20/1.20/0.40/1.39 |
| SPRT, matched audio | 85.0 % | 75/292 (25.7 %) | 99.33/0.73/0.60/1.11 | 99.31/0.68/0.70/1.13 | 99.29/0.62/0.80/1.16 |
| SPRT, capped 3, matched | 93.2 % | 207/473 (43.8 %) | 99.21/1.18/0.40/1.12 | 99.24/1.01/0.50/1.15 | 99.14/0.92/0.80/1.18 |
| fixed 1 s | 99.7 % | 2743/2743 (100 %) | 96.42/6.86/0.30/1.00 | 98.03/3.65/0.30/1.09 | 98.45/2.59/0.50/1.15 |
| PPO seed 11 | 93.6 % | 230/527 (43.6 %) | 99.14/1.32/0.40/1.14 | 98.91/0.97/1.20/1.17 | 97.69/0.72/3.90/1.20 |
| PPO seed 22 | 95.3 % | 390/661 (59.0 %) | 98.97/1.65/0.40/1.10 | 98.56/1.07/1.80/1.14 | 97.14/0.63/5.10/1.17 |
| PPO seed 33 | 93.6 % | 227/452 (50.2 %) | 99.14/1.13/0.60/1.12 | 98.81/0.78/1.60/1.15 | 97.58/0.54/4.30/1.18 |
| PPO mean | 94.2 % | 51.0 % | 99.08/1.37/0.47/1.12 | 98.76/0.94/1.53/1.16 | 97.47/0.63/4.43/1.18 |

**Original 10-speaker pool (200 genuine / 3,000 impostor)**
- PPO mean:
  - accepts 93.7 % of genuine trials at 1 s, and 51.1 % of its false accepts occur at 1 s;
  - unconstrained: 98.90/2.20/0.00/1.16;
  - no accept before 2 s: 99.09/1.48/0.33/1.24;
  - no accept before 3 s: 99.05/1.07/0.83/1.31.
- On this small pool the FRR rise is only 0 → 1–2 false rejects out of 200 per seed, which is why it is invisible there.
- SPRT: 99.35 → 99.37 → 99.43.

**VoxCeleb1-O**
- The constraint costs PPO much more than the classical rules there, because genuine VoxCeleb scores are low and frozen PPO, made to keep listening, rejects many of them.
- PPO mean:
  - zero-shot (27,536 trials): 86.14 → 83.69 → 80.73 % BA, with audio 1.24 → 1.53 → 1.82 s;
  - M7-recalibrated evaluation half: 94.96 → 93.73 → 92.27 %.
- Classical rules on the same sets:
  - SPRT: 87.85 → 87.68 → 87.49 (zero-shot), 96.50 → 96.48 → 96.40 (recalibrated);
  - hand-tuned: 96.52 → 96.54 → 96.54 (recalibrated).
- The full table, including the label-free-map pool, is in `E2_min_evidence.csv`.

**What this means for the paper.**
- About 85–95 % of genuine LibriSpeech attempts are accepted after a single second by every adaptive policy, so the replay concern applies to all of them, not only to PPO.
  - PPO stands out in that 44–59 % of its false accepts happen at 1 s, against 22–31 % for SPRT and the hand-tuned and confidence rules.
- The classical rules absorb a 2 s or 3 s minimum almost for free: none loses more than 0.10 pp of BA (the matched hand-tuned rule gains 0.30 pp), FAR falls, and audio rises by 0.02–0.10 s.
- Frozen PPO does not absorb it. Forcing it to keep listening makes it reject genuine users: on the 50-speaker pool its FRR rises from 0.47 % to 1.53 % (2 s minimum) and to 4.43 % (3 s minimum), and its BA falls from 99.08 % to 98.76 % and 97.47 %.
- A deployment that needs replay mitigation should therefore either:
  - pair the constraint with a classical rule, or
  - retrain PPO with the constraint inside the environment. This was not done here.

---

## E5. Label-free recalibration for VoxCeleb1-O

**Method.**
- M7's speaker-disjoint halves are reused: seed 1347, 20 calibration and 20 evaluation speakers.
- **Pairs.** Instead of the labelled impostor trials, 10,901 pairs were drawn (seed 1349; the same number as the calibration trials). Each pair is an enrolment file of one calibration speaker against a test file of a *different* calibration speaker. The files come from the calibration half's file lists: 2,413 enrolment files and 1,814 test files, all with at least 5 chunks. No trial label is read. Only the speaker id in the file path is used, to exclude same-speaker pairs.
- **Map.** The same impostor-statistics map is fitted. VoxCeleb pair chunk scores are matched to the mean and sd of the LibriSpeech training-split impostor chunk scores.
- **Applying it.** The map is applied to the evaluation half exactly as M7 does: clip to [−1, 1], same frozen systems, 9,580 trials (6,479 target / 3,101 non-target).
- **Second variant (stricter).** Random calibration file pairs with no identity check at all. 758 of its 10,901 pairs (7.0 %) turned out to be same-speaker pairs.

**Map coefficients.**
| Map | a | b |
|---|---|---|
| M7, labelled impostor trials | 1.0911 | 0.0652 |
| **Label-free, cross-speaker pairs** | **1.0925** | **0.0653** |
| Label-free, random pairs (no identity) | 0.7447 | 0.0517 |

The cross-speaker pair scores (mean 0.0115, sd 0.0827) almost equal the labelled calibration impostor scores (mean 0.0116, sd 0.0828).

**Balanced accuracy % (mean audio s).** Zero-shot is the full M5 common set, 27,536 trials. All other columns use the evaluation half, 9,580 trials, so the zero-shot column is a **different trial set**.

| System | Zero-shot | Eval half, no map | M7 labelled map | **Label-free cross-speaker** | Label-free random pairs |
|---|---|---|---|---|---|
| fixed 1 s | 88.65 (1.00) | 89.48 | 93.10 (1.00) | 93.12 (1.00) | 88.91 (1.00) |
| fixed 3 s | 87.93 (3.00) | 88.79 | 96.92 (3.00) | 96.94 (3.00) | 85.05 (3.00) |
| fixed 5 s | 93.48 (5.00) | 93.86 | 98.61 (5.00) | 98.63 (5.00) | 92.14 (5.00) |
| hand-tuned | 89.99 (1.615) | 90.58 | 96.52 (1.444) | 96.55 (1.445) | 89.70 (2.199) |
| per-chunk | 91.44 (1.562) | 91.84 | 97.40 (1.438) | 97.40 (1.437) | 90.72 (2.014) |
| SPRT | 87.85 (1.607) | 88.85 | 96.50 (1.488) | 96.52 (1.487) | 85.63 (2.138) |
| confidence rule | 89.80 (1.558) | 90.35 | 96.71 (1.417) | 96.71 (1.416) | 89.03 (2.084) |
| hand-tuned, matched audio | 87.47 (1.218) | 88.29 | 95.12 (1.156) | 95.13 (1.155) | 87.09 (1.449) |
| confidence, matched audio | 82.54 (1.495) | 84.03 | 93.70 (1.397) | 93.70 (1.396) | 79.43 (2.002) |
| SPRT, matched audio | 84.25 (1.394) | 85.42 | 94.30 (1.333) | 94.30 (1.332) | 82.27 (1.776) |
| hand-tuned, capped 3, reward | 87.91 (1.472) | 88.64 | 96.27 (1.412) | 96.28 (1.412) | 85.19 (1.801) |
| hand-tuned, capped 3, matched | 84.77 (1.410) | 85.72 | 94.33 (1.363) | 94.35 (1.363) | 82.86 (1.751) |
| SPRT, capped 3, reward | 87.21 (1.438) | 88.08 | 96.06 (1.379) | 96.07 (1.378) | 84.61 (1.763) |
| SPRT, capped 3, matched | 85.74 (1.262) | 86.74 | 94.85 (1.212) | 94.87 (1.212) | 83.62 (1.477) |
| confidence, capped 3, reward | 89.20 (1.396) | 89.87 | 96.46 (1.331) | 96.46 (1.330) | 88.09 (1.706) |
| confidence, capped 3, matched | 75.40 (1.590) | 77.29 | 90.46 (1.606) | 90.48 (1.604) | 69.08 (1.958) |
| PPO seed 11 | 86.62 (1.279) | 87.62 | 95.14 (1.223) | 95.16 (1.223) | 84.83 (1.524) |
| PPO seed 22 | 86.36 (1.188) | 87.29 | 94.93 (1.154) | 94.95 (1.154) | 85.00 (1.342) |
| PPO seed 33 | 85.44 (1.266) | 86.47 | 94.79 (1.215) | 94.79 (1.214) | 83.12 (1.498) |
| PPO mean ± sd | 86.14 ± 0.62 (1.244) | 87.13 | 94.96 ± 0.18 (1.197) | 94.97 ± 0.18 (1.197) | 84.32 ± 1.04 (1.454) |

FAR and FRR for every cell are in `E5_voxceleb_label_free_recalibration.csv`.

**What this means for the paper.**
- Fitting the impostor-statistics map on cross-speaker pairs built by construction gives a = 1.0925, b = 0.0653, versus M7's labelled 1.0911 / 0.0652. Every policy's balanced accuracy then matches M7 to within 0.05 pp, and its audio to within 0.002 s.
- So the M7 recalibration does not depend on labelled test trials. It needs only recordings known to come from different people, for example a public cohort scored against the user's template, which a deployment can obtain without labels.
- The caveat: identity-free random pairing (7 % same-speaker contamination) inflates the impostor spread and gives a poor map (a = 0.745). On that map every method falls below its zero-shot accuracy. The cross-speaker guarantee is therefore what matters.

---

## Caveats and deviations
1. **No dev-clean speakers were available for E1.** All 10 non-enrolled dev-clean speakers were already in the impostor pool, so all 40 new enrolled speakers are from train-clean-100. They are still clean read speech from the same corpus. Their genuine chunk scores average 0.526, against 0.545 for the original 10; their impostor scores average 0.075, against 0.092.
2. **The new enrolled speakers were never part of training.** PPO and every rule were trained or tuned only on the 20 training speakers and the 35 training impostor speakers.
3. **Impostor trials and FRR.** Impostor trials are not independent across enrolled speakers, because the same 800 utterances are used for each. The speaker-level bootstrap accounts for clustering by enrolled speaker only, not by impostor speaker. FRR rests on very few errors (3–8 out of 1,000 for most systems).
4. **E2 tests frozen policies only.** No constrained policy was retrained or re-tuned. PPO's FRR rise under the constraint reflects states it never saw in training.
5. **E5 uses speaker identity, not trial labels.** It excludes same-speaker pairs using the speaker id in file paths. The zero-shot and recalibrated columns are on different trial sets, as in M7.
6. **Unrelated files in this folder.** The `E3_*`, `E4_*`, `SUMMARY_E3_E4.md` and other files in `results/phase10/` not named here were not produced by this run.
