# Phase 10: reviewer experiments E3 (more PPO seeds) and E4 (reward-weight sensitivity)

Run 16 December 2026. Every number below comes from these runs (files in this folder).
Code: `src/p10_train.py` (training), `src/p10_eval.py` (tuning, evaluation, bootstrap), `src/p10_tables.py`, `src/p10_repro_check.py`. No existing src file, model or result was changed.
New models: `models/phase10/original/` (seeds 44-110), `models/phase10/swapped_fa2_fr1/`, `models/phase10/security_fa5_fr1/` (seeds 11/22/33 each), `models/phase10/repro_check/` (seed 11, check only).

## Method (common to both)

- Data: the cached LibriSpeech chunk scores (`p5_chunks.load_scores`), same RL split (seed 1340). Training split: 20 enrolled speakers, 35 impostor speakers (14,400 episodes: 400 genuine, 14,000 impostor). Held-out pool: 10 enrolled speakers, 200 genuine + 3,000 impostor trials (3,200 episodes). Encoder not re-run.
- PPO: Stable-Baselines3 `PPO("MlpPolicy")`, default hyper-parameters, 200,000 timesteps (SB3 rounds to 200,704), sampling-mode env on the training split, `config.set_seeds()` then env and PPO seeded with the PPO seed, as in `src/p7_train.py`. Only differences: seed, reward weights (E4), and `torch.set_num_threads(1)` so that 6 runs could share the CPU.
- Reward weights for E4 are applied by a subclass of the environment (training) and by setting `config.REWARD_FALSE_ACCEPT/REJECT` inside the evaluation process (tuning code and evaluation env read these at call time).
- Classical rules, each tuned on the training split by grid search to maximise the same (balanced 50/50) reward, with the existing Phase 7/9 code and grids: hand-tuned two-threshold rule (`policies.tune_fixed_k(k=5)` for the final threshold, then `tune_hysteresis` 26x26); truncated SPRT (pooled Gaussian density fitted on the training split as in M2, `p9_sprt.tune`); confidence-interval rule (`p9_review_experiments.family_grid`, M8 selection); fixed length (best k, `policies.choose_best_k`). Matched-audio variants: M8 selection (highest training balanced accuracy with training mean audio <= PPO's training-split mean audio for that setting).
- Check: with the original weights the re-tuned rules reproduce Phase 9 exactly (SPRT alpha/beta and confidence t/z asserted equal to m2_run/m8_run; held-out numbers for all rules and for PPO seeds 11/22/33 equal the published M8 table).
- Paired bootstrap: 1,000 resamples of the 10 held-out enrolled speakers with replacement, seed 1346 (as Phase 9). In each resample the PPO value is the mean over seeds of the per-seed value on the identical resampled trials; reported as PPO-mean minus rule, so negative accuracy = PPO worse, negative audio = PPO uses less audio.
- Doddington rule of 30: an error count marked `*` rests on fewer than 30 errors and the rate is unreliable. With 200 genuine trials, every FRR in this report is unreliable (0 or 1 errors); FAR is unreliable where marked.
- Reward column = mean episode reward, genuine and impostor weighted 50/50, under that row's own reward setting (not comparable across settings).

## E3: ten PPO seeds, original reward (+1 / FA -1 / FR -2 / -0.05 per chunk)

Seeds 11, 22, 33 are the published models (loaded, not retrained); 44, 55, 66, 77, 88, 99, 110 are new.

| system | bal. acc % | FAR % (errors) | FRR % (errors) | mean audio s | p95 s | max s | reward |
|---|---|---|---|---|---|---|---|
| PPO seed 11 | 98.98 | 2.03 (61) | 0.00 (0)* | 1.188 | 2 | 4 | 0.9229 |
| PPO seed 22 | 98.62 | 2.77 (83) | 0.00 (0)* | 1.131 | 2 | 3 | 0.9179 |
| PPO seed 33 | 99.10 | 1.80 (54) | 0.00 (0)* | 1.164 | 2 | 4 | 0.9259 |
| PPO seed 44 | 98.72 | 2.57 (77) | 0.00 (0)* | 1.156 | 2 | 4 | 0.9192 |
| PPO seed 55 | 98.88 | 2.23 (67) | 0.00 (0)* | 1.144 | 2 | 4 | 0.9227 |
| PPO seed 66 | 99.00 | 2.00 (60) | 0.00 (0)* | 1.161 | 2 | 3 | 0.9240 |
| PPO seed 77 | 98.88 | 2.23 (67) | 0.00 (0)* | 1.134 | 2 | 3 | 0.9224 |
| PPO seed 88 | 98.48 | 3.03 (91) | 0.00 (0)* | 1.137 | 2 | 3 | 0.9151 |
| PPO seed 99 | 99.18 | 1.63 (49) | 0.00 (0)* | 1.164 | 2 | 3 | 0.9267 |
| PPO seed 110 | 99.03 | 1.93 (58) | 0.00 (0)* | 1.182 | 2 | 4 | 0.9241 |
| **PPO mean of 10 seeds** | 98.89 | 2.22 (66.7) | 0.00 (0.0) | 1.156 | 2.0 | 3.5 | 0.9221 |
| hand-tuned rule | 98.67 | 2.67 (80) | 0.00 (0)* | 1.497 | 5 | 5 | 0.9080 |
| SPRT | 99.35 | 1.30 (39) | 0.00 (0)* | 1.421 | 3 | 5 | 0.9217 |
| confidence rule | 98.95 | 2.10 (63) | 0.00 (0)* | 1.440 | 4 | 5 | 0.9143 |
| fixed length (best k=2) | 97.63 | 4.73 (142) | 0.00 (0)* | 2.000 | 2 | 2 | 0.8527 |
| hand-tuned rule, matched to PPO audio | 98.17 | 3.17 (95) | 0.50 (1)* | 1.159 | 2 | 5 | 0.9061 |
| confidence rule, matched to PPO audio | 99.42 | 0.67 (20)* | 0.50 (1)* | 1.172 | 2 | 5 | 0.9275 |
| SPRT, matched to PPO audio | 99.22 | 1.07 (32) | 0.50 (1)* | 1.162 | 2 | 5 | 0.9237 |


PPO across the 10 seeds (held-out pool):

| metric | mean | sd | min | max |
|---|---|---|---|---|
| balanced_accuracy_pct | 98.888 | 0.222 | 98.483 | 99.183 |
| far_pct | 2.223 | 0.443 | 1.633 | 3.033 |
| frr_pct | 0.000 | 0.000 | 0.000 | 0.000 |
| fa_errors | 66.700 | 13.292 | 49.000 | 91.000 |
| fr_errors | 0.000 | 0.000 | 0.000 | 0.000 |
| mean_seconds | 1.156 | 0.020 | 1.131 | 1.188 |
| p95_seconds | 2.000 | 0.000 | 2.000 | 2.000 |
#### E4_original
| system | bal. acc % | FAR % (errors) | FRR % (errors) | mean audio s | p95 s | max s | reward |
|---|---|---|---|---|---|---|---|
| PPO seed 11 | 98.98 | 2.03 (61) | 0.00 (0)* | 1.188 | 2 | 4 | 0.9229 |
| PPO seed 22 | 98.62 | 2.77 (83) | 0.00 (0)* | 1.131 | 2 | 3 | 0.9179 |
| PPO seed 33 | 99.10 | 1.80 (54) | 0.00 (0)* | 1.164 | 2 | 4 | 0.9259 |
| **PPO mean of 3 seeds** | 98.90 | 2.20 (66.0) | 0.00 (0.0) | 1.161 | 2.0 | 3.7 | 0.9222 |
| hand-tuned rule | 98.67 | 2.67 (80) | 0.00 (0)* | 1.497 | 5 | 5 | 0.9080 |
| SPRT | 99.35 | 1.30 (39) | 0.00 (0)* | 1.421 | 3 | 5 | 0.9217 |
| confidence rule | 98.95 | 2.10 (63) | 0.00 (0)* | 1.440 | 4 | 5 | 0.9143 |
| fixed length (best k=2) | 97.63 | 4.73 (142) | 0.00 (0)* | 2.000 | 2 | 2 | 0.8527 |
| hand-tuned rule, matched to PPO audio | 98.17 | 3.17 (95) | 0.50 (1)* | 1.159 | 2 | 5 | 0.9061 |
| confidence rule, matched to PPO audio | 99.42 | 0.67 (20)* | 0.50 (1)* | 1.172 | 2 | 5 | 0.9275 |
| SPRT, matched to PPO audio | 99.22 | 1.07 (32) | 0.50 (1)* | 1.162 | 2 | 5 | 0.9237 |

| comparison | d bal. acc (pp) [95% CI] | d audio (s) [95% CI] |
|---|---|---|
| PPO 3-seed mean minus hand-tuned rule | +0.23 [-0.04, +0.53] | -0.336 [-0.418, -0.259] |
| PPO 3-seed mean minus SPRT | -0.45 [-0.84, -0.13] | -0.260 [-0.314, -0.213] |
| PPO 3-seed mean minus confidence rule | -0.05 [-0.26, +0.19] | -0.279 [-0.346, -0.219] |
| PPO 3-seed mean minus fixed length (best k=2) | +1.27 [+0.74, +1.84] | -0.839 [-0.879, -0.795] |
| PPO 3-seed mean minus hand-tuned rule, matched to PPO audio | +0.73 [+0.36, +1.26] | +0.002 [-0.008, +0.012] |
| PPO 3-seed mean minus confidence rule, matched to PPO audio | -0.52 [-1.19, +0.17] | -0.011 [-0.032, +0.007] |
| PPO 3-seed mean minus SPRT, matched to PPO audio | -0.32 [-0.90, +0.36] | -0.001 [-0.017, +0.014] |

| metric | mean | sd | min | max |
|---|---|---|---|---|
| balanced_accuracy_pct | 98.900 | 0.252 | 98.617 | 99.100 |
| far_pct | 2.200 | 0.504 | 1.800 | 2.767 |
| frr_pct | 0.000 | 0.000 | 0.000 | 0.000 |
| fa_errors | 66.000 | 15.133 | 54.000 | 83.000 |
| fr_errors | 0.000 | 0.000 | 0.000 | 0.000 |
| mean_seconds | 1.161 | 0.029 | 1.131 | 1.188 |
| p95_seconds | 2.000 | 0.000 | 2.000 | 2.000 |
| max_seconds | 3.667 | 0.577 | 3.000 | 4.000 |
| mean_reward_balanced | 0.922 | 0.004 | 0.918 | 0.926 |

Training-split mean audio per seed (s): 11: 1.147, 22: 1.105, 33: 1.126; mean 1.126

**Matched-audio budget:** PPO's mean audio on the TRAINING split, 10-seed mean = **1.122 s** (per seed 1.103-1.147 s; the 3-seed value was 1.126 s). The matched-audio rule configurations selected at 1.122 s are the same as in Phase 9 M8.

Paired speaker-level bootstrap, PPO 10-seed mean minus rule:

| comparison | d bal. acc (pp) [95% CI] | d audio (s) [95% CI] |
|---|---|---|
| PPO 10-seed mean minus hand-tuned rule | +0.22 [-0.05, +0.51] | -0.341 [-0.424, -0.263] |
| PPO 10-seed mean minus SPRT | -0.46 [-0.85, -0.15] | -0.265 [-0.320, -0.217] |
| PPO 10-seed mean minus confidence rule | -0.06 [-0.26, +0.17] | -0.284 [-0.352, -0.223] |
| PPO 10-seed mean minus fixed length (best k=2) | +1.26 [+0.71, +1.84] | -0.844 [-0.883, -0.802] |
| PPO 10-seed mean minus hand-tuned rule, matched to PPO audio | +0.72 [+0.34, +1.24] | -0.003 [-0.014, +0.007] |
| PPO 10-seed mean minus confidence rule, matched to PPO audio | -0.53 [-1.19, +0.15] | -0.016 [-0.037, +0.002] |
| PPO 10-seed mean minus SPRT, matched to PPO audio | -0.33 [-0.89, +0.34] | -0.006 [-0.022, +0.008] |


**What E3 shows.** Ten seeds give essentially the same picture as three: PPO 98.89% +- 0.22 (range 98.48-99.18%) balanced accuracy at 1.156 +- 0.020 s of audio, FRR 0 for every seed, worst-case wait 3-4 chunks (never 5), 95th percentile 2 chunks. PPO still saves audio relative to the reward-tuned hand-tuned rule (-0.34 s, CI -0.42 to -0.26) with no loss of accuracy (+0.22 pp, CI includes 0), and it saves about 0.27-0.28 s against SPRT and the confidence rule; but SPRT is more accurate than PPO (-0.46 pp for PPO, CI excludes 0) and the confidence rule matches it, and at PPO's own audio budget SPRT and the confidence rule are not significantly different from PPO while the hand-tuned rule is significantly worse (PPO +0.72 pp). The seed-to-seed spread (0.22 pp sd, 0.70 pp range) is as large as most of the PPO-vs-rule accuracy differences, so single-seed accuracy claims should not be made.

## E4: reward-weight sensitivity

Settings (always +1 correct, -0.05 per chunk): **original** FA -1, FR -2 (reference, recomputed; identical to Phase 9); **swapped** FA -2, FR -1; **security** FA -5, FR -1. PPO: seeds 11/22/33 trained with each setting. Rules re-tuned on the training split with each setting.

Tuned rule parameters (training split):

| setting | hand-tuned (lo, hi, final) | SPRT (alpha, beta) | confidence (t, z) | fixed length |
|---|---|---|---|---|
| original | 0.168, 0.345, 0.248 | 0.0071, 0.0035 | 0.257, 1.2 | k=2, t=0.246 |
| swapped | 0.168, 0.389, 0.288 | 0.0071, 0.0035 (unchanged) | 0.301, 1.8 | k=2, t=0.285 |
| security | 0.168, 0.389, 0.300 | 0.0035, 0.0071 | 0.301, 1.8 | k=2, t=0.311 |

PPO training-split mean audio (matched budget): original 1.126 s (3 seeds), swapped 1.120 s, security 1.116 s.

### Reference: original reward (3 seeds)

| system | bal. acc % | FAR % (errors) | FRR % (errors) | mean audio s | p95 s | max s | reward |
|---|---|---|---|---|---|---|---|
| PPO seed 11 | 98.98 | 2.03 (61) | 0.00 (0)* | 1.188 | 2 | 4 | 0.9229 |
| PPO seed 22 | 98.62 | 2.77 (83) | 0.00 (0)* | 1.131 | 2 | 3 | 0.9179 |
| PPO seed 33 | 99.10 | 1.80 (54) | 0.00 (0)* | 1.164 | 2 | 4 | 0.9259 |
| **PPO mean of 3 seeds** | 98.90 | 2.20 (66.0) | 0.00 (0.0) | 1.161 | 2.0 | 3.7 | 0.9222 |
| hand-tuned rule | 98.67 | 2.67 (80) | 0.00 (0)* | 1.497 | 5 | 5 | 0.9080 |
| SPRT | 99.35 | 1.30 (39) | 0.00 (0)* | 1.421 | 3 | 5 | 0.9217 |
| confidence rule | 98.95 | 2.10 (63) | 0.00 (0)* | 1.440 | 4 | 5 | 0.9143 |
| fixed length (best k=2) | 97.63 | 4.73 (142) | 0.00 (0)* | 2.000 | 2 | 2 | 0.8527 |
| hand-tuned rule, matched to PPO audio | 98.17 | 3.17 (95) | 0.50 (1)* | 1.159 | 2 | 5 | 0.9061 |
| confidence rule, matched to PPO audio | 99.42 | 0.67 (20)* | 0.50 (1)* | 1.172 | 2 | 5 | 0.9275 |
| SPRT, matched to PPO audio | 99.22 | 1.07 (32) | 0.50 (1)* | 1.162 | 2 | 5 | 0.9237 |


| comparison | d bal. acc (pp) [95% CI] | d audio (s) [95% CI] |
|---|---|---|
| PPO 3-seed mean minus hand-tuned rule | +0.23 [-0.04, +0.53] | -0.336 [-0.418, -0.259] |
| PPO 3-seed mean minus SPRT | -0.45 [-0.84, -0.13] | -0.260 [-0.314, -0.213] |
| PPO 3-seed mean minus confidence rule | -0.05 [-0.26, +0.19] | -0.279 [-0.346, -0.219] |
| PPO 3-seed mean minus fixed length (best k=2) | +1.27 [+0.74, +1.84] | -0.839 [-0.879, -0.795] |
| PPO 3-seed mean minus hand-tuned rule, matched to PPO audio | +0.73 [+0.36, +1.26] | +0.002 [-0.008, +0.012] |
| PPO 3-seed mean minus confidence rule, matched to PPO audio | -0.52 [-1.19, +0.17] | -0.011 [-0.032, +0.007] |
| PPO 3-seed mean minus SPRT, matched to PPO audio | -0.32 [-0.90, +0.36] | -0.001 [-0.017, +0.014] |


### (a) Swapped: FA -2, FR -1

| system | bal. acc % | FAR % (errors) | FRR % (errors) | mean audio s | p95 s | max s | reward |
|---|---|---|---|---|---|---|---|
| PPO seed 11 | 99.20 | 1.60 (48) | 0.00 (0)* | 1.155 | 2 | 4 | 0.9197 |
| PPO seed 22 | 98.82 | 2.37 (71) | 0.00 (0)* | 1.173 | 2 | 4 | 0.9085 |
| PPO seed 33 | 99.47 | 1.07 (32) | 0.00 (0)* | 1.138 | 2 | 3 | 0.9286 |
| **PPO mean of 3 seeds** | 99.16 | 1.68 (50.3) | 0.00 (0.0) | 1.156 | 2.0 | 3.7 | 0.9189 |
| hand-tuned rule | 99.57 | 0.87 (26)* | 0.00 (0)* | 1.528 | 5 | 5 | 0.9180 |
| SPRT | 99.35 | 1.30 (39) | 0.00 (0)* | 1.421 | 3 | 5 | 0.9152 |
| confidence rule | 99.82 | 0.37 (11)* | 0.00 (0)* | 1.464 | 4 | 5 | 0.9228 |
| fixed length (best k=2) | 99.08 | 1.83 (55) | 0.00 (0)* | 2.000 | 2 | 2 | 0.8725 |
| hand-tuned rule, matched to PPO audio | 99.42 | 0.67 (20)* | 0.50 (1)* | 1.156 | 2 | 5 | 0.9130 |
| confidence rule, matched to PPO audio | 99.42 | 0.67 (20)* | 0.50 (1)* | 1.172 | 2 | 5 | 0.9267 |
| SPRT, matched to PPO audio | 99.22 | 1.07 (32) | 0.50 (1)* | 1.162 | 2 | 5 | 0.9208 |


| comparison | d bal. acc (pp) [95% CI] | d audio (s) [95% CI] |
|---|---|---|
| PPO 3-seed mean minus hand-tuned rule | -0.41 [-0.75, -0.12] | -0.373 [-0.465, -0.290] |
| PPO 3-seed mean minus SPRT | -0.19 [-0.48, +0.11] | -0.266 [-0.320, -0.217] |
| PPO 3-seed mean minus confidence rule | -0.66 [-1.04, -0.36] | -0.309 [-0.385, -0.242] |
| PPO 3-seed mean minus fixed length (best k=2) | +0.08 [-0.12, +0.27] | -0.844 [-0.883, -0.803] |
| PPO 3-seed mean minus hand-tuned rule, matched to PPO audio | -0.26 [-0.79, +0.38] | -0.000 [-0.030, +0.022] |
| PPO 3-seed mean minus confidence rule, matched to PPO audio | -0.26 [-0.79, +0.38] | -0.017 [-0.035, -0.000] |
| PPO 3-seed mean minus SPRT, matched to PPO audio | -0.06 [-0.52, +0.60] | -0.006 [-0.021, +0.006] |


### (b) Security-weighted: FA -5, FR -1

| system | bal. acc % | FAR % (errors) | FRR % (errors) | mean audio s | p95 s | max s | reward |
|---|---|---|---|---|---|---|---|
| PPO seed 11 | 99.57 | 0.87 (26)* | 0.00 (0)* | 1.154 | 2 | 4 | 0.9167 |
| PPO seed 22 | 99.53 | 0.93 (28)* | 0.00 (0)* | 1.154 | 2 | 5 | 0.9155 |
| PPO seed 33 | 99.50 | 1.00 (30) | 0.00 (0)* | 1.149 | 2 | 4 | 0.9139 |
| **PPO mean of 3 seeds** | 99.53 | 0.93 (28.0) | 0.00 (0.0) | 1.153 | 2.0 | 4.3 | 0.9154 |
| hand-tuned rule | 99.75 | 0.50 (15)* | 0.00 (0)* | 1.528 | 5 | 5 | 0.9160 |
| SPRT | 99.38 | 1.23 (37) | 0.00 (0)* | 1.340 | 3 | 5 | 0.8990 |
| confidence rule | 99.82 | 0.37 (11)* | 0.00 (0)* | 1.464 | 4 | 5 | 0.9173 |
| fixed length (best k=2) | 99.25 | 1.00 (30) | 0.50 (1)* | 2.000 | 2 | 2 | 0.8650 |
| hand-tuned rule, matched to PPO audio | 99.57 | 0.37 (11)* | 0.50 (1)* | 1.156 | 2 | 5 | 0.9120 |
| confidence rule, matched to PPO audio | 98.55 | 2.90 (87) | 0.00 (0)* | 1.152 | 2 | 5 | 0.8581 |
| SPRT, matched to PPO audio | 99.22 | 1.07 (32) | 0.50 (1)* | 1.162 | 2 | 5 | 0.9048 |


| comparison | d bal. acc (pp) [95% CI] | d audio (s) [95% CI] |
|---|---|---|
| PPO 3-seed mean minus hand-tuned rule | -0.22 [-0.44, -0.07] | -0.376 [-0.468, -0.294] |
| PPO 3-seed mean minus SPRT | +0.15 [-0.06, +0.38] | -0.187 [-0.235, -0.146] |
| PPO 3-seed mean minus confidence rule | -0.28 [-0.49, -0.14] | -0.312 [-0.385, -0.245] |
| PPO 3-seed mean minus fixed length (best k=2) | +0.28 [-0.11, +0.87] | -0.847 [-0.886, -0.803] |
| PPO 3-seed mean minus hand-tuned rule, matched to PPO audio | -0.03 [-0.44, +0.56] | -0.003 [-0.033, +0.018] |
| PPO 3-seed mean minus confidence rule, matched to PPO audio | +0.98 [+0.62, +1.44] | +0.000 [-0.011, +0.012] |
| PPO 3-seed mean minus SPRT, matched to PPO audio | +0.32 [-0.09, +0.87] | -0.009 [-0.023, +0.002] |


### Compact comparison (held-out pool; PPO = mean of 3 seeds; bal. acc % / mean audio s / worst-case s / reward)

| setting | PPO | hand-tuned | SPRT | confidence rule |
|---|---|---|---|---|
| original (FA -1, FR -2) | 98.90 / 1.161 / 3-4 / 0.9222 | 98.67 / 1.497 / 5 / 0.9080 | 99.35 / 1.421 / 5 / 0.9217 | 98.95 / 1.440 / 5 / 0.9143 |
| swapped (FA -2, FR -1) | 99.16 / 1.156 / 3-4 / 0.9189 | 99.57 / 1.528 / 5 / 0.9180 | 99.35 / 1.421 / 5 / 0.9152 | 99.82 / 1.464 / 5 / 0.9228 |
| security (FA -5, FR -1) | 99.53 / 1.153 / 4-5 / 0.9154 | 99.75 / 1.528 / 5 / 0.9160 | 99.38 / 1.340 / 5 / 0.8990 | 99.82 / 1.464 / 5 / 0.9173 |

PPO minus rule, accuracy pp [95% CI] / audio s [95% CI]:

| setting | vs hand-tuned | vs SPRT | vs confidence rule |
|---|---|---|---|
| original | +0.23 [-0.04, +0.53] / -0.336 [-0.418, -0.259] | -0.45 [-0.84, -0.13] / -0.260 [-0.314, -0.213] | -0.05 [-0.26, +0.19] / -0.279 [-0.346, -0.219] |
| swapped | -0.41 [-0.75, -0.12] / -0.373 [-0.465, -0.290] | -0.19 [-0.48, +0.11] / -0.266 [-0.320, -0.217] | -0.66 [-1.04, -0.36] / -0.309 [-0.385, -0.242] |
| security | -0.22 [-0.44, -0.07] / -0.376 [-0.468, -0.294] | +0.15 [-0.06, +0.38] / -0.187 [-0.235, -0.146] | -0.28 [-0.49, -0.14] / -0.312 [-0.385, -0.245] |

**What E4 shows.** Making false accepts cost more does what it should for every method: PPO's FAR falls from 2.20% (original) to 1.68% (swapped) and 0.93% (security), and FRR stays 0 (0 of 200 genuine trials for every PPO seed and every reward-tuned rule, so FRR is unreliable throughout). The audio result is robust: under every weighting PPO uses about 1.15 s against 1.34-1.53 s for the reward-tuned rules, a saving of 0.19-0.38 s whose CI excludes 0 in every comparison. The accuracy ranking does change: once false accepts cost at least as much as false rejects, the re-tuned hand-tuned rule and the confidence rule become significantly MORE accurate than PPO (by 0.2-0.7 pp, at 0.3-0.4 s more audio), and SPRT is not significantly different; at matched audio, PPO is not significantly different from the hand-tuned rule or SPRT in either new setting, and not different from the confidence rule under the swapped weights; under the security weights it beats the matched confidence rule (+0.98 pp), whose matched configuration happens to be poor at that budget. So the paper's conclusion — PPO's advantage is shorter decisions, not better accuracy, and classical sequential rules match or beat it on accuracy — holds, and is if anything stronger, when false accepts are weighted as worse.

Reliability caveats for E4: all FRRs (<= 1 error) and the low FARs of the hand-tuned rule (15-26 errors), confidence rule (11 errors) and PPO under the security setting (26-30 errors) rest on fewer than 30 errors, so the FAR differences in the security setting are near the resolution of a 3,000-impostor pool. The security-setting PPO seed 22 waited the full 5 chunks at least once (worst case 5), so PPO's "never waits 5 s" property seen under the original reward is not guaranteed under other weightings.

## Deviations and caveats

- Bit-level reproducibility: retraining seed 11 with `src/p10_train.py` (original reward) did not reproduce the published seed-11 policy bit-for-bit: 60 of 3,200 held-out episodes differ; retrained 98.82% / FAR 2.37% / 1.168 s vs published 98.98% / 2.03% / 1.188 s (`repro_check_seed11.json`). Likely cause: single-thread torch (`set_num_threads(1)`) versus the default multi-thread run, or library-version drift. The difference is within the seed spread (sd 0.22 pp), and the procedure is otherwise identical, but the seven new E3 seeds and all E4 policies are "same procedure", not bit-identical continuations. The check model is in `models/phase10/repro_check/` and is not used in any table.
- Balanced reward in the tables is computed with the setting's own weights, so rewards are comparable within a setting only.
- E4 uses 3 seeds per setting; with seed sd ~0.2-0.3 pp the PPO-mean CIs reflect speaker resampling only, not seed variance.
- The matched-audio selection (M8 rule: best training balanced accuracy within PPO's training audio) does not use the reward, so matched rows differ between settings only through the hand-tuned final threshold and the slightly different budgets; the matched confidence rule flips between a good (99.42%) and a poor (98.55%) configuration as the budget moves from 1.120 to 1.116 s, i.e. it is fragile.
- Training ran 6 processes in parallel with another job on the CPU (about 11 min per seed).
