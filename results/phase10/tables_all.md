#### E3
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

| comparison | d bal. acc (pp) [95% CI] | d audio (s) [95% CI] |
|---|---|---|
| PPO 10-seed mean minus hand-tuned rule | +0.22 [-0.05, +0.51] | -0.341 [-0.424, -0.263] |
| PPO 10-seed mean minus SPRT | -0.46 [-0.85, -0.15] | -0.265 [-0.320, -0.217] |
| PPO 10-seed mean minus confidence rule | -0.06 [-0.26, +0.17] | -0.284 [-0.352, -0.223] |
| PPO 10-seed mean minus fixed length (best k=2) | +1.26 [+0.71, +1.84] | -0.844 [-0.883, -0.802] |
| PPO 10-seed mean minus hand-tuned rule, matched to PPO audio | +0.72 [+0.34, +1.24] | -0.003 [-0.014, +0.007] |
| PPO 10-seed mean minus confidence rule, matched to PPO audio | -0.53 [-1.19, +0.15] | -0.016 [-0.037, +0.002] |
| PPO 10-seed mean minus SPRT, matched to PPO audio | -0.33 [-0.89, +0.34] | -0.006 [-0.022, +0.008] |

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
#### E4_swapped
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

| metric | mean | sd | min | max |
|---|---|---|---|---|
| balanced_accuracy_pct | 99.161 | 0.327 | 98.817 | 99.467 |
| far_pct | 1.678 | 0.653 | 1.067 | 2.367 |
| frr_pct | 0.000 | 0.000 | 0.000 | 0.000 |
| fa_errors | 50.333 | 19.604 | 32.000 | 71.000 |
| fr_errors | 0.000 | 0.000 | 0.000 | 0.000 |
| mean_seconds | 1.156 | 0.018 | 1.138 | 1.173 |
| p95_seconds | 2.000 | 0.000 | 2.000 | 2.000 |
| max_seconds | 3.667 | 0.577 | 3.000 | 4.000 |
| mean_reward_balanced | 0.919 | 0.010 | 0.908 | 0.929 |

Training-split mean audio per seed (s): 11: 1.117, 22: 1.136, 33: 1.107; mean 1.120
#### E4_security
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

| metric | mean | sd | min | max |
|---|---|---|---|---|
| balanced_accuracy_pct | 99.533 | 0.033 | 99.500 | 99.567 |
| far_pct | 0.933 | 0.067 | 0.867 | 1.000 |
| frr_pct | 0.000 | 0.000 | 0.000 | 0.000 |
| fa_errors | 28.000 | 2.000 | 26.000 | 30.000 |
| fr_errors | 0.000 | 0.000 | 0.000 | 0.000 |
| mean_seconds | 1.153 | 0.003 | 1.149 | 1.154 |
| p95_seconds | 2.000 | 0.000 | 2.000 | 2.000 |
| max_seconds | 4.333 | 0.577 | 4.000 | 5.000 |
| mean_reward_balanced | 0.915 | 0.001 | 0.914 | 0.917 |

Training-split mean audio per seed (s): 11: 1.117, 22: 1.116, 33: 1.115; mean 1.116
