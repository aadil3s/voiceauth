NOT the official VoxCeleb1-O protocol: speaker-disjoint calibration/evaluation halves of the 40 test speakers (seed 1347); results on the evaluation half only; trials whose test file is at least 5 s. 95% paired bootstrap over the 20 evaluation speakers, 1000 resamples, seed 1346.

| condition | comparison | d_balanced_accuracy_pp | ci_low_pp | ci_high_pp | d_audio_s | audio_ci_low_s | audio_ci_high_s |
|---|---|---|---|---|---|---|---|
| uncalibrated (frozen, as in M5) | PPO seed 11 minus hysteresis (hand-tuned, 3 constants) | -2.956 | -3.568 | -2.291 | -0.4109 | -0.5143 | -0.308 |
| uncalibrated (frozen, as in M5) | PPO seed 22 minus hysteresis (hand-tuned, 3 constants) | -3.281 | -3.869 | -2.654 | -0.5228 | -0.6379 | -0.4028 |
| uncalibrated (frozen, as in M5) | PPO seed 33 minus hysteresis (hand-tuned, 3 constants) | -4.106 | -4.911 | -3.254 | -0.4276 | -0.5367 | -0.321 |
| uncalibrated (frozen, as in M5) | SPRT (pooled) minus PPO seed 11 | 1.228 | 0.6081 | 1.831 | 0.4024 | 0.3293 | 0.4673 |
| uncalibrated (frozen, as in M5) | SPRT (pooled) minus PPO seed 22 | 1.553 | 0.765 | 2.333 | 0.5143 | 0.4267 | 0.5926 |
| uncalibrated (frozen, as in M5) | SPRT (pooled) minus PPO seed 33 | 2.378 | 1.844 | 2.947 | 0.4191 | 0.3425 | 0.4885 |
| recalibrated: impostor statistics | PPO seed 11 minus hysteresis (hand-tuned, 3 constants) | -1.379 | -1.887 | -0.8498 | -0.2208 | -0.2809 | -0.1631 |
| recalibrated: impostor statistics | PPO seed 22 minus hysteresis (hand-tuned, 3 constants) | -1.59 | -2.121 | -1.033 | -0.2901 | -0.369 | -0.2159 |
| recalibrated: impostor statistics | PPO seed 33 minus hysteresis (hand-tuned, 3 constants) | -1.732 | -2.41 | -1.054 | -0.2294 | -0.2937 | -0.1698 |
| recalibrated: impostor statistics | SPRT (pooled) minus PPO seed 11 | 1.359 | 1.078 | 1.704 | 0.2643 | 0.2112 | 0.3207 |
| recalibrated: impostor statistics | SPRT (pooled) minus PPO seed 22 | 1.569 | 1.334 | 1.843 | 0.3336 | 0.2625 | 0.4083 |
| recalibrated: impostor statistics | SPRT (pooled) minus PPO seed 33 | 1.711 | 1.39 | 2.014 | 0.273 | 0.2186 | 0.3324 |
| recalibrated: both class means | PPO seed 11 minus hysteresis (hand-tuned, 3 constants) | -0.4345 | -0.7811 | -0.07891 | -0.1463 | -0.179 | -0.1167 |
| recalibrated: both class means | PPO seed 22 minus hysteresis (hand-tuned, 3 constants) | -0.8441 | -1.215 | -0.4925 | -0.1949 | -0.2368 | -0.1586 |
| recalibrated: both class means | PPO seed 33 minus hysteresis (hand-tuned, 3 constants) | -0.6955 | -1.101 | -0.2645 | -0.1546 | -0.189 | -0.1258 |
| recalibrated: both class means | SPRT (pooled) minus PPO seed 11 | 1.108 | 0.8332 | 1.4 | 0.1652 | 0.1355 | 0.1978 |
| recalibrated: both class means | SPRT (pooled) minus PPO seed 22 | 1.517 | 1.264 | 1.817 | 0.2138 | 0.1747 | 0.2561 |
| recalibrated: both class means | SPRT (pooled) minus PPO seed 33 | 1.369 | 1.051 | 1.683 | 0.1735 | 0.1434 | 0.2068 |
