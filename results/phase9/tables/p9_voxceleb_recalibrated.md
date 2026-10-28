NOT the official VoxCeleb1-O protocol: speaker-disjoint calibration/evaluation halves of the 40 test speakers (seed 1347); results on the evaluation half only; trials whose test file is at least 5 s.

| condition | system | kind | balanced_accuracy_pct | far_pct | fa_errors | n_impostor | far_reliable | frr_pct | fr_errors | n_target | frr_reliable | mean_chunks | mean_seconds | stopped_at_1 | stopped_at_2 | stopped_at_3 | stopped_at_4 | stopped_at_5 | mean_reward_balanced |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| uncalibrated (frozen, as in M5) | PPO seed 11 | ppo | 87.62 | 0.09674 | 3 | 3101 | False | 24.66 | 1598 | 6479 | True | 1.343 | 1.343 | 7263 | 1493 | 682 | 142 | 0 | 0.5662 |
| uncalibrated (frozen, as in M5) | PPO seed 22 | ppo | 87.29 | 0.129 | 4 | 3101 | False | 25.28 | 1638 | 6479 | True | 1.231 | 1.231 | 7802 | 1345 | 433 | 0 | 0 | 0.5608 |
| uncalibrated (frozen, as in M5) | PPO seed 33 | ppo | 86.47 | 0.09674 | 3 | 3101 | False | 26.96 | 1747 | 6479 | True | 1.326 | 1.326 | 7343 | 1457 | 674 | 106 | 0 | 0.5323 |
| uncalibrated (frozen, as in M5) | hysteresis (hand-tuned, 3 constants) | rule | 90.58 | 0.0645 | 2 | 3101 | False | 18.78 | 1217 | 6479 | True | 1.754 | 1.754 | 6959 | 830 | 303 | 169 | 1319 | 0.6392 |
| uncalibrated (frozen, as in M5) | per-chunk (hand-tuned, 10 constants) | rule | 91.84 | 0.09674 | 3 | 3101 | False | 16.22 | 1051 | 6479 | True | 1.675 | 1.675 | 6485 | 1039 | 1043 | 713 | 300 | 0.6796 |
| uncalibrated (frozen, as in M5) | SPRT (pooled) | sprt | 88.85 | 0.03225 | 1 | 3101 | False | 22.27 | 1443 | 6479 | True | 1.745 | 1.745 | 5844 | 1926 | 813 | 402 | 595 | 0.5873 |
| uncalibrated (frozen, as in M5) | fixed threshold, k=1 | fixed | 89.48 | 0.645 | 20 | 3101 | False | 20.4 | 1322 | 6479 | True | 1 | 1 | 9580 | 0 | 0 | 0 | 0 |  |
| uncalibrated (frozen, as in M5) | fixed threshold, k=2 | fixed | 90.75 | 0.1935 | 6 | 3101 | False | 18.31 | 1186 | 6479 | True | 2 | 2 | 0 | 9580 | 0 | 0 | 0 |  |
| uncalibrated (frozen, as in M5) | fixed threshold, k=3 | fixed | 88.79 | 0.0645 | 2 | 3101 | False | 22.36 | 1449 | 6479 | True | 3 | 3 | 0 | 0 | 9580 | 0 | 0 |  |
| uncalibrated (frozen, as in M5) | fixed threshold, k=4 | fixed | 93.38 | 0.09674 | 3 | 3101 | False | 13.15 | 852 | 6479 | True | 4 | 4 | 0 | 0 | 0 | 9580 | 0 |  |
| uncalibrated (frozen, as in M5) | fixed threshold, k=5 | fixed | 93.86 | 0.0645 | 2 | 3101 | False | 12.21 | 791 | 6479 | True | 5 | 5 | 0 | 0 | 0 | 0 | 9580 |  |
| uncalibrated (frozen, as in M5) | PPO mean of 3 seeds (+/- std in the std row) | ppo summary | 87.13 | 0.1075 |  |  |  | 25.64 |  |  |  | 1.3 | 1.3 |  |  |  |  |  |  |
| uncalibrated (frozen, as in M5) | PPO std of 3 seeds | ppo summary | 0.5928 | 0.01862 |  |  |  | 1.19 |  |  |  | 0.06036 | 0.06036 |  |  |  |  |  |  |
| recalibrated: impostor statistics | PPO seed 11 | ppo | 95.14 | 0.7739 | 24 | 3101 | False | 8.937 | 579 | 6479 | True | 1.223 | 1.223 | 7920 | 1245 | 349 | 66 | 0 | 0.7985 |
| recalibrated: impostor statistics | PPO seed 22 | ppo | 94.93 | 0.8707 | 27 | 3101 | False | 9.261 | 600 | 6479 | True | 1.154 | 1.154 | 8309 | 1065 | 206 | 0 | 0 | 0.7956 |
| recalibrated: impostor statistics | PPO seed 33 | ppo | 94.79 | 0.645 | 20 | 3101 | False | 9.77 | 633 | 6479 | True | 1.215 | 1.215 | 7982 | 1189 | 358 | 51 | 0 | 0.7879 |
| recalibrated: impostor statistics | hysteresis (hand-tuned, 3 constants) | rule | 96.52 | 0.8707 | 27 | 3101 | False | 6.081 | 394 | 6479 | True | 1.444 | 1.444 | 7668 | 870 | 317 | 148 | 577 | 0.8299 |
| recalibrated: impostor statistics | per-chunk (hand-tuned, 10 constants) | rule | 97.4 | 0.8707 | 27 | 3101 | False | 4.337 | 281 | 6479 | True | 1.438 | 1.438 | 7131 | 1236 | 800 | 291 | 122 | 0.8551 |
| recalibrated: impostor statistics | SPRT (pooled) | sprt | 96.5 | 0.387 | 12 | 3101 | False | 6.606 | 428 | 6479 | True | 1.488 | 1.488 | 6569 | 2048 | 507 | 213 | 243 | 0.8255 |
| recalibrated: impostor statistics | fixed threshold, k=1 | fixed | 93.1 | 5.224 | 162 | 3101 | True | 8.566 | 555 | 6479 | True | 1 | 1 | 9580 | 0 | 0 | 0 | 0 |  |
| recalibrated: impostor statistics | fixed threshold, k=2 | fixed | 96.93 | 1.419 | 44 | 3101 | True | 4.723 | 306 | 6479 | True | 2 | 2 | 0 | 9580 | 0 | 0 | 0 |  |
| recalibrated: impostor statistics | fixed threshold, k=3 | fixed | 96.92 | 0.4515 | 14 | 3101 | False | 5.711 | 370 | 6479 | True | 3 | 3 | 0 | 0 | 9580 | 0 | 0 |  |
| recalibrated: impostor statistics | fixed threshold, k=4 | fixed | 98.39 | 0.9029 | 28 | 3101 | False | 2.315 | 150 | 6479 | True | 4 | 4 | 0 | 0 | 0 | 9580 | 0 |  |
| recalibrated: impostor statistics | fixed threshold, k=5 | fixed | 98.61 | 0.7739 | 24 | 3101 | False | 2.006 | 130 | 6479 | True | 5 | 5 | 0 | 0 | 0 | 0 | 9580 |  |
| recalibrated: impostor statistics | PPO mean of 3 seeds (+/- std in the std row) | ppo summary | 94.96 | 0.7632 |  |  |  | 9.322 |  |  |  | 1.197 | 1.197 |  |  |  |  |  |  |
| recalibrated: impostor statistics | PPO std of 3 seeds | ppo summary | 0.1772 | 0.1133 |  |  |  | 0.4201 |  |  |  | 0.03776 | 0.03776 |  |  |  |  |  |  |
| recalibrated: both class means | PPO seed 11 | ppo | 96.27 | 1.838 | 57 | 3101 | True | 5.618 | 364 | 6479 | True | 1.162 | 1.162 | 8289 | 1057 | 205 | 29 | 0 | 0.8393 |
| recalibrated: both class means | PPO seed 22 | ppo | 95.86 | 2.225 | 69 | 3101 | True | 6.05 | 392 | 6479 | True | 1.114 | 1.114 | 8612 | 847 | 121 | 0 | 0 | 0.8313 |
| recalibrated: both class means | PPO seed 33 | ppo | 96.01 | 1.774 | 55 | 3101 | True | 6.205 | 402 | 6479 | True | 1.154 | 1.154 | 8349 | 1005 | 208 | 18 | 0 | 0.8317 |
| recalibrated: both class means | hysteresis (hand-tuned, 3 constants) | rule | 96.71 | 2.451 | 76 | 3101 | True | 4.136 | 268 | 6479 | True | 1.309 | 1.309 | 8061 | 857 | 224 | 101 | 337 | 0.8469 |
| recalibrated: both class means | per-chunk (hand-tuned, 10 constants) | rule | 97.32 | 2.386 | 74 | 3101 | True | 2.979 | 193 | 6479 | True | 1.321 | 1.321 | 7614 | 1179 | 542 | 171 | 74 | 0.8636 |
| recalibrated: both class means | SPRT (pooled) | sprt | 97.38 | 1.29 | 40 | 3101 | True | 3.951 | 256 | 6479 | True | 1.327 | 1.327 | 7327 | 1697 | 334 | 116 | 106 | 0.8612 |
| recalibrated: both class means | fixed threshold, k=1 | fixed | 92.7 | 8.449 | 262 | 3101 | True | 6.158 | 399 | 6479 | True | 1 | 1 | 9580 | 0 | 0 | 0 | 0 |  |
| recalibrated: both class means | fixed threshold, k=2 | fixed | 97.26 | 3.128 | 97 | 3101 | True | 2.346 | 152 | 6479 | True | 2 | 2 | 0 | 9580 | 0 | 0 | 0 |  |
| recalibrated: both class means | fixed threshold, k=3 | fixed | 98.17 | 1.354 | 42 | 3101 | True | 2.315 | 150 | 6479 | True | 3 | 3 | 0 | 0 | 9580 | 0 | 0 |  |
| recalibrated: both class means | fixed threshold, k=4 | fixed | 98.42 | 2.257 | 70 | 3101 | True | 0.8952 | 58 | 6479 | True | 4 | 4 | 0 | 0 | 0 | 9580 | 0 |  |
| recalibrated: both class means | fixed threshold, k=5 | fixed | 98.59 | 2.128 | 66 | 3101 | True | 0.6946 | 45 | 6479 | True | 5 | 5 | 0 | 0 | 0 | 0 | 9580 |  |
| recalibrated: both class means | PPO mean of 3 seeds (+/- std in the std row) | ppo summary | 96.05 | 1.946 |  |  |  | 5.958 |  |  |  | 1.143 | 1.143 |  |  |  |  |  |  |
| recalibrated: both class means | PPO std of 3 seeds | ppo summary | 0.2073 | 0.2442 |  |  |  | 0.304 |  |  |  | 0.02597 | 0.02597 |  |  |  |  |  |  |
