| system | kind | balanced_accuracy_pct | far_pct | fa_errors | n_impostor | far_reliable | frr_pct | fr_errors | n_target | frr_reliable | mean_chunks | mean_seconds | stopped_at_1 | stopped_at_2 | stopped_at_3 | stopped_at_4 | stopped_at_5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PPO seed 11 | ppo | 98.98 | 2.033 | 61 | 3000 | True | 0 | 0 | 200 | False | 1.188 | 1.188 | 2736 | 341 | 107 | 16 | 0 |
| PPO seed 22 | ppo | 98.62 | 2.767 | 83 | 3000 | True | 0 | 0 | 200 | False | 1.131 | 1.131 | 2839 | 304 | 57 | 0 | 0 |
| PPO seed 33 | ppo | 99.1 | 1.8 | 54 | 3000 | True | 0 | 0 | 200 | False | 1.164 | 1.164 | 2778 | 327 | 87 | 8 | 0 |
| hysteresis (hand-tuned, 3 constants) | rule | 98.67 | 2.667 | 80 | 3000 | True | 0 | 0 | 200 | False | 1.497 | 1.497 | 2589 | 213 | 91 | 34 | 273 |
| per-chunk (hand-tuned, 10 constants) | rule | 98.58 | 2.833 | 85 | 3000 | True | 0 | 0 | 200 | False | 1.553 | 1.553 | 2137 | 600 | 301 | 81 | 81 |
| fixed threshold, k=1 | fixed | 94.55 | 10.4 | 312 | 3000 | True | 0.5 | 1 | 200 | False | 1 | 1 | 3200 | 0 | 0 | 0 | 0 |
| fixed threshold, k=2 | fixed | 97.63 | 4.733 | 142 | 3000 | True | 0 | 0 | 200 | False | 2 | 2 | 0 | 3200 | 0 | 0 | 0 |
| fixed threshold, k=3 | fixed | 99.07 | 1.867 | 56 | 3000 | True | 0 | 0 | 200 | False | 3 | 3 | 0 | 0 | 3200 | 0 | 0 |
| fixed threshold, k=4 | fixed | 98.52 | 2.967 | 89 | 3000 | True | 0 | 0 | 200 | False | 4 | 4 | 0 | 0 | 0 | 3200 | 0 |
| fixed threshold, k=5 | fixed | 98.68 | 2.633 | 79 | 3000 | True | 0 | 0 | 200 | False | 5 | 5 | 0 | 0 | 0 | 0 | 3200 |
| PPO mean of 3 seeds (+/- std in the std row) | ppo summary | 98.9 | 2.2 |  |  |  | 0 |  |  |  | 1.161 | 1.161 |  |  |  |  |  |
| PPO std of 3 seeds | ppo summary | 0.2522 | 0.5044 |  |  |  | 0 |  |  |  | 0.02902 | 0.02902 |  |  |  |  |  |
