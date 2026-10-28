VoxCeleb1-O cleaned list, trials whose test file is at least 5 s (27536 of 37611: 13796 target, 13740 impostor). Every policy frozen as trained or tuned on LibriSpeech; nothing refitted. PyTorch chunk scores against the full enrolment utterance. Reliability: fewer than 30 errors is flagged unreliable.

| system | kind | balanced_accuracy_pct | far_pct | fa_errors | n_impostor | far_reliable | frr_pct | fr_errors | n_target | frr_reliable | mean_chunks | mean_seconds | stopped_at_1 | stopped_at_2 | stopped_at_3 | stopped_at_4 | stopped_at_5 | mean_reward_balanced |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PPO seed 11 | ppo | 86.62 | 0.08734 | 12 | 1.374e+04 | False | 26.67 | 3680 | 1.38e+04 | True | 1.279 | 1.279 | 2.212e+04 | 3485 | 1622 | 314 | 0 | 0.5351 |
| PPO seed 22 | ppo | 86.36 | 0.1092 | 15 | 1.374e+04 | False | 27.17 | 3748 | 1.38e+04 | True | 1.188 | 1.188 | 2.335e+04 | 3190 | 999 | 0 | 0 | 0.532 |
| PPO seed 33 | ppo | 85.44 | 0.07278 | 10 | 1.374e+04 | False | 29.04 | 4007 | 1.38e+04 | True | 1.266 | 1.266 | 2.229e+04 | 3397 | 1610 | 239 | 0 | 0.5003 |
| hysteresis (hand-tuned, 3 constants) | rule | 89.99 | 0.1019 | 14 | 1.374e+04 | False | 19.93 | 2749 | 1.38e+04 | True | 1.615 | 1.615 | 2.137e+04 | 1936 | 771 | 375 | 3084 | 0.6194 |
| per-chunk (hand-tuned, 10 constants) | rule | 91.44 | 0.09461 | 13 | 1.374e+04 | False | 17.03 | 2350 | 1.38e+04 | True | 1.562 | 1.562 | 1.994e+04 | 2725 | 2536 | 1655 | 679 | 0.6655 |
| SPRT (pooled) | sprt | 87.85 | 0.04367 | 6 | 1.374e+04 | False | 24.26 | 3347 | 1.38e+04 | True | 1.607 | 1.607 | 1.87e+04 | 4659 | 1858 | 937 | 1383 | 0.5554 |
| fixed threshold, k=1 | fixed | 88.65 | 0.9025 | 124 | 1.374e+04 | True | 21.79 | 3006 | 1.38e+04 | True | 1 | 1 | 2.754e+04 | 0 | 0 | 0 | 0 |  |
| fixed threshold, k=2 | fixed | 89.9 | 0.2256 | 31 | 1.374e+04 | True | 19.98 | 2756 | 1.38e+04 | True | 2 | 2 | 0 | 2.754e+04 | 0 | 0 | 0 |  |
| fixed threshold, k=3 | fixed | 87.93 | 0.04367 | 6 | 1.374e+04 | False | 24.09 | 3324 | 1.38e+04 | True | 3 | 3 | 0 | 0 | 2.754e+04 | 0 | 0 |  |
| fixed threshold, k=4 | fixed | 92.98 | 0.1164 | 16 | 1.374e+04 | False | 13.93 | 1922 | 1.38e+04 | True | 4 | 4 | 0 | 0 | 0 | 2.754e+04 | 0 |  |
| fixed threshold, k=5 | fixed | 93.48 | 0.1019 | 14 | 1.374e+04 | False | 12.93 | 1784 | 1.38e+04 | True | 5 | 5 | 0 | 0 | 0 | 0 | 2.754e+04 |  |
| PPO mean of 3 seeds (+/- std in the std row) | ppo summary | 86.14 | 0.08976 |  |  |  | 27.63 |  |  |  | 1.244 | 1.244 |  |  |  |  |  |  |
| PPO std of 3 seeds | ppo summary | 0.6193 | 0.01832 |  |  |  | 1.251 |  |  |  | 0.04891 | 0.04891 |  |  |  |  |  |  |
