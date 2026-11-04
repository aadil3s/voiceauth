Trial sets: LibriSpeech held-out pool (200 target, 3,000 impostor); VoxCeleb1-O zero-shot (27,536 trials, test file >= 5 s); VoxCeleb1-O recalibrated (M7 evaluation half, impostor-statistics map; not the official protocol). All rules tuned on the LibriSpeech training split only; PPO loaded, not retrained.

| trial_set | system | balanced_accuracy_pct | far_pct | fa_errors | far_reliable | frr_pct | fr_errors | frr_reliable | mean_seconds | mean_reward_balanced | n_target | n_impostor |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LibriSpeech held-out | PPO seed 11 | 98.98 | 2.033 | 61 | True | 0 | 0 | False | 1.188 | 0.9229 | 200 | 3000 |
| LibriSpeech held-out | PPO seed 22 | 98.62 | 2.767 | 83 | True | 0 | 0 | False | 1.131 | 0.9179 | 200 | 3000 |
| LibriSpeech held-out | PPO seed 33 | 99.1 | 1.8 | 54 | True | 0 | 0 | False | 1.164 | 0.9259 | 200 | 3000 |
| LibriSpeech held-out | hand-tuned rule (reward-tuned) | 98.67 | 2.667 | 80 | True | 0 | 0 | False | 1.497 | 0.908 | 200 | 3000 |
| LibriSpeech held-out | per-chunk rule (reward-tuned) | 98.58 | 2.833 | 85 | True | 0 | 0 | False | 1.553 | 0.9048 | 200 | 3000 |
| LibriSpeech held-out | SPRT (reward-tuned) | 99.35 | 1.3 | 39 | True | 0 | 0 | False | 1.421 | 0.9217 | 200 | 3000 |
| LibriSpeech held-out | confidence-interval rule (reward-tuned) | 98.95 | 2.1 | 63 | True | 0 | 0 | False | 1.44 | 0.9143 | 200 | 3000 |
| LibriSpeech held-out | hand-tuned rule, matched to PPO audio | 98.17 | 3.167 | 95 | True | 0.5 | 1 | False | 1.159 | 0.9061 | 200 | 3000 |
| LibriSpeech held-out | confidence-interval rule, matched to PPO audio | 99.42 | 0.6667 | 20 | False | 0.5 | 1 | False | 1.172 | 0.9275 | 200 | 3000 |
| LibriSpeech held-out | SPRT, matched to PPO audio | 99.22 | 1.067 | 32 | True | 0.5 | 1 | False | 1.162 | 0.9237 | 200 | 3000 |
| VoxCeleb1-O zero-shot | PPO seed 11 | 86.62 | 0.08734 | 12 | False | 26.67 | 3680 | True | 1.279 | 0.5351 | 13796 | 13740 |
| VoxCeleb1-O zero-shot | PPO seed 22 | 86.36 | 0.1092 | 15 | False | 27.17 | 3748 | True | 1.188 | 0.532 | 13796 | 13740 |
| VoxCeleb1-O zero-shot | PPO seed 33 | 85.44 | 0.07278 | 10 | False | 29.04 | 4007 | True | 1.266 | 0.5003 | 13796 | 13740 |
| VoxCeleb1-O zero-shot | hand-tuned rule (reward-tuned) | 89.99 | 0.1019 | 14 | False | 19.93 | 2749 | True | 1.615 | 0.6194 | 13796 | 13740 |
| VoxCeleb1-O zero-shot | per-chunk rule (reward-tuned) | 91.44 | 0.09461 | 13 | False | 17.03 | 2350 | True | 1.562 | 0.6655 | 13796 | 13740 |
| VoxCeleb1-O zero-shot | SPRT (reward-tuned) | 87.85 | 0.04367 | 6 | False | 24.26 | 3347 | True | 1.607 | 0.5554 | 13796 | 13740 |
| VoxCeleb1-O zero-shot | confidence-interval rule (reward-tuned) | 89.8 | 0.07278 | 10 | False | 20.32 | 2804 | True | 1.558 | 0.6165 | 13796 | 13740 |
| VoxCeleb1-O zero-shot | hand-tuned rule, matched to PPO audio | 87.47 | 0.182 | 25 | False | 24.88 | 3433 | True | 1.218 | 0.564 | 13796 | 13740 |
| VoxCeleb1-O zero-shot | confidence-interval rule, matched to PPO audio | 82.54 | 0.007278 | 1 | False | 34.91 | 4816 | True | 1.495 | 0.4016 | 13796 | 13740 |
| VoxCeleb1-O zero-shot | SPRT, matched to PPO audio | 84.25 | 0.03639 | 5 | False | 31.46 | 4340 | True | 1.394 | 0.4581 | 13796 | 13740 |
| VoxCeleb1-O recalibrated (eval half) | PPO seed 11 | 95.14 | 0.7739 | 24 | False | 8.937 | 579 | True | 1.223 | 0.7985 | 6479 | 3101 |
| VoxCeleb1-O recalibrated (eval half) | PPO seed 22 | 94.93 | 0.8707 | 27 | False | 9.261 | 600 | True | 1.154 | 0.7956 | 6479 | 3101 |
| VoxCeleb1-O recalibrated (eval half) | PPO seed 33 | 94.79 | 0.645 | 20 | False | 9.77 | 633 | True | 1.215 | 0.7879 | 6479 | 3101 |
| VoxCeleb1-O recalibrated (eval half) | hand-tuned rule (reward-tuned) | 96.52 | 0.8707 | 27 | False | 6.081 | 394 | True | 1.444 | 0.8299 | 6479 | 3101 |
| VoxCeleb1-O recalibrated (eval half) | per-chunk rule (reward-tuned) | 97.4 | 0.8707 | 27 | False | 4.337 | 281 | True | 1.438 | 0.8551 | 6479 | 3101 |
| VoxCeleb1-O recalibrated (eval half) | SPRT (reward-tuned) | 96.5 | 0.387 | 12 | False | 6.606 | 428 | True | 1.488 | 0.8255 | 6479 | 3101 |
| VoxCeleb1-O recalibrated (eval half) | confidence-interval rule (reward-tuned) | 96.71 | 0.7417 | 23 | False | 5.834 | 378 | True | 1.417 | 0.8363 | 6479 | 3101 |
| VoxCeleb1-O recalibrated (eval half) | hand-tuned rule, matched to PPO audio | 95.12 | 1.129 | 35 | True | 8.628 | 559 | True | 1.156 | 0.8024 | 6479 | 3101 |
| VoxCeleb1-O recalibrated (eval half) | confidence-interval rule, matched to PPO audio | 93.7 | 0.2902 | 9 | False | 12.3 | 797 | True | 1.397 | 0.747 | 6479 | 3101 |
| VoxCeleb1-O recalibrated (eval half) | SPRT, matched to PPO audio | 94.3 | 0.387 | 12 | False | 11 | 713 | True | 1.333 | 0.7678 | 6479 | 3101 |
