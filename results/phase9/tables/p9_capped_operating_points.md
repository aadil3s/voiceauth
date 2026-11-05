Classical rules capped at 3 chunks, tuned on the LibriSpeech training split only (reward-tuned, or most accurate within PPO's training audio of 1.126 s); PPO loaded, not retrained. Trial sets as in M8.

| trial_set | system | balanced_accuracy_pct | far_pct | fa_errors | far_reliable | frr_pct | fr_errors | frr_reliable | mean_seconds | mean_reward_balanced | n_target | n_impostor |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LibriSpeech held-out | PPO seed 11 | 98.98 | 2.033 | 61 | True | 0 | 0 | False | 1.188 | 0.9229 | 200 | 3000 |
| LibriSpeech held-out | PPO seed 22 | 98.62 | 2.767 | 83 | True | 0 | 0 | False | 1.131 | 0.9179 | 200 | 3000 |
| LibriSpeech held-out | PPO seed 33 | 99.1 | 1.8 | 54 | True | 0 | 0 | False | 1.164 | 0.9259 | 200 | 3000 |
| LibriSpeech held-out | hand-tuned rule, capped at 3 (reward-tuned) | 98.92 | 2.167 | 65 | True | 0 | 0 | False | 1.565 | 0.9112 | 200 | 3000 |
| LibriSpeech held-out | hand-tuned rule, capped at 3, matched to PPO audio | 99 | 1.5 | 45 | True | 0.5 | 1 | False | 1.173 | 0.9183 | 200 | 3000 |
| LibriSpeech held-out | SPRT, capped at 3 (reward-tuned) | 99.12 | 1.767 | 53 | True | 0 | 0 | False | 1.37 | 0.9188 | 200 | 3000 |
| LibriSpeech held-out | SPRT, capped at 3, matched to PPO audio | 99.05 | 1.9 | 57 | True | 0 | 0 | False | 1.159 | 0.9248 | 200 | 3000 |
| LibriSpeech held-out | confidence-interval rule, capped at 3 (reward-tuned) | 98.57 | 2.867 | 86 | True | 0 | 0 | False | 1.333 | 0.9095 | 200 | 3000 |
| LibriSpeech held-out | confidence-interval rule, capped at 3, matched to PPO audio | 99.63 | 0.2333 | 7 | False | 0.5 | 1 | False | 1.171 | 0.9244 | 200 | 3000 |
| VoxCeleb1-O zero-shot | PPO seed 11 | 86.62 | 0.08734 | 12 | False | 26.67 | 3680 | True | 1.279 | 0.5351 | 13796 | 13740 |
| VoxCeleb1-O zero-shot | PPO seed 22 | 86.36 | 0.1092 | 15 | False | 27.17 | 3748 | True | 1.188 | 0.532 | 13796 | 13740 |
| VoxCeleb1-O zero-shot | PPO seed 33 | 85.44 | 0.07278 | 10 | False | 29.04 | 4007 | True | 1.266 | 0.5003 | 13796 | 13740 |
| VoxCeleb1-O zero-shot | hand-tuned rule, capped at 3 (reward-tuned) | 87.91 | 0.05095 | 7 | False | 24.14 | 3330 | True | 1.472 | 0.5639 | 13796 | 13740 |
| VoxCeleb1-O zero-shot | hand-tuned rule, capped at 3, matched to PPO audio | 84.77 | 0.03639 | 5 | False | 30.43 | 4198 | True | 1.41 | 0.4727 | 13796 | 13740 |
| VoxCeleb1-O zero-shot | SPRT, capped at 3 (reward-tuned) | 87.21 | 0.05095 | 7 | False | 25.52 | 3521 | True | 1.438 | 0.5448 | 13796 | 13740 |
| VoxCeleb1-O zero-shot | SPRT, capped at 3, matched to PPO audio | 85.74 | 0.0655 | 9 | False | 28.45 | 3925 | True | 1.262 | 0.5095 | 13796 | 13740 |
| VoxCeleb1-O zero-shot | confidence-interval rule, capped at 3 (reward-tuned) | 89.2 | 0.09461 | 13 | False | 21.51 | 2967 | True | 1.396 | 0.6067 | 13796 | 13740 |
| VoxCeleb1-O zero-shot | confidence-interval rule, capped at 3, matched to PPO audio | 75.4 | 0 | 0 | False | 49.2 | 6787 | True | 1.59 | 0.1826 | 13796 | 13740 |
| VoxCeleb1-O recalibrated (eval half) | PPO seed 11 | 95.14 | 0.7739 | 24 | False | 8.937 | 579 | True | 1.223 | 0.7985 | 6479 | 3101 |
| VoxCeleb1-O recalibrated (eval half) | PPO seed 22 | 94.93 | 0.8707 | 27 | False | 9.261 | 600 | True | 1.154 | 0.7956 | 6479 | 3101 |
| VoxCeleb1-O recalibrated (eval half) | PPO seed 33 | 94.79 | 0.645 | 20 | False | 9.77 | 633 | True | 1.215 | 0.7879 | 6479 | 3101 |
| VoxCeleb1-O recalibrated (eval half) | hand-tuned rule, capped at 3 (reward-tuned) | 96.27 | 0.6127 | 19 | False | 6.853 | 444 | True | 1.412 | 0.8202 | 6479 | 3101 |
| VoxCeleb1-O recalibrated (eval half) | hand-tuned rule, capped at 3, matched to PPO audio | 94.33 | 0.4837 | 15 | False | 10.87 | 704 | True | 1.363 | 0.7677 | 6479 | 3101 |
| VoxCeleb1-O recalibrated (eval half) | SPRT, capped at 3 (reward-tuned) | 96.06 | 0.4837 | 15 | False | 7.393 | 479 | True | 1.379 | 0.817 | 6479 | 3101 |
| VoxCeleb1-O recalibrated (eval half) | SPRT, capped at 3, matched to PPO audio | 94.85 | 0.6127 | 19 | False | 9.693 | 628 | True | 1.212 | 0.7895 | 6479 | 3101 |
| VoxCeleb1-O recalibrated (eval half) | confidence-interval rule, capped at 3 (reward-tuned) | 96.46 | 0.8062 | 25 | False | 6.266 | 406 | True | 1.331 | 0.8329 | 6479 | 3101 |
| VoxCeleb1-O recalibrated (eval half) | confidence-interval rule, capped at 3, matched to PPO audio | 90.46 | 0.0645 | 2 | False | 19.02 | 1232 | True | 1.606 | 0.6408 | 6479 | 3101 |
