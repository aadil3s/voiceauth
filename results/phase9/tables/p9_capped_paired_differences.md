Each capped rule minus each PPO seed on the same trials; 95% paired bootstrap over enrolled speakers, 1000 resamples, seed 1346. Classical rules capped at 3 chunks, tuned on the LibriSpeech training split only (reward-tuned, or most accurate within PPO's training audio of 1.126 s); PPO loaded, not retrained. Trial sets as in M8.

| trial_set | comparison | d_balanced_accuracy_pp | ci_low_pp | ci_high_pp | d_audio_s | audio_ci_low_s | audio_ci_high_s |
|---|---|---|---|---|---|---|---|
| LibriSpeech held-out | hand-tuned rule, capped at 3 (reward-tuned) minus PPO seed 11 | -0.06667 | -0.3167 | 0.1167 | 0.3762 | 0.324 | 0.4238 |
| LibriSpeech held-out | hand-tuned rule, capped at 3 (reward-tuned) minus PPO seed 22 | 0.3 | 0.06625 | 0.5167 | 0.4341 | 0.3719 | 0.4919 |
| LibriSpeech held-out | hand-tuned rule, capped at 3 (reward-tuned) minus PPO seed 33 | -0.1833 | -0.4667 | 0.05 | 0.4006 | 0.3437 | 0.4522 |
| LibriSpeech held-out | hand-tuned rule, capped at 3, matched to PPO audio minus PPO seed 11 | 0.01667 | -0.5167 | 0.3833 | -0.01594 | -0.03281 | 0.002188 |
| LibriSpeech held-out | hand-tuned rule, capped at 3, matched to PPO audio minus PPO seed 22 | 0.3833 | -0.2833 | 0.8833 | 0.04188 | 0.02844 | 0.05906 |
| LibriSpeech held-out | hand-tuned rule, capped at 3, matched to PPO audio minus PPO seed 33 | -0.1 | -0.6833 | 0.3 | 0.008438 | -0.00532 | 0.02469 |
| LibriSpeech held-out | SPRT, capped at 3 (reward-tuned) minus PPO seed 11 | 0.1333 | -0.03375 | 0.2833 | 0.1816 | 0.1562 | 0.2047 |
| LibriSpeech held-out | SPRT, capped at 3 (reward-tuned) minus PPO seed 22 | 0.5 | 0.2 | 0.7833 | 0.2394 | 0.205 | 0.2719 |
| LibriSpeech held-out | SPRT, capped at 3 (reward-tuned) minus PPO seed 33 | 0.01667 | -0.2167 | 0.2167 | 0.2059 | 0.1766 | 0.2316 |
| LibriSpeech held-out | SPRT, capped at 3, matched to PPO audio minus PPO seed 11 | 0.06667 | -0.01667 | 0.15 | -0.02937 | -0.03812 | -0.02156 |
| LibriSpeech held-out | SPRT, capped at 3, matched to PPO audio minus PPO seed 22 | 0.4333 | 0.2833 | 0.5833 | 0.02844 | 0.02094 | 0.0375 |
| LibriSpeech held-out | SPRT, capped at 3, matched to PPO audio minus PPO seed 33 | -0.05 | -0.15 | 0.05 | -0.005 | -0.01219 | 0.00125 |
| LibriSpeech held-out | confidence-interval rule, capped at 3 (reward-tuned) minus PPO seed 11 | -0.4167 | -0.6167 | -0.2 | 0.145 | 0.1213 | 0.1688 |
| LibriSpeech held-out | confidence-interval rule, capped at 3 (reward-tuned) minus PPO seed 22 | -0.05 | -0.3 | 0.1833 | 0.2028 | 0.1687 | 0.2384 |
| LibriSpeech held-out | confidence-interval rule, capped at 3 (reward-tuned) minus PPO seed 33 | -0.5333 | -0.8333 | -0.2333 | 0.1694 | 0.1403 | 0.1981 |
| LibriSpeech held-out | confidence-interval rule, capped at 3, matched to PPO audio minus PPO seed 11 | 0.65 | 0.01667 | 1.3 | -0.01719 | -0.03501 | 0.001875 |
| LibriSpeech held-out | confidence-interval rule, capped at 3, matched to PPO audio minus PPO seed 22 | 1.017 | 0.2663 | 1.8 | 0.04062 | 0.03031 | 0.05312 |
| LibriSpeech held-out | confidence-interval rule, capped at 3, matched to PPO audio minus PPO seed 33 | 0.5333 | -0.1167 | 1.15 | 0.007187 | -0.007195 | 0.02281 |
| VoxCeleb1-O zero-shot | hand-tuned rule, capped at 3 (reward-tuned) minus PPO seed 11 | 1.287 | 1.056 | 1.481 | 0.1935 | 0.1778 | 0.2105 |
| VoxCeleb1-O zero-shot | hand-tuned rule, capped at 3 (reward-tuned) minus PPO seed 22 | 1.544 | 1.24 | 1.82 | 0.2837 | 0.2607 | 0.3075 |
| VoxCeleb1-O zero-shot | hand-tuned rule, capped at 3 (reward-tuned) minus PPO seed 33 | 2.465 | 2.224 | 2.691 | 0.2058 | 0.1879 | 0.225 |
| VoxCeleb1-O zero-shot | hand-tuned rule, capped at 3, matched to PPO audio minus PPO seed 11 | -1.852 | -2.122 | -1.627 | 0.1313 | 0.116 | 0.1434 |
| VoxCeleb1-O zero-shot | hand-tuned rule, capped at 3, matched to PPO audio minus PPO seed 22 | -1.595 | -1.921 | -1.279 | 0.2215 | 0.2067 | 0.234 |
| VoxCeleb1-O zero-shot | hand-tuned rule, capped at 3, matched to PPO audio minus PPO seed 33 | -0.674 | -0.8775 | -0.4827 | 0.1435 | 0.1308 | 0.1535 |
| VoxCeleb1-O zero-shot | SPRT, capped at 3 (reward-tuned) minus PPO seed 11 | 0.5944 | 0.3597 | 0.8033 | 0.1598 | 0.1488 | 0.1705 |
| VoxCeleb1-O zero-shot | SPRT, capped at 3 (reward-tuned) minus PPO seed 22 | 0.8518 | 0.527 | 1.162 | 0.25 | 0.2321 | 0.2671 |
| VoxCeleb1-O zero-shot | SPRT, capped at 3 (reward-tuned) minus PPO seed 33 | 1.772 | 1.55 | 1.995 | 0.172 | 0.1595 | 0.1837 |
| VoxCeleb1-O zero-shot | SPRT, capped at 3, matched to PPO audio minus PPO seed 11 | -0.877 | -1.039 | -0.7362 | -0.01627 | -0.02079 | -0.01229 |
| VoxCeleb1-O zero-shot | SPRT, capped at 3, matched to PPO audio minus PPO seed 22 | -0.6197 | -0.8196 | -0.4221 | 0.0739 | 0.06798 | 0.07986 |
| VoxCeleb1-O zero-shot | SPRT, capped at 3, matched to PPO audio minus PPO seed 33 | 0.3008 | 0.1464 | 0.4614 | -0.004031 | -0.00641 | -0.001452 |
| VoxCeleb1-O zero-shot | confidence-interval rule, capped at 3 (reward-tuned) minus PPO seed 11 | 2.58 | 2.233 | 2.955 | 0.1175 | 0.1065 | 0.1284 |
| VoxCeleb1-O zero-shot | confidence-interval rule, capped at 3 (reward-tuned) minus PPO seed 22 | 2.838 | 2.546 | 3.131 | 0.2077 | 0.1896 | 0.2253 |
| VoxCeleb1-O zero-shot | confidence-interval rule, capped at 3 (reward-tuned) minus PPO seed 33 | 3.758 | 3.312 | 4.253 | 0.1298 | 0.1173 | 0.1423 |
| VoxCeleb1-O zero-shot | confidence-interval rule, capped at 3, matched to PPO audio minus PPO seed 11 | -11.22 | -12.38 | -10.03 | 0.3116 | 0.274 | 0.3391 |
| VoxCeleb1-O zero-shot | confidence-interval rule, capped at 3, matched to PPO audio minus PPO seed 22 | -10.96 | -12.15 | -9.726 | 0.4018 | 0.3689 | 0.427 |
| VoxCeleb1-O zero-shot | confidence-interval rule, capped at 3, matched to PPO audio minus PPO seed 33 | -10.04 | -11.14 | -8.944 | 0.3238 | 0.2902 | 0.3493 |
| VoxCeleb1-O recalibrated (eval half) | hand-tuned rule, capped at 3 (reward-tuned) minus PPO seed 11 | 1.122 | 0.83 | 1.444 | 0.1887 | 0.1738 | 0.2064 |
| VoxCeleb1-O recalibrated (eval half) | hand-tuned rule, capped at 3 (reward-tuned) minus PPO seed 22 | 1.333 | 1.085 | 1.603 | 0.258 | 0.228 | 0.2888 |
| VoxCeleb1-O recalibrated (eval half) | hand-tuned rule, capped at 3 (reward-tuned) minus PPO seed 33 | 1.475 | 1.177 | 1.757 | 0.1974 | 0.1808 | 0.2152 |
| VoxCeleb1-O recalibrated (eval half) | hand-tuned rule, capped at 3, matched to PPO audio minus PPO seed 11 | -0.8195 | -1.153 | -0.489 | 0.1399 | 0.1106 | 0.1677 |
| VoxCeleb1-O recalibrated (eval half) | hand-tuned rule, capped at 3, matched to PPO audio minus PPO seed 22 | -0.6091 | -0.8838 | -0.3053 | 0.2092 | 0.1643 | 0.2537 |
| VoxCeleb1-O recalibrated (eval half) | hand-tuned rule, capped at 3, matched to PPO audio minus PPO seed 33 | -0.4673 | -0.6887 | -0.2269 | 0.1485 | 0.1183 | 0.1774 |
| VoxCeleb1-O recalibrated (eval half) | SPRT, capped at 3 (reward-tuned) minus PPO seed 11 | 0.9168 | 0.6156 | 1.239 | 0.1558 | 0.1369 | 0.1743 |
| VoxCeleb1-O recalibrated (eval half) | SPRT, capped at 3 (reward-tuned) minus PPO seed 22 | 1.127 | 0.8856 | 1.378 | 0.2252 | 0.1902 | 0.2589 |
| VoxCeleb1-O recalibrated (eval half) | SPRT, capped at 3 (reward-tuned) minus PPO seed 33 | 1.269 | 1.031 | 1.507 | 0.1645 | 0.1444 | 0.1846 |
| VoxCeleb1-O recalibrated (eval half) | SPRT, capped at 3, matched to PPO audio minus PPO seed 11 | -0.2975 | -0.4838 | -0.1013 | -0.01106 | -0.01699 | -0.005027 |
| VoxCeleb1-O recalibrated (eval half) | SPRT, capped at 3, matched to PPO audio minus PPO seed 22 | -0.08709 | -0.2253 | 0.0753 | 0.05825 | 0.04458 | 0.073 |
| VoxCeleb1-O recalibrated (eval half) | SPRT, capped at 3, matched to PPO audio minus PPO seed 33 | 0.05471 | -0.1025 | 0.2143 | -0.002401 | -0.006808 | 0.001852 |
| VoxCeleb1-O recalibrated (eval half) | confidence-interval rule, capped at 3 (reward-tuned) minus PPO seed 11 | 1.319 | 0.9346 | 1.707 | 0.1076 | 0.09215 | 0.1232 |
| VoxCeleb1-O recalibrated (eval half) | confidence-interval rule, capped at 3 (reward-tuned) minus PPO seed 22 | 1.529 | 1.14 | 1.908 | 0.1769 | 0.1463 | 0.2091 |
| VoxCeleb1-O recalibrated (eval half) | confidence-interval rule, capped at 3 (reward-tuned) minus PPO seed 33 | 1.671 | 1.164 | 2.127 | 0.1163 | 0.09988 | 0.1322 |
| VoxCeleb1-O recalibrated (eval half) | confidence-interval rule, capped at 3, matched to PPO audio minus PPO seed 11 | -4.685 | -6.567 | -2.961 | 0.3824 | 0.334 | 0.4217 |
| VoxCeleb1-O recalibrated (eval half) | confidence-interval rule, capped at 3, matched to PPO audio minus PPO seed 22 | -4.474 | -6.336 | -2.771 | 0.4517 | 0.3897 | 0.5054 |
| VoxCeleb1-O recalibrated (eval half) | confidence-interval rule, capped at 3, matched to PPO audio minus PPO seed 33 | -4.332 | -6.102 | -2.77 | 0.391 | 0.3417 | 0.4313 |
