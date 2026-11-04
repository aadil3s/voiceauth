Each new rule minus each PPO seed on the same trials; 95% paired bootstrap over enrolled speakers, 1000 resamples, seed 1346. Trial sets: LibriSpeech held-out pool (200 target, 3,000 impostor); VoxCeleb1-O zero-shot (27,536 trials, test file >= 5 s); VoxCeleb1-O recalibrated (M7 evaluation half, impostor-statistics map; not the official protocol). All rules tuned on the LibriSpeech training split only; PPO loaded, not retrained.

| trial_set | comparison | d_balanced_accuracy_pp | ci_low_pp | ci_high_pp | d_audio_s | audio_ci_low_s | audio_ci_high_s |
|---|---|---|---|---|---|---|---|
| LibriSpeech held-out | confidence-interval rule (reward-tuned) minus PPO seed 11 | -0.03333 | -0.2171 | 0.15 | 0.2516 | 0.1966 | 0.3128 |
| LibriSpeech held-out | confidence-interval rule (reward-tuned) minus PPO seed 22 | 0.3333 | 0.05 | 0.5833 | 0.3094 | 0.2431 | 0.3838 |
| LibriSpeech held-out | confidence-interval rule (reward-tuned) minus PPO seed 33 | -0.15 | -0.4167 | 0.1 | 0.2759 | 0.2166 | 0.3416 |
| LibriSpeech held-out | hand-tuned rule, matched to PPO audio minus PPO seed 11 | -0.8167 | -1.283 | -0.4667 | -0.02969 | -0.0375 | -0.01969 |
| LibriSpeech held-out | hand-tuned rule, matched to PPO audio minus PPO seed 22 | -0.45 | -1.017 | -0.06667 | 0.02812 | 0.0128 | 0.04438 |
| LibriSpeech held-out | hand-tuned rule, matched to PPO audio minus PPO seed 33 | -0.9333 | -1.467 | -0.5 | -0.005313 | -0.01375 | 0.005 |
| LibriSpeech held-out | confidence-interval rule, matched to PPO audio minus PPO seed 11 | 0.4333 | -0.1833 | 1.067 | -0.01625 | -0.03407 | 0.004687 |
| LibriSpeech held-out | confidence-interval rule, matched to PPO audio minus PPO seed 22 | 0.8 | 0.03333 | 1.583 | 0.04156 | 0.01969 | 0.06656 |
| LibriSpeech held-out | confidence-interval rule, matched to PPO audio minus PPO seed 33 | 0.3167 | -0.35 | 0.9167 | 0.008125 | -0.008758 | 0.02812 |
| LibriSpeech held-out | SPRT, matched to PPO audio minus PPO seed 11 | 0.2333 | -0.3671 | 0.7833 | -0.02687 | -0.04344 | -0.01062 |
| LibriSpeech held-out | SPRT, matched to PPO audio minus PPO seed 22 | 0.6 | -0.1508 | 1.3 | 0.03094 | 0.01468 | 0.05125 |
| LibriSpeech held-out | SPRT, matched to PPO audio minus PPO seed 33 | 0.1167 | -0.55 | 0.6333 | -0.0025 | -0.01687 | 0.01187 |
| VoxCeleb1-O zero-shot | confidence-interval rule (reward-tuned) minus PPO seed 11 | 3.182 | 2.772 | 3.57 | 0.2796 | 0.2401 | 0.3175 |
| VoxCeleb1-O zero-shot | confidence-interval rule (reward-tuned) minus PPO seed 22 | 3.439 | 3.063 | 3.818 | 0.3697 | 0.3231 | 0.4148 |
| VoxCeleb1-O zero-shot | confidence-interval rule (reward-tuned) minus PPO seed 33 | 4.36 | 3.856 | 4.865 | 0.2918 | 0.2512 | 0.3327 |
| VoxCeleb1-O zero-shot | hand-tuned rule, matched to PPO audio minus PPO seed 11 | 0.8479 | 0.4552 | 1.29 | -0.06018 | -0.06886 | -0.05263 |
| VoxCeleb1-O zero-shot | hand-tuned rule, matched to PPO audio minus PPO seed 22 | 1.105 | 0.8279 | 1.407 | 0.03 | 0.0185 | 0.04194 |
| VoxCeleb1-O zero-shot | hand-tuned rule, matched to PPO audio minus PPO seed 33 | 2.026 | 1.524 | 2.578 | -0.04794 | -0.05798 | -0.03795 |
| VoxCeleb1-O zero-shot | confidence-interval rule, matched to PPO audio minus PPO seed 11 | -4.077 | -4.687 | -3.485 | 0.2169 | 0.1955 | 0.2367 |
| VoxCeleb1-O zero-shot | confidence-interval rule, matched to PPO audio minus PPO seed 22 | -3.82 | -4.592 | -3.066 | 0.3071 | 0.2805 | 0.3322 |
| VoxCeleb1-O zero-shot | confidence-interval rule, matched to PPO audio minus PPO seed 33 | -2.899 | -3.391 | -2.416 | 0.2292 | 0.2074 | 0.2495 |
| VoxCeleb1-O zero-shot | SPRT, matched to PPO audio minus PPO seed 11 | -2.367 | -2.714 | -2.032 | 0.1152 | 0.1035 | 0.1266 |
| VoxCeleb1-O zero-shot | SPRT, matched to PPO audio minus PPO seed 22 | -2.109 | -2.575 | -1.631 | 0.2053 | 0.1876 | 0.222 |
| VoxCeleb1-O zero-shot | SPRT, matched to PPO audio minus PPO seed 33 | -1.189 | -1.424 | -0.9664 | 0.1274 | 0.1161 | 0.1387 |
| VoxCeleb1-O recalibrated (eval half) | confidence-interval rule (reward-tuned) minus PPO seed 11 | 1.567 | 1.072 | 2.043 | 0.1938 | 0.1473 | 0.2457 |
| VoxCeleb1-O recalibrated (eval half) | confidence-interval rule (reward-tuned) minus PPO seed 22 | 1.778 | 1.284 | 2.245 | 0.2632 | 0.1987 | 0.3318 |
| VoxCeleb1-O recalibrated (eval half) | confidence-interval rule (reward-tuned) minus PPO seed 33 | 1.92 | 1.313 | 2.51 | 0.2025 | 0.1539 | 0.2555 |
| VoxCeleb1-O recalibrated (eval half) | hand-tuned rule, matched to PPO audio minus PPO seed 11 | -0.02302 | -0.4587 | 0.4419 | -0.06722 | -0.07901 | -0.05612 |
| VoxCeleb1-O recalibrated (eval half) | hand-tuned rule, matched to PPO audio minus PPO seed 22 | 0.1874 | -0.2599 | 0.6697 | 0.002088 | -0.011 | 0.01786 |
| VoxCeleb1-O recalibrated (eval half) | hand-tuned rule, matched to PPO audio minus PPO seed 33 | 0.3292 | -0.2606 | 0.9686 | -0.05856 | -0.06884 | -0.04686 |
| VoxCeleb1-O recalibrated (eval half) | confidence-interval rule, matched to PPO audio minus PPO seed 11 | -1.441 | -1.997 | -0.7926 | 0.1731 | 0.118 | 0.2345 |
| VoxCeleb1-O recalibrated (eval half) | confidence-interval rule, matched to PPO audio minus PPO seed 22 | -1.23 | -1.77 | -0.6116 | 0.2424 | 0.1696 | 0.3212 |
| VoxCeleb1-O recalibrated (eval half) | confidence-interval rule, matched to PPO audio minus PPO seed 33 | -1.088 | -1.534 | -0.6103 | 0.1817 | 0.1252 | 0.2447 |
| VoxCeleb1-O recalibrated (eval half) | SPRT, matched to PPO audio minus PPO seed 11 | -0.8406 | -1.16 | -0.4975 | 0.1095 | 0.0797 | 0.142 |
| VoxCeleb1-O recalibrated (eval half) | SPRT, matched to PPO audio minus PPO seed 22 | -0.6302 | -0.9196 | -0.3256 | 0.1788 | 0.1319 | 0.2293 |
| VoxCeleb1-O recalibrated (eval half) | SPRT, matched to PPO audio minus PPO seed 33 | -0.4884 | -0.7724 | -0.2202 | 0.1182 | 0.08684 | 0.1526 |
