Seconds of audio per attempt, genuine and impostor separately. Classical rules capped at 3 chunks, tuned on the LibriSpeech training split only (reward-tuned, or most accurate within PPO's training audio of 1.126 s); PPO loaded, not retrained. Trial sets as in M8.

| trial_set | system | attempts | n | mean_s | median_s | p95_s | max_s | share_decided_at_1s_pct |
|---|---|---|---|---|---|---|---|---|
| LibriSpeech held-out | PPO seed 11 | genuine | 200 | 1.075 | 1 | 2 | 2 | 92.5 |
| LibriSpeech held-out | PPO seed 11 | impostor | 3000 | 1.196 | 1 | 2 | 4 | 85.03 |
| LibriSpeech held-out | PPO seed 22 | genuine | 200 | 1.04 | 1 | 1 | 2 | 96 |
| LibriSpeech held-out | PPO seed 22 | impostor | 3000 | 1.137 | 1 | 2 | 3 | 88.23 |
| LibriSpeech held-out | PPO seed 33 | genuine | 200 | 1.075 | 1 | 2 | 2 | 92.5 |
| LibriSpeech held-out | PPO seed 33 | impostor | 3000 | 1.17 | 1 | 2 | 4 | 86.43 |
| LibriSpeech held-out | hand-tuned rule, capped at 3 (reward-tuned) | genuine | 200 | 1.09 | 1 | 2 | 3 | 91.5 |
| LibriSpeech held-out | hand-tuned rule, capped at 3 (reward-tuned) | impostor | 3000 | 1.596 | 1 | 3 | 3 | 65.13 |
| LibriSpeech held-out | hand-tuned rule, capped at 3, matched to PPO audio | genuine | 200 | 1.195 | 1 | 2 | 3 | 83.5 |
| LibriSpeech held-out | hand-tuned rule, capped at 3, matched to PPO audio | impostor | 3000 | 1.171 | 1 | 3 | 3 | 89.3 |
| LibriSpeech held-out | SPRT, capped at 3 (reward-tuned) | genuine | 200 | 1.155 | 1 | 2 | 3 | 85 |
| LibriSpeech held-out | SPRT, capped at 3 (reward-tuned) | impostor | 3000 | 1.384 | 1 | 3 | 3 | 69.67 |
| LibriSpeech held-out | SPRT, capped at 3, matched to PPO audio | genuine | 200 | 1.085 | 1 | 2 | 2 | 91.5 |
| LibriSpeech held-out | SPRT, capped at 3, matched to PPO audio | impostor | 3000 | 1.164 | 1 | 2 | 3 | 87.07 |
| LibriSpeech held-out | confidence-interval rule, capped at 3 (reward-tuned) | genuine | 200 | 1.125 | 1 | 2 | 2 | 87.5 |
| LibriSpeech held-out | confidence-interval rule, capped at 3 (reward-tuned) | impostor | 3000 | 1.347 | 1 | 3 | 3 | 76.63 |
| LibriSpeech held-out | confidence-interval rule, capped at 3, matched to PPO audio | genuine | 200 | 1.48 | 1 | 3 | 3 | 61.5 |
| LibriSpeech held-out | confidence-interval rule, capped at 3, matched to PPO audio | impostor | 3000 | 1.151 | 1 | 2 | 3 | 88.63 |
| VoxCeleb1-O zero-shot | PPO seed 11 | genuine | 13796 | 1.531 | 1 | 3 | 4 | 62.9 |
| VoxCeleb1-O zero-shot | PPO seed 11 | impostor | 13740 | 1.025 | 1 | 1 | 4 | 97.79 |
| VoxCeleb1-O zero-shot | PPO seed 22 | genuine | 13796 | 1.359 | 1 | 3 | 3 | 71.27 |
| VoxCeleb1-O zero-shot | PPO seed 22 | impostor | 13740 | 1.017 | 1 | 1 | 3 | 98.36 |
| VoxCeleb1-O zero-shot | PPO seed 33 | genuine | 13796 | 1.511 | 1 | 3 | 4 | 63.85 |
| VoxCeleb1-O zero-shot | PPO seed 33 | impostor | 13740 | 1.021 | 1 | 1 | 4 | 98.11 |
| VoxCeleb1-O zero-shot | hand-tuned rule, capped at 3 (reward-tuned) | genuine | 13796 | 1.821 | 1 | 3 | 3 | 53.17 |
| VoxCeleb1-O zero-shot | hand-tuned rule, capped at 3 (reward-tuned) | impostor | 13740 | 1.122 | 1 | 2 | 3 | 91.75 |
| VoxCeleb1-O zero-shot | hand-tuned rule, capped at 3, matched to PPO audio | genuine | 13796 | 1.804 | 1 | 3 | 3 | 54.44 |
| VoxCeleb1-O zero-shot | hand-tuned rule, capped at 3, matched to PPO audio | impostor | 13740 | 1.014 | 1 | 1 | 3 | 98.92 |
| VoxCeleb1-O zero-shot | SPRT, capped at 3 (reward-tuned) | genuine | 13796 | 1.805 | 2 | 3 | 3 | 46.42 |
| VoxCeleb1-O zero-shot | SPRT, capped at 3 (reward-tuned) | impostor | 13740 | 1.071 | 1 | 2 | 3 | 93.47 |
| VoxCeleb1-O zero-shot | SPRT, capped at 3, matched to PPO audio | genuine | 13796 | 1.504 | 1 | 3 | 3 | 63.24 |
| VoxCeleb1-O zero-shot | SPRT, capped at 3, matched to PPO audio | impostor | 13740 | 1.019 | 1 | 1 | 3 | 98.25 |
| VoxCeleb1-O zero-shot | confidence-interval rule, capped at 3 (reward-tuned) | genuine | 13796 | 1.736 | 1 | 3 | 3 | 53.7 |
| VoxCeleb1-O zero-shot | confidence-interval rule, capped at 3 (reward-tuned) | impostor | 13740 | 1.055 | 1 | 1 | 3 | 95.55 |
| VoxCeleb1-O zero-shot | confidence-interval rule, capped at 3, matched to PPO audio | genuine | 13796 | 2.165 | 3 | 3 | 3 | 33.68 |
| VoxCeleb1-O zero-shot | confidence-interval rule, capped at 3, matched to PPO audio | impostor | 13740 | 1.013 | 1 | 1 | 3 | 98.85 |
| VoxCeleb1-O recalibrated (eval half) | PPO seed 11 | genuine | 6479 | 1.278 | 1 | 3 | 4 | 78.75 |
| VoxCeleb1-O recalibrated (eval half) | PPO seed 11 | impostor | 3101 | 1.11 | 1 | 2 | 4 | 90.87 |
| VoxCeleb1-O recalibrated (eval half) | PPO seed 22 | genuine | 6479 | 1.19 | 1 | 2 | 3 | 83.79 |
| VoxCeleb1-O recalibrated (eval half) | PPO seed 22 | impostor | 3101 | 1.08 | 1 | 2 | 3 | 92.87 |
| VoxCeleb1-O recalibrated (eval half) | PPO seed 33 | genuine | 6479 | 1.274 | 1 | 3 | 4 | 79.13 |
| VoxCeleb1-O recalibrated (eval half) | PPO seed 33 | impostor | 3101 | 1.092 | 1 | 2 | 4 | 92.07 |
| VoxCeleb1-O recalibrated (eval half) | hand-tuned rule, capped at 3 (reward-tuned) | genuine | 6479 | 1.404 | 1 | 3 | 3 | 74.58 |
| VoxCeleb1-O recalibrated (eval half) | hand-tuned rule, capped at 3 (reward-tuned) | impostor | 3101 | 1.43 | 1 | 3 | 3 | 74.14 |
| VoxCeleb1-O recalibrated (eval half) | hand-tuned rule, capped at 3, matched to PPO audio | genuine | 6479 | 1.5 | 1 | 3 | 3 | 69.15 |
| VoxCeleb1-O recalibrated (eval half) | hand-tuned rule, capped at 3, matched to PPO audio | impostor | 3101 | 1.079 | 1 | 2 | 3 | 94.2 |
| VoxCeleb1-O recalibrated (eval half) | SPRT, capped at 3 (reward-tuned) | genuine | 6479 | 1.44 | 1 | 3 | 3 | 67.53 |
| VoxCeleb1-O recalibrated (eval half) | SPRT, capped at 3 (reward-tuned) | impostor | 3101 | 1.252 | 1 | 2 | 3 | 77.94 |
| VoxCeleb1-O recalibrated (eval half) | SPRT, capped at 3, matched to PPO audio | genuine | 6479 | 1.272 | 1 | 3 | 3 | 78.59 |
| VoxCeleb1-O recalibrated (eval half) | SPRT, capped at 3, matched to PPO audio | impostor | 3101 | 1.088 | 1 | 2 | 3 | 92.45 |
| VoxCeleb1-O recalibrated (eval half) | confidence-interval rule, capped at 3 (reward-tuned) | genuine | 6479 | 1.387 | 1 | 3 | 3 | 72.63 |
| VoxCeleb1-O recalibrated (eval half) | confidence-interval rule, capped at 3 (reward-tuned) | impostor | 3101 | 1.214 | 1 | 3 | 3 | 83.91 |
| VoxCeleb1-O recalibrated (eval half) | confidence-interval rule, capped at 3, matched to PPO audio | genuine | 6479 | 1.86 | 2 | 3 | 3 | 47.14 |
| VoxCeleb1-O recalibrated (eval half) | confidence-interval rule, capped at 3, matched to PPO audio | impostor | 3101 | 1.074 | 1 | 2 | 3 | 93.78 |
