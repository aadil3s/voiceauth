Seconds of audio per attempt, genuine and impostor separately. Trial sets: LibriSpeech held-out pool (200 target, 3,000 impostor); VoxCeleb1-O zero-shot (27,536 trials, test file >= 5 s); VoxCeleb1-O recalibrated (M7 evaluation half, impostor-statistics map; not the official protocol). All rules tuned on the LibriSpeech training split only; PPO loaded, not retrained.

| trial_set | system | attempts | n | mean_s | median_s | p95_s | max_s | share_decided_at_1s_pct |
|---|---|---|---|---|---|---|---|---|
| LibriSpeech held-out | PPO seed 11 | genuine | 200 | 1.075 | 1 | 2 | 2 | 92.5 |
| LibriSpeech held-out | PPO seed 11 | impostor | 3000 | 1.196 | 1 | 2 | 4 | 85.03 |
| LibriSpeech held-out | PPO seed 22 | genuine | 200 | 1.04 | 1 | 1 | 2 | 96 |
| LibriSpeech held-out | PPO seed 22 | impostor | 3000 | 1.137 | 1 | 2 | 3 | 88.23 |
| LibriSpeech held-out | PPO seed 33 | genuine | 200 | 1.075 | 1 | 2 | 2 | 92.5 |
| LibriSpeech held-out | PPO seed 33 | impostor | 3000 | 1.17 | 1 | 2 | 4 | 86.43 |
| LibriSpeech held-out | hand-tuned rule (reward-tuned) | genuine | 200 | 1.09 | 1 | 2 | 3 | 91.5 |
| LibriSpeech held-out | hand-tuned rule (reward-tuned) | impostor | 3000 | 1.524 | 1 | 5 | 5 | 80.2 |
| LibriSpeech held-out | per-chunk rule (reward-tuned) | genuine | 200 | 1.09 | 1 | 2 | 3 | 91.5 |
| LibriSpeech held-out | per-chunk rule (reward-tuned) | impostor | 3000 | 1.584 | 1 | 4 | 5 | 65.13 |
| LibriSpeech held-out | SPRT (reward-tuned) | genuine | 200 | 1.175 | 1 | 2 | 3 | 83 |
| LibriSpeech held-out | SPRT (reward-tuned) | impostor | 3000 | 1.438 | 1 | 3 | 5 | 69.6 |
| LibriSpeech held-out | confidence-interval rule (reward-tuned) | genuine | 200 | 1.125 | 1 | 2 | 2 | 87.5 |
| LibriSpeech held-out | confidence-interval rule (reward-tuned) | impostor | 3000 | 1.461 | 1 | 4 | 5 | 76.63 |
| LibriSpeech held-out | hand-tuned rule, matched to PPO audio | genuine | 200 | 1.02 | 1 | 1 | 2 | 98 |
| LibriSpeech held-out | hand-tuned rule, matched to PPO audio | impostor | 3000 | 1.168 | 1 | 2 | 5 | 91.47 |
| LibriSpeech held-out | confidence-interval rule, matched to PPO audio | genuine | 200 | 1.16 | 1 | 2 | 3 | 84.5 |
| LibriSpeech held-out | confidence-interval rule, matched to PPO audio | impostor | 3000 | 1.173 | 1 | 2 | 5 | 89.67 |
| LibriSpeech held-out | SPRT, matched to PPO audio | genuine | 200 | 1.165 | 1 | 2 | 3 | 84 |
| LibriSpeech held-out | SPRT, matched to PPO audio | impostor | 3000 | 1.161 | 1 | 2 | 5 | 89.3 |
| VoxCeleb1-O zero-shot | PPO seed 11 | genuine | 13796 | 1.531 | 1 | 3 | 4 | 62.9 |
| VoxCeleb1-O zero-shot | PPO seed 11 | impostor | 13740 | 1.025 | 1 | 1 | 4 | 97.79 |
| VoxCeleb1-O zero-shot | PPO seed 22 | genuine | 13796 | 1.359 | 1 | 3 | 3 | 71.27 |
| VoxCeleb1-O zero-shot | PPO seed 22 | impostor | 13740 | 1.017 | 1 | 1 | 3 | 98.36 |
| VoxCeleb1-O zero-shot | PPO seed 33 | genuine | 13796 | 1.511 | 1 | 3 | 4 | 63.85 |
| VoxCeleb1-O zero-shot | PPO seed 33 | impostor | 13740 | 1.021 | 1 | 1 | 4 | 98.11 |
| VoxCeleb1-O zero-shot | hand-tuned rule (reward-tuned) | genuine | 13796 | 2.168 | 1 | 5 | 5 | 58.65 |
| VoxCeleb1-O zero-shot | hand-tuned rule (reward-tuned) | impostor | 13740 | 1.061 | 1 | 1 | 5 | 96.64 |
| VoxCeleb1-O zero-shot | per-chunk rule (reward-tuned) | genuine | 13796 | 2.018 | 1 | 4 | 5 | 53.17 |
| VoxCeleb1-O zero-shot | per-chunk rule (reward-tuned) | impostor | 13740 | 1.104 | 1 | 2 | 5 | 91.75 |
| VoxCeleb1-O zero-shot | SPRT (reward-tuned) | genuine | 13796 | 2.139 | 2 | 5 | 5 | 42.5 |
| VoxCeleb1-O zero-shot | SPRT (reward-tuned) | impostor | 13740 | 1.073 | 1 | 2 | 5 | 93.42 |
| VoxCeleb1-O zero-shot | confidence-interval rule (reward-tuned) | genuine | 13796 | 2.053 | 1 | 5 | 5 | 53.7 |
| VoxCeleb1-O zero-shot | confidence-interval rule (reward-tuned) | impostor | 13740 | 1.061 | 1 | 1 | 5 | 95.55 |
| VoxCeleb1-O zero-shot | hand-tuned rule, matched to PPO audio | genuine | 13796 | 1.423 | 1 | 4 | 5 | 78.34 |
| VoxCeleb1-O zero-shot | hand-tuned rule, matched to PPO audio | impostor | 13740 | 1.013 | 1 | 1 | 5 | 99.05 |
| VoxCeleb1-O zero-shot | confidence-interval rule, matched to PPO audio | genuine | 13796 | 1.977 | 1 | 5 | 5 | 56.36 |
| VoxCeleb1-O zero-shot | confidence-interval rule, matched to PPO audio | impostor | 13740 | 1.012 | 1 | 1 | 5 | 99.05 |
| VoxCeleb1-O zero-shot | SPRT, matched to PPO audio | genuine | 13796 | 1.773 | 1 | 4 | 5 | 54.6 |
| VoxCeleb1-O zero-shot | SPRT, matched to PPO audio | impostor | 13740 | 1.013 | 1 | 1 | 5 | 98.92 |
| VoxCeleb1-O recalibrated (eval half) | PPO seed 11 | genuine | 6479 | 1.278 | 1 | 3 | 4 | 78.75 |
| VoxCeleb1-O recalibrated (eval half) | PPO seed 11 | impostor | 3101 | 1.11 | 1 | 2 | 4 | 90.87 |
| VoxCeleb1-O recalibrated (eval half) | PPO seed 22 | genuine | 6479 | 1.19 | 1 | 2 | 3 | 83.79 |
| VoxCeleb1-O recalibrated (eval half) | PPO seed 22 | impostor | 3101 | 1.08 | 1 | 2 | 3 | 92.87 |
| VoxCeleb1-O recalibrated (eval half) | PPO seed 33 | genuine | 6479 | 1.274 | 1 | 3 | 4 | 79.13 |
| VoxCeleb1-O recalibrated (eval half) | PPO seed 33 | impostor | 3101 | 1.092 | 1 | 2 | 4 | 92.07 |
| VoxCeleb1-O recalibrated (eval half) | hand-tuned rule (reward-tuned) | genuine | 6479 | 1.521 | 1 | 5 | 5 | 76.66 |
| VoxCeleb1-O recalibrated (eval half) | hand-tuned rule (reward-tuned) | impostor | 3101 | 1.285 | 1 | 3 | 5 | 87.1 |
| VoxCeleb1-O recalibrated (eval half) | per-chunk rule (reward-tuned) | genuine | 6479 | 1.466 | 1 | 4 | 5 | 74.58 |
| VoxCeleb1-O recalibrated (eval half) | per-chunk rule (reward-tuned) | impostor | 3101 | 1.38 | 1 | 3 | 5 | 74.14 |
| VoxCeleb1-O recalibrated (eval half) | SPRT (reward-tuned) | genuine | 6479 | 1.592 | 1 | 4 | 5 | 64.18 |
| VoxCeleb1-O recalibrated (eval half) | SPRT (reward-tuned) | impostor | 3101 | 1.271 | 1 | 2 | 5 | 77.75 |
| VoxCeleb1-O recalibrated (eval half) | confidence-interval rule (reward-tuned) | genuine | 6479 | 1.493 | 1 | 4 | 5 | 72.63 |
| VoxCeleb1-O recalibrated (eval half) | confidence-interval rule (reward-tuned) | impostor | 3101 | 1.259 | 1 | 3 | 5 | 83.91 |
| VoxCeleb1-O recalibrated (eval half) | hand-tuned rule, matched to PPO audio | genuine | 6479 | 1.192 | 1 | 2 | 5 | 87.98 |
| VoxCeleb1-O recalibrated (eval half) | hand-tuned rule, matched to PPO audio | impostor | 3101 | 1.083 | 1 | 2 | 5 | 94.81 |
| VoxCeleb1-O recalibrated (eval half) | confidence-interval rule, matched to PPO audio | genuine | 6479 | 1.551 | 1 | 4 | 5 | 70.66 |
| VoxCeleb1-O recalibrated (eval half) | confidence-interval rule, matched to PPO audio | impostor | 3101 | 1.074 | 1 | 2 | 5 | 94.68 |
| VoxCeleb1-O recalibrated (eval half) | SPRT, matched to PPO audio | genuine | 6479 | 1.457 | 1 | 3 | 5 | 69.3 |
| VoxCeleb1-O recalibrated (eval half) | SPRT, matched to PPO audio | impostor | 3101 | 1.074 | 1 | 2 | 5 | 94.2 |
