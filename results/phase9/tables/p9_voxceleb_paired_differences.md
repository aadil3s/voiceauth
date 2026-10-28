Paired differences on the same VoxCeleb1-O trials (test file at least 5 s). 95% bootstrap over the 40 enrolment speakers, 1000 resamples, seed 1346.

| comparison | d_balanced_accuracy_pp | ci_low_pp | ci_high_pp | d_audio_s | audio_ci_low_s | audio_ci_high_s |
|---|---|---|---|---|---|---|
| PPO seed 11 minus hysteresis (hand-tuned, 3 constants) | -3.367 | -3.874 | -2.902 | -0.3366 | -0.3815 | -0.29 |
| PPO seed 22 minus hysteresis (hand-tuned, 3 constants) | -3.624 | -4.06 | -3.235 | -0.4268 | -0.4781 | -0.3744 |
| PPO seed 33 minus hysteresis (hand-tuned, 3 constants) | -4.545 | -5.179 | -3.986 | -0.3488 | -0.3959 | -0.3011 |
| SPRT (pooled) minus PPO seed 11 | 1.229 | 0.8084 | 1.611 | 0.3286 | 0.2952 | 0.3591 |
| SPRT (pooled) minus PPO seed 22 | 1.486 | 0.899 | 2.019 | 0.4187 | 0.3791 | 0.4567 |
| SPRT (pooled) minus PPO seed 33 | 2.407 | 2.056 | 2.728 | 0.3408 | 0.3061 | 0.3721 |
| SPRT (pooled) minus hysteresis (hand-tuned, 3 constants) | -2.138 | -2.849 | -1.508 | -0.008026 | -0.02922 | 0.00995 |
