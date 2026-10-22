Tuned SPRT minus each other system on the same 3,200 held-out trials. 95% paired bootstrap: 1000 resamples of the 10 held-out enrolled speakers, seed 1346. Positive balanced accuracy = SPRT more accurate; positive audio = SPRT listens longer.

| comparison | d_balanced_accuracy_pp | ci_low_pp | ci_high_pp | d_audio_s | audio_ci_low_s | audio_ci_high_s |
|---|---|---|---|---|---|---|
| SPRT (pooled) minus PPO seed 11 | 0.3667 | 0.08333 | 0.7167 | 0.2328 | 0.1897 | 0.2819 |
| SPRT (pooled) minus PPO seed 22 | 0.7333 | 0.3496 | 1.217 | 0.2906 | 0.2356 | 0.3525 |
| SPRT (pooled) minus PPO seed 33 | 0.25 | -0.05 | 0.5833 | 0.2572 | 0.2112 | 0.3088 |
| SPRT (pooled) minus hysteresis (hand-tuned, 3 constants) | 0.6833 | 0.2833 | 1.25 | -0.07531 | -0.1119 | -0.03687 |
