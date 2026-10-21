PRD table 1, M1 version: SPRT is added in M2. Held-out pool: 10 enrolled speakers x (20 genuine + 300 impostor) = 200 target and 3,000 impostor trials. minDCF with C_miss = C_fa = 1. Intervals: 95% percentile bootstrap, 1,000 resamples of the 10 enrolled speakers, seed 1346. 'unreliable' = fewer than 30 errors behind the rate (Doddington's rule of 30).

| method | type | balanced_accuracy_pct | far_pct | frr_pct | mean_audio_s | eer_pct | min_dcf_p0.01 | min_dcf_p0.05 |
|---|---|---|---|---|---|---|---|---|
| PPO (mean +/- std, 3 seeds) | sequential | 98.90 +/- 0.25 | 2.20 +/- 0.50 | 0.00 +/- 0.00 | 1.161 +/- 0.029 | n/a (decides, does not score) | n/a | n/a |
| hysteresis (hand-tuned, 3 constants) | sequential | 98.67 | 2.67 | 0.00 | 1.497 | n/a (decides, does not score) | n/a | n/a |
| per-chunk (hand-tuned, 10 constants) | sequential | 98.58 | 2.83 | 0.00 | 1.553 | n/a (decides, does not score) | n/a | n/a |
| SPRT | sequential | added in M2 |  |  |  |  |  |  |
| fixed 1 chunk | fixed length | 94.55 | 10.40 | 0.50 | 1.000 | 2.40 | 0.278 | 0.191 |
| fixed 2 chunks | fixed length | 97.63 | 4.73 | 0.00 | 2.000 | 0.50 | 0.068 | 0.039 |
| fixed 3 chunks | fixed length | 99.07 | 1.87 | 0.00 | 3.000 | 0.13 | 0.020 | 0.020 |
| fixed 4 chunks | fixed length | 98.52 | 2.97 | 0.00 | 4.000 | 0.03 | 0.015 | 0.006 |
| fixed 5 chunks | fixed length | 98.68 | 2.63 | 0.00 | 5.000 | 0.07 | 0.010 | 0.010 |
| full utterance | score only | n/a (no tuned threshold) | n/a | n/a | full test utterance | 0.00 | 0.000 | 0.000 |
