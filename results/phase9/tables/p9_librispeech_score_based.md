Held-out pool: 10 enrolled speakers x (20 genuine + 300 impostor) = 200 target and 3,000 impostor trials. minDCF with C_miss = C_fa = 1. Intervals: 95% percentile bootstrap, 1,000 resamples of the 10 enrolled speakers, seed 1346. 'unreliable' = fewer than 30 errors behind the rate (Doddington's rule of 30).

| system | EER % [95% CI] | minDCF P=0.01 [95% CI] | minDCF P=0.05 [95% CI] | FRR at FAR 1% | FRR at FAR 0.1% |
|---|---|---|---|---|---|
| chunk average, k=1 | 2.40 [1.50, 3.13] | 0.278 [0.178, 0.329] | 0.191 [0.119, 0.237] | 7.50% (15/200 FR, 30/3000 FA) (unreliable) | 19.50% (39/200 FR, 3/3000 FA) (unreliable) |
| chunk average, k=2 | 0.50 [0.00, 1.50] | 0.068 [0.000, 0.144] | 0.039 [0.000, 0.068] | 0.50% (1/200 FR, 30/3000 FA) (unreliable) | 2.00% (4/200 FR, 3/3000 FA) (unreliable) |
| chunk average, k=3 | 0.13 [0.00, 0.40] | 0.020 [0.000, 0.035] | 0.020 [0.000, 0.035] | 0.00% (0/200 FR, 30/3000 FA) (unreliable) | 1.50% (3/200 FR, 3/3000 FA) (unreliable) |
| chunk average, k=4 | 0.03 [0.00, 0.10] | 0.015 [0.000, 0.030] | 0.006 [0.000, 0.015] | 0.00% (0/200 FR, 30/3000 FA) (unreliable) | 0.00% (0/200 FR, 3/3000 FA) (unreliable) |
| chunk average, k=5 | 0.07 [0.00, 0.20] | 0.010 [0.000, 0.020] | 0.010 [0.000, 0.015] | 0.00% (0/200 FR, 30/3000 FA) (unreliable) | 0.00% (0/200 FR, 3/3000 FA) (unreliable) |
| single embedding, 1 s | 2.40 [1.50, 3.13] | 0.278 [0.178, 0.329] | 0.191 [0.119, 0.237] | 7.50% (15/200 FR, 30/3000 FA) (unreliable) | 19.50% (39/200 FR, 3/3000 FA) (unreliable) |
| single embedding, 2 s | 0.13 [0.00, 0.33] | 0.038 [0.000, 0.076] | 0.011 [0.000, 0.034] | 0.00% (0/200 FR, 30/3000 FA) (unreliable) | 0.50% (1/200 FR, 3/3000 FA) (unreliable) |
| single embedding, 3 s | 0.00 [0.00, 0.00] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.00% (0/200 FR, 30/3000 FA) (unreliable) | 0.00% (0/200 FR, 3/3000 FA) (unreliable) |
| single embedding, 4 s | 0.00 [0.00, 0.00] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.00% (0/200 FR, 30/3000 FA) (unreliable) | 0.00% (0/200 FR, 3/3000 FA) (unreliable) |
| single embedding, 5 s | 0.00 [0.00, 0.00] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.00% (0/200 FR, 30/3000 FA) (unreliable) | 0.00% (0/200 FR, 3/3000 FA) (unreliable) |
| full utterance | 0.00 [0.00, 0.00] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.00% (0/200 FR, 30/3000 FA) (unreliable) | 0.00% (0/200 FR, 3/3000 FA) (unreliable) |
