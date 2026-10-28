NOT the official VoxCeleb1-O protocol: speaker-disjoint calibration/evaluation halves of the 40 test speakers (seed 1347); results on the evaluation half only; trials whose test file is at least 5 s. Chunk-score statistics on the evaluation half after each map.

| condition | chunk_scores_clipped | chunk_scores_total | target_mean | target_sd | impostor_mean | impostor_sd |
|---|---|---|---|---|---|---|
| uncalibrated (frozen, as in M5) | 0 | 4.79e+04 | 0.3657 | 0.1328 | 0.007588 | 0.08168 |
| recalibrated: impostor statistics | 0 | 4.79e+04 | 0.4643 | 0.1449 | 0.07352 | 0.08912 |
| recalibrated: both class means | 68 | 4.79e+04 | 0.555 | 0.1788 | 0.0725 | 0.1101 |
| LibriSpeech training split (reference) |  |  | 0.5327 | 0.1185 | 0.07785 | 0.09031 |
