Per-chunk cosine scores. d' = (target mean - impostor mean) / sqrt of the mean of the two variances: how far apart the two groups sit, in standard deviations.

| data | chunk | target_mean | target_sd | impostor_mean | impostor_sd | d_prime |
|---|---|---|---|---|---|---|
| LibriSpeech training split | 1 | 0.4753 | 0.1243 | 0.07939 | 0.08969 | 3.652 |
| LibriSpeech training split | 2 | 0.5533 | 0.1075 | 0.08013 | 0.09116 | 4.748 |
| LibriSpeech training split | 3 | 0.5514 | 0.1093 | 0.07575 | 0.09044 | 4.743 |
| LibriSpeech training split | 4 | 0.5416 | 0.1202 | 0.07675 | 0.09056 | 4.369 |
| LibriSpeech training split | 5 | 0.5421 | 0.1124 | 0.07725 | 0.08962 | 4.573 |
| LibriSpeech training split | pooled | 0.5327 | 0.1185 | 0.07785 | 0.09031 | 4.317 |
| LibriSpeech held-out pool | 1 | 0.4933 | 0.09766 | 0.09656 | 0.09244 | 4.172 |
| LibriSpeech held-out pool | 2 | 0.5622 | 0.09386 | 0.09084 | 0.09459 | 5.002 |
| LibriSpeech held-out pool | 3 | 0.5638 | 0.09036 | 0.08999 | 0.09341 | 5.156 |
| LibriSpeech held-out pool | 4 | 0.5625 | 0.08874 | 0.08875 | 0.09557 | 5.138 |
| LibriSpeech held-out pool | 5 | 0.5418 | 0.0986 | 0.08972 | 0.09267 | 4.725 |
| LibriSpeech held-out pool | pooled | 0.5447 | 0.09772 | 0.09117 | 0.09378 | 4.736 |
| VoxCeleb1-O (test file at least 5 s) | 1 | 0.3262 | 0.1376 | 0.01087 | 0.08183 | 2.785 |
| VoxCeleb1-O (test file at least 5 s) | 2 | 0.3626 | 0.1288 | 0.01191 | 0.08358 | 3.23 |
| VoxCeleb1-O (test file at least 5 s) | 3 | 0.3666 | 0.126 | 0.01219 | 0.08307 | 3.32 |
| VoxCeleb1-O (test file at least 5 s) | 4 | 0.3658 | 0.1281 | 0.01185 | 0.0837 | 3.272 |
| VoxCeleb1-O (test file at least 5 s) | 5 | 0.3635 | 0.1296 | 0.01138 | 0.0839 | 3.226 |
| VoxCeleb1-O (test file at least 5 s) | pooled | 0.3569 | 0.131 | 0.01164 | 0.08322 | 3.147 |
