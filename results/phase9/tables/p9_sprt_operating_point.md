Truncated SPRT on the 3,200 held-out trials. Primary = density model chosen by BIC on the training split.

| system | balanced_accuracy_pct | far_pct | fa_errors | n_impostor | far_reliable | frr_pct | fr_errors | n_target | frr_reliable | mean_chunks | mean_seconds | stopped_at_1 | stopped_at_2 | stopped_at_3 | stopped_at_4 | stopped_at_5 | role | heldout_mean_reward_balanced | alpha | beta | truncation |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SPRT (pooled) | 99.35 | 1.3 | 39 | 3000 | True | 0 | 0 | 200 | False | 1.421 | 1.421 | 2254 | 700 | 142 | 52 | 52 | primary | 0.9217 | 0.007099 | 0.003493 | sign |
| SPRT (per chunk index) | 99.47 | 1.067 | 32 | 3000 | True | 0 | 0 | 200 | False | 1.323 | 1.323 | 2377 | 685 | 88 | 28 | 22 | secondary | 0.927 | 0.007099 | 0.02932 | sign |
