Recomputed against the published Phase 7 / 7c numbers.

| system | metric | published | recomputed | abs_difference | tolerance | match | source |
|---|---|---|---|---|---|---|---|
| PPO seed 11 | balanced accuracy (%) | 98.98 | 98.98 | 1.421e-14 | 0.005 | True | p7_ppo_eval.csv |
| PPO seed 11 | FAR (%) | 2.033 | 2.033 | 0 | 0.005 | True | p7_ppo_eval.csv |
| PPO seed 11 | FRR (%) | 0 | 0 | 0 | 0.005 | True | p7_ppo_eval.csv |
| PPO seed 11 | mean audio (chunks) | 1.188 | 1.188 | 0 | 0.0005 | True | p7_ppo_eval.csv |
| PPO seed 22 | balanced accuracy (%) | 98.62 | 98.62 | 0 | 0.005 | True | p7_ppo_eval.csv |
| PPO seed 22 | FAR (%) | 2.767 | 2.767 | 0 | 0.005 | True | p7_ppo_eval.csv |
| PPO seed 22 | FRR (%) | 0 | 0 | 0 | 0.005 | True | p7_ppo_eval.csv |
| PPO seed 22 | mean audio (chunks) | 1.131 | 1.131 | 0 | 0.0005 | True | p7_ppo_eval.csv |
| PPO seed 33 | balanced accuracy (%) | 99.1 | 99.1 | 0 | 0.005 | True | p7_ppo_eval.csv |
| PPO seed 33 | FAR (%) | 1.8 | 1.8 | 0 | 0.005 | True | p7_ppo_eval.csv |
| PPO seed 33 | FRR (%) | 0 | 0 | 0 | 0.005 | True | p7_ppo_eval.csv |
| PPO seed 33 | mean audio (chunks) | 1.164 | 1.164 | 0 | 0.0005 | True | p7_ppo_eval.csv |
| hysteresis (hand-tuned, 3 constants) | balanced accuracy (%) | 98.67 | 98.67 | 1.421e-14 | 0.005 | True | demo_policy_comparison.csv |
| hysteresis (hand-tuned, 3 constants) | FAR (%) | 2.667 | 2.667 | 0 | 0.005 | True | demo_policy_comparison.csv |
| hysteresis (hand-tuned, 3 constants) | FRR (%) | 0 | 0 | 0 | 0.005 | True | demo_policy_comparison.csv |
| hysteresis (hand-tuned, 3 constants) | mean audio (chunks) | 1.497 | 1.497 | 0 | 0.0005 | True | demo_policy_comparison.csv |
| fixed threshold, k=1 | balanced accuracy (%) | 94.55 | 94.55 | 0 | 0.005 | True | demo_policy_comparison.csv |
| fixed threshold, k=1 | FAR (%) | 10.4 | 10.4 | 0 | 0.005 | True | demo_policy_comparison.csv |
| fixed threshold, k=1 | FRR (%) | 0.5 | 0.5 | 0 | 0.005 | True | demo_policy_comparison.csv |
| fixed threshold, k=1 | mean audio (chunks) | 1 | 1 | 0 | 0.0005 | True | demo_policy_comparison.csv |
| fixed threshold, k=2 | balanced accuracy (%) | 97.63 | 97.63 | 0 | 0.005 | True | demo_policy_comparison.csv |
| fixed threshold, k=2 | FAR (%) | 4.733 | 4.733 | 0 | 0.005 | True | demo_policy_comparison.csv |
| fixed threshold, k=2 | FRR (%) | 0 | 0 | 0 | 0.005 | True | demo_policy_comparison.csv |
| fixed threshold, k=2 | mean audio (chunks) | 2 | 2 | 0 | 0.0005 | True | demo_policy_comparison.csv |
| fixed threshold, k=5 | balanced accuracy (%) | 98.68 | 98.68 | 0 | 0.005 | True | demo_policy_comparison.csv |
| fixed threshold, k=5 | FAR (%) | 2.633 | 2.633 | 0 | 0.005 | True | demo_policy_comparison.csv |
| fixed threshold, k=5 | FRR (%) | 0 | 0 | 0 | 0.005 | True | demo_policy_comparison.csv |
| fixed threshold, k=5 | mean audio (chunks) | 5 | 5 | 0 | 0.0005 | True | demo_policy_comparison.csv |
| per-chunk (hand-tuned, 10 constants) | balanced accuracy (%) | 98.58 | 98.58 | 1.421e-14 | 0.005 | True | p7c_perk_eval.csv |
| per-chunk (hand-tuned, 10 constants) | FAR (%) | 2.833 | 2.833 | 0 | 0.005 | True | p7c_perk_eval.csv |
| per-chunk (hand-tuned, 10 constants) | FRR (%) | 0 | 0 | 0 | 0.005 | True | p7c_perk_eval.csv |
| per-chunk (hand-tuned, 10 constants) | mean audio (chunks) | 1.553 | 1.553 | 0 | 0.0005 | True | p7c_perk_eval.csv |
| PPO mean of 3 seeds | balanced accuracy (%) | 98.9 | 98.9 | 0 | 0.005 | True | p7_ppo_eval.csv |
| PPO mean of 3 seeds | mean audio (chunks) | 1.161 | 1.161 | 0 | 0.0005 | True | p7_ppo_eval.csv |
