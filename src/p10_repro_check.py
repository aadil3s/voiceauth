import json, numpy as np, sys
sys.path.insert(0, ".")
from src import p5_chunks, p6_env, policies, p7_eval
from src.p10_eval import op_row
from stable_baselines3 import PPO
scores = p5_chunks.load_scores(); split = p6_env.build_rl_split(scores, save=False)
pool = p6_env.make_eval_pool(scores, split)
a = policies.run_episodes(p7_eval.PPOPolicy(PPO.load(str(p7_eval.model_path(11)), device="cpu"), 11), scores, split, pool)
b = policies.run_episodes(p7_eval.PPOPolicy(PPO.load("models/phase10/repro_check/ppo_seed11.zip", device="cpu"), 11), scores, split, pool)
out = {"original_seed11": op_row("orig", a, pool, "ppo", 11), "retrained_seed11_p10_train": op_row("retrained", b, pool, "ppo", 11),
       "identical_decisions": bool(np.array_equal(a["accepted"], b["accepted"]) and np.array_equal(a["chunks"], b["chunks"])),
       "n_episodes_differing": int(((a["accepted"] != b["accepted"]) | (a["chunks"] != b["chunks"])).sum())}
open("results/phase10/repro_check_seed11.json", "w").write(json.dumps(out, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
print(json.dumps({k: (v if not isinstance(v, dict) else {kk: v[kk] for kk in ("balanced_accuracy_pct","far_pct","mean_seconds")}) for k, v in out.items()}, default=str))
