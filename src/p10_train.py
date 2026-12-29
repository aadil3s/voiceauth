"""Phase 10: train one PPO seed, optionally with different reward weights.

    python -m src.p10_train --seed 44                       original reward
    python -m src.p10_train --seed 11 --fa -2 --fr -1 --tag swapped

Same procedure as src/p7_train.py (SB3 PPO MlpPolicy defaults, 200,000 steps,
training split only, config.set_seeds() first, env seeded with the PPO seed).
Only the seed and the false-accept / false-reject weights may differ. Models go
to models/phase10/<tag>/ppo_seed<seed>.zip; episode logs to
results/phase10/monitor/. Nothing existing is overwritten (refuses if present).
"""

from __future__ import annotations

import argparse
import json
import time

import torch

from . import config, p5_chunks, p6_env

PHASE10_MODELS = config.MODELS_DIR / "phase10"
PHASE10_RESULTS = config.RESULTS_DIR / "phase10"
TOTAL_TIMESTEPS = 200_000


class WeightedEnv(p6_env.VerificationEnv):
    """VerificationEnv with configurable false-accept / false-reject penalties."""

    def __init__(self, *args, fa: float = config.REWARD_FALSE_ACCEPT,
                 fr: float = config.REWARD_FALSE_REJECT, **kw):
        super().__init__(*args, **kw)
        self.fa, self.fr = float(fa), float(fr)

    def _decision_reward(self, accepted: bool) -> float:
        if accepted:
            return config.REWARD_CORRECT if self._is_genuine else self.fa
        return self.fr if self._is_genuine else config.REWARD_CORRECT


def model_path(tag: str, seed: int):
    return PHASE10_MODELS / tag / f"ppo_seed{seed}.zip"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--fa", type=float, default=config.REWARD_FALSE_ACCEPT)
    ap.add_argument("--fr", type=float, default=config.REWARD_FALSE_REJECT)
    ap.add_argument("--tag", default="original")
    ap.add_argument("--timesteps", type=int, default=TOTAL_TIMESTEPS)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args(argv)

    out = model_path(a.tag, a.seed)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    mon_dir = PHASE10_RESULTS / "monitor"
    mon_dir.mkdir(parents=True, exist_ok=True)

    config.set_seeds()
    torch.set_num_threads(a.threads)
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor

    scores = p5_chunks.load_scores()
    split = p6_env.build_rl_split(scores, save=False)
    env = WeightedEnv(scores, split, train=True, pool=None, fa=a.fa, fr=a.fr)
    env.reset(seed=a.seed)
    env = Monitor(env, filename=str(mon_dir / f"{a.tag}_ppo_seed{a.seed}"))
    model = PPO("MlpPolicy", env, seed=a.seed, verbose=0)
    t0 = time.perf_counter()
    model.learn(total_timesteps=a.timesteps)
    secs = time.perf_counter() - t0
    model.save(str(out))
    info = {"seed": a.seed, "tag": a.tag, "fa": a.fa, "fr": a.fr, "correct": config.REWARD_CORRECT,
            "per_chunk": config.REWARD_PER_CHUNK, "timesteps": a.timesteps,
            "torch_threads": a.threads, "seconds": secs, "model": str(out)}
    (out.parent / f"ppo_seed{a.seed}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
