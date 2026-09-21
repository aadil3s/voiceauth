"""Phase 6: the Gymnasium verification environment.

    python -m src.p6_env          build the RL split and describe the environment

WHAT AN RL ENVIRONMENT IS
-------------------------
Reinforcement learning splits the world into an AGENT and an ENVIRONMENT. The
environment holds the state and the rules; the agent only sees an OBSERVATION
and picks an ACTION, and the environment answers with a REWARD and the next
observation. The agent is never told the right answer -- it only ever sees
rewards, and has to work out for itself which actions earn them.

Here, one EPISODE is one verification attempt:

    reset()   a trial is drawn: either a genuine attempt by an enrolled
              speaker, or an impostor. The agent is NOT told which. Chunk 1
              is revealed immediately.

    step(a)   a = accept, reject, or "give me another chunk".
              accept/reject ends the episode with a reward.
              another chunk costs a small amount and reveals one more second.

    at chunk 5, no more audio exists, so a request is forced into a decision.

OBSERVATION -- four numbers
    0  running mean of the chunk scores heard so far
    1  the most recent chunk's score
    2  standard deviation of the scores so far (0.0 when only one is heard)
    3  chunks used so far, divided by the maximum

Note what is NOT in there: no speaker identity, no utterance identity, no
label. The policy is a small network reading four floats, so it cannot memorise
which recording it is looking at -- it can only learn a decision rule over
score statistics. That is the point: the rule has to generalise.

REWARD
    correct decision      +1.0
    false accept          -1.0     letting an impostor in
    false reject          -2.0     locking out the real user; heavier, per the brief
    each chunk consumed   -0.05    the energy cost

The per-chunk cost is the entire reason this problem is interesting. Remove it
and the optimal policy is trivially "always listen to all 5 chunks then decide",
and there is no trade-off to learn.

WHY THIS IS FAST
    Every chunk score was precomputed in Phase 5. The environment never runs
    the encoder -- it indexes a table. That is what makes 100k timesteps take
    minutes rather than hours.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import config, p5_chunks

N_OBS = 4
ACTION_ACCEPT, ACTION_REJECT, ACTION_REQUEST = 0, 1, 2
ACTION_NAMES = {ACTION_ACCEPT: "accept", ACTION_REJECT: "reject",
                ACTION_REQUEST: "request"}


# ---------------------------------------------------------------------------
# train / evaluation split
# ---------------------------------------------------------------------------

@dataclass
class RLSplit:
    """Which speakers and impostor utterances belong to train vs evaluation."""
    train_speakers: np.ndarray      # indices into the Phase 5 speaker axis
    eval_speakers: np.ndarray
    train_impostors: np.ndarray     # indices into the Phase 5 impostor axis
    eval_impostors: np.ndarray
    speaker_ids: list[str]

    def summary(self) -> str:
        return (f"train {len(self.train_speakers)} enrolled speakers, "
                f"{len(self.train_impostors)} impostor utterances\n"
                f"eval  {len(self.eval_speakers)} enrolled speakers, "
                f"{len(self.eval_impostors)} impostor utterances")


def build_rl_split(scores: dict | None = None, save: bool = True) -> RLSplit:
    """Partition enrolled speakers and impostor utterances into train / eval.

    Both are split by SPEAKER. Splitting impostors by speaker rather than by
    utterance matters for the same reason it did in Phase 4a: 20 utterances
    from one person are not 20 independent impostors, so putting some of a
    speaker's utterances in train and the rest in eval would leak.
    """
    scores = scores or p5_chunks.load_scores()
    speaker_ids = scores["speakers"]
    n_spk = len(speaker_ids)
    n_impostor = scores["impostor_scores"].shape[1]

    rng = np.random.default_rng(config.SEED_RL_SPLIT)

    order = rng.permutation(n_spk)
    train_speakers = np.sort(order[:config.N_RL_TRAIN_SPEAKERS])
    eval_speakers = np.sort(order[config.N_RL_TRAIN_SPEAKERS:])

    # Impostor utterances are stored 20-at-a-time per speaker, in speaker
    # order, so reshaping recovers the speaker grouping.
    per = config.N_UTTERANCES_PER_IMPOSTOR
    n_imp_speakers = n_impostor // per
    imp_order = rng.permutation(n_imp_speakers)
    n_train_imp = int(round(config.RL_TRAIN_IMPOSTOR_FRACTION * n_imp_speakers))

    def utterances_of(speaker_slots: np.ndarray) -> np.ndarray:
        return np.sort(np.concatenate(
            [np.arange(s * per, (s + 1) * per) for s in speaker_slots]
        ))

    train_impostors = utterances_of(imp_order[:n_train_imp])
    eval_impostors = utterances_of(imp_order[n_train_imp:])

    split = RLSplit(train_speakers, eval_speakers,
                    train_impostors, eval_impostors, speaker_ids)

    # Assert rather than assume, as in Phase 4a.
    assert not set(train_speakers) & set(eval_speakers), "enrolled speaker leak"
    assert not set(train_impostors) & set(eval_impostors), "impostor utterance leak"

    if save:
        config.RL_SPLIT_PATH.write_text(json.dumps({
            "created": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "seed": config.SEED_RL_SPLIT,
            "train_speaker_ids": [speaker_ids[i] for i in train_speakers],
            "eval_speaker_ids": [speaker_ids[i] for i in eval_speakers],
            "n_train_impostor_utterances": int(len(train_impostors)),
            "n_eval_impostor_utterances": int(len(eval_impostors)),
            "train_impostor_indices": train_impostors.tolist(),
            "eval_impostor_indices": eval_impostors.tolist(),
        }, indent=2), encoding="utf-8")

    return split


# ---------------------------------------------------------------------------
# episode pools
# ---------------------------------------------------------------------------

@dataclass
class EpisodePool:
    """A fixed, enumerable set of episodes.

    `chunk_scores` is (n_episodes, MAX_CHUNKS); `is_genuine` is (n_episodes,).
    Holding evaluation episodes as an explicit list rather than sampling them
    is what lets every policy in Phase 7 be scored on exactly the same trials.
    """
    chunk_scores: np.ndarray
    is_genuine: np.ndarray
    speaker_index: np.ndarray

    def __len__(self) -> int:
        return len(self.is_genuine)

    def describe(self) -> str:
        n_g = int(self.is_genuine.sum())
        return (f"{len(self)} episodes: {n_g} genuine, {len(self) - n_g} impostor "
                f"({n_g / len(self):.1%} genuine)")


def make_eval_pool(scores: dict, split: RLSplit) -> EpisodePool:
    """Every held-out episode, enumerated exhaustively.

    For each held-out enrolled speaker: all 20 of their genuine trials, plus
    every held-out impostor utterance scored against their template. No
    sampling, so the evaluation set is identical on every run and for every
    policy.
    """
    g_all = scores["genuine_scores"]      # (S, 20, K)
    i_all = scores["impostor_scores"]     # (S, N, K)

    chunk_scores, is_genuine, owner = [], [], []
    for s in split.eval_speakers:
        g = g_all[s]                              # (20, K)
        chunk_scores.append(g)
        is_genuine.append(np.ones(len(g), dtype=bool))
        owner.append(np.full(len(g), s))

        i = i_all[s][split.eval_impostors]         # (n_eval_imp, K)
        chunk_scores.append(i)
        is_genuine.append(np.zeros(len(i), dtype=bool))
        owner.append(np.full(len(i), s))

    return EpisodePool(
        chunk_scores=np.concatenate(chunk_scores).astype(np.float32),
        is_genuine=np.concatenate(is_genuine),
        speaker_index=np.concatenate(owner),
    )


def make_train_pool(scores: dict, split: RLSplit) -> EpisodePool:
    """The same, over the training speakers. Used for choosing best-fixed-k."""
    g_all = scores["genuine_scores"]
    i_all = scores["impostor_scores"]

    chunk_scores, is_genuine, owner = [], [], []
    for s in split.train_speakers:
        g = g_all[s]
        chunk_scores.append(g)
        is_genuine.append(np.ones(len(g), dtype=bool))
        owner.append(np.full(len(g), s))

        i = i_all[s][split.train_impostors]
        chunk_scores.append(i)
        is_genuine.append(np.zeros(len(i), dtype=bool))
        owner.append(np.full(len(i), s))

    return EpisodePool(
        chunk_scores=np.concatenate(chunk_scores).astype(np.float32),
        is_genuine=np.concatenate(is_genuine),
        speaker_index=np.concatenate(owner),
    )


# ---------------------------------------------------------------------------
# the environment
# ---------------------------------------------------------------------------

class VerificationEnv(gym.Env):
    """One episode = one verification attempt.

    Two modes:
      sampling mode (pool=None)  draws a fresh trial each reset, balanced
                                 GENUINE_EPISODE_PROB genuine. Used for training.
      replay mode  (pool given)  walks a fixed episode list in order. Used for
                                 evaluation, so every policy sees identical trials.
    """

    metadata = {"render_modes": []}

    def __init__(self, scores: dict, split: RLSplit, train: bool = True,
                 pool: EpisodePool | None = None) -> None:
        super().__init__()
        self.scores = scores
        self.split = split
        self.pool = pool

        self.speakers = split.train_speakers if train else split.eval_speakers
        self.impostors = split.train_impostors if train else split.eval_impostors

        self.action_space = spaces.Discrete(3)
        # running mean and last score are cosines in [-1, 1]; the standard
        # deviation of values in that range cannot exceed 1; progress is in (0, 1].
        self.observation_space = spaces.Box(
            low=np.array([-1.0, -1.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            shape=(N_OBS,),
            dtype=np.float32,
        )

        self._np_random_seed = None
        self._cursor = 0
        self._episode_scores = np.zeros(config.MAX_CHUNKS, dtype=np.float32)
        self._is_genuine = False
        self._n_used = 0
        self._pending_cost = 0.0

    # -- episode setup -----------------------------------------------------

    def _draw_episode(self) -> None:
        if self.pool is not None:
            idx = self._cursor % len(self.pool)
            self._cursor += 1
            self._episode_scores = self.pool.chunk_scores[idx]
            self._is_genuine = bool(self.pool.is_genuine[idx])
            return

        speaker = int(self.np_random.choice(self.speakers))
        self._is_genuine = bool(self.np_random.random() < config.GENUINE_EPISODE_PROB)
        if self._is_genuine:
            u = int(self.np_random.integers(config.N_GENUINE_TRIALS))
            self._episode_scores = self.scores["genuine_scores"][speaker, u]
        else:
            u = int(self.np_random.choice(self.impostors))
            self._episode_scores = self.scores["impostor_scores"][speaker, u]

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self._draw_episode()

        # Chunk 1 is revealed automatically: the observation (mean, last, std)
        # is undefined with zero chunks heard. Its cost cannot be returned from
        # reset() -- Gymnasium's reset has no reward -- so it is held here and
        # charged on the first step. Total episode reward therefore still
        # reflects every chunk consumed.
        self._n_used = 1
        self._pending_cost = config.REWARD_PER_CHUNK

        return self._observe(), {}

    # -- observation -------------------------------------------------------

    def _observe(self) -> np.ndarray:
        heard = self._episode_scores[:self._n_used]
        # ddof=0: this is the spread of the scores actually heard, not an
        # estimate of a population, and with one sample it must be 0 not NaN.
        std = float(np.std(heard)) if self._n_used > 1 else 0.0
        return np.array([
            float(np.mean(heard)),
            float(heard[-1]),
            std,
            self._n_used / config.MAX_CHUNKS,
        ], dtype=np.float32)

    # -- stepping ----------------------------------------------------------

    def _decision_reward(self, accepted: bool) -> float:
        if accepted:
            return config.REWARD_CORRECT if self._is_genuine else config.REWARD_FALSE_ACCEPT
        return config.REWARD_FALSE_REJECT if self._is_genuine else config.REWARD_CORRECT

    def step(self, action: int):
        action = int(action)
        reward = self._pending_cost      # chunk 1's cost, on the first step only
        self._pending_cost = 0.0

        terminated = False
        forced = False
        decision: str | None = None

        if action == ACTION_REQUEST:
            if self._n_used < config.MAX_CHUNKS:
                self._n_used += 1
                reward += config.REWARD_PER_CHUNK
            else:
                # No audio left. Fail closed: an unresolved attempt is a reject.
                # Combined with the -2.0 false-reject penalty this makes
                # stalling on a genuine user the most expensive thing the
                # policy can do, which is the behaviour we want.
                forced = True
                terminated = True
                decision = "reject"
                reward += self._decision_reward(accepted=False)
        else:
            terminated = True
            accepted = action == ACTION_ACCEPT
            decision = "accept" if accepted else "reject"
            reward += self._decision_reward(accepted)

        info: dict = {}
        if terminated:
            correct = (decision == "accept") == self._is_genuine
            info = {
                "is_genuine": self._is_genuine,
                "decision": decision,
                "correct": correct,
                "chunks_used": self._n_used,
                "forced": forced,
                "false_accept": decision == "accept" and not self._is_genuine,
                "false_reject": decision == "reject" and self._is_genuine,
            }

        return self._observe(), float(reward), terminated, False, info


# ---------------------------------------------------------------------------

def describe_environment(scores: dict, split: RLSplit) -> None:
    train_pool = make_train_pool(scores, split)
    eval_pool = make_eval_pool(scores, split)

    print("=" * 70)
    print("PHASE 6: VERIFICATION ENVIRONMENT")
    print("=" * 70)

    print("\nRL SPLIT (speaker-disjoint)")
    print("  " + split.summary().replace("\n", "\n  "))
    print(f"  train speaker ids  {[split.speaker_ids[i] for i in split.train_speakers]}")
    print(f"  eval speaker ids   {[split.speaker_ids[i] for i in split.eval_speakers]}")
    print(f"  written            {config.RL_SPLIT_PATH}")

    print("\nEPISODE POOLS")
    print(f"  train  {train_pool.describe()}")
    print(f"  eval   {eval_pool.describe()}")
    print("  the eval pool is enumerated exhaustively, so every policy in")
    print("  Phase 7 is scored on exactly the same trials")

    print("\nOBSERVATION (4 numbers)")
    for k, name in enumerate(["running mean of scores heard",
                              "most recent chunk score",
                              "standard deviation of scores heard",
                              "chunks used / maximum"]):
        print(f"  [{k}] {name}")

    print("\nACTIONS")
    for a, name in ACTION_NAMES.items():
        print(f"  {a} = {name}")

    print("\nREWARD")
    print(f"  correct decision   {config.REWARD_CORRECT:+.2f}")
    print(f"  false accept       {config.REWARD_FALSE_ACCEPT:+.2f}")
    print(f"  false reject       {config.REWARD_FALSE_REJECT:+.2f}   (heavier)")
    print(f"  per chunk          {config.REWARD_PER_CHUNK:+.2f}")
    print(f"  chunk 1 is revealed at reset and charged on the first step")
    print(f"  a request at chunk {config.MAX_CHUNKS} is forced into a reject (fail closed)")

    print("\nREWARD RANGE")
    best = config.REWARD_CORRECT + config.REWARD_PER_CHUNK
    worst = config.REWARD_FALSE_REJECT + config.MAX_CHUNKS * config.REWARD_PER_CHUNK
    print(f"  best possible episode  {best:+.2f}  (correct on 1 chunk)")
    print(f"  worst possible episode {worst:+.2f}  (false reject after {config.MAX_CHUNKS} chunks)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the RL split and describe the env.")
    parser.parse_args(argv)

    config.ensure_dirs()
    config.set_seeds()

    scores = p5_chunks.load_scores()
    split = build_rl_split(scores)
    describe_environment(scores, split)

    print("\n" + "=" * 70)
    print("PHASE 6 COMPLETE  (run python -m src.test_env to validate)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
