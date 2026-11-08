"""Central configuration: every path, seed and constant for the project.

Nothing else in the codebase hardcodes a path or a magic number. If you need to
change where data lives or how long a chunk is, change it here and only here.

WHY THIS FILE IS IMPORTED FIRST
-------------------------------
HuggingFace and PyTorch decide where to cache downloaded model weights by
reading the HF_HOME and TORCH_HOME environment variables *at import time*.
If we set them after importing speechbrain, it is already too late and ~80 MB
of weights land on your C: drive, which is nearly full. So this module sets
them at the top, and every other module imports config before speechbrain.
"""

from __future__ import annotations

import os
import random
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
# Path(__file__) is this file. .resolve() makes it absolute and cleans up any
# ".." segments. .parent is src/, .parent.parent is the project root.
#
# We use pathlib rather than string concatenation throughout, because this
# project was developed under a root path containing both a space AND a dot.
# Building paths with f-strings or os.path.join + manual separators is where
# that bites you. pathlib handles quoting and separators correctly, and a
# folder name like "1. Research" is never parsed as a file extension.

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
PERSONAL_DIR = DATA_DIR / "personal"      # your voice. never leaves this machine.
ENROL_DIR = PERSONAL_DIR / "enrol"        # 20 utterances -> the template
TEST_DIR = PERSONAL_DIR / "test"          # 20 utterances, separate session
VARIED_DIR = PERSONAL_DIR / "varied"      # 10 utterances, harder conditions
LIBRISPEECH_DIR = DATA_DIR / "librispeech"  # impostor pool

MODELS_DIR = ROOT / "models"              # cached weights + trained policies
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"
TENSORBOARD_DIR = RESULTS_DIR / "tensorboard"   # PPO training logs (Phase 7)
MONITOR_DIR = RESULTS_DIR / "monitor"           # per-seed episode logs (Phase 7)
LOGS_DIR = ROOT / "logs"

# Precomputed embeddings live under data/ so the .gitignore data/* rule covers
# them. They are derived from voice and are treated as personal data.
EMBED_DIR = DATA_DIR / "embeddings"

# Keep model downloads off the C: drive. Must happen before speechbrain import.
os.environ.setdefault("HF_HOME", str(MODELS_DIR))
os.environ.setdefault("TORCH_HOME", str(MODELS_DIR))
# Silence a symlink warning: Windows needs Developer Mode or admin rights to
# create symlinks, so we tell HuggingFace to copy files instead.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# --------------------------------------------------------------------------
# Audio
# --------------------------------------------------------------------------
SAMPLE_RATE = 16_000        # Hz. ECAPA was trained at 16 kHz; do not change.
N_CHANNELS = 1              # mono

CHUNK_SECONDS = 1.0         # one decision step = one second of audio
CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_SECONDS)
MAX_CHUNKS = 5              # hard cap on chunks per verification episode
CHUNK_OVERLAP = 0.0         # no overlap, per spec

# Utterances shorter than this cannot supply MAX_CHUNKS full chunks and are
# discarded, so that episode length never varies and cannot leak the label.
MIN_UTTERANCE_SECONDS = CHUNK_SECONDS * MAX_CHUNKS

# --------------------------------------------------------------------------
# Encoder (frozen, never fine-tuned)
# --------------------------------------------------------------------------
ENCODER_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
ENCODER_SAVEDIR = MODELS_DIR / "spkrec-ecapa-voxceleb"
EMBEDDING_DIM = 192         # ECAPA-TDNN output dimension

# --------------------------------------------------------------------------
# Data collection targets (Phase 2) -- DEPRECATED
# --------------------------------------------------------------------------
# The original design enrolled ONE speaker from personal recordings. That was
# dropped: enrolment now comes from LibriSpeech (see "Speaker splits" below),
# which removes the recording-condition confound between personal audio and
# LibriSpeech impostors, and lets us report a DISTRIBUTION of EER across many
# enrolled speakers instead of a single number from a single voice.
#
# These constants and src/p2_record.py are kept, unused, in case personal
# recordings are revisited later.
N_ENROL = 20
N_TEST = 20
N_VARIED = 10
UTTERANCE_SECONDS = 5.0

# --------------------------------------------------------------------------
# Speaker splits (Phase 4, part A)
# --------------------------------------------------------------------------
# ENROLLED and IMPOSTOR speakers must be disjoint: a speaker used to build a
# template must never also appear as an impostor, or the false accept rate is
# measured partly against the enrolled speaker themself.
ENROLLED_SUBSET = "dev-clean"              # 40 speakers, 20 M / 20 F
IMPOSTOR_TOPUP_SUBSET = "train-clean-100"  # 251 speakers, verified 0 overlap

N_ENROLLED_SPEAKERS = 30          # sex-balanced: 15 M / 15 F
N_TEMPLATE_UTTERANCES = 10        # averaged into the enrolment template
N_GENUINE_TRIALS = 20             # held out; never contribute to the template

# Fixed counts rather than "use everything available" so that every enrolled
# speaker carries equal weight in the pooled distribution. Every dev-clean
# speaker has at least 30 utterances of >= 5 s, so all 30 can supply 10 + 20.

SPLITS_PATH = DATA_DIR / "splits.json"

# --------------------------------------------------------------------------
# Impostor pool (Phase 3)
# --------------------------------------------------------------------------
N_IMPOSTOR_SPEAKERS = 50
N_UTTERANCES_PER_IMPOSTOR = 20
# The leftover ENROLLED_SUBSET speakers are always included, then the pool is
# topped up from IMPOSTOR_TOPUP_SUBSET. Without the top-up the pool would be
# only 10 speakers x 20 = 200 trials, putting the FAR resolution floor at 0.5%
# and making every row of the FRR-at-fixed-FAR table unmeasurable.

# --------------------------------------------------------------------------
# Evaluation (Phase 4, part B)
# --------------------------------------------------------------------------
# The operating points that answer Farhad's "near-zero false negative" question.
TARGET_FARS = (0.01, 0.001, 0.0001)   # 1%, 0.1%, 0.01%

# Trials are evaluated at each of these durations, using the SAME files, so the
# comparison is paired and any difference is attributable to duration alone.
# The gap between them is the motivation for the RL layer, so it is measured
# rather than assumed.
EVAL_DURATIONS = (5.0, 1.0)

# The template is always built from 5 s audio. Enrolment on a wearable happens
# once, under good conditions; it is VERIFICATION that has to be short. This
# also matches Phase 6, where 1 s chunks are scored against a fixed template.
TEMPLATE_DURATION = 5.0

# --------------------------------------------------------------------------
# RL environment (Phase 6) -- reward structure
# --------------------------------------------------------------------------
# A "false accept" is letting an impostor in. A "false reject" is locking the
# genuine user out. The false reject penalty is heavier (not additive with the
# generic wrong-answer penalty -- it replaces it) because a wearable that keeps
# locking you out is unusable.
REWARD_CORRECT = 1.0
REWARD_FALSE_ACCEPT = -1.0
REWARD_FALSE_REJECT = -2.0
REWARD_PER_CHUNK = -0.05    # energy cost. this is what gives RL a reason to exist.

GENUINE_EPISODE_PROB = 0.5  # roughly half genuine, half impostor

# --------------------------------------------------------------------------
# Training (Phase 7)
# --------------------------------------------------------------------------
# Reference values only: src/p7_train.py sets what training actually uses
# (TOTAL_TIMESTEPS, PPO_SEEDS, Stable-Baselines3 MlpPolicy defaults). These
# match it, and nothing imports them. They read 100_000 and (0, 1, 2), an
# earlier plan, until 8 November 2026; no result depended on them.
PPO_TIMESTEPS = 200_000
PPO_NET_ARCH = [64, 64]     # two hidden layers of 64 units (the SB3 default)
RL_SEEDS = (11, 22, 33)     # three independent runs, per the brief

# --------------------------------------------------------------------------
# RL train / evaluation split (Phase 6)
# --------------------------------------------------------------------------
# Split by SPEAKER, not by utterance. Phase 4 found per-speaker EER at 1 s
# ranging from 0% to 15%, so speakers differ a lot in how separable they are.
# A policy tuned on one set of speakers might simply not suit a speaker whose
# genuine scores sit lower. Holding out whole speakers tests that directly:
# does the learned decision rule transfer to a user it has never seen?
N_RL_TRAIN_SPEAKERS = 20            # of the 30 enrolled; the other 10 are held out
RL_TRAIN_IMPOSTOR_FRACTION = 0.7    # of the 50 impostor speakers

RL_SPLIT_PATH = DATA_DIR / "rl_split.json"
# SEED_RL_SPLIT is defined with the other seeds, below.

# Phase 7 compares four policies, not three. Phase 5 found the EER curve
# flattens at 3 chunks (pooled EER 4.17 / 1.70 / 1.00 / 1.00 / 1.02 for k=1..5),
# so "always use k=3" already matches the all-chunks accuracy at 60% of the
# cost with no learning at all. Comparing the policy only against k=1 and k=5
# would credit it with beating a straw man. BEST_FIXED_K is chosen empirically
# on the TRAINING episodes only, never on the held-out set.
COMPARE_FIXED_KS = (1, None, MAX_CHUNKS)   # None = best fixed k, chosen on train

# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
SEED = 1337

# Separate seeds per selection stage. If every stage drew from one shared RNG,
# changing N_TEMPLATE_UTTERANCES would silently reshuffle which SPEAKERS were
# selected too, because the draws would shift position in the stream. Distinct
# seeds keep each decision independent of the others.
SEED_SPEAKER_SELECT = SEED
SEED_UTTERANCE_SPLIT = SEED + 1
SEED_IMPOSTOR_SELECT = SEED + 2
SEED_RL_SPLIT = SEED + 3        # train/eval speaker split for Phases 6-7

# Fraction of genuine utterances held out from PPO training entirely.
# See the limitation note in README: with only ~30 genuine utterances this
# held-out set is small, and the comparison numbers should be read with that
# in mind.
HELDOUT_FRACTION = 0.35


def set_seeds(seed: int = SEED) -> None:
    """Pin every random number generator we use, so runs are reproducible.

    There are three separate sources of randomness in this project and they do
    not share state, so all three need setting:
      - python's `random`  (used when we shuffle file lists)
      - numpy's global RNG (used in evaluation sampling)
      - torch's RNG        (used in policy weight initialisation)
    """
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Make CPU matrix ops deterministic rather than letting threads race.
    torch.use_deterministic_algorithms(True, warn_only=True)


def ensure_dirs() -> None:
    """Create every output directory. Safe to call repeatedly."""
    for d in (
        DATA_DIR, PERSONAL_DIR, ENROL_DIR, TEST_DIR, VARIED_DIR,
        LIBRISPEECH_DIR, EMBED_DIR, MODELS_DIR, RESULTS_DIR,
        FIGURES_DIR, TABLES_DIR, TENSORBOARD_DIR, MONITOR_DIR, LOGS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def describe() -> str:
    """Human-readable summary, printed by the smoke test."""
    return "\n".join([
        f"project root   {ROOT}",
        f"HF_HOME        {os.environ.get('HF_HOME')}",
        f"TORCH_HOME     {os.environ.get('TORCH_HOME')}",
        f"sample rate    {SAMPLE_RATE} Hz, {N_CHANNELS} channel",
        f"chunking       {CHUNK_SECONDS}s x max {MAX_CHUNKS} (overlap {CHUNK_OVERLAP})",
        f"encoder        {ENCODER_SOURCE} (frozen)",
        f"seed           {SEED}",
    ])
