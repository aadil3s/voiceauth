"""Phase 9, M2: a truncated SPRT baseline on LibriSpeech.

    python -m src.p9_sprt

WHAT SPRT IS
------------
Wald's Sequential Probability Ratio Test is the classical answer to "keep
listening until you are sure enough". After each chunk it asks how much more
likely the score is under "this is the target speaker" than under "this is an
impostor", and adds that evidence up:

    L_k = sum over chunks i <= k of  log( p1(s_i) / p0(s_i) )

p1 and p0 are the probability densities of a chunk score for target and for
impostor trials, fitted from training data. L_k > 0 means the evidence so far
favours the target. Wald set two thresholds from the error rates you are
willing to accept:

    A = ln((1 - beta) / alpha)    accept once L_k >= A
    B = ln(beta / (1 - alpha))    reject once L_k <= B
                                  otherwise listen to another chunk

alpha is the intended false accept rate and beta the intended false reject
rate. Under Wald's assumptions -- independent scores, exactly known densities,
no limit on length -- the test meets them while using, on average, as little
audio as any test can. That optimality is why it is the natural baseline for
"why use RL?".

HOW IT IS SET UP HERE (PRD section 5)
-------------------------------------
* Scores. The same per-chunk cosine scores PPO and the hand-tuned rules see:
  each one-second chunk is embedded on its own and scored against the
  template, so the classic per-chunk SPRT applies directly.
* Densities. Gaussians, one per class. Fitted per chunk index or pooled across
  chunk indices, whichever BIC prefers on the training split (it is reported).
* Truncation. The environment allows at most 5 chunks. If no threshold has
  been crossed by then, the test decides by the sign of L_5 (accept if
  L_5 >= 0). `TRUNCATION` documents the alternative.
* Fair tuning. alpha and beta are chosen exactly as the hand-tuned rule's
  thresholds were: on the training split only (20 enrolled speakers, 700
  impostor utterances), by maximising policies._balanced_reward, over a grid of
  26 values per parameter (policies.HYSTERESIS_N_GRID). The held-out speakers
  are never used for fitting or choosing, and that is asserted.
* Evaluation. Through the same harness as every other policy
  (policies.run_episodes), on the same 3,200 held-out trials.

KNOWN LIMITATION
----------------
SPRT assumes the chunk scores of one trial are independent. They are not:
chunks of the same utterance share a speaker, a recording and a session, and
their scores are correlated (measured below, about 0.4). Treating correlated
evidence as independent overcounts it, so SPRT becomes overconfident and
decides earlier than its nominal alpha and beta justify. The gap between
nominal and measured error rates in the results is largely this.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from . import config, p5_chunks, p6_env, p9_common, p9_metrics as m, policies
from .p6_env import ACTION_ACCEPT, ACTION_REJECT, ACTION_REQUEST

TRUNCATION = "sign"     # "sign": accept iff L_5 >= 0 (PRD 5.1). "reject": fail closed.
GRID_N = policies.HYSTERESIS_N_GRID
GRID = np.logspace(-8, np.log10(0.5), GRID_N)   # nominal alpha and beta values

OPERATING_POINT_CSV = p9_common.TABLES_DIR / "p9_sprt_operating_point.csv"


# ---------------------------------------------------------------------------
# densities
# ---------------------------------------------------------------------------

@dataclass
class GaussianModel:
    """Class-conditional Gaussians for chunk scores.

    mu and sd have shape (2, K): row 0 impostor, row 1 target, one column per
    chunk index (K = 5), or K = 1 for a model pooled over chunk indices.
    """

    mu: np.ndarray
    sd: np.ndarray
    per_index: bool

    def column(self, k: int) -> int:
        """Column for 0-based chunk index k."""
        return k if self.per_index else 0

    def llr(self, scores: np.ndarray) -> np.ndarray:
        """Per-chunk log-likelihood ratio log p1(s)/p0(s). Same shape as scores."""
        scores = np.asarray(scores, dtype=np.float64)
        out = np.empty_like(scores)
        for k in range(scores.shape[-1]):
            c = self.column(k)
            s = scores[..., k]
            out[..., k] = (stats.norm.logpdf(s, self.mu[1, c], self.sd[1, c])
                           - stats.norm.logpdf(s, self.mu[0, c], self.sd[0, c]))
        return out

    def llr_one(self, score: float, k: int) -> float:
        c = self.column(k)
        return float(stats.norm.logpdf(score, self.mu[1, c], self.sd[1, c])
                     - stats.norm.logpdf(score, self.mu[0, c], self.sd[0, c]))

    def n_params(self) -> int:
        return int(self.mu.size + self.sd.size)

    def log_likelihood(self, target: np.ndarray, impostor: np.ndarray) -> float:
        total = 0.0
        for k in range(target.shape[1]):
            c = self.column(k)
            total += stats.norm.logpdf(target[:, k], self.mu[1, c], self.sd[1, c]).sum()
            total += stats.norm.logpdf(impostor[:, k], self.mu[0, c], self.sd[0, c]).sum()
        return float(total)

    def low_side_reversal(self) -> list[float]:
        """Scores below which the quadratic LLR turns back in favour of the target.

        With unequal variances the Gaussian LLR is a parabola in the score, so
        far enough out on the side of the narrower density it changes sign
        again. Any real score in that region would be scored backwards. Returned
        per column so it can be checked against the data.
        """
        out = []
        for c in range(self.mu.shape[1]):
            m1, s1, m0, s0 = self.mu[1, c], self.sd[1, c], self.mu[0, c], self.sd[0, c]
            a = 0.5 / s0 ** 2 - 0.5 / s1 ** 2
            b = m1 / s1 ** 2 - m0 / s0 ** 2
            cc = 0.5 * m0 ** 2 / s0 ** 2 - 0.5 * m1 ** 2 / s1 ** 2 - np.log(s1 / s0)
            roots = np.sort(np.roots([a, b, cc]).real) if abs(a) > 1e-12 else np.array([-cc / b])
            out.append(float(roots[0]) if len(roots) == 2 else float("-inf"))
        return out


def fit_gaussians(target: np.ndarray, impostor: np.ndarray, per_index: bool) -> GaussianModel:
    """Maximum-likelihood Gaussians (mean, and standard deviation with ddof=0)."""
    if per_index:
        mu = np.stack([impostor.mean(axis=0), target.mean(axis=0)])
        sd = np.stack([impostor.std(axis=0), target.std(axis=0)])
    else:
        mu = np.array([[impostor.mean()], [target.mean()]])
        sd = np.array([[impostor.std()], [target.std()]])
    return GaussianModel(mu, sd, per_index)


def bic(model: GaussianModel, target: np.ndarray, impostor: np.ndarray) -> float:
    n = target.size + impostor.size
    return -2.0 * model.log_likelihood(target, impostor) + model.n_params() * np.log(n)


# ---------------------------------------------------------------------------
# training data, with the leakage guard
# ---------------------------------------------------------------------------

def training_scores(scores: dict, split: p6_env.RLSplit) -> dict:
    """Chunk scores of the training split only, with the identities behind them.

    Built from the split's own training lists, then checked three ways: no
    enrolled speaker and no impostor speaker from the held-out side appears,
    and the result is exactly the training pool the hand-tuned rule was tuned
    on. A density fitted on anything else would leak test information into the
    baseline and make the comparison unfair in SPRT's favour.
    """
    train_spk = np.asarray(split.train_speakers)
    eval_spk = np.asarray(split.eval_speakers)
    train_imp = np.asarray(split.train_impostors)
    eval_imp = np.asarray(split.eval_impostors)
    per = config.N_UTTERANCES_PER_IMPOSTOR

    target = np.concatenate([scores["genuine_scores"][s] for s in train_spk])
    impostor = np.concatenate([scores["impostor_scores"][s][train_imp] for s in train_spk])

    enrolled_ids = {scores["speakers"][s] for s in train_spk}
    held_out_ids = {scores["speakers"][s] for s in eval_spk}
    imp_spk_train = set((train_imp // per).tolist())
    imp_spk_eval = set((eval_imp // per).tolist())
    assert not enrolled_ids & held_out_ids, "held-out enrolled speaker in the SPRT fit"
    assert not imp_spk_train & imp_spk_eval, "held-out impostor speaker in the SPRT fit"
    assert not set(train_imp.tolist()) & set(eval_imp.tolist()), "held-out impostor utterance in the fit"

    pool = p6_env.make_train_pool(scores, split)
    assert np.array_equal(np.sort(target.ravel()), np.sort(pool.chunk_scores[pool.is_genuine].ravel()))
    assert np.array_equal(np.sort(impostor.ravel()), np.sort(pool.chunk_scores[~pool.is_genuine].ravel()))

    return {"target": target, "impostor": impostor,
            "enrolled_speaker_ids": sorted(enrolled_ids, key=int),
            "impostor_speaker_slots": sorted(imp_spk_train)}


def assert_no_held_out(speaker_ids, split: p6_env.RLSplit, scores: dict) -> None:
    """Raise if any held-out enrolled speaker id is among `speaker_ids`."""
    held_out = {scores["speakers"][s] for s in split.eval_speakers}
    leaked = held_out & set(speaker_ids)
    if leaked:
        raise AssertionError(f"held-out speakers used in SPRT fitting: {sorted(leaked)}")


# ---------------------------------------------------------------------------
# the test itself
# ---------------------------------------------------------------------------

def wald_thresholds(alpha: float, beta: float) -> tuple[float, float]:
    """(A, B) = (ln((1 - beta) / alpha), ln(beta / (1 - alpha)))."""
    if not (0 < alpha < 1 and 0 < beta < 1 and alpha + beta <= 1):
        raise ValueError("need 0 < alpha, beta < 1 and alpha + beta <= 1")
    return float(np.log((1 - beta) / alpha)), float(np.log(beta / (1 - alpha)))


def simulate(llr: np.ndarray, upper: float, lower: float,
             truncation: str = TRUNCATION) -> tuple[np.ndarray, np.ndarray]:
    """Run the truncated SPRT on per-chunk LLRs. Returns (accepted, chunks_used).

    Vectorised over trials. Used for tuning; evaluation goes through the shared
    harness, and a test checks the two agree exactly.
    """
    cum = np.cumsum(llr, axis=1)
    n, k_max = cum.shape
    accepted = np.zeros(n, dtype=bool)
    chunks = np.full(n, k_max, dtype=np.int64)
    decided = np.zeros(n, dtype=bool)
    for k in range(k_max):
        live = ~decided
        if k < k_max - 1:
            acc = live & (cum[:, k] >= upper)
            rej = live & ~acc & (cum[:, k] <= lower)
            accepted[acc] = True
            chunks[acc | rej] = k + 1
            decided |= acc | rej
        else:
            if truncation == "sign":
                accepted[live] = cum[live, k] >= 0
            elif truncation == "reject":
                accepted[live] = cum[live, k] >= upper
            else:
                raise ValueError(f"unknown truncation rule {truncation!r}")
            chunks[live] = k_max
    return accepted, chunks


class SPRTPolicy(policies.Policy):
    """The truncated SPRT as a policy, so it runs through the same harness.

    It reads the most recent chunk score (observation [1]) and the chunk count
    (observation [3]) and keeps the running log-likelihood ratio itself between
    steps. reset() clears it at the start of each episode, which
    policies.run_episodes calls.
    """

    def __init__(self, model: GaussianModel, alpha: float, beta: float,
                 truncation: str = TRUNCATION, label: str | None = None) -> None:
        self.model = model
        self.alpha, self.beta = alpha, beta
        self.upper, self.lower = wald_thresholds(alpha, beta)
        self.truncation = truncation
        self.label = label or "SPRT"
        self.total = 0.0

    @property
    def name(self) -> str:
        return self.label

    def reset(self) -> None:
        self.total = 0.0

    def act(self, obs: np.ndarray) -> int:
        k = int(round(float(obs[3]) * config.MAX_CHUNKS))
        self.total += self.model.llr_one(float(obs[1]), k - 1)
        if k >= config.MAX_CHUNKS:
            if self.truncation == "sign":
                return ACTION_ACCEPT if self.total >= 0 else ACTION_REJECT
            return ACTION_ACCEPT if self.total >= self.upper else ACTION_REJECT
        if self.total >= self.upper:
            return ACTION_ACCEPT
        if self.total <= self.lower:
            return ACTION_REJECT
        return ACTION_REQUEST


def tune(train_pool: p6_env.EpisodePool, model: GaussianModel,
         truncation: str = TRUNCATION) -> tuple[dict, pd.DataFrame]:
    """Grid search alpha, beta on the training pool by policies._balanced_reward."""
    llr = model.llr(train_pool.chunk_scores)
    rows, best = [], None
    for a in GRID:
        for b in GRID:
            if a + b > 1:
                continue
            upper, lower = wald_thresholds(a, b)
            acc, ch = simulate(llr, upper, lower, truncation)
            reward = policies._balanced_reward(train_pool, acc, ch)
            rows.append({"alpha": a, "beta": b, "upper_A": upper, "lower_B": lower,
                         "train_reward": reward, "train_mean_chunks": float(ch.mean())})
            if best is None or reward > best["train_reward"]:
                best = rows[-1]
    return best, pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------

def shift_table(target: np.ndarray, impostor: np.ndarray) -> pd.DataFrame:
    rows = []
    for k in range(target.shape[1]):
        rows.append({"chunk": k + 1, "target_mean": target[:, k].mean(),
                     "target_sd": target[:, k].std(), "impostor_mean": impostor[:, k].mean(),
                     "impostor_sd": impostor[:, k].std()})
    rows.append({"chunk": "pooled", "target_mean": target.mean(), "target_sd": target.std(),
                 "impostor_mean": impostor.mean(), "impostor_sd": impostor.std()})
    return pd.DataFrame(rows)


def histogram_figure(target, impostor, primary: GaussianModel,
                     secondary: GaussianModel) -> tuple:
    """Training-split chunk scores per chunk index, with both fitted models.

    Solid and dashed lines: the model BIC chose. Dotted: the alternative. Where
    the two sets of lines differ is where modelling the chunk index matters.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pooled = primary if not primary.per_index else secondary
    per_idx = primary if primary.per_index else secondary
    k_max = target.shape[1]
    fig, axes = plt.subplots(1, k_max, figsize=(13, 3.4), sharey=True, facecolor="white")
    bins = np.linspace(-0.35, 0.95, 53)
    xs = np.linspace(-0.35, 0.95, 400)
    handles = None
    for k, ax in enumerate(axes):
        h1 = ax.hist(impostor[:, k], bins=bins, density=True, color="#c9c8c2", edgecolor="white",
                     linewidth=0.3, label="impostor scores")[2][0]
        h2 = ax.hist(target[:, k], bins=bins, density=True, histtype="step", color="#0b0b0b",
                     linewidth=1.0, hatch="////", label="target scores")[2][0]
        l1, = ax.plot(xs, stats.norm.pdf(xs, pooled.mu[0, 0], pooled.sd[0, 0]), color="#52514e",
                      linestyle="--", linewidth=1.4, label="impostor Gaussian, pooled")
        l2, = ax.plot(xs, stats.norm.pdf(xs, pooled.mu[1, 0], pooled.sd[1, 0]), color="#0b0b0b",
                      linestyle="-", linewidth=1.4, label="target Gaussian, pooled")
        l3, = ax.plot(xs, stats.norm.pdf(xs, per_idx.mu[1, k], per_idx.sd[1, k]), color="#2a78d6",
                      linestyle=":", linewidth=1.8, label="target Gaussian, this chunk only")
        ax.text(0.03, 0.97, "\n".join([
                    f"chunk {k + 1}",
                    f"target {per_idx.mu[1, k]:.3f} ± {per_idx.sd[1, k]:.3f}",
                    f"impostor {per_idx.mu[0, k]:.3f} ± {per_idx.sd[0, k]:.3f}"]),
                transform=ax.transAxes, va="top", fontsize=7.5)
        ax.set_xlabel("Cosine score")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        handles = [h1, h2, l1, l2, l3]
    axes[0].set_ylabel("Density")
    fig.legend(handles, [h.get_label() for h in handles], loc="lower center", ncol=5,
               fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    paths = p9_common.save_figure(fig, "p9_sprt_score_histograms")
    plt.close(fig)
    return paths


def operating_rows(name: str, d: dict, extra: dict | None = None) -> dict:
    row = {"system": name, "balanced_accuracy_pct": 100 * d["balanced_accuracy"],
           "far_pct": 100 * d["far"]["rate"], "fa_errors": d["far"]["errors"],
           "n_impostor": d["n_impostor"], "far_reliable": d["far"]["reliable"],
           "frr_pct": 100 * d["frr"]["rate"], "fr_errors": d["frr"]["errors"],
           "n_target": d["n_target"], "frr_reliable": d["frr"]["reliable"],
           "mean_chunks": d["mean_chunks"], "mean_seconds": d["mean_seconds"]}
    for k, n in d["stopping_chunks"].items():
        row[f"stopped_at_{k}"] = n
    row.update(extra or {})
    return row


def paired_bootstrap(a: dict, b: dict, labels: np.ndarray, clusters: np.ndarray,
                     n_resamples: int, seed: int) -> dict:
    """95% interval for (a - b) in balanced accuracy and in mean audio.

    a and b are per-episode results of two systems on the SAME trials. Each
    resample draws the 10 held-out enrolled speakers with replacement and
    recomputes both systems on exactly the same resampled trials, so the
    interval reflects how much the difference depends on which speakers
    happened to be in the test set. If it excludes 0, the difference is not an
    accident of those speakers.
    """
    ids = np.unique(clusters)
    members = [np.flatnonzero(clusters == c) for c in ids]
    rng = np.random.default_rng(seed)

    def bal_acc(acc, lab):
        t = lab == 1
        return ((acc[t]).mean() + (~acc[~t]).mean()) / 2

    d_acc, d_audio = [], []
    while len(d_acc) < n_resamples:
        idx = np.concatenate([members[j] for j in rng.integers(len(ids), size=len(ids))])
        lab = labels[idx]
        if lab.min() == lab.max():
            continue
        d_acc.append(bal_acc(a["accepted"][idx], lab) - bal_acc(b["accepted"][idx], lab))
        d_audio.append(a["chunks"][idx].mean() - b["chunks"][idx].mean())
    point_acc = bal_acc(a["accepted"], labels) - bal_acc(b["accepted"], labels)
    point_audio = a["chunks"].mean() - b["chunks"].mean()
    return {"d_balanced_accuracy_pp": 100 * point_acc,
            "d_balanced_accuracy_ci_pp": [100 * float(np.percentile(d_acc, 2.5)),
                                          100 * float(np.percentile(d_acc, 97.5))],
            "d_audio_s": float(point_audio * config.CHUNK_SECONDS),
            "d_audio_ci_s": [float(np.percentile(d_audio, 2.5)) * config.CHUNK_SECONDS,
                             float(np.percentile(d_audio, 97.5)) * config.CHUNK_SECONDS],
            "n_resamples": n_resamples, "n_clusters": int(len(ids)), "seed": seed}


def sweep(policy_factory, grid_rows, scores, split, eval_pool) -> pd.DataFrame:
    """Held-out operating point for every grid configuration (for the curve only)."""
    out = []
    for r in grid_rows:
        policy = policy_factory(r)
        ep = policies.run_episodes(policy, scores, split, eval_pool)
        d = m.decision_metrics(ep["accepted"], ep["genuine"].astype(int), ep["chunks"],
                               config.CHUNK_SECONDS, config.MAX_CHUNKS)
        out.append({**r, "heldout_far": d["far"]["rate"], "heldout_frr": d["frr"]["rate"],
                    "heldout_balanced_error": 1 - d["balanced_accuracy"],
                    "heldout_mean_seconds": d["mean_seconds"]})
    return pd.DataFrame(out)


def pareto(frame: pd.DataFrame, x: str, y: str) -> pd.DataFrame:
    """Lower envelope: points no other point beats on both audio and error."""
    f = frame.sort_values([x, y]).reset_index(drop=True)
    keep, best = [], np.inf
    for _, r in f.iterrows():
        if r[y] < best - 1e-12:
            keep.append(r)
            best = r[y]
    return pd.DataFrame(keep)


def tradeoff_figure(sprt_sweep, hyst_sweep, points: dict,
                    name: str = "p9_tradeoff_librispeech", ylim: float = 6,
                    tuned_on: str = "training split") -> tuple:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.0, 4.8), facecolor="white")
    for frame, label, colour, style, marker in (
            (sprt_sweep, "SPRT, all (alpha, beta) on the grid", "#2a78d6", "-", "."),
            (hyst_sweep, "hand-tuned rule, all (lo, hi) on the grid", "#eb6834", "--", ".")):
        ax.scatter(frame.heldout_mean_seconds, 100 * frame.heldout_balanced_error, s=4,
                   color=colour, alpha=0.18, linewidths=0)
        env = pareto(frame, "heldout_mean_seconds", "heldout_balanced_error")
        ax.plot(env.heldout_mean_seconds, 100 * env.heldout_balanced_error, color=colour,
                linestyle=style, linewidth=1.5, label=f"{label}: best achievable")

    fixed = points["fixed"]
    ax.plot([p[0] for p in fixed], [p[1] for p in fixed], color="#52514e", linestyle=":",
            marker="s", markersize=5, markerfacecolor="white", linewidth=1.2,
            label="fixed number of chunks (1-5)")
    for seed_name, (x, y), marker, size in (
            ("PPO seed 11", points["ppo"][0], "o", 7), ("PPO seed 22", points["ppo"][1], "o", 7),
            ("PPO seed 33", points["ppo"][2], "o", 7)):
        ax.plot(x, y, marker=marker, markersize=size, linestyle="none", markerfacecolor="white",
                markeredgecolor="#0b0b0b", markeredgewidth=1.2,
                label="PPO, each seed" if seed_name.endswith("11") else None)
    for label, (x, y), marker, size, filled in (
            ("PPO, mean of 3 seeds", points["ppo_mean"], "*", 14, True),
            (f"hand-tuned rule (tuned on {tuned_on})", points["hyst"], "D", 8, False),
            (f"per-chunk rule (tuned on {tuned_on})", points["perk"], "P", 9, False),
            (f"SPRT (tuned on {tuned_on})", points["sprt"], "X", 9, True)):
        ax.plot(x, y, marker=marker, markersize=size, linestyle="none",
                markerfacecolor="#0b0b0b" if filled else "white", markeredgecolor="#0b0b0b",
                markeredgewidth=1.3, label=label)
    ax.set_xlabel("Mean audio used per trial (s)")
    ax.set_ylabel("Balanced error rate, (FAR + FRR) / 2 (%)")
    ax.set_xlim(0.9, 5.1)
    ax.set_ylim(0, ylim)
    ax.grid(True, color="#d8d7d2", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    fig.tight_layout()
    paths = p9_common.save_figure(fig, name)
    plt.close(fig)
    return paths


# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 9 M2: truncated SPRT baseline.")
    parser.add_argument("--no-sweep", action="store_true",
                        help="skip the held-out sweeps (the curve), about 4 minutes")
    args = parser.parse_args(argv)

    config.set_seeds()
    p9_common.ensure_dirs()
    p9_common.check_caches_on_f()
    p9_common.write_environment("environment_m2.json")

    print("=" * 76)
    print("PHASE 9, M2: TRUNCATED SPRT ON LIBRISPEECH")
    print("=" * 76)
    scores = p5_chunks.load_scores()
    split = p6_env.build_rl_split(scores, save=False)
    train_pool = p6_env.make_train_pool(scores, split)
    eval_pool = p6_env.make_eval_pool(scores, split)

    # -- 1. the data the densities are fitted on ----------------------------
    data = training_scores(scores, split)
    assert_no_held_out(data["enrolled_speaker_ids"], split, scores)
    target, impostor = data["target"], data["impostor"]
    print(f"\n[1] training split only: {target.shape[0]} target and {impostor.shape[0]} "
          f"impostor trials, {target.size + impostor.size:,} chunk scores")
    print(f"    enrolled speakers {data['enrolled_speaker_ids']}")
    print("    held-out speakers and impostor utterances: excluded (asserted)")

    shifts = shift_table(target, impostor)
    print("\n    score by chunk index (training split)")
    print(shifts.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    anova_t = stats.f_oneway(*[target[:, k] for k in range(target.shape[1])]).pvalue
    anova_i = stats.f_oneway(*[impostor[:, k] for k in range(impostor.shape[1])]).pvalue
    corr_t = (np.corrcoef(target.T).sum() - target.shape[1]) / (target.shape[1] ** 2 - target.shape[1])
    corr_i = (np.corrcoef(impostor.T).sum() - impostor.shape[1]) / (impostor.shape[1] ** 2 - impostor.shape[1])
    shape = {"target_skew": float(stats.skew(target.ravel())),
             "target_excess_kurtosis": float(stats.kurtosis(target.ravel())),
             "impostor_skew": float(stats.skew(impostor.ravel())),
             "impostor_excess_kurtosis": float(stats.kurtosis(impostor.ravel()))}
    print(f"    shift across chunk index: ANOVA p = {anova_t:.1e} (target), {anova_i:.1e} (impostor)")
    print(f"    within-trial correlation of chunk scores: {corr_t:.3f} (target), {corr_i:.3f} (impostor)")
    print(f"    shape: {', '.join(f'{k} {v:+.3f}' for k, v in shape.items())}")

    # -- 2. densities -------------------------------------------------------
    pooled = fit_gaussians(target, impostor, per_index=False)
    per_index = fit_gaussians(target, impostor, per_index=True)
    bics = {"pooled": bic(pooled, target, impostor), "per_index": bic(per_index, target, impostor)}
    primary = per_index if bics["per_index"] < bics["pooled"] else pooled
    secondary = pooled if primary is per_index else per_index
    print(f"\n[2] Gaussian densities: BIC pooled {bics['pooled']:.1f}, per chunk index "
          f"{bics['per_index']:.1f} -> primary model is "
          f"{'per chunk index' if primary.per_index else 'pooled'}")
    rev = primary.low_side_reversal()
    lowest = float(min(train_pool.chunk_scores.min(), eval_pool.chunk_scores.min()))
    print(f"    quadratic-LLR reversal below scores {np.round(rev, 3).tolist()}; "
          f"lowest score anywhere {lowest:.3f} -> {'no score affected' if lowest > max(rev) else 'SOME SCORES AFFECTED'}")
    hist_paths = histogram_figure(target, impostor, primary, secondary)

    # -- 3. tuning on the training split ------------------------------------
    print(f"\n[3] tuning alpha, beta on the training split: {GRID_N} x {GRID_N} grid, "
          f"criterion policies._balanced_reward (as for the hand-tuned rule)")
    results = {}
    for label, model in (("primary", primary), ("secondary", secondary)):
        best, grid_frame = tune(train_pool, model)
        policy = SPRTPolicy(model, best["alpha"], best["beta"],
                            label=f"SPRT ({'per chunk index' if model.per_index else 'pooled'})")
        ep = policies.run_episodes(policy, scores, split, eval_pool)
        acc_v, ch_v = simulate(model.llr(eval_pool.chunk_scores), policy.upper, policy.lower)
        assert np.array_equal(acc_v, ep["accepted"]) and np.array_equal(ch_v, ep["chunks"]), \
            "vectorised SPRT and harness disagree"
        d = m.decision_metrics(ep["accepted"], ep["genuine"].astype(int), ep["chunks"],
                               config.CHUNK_SECONDS, config.MAX_CHUNKS)
        acc_t, ch_t = simulate(model.llr(train_pool.chunk_scores), policy.upper, policy.lower)
        dt = m.decision_metrics(acc_t, train_pool.is_genuine.astype(int), ch_t)
        outcome = policies.evaluate(policy, scores, split, eval_pool)
        d["mean_reward_balanced"] = outcome.mean_reward_balanced
        results[label] = {"model": model, "best": best, "grid": grid_frame, "policy": policy,
                          "heldout": d, "train": dt}
        print(f"    {policy.name:<26} alpha {best['alpha']:.3g}, beta {best['beta']:.3g} "
              f"(A {best['upper_A']:+.2f}, B {best['lower_B']:+.2f}), train reward "
              f"{best['train_reward']:+.4f}")

    # -- 4. held-out results --------------------------------------------------
    p = results["primary"]
    d = p["heldout"]
    print(f"\n[4] held-out result, {p['policy'].name}")
    print(f"    balanced accuracy {100 * d['balanced_accuracy']:.2f}%   FAR {100 * d['far']['rate']:.2f}% "
          f"({d['far']['errors']}/{d['n_impostor']})   FRR {100 * d['frr']['rate']:.2f}% "
          f"({d['frr']['errors']}/{d['n_target']})   mean audio {d['mean_seconds']:.3f} s   "
          f"held-out reward {d['mean_reward_balanced']:+.3f}")
    print(f"    stopped at chunk 1/2/3/4/5: {'/'.join(str(v) for v in d['stopping_chunks'].values())}")

    nominal = []
    for label in ("primary", "secondary"):
        r = results[label]
        nominal.append({
            "system": r["policy"].name, "role": label,
            "nominal_alpha_far": r["best"]["alpha"], "nominal_beta_frr": r["best"]["beta"],
            "upper_A": r["best"]["upper_A"], "lower_B": r["best"]["lower_B"],
            "train_measured_far": r["train"]["far"]["rate"], "train_fa_errors": r["train"]["far"]["errors"],
            "train_measured_frr": r["train"]["frr"]["rate"], "train_fr_errors": r["train"]["frr"]["errors"],
            "heldout_measured_far": r["heldout"]["far"]["rate"],
            "heldout_fa_errors": r["heldout"]["far"]["errors"],
            "heldout_measured_frr": r["heldout"]["frr"]["rate"],
            "heldout_fr_errors": r["heldout"]["frr"]["errors"],
            "truncation": TRUNCATION})
    nominal_df = pd.DataFrame(nominal)
    p9_common.write_table(nominal_df, "p9_sprt_nominal_vs_measured",
                          "Wald's nominal alpha (intended FAR) and beta (intended FRR) for the tuned "
                          "SPRT, next to the rates actually measured.")

    op = pd.DataFrame([operating_rows(results[l]["policy"].name, results[l]["heldout"],
                                      {"role": l,
                                       "heldout_mean_reward_balanced":
                                           results[l]["heldout"]["mean_reward_balanced"],
                                       "alpha": results[l]["best"]["alpha"],
                                       "beta": results[l]["best"]["beta"],
                                       "truncation": TRUNCATION})
                       for l in ("primary", "secondary")])
    p9_common.write_table(op, "p9_sprt_operating_point",
                          "Truncated SPRT on the 3,200 held-out trials. Primary = density model "
                          "chosen by BIC on the training split.")
    p9_common.write_table(shifts, "p9_sprt_score_shift",
                          f"Training-split chunk scores by chunk index. ANOVA p: target "
                          f"{anova_t:.1e}, impostor {anova_i:.1e}. Within-trial correlation: "
                          f"target {corr_t:.3f}, impostor {corr_i:.3f}.")
    p["grid"].to_csv(p9_common.TABLES_DIR / "p9_sprt_tuning_grid.csv", index=False)

    # -- 5. comparison and sweeps --------------------------------------------
    from . import p9_librispeech as lib
    systems, tuning = lib.decision_systems(train_pool)
    decisions = lib.run_decisions(systems, scores, split, eval_pool)
    hyst = next(pol for n, k, pol in systems if isinstance(pol, policies.Hysteresis))

    points = {
        "ppo": [(decisions[f"PPO seed {s}"]["mean_seconds"],
                 100 * (1 - decisions[f"PPO seed {s}"]["balanced_accuracy"])) for s in (11, 22, 33)],
        "hyst": (decisions["hysteresis (hand-tuned, 3 constants)"]["mean_seconds"],
                 100 * (1 - decisions["hysteresis (hand-tuned, 3 constants)"]["balanced_accuracy"])),
        "perk": (decisions["per-chunk (hand-tuned, 10 constants)"]["mean_seconds"],
                 100 * (1 - decisions["per-chunk (hand-tuned, 10 constants)"]["balanced_accuracy"])),
        "sprt": (d["mean_seconds"], 100 * (1 - d["balanced_accuracy"])),
        "fixed": [(decisions[f"fixed threshold, k={k}"]["mean_seconds"],
                   100 * (1 - decisions[f"fixed threshold, k={k}"]["balanced_accuracy"]))
                  for k in range(1, config.MAX_CHUNKS + 1)],
    }
    points["ppo_mean"] = (float(np.mean([x for x, _ in points["ppo"]])),
                          float(np.mean([y for _, y in points["ppo"]])))

    # -- paired differences: is SPRT's difference from PPO more than the test
    #    speakers alone could produce?
    episodes = {name: policies.run_episodes(pol, scores, split, eval_pool)
                for name, _, pol in systems
                if name.startswith("PPO") or name.startswith("hysteresis")}
    sprt_ep = policies.run_episodes(p["policy"], scores, split, eval_pool)
    labels = eval_pool.is_genuine.astype(int)
    diffs = []
    for other in [f"PPO seed {s_}" for s_ in (11, 22, 33)] + ["hysteresis (hand-tuned, 3 constants)"]:
        r = paired_bootstrap(sprt_ep, episodes[other], labels, eval_pool.speaker_index,
                             p9_common.N_BOOTSTRAP, p9_common.SEED_BOOTSTRAP)
        diffs.append({"comparison": f"{p['policy'].name} minus {other}", **{
            "d_balanced_accuracy_pp": r["d_balanced_accuracy_pp"],
            "ci_low_pp": r["d_balanced_accuracy_ci_pp"][0],
            "ci_high_pp": r["d_balanced_accuracy_ci_pp"][1],
            "d_audio_s": r["d_audio_s"], "audio_ci_low_s": r["d_audio_ci_s"][0],
            "audio_ci_high_s": r["d_audio_ci_s"][1]}})
    diff_df = pd.DataFrame(diffs)
    p9_common.write_table(
        diff_df, "p9_sprt_paired_differences",
        "Tuned SPRT minus each other system on the same 3,200 held-out trials. 95% paired "
        f"bootstrap: {p9_common.N_BOOTSTRAP} resamples of the 10 held-out enrolled speakers, "
        f"seed {p9_common.SEED_BOOTSTRAP}. Positive balanced accuracy = SPRT more accurate; "
        "positive audio = SPRT listens longer.")
    print("\n    paired differences (SPRT minus other), 95% interval over held-out speakers")
    for _, r in diff_df.iterrows():
        print(f"    {r.comparison:<52} accuracy {r.d_balanced_accuracy_pp:+.2f} pp "
              f"[{r.ci_low_pp:+.2f}, {r.ci_high_pp:+.2f}]   audio {r.d_audio_s:+.3f} s "
              f"[{r.audio_ci_low_s:+.3f}, {r.audio_ci_high_s:+.3f}]")

    trade_paths = None
    if not args.no_sweep:
        print("\n[5] sweeps on the held-out pool, for the trade-off curve (not used for any choice)")
        sprt_rows = [r for r in p["grid"].to_dict("records")]
        sprt_sweep = sweep(lambda r: SPRTPolicy(primary, r["alpha"], r["beta"]),
                           sprt_rows, scores, split, eval_pool)
        lows = np.linspace(train_pool.chunk_scores.min(), train_pool.chunk_scores.max(), GRID_N)
        hyst_rows = [{"lo": lo, "hi": hi} for lo in lows for hi in lows if hi >= lo]
        hyst_sweep = sweep(lambda r: policies.Hysteresis(r["lo"], r["hi"], hyst.final),
                           hyst_rows, scores, split, eval_pool)
        sprt_sweep.to_csv(p9_common.TABLES_DIR / "p9_sweep_sprt_heldout.csv", index=False)
        hyst_sweep.to_csv(p9_common.TABLES_DIR / "p9_sweep_hysteresis_heldout.csv", index=False)
        trade_paths = tradeoff_figure(sprt_sweep, hyst_sweep, points)
        print(f"    {len(sprt_sweep)} SPRT and {len(hyst_sweep)} hand-tuned configurations")

    # PRD table 1 with SPRT filled in. The M1 table is reused for every other
    # row; lib.main_comparison also reads the SPRT operating point when it is
    # rebuilt, so the two scripts always produce the same table.
    main_path = p9_common.TABLES_DIR / "p9_librispeech_main_comparison.csv"
    if main_path.exists():
        table = pd.read_csv(main_path, dtype=str, keep_default_na=False)
        table = lib.fill_sprt_row(table)
        p9_common.write_table(table, "p9_librispeech_main_comparison",
                              lib.MAIN_TABLE_NOTE)
    run = {
        "density_model": "per chunk index" if primary.per_index else "pooled",
        "bic": bics, "anova_p": {"target": anova_t, "impostor": anova_i},
        "within_trial_correlation": {"target": corr_t, "impostor": corr_i}, "shape": shape,
        "gaussians_primary": {"mu": primary.mu.tolist(), "sd": primary.sd.tolist()},
        "quadratic_llr_reversal_below": rev, "lowest_score_anywhere": lowest,
        "grid": {"n": GRID_N, "min": float(GRID[0]), "max": float(GRID[-1]), "spacing": "log"},
        "tuned": {l: {"alpha": results[l]["best"]["alpha"], "beta": results[l]["best"]["beta"],
                      "upper_A": results[l]["best"]["upper_A"], "lower_B": results[l]["best"]["lower_B"],
                      "train_reward": results[l]["best"]["train_reward"]} for l in results},
        "truncation": TRUNCATION,
        "training_enrolled_speakers": data["enrolled_speaker_ids"],
    }
    (p9_common.PHASE9_DIR / "m2_run.json").write_text(json.dumps(run, indent=2, default=float),
                                                       encoding="utf-8")

    print("\n[6] outputs")
    for path in (*hist_paths, *(trade_paths or ())):
        print(f"    {path.name}")
    print("\n" + "=" * 76)
    print("M2 COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
