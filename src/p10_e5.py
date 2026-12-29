"""Phase 10 E5: label-free recalibration for VoxCeleb1-O (no training).

    python -m src.p10_e5

M7 fitted the impostor-statistics affine map s' = a s + b on the calibration
half using the trial labels (impostor trials of the official list). Here the
same map is fitted on pairs that are impostors BY CONSTRUCTION: an enrolment
file of one calibration speaker against a test file of a different calibration
speaker. No trial label is read; only the speaker id in the file path is used
to exclude same-speaker pairs. A second, fully identity-free variant pairs
random calibration files with no speaker check at all (so a few same-speaker
pairs leak in), to show how much even that matters.

The map is applied to the evaluation half exactly as M7/M8 apply theirs
(clip to [-1, 1], same frozen systems). Zero-shot is the full M5 common set;
recalibrated numbers are on the evaluation half only (different trial sets).
"""

from __future__ import annotations

import json
import time

from . import config  # noqa: F401
import numpy as np
import pandas as pd

from . import (p10_common as c, p9_sprt as sprt, p9_voxceleb as vox, p9_voxceleb_m5 as m5,
               p9_voxceleb_m7 as m7, p9_voxceleb_short as short)

K = config.MAX_CHUNKS
SEED_PAIRS = config.SEED + 12     # 1349, new


def impostor_stats_map(vox_imp: np.ndarray, lib_imp: np.ndarray) -> tuple[float, float]:
    vi, li = vox_imp.ravel(), lib_imp.ravel()
    a = li.std() / vi.std()
    return float(a), float(li.mean() - a * vi.mean())


def build_vox(scores, split):
    trials = vox.load_trials("cleaned")
    sc = m5.trial_scores(trials)
    common = sc["pytorch"]["n_chunks"] >= K
    tc = trials[common].reset_index(drop=True)
    vcs = sc["pytorch"]["chunk"][common]
    tc["test_speaker"] = tc["test"].str.split("/").str[0]
    cal, ev = m7.speaker_halves(list(tc["enrol_speaker"].unique()))
    in_cal = (tc.enrol_speaker.isin(cal) & tc.test_speaker.isin(cal)).to_numpy()
    in_ev = (tc.enrol_speaker.isin(ev) & tc.test_speaker.isin(ev)).to_numpy()
    lt = sprt.training_scores(scores, split)

    # M7 labelled map (reproduced)
    a_lab, b_lab = m7.fit_maps(vcs[in_cal], tc.label.to_numpy()[in_cal] == 1,
                               lt["target"], lt["impostor"])["impostor statistics"]

    # label-free pairs from the calibration half's file lists only
    files, emb = m5.load_m4(m5.ENROL_VARIANT["pytorch"])
    fidx = {f: i for i, f in enumerate(files)}
    s = short.load("pytorch")
    sidx = {f: i for i, f in enumerate(s["files"])}
    cal_rows = tc[in_cal]
    enrol_files = np.array(sorted(cal_rows["enrol"].unique()))
    test_files = np.array(sorted(cal_rows["test"].unique()))    # all have >= 5 chunks
    e_spk = np.array([f.split("/")[0] for f in enrol_files])
    t_spk = np.array([f.split("/")[0] for f in test_files])
    n_pairs = int(in_cal.sum())
    rng = np.random.default_rng(SEED_PAIRS)

    def pair_scores(ei, ti):
        e = emb[[fidx[f] for f in enrol_files[ei]]]
        t = s["chunk"][[sidx[f] for f in test_files[ti]]]
        return np.einsum("nd,nkd->nk", e, t)

    ei = rng.integers(len(enrol_files), size=4 * n_pairs)
    ti = rng.integers(len(test_files), size=4 * n_pairs)
    cross = np.flatnonzero(e_spk[ei] != t_spk[ti])[:n_pairs]
    cross_scores = pair_scores(ei[cross], ti[cross])
    a_cross, b_cross = impostor_stats_map(cross_scores, lt["impostor"])
    rnd = np.flatnonzero(enrol_files[ei] != test_files[ti])[:n_pairs]   # no identity check
    rnd_scores = pair_scores(ei[rnd], ti[rnd])
    a_rnd, b_rnd = impostor_stats_map(rnd_scores, lt["impostor"])
    same_in_rnd = int((e_spk[ei[rnd]] == t_spk[ti[rnd]]).sum())

    te = tc[in_ev].reset_index(drop=True)
    ce = vcs[in_ev]
    pools = {"zero-shot (full M5 common set)": (m7.make_pool(vcs, tc), 0),
             "eval half, no map": (m7.make_pool(ce, te), 0)}
    maps = {"M7 labelled impostor-statistics map": (a_lab, b_lab),
            "label-free map: cross-speaker pairs": (a_cross, b_cross),
            "label-free map: random pairs, no identity": (a_rnd, b_rnd)}
    for n, (a, b) in maps.items():
        raw = a * ce + b
        pools[f"eval half, {n}"] = (m7.make_pool(np.clip(raw, -1, 1), te),
                                    int((np.abs(raw) > 1).sum()))
    info = {"calibration_speakers": len(cal), "evaluation_speakers": len(ev),
            "calibration_trials": int(in_cal.sum()), "evaluation_trials": int(in_ev.sum()),
            "zero_shot_trials": int(len(tc)),
            "calibration_enrol_files": len(enrol_files), "calibration_test_files": len(test_files),
            "n_label_free_pairs": n_pairs, "pair_seed": SEED_PAIRS,
            "random_pairs_same_speaker": same_in_rnd,
            "maps": {n: {"a": a, "b": b} for n, (a, b) in maps.items()},
            "cross_pair_score_mean_sd": [float(cross_scores.mean()), float(cross_scores.std())],
            "labelled_cal_impostor_mean_sd": [float(vcs[in_cal][tc.label.to_numpy()[in_cal] == 0].mean()),
                                              float(vcs[in_cal][tc.label.to_numpy()[in_cal] == 0].std())]}
    return pools, info


def main() -> int:
    t0 = time.perf_counter()
    c.PHASE10_DIR.mkdir(parents=True, exist_ok=True)
    systems, scores, split, _ = c.load_systems()
    pools, info = build_vox(scores, split)
    print(json.dumps(info, indent=1))
    rows = []
    for pname, (pool, clipped) in pools.items():
        obs = c.observations(pool.chunk_scores)
        for name, kind, pol in systems:
            sim = c.simulate(pol, pool.chunk_scores, 1, obs)
            r = {"trial_set": pname, "system": name, "kind": kind,
                 **c.point(sim["accepted"], sim["chunks"], pool.is_genuine),
                 "chunk_scores_clipped": clipped}
            rows.append(r)
            print(f"  {pname[:45]:<45} {name:<36} {r['balanced_accuracy_pct']:6.2f}%  "
                  f"FAR {r['far_pct']:5.2f}  FRR {r['frr_pct']:5.2f}  {r['mean_seconds']:.3f}s")
        ppo = [r for r in rows if r["trial_set"] == pname and r["kind"] == "ppo"]
        for stat, f in (("PPO mean of 3 seeds", np.mean), ("PPO sd of 3 seeds", lambda v: np.std(v, ddof=1))):
            rows.append({"trial_set": pname, "system": stat, "kind": "ppo summary",
                         **{k: float(f([r[k] for r in ppo])) for k in
                            ("balanced_accuracy_pct", "far_pct", "frr_pct", "mean_seconds")}})
    df = pd.DataFrame(rows)
    df.to_csv(c.PHASE10_DIR / "E5_voxceleb_label_free_recalibration.csv", index=False)
    wide = df.pivot_table(index="system", columns="trial_set", values="balanced_accuracy_pct", sort=False)
    wide_s = df.pivot_table(index="system", columns="trial_set", values="mean_seconds", sort=False)
    wide.to_csv(c.PHASE10_DIR / "E5_balanced_accuracy_wide.csv")
    wide_s.to_csv(c.PHASE10_DIR / "E5_mean_seconds_wide.csv")
    info["minutes"] = (time.perf_counter() - t0) / 60
    (c.PHASE10_DIR / "E5_run.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"done {info['minutes']:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
