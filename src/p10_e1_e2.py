"""Phase 10 E1 (extended held-out LibriSpeech pool) and E2 (minimum-evidence
constraint, i.e. the cost of forbidding a 1 s / 2 s accept). No training, no
re-tuning: every system is frozen (see p10_common).

    python -m src.p10_e1_e2            (needs data/embeddings/p10_pool.npz)
"""

from __future__ import annotations

import json
import sys
import time

from . import config  # noqa: F401
import numpy as np
import pandas as pd

from . import p10_common as c, p6_env, p9_sprt as sprt

POOL = config.EMBED_DIR / "p10_pool.npz"


def extended_pool(subset: str = "all") -> p6_env.EpisodePool:
    d = np.load(POOL)
    g, i, orig = d["genuine_scores"], d["impostor_scores"], d["is_original"]
    cs, gen, own = [], [], []
    for s in range(len(g)):
        if subset == "new" and orig[s]:
            continue
        cs += [g[s], i[s]]
        gen += [np.ones(len(g[s]), bool), np.zeros(len(i[s]), bool)]
        own += [np.full(len(g[s]) + len(i[s]), s)]
    return p6_env.EpisodePool(np.concatenate(cs).astype(np.float32), np.concatenate(gen),
                              np.concatenate(own))


def e1(systems, pools) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, diffs = [], []
    for pname, pool in pools.items():
        obs = c.observations(pool.chunk_scores)
        W = c.resample_counts(pool.speaker_index)
        sims, boots = {}, {}
        for name, kind, pol in systems:
            sim = c.simulate(pol, pool.chunk_scores, 1, obs)
            sims[name] = sim
            st = c.speaker_stats(sim["accepted"], sim["chunks"], pool.is_genuine, pool.speaker_index)
            boots[name] = c.boot_metrics(st, W)
            r = {"trial_set": pname, "system": name, "kind": kind,
                 **c.point(sim["accepted"], sim["chunks"], pool.is_genuine),
                 "n_enrolled_speakers": int(len(np.unique(pool.speaker_index)))}
            for k, lab in (("bal", "balanced_accuracy"), ("far", "far"), ("frr", "frr"), ("sec", "mean_seconds")):
                lo, hi = c.ci(boots[name][k])
                r[f"{lab}_ci_low"], r[f"{lab}_ci_high"] = lo, hi
            r["stopped_at_1_pct"] = 100 * float((sim["chunks"] == 1).mean())
            r["max_chunks"] = int(sim["chunks"].max())
            rows.append(r)
        ppo = [n for n, k, _ in systems if k == "ppo"]
        pr = [r for r in rows if r["trial_set"] == pname and r["system"] in ppo]
        mean_boot = {k: np.mean([boots[n][k] for n in ppo], axis=0) for k in ("bal", "far", "frr", "sec")}
        mrow = {"trial_set": pname, "system": "PPO mean of 3 seeds", "kind": "ppo summary"}
        for key in ("balanced_accuracy_pct", "far_pct", "frr_pct", "mean_seconds", "fa_errors", "fr_errors"):
            v = [r[key] for r in pr]
            mrow[key] = float(np.mean(v))
            mrow[key.replace("_pct", "") + "_sd_over_seeds"] = float(np.std(v, ddof=1))
        for k, lab in (("bal", "balanced_accuracy"), ("far", "far"), ("frr", "frr"), ("sec", "mean_seconds")):
            mrow[f"{lab}_ci_low"], mrow[f"{lab}_ci_high"] = c.ci(mean_boot[k])
        mrow["n_genuine"], mrow["n_impostor"] = pr[0]["n_genuine"], pr[0]["n_impostor"]
        rows.append(mrow)
        # paired differences: PPO minus each classical rule (same resamples for both)
        labels = pool.is_genuine.astype(int)
        for name, kind, _ in systems:
            if kind == "ppo":
                continue
            for p in ppo + ["PPO mean of 3 seeds"]:
                if p in ppo:
                    da = boots[p]["bal"] - boots[name]["bal"]
                    ds = boots[p]["sec"] - boots[name]["sec"]
                    pt_a = rows_lookup(rows, pname, p)["balanced_accuracy_pct"] - rows_lookup(rows, pname, name)["balanced_accuracy_pct"]
                    pt_s = rows_lookup(rows, pname, p)["mean_seconds"] - rows_lookup(rows, pname, name)["mean_seconds"]
                else:
                    da = mean_boot["bal"] - boots[name]["bal"]
                    ds = mean_boot["sec"] - boots[name]["sec"]
                    pt_a = mrow["balanced_accuracy_pct"] - rows_lookup(rows, pname, name)["balanced_accuracy_pct"]
                    pt_s = mrow["mean_seconds"] - rows_lookup(rows, pname, name)["mean_seconds"]
                lo, hi = c.ci(da)
                slo, shi = c.ci(ds)
                diffs.append({"trial_set": pname, "comparison": f"{p} minus {name}",
                              "d_balanced_accuracy_pp": pt_a, "ci_low_pp": lo, "ci_high_pp": hi,
                              "ci_excludes_0": bool(lo > 0 or hi < 0),
                              "d_audio_s": pt_s, "audio_ci_low_s": slo, "audio_ci_high_s": shi})
        # cross-check one comparison with the Phase 9 bootstrap code
        ref = sprt.paired_bootstrap(sims[ppo[0]], sims["SPRT"], labels, pool.speaker_index,
                                    c.N_BOOT, c.SEED_BOOT)
        mine = [d for d in diffs if d["trial_set"] == pname and d["comparison"] == f"{ppo[0]} minus SPRT"][0]
        assert np.allclose(ref["d_balanced_accuracy_ci_pp"], [mine["ci_low_pp"], mine["ci_high_pp"]], atol=1e-8)
    return pd.DataFrame(rows), pd.DataFrame(diffs)


def rows_lookup(rows, pname, name):
    return next(r for r in rows if r["trial_set"] == pname and r["system"] == name)


def e2(systems, pools) -> pd.DataFrame:
    rows = []
    for pname, pool in pools.items():
        obs = c.observations(pool.chunk_scores)
        g = pool.is_genuine
        for name, kind, pol in systems:
            base = None
            for m in (1, 2, 3):
                sim = c.simulate(pol, pool.chunk_scores, m, obs)
                r = {"trial_set": pname, "system": name, "kind": kind,
                     "constraint": {1: "none", 2: "no accept before chunk 2",
                                    3: "no accept before chunk 3"}[m],
                     **c.point(sim["accepted"], sim["chunks"], g)}
                if m == 1:
                    base = sim
                    acc1 = sim["accepted"] & (sim["chunks"] == 1)
                    r["genuine_accepted_at_1s_pct"] = 100 * float(acc1[g].mean())
                    r["impostor_trials_accepted_at_1s_pct"] = 100 * float(acc1[~g].mean())
                    fa = sim["accepted"] & ~g
                    r["false_accepts_at_1s"] = int((acc1 & ~g).sum())
                    r["false_accepts_total"] = int(fa.sum())
                    r["share_of_false_accepts_at_1s_pct"] = (100 * float((acc1 & ~g).sum() / fa.sum())
                                                            if fa.sum() else float("nan"))
                    acc2 = sim["accepted"] & (sim["chunks"] <= 2)
                    r["genuine_accepted_by_2s_pct"] = 100 * float(acc2[g].mean())
                    r["forced_rejects"] = int(sim["forced"].sum())
                else:
                    r["forced_rejects"] = int(sim["forced"].sum())
                    r["decisions_changed"] = int((sim["accepted"] != base["accepted"]).sum())
                rows.append(r)
        print(f"  E2 done: {pname}")
    df = pd.DataFrame(rows)
    # PPO mean rows
    extra = []
    for (pname, cons), grp in df[df.kind == "ppo"].groupby(["trial_set", "constraint"], sort=False):
        extra.append({"trial_set": pname, "system": "PPO mean of 3 seeds", "kind": "ppo summary",
                      "constraint": cons,
                      **{k: float(grp[k].mean()) for k in ("balanced_accuracy_pct", "far_pct", "frr_pct",
                                                            "mean_seconds", "genuine_accepted_at_1s_pct",
                                                            "share_of_false_accepts_at_1s_pct")
                         if k in grp and grp[k].notna().any()}})
    return pd.concat([df, pd.DataFrame(extra)], ignore_index=True)


def main() -> int:
    t0 = time.perf_counter()
    with_vox = "--no-vox" not in sys.argv
    systems, scores, split, _ = c.load_systems()
    orig = p6_env.make_eval_pool(scores, split)
    c.check_against_harness(systems, scores, split, orig)
    print("fast replay == evaluation harness on the original 3,200-trial pool, every system")
    pools = {"LibriSpeech original held-out (10 spk)": orig}
    if POOL.exists():
        d = np.load(POOL)
        ext = extended_pool("all")
        # the original 10 speakers' genuine + original-impostor block must equal the Phase 9 pool
        assert np.allclose(d["impostor_scores"][:10, :300].reshape(-1),
                           orig.chunk_scores[~orig.is_genuine].reshape(-1), atol=1e-5)
        pools[f"LibriSpeech extended held-out ({len(d['speakers'])} spk)"] = ext
        pools[f"LibriSpeech extended, new speakers only ({int((~d['is_original']).sum())} spk)"] = extended_pool("new")
    for n, p in pools.items():
        print(f"  {n}: {p.describe()}")
    ops, diffs = e1(systems, pools)
    ops.to_csv(c.PHASE10_DIR / "E1_operating_points.csv", index=False)
    diffs.to_csv(c.PHASE10_DIR / "E1_paired_differences.csv", index=False)
    print("E1 written", (time.perf_counter() - t0) / 60)

    e2_pools = {k: v for k, v in pools.items() if "new speakers only" not in k}
    if with_vox:
        from . import p10_e5
        vp, _ = p10_e5.build_vox(scores, split)
        e2_pools["VoxCeleb1-O zero-shot"] = vp["zero-shot (full M5 common set)"][0]
        e2_pools["VoxCeleb1-O eval half, M7 labelled map"] = vp["eval half, M7 labelled impostor-statistics map"][0]
        e2_pools["VoxCeleb1-O eval half, label-free cross-speaker map"] = vp["eval half, label-free map: cross-speaker pairs"][0]
    e2df = e2(systems, e2_pools)
    e2df.to_csv(c.PHASE10_DIR / "E2_min_evidence.csv", index=False)
    run = {"pools": {n: p.describe() for n, p in pools.items()},
           "e2_pools": {n: p.describe() for n, p in e2_pools.items()},
           "bootstrap": {"resamples": c.N_BOOT, "seed": c.SEED_BOOT, "unit": "enrolled speaker"},
           "minutes": (time.perf_counter() - t0) / 60}
    (c.PHASE10_DIR / "E1_E2_run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    print(f"done {run['minutes']:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
