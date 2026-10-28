"""Phase 9 M7 (optional, approved 28 October 2026): recalibrated transfer.

    python -m src.p9_voxceleb_m7

PRD section 6.5. M5 showed VoxCeleb chunk scores sit much lower than
LibriSpeech's, so every policy frozen on LibriSpeech over-rejects. Here one
score normalisation is fitted on VoxCeleb data and applied to the chunk
scores fed to EVERY method alike. Nothing in any method changes: PPO, the
hand-tuned and per-chunk rules, fixed k and SPRT all keep their LibriSpeech
parameters. Only their input is rescaled.

Fairness rules:
  * the 40 VoxCeleb1-O test speakers are split once, by a fixed seed, into a
    calibration half and an evaluation half (20 speakers each);
  * a trial belongs to a half only if both its speakers do; trials that cross
    halves are dropped, so the two halves share no speaker;
  * the normalisation is fitted on calibration trials only and every number
    reported is from evaluation trials only;
  * the same map is applied to every method.

This is no longer the official VoxCeleb1-O protocol, and every output says so.

Two maps, both affine (s' = a * s + b), chosen before any result was seen:
  primary    impostor statistics only, as the PRD suggests: VoxCeleb
             impostor chunk scores are shifted and scaled to have the mean
             and spread of the LibriSpeech training-split impostor scores.
             Needs only impostor data, which a deployment could collect
             without knowing who the user is.
  secondary  both classes: VoxCeleb impostor and genuine means are mapped
             onto the LibriSpeech training-split impostor and genuine means.
             Uses genuine labels from the calibration half.
An affine map is monotonic, so it cannot change any EER; it only moves where
the frozen thresholds fall.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import torch.onnx  # noqa: F401  must load before speechbrain (see deploy/export_models.py)

from . import (config, p5_chunks, p6_env, p9_common, p9_librispeech as lib,
               p9_metrics as m, p9_sprt as sprt, p9_voxceleb as vox,
               p9_voxceleb_m5 as m5, policies)
from .p7_train import PPO_SEEDS

K = config.MAX_CHUNKS
SEED_SPLIT = config.SEED + 10
NOTE = ("NOT the official VoxCeleb1-O protocol: speaker-disjoint calibration/evaluation "
        f"halves of the 40 test speakers (seed {SEED_SPLIT}); results on the evaluation "
        "half only; trials whose test file is at least 5 s.")


def speaker_halves(speakers: list[str]) -> tuple[set, set]:
    order = np.random.default_rng(SEED_SPLIT).permutation(sorted(speakers))
    return set(order[:len(order) // 2]), set(order[len(order) // 2:])


def make_pool(chunk_scores, t: pd.DataFrame) -> p6_env.EpisodePool:
    ids = sorted(t["enrol_speaker"].unique())
    return p6_env.EpisodePool(
        chunk_scores=chunk_scores.astype(np.float32),
        is_genuine=t["label"].to_numpy().astype(bool),
        speaker_index=t["enrol_speaker"].map({s: i for i, s in enumerate(ids)}).to_numpy())


def fit_maps(cal_scores, cal_genuine, lib_target, lib_impostor) -> dict:
    vi, vt = cal_scores[~cal_genuine].ravel(), cal_scores[cal_genuine].ravel()
    li, lt = lib_impostor.ravel(), lib_target.ravel()
    a1 = li.std() / vi.std()
    b1 = li.mean() - a1 * vi.mean()
    a2 = (lt.mean() - li.mean()) / (vt.mean() - vi.mean())
    b2 = li.mean() - a2 * vi.mean()
    return {"impostor statistics": (float(a1), float(b1)),
            "both class means": (float(a2), float(b2))}


def main(argv: list[str] | None = None) -> int:
    t0 = time.perf_counter()
    p9_common.check_caches_on_f()
    print("=" * 70)
    print("PHASE 9 M7: RECALIBRATED TRANSFER (not the official protocol)")
    print("=" * 70)

    trials = vox.load_trials("cleaned")
    sc = m5.trial_scores(trials)
    common = sc["pytorch"]["n_chunks"] >= K
    t = trials[common].reset_index(drop=True)
    chunks = sc["pytorch"]["chunk"][common]
    t["test_speaker"] = t["test"].str.split("/").str[0]
    cal_spk, eval_spk = speaker_halves(list(t["enrol_speaker"].unique()))
    in_cal = t.enrol_speaker.isin(cal_spk) & t.test_speaker.isin(cal_spk)
    in_eval = t.enrol_speaker.isin(eval_spk) & t.test_speaker.isin(eval_spk)
    assert not (in_cal & in_eval).any()
    tc, te = t[in_cal].reset_index(drop=True), t[in_eval].reset_index(drop=True)
    cc, ce = chunks[in_cal.to_numpy()], chunks[in_eval.to_numpy()]
    print(f"\n    calibration half: {len(cal_spk)} speakers, {len(tc)} trials "
          f"({int(tc.label.sum())} target)")
    print(f"    evaluation half:  {len(eval_spk)} speakers, {len(te)} trials "
          f"({int(te.label.sum())} target)")
    print(f"    dropped (speakers from both halves): {int((~in_cal & ~in_eval).sum())} trials")

    scores = p5_chunks.load_scores()
    split = p6_env.build_rl_split(scores, save=False)
    train_pool = p6_env.make_train_pool(scores, split)
    lib_train = sprt.training_scores(scores, split)
    maps = fit_maps(cc, tc.label.to_numpy() == 1, lib_train["target"], lib_train["impostor"])
    for name, (a, b) in maps.items():
        print(f"    map '{name}': s' = {a:.4f} * s + {b:+.4f}")

    systems, _ = lib.decision_systems(train_pool)
    sprt_policy = m5.frozen_sprt(scores, split)
    systems = systems[:5] + [("SPRT (pooled)", "sprt", sprt_policy)] + systems[5:]

    rows, diffs, shift_rows, episodes_by = [], [], [], {}
    conditions = [("uncalibrated (frozen, as in M5)", (1.0, 0.0))] + \
                 [(f"recalibrated: {n}", ab) for n, ab in maps.items()]
    for cond, (a, b) in conditions:
        # Cosine scores live in [-1, 1] and the policies' observations assume it,
        # so the mapped score is clipped to that range. The count is reported.
        raw = a * ce + b
        n_clipped = int((np.abs(raw) > 1.0).sum())
        mapped = np.clip(raw, -1.0, 1.0)
        pool = make_pool(mapped, te)
        dec = lib.run_decisions(systems, scores, split, pool)
        eps = {n: policies.run_episodes(p, scores, split, pool)
               for n, k, p in systems if k in ("ppo", "rule", "sprt")}
        episodes_by[cond] = eps
        for r in lib.decision_rows(dec):
            r["condition"] = cond
            if r["system"] in eps:
                r["mean_reward_balanced"] = policies._balanced_reward(
                    pool, eps[r["system"]]["accepted"], eps[r["system"]]["chunks"])
            rows.append(r)
        g = pool.is_genuine
        shift_rows.append({"condition": cond, "chunk_scores_clipped": n_clipped,
                           "chunk_scores_total": int(raw.size),
                           "target_mean": float(mapped[g].mean()), "target_sd": float(mapped[g].std()),
                           "impostor_mean": float(mapped[~g].mean()),
                           "impostor_sd": float(mapped[~g].std())})
        print(f"\n    {cond}   ({n_clipped} of {raw.size} chunk scores clipped to [-1, 1])")
        for r in rows:
            if r["condition"] == cond and r["kind"] != "ppo summary":
                print(f"      {r['system']:<40} bal acc {r['balanced_accuracy_pct']:6.2f}%  "
                      f"FAR {r['far_pct']:5.2f}% ({int(r['fa_errors'])})  "
                      f"FRR {r['frr_pct']:5.2f}% ({int(r['fr_errors'])})  {r['mean_seconds']:.3f} s")
        labels = g.astype(int)
        pairs = [(f"PPO seed {s}", "hysteresis (hand-tuned, 3 constants)") for s in PPO_SEEDS]
        pairs += [("SPRT (pooled)", f"PPO seed {s}") for s in PPO_SEEDS]
        for x, y in pairs:
            d = sprt.paired_bootstrap(eps[x], eps[y], labels, pool.speaker_index,
                                      p9_common.N_BOOTSTRAP, p9_common.SEED_BOOTSTRAP)
            diffs.append({"condition": cond, "comparison": f"{x} minus {y}",
                          "d_balanced_accuracy_pp": d["d_balanced_accuracy_pp"],
                          "ci_low_pp": d["d_balanced_accuracy_ci_pp"][0],
                          "ci_high_pp": d["d_balanced_accuracy_ci_pp"][1],
                          "d_audio_s": d["d_audio_s"], "audio_ci_low_s": d["d_audio_ci_s"][0],
                          "audio_ci_high_s": d["d_audio_ci_s"][1]})

    table = pd.DataFrame(rows)
    cols = ["condition"] + [c for c in table.columns if c != "condition"]
    p9_common.write_table(table[cols], "p9_voxceleb_recalibrated", NOTE)
    p9_common.write_table(pd.DataFrame(diffs), "p9_voxceleb_recalibrated_paired_differences",
                          NOTE + f" 95% paired bootstrap over the {len(eval_spk)} evaluation "
                          f"speakers, {p9_common.N_BOOTSTRAP} resamples, seed "
                          f"{p9_common.SEED_BOOTSTRAP}.")
    lt, li = lib_train["target"], lib_train["impostor"]
    shift_rows.append({"condition": "LibriSpeech training split (reference)",
                       "target_mean": float(lt.mean()), "target_sd": float(lt.std()),
                       "impostor_mean": float(li.mean()), "impostor_sd": float(li.std())})
    p9_common.write_table(pd.DataFrame(shift_rows), "p9_voxceleb_recalibrated_scores",
                          NOTE + " Chunk-score statistics on the evaluation half after each map.")
    print("\n    paired differences (evaluation half)")
    for r in diffs:
        print(f"      {r['condition'][:34]:<34} {r['comparison']:<50} acc "
              f"{r['d_balanced_accuracy_pp']:+.2f} [{r['ci_low_pp']:+.2f}, {r['ci_high_pp']:+.2f}]"
              f"  audio {r['d_audio_s']:+.3f} [{r['audio_ci_low_s']:+.3f}, {r['audio_ci_high_s']:+.3f}]")

    run = {"note": NOTE, "seed_split": SEED_SPLIT,
           "calibration_speakers": sorted(cal_spk), "evaluation_speakers": sorted(eval_spk),
           "calibration_trials": len(tc), "evaluation_trials": len(te),
           "dropped_cross_half_trials": int((~in_cal & ~in_eval).sum()),
           "maps": {n: {"a": a, "b": b} for n, (a, b) in maps.items()},
           "reference": "LibriSpeech training split chunk scores",
           "minutes": (time.perf_counter() - t0) / 60}
    (p9_common.PHASE9_DIR / "m7_run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    print(f"\ndone in {run['minutes']:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
