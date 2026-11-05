"""Tests for the Phase 9 VoxCeleb1-O code (M3, M4, M5, M7).

    python -m src.test_p9_voxceleb

What is checked, and why:
  * Trial lists: the cleaned list is the original minus 109 trials, and the
    loader reads labels and speakers correctly.
  * The encoder's training speakers exclude every VoxCeleb1 test speaker
    (the fairness of the whole VoxCeleb evaluation rests on this).
  * Scoring: a trial's score is the cosine of its two cached embeddings.
  * Short segments follow the pipeline's chunking rule: a file shorter than
    k seconds has no k-second prefix, and chunk 1 is the 1-second prefix.
  * The frozen SPRT rebuilt for VoxCeleb is exactly the M2 SPRT.
  * The vectorised hand-tuned rule decides exactly like the harness.
  * M7: the two speaker halves are disjoint and fixed by the seed, and the
    affine maps do what they claim on data built to a known answer.

Needs the M4/M5 embedding caches (data/embeddings/p9_vox_*.npz).
"""

from __future__ import annotations

import numpy as np
import torch.onnx  # noqa: F401  must load before speechbrain

from . import (audio, config, p5_chunks, p6_env, p9_sprt as sprt, p9_voxceleb as vox,
               p9_voxceleb_m5 as m5, p9_voxceleb_m7 as m7, p9_voxceleb_short as short,
               policies, p9_librispeech as lib)

results: list[bool] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append(bool(ok))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"   ({detail})" if detail else ""))


def main() -> int:
    print("=" * 70)
    print("PHASE 9 VOXCELEB TESTS")
    print("=" * 70)

    print("\ntrial lists")
    cleaned, original = vox.load_trials("cleaned"), vox.load_trials("original")
    key = lambda t: set(zip(t.label, t.enrol, t.test))
    c, o = key(cleaned), key(original)
    check("cleaned list is a subset of the original", c <= o)
    check("the original has exactly 109 more trials", len(o - c) == 109, f"{len(o - c)}")
    check("labels are 0 or 1, speakers parsed from paths",
          set(cleaned.label) == {0, 1}
          and (cleaned.enrol_speaker == cleaned.enrol.str.split("/").str[0]).all())
    same = cleaned.enrol.str.split("/").str[0] == cleaned.test.str.split("/").str[0]
    check("label 1 exactly when both files share a speaker", (same == (cleaned.label == 1)).all())

    print("\nencoder training speakers")
    tr = vox.training_speaker_check()
    check("label encoder found and read", tr["checked"])
    check("7,205 training speakers (1,211 VoxCeleb1 + 5,994 VoxCeleb2)",
          tr["n_training_speakers"] == 7205 and tr["voxceleb1_dev_speakers"] == 1211
          and tr["voxceleb2_dev_speakers"] == 5994)
    check("no VoxCeleb1 test speaker among them", tr["test_speakers_in_training"] == [])

    print("\nscoring (M4 cache)")
    files, emb = m5.load_m4("pytorch_full")
    check("embeddings are unit length", np.allclose(np.linalg.norm(emb, axis=1), 1, atol=1e-5))
    sub = cleaned.iloc[:50]
    s = vox.score_trials(sub, files, emb)
    idx = {f: i for i, f in enumerate(files)}
    ref = np.array([emb[idx[a]] @ emb[idx[b]] for a, b in zip(sub.enrol, sub.test)])
    check("trial score is the cosine of the two embeddings", np.allclose(s, ref, atol=1e-6))

    print("\nshort segments (M5 cache)")
    sh = short.load("pytorch")
    durs = np.array([audio.duration_seconds(vox.WAV_DIR / f) for f in sh["files"]])
    expected = np.minimum(np.floor(durs + 1e-9), config.MAX_CHUNKS).astype(int)
    check("chunk count is the whole seconds available, at most 5",
          np.array_equal(sh["n_chunks"], expected))
    nan_mask = np.isnan(sh["prefix"][:, :, 0])
    want = np.arange(config.MAX_CHUNKS)[None, :] >= sh["n_chunks"][:, None]
    check("a k-second prefix exists exactly when the file has k whole seconds",
          np.array_equal(nan_mask, want))
    check("chunk 1 is the 1-second prefix",
          np.allclose(sh["chunk"][:, 0], sh["prefix"][:, 0]))
    check("every 5 s file has all five chunks",
          not np.isnan(sh["chunk"][sh["n_chunks"] == 5]).any())

    print("\nfrozen methods")
    scores = p5_chunks.load_scores()
    split = p6_env.build_rl_split(scores, save=False)
    pol = m5.frozen_sprt(scores, split)
    check("frozen SPRT has the M2 thresholds (A = 4.944, B = -5.650)",
          abs(pol.upper - 4.944256) < 1e-5 and abs(pol.lower + 5.649732) < 1e-5)
    eval_pool = p6_env.make_eval_pool(scores, split)
    ep = policies.run_episodes(pol, scores, split, eval_pool)
    d_bal = ((ep["accepted"][ep["genuine"]]).mean() + (~ep["accepted"][~ep["genuine"]]).mean()) / 2
    check("frozen SPRT reproduces the M2 held-out result (99.35%)",
          abs(100 * d_bal - 99.35) < 0.005, f"{100 * d_bal:.3f}%")
    train_pool = p6_env.make_train_pool(scores, split)
    systems, _ = lib.decision_systems(train_pool)
    hyst = next(p for n, k, p in systems if n.startswith("hysteresis"))
    rng = np.random.default_rng(3)
    for name, cs in (("LibriSpeech held-out pool", eval_pool.chunk_scores),
                     ("random scores", rng.uniform(-0.2, 0.8, (2000, 5)).astype(np.float32))):
        pool = p6_env.EpisodePool(cs, np.arange(len(cs)) % 2 == 0, np.zeros(len(cs), int))
        e = policies.run_episodes(hyst, scores, split, pool)
        a, k = m5.hysteresis_vec(pool.chunk_scores, hyst.lo, hyst.hi, hyst.final)
        check(f"vectorised hand-tuned rule equals the harness: {name}",
              np.array_equal(a, e["accepted"]) and np.array_equal(k, e["chunks"]))

    print("\nM8 confidence-interval rule")
    from . import p9_review_experiments as m8
    cs = rng.uniform(-0.2, 0.8, (2000, 5)).astype(np.float32)
    pool = p6_env.EpisodePool(cs, np.arange(len(cs)) % 2 == 0, np.zeros(len(cs), int))
    for t_, z_ in ((0.25, 1.2), (0.3, 0.0), (0.2, 5.0)):
        rule = m8.ConfidenceRule(t_, z_, 0.084)
        e = policies.run_episodes(rule, scores, split, pool)
        a, k = m8.confidence_vec(m8.running_means(cs), t_, z_, 0.084)
        check(f"vectorised confidence rule equals the harness (t {t_}, z {z_})",
              np.array_equal(a, e["accepted"]) and np.array_equal(k, e["chunks"]))
    a, k = m8.confidence_vec(m8.running_means(cs), 0.3, 0.0, 0.084)
    check("z = 0 decides every trial at chunk 1 by the threshold",
          bool((k == 1).all()) and np.array_equal(a, cs[:, 0] >= 0.3))

    print("\nM9 rules capped at three chunks")
    from . import p9_capped_rules as m9
    capped = [m9.CappedHysteresis(0.2, 0.35, 0.28), m9.CappedConfidence(0.26, 1.2, 0.084),
              m9.CappedSPRT(pol.model, 0.01, 0.01)]
    for rule in capped:
        e = policies.run_episodes(rule, scores, split, pool)
        a, k = m9.vec_of(rule, pool, pol.model)
        check(f"{rule.name}: vectorised equals the harness, never past chunk 3",
              np.array_equal(a, e["accepted"]) and np.array_equal(k, e["chunks"])
              and int(e["chunks"].max()) <= 3)

    print("\nM7 recalibration")
    spk = sorted(cleaned.enrol_speaker.unique())
    a1, b1 = m7.speaker_halves(spk)
    a2, b2 = m7.speaker_halves(list(reversed(spk)))
    check("halves are disjoint, 20 + 20, cover all 40", not a1 & b1 and len(a1) == len(b1) == 20
          and a1 | b1 == set(spk))
    check("halves depend only on the seed, not input order", a1 == a2 and b1 == b2)
    lib_t, lib_i = rng.normal(0.53, 0.12, (4000, 5)), rng.normal(0.08, 0.09, (4000, 5))
    vt, vi = (lib_t - 0.08) / 1.3 - 0.05, (lib_i - 0.08) / 1.3 - 0.05   # a known affine shrink
    cal = np.concatenate([vt, vi])
    gen = np.r_[np.ones(len(vt), bool), np.zeros(len(vi), bool)]
    maps = m7.fit_maps(cal, gen, lib_t, lib_i)
    a, b = maps["impostor statistics"]
    check("impostor map restores impostor mean and spread",
          abs((a * vi).std() - lib_i.std()) < 1e-9 and abs((a * vi + b).mean() - lib_i.mean()) < 1e-9)
    a, b = maps["both class means"]
    check("two-class map restores both means",
          abs((a * vt + b).mean() - lib_t.mean()) < 1e-9 and abs((a * vi + b).mean() - lib_i.mean()) < 1e-9)
    check("on data that is an exact affine shrink, both maps undo it (a = 1.3)",
          all(abs(x[0] - 1.3) < 0.05 for x in maps.values()), str(maps))

    passed, total = sum(results), len(results)
    print("\n" + "=" * 70)
    print(f"{passed}/{total} passed")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
