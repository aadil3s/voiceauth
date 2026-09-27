"""Phase 1, step 7: reference files for the Android parity test.

    python -m deploy.make_reference      (run deploy.evaluate_precision first)

WHAT THE ANDROID TEST WILL DO WITH THESE
----------------------------------------
For each of the 10 clips, the app reads the WAV, cuts it into five 1-second
chunks, embeds each with the bundled encoder, scores each against the stored
template of the target speaker, and runs the bundled policy chunk by chunk.
It then checks, against this manifest:

  * each chunk embedding has cosine above 0.99 with the Python one (PRD bar);
  * every policy step sees the same observation, and makes the same decision
    after the same number of chunks.

The observation and logits of every step are stored, not just the final
decision, so a mismatch can be traced to the step and the number that
diverged. Log-mel features are included as a debugging aid only: under option
A the app never computes them itself.

WHICH 10 CLIPS
--------------
All from the held-out pool of Phase 7 (speakers and impostors no policy was
trained on), with the shipping seed's policy. They are picked to cover every
branch the Java loop has to get right, not at random:

    genuine   accepted on chunk 1, accepted after several chunks, and a
              false reject if the policy makes one
    impostor  rejected on chunk 1, rejected after several chunks, and a
              false accept if the policy makes one

A clip is only eligible if, at every step, the policy's best action beats the
second best by at least MIN_MARGIN in logits. Android's ONNX Runtime will
differ from the desktop in the sixth decimal place; a clip decided by a
near-tie would make the test flaky without anything being wrong.

AUDIO FORMAT
------------
The WAVs are 16 kHz mono 16-bit PCM, exactly the samples Python used:
LibriSpeech FLAC is 16-bit, and soundfile decodes it as int16 / 32768. Reading
a sample as (short) / 32768f in Java gives the identical float.
"""

from __future__ import annotations

import torch  # noqa: F401  imported before speechbrain, see export_encoder.py

import json
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf

from src import (config, encoder, p3_impostors, p4_baseline, p5_chunks, p6_env,
                 policies, splits)
from deploy import evaluate_precision as ev
from deploy import export_models, quantize

OUT = config.ROOT / "deploy" / "reference" / "android_parity"
MIN_MARGIN = 0.1
ACTIONS = p6_env.ACTION_NAMES

# (label, is_genuine, want_accept, chunk rule), in selection order. The rare
# categories (policy mistakes) come first, so that when one has no episodes at
# all its quota carries forward to a common category of the same kind. The
# shipping policy makes no false rejects on the held-out pool, for example.
CATEGORIES = [
    ("genuine falsely rejected", True, False, lambda k: True),
    ("genuine accepted on chunk 1", True, True, lambda k: k == 1),
    ("genuine accepted after several chunks", True, True, lambda k: k > 1),
    ("impostor falsely accepted", False, True, lambda k: True),
    ("impostor rejected on chunk 1", False, False, lambda k: k == 1),
    ("impostor rejected after several chunks", False, False, lambda k: k > 1),
]
QUOTA = [1, 2, 2, 1, 2, 2]


def replay(chunk_scores: np.ndarray, sess) -> dict:
    """One episode, step by step, exactly as src.p6_env builds observations."""
    steps, n = [], 1
    while True:
        heard = chunk_scores[:n]
        obs = np.array([
            float(np.mean(heard)),
            float(heard[-1]),
            float(np.std(heard)) if n > 1 else 0.0,
            n / config.MAX_CHUNKS,
        ], dtype=np.float32)
        logits = sess.run(None, {"obs": obs[None]})[0][0]
        action = int(logits.argmax())
        top2 = np.sort(logits)[-2:]
        steps.append({"chunks_heard": n, "obs": obs.tolist(),
                      "logits": logits.tolist(), "action": ACTIONS[action],
                      "margin": float(top2[1] - top2[0])})
        if action == p6_env.ACTION_REQUEST and n < config.MAX_CHUNKS:
            n += 1
            continue
        forced = action == p6_env.ACTION_REQUEST
        decision = "accept" if action == p6_env.ACTION_ACCEPT else "reject"
        return {"steps": steps, "decision": decision, "chunks_used": n,
                "forced": forced, "min_margin": min(s["margin"] for s in steps)}


def pool_sources(split, enrolled, speaker_ids, impostor_paths) -> list[dict]:
    """Audio file and target speaker of every eval-pool episode, in pool order."""
    out = []
    for s in split.eval_speakers:
        spk = speaker_ids[s]
        for j, p in enumerate(enrolled[spk]["genuine"]):
            out.append({"speaker_index": int(s), "target_speaker": spk,
                        "path": p, "genuine_index": j})
        for u in split.eval_impostors:
            out.append({"speaker_index": int(s), "target_speaker": spk,
                        "path": impostor_paths[u], "impostor_index": int(u)})
    return out


def select(pool, sources, sess, research: dict) -> list[tuple[int, str, dict]]:
    """Pick the 10 episodes, rotating over speakers so no one speaker dominates."""
    chosen: list[tuple[int, str, dict]] = []
    used_files: set = set()
    carry = {True: 0, False: 0}
    for (label, genuine, want_accept, rule), quota in zip(CATEGORIES, QUOTA):
        want = quota + carry[genuine]
        # Candidate episodes of this category, grouped by target speaker.
        by_spk: dict[int, list[int]] = {}
        for idx in np.flatnonzero(pool.is_genuine == genuine):
            if (research["accepted"][idx] == want_accept
                    and rule(int(research["chunks"][idx]))):
                by_spk.setdefault(int(pool.speaker_index[idx]), []).append(int(idx))
        # Longest episodes first, so multi-chunk clips exercise the running
        # mean and standard deviation over as many steps as possible.
        for lst in by_spk.values():
            lst.sort(key=lambda i: (-int(research["chunks"][i]), i))
        # Speakers not yet represented go first; then take one eligible
        # episode per speaker per pass until the quota is met.
        taken_spk = {sources[i]["speaker_index"] for i, _, _ in chosen}
        order = sorted(by_spk, key=lambda s: (s in taken_spk, s))
        got = 0
        while got < want and any(by_spk.values()):
            for s in order:
                while by_spk[s] and got < want:
                    idx = by_spk[s].pop(0)
                    ep = replay(pool.chunk_scores[idx], sess)
                    if (str(sources[idx]["path"]) in used_files
                            or ep["min_margin"] < MIN_MARGIN):
                        continue
                    chosen.append((idx, label, ep))
                    used_files.add(str(sources[idx]["path"]))
                    got += 1
                    break
        carry[genuine] = want - got
        print(f"  {label:<40} wanted {want}, took {got}")
    return chosen


def main() -> int:
    import onnxruntime as ort

    config.ensure_dirs()
    tables = {}
    for prec in quantize.VARIANTS:
        cache = ev.CACHE_DIR / f"{prec}_impostor.npz"
        if not cache.exists():
            print(f"{cache} missing. Run: python -m deploy.evaluate_precision")
            return 1
        tables[prec] = ev.build_scores(prec, recompute=False)

    manifest = p3_impostors.load_manifest()
    enrolled = splits.enrolled_speakers()
    speaker_ids = sorted(enrolled, key=int)
    impostor_paths = [config.LIBRISPEECH_DIR / r
                      for e in manifest["speakers"].values() for r in e["files"]]

    ship = ort.InferenceSession(str(export_models.policy_path(export_models.SHIP_SEED)),
                                providers=["CPUExecutionProvider"])

    # Selection is made on the fp32 tables; every precision is then recorded
    # for the same clips.
    base = tables["fp32"]
    split = p6_env.build_rl_split(base, save=False)
    pool = p6_env.make_eval_pool(base, split)
    sources = pool_sources(split, enrolled, speaker_ids, impostor_paths)
    assert len(sources) == len(pool)
    research = policies.run_episodes(ev.OnnxPolicy(export_models.SHIP_SEED),
                                     base, split, pool)

    print("selecting clips (fp32 tables, shipping seed "
          f"{export_models.SHIP_SEED}, min logit margin {MIN_MARGIN})")
    chosen = select(pool, sources, ship, research)

    # The replay must agree with the research environment on every episode.
    for idx, _, ep in chosen:
        assert ep["chunks_used"] == research["chunks"][idx], idx
        assert (ep["decision"] == "accept") == research["accepted"][idx], idx

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "clips").mkdir(parents=True)
    (OUT / "features").mkdir()

    enc = encoder.FrozenSpeakerEncoder()
    mods = enc.model.mods
    sessions = {p: ev.OnnxEncoder(path) for p, path in quantize.VARIANTS.items()}
    chunk_cache = {p: {t: np.load(ev.CACHE_DIR / f"{p}_{t}.npz")["emb"]
                       for t in ("genuine", "impostor")} for p in quantize.VARIANTS}
    pools = {p: p6_env.make_eval_pool(tables[p], split) for p in quantize.VARIANTS}
    genuine_row = {str(p): n for n, p in enumerate(
        [p for spk in speaker_ids for p in enrolled[spk]["genuine"]])}

    clips, targets = [], set()
    for n, (idx, label, _) in enumerate(chosen):
        src = sources[idx]
        path: Path = src["path"]
        name = f"clip_{n:02d}"
        wav5 = p4_baseline.load_trimmed(path, config.TEMPLATE_DURATION)
        chunks = p5_chunks.chunks_of(path)
        assert np.array_equal(np.concatenate(chunks), wav5), "chunks != first 5 s"

        # Lossless: the samples are int16 / 32768 already.
        pcm = np.round(wav5 * 32768.0).astype(np.int16)
        assert np.array_equal(pcm.astype(np.float32) / 32768.0, wav5)
        sf.write(OUT / "clips" / f"{name}.wav", pcm, config.SAMPLE_RATE, subtype="PCM_16")

        with torch.no_grad():
            f = mods.compute_features(torch.from_numpy(np.stack(chunks)))
            f = f - f.mean(dim=1, keepdim=True)          # sentence mean norm
        f.numpy().astype("<f4").tofile(OUT / "features" / f"{name}_fbank.f32")

        genuine = "genuine_index" in src
        row = genuine_row[str(path)] if genuine else src["impostor_index"]
        per_prec = {}
        for prec in quantize.VARIANTS:
            s_idx = src["speaker_index"]
            emb = chunk_cache[prec]["genuine" if genuine else "impostor"][row]
            template = tables[prec]["templates"][s_idx]
            scores = (emb @ template).astype(np.float32)
            assert np.allclose(scores, pools[prec].chunk_scores[idx], atol=1e-6)
            ep = replay(scores, ship)
            per_prec[prec] = {
                "chunk_embeddings": emb.tolist(),
                "embedding_5s": sessions[prec].embed(wav5).tolist(),
                "chunk_scores": scores.tolist(),
                "episode": ep,
            }
        targets.add(src["speaker_index"])
        clips.append({
            "name": name, "wav": f"clips/{name}.wav",
            "features": f"features/{name}_fbank.f32",
            "category": label,
            "is_genuine": genuine,
            "true_speaker": path.parent.parent.name,
            "target_speaker": src["target_speaker"],
            "source": ev.rel(path),
            "per_precision": per_prec,
        })
        fp = per_prec["fp32"]["episode"]
        print(f"  {name}  {label:<40} speaker {src['target_speaker']:>5}  "
              f"{fp['decision']} after {fp['chunks_used']}  "
              f"margin {fp['min_margin']:.2f}  "
              + "  ".join(f"{p}:{per_prec[p]['episode']['decision'][0]}"
                          f"{per_prec[p]['episode']['chunks_used']}"
                          for p in quantize.VARIANTS))

    doc = {
        "about": "Android parity reference, PRD Phase 1 step 7. See "
                 "deploy/make_reference.py for how it was built.",
        "audio": {"sample_rate": config.SAMPLE_RATE, "channels": 1,
                  "format": "16-bit PCM WAV; float sample = (short) / 32768f",
                  "clip_seconds": config.TEMPLATE_DURATION,
                  "chunk_samples": config.CHUNK_SAMPLES,
                  "chunks": config.MAX_CHUNKS},
        "features": {"file": "float32 little-endian, shape (chunks, frames, mels)",
                     "shape": [config.MAX_CHUNKS, 101, 80],
                     "stage": "80-bin log mel after sentence mean normalisation, "
                              "i.e. exactly what ECAPA receives; PyTorch fp32"},
        "policy": {"file": export_models.policy_path(export_models.SHIP_SEED).name,
                   "seed": export_models.SHIP_SEED,
                   "observation": ["mean of chunk scores heard",
                                   "latest chunk score",
                                   "std of scores heard, ddof 0, 0 for one chunk",
                                   "chunks heard / 5"],
                   "actions": ACTIONS,
                   "forced": "a request after chunk 5 is a reject"},
        "encoders": {p: path.name for p, path in quantize.VARIANTS.items()},
        "tolerances": {"embedding_cosine_min": 0.99,
                       "decision": "identical decision and chunks_used",
                       "min_logit_margin_at_selection": MIN_MARGIN},
        "templates": {p: {speaker_ids[s]: tables[p]["templates"][s].tolist()
                          for s in sorted(targets)} for p in quantize.VARIANTS},
        "clips": clips,
    }
    (OUT / "manifest.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(f"\nwrote {len(clips)} clips to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
