"""Phase 10 E1: build an extended held-out LibriSpeech pool (no training).

    python -m src.p10_build_pool

Enrolled held-out speakers = the 10 original held-out dev-clean speakers
(their stored Phase 5 templates and genuine chunk scores are reused) plus new
train-clean-100 speakers that were never enrolled, never impostors and never
used in training. All 10 dev-clean speakers not enrolled in Phase 4a are
already in the 50-speaker impostor pool, so every new enrolled speaker comes
from train-clean-100. Sex-balanced overall.

Impostors = the 15 original held-out impostor speakers (300 utterances, chunk
embeddings reused from the Phase 5 cache) plus extra unused train-clean-100
speakers, disjoint from every enrolled speaker.

Protocol as Phase 4a/5: 30 utterances >= 5 s per new enrolled speaker, 10 for
the template (one 5 s embedding each, averaged, L2-normalised), 20 genuine
trials; each trial = 5 non-overlapping 1 s chunk embeddings scored by cosine
against the template. Output: data/embeddings/p10_pool.npz (+ p10_pool.json).
"""

from __future__ import annotations

import json
import random
import sys
import time

from . import config  # noqa: F401  sets HF_HOME / TORCH_HOME on F: first
import numpy as np
import torch.onnx  # noqa: F401  must load before speechbrain

from . import audio, encoder, p3_impostors, p5_chunks, p6_env

SEED_P10 = config.SEED + 10          # 1347, new seed, not used by any earlier phase
N_HELDOUT_TOTAL = int(sys.argv[1]) if len(sys.argv) > 1 else 50
N_EXTRA_IMPOSTOR_SPK = int(sys.argv[2]) if len(sys.argv) > 2 else 25
OUT = config.EMBED_DIR / "p10_pool.npz"
OUT_META = config.EMBED_DIR / "p10_pool.json"
BATCH = 32


def main() -> int:
    t0 = time.perf_counter()
    rng = random.Random(SEED_P10)
    meta = p3_impostors.read_speaker_metadata()
    durations = json.loads((config.DATA_DIR / "librispeech_durations.json").read_text())
    manifest = p3_impostors.load_manifest()
    splits = json.loads(config.SPLITS_PATH.read_text())

    scores = p5_chunks.load_scores()
    split = p6_env.build_rl_split(scores, save=False)
    orig_ids = [scores["speakers"][i] for i in split.eval_speakers]

    used = set(manifest["speakers"]) | set(splits["enrolled"])
    assert len(used) == 80, len(used)

    by_spk: dict[str, list[str]] = {}
    for rel, d in durations.items():
        parts = rel.split("/")
        if parts[1] == "train-clean-100" and d >= config.MIN_UTTERANCE_SECONDS:
            by_spk.setdefault(parts[2], []).append(rel)
    for v in by_spk.values():
        v.sort()
    free = sorted((s for s in by_spk if s not in used), key=int)
    print(f"train-clean-100 speakers unused so far: {len(free)}")

    # -- new enrolled speakers, so that the whole held-out pool is sex-balanced
    need_n = N_HELDOUT_TOTAL - len(orig_ids)
    orig_sex = [meta[s]["sex"] for s in orig_ids]
    tgt_m = N_HELDOUT_TOTAL // 2 - orig_sex.count("M")
    tgt_f = need_n - tgt_m
    elig = [s for s in free if len(by_spk[s]) >= 30]
    males = [s for s in elig if meta[s]["sex"] == "M"]
    females = [s for s in elig if meta[s]["sex"] == "F"]
    new_ids = sorted(rng.sample(males, tgt_m) + rng.sample(females, tgt_f), key=int)
    print(f"original held-out sexes M{orig_sex.count('M')} F{orig_sex.count('F')}; "
          f"new: {tgt_m} M + {tgt_f} F from {len(elig)} eligible")

    new_template, new_genuine = {}, {}
    for s in new_ids:
        picked = rng.sample(by_spk[s], 30)
        new_template[s] = sorted(picked[:10])
        new_genuine[s] = sorted(picked[10:])

    # -- extra impostor speakers, disjoint from everything above
    orig_imp_files = [str(f) for f in np.load(p5_chunks.CHUNK_CACHE["impostor"])["files"]]
    orig_imp_files = [orig_imp_files[i] for i in split.eval_impostors]
    orig_imp_spk = sorted({f.split("/")[2] for f in orig_imp_files}, key=int)
    rest = [s for s in free if s not in new_ids and len(by_spk[s]) >= 20]
    imp_sex = [meta[s]["sex"] for s in orig_imp_spk]
    total_imp = len(orig_imp_spk) + N_EXTRA_IMPOSTOR_SPK
    xm = max(0, total_imp // 2 - imp_sex.count("M"))
    xf = N_EXTRA_IMPOSTOR_SPK - xm
    rm = [s for s in rest if meta[s]["sex"] == "M"]
    rf = [s for s in rest if meta[s]["sex"] == "F"]
    extra_imp = sorted(rng.sample(rm, xm) + rng.sample(rf, xf), key=int)
    extra_files = []
    for s in extra_imp:
        extra_files += sorted(rng.sample(by_spk[s], 20))
    assert not set(extra_imp) & set(new_ids) and not set(extra_imp) & used
    assert not set(new_ids) & used
    print(f"impostors: {len(orig_imp_spk)} original held-out (M{imp_sex.count('M')}) + "
          f"{len(extra_imp)} extra ({xm} M, {xf} F)")

    # -- embed
    enc = encoder.FrozenSpeakerEncoder(verbose=True)
    root = config.LIBRISPEECH_DIR

    def embed5(rels):
        out = []
        for i in range(0, len(rels), BATCH):
            w = [audio.load_audio(root / r, max_seconds=5.0)[:5 * config.SAMPLE_RATE]
                 for r in rels[i:i + BATCH]]
            assert all(len(x) == 5 * config.SAMPLE_RATE for x in w)
            out.append(enc.embed_batch(w))
            print(f"\r  template {i + len(w)}/{len(rels)}  {time.perf_counter() - t0:.0f}s",
                  end="", flush=True)
        print()
        return np.concatenate(out)

    def embed_chunks(rels, tag):
        per = max(1, BATCH // config.MAX_CHUNKS)
        out = np.zeros((len(rels), config.MAX_CHUNKS, config.EMBEDDING_DIM), np.float32)
        for i in range(0, len(rels), per):
            flat = []
            for r in rels[i:i + per]:
                flat.extend(p5_chunks.chunks_of(root / r))
            out[i:i + per] = enc.embed_batch(flat).reshape(-1, config.MAX_CHUNKS, config.EMBEDDING_DIM)
            print(f"\r  {tag} {min(i + per, len(rels))}/{len(rels)}  {time.perf_counter() - t0:.0f}s",
                  end="", flush=True)
        print()
        return out

    tmpl_rels = [r for s in new_ids for r in new_template[s]]
    t_emb = embed5(tmpl_rels).reshape(len(new_ids), 10, -1)
    new_templates = encoder.l2_normalise(t_emb.mean(axis=1)).astype(np.float32)
    gen_rels = [r for s in new_ids for r in new_genuine[s]]
    g_emb = embed_chunks(gen_rels, "genuine").reshape(len(new_ids), 20, config.MAX_CHUNKS, -1)
    x_emb = embed_chunks(extra_files, "extra impostors")

    orig_imp_emb = np.load(p5_chunks.CHUNK_CACHE["impostor"])["emb"][split.eval_impostors]
    imp_emb = np.concatenate([orig_imp_emb, x_emb])                 # (800, 5, 192)
    imp_files = orig_imp_files + extra_files
    imp_spk = np.array([f.split("/")[2] for f in imp_files])

    # -- scores
    all_ids = orig_ids + new_ids
    templates = np.concatenate([scores["templates"][split.eval_speakers], new_templates])
    genuine = np.concatenate([scores["genuine_scores"][split.eval_speakers],
                              np.einsum("snkd,sd->snk", g_emb, new_templates)]).astype(np.float32)
    impostor = np.einsum("nkd,sd->snk", imp_emb, templates).astype(np.float32)
    # the original impostor block must reproduce the stored Phase 5 scores
    assert np.allclose(impostor[:10, :300],
                       scores["impostor_scores"][split.eval_speakers][:, split.eval_impostors], atol=1e-5)

    np.savez_compressed(OUT, speakers=np.array(all_ids), templates=templates,
                        genuine_scores=genuine, impostor_scores=impostor,
                        impostor_files=np.array(imp_files), impostor_speaker=imp_spk,
                        is_original=np.array([True] * len(orig_ids) + [False] * len(new_ids)))
    OUT_META.write_text(json.dumps({
        "seed": SEED_P10, "original_heldout": orig_ids, "new_enrolled": new_ids,
        "sex": {s: meta[s]["sex"] for s in all_ids},
        "new_template_files": new_template, "new_genuine_files": new_genuine,
        "original_heldout_impostor_speakers": orig_imp_spk, "extra_impostor_speakers": extra_imp,
        "impostor_sex": {s: meta[s]["sex"] for s in orig_imp_spk + extra_imp},
        "n_impostor_utterances": len(imp_files), "minutes": (time.perf_counter() - t0) / 60,
    }, indent=1), encoding="utf-8")
    print(f"saved {OUT}  genuine {genuine.shape}  impostor {impostor.shape}  "
          f"{(time.perf_counter() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
