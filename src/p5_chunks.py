"""Phase 5: precompute per-chunk embeddings and the score tables.

    python -m src.p5_chunks
    python -m src.p5_chunks --recompute

WHY PRECOMPUTE
--------------
The RL policy in Phase 6-7 sees one verification attempt as an EPISODE: it is
handed one 1-second chunk at a time and decides whether to accept, reject, or
pay for another chunk. PPO needs on the order of 100,000 timesteps of that, and
each timestep would otherwise mean an encoder forward pass. At roughly 0.1 s
per chunk on CPU that is about three hours of pure encoder time per training
run, times three seeds, and the encoder would be recomputing the SAME
embeddings over and over because episodes are resampled from a fixed set of
utterances.

Since the encoder is frozen, a chunk's embedding never changes. So we compute
each one exactly once here, and further collapse them to the only thing the
environment actually reads: the cosine score of each chunk against the enrolled
speaker's template. The environment then becomes a table lookup, and training
drops from hours to minutes.

WHAT IS STORED
--------------
    templates         (30, 192)          one per enrolled speaker, built at 5 s
    genuine_scores    (30, 20, 5)        speaker x their held-out utterance x chunk
    impostor_scores   (30, 1000, 5)      speaker x impostor utterance x chunk

Every score is a cosine similarity in [-1, 1]. An episode for enrolled speaker
s is one row of one of those tables: five numbers, revealed left to right.

A NOTE ON WHAT THE RL LAYER CAN AND CANNOT REACH
------------------------------------------------
Phase 4 measured 5-second performance using ONE embedding of 5 seconds of
audio. The RL agent never gets that. It gets five separate 1-second embeddings
and can only combine their SCORES. Averaging five noisy scores is not the same
as embedding five seconds at once, and is generally worse, because the encoder
pools over the whole utterance and short crops lose that context.

So the honest ceiling for Phase 7's "fixed threshold on all chunks" baseline is
the 5-chunk running mean measured here, NOT the Phase 4 5-second number. This
script measures both so the comparison in Phase 7 is against the right target.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json

import numpy as np
import pandas as pd

from . import audio, config, encoder, metrics, p3_impostors, p4_baseline, splits

CHUNK_CACHE = {
    "genuine": config.EMBED_DIR / "p5_chunks_genuine.npz",
    "impostor": config.EMBED_DIR / "p5_chunks_impostor.npz",
}
SCORES_PATH = config.EMBED_DIR / "p5_scores.npz"
META_PATH = config.EMBED_DIR / "p5_meta.json"


# ---------------------------------------------------------------------------
# chunk embedding
# ---------------------------------------------------------------------------

def chunks_of(path) -> list[np.ndarray]:
    """The first MAX_CHUNKS one-second chunks of a file, no overlap.

    Decodes only the seconds it needs. Raises if the file cannot supply a full
    set -- every file reaching this point was filtered to >= 5 s in Phase 3/4a,
    so a short file here means the splits and the audio have diverged.
    """
    needed = config.MAX_CHUNKS * config.CHUNK_SECONDS
    wav = audio.load_audio(path, max_seconds=needed)
    chunks = audio.chunk_waveform(wav)
    if len(chunks) != config.MAX_CHUNKS:
        raise ValueError(
            f"{path} yielded {len(chunks)} chunks, expected {config.MAX_CHUNKS}. "
            "Re-run: python -m src.splits"
        )
    return chunks


def embed_chunks(enc, paths, tag: str, recompute: bool = False) -> np.ndarray:
    """Embed every chunk of every file. Returns (n_files, MAX_CHUNKS, 192)."""
    cache_path = CHUNK_CACHE[tag]
    rels = [str(p.relative_to(config.LIBRISPEECH_DIR)).replace("\\", "/") for p in paths]

    if cache_path.exists() and not recompute:
        cached = np.load(cache_path, allow_pickle=False)
        if list(cached["files"]) == rels:
            print(f"  {tag:<9} {len(rels):5d} files x {config.MAX_CHUNKS} chunks (cached)")
            return cached["emb"]
        print(f"  {tag:<9} cache stale, recomputing")

    out = np.zeros((len(paths), config.MAX_CHUNKS, config.EMBEDDING_DIM),
                   dtype=np.float32)

    # Batch across files: each file gives MAX_CHUNKS equal-length waveforms, so
    # a batch of B files is B*MAX_CHUNKS chunks the encoder can process at once.
    files_per_batch = max(1, p4_baseline.BATCH_SIZE // config.MAX_CHUNKS)
    for start in range(0, len(paths), files_per_batch):
        batch_paths = paths[start:start + files_per_batch]
        flat: list[np.ndarray] = []
        for p in batch_paths:
            flat.extend(chunks_of(p))
        emb = enc.embed_batch(flat)
        out[start:start + len(batch_paths)] = emb.reshape(
            len(batch_paths), config.MAX_CHUNKS, config.EMBEDDING_DIM
        )
        done = min(start + files_per_batch, len(paths))
        print(f"\r  {tag:<9} {done:5d}/{len(paths)} files", end="", flush=True)
    print()

    config.EMBED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, files=np.array(rels), emb=out)
    return out


# ---------------------------------------------------------------------------
# building the score tables
# ---------------------------------------------------------------------------

def build(enc, recompute: bool = False) -> dict:
    sp = splits.load_splits()
    manifest = p3_impostors.load_manifest()
    splits.assert_disjoint(sp, manifest)

    enrolled = splits.enrolled_speakers()
    speaker_ids = sorted(enrolled, key=int)

    impostor_paths = [config.LIBRISPEECH_DIR / rel
                      for e in manifest["speakers"].values() for rel in e["files"]]

    genuine_paths, genuine_owner = [], []
    template_paths, template_owner = [], []
    for spk in speaker_ids:
        for p in enrolled[spk]["genuine"]:
            genuine_paths.append(p)
            genuine_owner.append(spk)
        for p in enrolled[spk]["template"]:
            template_paths.append(p)
            template_owner.append(spk)
    genuine_owner = np.array(genuine_owner)
    template_owner = np.array(template_owner)

    print("\ntemplates (5 s utterance embeddings, reused from Phase 4 cache)")
    template_emb = p4_baseline.embed_files(
        enc, template_paths, config.TEMPLATE_DURATION, "template", recompute
    )
    templates = np.stack([
        encoder.l2_normalise(template_emb[template_owner == spk].mean(axis=0))
        for spk in speaker_ids
    ]).astype(np.float32)

    print(f"\nchunk embeddings ({config.CHUNK_SECONDS:g} s, no overlap, "
          f"max {config.MAX_CHUNKS} per utterance)")
    genuine_chunks = embed_chunks(enc, genuine_paths, "genuine", recompute)
    impostor_chunks = embed_chunks(enc, impostor_paths, "impostor", recompute)

    # -- collapse to scores ------------------------------------------------
    # templates is (S, 192); chunks are (N, K, 192). Scoring every chunk
    # against every template is one matrix multiply per set.
    n_spk = len(speaker_ids)

    genuine_scores = np.zeros((n_spk, config.N_GENUINE_TRIALS, config.MAX_CHUNKS),
                              dtype=np.float32)
    for si, spk in enumerate(speaker_ids):
        mine = genuine_chunks[genuine_owner == spk]           # (20, K, 192)
        genuine_scores[si] = mine @ templates[si]             # (20, K)

    # (S, N, K): every impostor utterance scored against every template.
    impostor_scores = np.einsum("nkd,sd->snk", impostor_chunks, templates,
                                dtype=np.float32)

    np.savez_compressed(
        SCORES_PATH,
        speakers=np.array(speaker_ids),
        templates=templates,
        genuine_scores=genuine_scores,
        impostor_scores=impostor_scores,
    )

    meta = {
        "created": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "chunk_seconds": config.CHUNK_SECONDS,
        "chunk_overlap": config.CHUNK_OVERLAP,
        "max_chunks": config.MAX_CHUNKS,
        "template_duration": config.TEMPLATE_DURATION,
        "n_enrolled_speakers": n_spk,
        "n_genuine_per_speaker": config.N_GENUINE_TRIALS,
        "n_impostor_utterances": len(impostor_paths),
        "genuine_scores_shape": list(genuine_scores.shape),
        "impostor_scores_shape": list(impostor_scores.shape),
        "n_chunk_embeddings": int(genuine_chunks.size // config.EMBEDDING_DIM
                                  + impostor_chunks.size // config.EMBEDDING_DIM),
    }
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "speaker_ids": speaker_ids,
        "templates": templates,
        "genuine_scores": genuine_scores,
        "impostor_scores": impostor_scores,
        "meta": meta,
    }


def load_scores() -> dict:
    """Load the precomputed tables. Phase 6's environment reads these."""
    if not SCORES_PATH.exists():
        raise FileNotFoundError(
            f"{SCORES_PATH} not found. Run: python -m src.p5_chunks"
        )
    data = np.load(SCORES_PATH, allow_pickle=False)
    return {
        "speakers": [str(s) for s in data["speakers"]],
        "templates": data["templates"],
        "genuine_scores": data["genuine_scores"],
        "impostor_scores": data["impostor_scores"],
    }


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------

def report(bundle: dict) -> pd.DataFrame:
    g = bundle["genuine_scores"]     # (S, 20, K)
    i = bundle["impostor_scores"]    # (S, 1000, K)
    speaker_ids = bundle["speaker_ids"]
    n_spk, _, n_chunks = g.shape

    print("\n" + "=" * 70)
    print("CHUNK POSITION CHECK")
    print("=" * 70)
    print("Mean score by chunk position. These should be roughly flat: a strong")
    print("trend would mean position leaks information the agent could exploit")
    print("instead of listening to the voice.\n")
    print(f"  {'chunk':<8}{'genuine':>10}{'impostor':>11}{'gap':>9}")
    for k in range(n_chunks):
        gm, im = float(g[:, :, k].mean()), float(i[:, :, k].mean())
        print(f"  {k + 1:<8}{gm:>10.4f}{im:>11.4f}{gm - im:>9.4f}")

    # -- the number Phase 7 needs -----------------------------------------
    print("\n" + "=" * 70)
    print("EER BY NUMBER OF CHUNKS CONSUMED (running mean of chunk scores)")
    print("=" * 70)
    print("This is what a fixed threshold achieves if it always listens to")
    print("exactly k chunks. It sets the target the RL policy has to beat:")
    print("match the k=5 accuracy while spending fewer than 5 chunks.\n")

    rows = []
    print(f"  {'chunks':<9}{'median EER':>12}{'IQR':>18}{'pooled EER':>13}")
    for k in range(1, n_chunks + 1):
        g_run = g[:, :, :k].mean(axis=2)      # (S, 20)
        i_run = i[:, :, :k].mean(axis=2)      # (S, 1000)

        per_speaker_eer = np.array([
            metrics.compute(g_run[s], i_run[s]).eer for s in range(n_spk)
        ])
        pooled = metrics.compute(g_run.ravel(), i_run.ravel())
        s = metrics.summarise(per_speaker_eer * 100.0)

        iqr = f"{s['q1']:.2f}-{s['q3']:.2f}"
        print(f"  {k:<9}{s['median']:>11.2f}%{iqr:>18}{pooled.eer * 100:>12.2f}%")

        row = {
            "chunks": k,
            "seconds": k * config.CHUNK_SECONDS,
            "eer_median_pct": s["median"],
            "eer_q1_pct": s["q1"],
            "eer_q3_pct": s["q3"],
            "eer_max_pct": s["max"],
            "pooled_eer_pct": pooled.eer * 100.0,
        }
        for op in metrics.frr_at_far_table(pooled, config.TARGET_FARS,
                                           far_floor=metrics.resolution_floor(i.shape[1])):
            key = f"frr_at_far_{op.target_far:g}_pct"
            row[key] = op.frr * 100.0 if op.measurable else np.nan
        rows.append(row)

    table = pd.DataFrame(rows)
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.TABLES_DIR / "p5_eer_by_chunks.csv", index=False)
    print(f"\nwrote {config.TABLES_DIR / 'p5_eer_by_chunks.csv'}")
    return table


def compare_with_phase4(table: pd.DataFrame) -> None:
    """The ceiling correction that Phase 7's comparison depends on."""
    p4_path = config.TABLES_DIR / "p4_summary.csv"
    if not p4_path.exists():
        return

    p4 = pd.read_csv(p4_path)
    five = p4[p4.duration_s == 5.0].iloc[0]
    one = p4[p4.duration_s == 1.0].iloc[0]
    k5 = table[table.chunks == config.MAX_CHUNKS].iloc[0]
    k1 = table[table.chunks == 1].iloc[0]

    print("\n" + "=" * 70)
    print("CEILING CORRECTION FOR PHASE 7")
    print("=" * 70)
    print("  Phase 4 measured 5 s as ONE embedding of 5 s of audio.")
    print("  The RL agent instead averages the SCORES of five 1 s embeddings.")
    print("  Those are not the same operation, so they do not give the same EER.\n")
    print(f"  {'':<34}{'median':>10}{'pooled':>10}")
    print(f"  {'one 5 s embedding (Phase 4)':<34}"
          f"{five.eer_median_pct:>9.2f}%{five.pooled_eer_pct:>9.2f}%")
    print(f"  {'mean of 5 x 1 s scores (Phase 5)':<34}"
          f"{k5.eer_median_pct:>9.2f}%{k5.pooled_eer_pct:>9.2f}%")
    print(f"  {'one 1 s embedding (Phase 4)':<34}"
          f"{one.eer_median_pct:>9.2f}%{one.pooled_eer_pct:>9.2f}%")
    print(f"  {'one 1 s chunk (Phase 5, k=1)':<34}"
          f"{k1.eer_median_pct:>9.2f}%{k1.pooled_eer_pct:>9.2f}%")
    print()
    delta = k5.pooled_eer_pct - five.pooled_eer_pct
    print(f"  Chunk-averaging costs {delta:+.2f} points of pooled EER against a")
    print(f"  single 5 s embedding. Phase 7's 'all chunks' baseline must be")
    print(f"  compared against {k5.pooled_eer_pct:.2f}%, not {five.pooled_eer_pct:.2f}%,")
    print(f"  or the RL policy will be measured against a target it cannot reach.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Precompute chunk embeddings and scores.")
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args(argv)

    config.ensure_dirs()
    config.set_seeds()

    print("=" * 70)
    print("PHASE 5: CHUNK EMBEDDING PRECOMPUTATION")
    print("=" * 70)

    enc = encoder.FrozenSpeakerEncoder()
    assert enc.n_parameters(trainable_only=True) == 0, "encoder is not frozen"

    bundle = build(enc, recompute=args.recompute)
    m = bundle["meta"]
    print(f"\nstored  templates        {tuple(bundle['templates'].shape)}")
    print(f"        genuine_scores   {tuple(bundle['genuine_scores'].shape)}"
          f"   (speaker x utterance x chunk)")
    print(f"        impostor_scores  {tuple(bundle['impostor_scores'].shape)}")
    print(f"        {m['n_chunk_embeddings']:,} chunk embeddings")
    print(f"        {SCORES_PATH}")

    table = report(bundle)
    compare_with_phase4(table)

    print("\n" + "=" * 70)
    print("PHASE 5 COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
