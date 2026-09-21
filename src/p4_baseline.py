"""Phase 4, part B: the baseline verifier.

    python -m src.p4_baseline
    python -m src.p4_baseline --recompute    ignore cached embeddings

WHAT THIS MEASURES
------------------
For each of the 30 enrolled speakers:

  1. TEMPLATE. Embed their 10 template utterances, average the vectors, and
     normalise. Averaging cancels the variation that is specific to any one
     utterance (this sentence, this breath) and keeps what is common to all of
     them, which is the speaker. One utterance would be a much noisier anchor.

  2. GENUINE SCORES. Cosine similarity between the template and each of their
     20 held-out utterances. These are the utterances the template has never
     seen, so this is what verification actually looks like: the user says
     something new.

  3. IMPOSTOR SCORES. Cosine similarity between that same template and all
     1000 utterances from the 50 impostor speakers, none of whom is enrolled.

  4. ERROR RATES. Sweep a threshold across the whole score range and compute
     FAR, FRR, EER, and FRR at fixed FAR. See metrics.py.

Everything is done at 5.0 s and again at 1.0 s using the SAME trial files, so
the two are a paired comparison and any difference is caused by duration alone.
The template is always built at 5 s: enrolment happens once under good
conditions, and it is verification that has to be short. That also matches
Phase 6, where 1 s chunks are scored against a fixed template.

NOTHING IS TRAINED HERE. The encoder is frozen; a template is an average, not a
fitted model.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from . import audio, config, encoder, metrics, p3_impostors, splits

BATCH_SIZE = 32

# Categorical palette, validated for colour-vision deficiency
# (blue/orange, worst-pair CVD dE 24.7, contrast >= 3:1 on a light surface).
# Colour is always paired with a second encoding (line style or hatch) so
# identity never depends on colour alone.
C_BLUE = "#2a78d6"
C_ORANGE = "#eb6834"
C_INK = "#0b0b0b"
C_MUTED = "#52514e"
C_GRID = "#d8d7d2"


# ---------------------------------------------------------------------------
# embedding, with a disk cache
# ---------------------------------------------------------------------------

def load_trimmed(path, seconds: float) -> np.ndarray:
    """First `seconds` of a file, as an exact-length waveform."""
    wav = audio.load_audio(path)
    n = int(seconds * config.SAMPLE_RATE)
    if len(wav) < n:
        raise ValueError(f"{path} is shorter than {seconds}s")
    return wav[:n]


def embed_files(enc, paths, seconds: float, tag: str,
                recompute: bool = False) -> np.ndarray:
    """Embed a list of files at a fixed duration, caching the result.

    The cache stores the exact file list alongside the embeddings and is
    discarded if that list changes, so a re-run after re-splitting can never
    silently score the new split with the old split's vectors.
    """
    cache_path = config.EMBED_DIR / f"p4_{tag}_{seconds:g}s.npz"
    rels = [str(p.relative_to(config.LIBRISPEECH_DIR)).replace("\\", "/") for p in paths]

    if cache_path.exists() and not recompute:
        cached = np.load(cache_path, allow_pickle=False)
        if list(cached["files"]) == rels:
            print(f"  {tag:<9} {seconds:g}s  {len(rels):5d} embeddings (cached)")
            return cached["emb"]
        print(f"  {tag:<9} {seconds:g}s  cache stale, recomputing")

    out = np.zeros((len(paths), config.EMBEDDING_DIM), dtype=np.float32)
    for start in range(0, len(paths), BATCH_SIZE):
        batch_paths = paths[start:start + BATCH_SIZE]
        waves = [load_trimmed(p, seconds) for p in batch_paths]
        out[start:start + len(waves)] = enc.embed_batch(waves)
        print(f"\r  {tag:<9} {seconds:g}s  {min(start + BATCH_SIZE, len(paths)):5d}"
              f"/{len(paths)}", end="", flush=True)
    print()

    config.EMBED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, files=np.array(rels), emb=out)
    return out


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------

def evaluate(enc, recompute: bool = False) -> dict:
    sp = splits.load_splits()
    manifest = p3_impostors.load_manifest()
    splits.assert_disjoint(sp, manifest)

    enrolled = splits.enrolled_speakers()
    speaker_ids = sorted(enrolled, key=int)

    impostor_paths = [config.LIBRISPEECH_DIR / rel
                      for e in manifest["speakers"].values() for rel in e["files"]]

    # Flat file lists, so everything is embedded in one batched pass.
    template_paths, template_owner = [], []
    genuine_paths, genuine_owner = [], []
    for spk in speaker_ids:
        for p in enrolled[spk]["template"]:
            template_paths.append(p)
            template_owner.append(spk)
        for p in enrolled[spk]["genuine"]:
            genuine_paths.append(p)
            genuine_owner.append(spk)

    template_owner = np.array(template_owner)
    genuine_owner = np.array(genuine_owner)

    print("\nembedding (frozen encoder, no training)")
    template_emb = embed_files(enc, template_paths, config.TEMPLATE_DURATION,
                               "template", recompute)

    results: dict[float, dict] = {}
    for duration in config.EVAL_DURATIONS:
        genuine_emb = embed_files(enc, genuine_paths, duration, "genuine", recompute)
        impostor_emb = embed_files(enc, impostor_paths, duration, "impostor", recompute)

        per_speaker = []
        all_genuine, all_impostor = [], []

        for spk in speaker_ids:
            # Template: mean of that speaker's template embeddings, re-normalised
            # so the result is a unit vector and the dot product is a cosine.
            tmpl = encoder.l2_normalise(
                template_emb[template_owner == spk].mean(axis=0)
            )
            g = encoder.cosine_similarity(genuine_emb[genuine_owner == spk], tmpl)
            i = encoder.cosine_similarity(impostor_emb, tmpl)

            rates = metrics.compute(g, i)
            ops = metrics.frr_at_far_table(rates, config.TARGET_FARS)

            per_speaker.append({
                "speaker": spk,
                "sex": enrolled[spk]["sex"],
                "rates": rates,
                "ops": ops,
                "genuine_mean": float(np.mean(g)),
                "impostor_mean": float(np.mean(i)),
            })
            all_genuine.append(g)
            all_impostor.append(i)

        pooled_g = np.concatenate(all_genuine)
        pooled_i = np.concatenate(all_impostor)
        pooled_rates = metrics.compute(pooled_g, pooled_i)
        # Resolution is limited by the number of DISTINCT impostor recordings,
        # not by the number of scores: pooling re-scores the same 1000
        # utterances against 30 templates.
        effective_far_floor = metrics.resolution_floor(len(impostor_paths))
        pooled_ops = metrics.frr_at_far_table(pooled_rates, config.TARGET_FARS,
                                              far_floor=effective_far_floor)

        results[duration] = {
            "per_speaker": per_speaker,
            "pooled_rates": pooled_rates,
            "pooled_ops": pooled_ops,
            "eers": np.array([r["rates"].eer for r in per_speaker]),
            "n_unique_impostor_utterances": len(impostor_paths),
        }

    return {"results": results, "speaker_ids": speaker_ids, "splits": sp,
            "manifest": manifest}


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------

def print_report(bundle: dict) -> None:
    results = bundle["results"]

    for duration, res in results.items():
        per = res["per_speaker"]
        eers = res["eers"]
        pooled = res["pooled_rates"]
        s = metrics.summarise(eers * 100.0)

        print("\n" + "=" * 70)
        print(f"RESULTS AT {duration:g} SECOND{'S' if duration != 1 else ''}")
        print("=" * 70)

        print(f"\nper-speaker EER across {s['n']} enrolled speakers (%)")
        print(f"  median   {s['median']:6.2f}      <- headline number")
        print(f"  IQR      {s['q1']:6.2f} to {s['q3']:.2f}   (spread {s['iqr']:.2f})")
        print(f"  mean     {s['mean']:6.2f} +/- {s['std']:.2f}")
        print(f"  range    {s['min']:6.2f} to {s['max']:.2f}")

        print(f"\nresolution floors")
        r0 = per[0]["rates"]
        n_uniq = res["n_unique_impostor_utterances"]
        print(f"  per speaker   FAR >= 1/{r0.n_impostor} = {r0.far_floor:.3%}   "
              f"FRR >= 1/{r0.n_genuine} = {r0.frr_floor:.2%}")
        print(f"  pooled        FAR >= 1/{n_uniq} = "
              f"{metrics.resolution_floor(n_uniq):.3%}   "
              f"FRR >= 1/{pooled.n_genuine} = {pooled.frr_floor:.3%}")
        print(f"  NOTE pooling gives {pooled.n_impostor} impostor SCORES but only "
              f"{n_uniq} distinct")
        print(f"       recordings -- the same audio re-scored against {s['n']} "
              f"templates. The naive")
        print(f"       floor 1/{pooled.n_impostor} = {pooled.far_floor:.4%} would "
              f"imply a precision that is not there,")
        print(f"       so the FAR table below is held to 1/{n_uniq} instead.")

        print(f"\nFRR at fixed FAR, pooled across all speakers")
        print(f"  {'target FAR':<12}{'FRR':>14}   {'threshold':>10}   achieved FAR")
        for op in res["pooled_ops"]:
            if op.measurable:
                print(f"  {op.target_far:<12.2%}{op.format_frr():>14}   "
                      f"{op.threshold:>10.4f}   {op.achieved_far:.4%}")
            else:
                print(f"  {op.target_far:<12.2%}{op.format_frr():>14}   "
                      f"{'-':>10}   {op.note}")

        print(f"\nFRR at fixed FAR, per speaker (median across speakers)")
        for k, target in enumerate(config.TARGET_FARS):
            vals = [p["ops"][k].frr for p in per if p["ops"][k].measurable]
            if not vals:
                print(f"  {target:<12.2%}{'unmeasurable':>14}   "
                      f"(below the per-speaker floor of {r0.far_floor:.3%})")
            else:
                arr = np.array(vals) * 100.0
                print(f"  {target:<12.2%}{np.median(arr):>13.2f}%   "
                      f"IQR {np.percentile(arr, 25):.2f} to {np.percentile(arr, 75):.2f}"
                      f"   ({len(vals)}/{len(per)} speakers measurable)")

    # -- the comparison that motivates the RL layer ------------------------
    if len(results) > 1:
        d_long, d_short = max(results), min(results)
        long_s = metrics.summarise(results[d_long]["eers"] * 100.0)
        short_s = metrics.summarise(results[d_short]["eers"] * 100.0)

        print("\n" + "=" * 70)
        print(f"THE DURATION GAP  ({d_long:g}s vs {d_short:g}s)")
        print("=" * 70)
        print(f"  median EER at {d_long:g}s   {long_s['median']:6.2f}%")
        print(f"  median EER at {d_short:g}s   {short_s['median']:6.2f}%")
        print(f"  cost of deciding on {d_short:g}s instead of {d_long:g}s:"
              f"  {short_s['median'] - long_s['median']:+.2f} points")
        if long_s["median"] > 0:
            print(f"  relative                            "
                  f"  {short_s['median'] / long_s['median']:.1f}x worse")
        print()
        print("  This gap is the reason the RL layer exists. One chunk is cheap")
        print("  but ambiguous; five are expensive but decisive. The policy's job")
        print("  is to spend the second, third or fourth chunk only when the first")
        print("  was not conclusive.")


# ---------------------------------------------------------------------------
# outputs
# ---------------------------------------------------------------------------

def write_tables(bundle: dict) -> None:
    results = bundle["results"]
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for duration, res in results.items():
        for p in res["per_speaker"]:
            row = {
                "duration_s": duration,
                "speaker": p["speaker"],
                "sex": p["sex"],
                "n_genuine": p["rates"].n_genuine,
                "n_impostor": p["rates"].n_impostor,
                "eer_pct": p["rates"].eer * 100.0,
                "eer_threshold": p["rates"].eer_threshold,
                "genuine_mean_score": p["genuine_mean"],
                "impostor_mean_score": p["impostor_mean"],
            }
            for op in p["ops"]:
                key = f"frr_at_far_{op.target_far:g}"
                row[key + "_pct"] = op.frr * 100.0 if op.measurable else np.nan
                row[key + "_measurable"] = op.measurable
            rows.append(row)
    per_speaker = pd.DataFrame(rows).sort_values(["duration_s", "speaker"])
    per_speaker.to_csv(config.TABLES_DIR / "p4_per_speaker.csv", index=False)

    summary_rows = []
    for duration, res in results.items():
        s = metrics.summarise(res["eers"] * 100.0)
        r0 = res["per_speaker"][0]["rates"]
        summary_rows.append({
            "duration_s": duration,
            "n_speakers": s["n"],
            "eer_median_pct": s["median"],
            "eer_q1_pct": s["q1"],
            "eer_q3_pct": s["q3"],
            "eer_iqr_pct": s["iqr"],
            "eer_mean_pct": s["mean"],
            "eer_std_pct": s["std"],
            "eer_min_pct": s["min"],
            "eer_max_pct": s["max"],
            "pooled_eer_pct": res["pooled_rates"].eer * 100.0,
            "per_speaker_far_floor": r0.far_floor,
            "per_speaker_frr_floor": r0.frr_floor,
            "pooled_far_floor_naive": res["pooled_rates"].far_floor,
            "n_unique_impostor_utterances": res["n_unique_impostor_utterances"],
        })
    pd.DataFrame(summary_rows).to_csv(config.TABLES_DIR / "p4_summary.csv", index=False)

    far_rows = []
    for duration, res in results.items():
        for op in res["pooled_ops"]:
            far_rows.append({
                "duration_s": duration,
                "scope": "pooled",
                "target_far": op.target_far,
                "measurable": op.measurable,
                "frr_pct": op.frr * 100.0 if op.measurable else np.nan,
                "threshold": op.threshold if op.measurable else np.nan,
                "achieved_far": op.achieved_far if op.measurable else np.nan,
                "note": op.note,
            })
        for k, target in enumerate(config.TARGET_FARS):
            vals = [p["ops"][k].frr for p in res["per_speaker"] if p["ops"][k].measurable]
            far_rows.append({
                "duration_s": duration,
                "scope": "per_speaker_median",
                "target_far": target,
                "measurable": bool(vals),
                "frr_pct": float(np.median(vals) * 100.0) if vals else np.nan,
                "threshold": np.nan,
                "achieved_far": np.nan,
                "note": f"{len(vals)}/{len(res['per_speaker'])} speakers measurable",
            })
    pd.DataFrame(far_rows).to_csv(config.TABLES_DIR / "p4_frr_at_far.csv", index=False)

    print(f"\nwrote {config.TABLES_DIR / 'p4_per_speaker.csv'}")
    print(f"wrote {config.TABLES_DIR / 'p4_summary.csv'}")
    print(f"wrote {config.TABLES_DIR / 'p4_frr_at_far.csv'}")


def _style_axes(ax) -> None:
    """Recessive grid and axes, so the data is the loudest thing on the page."""
    ax.set_facecolor("white")
    ax.grid(True, color=C_GRID, linewidth=0.6, alpha=0.9)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(C_GRID)
    ax.tick_params(colors=C_MUTED, labelsize=9)
    ax.xaxis.label.set_color(C_MUTED)
    ax.yaxis.label.set_color(C_MUTED)


def write_figures(bundle: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")   # no GUI, write straight to file
    import matplotlib.pyplot as plt

    results = bundle["results"]
    durations = sorted(results, reverse=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # -- figure 1: score distributions -----------------------------------
    fig, axes = plt.subplots(1, len(durations), figsize=(11, 4.2), sharex=True,
                             sharey=True, facecolor="white")
    axes = np.atleast_1d(axes)
    for ax, duration in zip(axes, durations):
        res = results[duration]
        g = res["pooled_rates"].genuine_scores
        i = res["pooled_rates"].impostor_scores
        bins = np.linspace(-0.4, 1.0, 60)
        ax.hist(i, bins=bins, density=True, color=C_ORANGE, alpha=0.75,
                label=f"impostor (n={len(i):,})", edgecolor="white", linewidth=0.4)
        ax.hist(g, bins=bins, density=True, color=C_BLUE, alpha=0.75,
                hatch="///", label=f"genuine (n={len(g):,})",
                edgecolor="white", linewidth=0.4)
        ax.axvline(res["pooled_rates"].eer_threshold, color=C_INK,
                   linewidth=1.2, linestyle=":")
        ax.annotate(f"EER threshold\n{res['pooled_rates'].eer_threshold:.3f}",
                    xy=(res["pooled_rates"].eer_threshold, ax.get_ylim()[1] * 0.82),
                    xytext=(6, 0), textcoords="offset points",
                    fontsize=8, color=C_MUTED, va="top")
        ax.set_title(f"{duration:g} s of audio", fontsize=11, color=C_INK)
        ax.set_xlabel("cosine similarity to template")
        _style_axes(ax)
    axes[0].set_ylabel("density")
    axes[0].legend(frameon=False, fontsize=9, labelcolor=C_MUTED, loc="upper left")
    fig.suptitle("Score distributions: genuine vs impostor", fontsize=13,
                 color=C_INK, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(config.FIGURES_DIR / "p4_score_distributions.png", dpi=160,
                facecolor="white")
    plt.close(fig)

    # -- figure 2: DET curves --------------------------------------------
    # Pooled curves only. Per-speaker DET curves are deliberately NOT drawn:
    # with 20 genuine trials each, per-speaker FRR moves in steps of 5%, so
    # those curves are mostly quantisation staircase rather than signal. The
    # between-speaker spread is shown honestly in the EER box plot instead.
    fig, ax = plt.subplots(figsize=(6.6, 5.4), facecolor="white")
    styles = {durations[0]: (C_BLUE, "-"), durations[-1]: (C_ORANGE, "--")}
    ax.plot([1e-3, 100], [1e-3, 100], color=C_MUTED, linewidth=0.8,
            linestyle=":", alpha=0.6, zorder=1)
    ax.annotate("EER line (FAR = FRR)", xy=(28, 28), xytext=(2, 5),
                textcoords="offset points", fontsize=8, color=C_MUTED,
                rotation=45, rotation_mode="anchor")
    for duration in durations:
        colour, dash = styles[duration]
        r = results[duration]["pooled_rates"]
        ax.plot(r.far * 100, r.frr * 100, color=colour, linewidth=2.0,
                linestyle=dash, zorder=3,
                label=f"{duration:g} s  (pooled EER {r.eer*100:.2f}%)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.05, 100)
    ax.set_ylim(0.05, 100)
    ax.set_xlabel("false accept rate (%)  — letting the wrong person in")
    ax.set_ylabel("false reject rate (%)  — locking the right person out")
    ax.set_title(f"DET curves, pooled across {len(results[durations[0]]['per_speaker'])}"
                 f" enrolled speakers", fontsize=12, color=C_INK, loc="left")
    # Legend below the axes: every corner of a DET plot is occupied by either
    # a curve or the diagonal.
    ax.legend(frameon=False, fontsize=9, labelcolor=C_MUTED, ncol=2,
              loc="upper center", bbox_to_anchor=(0.5, -0.13))
    _style_axes(ax)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "p4_det_curves.png", dpi=160, facecolor="white")
    plt.close(fig)

    # -- figure 3: per-speaker EER distribution --------------------------
    fig, ax = plt.subplots(figsize=(6.4, 4.8), facecolor="white")
    data = [results[d]["eers"] * 100.0 for d in durations]
    colours = [C_BLUE, C_ORANGE][:len(durations)]

    bp = ax.boxplot(data, widths=0.45, patch_artist=True, showfliers=False,
                    medianprops=dict(color=C_INK, linewidth=1.6),
                    whiskerprops=dict(color=C_MUTED, linewidth=1.0),
                    capprops=dict(color=C_MUTED, linewidth=1.0),
                    boxprops=dict(linewidth=0))
    for patch, colour in zip(bp["boxes"], colours):
        patch.set_facecolor(colour)
        patch.set_alpha(0.35)

    rng = np.random.default_rng(config.SEED)
    for k, (values, colour) in enumerate(zip(data, colours), start=1):
        jitter = rng.uniform(-0.10, 0.10, size=values.size)
        ax.scatter(np.full(values.size, k) + jitter, values, s=26,
                   color=colour, alpha=0.85, edgecolor="white", linewidth=0.6,
                   zorder=3)

    # Labels go ABOVE each column's highest point, never beside the median --
    # a horizontal offset lands inside the box whenever the box is wide.
    top = max(float(np.max(v)) for v in data)
    for k, (d, values) in enumerate(zip(durations, data), start=1):
        ax.annotate(f"median {np.median(values):.2f}%",
                    xy=(k, float(np.max(values))), xytext=(0, 12),
                    textcoords="offset points", fontsize=9, color=C_MUTED,
                    ha="center", va="bottom")

    ax.set_xticks(range(1, len(durations) + 1))
    ax.set_xticklabels([f"{d:g} s" for d in durations])
    ax.set_ylabel("equal error rate (%)")
    ax.set_xlabel("audio available to the decision")
    ax.set_title(f"Per-speaker EER across {len(data[0])} enrolled speakers",
                 fontsize=12, color=C_INK, loc="left")
    ax.set_ylim(0, top * 1.22 + 0.5)
    _style_axes(ax)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "p4_eer_distribution.png", dpi=160,
                facecolor="white")
    plt.close(fig)

    for name in ("p4_score_distributions", "p4_det_curves", "p4_eer_distribution"):
        print(f"wrote {config.FIGURES_DIR / (name + '.png')}")


# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Baseline verifier: FAR/FRR/EER.")
    parser.add_argument("--recompute", action="store_true",
                        help="ignore cached embeddings and re-embed everything")
    args = parser.parse_args(argv)

    config.ensure_dirs()
    config.set_seeds()

    print("=" * 70)
    print("PHASE 4B: BASELINE VERIFIER")
    print("=" * 70)

    enc = encoder.FrozenSpeakerEncoder()
    trainable = enc.n_parameters(trainable_only=True)
    print(f"encoder        {enc.n_parameters():,} parameters, {trainable} trainable")
    assert trainable == 0, "encoder is not frozen"

    bundle = evaluate(enc, recompute=args.recompute)
    print_report(bundle)
    write_tables(bundle)
    write_figures(bundle)

    print("\n" + "=" * 70)
    print("PHASE 4B COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
