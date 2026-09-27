"""Phase 5: does noise reduction help verification in noise? (PRD Phase 5 step 4)

    python -m deploy.noise_eval             (run deploy.evaluate_precision first)

WHAT IS MEASURED
----------------
The Phase 1 step 6 evaluation, repeated with noise. Every genuine and impostor
utterance has noise from the DEMAND corpus added at a set signal-to-noise
ratio, and the score tables are rebuilt with the shipping encoder (fp16 ONNX,
one input at a time, as on the device). From each table:

    EER            pooled over all 30 speakers, after 1 chunk and after the
                   5-chunk running mean
    PPO            the shipping policy (seed 11) on the 3,200-episode held-out
                   pool: balanced accuracy, FAR, FRR, mean seconds used
    hand-tuned     the hysteresis rule the thesis compares against, same pool

for each noise option:

    none           no noise reduction
    wiener         the app's filter, deploy/noise.py (also in Java on the
                   device), applied to each one-second chunk on its own and
                   to each five-second enrolment clip, exactly as the app does

and each condition: clean, then 20, 10 and 5 dB SNR.

Android's built-in NoiseSuppressor is not in this table and cannot be: it is
an audio effect attached to a live microphone session, not a function that
can be given a recording. It is measured on the device instead (availability
and latency).

THE NOISE
---------
Six DEMAND environments (CC BY 4.0), one per category: DKITCHEN, OOFFICE,
PCAFETER, STRAFFIC, TCAR, NPARK; microphone channel 1, 16 kHz, five minutes
each. Each utterance's environment and the five-second stretch taken from it
are fixed by a checksum of its file name, so every option and every SNR sees
exactly the same noise, and the per-environment breakdown comes from the same
runs. Enrolment templates are recorded clean (people enrol somewhere quiet);
with the filter on they are filtered too, because the app would do that.

The chunk scores are NOT passed through the app's speech check here, as in
the research evaluation: every chunk is scored, so the numbers compare
directly with Phases 5-7.
"""

from __future__ import annotations

import torch  # noqa: F401  imported before speechbrain via src, see export_encoder.py

import json
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from src import (config, encoder, metrics, p3_impostors, p4_baseline, p5_chunks,
                 p6_env, policies, splits)
from deploy import evaluate_precision as ev
from deploy import export_baselines, noise, quantize

NOISE_DIR = config.DATA_DIR / "noise" / "demand"
ENVIRONMENTS = ("DKITCHEN", "OOFFICE", "PCAFETER", "STRAFFIC", "TCAR", "NPARK")
SNRS = (None, 20, 10, 5)                     # None = clean
OPTIONS = ("none", "wiener")
PRECISION = "fp16"
TABLE = config.TABLES_DIR / "deploy_noise_eval.csv"
ENV_TABLE = config.TABLES_DIR / "deploy_noise_by_environment.csv"
REF = config.ROOT / "deploy" / "reference" / "noise_eval.json"


def load_noise() -> dict[str, np.ndarray]:
    out = {}
    for e in ENVIRONMENTS:
        wav, sr = sf.read(str(NOISE_DIR / f"{e}_ch01.wav"), dtype="float32")
        assert sr == config.SAMPLE_RATE, f"{e} is {sr} Hz"
        out[e] = wav
    return out


def assignment(path: Path) -> tuple[str, int]:
    """(environment, start sample) for an utterance, fixed by its file name."""
    seed = zlib.crc32(ev.rel(path).encode())
    env = ENVIRONMENTS[seed % len(ENVIRONMENTS)]
    return env, seed


class Condition:
    def __init__(self, option: str, snr, noises: dict[str, np.ndarray]) -> None:
        self.option, self.snr, self.noises = option, snr, noises

    @property
    def label(self) -> str:
        # Clean with no filter is exactly Phase 1 step 6: reuse its embeddings.
        if self.option == "none" and self.snr is None:
            return PRECISION
        return f"{PRECISION}_noise_{self.option}_{'clean' if self.snr is None else f'{self.snr}db'}"

    def utterance(self, path: Path) -> np.ndarray:
        """First five seconds, with noise mixed in at this SNR."""
        wav = np.concatenate(p5_chunks.chunks_of(path))
        if self.snr is None:
            return wav
        env, seed = assignment(path)
        n = self.noises[env]
        start = np.random.default_rng(seed).integers(0, len(n) - len(wav))
        return noise.mix(wav, n[start:start + len(wav)], self.snr)

    def chunks(self, path: Path) -> list[np.ndarray]:
        wav = self.utterance(path)
        c = [wav[k * config.CHUNK_SAMPLES:(k + 1) * config.CHUNK_SAMPLES]
             for k in range(config.MAX_CHUNKS)]
        return [noise.wiener(x) for x in c] if self.option == "wiener" else c

    def template_clip(self, path: Path) -> list[np.ndarray]:
        wav = p4_baseline.load_trimmed(path, config.TEMPLATE_DURATION)   # always clean
        return [noise.wiener(wav) if self.option == "wiener" else wav]


def build_scores(cond: Condition, enc: ev.OnnxEncoder) -> dict:
    manifest = p3_impostors.load_manifest()
    enrolled = splits.enrolled_speakers()
    speaker_ids = sorted(enrolled, key=int)
    impostor_paths = [config.LIBRISPEECH_DIR / r
                      for e in manifest["speakers"].values() for r in e["files"]]
    genuine_paths, genuine_owner, template_paths, template_owner = [], [], [], []
    for spk in speaker_ids:
        genuine_paths += enrolled[spk]["genuine"]
        genuine_owner += [spk] * len(enrolled[spk]["genuine"])
        template_paths += enrolled[spk]["template"]
        template_owner += [spk] * len(enrolled[spk]["template"])
    genuine_owner, template_owner = np.array(genuine_owner), np.array(template_owner)
    dim, k = config.EMBEDDING_DIM, config.MAX_CHUNKS

    # Templates are clean in every SNR condition, so one set per option.
    tlabel = PRECISION if cond.option == "none" else f"{PRECISION}_noise_{cond.option}_templates"
    template_emb = ev.embed_cached(enc, template_paths, "template", tlabel,
                                   cond.template_clip, (dim,), False)
    genuine = ev.embed_cached(enc, genuine_paths, "genuine", cond.label,
                              cond.chunks, (k, dim), False)
    impostor = ev.embed_cached(enc, impostor_paths, "impostor", cond.label,
                               cond.chunks, (k, dim), False)

    templates = np.stack([
        encoder.l2_normalise(template_emb[template_owner == spk].mean(axis=0))
        for spk in speaker_ids]).astype(np.float32)
    genuine_scores = np.stack([
        genuine[genuine_owner == spk] @ templates[si]
        for si, spk in enumerate(speaker_ids)]).astype(np.float32)
    impostor_scores = np.einsum("nkd,sd->snk", impostor, templates, dtype=np.float32)
    return {"speakers": speaker_ids, "templates": templates,
            "genuine_scores": genuine_scores, "impostor_scores": impostor_scores,
            "genuine_paths": genuine_paths, "impostor_paths": impostor_paths,
            "genuine_owner": genuine_owner}


def decision_metrics(scores: dict, rule: policies.Hysteresis) -> dict:
    split = p6_env.build_rl_split(scores, save=False)
    pool = p6_env.make_eval_pool(scores, split)
    ppo = policies.evaluate(ev.OnnxPolicy(ev.SHIP_SEED), scores, split, pool)
    hyst = policies.evaluate(rule, scores, split, pool)
    return {
        "ppo_balanced_acc_pct": ppo.balanced_accuracy * 100, "ppo_far_pct": ppo.far * 100,
        "ppo_frr_pct": ppo.frr * 100, "ppo_mean_audio_s": ppo.mean_chunks,
        "rule_balanced_acc_pct": hyst.balanced_accuracy * 100, "rule_far_pct": hyst.far * 100,
        "rule_frr_pct": hyst.frr * 100, "rule_mean_audio_s": hyst.mean_chunks,
    }


def by_environment(scores: dict) -> dict[str, float]:
    """5-chunk pooled EER per environment of the TEST utterance."""
    g_env = np.array([assignment(p)[0] for p in scores["genuine_paths"]])
    i_env = np.array([assignment(p)[0] for p in scores["impostor_paths"]])
    g5 = scores["genuine_scores"].mean(axis=2)            # (S, 20)
    i5 = scores["impostor_scores"].mean(axis=2)           # (S, 1000)
    owner = scores["genuine_owner"]
    g_flat_env = np.concatenate([g_env[owner == spk] for spk in scores["speakers"]])
    out = {}
    for e in ENVIRONMENTS:
        g = g5.ravel()[g_flat_env == e]
        i = i5[:, i_env == e].ravel()
        out[e] = metrics.compute(g, i).eer * 100
    return out


def main() -> int:
    missing = [e for e in ENVIRONMENTS if not (NOISE_DIR / f"{e}_ch01.wav").exists()]
    if missing:
        print(f"missing DEMAND noise {missing} in {NOISE_DIR}")
        return 1
    config.set_seeds()
    noises = load_noise()
    enc = ev.OnnxEncoder(quantize.VARIANTS[PRECISION])
    research = p5_chunks.load_scores()
    rule = export_baselines.tuned_hysteresis(research, p6_env.build_rl_split(research, save=False))

    # Filter latency on the desktop, per one-second chunk (the device figure
    # comes from the app).
    x = np.random.default_rng(0).standard_normal(config.CHUNK_SAMPLES).astype(np.float32) * 0.05
    t0 = time.perf_counter()
    for _ in range(200):
        noise.wiener(x)
    filter_ms = (time.perf_counter() - t0) / 200 * 1e3

    rows, env_rows = [], []
    for option in OPTIONS:
        for snr in SNRS:
            cond = Condition(option, snr, noises)
            print(f"\n{option:>7} {'clean' if snr is None else f'{snr} dB':>6}")
            s = build_scores(cond, enc)
            eer = ev.eer_metrics(s)
            row = {"option": option, "snr_db": "clean" if snr is None else snr,
                   "eer_1chunk_pct": eer["eer_1chunk_pooled_pct"],
                   "eer_5chunk_pct": eer["eer_5chunk_pooled_pct"],
                   **decision_metrics(s, rule)}
            rows.append(row)
            print("   EER 1ch {eer_1chunk_pct:.2f}%  5ch {eer_5chunk_pct:.2f}%  PPO bal acc "
                  "{ppo_balanced_acc_pct:.2f}%  FAR {ppo_far_pct:.2f}%  FRR {ppo_frr_pct:.2f}%  "
                  "{ppo_mean_audio_s:.2f} s".format(**row))
            if snr is not None:
                env_rows.append({"option": option, "snr_db": snr, **by_environment(s)})

    table = pd.DataFrame(rows)
    table.to_csv(TABLE, index=False)
    pd.DataFrame(env_rows).to_csv(ENV_TABLE, index=False)
    REF.write_text(json.dumps({
        "precision": PRECISION, "environments": ENVIRONMENTS,
        "filter": {"frame": noise.FRAME, "hop": noise.HOP,
                   "noise_percentile": noise.NOISE_PERCENTILE, "floor": noise.FLOOR},
        "filter_ms_per_1s_chunk_desktop": filter_ms,
        "rows": rows, "by_environment_eer_5chunk_pct": env_rows,
    }, indent=2, default=str), encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"{'option':<8}{'SNR':>7}{'EER 1ch':>9}{'EER 5ch':>9}{'PPO bal':>9}{'FAR':>7}"
          f"{'FRR':>7}{'audio s':>8}{'rule bal':>10}")
    for r in rows:
        print(f"{r['option']:<8}{str(r['snr_db']):>7}{r['eer_1chunk_pct']:>8.2f}%"
              f"{r['eer_5chunk_pct']:>8.2f}%{r['ppo_balanced_acc_pct']:>8.2f}%"
              f"{r['ppo_far_pct']:>6.2f}%{r['ppo_frr_pct']:>6.2f}%{r['ppo_mean_audio_s']:>8.2f}"
              f"{r['rule_balanced_acc_pct']:>9.2f}%")
    print(f"\nfilter: {filter_ms:.1f} ms per 1 s chunk on this desktop")
    print(f"wrote {TABLE}\nwrote {ENV_TABLE}\nwrote {REF}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
