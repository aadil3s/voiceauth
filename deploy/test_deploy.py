"""Checks for the exported and quantised models.

    python -m deploy.test_deploy

(run deploy.export_models and deploy.quantize first)

WHY THESE MATTER
----------------
An export that is subtly wrong does not crash. It returns 192 plausible numbers
and the app goes on to make confident, wrong decisions. The fp16 model in this
project did exactly that at first: it loaded, ran, and returned embeddings with
cosine 0.85 to the real ones on some clips, which nothing but a numerical
comparison would ever have caught. So every model the app could ship is
checked against the research code, on held-out LibriSpeech audio.
"""

from __future__ import annotations

import torch  # noqa: F401  must precede speechbrain, see export_encoder.py
import torch.onnx  # noqa: F401

import numpy as np

from src import config, encoder, p4_baseline, p5_chunks
from deploy import export_models, quantize

N_CLIPS = 4                  # held-out clips (2 genuine, 2 impostor speakers)
FP32_MIN_COS = 0.999         # PRD Phase 1 step 3
FP16_MIN_COS = 0.999         # measured worst 0.99994 on 100 chunks
INT8_MIN_COS = 0.95          # measured worst 0.971 on 100 chunks
MAX_EER_LOSS = 0.5           # PRD Phase 1 step 8, points of EER vs fp32


def check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"   ({detail})" if detail else ""))
    return ok


def session(path):
    import onnxruntime as ort
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def embed(sess, wav: np.ndarray) -> np.ndarray:
    return sess.run(None, {"waveform": np.asarray(wav, np.float32)[None]})[0][0]


def test_clips() -> list[tuple[str, np.ndarray, list[np.ndarray]]]:
    clips = export_models.parity_clips()
    picked = clips[:N_CLIPS // 2] + clips[10:10 + N_CLIPS // 2]
    return [(label, p4_baseline.load_trimmed(p, config.TEMPLATE_DURATION),
             p5_chunks.chunks_of(p)) for label, p in picked]


def fp16_round_trips(model) -> int:
    """Cast pairs that squeeze an fp32 value through fp16 and straight back.

    Guards the converter behaviour fixed in quantize.remove_round_trip_casts:
    with these in place the 1e-10 log floor became 0 and a silent chunk gave
    a NaN embedding.
    """
    to = lambda n: next(a.i for a in n.attribute if a.name == "to")
    users: dict[str, list] = {}
    for n in model.graph.node:
        for i in n.input:
            users.setdefault(i, []).append(n)
    return sum(1 for n in model.graph.node
               if n.op_type == "Cast" and to(n) == 10 and users.get(n.output[0])
               and all(u.op_type == "Cast" and to(u) == 1 for u in users[n.output[0]]))


def main() -> int:
    print("=" * 70)
    print("DEPLOYMENT TESTS")
    print("=" * 70)
    missing = [p.name for p in quantize.VARIANTS.values() if not p.exists()]
    missing += [export_models.policy_path(s).name for s in export_models.PPO_SEEDS
                if not export_models.policy_path(s).exists()]
    if missing:
        print(f"missing {missing}. Run deploy.export_models and deploy.quantize")
        return 1

    results: list[bool] = []
    clips = test_clips()
    sess = {k: session(p) for k, p in quantize.VARIANTS.items()}

    # -- fp32 export against the research encoder ---------------------------
    print(f"\nfp32 ONNX vs PyTorch (FrozenSpeakerEncoder), {len(clips)} held-out clips")
    enc = encoder.FrozenSpeakerEncoder()
    worst = 1.0
    for _, wav5, chunks in clips:
        ref = np.vstack([enc.embed_batch(chunks), enc.embed_one(wav5)[None]])
        got = np.vstack([embed(sess["fp32"], w) for w in chunks + [wav5]])
        worst = min(worst, float((ref * got).sum(axis=1).min()))
    results.append(check(f"cosine > {FP32_MIN_COS} on 1 s chunks and 5 s clips",
                         worst > FP32_MIN_COS, f"worst {worst:.7f}"))

    # -- the dynamic length axis --------------------------------------------
    print("\ninput length range")
    rng = np.random.default_rng(0)
    for n in (export_models.MIN_SAMPLES, export_models.MAX_SAMPLES):
        wav = (rng.standard_normal(n) * 0.05).astype(np.float32)
        out = embed(sess["fp32"], wav)
        results.append(check(f"{n / config.SAMPLE_RATE:g} s input gives a unit 192-d embedding",
                             out.shape == (config.EMBEDDING_DIM,)
                             and abs(float(np.linalg.norm(out)) - 1) < 1e-4))

    # -- quantised encoders against fp32 ------------------------------------
    print("\nquantised encoders vs fp32 ONNX, every 1 s chunk")
    for prec, floor in (("fp16", FP16_MIN_COS), ("int8", INT8_MIN_COS)):
        cos = [float(embed(sess["fp32"], w) @ embed(sess[prec], w))
               for _, _, chunks in clips for w in chunks]
        results.append(check(f"{prec} cosine > {floor}", min(cos) > floor,
                             f"mean {np.mean(cos):.5f}, worst {min(cos):.5f}"))
    import onnx
    left = fp16_round_trips(onnx.load(str(quantize.FP16)))
    results.append(check("fp16 has no fp32->fp16->fp32 round trips", left == 0,
                         f"{left} found"))

    # -- digital silence ------------------------------------------------------
    print("\ndigital silence (all-zero chunk, e.g. a muted microphone)")
    zeros = np.zeros(config.CHUNK_SAMPLES, np.float32)
    ref = embed(sess["fp32"], zeros)
    for prec in quantize.VARIANTS:
        out = embed(sess[prec], zeros)
        finite = bool(np.isfinite(out).all())
        cos = float(ref @ out) if finite else float("nan")
        results.append(check(f"{prec} gives a finite embedding", finite and (
            prec == "int8" or cos > FP16_MIN_COS), f"cosine to fp32 {cos:.5f}"))

    # -- policy --------------------------------------------------------------
    print("\nPPO policy, ONNX actor vs Stable-Baselines3")
    # Importing SB3 after speechbrain trips the lazy-module collision described
    # in deploy/README.md; export_models defuses it the same way.
    from deploy.export_encoder import prepare_for_export
    prepare_for_export()
    from stable_baselines3 import PPO
    from src.p7_train import model_path
    for seed in export_models.PPO_SEEDS:
        ppo = PPO.load(str(model_path(seed)), device="cpu")
        par = export_models.policy_parity(ppo, export_models.policy_path(seed))
        results.append(check(f"seed {seed}: same action on "
                             f"{par['n_observations']:,} observations",
                             par["action_agreement"] == 1.0,
                             f"max logit diff {par['max_abs_logit_diff']:.1e}"))

    # -- the shipping choice (Phase 1 step 8) --------------------------------
    import json
    ship_path = config.ROOT / "deploy" / "reference" / "shipping.json"
    eval_path = config.ROOT / "deploy" / "reference" / "precision_eval.json"
    if ship_path.exists() and eval_path.exists():
        ship = json.loads(ship_path.read_text(encoding="utf-8"))
        rows = {r["precision"]: r for r in
                json.loads(eval_path.read_text(encoding="utf-8"))["rows"]}
        prec = ship["encoder"]["precision"]
        print(f"\nshipping choice: {prec} encoder, policy seed {ship['policy']['seed']}")
        size = quantize.size_mb(quantize.VARIANTS[prec]) + \
            export_models.policy_path(ship["policy"]["seed"]).stat().st_size / 1e6
        results.append(check(f"shipped files within {ship['budget_mb']} MB",
                             size <= ship["budget_mb"], f"{size:.2f} MB"))
        worse = rows[prec]["eer_5chunk_pooled_pct"] - rows["fp32"]["eer_5chunk_pooled_pct"]
        results.append(check(f"{prec} EER at most {MAX_EER_LOSS} points worse than fp32",
                             worse <= MAX_EER_LOSS, f"{worse:+.3f} points"))
    else:
        print("\nshipping choice: not recorded yet, skipped")

    print("\nwatch energy arithmetic (deploy/watch_energy.py)")
    from deploy import watch_energy as we
    sample = ("Current Battery Service state:\n  AC powered: false\n  USB powered: false\n"
              "  Wireless powered: false\n  level: 64\n  voltage: 3900\n  temperature: 312\n"
              "  Charge counter: 205000\n")
    p = we.parse_dumpsys(sample)
    results.append(check("dumpsys battery parsed (level, voltage, charge, not plugged)",
                         p == {"level_pct": 64, "voltage_mv": 3900, "temperature_dc": 312,
                               "charge_counter_uah": 205000, "plugged": False}, str(p)))
    # 6,000 uAh over 600 s for 1,500 chunks; idle 1,200 uAh over 600 s; 3.9 V.
    # net = 6000 - 2 * 600 = 4800 uAh; per chunk 3.2 uAh; 3.2 * 3.9 * 3.6 = 44.928 mJ.
    e = we.energy_per_chunk(6000, 600, 1500, 1200, 600, 3.9)
    results.append(check("energy per chunk, worked by hand (44.928 mJ net of idle)",
                         abs(e["per_chunk_mj"] - 44.928) < 1e-9 and abs(e["net_charge_uah"] - 4800) < 1e-9,
                         f"{e['per_chunk_mj']:.3f} mJ"))

    print("\n" + "=" * 70)
    n_pass = sum(results)
    print(f"{n_pass}/{len(results)} passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
