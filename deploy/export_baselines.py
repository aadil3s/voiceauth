"""Phase 4 references: the hand-tuned rule and the observation contract.

    python -m deploy.export_baselines      (run deploy.make_reference first)

WHAT THIS WRITES
----------------
deploy/reference/baselines.json, which the Android build copies into the app
and its tests. It holds three things.

1. THE HAND-TUNED RULE (PRD Phase 4 step 4). The research compared PPO with a
   hysteresis rule of three constants:

       accept  if the running mean of the chunk scores >= hi
       reject  if the running mean <= lo
       else    listen to one more second
       at the fifth second: accept if the mean >= final

   The constants were tuned on the TRAINING speakers inside
   src.policies.build_baselines every time Phase 7 ran, and never saved. This
   re-tunes them with the same code on the same research score tables, then
   evaluates the rule on the held-out pool and checks the result against the
   published row of results/tables/demo_policy_comparison.csv. So the app
   runs exactly the rule the thesis reports.

2. THE RULE ON THE 10 PARITY CLIPS, using the shipping precision's chunk
   scores from the parity manifest, so the Android test can check the Java
   rule decides every clip as Python does.

3. THE OBSERVATION CONTRACT (PRD Phase 4 step 5: "check that the on-device
   policy input is built exactly as in training; this is a common silent
   failure"). 200 random score sequences are stepped through the real
   training environment, src.p6_env.VerificationEnv, with a scripted action
   sequence, and every observation it produces is recorded. A JVM unit test
   in the Android project must reproduce each one. Every case listens for a
   random number of chunks, 1 to 5, so all four observation features are
   exercised at every chunk count, including the standard deviation after one
   chunk (exactly 0) and the chunk-index feature.
"""

from __future__ import annotations

import csv
import json

import numpy as np

from src import config, p5_chunks, p6_env, policies
from deploy import export_models, quantize

REF_DIR = config.ROOT / "deploy" / "reference"
OUT = REF_DIR / "baselines.json"
PARITY_MANIFEST = REF_DIR / "android_parity" / "manifest.json"
PUBLISHED = config.TABLES_DIR / "demo_policy_comparison.csv"
N_CONTRACT = 200


def tuned_hysteresis(scores: dict, split: p6_env.RLSplit) -> policies.Hysteresis:
    """The rule exactly as src.policies.build_baselines builds it."""
    train = p6_env.make_train_pool(scores, split)
    t_max, _ = policies.tune_fixed_k(train, config.MAX_CHUNKS)
    lo, hi, _ = policies.tune_hysteresis(train, final_threshold=t_max)
    return policies.Hysteresis(lo, hi, t_max)


def published_row() -> dict:
    with PUBLISHED.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["policy"].startswith("hysteresis"):
                return row
    raise RuntimeError(f"no hysteresis row in {PUBLISHED}")


def rule_episode(rule: policies.Hysteresis, chunk_scores: list[float]) -> dict:
    """The rule on one score sequence, step by step, via the real environment."""
    steps, n = [], 1
    while True:
        heard = np.asarray(chunk_scores[:n], dtype=np.float32)
        obs = np.array([float(np.mean(heard)), float(heard[-1]),
                        float(np.std(heard)) if n > 1 else 0.0, n / config.MAX_CHUNKS],
                       dtype=np.float32)
        action = rule.act(obs)
        steps.append(p6_env.ACTION_NAMES[action])
        if action != p6_env.ACTION_REQUEST:
            return {"decision": "accept" if action == p6_env.ACTION_ACCEPT else "reject",
                    "chunks_used": n, "actions": steps}
        n += 1


def contract_cases(scores: dict, split: p6_env.RLSplit) -> list[dict]:
    """Observations produced by the training environment itself."""
    rng = np.random.default_rng(4)
    cases = []
    for i in range(N_CONTRACT):
        row = rng.uniform(-1, 1, config.MAX_CHUNKS).astype(np.float32)
        if i % 4 == 0:                        # realistic values too, not only uniform
            row = rng.normal(0.4, 0.2, config.MAX_CHUNKS).clip(-1, 1).astype(np.float32)
        listen = int(rng.integers(1, config.MAX_CHUNKS + 1))
        pool = p6_env.EpisodePool(chunk_scores=row[None], is_genuine=np.array([True]),
                                  speaker_index=np.array([0]))
        env = p6_env.VerificationEnv(scores, split, train=False, pool=pool)
        obs, _ = env.reset(seed=0)
        observations = [obs.tolist()]
        for _ in range(listen - 1):
            obs, _, done, _, _ = env.step(p6_env.ACTION_REQUEST)
            assert not done
            observations.append(obs.tolist())
        cases.append({"scores": row.tolist(), "observations": observations})
    return cases


def main() -> int:
    if not PARITY_MANIFEST.exists():
        print(f"{PARITY_MANIFEST} missing. Run: python -m deploy.make_reference")
        return 1
    config.set_seeds()

    research = p5_chunks.load_scores()
    split = p6_env.build_rl_split(research, save=False)
    rule = tuned_hysteresis(research, split)

    held_out = policies.evaluate(rule, research, split, p6_env.make_eval_pool(research, split))
    pub = published_row()
    checks = {
        "balanced_accuracy_pct": (held_out.balanced_accuracy * 100,
                                  float(pub["balanced_accuracy_pct"])),
        "far_pct": (held_out.far * 100, float(pub["far_pct"])),
        "frr_pct": (held_out.frr * 100, float(pub["frr_pct"])),
        "mean_chunks": (held_out.mean_chunks, float(pub["mean_chunks"])),
    }
    print("hand-tuned hysteresis rule, tuned on the training speakers")
    print(f"  lo {rule.lo:.6f}   hi {rule.hi:.6f}   final {rule.final:.6f}")
    print("  held-out pool      re-tuned   published")
    ok = True
    for k, (got, want) in checks.items():
        same = abs(got - want) < 1e-6
        ok &= same
        print(f"  {k:<20}{got:>9.4f}{want:>12.4f}  {'same' if same else 'DIFFERENT'}")

    manifest = json.loads(PARITY_MANIFEST.read_text(encoding="utf-8"))
    ship = json.loads((REF_DIR / "shipping.json").read_text(encoding="utf-8"))
    precision = ship["encoder"]["precision"]
    clips = []
    for c in manifest["clips"]:
        ep = rule_episode(rule, c["per_precision"][precision]["chunk_scores"])
        clips.append({"name": c["name"],
                      "chunk_scores": c["per_precision"][precision]["chunk_scores"], **ep})
    print(f"\nrule on the 10 parity clips ({precision} scores):")
    for c in clips:
        print(f"  {c['name']}  {c['decision']} after {c['chunks_used']}")

    cases = contract_cases(research, split)
    doc = {
        "about": "Phase 4 references, written by deploy/export_baselines.py.",
        "hysteresis": {
            "lo": rule.lo, "hi": rule.hi, "final": rule.final,
            "rule": "accept if mean >= hi; reject if mean <= lo; else request; "
                    "at chunk 5 accept if mean >= final",
            "tuned_on": "training speakers, research (PyTorch) score tables",
            "held_out": {k: v[0] for k, v in checks.items()},
            "matches_published": ok,
        },
        "parity_clips": {"precision": precision, "clips": clips},
        "observation_contract": {
            "source": "src.p6_env.VerificationEnv, stepped with 'request' actions",
            "features": ["mean", "latest", "std (ddof 0; 0 for one chunk)",
                         "chunks heard / 5"],
            "cases": cases,
        },
    }
    OUT.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(f"\n{N_CONTRACT} observation-contract cases, "
          f"{sum(len(c['observations']) for c in cases)} observations")
    print(f"wrote {OUT}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
