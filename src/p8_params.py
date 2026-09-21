"""Phase 8: parameter accounting against the 1M budget.

    python -m src.p8_params
    python -m src.p8_params --no-latency     skip the timing runs

WHAT THIS ANSWERS
-----------------
The brief sets a budget of one million parameters. This counts what the system
actually uses, separates the parts, and reports the answer under both readings
of the budget -- because which reading applies is still an open question for
Farhad and it changes the verdict completely.

The expected shape of the result: the trained policy is negligible, in the
thousands, while the frozen encoder is over the budget by more than an order of
magnitude. That asymmetry is the finding. It says compression work belongs
entirely in the encoder and that nothing is gained by shrinking the policy.

BEYOND PARAMETER COUNT
----------------------
A raw parameter count is a poor proxy for whether something runs on a watch.
Three numbers matter and are reported here:

  parameters   what the budget is written in
  memory       parameters x bytes per weight. INT8 quantisation divides this
               by four without changing the parameter count at all, which is
               exactly why "is 1M a count or a memory ceiling?" is a real
               question and not pedantry.
  MACs/second  multiply-accumulate operations per second of audio processed.
               This is what actually drains a battery. A small model that is
               run often can cost more than a large model run rarely, which is
               the entire premise of the adaptive policy.
  latency      measured wall-clock time per 1 s chunk on this machine.

CANDIDATE REPLACEMENTS
----------------------
Rather than cite parameter counts for smaller architectures from memory, this
script instantiates ECAPA-TDNN at reduced channel widths and counts them, so
the numbers are measured on this machine. That shows concretely what width
would fit under the budget and what the accuracy question would then be.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from . import config, encoder as encoder_mod, p6_env, policies

BUDGET = 1_000_000
BYTES_PER_PARAM = {"float32": 4, "float16": 2, "int8": 1}
LATENCY_RUNS = 30
LATENCY_WARMUP = 5


# ---------------------------------------------------------------------------
# counting
# ---------------------------------------------------------------------------

def count_parameters(module: nn.Module) -> tuple[int, int]:
    """(total, trainable) parameters."""
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return total, trainable


def parameters_by_submodule(module: nn.Module, top: int = 10) -> pd.DataFrame:
    """Where the weight actually sits, biggest first.

    Counts only each module's OWN parameters, not its children's, so the rows
    sum to the total instead of double counting every parent.
    """
    rows = []
    for name, child in module.named_modules():
        own = sum(p.numel() for p in child.parameters(recurse=False))
        if own:
            rows.append({"module": name or "(root)",
                         "type": type(child).__name__,
                         "parameters": own})
    frame = pd.DataFrame(rows).sort_values("parameters", ascending=False)
    frame["share_pct"] = 100.0 * frame["parameters"] / frame["parameters"].sum()
    return frame.head(top).reset_index(drop=True)


def count_macs(module: nn.Module, run: callable) -> tuple[int, int]:
    """Multiply-accumulate operations for one call of `run`.

    Counts Conv1d and Linear, which is where essentially all the arithmetic in
    a TDNN lives. BatchNorm, activations and pooling are elementwise and cheap
    by comparison; they are excluded, so treat the total as a close lower
    bound rather than an exact figure. Returns (macs, layers_counted).
    """
    totals = {"macs": 0, "layers": 0}
    handles = []

    def conv_hook(mod, inputs, output):
        out_len = output.shape[-1]
        macs = (mod.out_channels * out_len
                * (mod.in_channels // mod.groups) * mod.kernel_size[0])
        totals["macs"] += int(macs)
        totals["layers"] += 1

    def linear_hook(mod, inputs, output):
        positions = int(np.prod(output.shape[:-1]))
        totals["macs"] += int(positions * mod.in_features * mod.out_features)
        totals["layers"] += 1

    for child in module.modules():
        if isinstance(child, nn.Conv1d):
            handles.append(child.register_forward_hook(conv_hook))
        elif isinstance(child, nn.Linear):
            handles.append(child.register_forward_hook(linear_hook))

    try:
        run()
    finally:
        for h in handles:
            h.remove()

    return totals["macs"], totals["layers"]


def module_call_trace(enc) -> dict[str, int]:
    """How many times each top-level module runs during one real inference call.

    This is the evidence that the classifier does not ship: rather than assert
    that verification skips it, hook every module and count. Anything with 0
    calls during embed_one() -- the only inference path this project uses --
    plays no part in producing an embedding and would be stripped before
    deployment.
    """
    calls: dict[str, int] = {}
    handles = []
    for name, child in enc.model.mods.items():
        calls[name] = 0

        def hook(module, inputs, output, key=name):
            calls[key] += 1

        handles.append(child.register_forward_hook(hook))

    try:
        enc.embed_one(np.zeros(config.CHUNK_SAMPLES, dtype=np.float32))
    finally:
        for h in handles:
            h.remove()
    return calls


def measure_latency(run: callable, runs: int = LATENCY_RUNS) -> dict[str, float]:
    """Median and spread of wall-clock time per call, in milliseconds."""
    for _ in range(LATENCY_WARMUP):
        run()
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        run()
        times.append((time.perf_counter() - start) * 1000.0)
    arr = np.array(times)
    return {"median_ms": float(np.median(arr)),
            "p10_ms": float(np.percentile(arr, 10)),
            "p90_ms": float(np.percentile(arr, 90))}


# ---------------------------------------------------------------------------
# candidate smaller encoders
# ---------------------------------------------------------------------------

def shipped_channels() -> tuple[list[int], int, int]:
    """The channel widths the downloaded checkpoint actually uses.

    Read from the checkpoint's own hyperparams.yaml rather than assumed. The
    ECAPA_TDNN constructor defaults to [512, 512, 512, 512, 1536], but this
    checkpoint ships [1024, 1024, 1024, 1024, 3072] -- roughly 3.4x the
    parameters. Anchoring a width sweep to the constructor default would
    silently compare against a model we are not using.
    """
    import re

    path = config.ENCODER_SAVEDIR / "hyperparams.yaml"
    channels, attention, lin = [1024, 1024, 1024, 1024, 3072], 128, 192
    if path.exists():
        text = path.read_text(encoding="utf-8", errors="replace")
        match = re.search(r"^\s*channels:\s*\[([0-9,\s]+)\]", text, re.M)
        if match:
            channels = [int(v) for v in match.group(1).split(",") if v.strip()]
        for name, target in (("attention_channels", "attention"),
                             ("lin_neurons", "lin")):
            hit = re.search(rf"^\s*{name}:\s*(\d+)", text, re.M)
            if hit:
                if target == "attention":
                    attention = int(hit.group(1))
                else:
                    lin = int(hit.group(1))
    return channels, attention, lin


def ecapa_variants(base: list[int], base_attention: int,
                   lin_neurons: int) -> pd.DataFrame:
    """Instantiate ECAPA-TDNN at reduced widths and count the parameters.

    Scaling the shipped channel vector down is the most direct way to ask
    "what width fits the budget?", and instantiating each one answers with a
    measured number instead of a remembered one. These are NOT trained -- the
    point is the size, and what accuracy survives at each width is exactly the
    open question.
    """
    from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN

    rows = []
    for scale in (1.0, 0.75, 0.5, 0.375, 0.25, 0.1875, 0.125):
        channels = [max(8, int(round(c * scale))) for c in base]
        # attention and squeeze-excite widths scale with the trunk, otherwise
        # they dominate at small widths and the comparison is misleading.
        attention = max(8, int(round(base_attention * scale)))
        se = max(8, int(round(base_attention * scale)))
        try:
            model = ECAPA_TDNN(input_size=80, channels=channels,
                               attention_channels=attention, se_channels=se,
                               lin_neurons=lin_neurons)
        except Exception as exc:                          # noqa: BLE001
            rows.append({"scale": scale, "channels": str(channels),
                         "parameters": np.nan, "note": f"failed: {exc}"})
            continue
        total, _ = count_parameters(model)
        rows.append({
            "scale": scale,
            "channels": str(channels),
            "parameters": total,
            "vs_budget": total / BUDGET,
            "fits_1M": total <= BUDGET,
            "note": "shipped configuration" if scale == 1.0 else "",
        })
        del model
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Parameter accounting.")
    parser.add_argument("--no-latency", action="store_true",
                        help="skip the timing runs")
    parser.add_argument("--no-variants", action="store_true",
                        help="skip instantiating smaller ECAPA variants")
    args = parser.parse_args(argv)

    config.ensure_dirs()
    config.set_seeds()

    print("=" * 76)
    print("PHASE 8: PARAMETER ACCOUNTING")
    print("=" * 76)
    print(f"budget: {BUDGET:,} parameters")

    # -- the encoder -------------------------------------------------------
    # TWO DISTINCT NUMBERS, and they must not be conflated:
    #
    #   checkpoint total   everything in the downloaded file
    #   inference backbone what actually runs, and what would ship
    #
    # They differ by the classifier: a 7205-way VoxCeleb speaker-ID head used
    # to PRETRAIN the encoder, never executed during verification. Every
    # budget, memory and compression figure below is computed on the backbone,
    # because that is the thing a device would carry.
    enc = encoder_mod.FrozenSpeakerEncoder()
    embedding_model = enc.model.mods["embedding_model"]
    checkpoint_total, enc_trainable = count_parameters(enc.model.mods)
    backbone_total, _ = count_parameters(embedding_model)
    assert enc_trainable == 0, "encoder is not frozen"

    print("\n" + "-" * 76)
    print("ENCODER  (frozen, never fine-tuned)")
    print("-" * 76)
    print(f"  source                    {config.ENCODER_SOURCE}")
    print(f"  checkpoint total          {checkpoint_total:>12,}   "
          f"everything in the downloaded file")
    print(f"  INFERENCE BACKBONE        {backbone_total:>12,}   "
          f"what runs, and what would ship")
    print(f"  trainable parameters      {enc_trainable:>12,}   (asserted 0)")
    print(f"  backbone versus budget    {backbone_total / BUDGET:>12.2f}x over")

    print(f"\n  what the checkpoint contains:")
    print(f"    {'module':<22}{'type':<22}{'params':>12}{'at inference':>15}")
    inference_calls = module_call_trace(enc)
    for name, child in enc.model.mods.items():
        n = sum(p.numel() for p in child.parameters())
        calls = inference_calls.get(name, 0)
        mark = f"{calls} call(s)" if calls else "NOT CALLED"
        print(f"    {name:<22}{type(child).__name__:<22}{n:>12,}{mark:>15}")
    print(f"    {'':<22}{'':<22}{'-' * 12:>12}")
    print(f"    {'checkpoint total':<22}{'':<22}{checkpoint_total:>12,}")

    difference = checkpoint_total - backbone_total
    print(f"\n  The {difference:,} parameter difference is the CLASSIFIER, entirely:")
    print(f"    a single {difference // config.EMBEDDING_DIM} x "
          f"{config.EMBEDDING_DIM} weight matrix -- one row per VoxCeleb")
    print(f"    training speaker. It exists because the encoder was pretrained")
    print(f"    as a speaker-ID task. Verification never uses it: the trace")
    print(f"    above is taken from a real embed_one() call, the only inference")
    print(f"    path this project has, and the classifier records 0 calls.")
    print(f"    {backbone_total:,} + {difference:,} = {backbone_total + difference:,}"
          f"  (exact, no residual)")

    print(f"\n  where the backbone's weight sits (share of the "
          f"{backbone_total:,} that ships):")
    breakdown = parameters_by_submodule(embedding_model, top=8)
    print(f"    {'module':<44}{'type':<16}{'params':>11}{'share':>8}")
    for _, r in breakdown.iterrows():
        print(f"    {r['module'][:43]:<44}{r['type'][:15]:<16}"
              f"{r['parameters']:>11,}{r['share_pct']:>7.1f}%")

    # Everything downstream uses the backbone.
    enc_total = backbone_total
    emb_total = backbone_total

    # -- the policies ------------------------------------------------------
    print("\n" + "-" * 76)
    print("DECISION POLICIES")
    print("-" * 76)

    policy_rows = [
        {"policy": "hysteresis (hand-tuned)", "parameters": 3,
         "kind": "constants", "trained": False},
        {"policy": "per-chunk (hand-tuned)", "parameters": 10,
         "kind": "constants", "trained": False,
         "note": "9 that can change behaviour; the k=5 reject threshold is unidentifiable"},
    ]

    ppo_total = None
    try:
        from .p7_train import PPO_SEEDS, model_path
        from stable_baselines3 import PPO
        for seed in PPO_SEEDS:
            if not model_path(seed).exists():
                continue
            model = PPO.load(str(model_path(seed)), device="cpu")
            total, trainable = count_parameters(model.policy)
            ppo_total = total
            policy_rows.append({"policy": f"PPO seed {seed}", "parameters": total,
                                "kind": "network weights", "trained": True,
                                "trainable": trainable})
    except Exception as exc:                                  # noqa: BLE001
        print(f"  (PPO models unavailable: {type(exc).__name__}: {exc})")

    print(f"  {'policy':<26}{'parameters':>12}{'kind':>18}{'trained':>10}")
    for r in policy_rows:
        print(f"  {r['policy']:<26}{r['parameters']:>12,}{r['kind']:>18}"
              f"{str(r['trained']):>10}")

    if ppo_total is not None:
        print(f"\n  The learned policy is {ppo_total / BUDGET:.4%} of the budget and")
        print(f"  {enc_total / ppo_total:,.0f}x smaller than the encoder it sits on top of.")
        print(f"  A three-constant rule reaches within 0.014 reward of it, so even")
        print(f"  those {ppo_total:,} parameters are not obviously necessary.")

    # -- the budget, both ways --------------------------------------------
    print("\n" + "-" * 76)
    print("THE BUDGET, UNDER BOTH READINGS")
    print("-" * 76)
    trained_only = ppo_total or 0
    everything = enc_total + trained_only          # backbone, not checkpoint
    print(f"  reading A: trained components only")
    print(f"    counted   {trained_only:>12,}   "
          f"{'WITHIN budget' if trained_only <= BUDGET else 'over budget'}"
          f"   ({trained_only / BUDGET:.2%} of it)")
    print(f"  reading B: everything that ships on the device")
    print(f"    counted   {everything:>12,}   "
          f"{'within budget' if everything <= BUDGET else 'OVER budget'}"
          f"   ({everything / BUDGET:.2f}x)")
    print(f"                             = inference backbone {enc_total:,}"
          f" + policy {trained_only:,}")
    print(f"    The {checkpoint_total - enc_total:,}-parameter classifier is "
          f"excluded here: it is in the")
    print(f"    downloaded checkpoint but never runs, so it would not ship.")
    print(f"\n  The two readings differ by a factor of "
          f"{everything / max(trained_only, 1):,.0f}. This is the first question")
    print(f"  for Farhad, and no amount of work on the policy changes reading B.")

    # -- memory ------------------------------------------------------------
    print("\n" + "-" * 76)
    print("MEMORY, AND WHY 'COUNT OR CEILING' MATTERS")
    print("-" * 76)
    print(f"  (encoder column is the inference backbone, "
          f"{enc_total:,} parameters)")
    print(f"  {'precision':<12}{'encoder':>14}{'policy':>12}{'total':>14}")
    mem_rows = []
    for name, nbytes in BYTES_PER_PARAM.items():
        e_mb = enc_total * nbytes / 1e6
        p_kb = trained_only * nbytes / 1e3
        t_mb = everything * nbytes / 1e6
        print(f"  {name:<12}{e_mb:>13.1f}M{p_kb:>11.1f}K{t_mb:>13.1f}M")
        mem_rows.append({"precision": name, "encoder_mb": e_mb,
                         "policy_kb": p_kb, "total_mb": t_mb})
    print(f"\n  INT8 cuts the footprint 4x while leaving the parameter COUNT")
    print(f"  unchanged. If the budget is a memory ceiling the encoder is "
          f"{enc_total * 1 / 1e6:.1f} MB")
    print(f"  quantised; if it is a parameter count, quantisation buys nothing.")

    # -- MACs and latency --------------------------------------------------
    mac_rows = []
    if not args.no_latency:
        print("\n" + "-" * 76)
        print("COMPUTE PER SECOND OF AUDIO  (measured on this machine, CPU)")
        print("-" * 76)

        chunk = np.zeros(config.CHUNK_SAMPLES, dtype=np.float32)

        def run_encoder():
            enc.embed_one(chunk)

        macs, layers = count_macs(enc.model.mods, run_encoder)
        enc_latency = measure_latency(run_encoder)

        print(f"  encoder, one {config.CHUNK_SECONDS:g} s chunk")
        print(f"    MACs            {macs / 1e6:>12.1f} M   "
              f"({layers} Conv1d/Linear layers counted)")
        print(f"    latency         {enc_latency['median_ms']:>12.1f} ms  median"
              f"   (p10 {enc_latency['p10_ms']:.1f}, p90 {enc_latency['p90_ms']:.1f})")
        print(f"    real-time factor{enc_latency['median_ms'] / 1000.0 / config.CHUNK_SECONDS:>12.3f}"
              f"     (fraction of a second of CPU per second of audio)")
        mac_rows.append({"component": "encoder (per 1s chunk)", "macs": macs,
                         "layers": layers, **enc_latency})

        if ppo_total is not None:
            obs = np.zeros(4, dtype=np.float32)
            last_model = PPO.load(str(model_path(PPO_SEEDS[0])), device="cpu")

            def run_policy():
                last_model.predict(obs, deterministic=True)

            p_macs, p_layers = count_macs(last_model.policy, run_policy)
            p_latency = measure_latency(run_policy)
            print(f"\n  policy, one decision")
            print(f"    MACs            {p_macs / 1e3:>12.1f} K   "
                  f"({p_layers} Linear layers counted)")
            print(f"    latency         {p_latency['median_ms']:>12.3f} ms  median")
            print(f"\n  The policy costs {macs / max(p_macs, 1):,.0f}x fewer MACs than "
                  f"one encoder call.")
            print(f"  Deciding whether to listen is free; listening is what costs.")
            mac_rows.append({"component": "policy (per decision)", "macs": p_macs,
                             "layers": p_layers, **p_latency})

        # What the adaptive policy actually saves, in compute terms.
        print(f"\n  cost of a verification attempt, at the measured chunk counts:")
        print(f"    {'policy':<40}{'chunks':>8}{'MACs':>13}{'latency':>12}")
        for label, chunks in (("fixed threshold, all 5 chunks", 5.0),
                              ("hysteresis (3 constants)", 1.497),
                              ("per-chunk (10 constants)", 1.553),
                              ("PPO (mean of 3 seeds)", 1.161)):
            print(f"    {label:<40}{chunks:>8.3f}"
                  f"{chunks * macs / 1e6:>12.1f}M"
                  f"{chunks * enc_latency['median_ms']:>11.1f}ms")
        print(f"\n  This is the practical statement of the Phase 7 result: the")
        print(f"  learned policy cuts encoder compute per attempt by "
              f"{100 * (1 - 1.161 / 5.0):.0f}% against")
        print(f"  always-listening, and by {100 * (1 - 1.161 / 1.497):.0f}% against the "
              f"three-constant rule.")

    # -- candidate smaller encoders ---------------------------------------
    variants = None
    if not args.no_variants:
        print("\n" + "-" * 76)
        print("WHAT WOULD FIT: ECAPA-TDNN AT REDUCED WIDTH")
        print("-" * 76)
        print("  Instantiated and counted on this machine, not cited. Untrained --")
        print("  the question these numbers raise is what accuracy survives.\n")
        base_channels, base_attention, lin_neurons = shipped_channels()
        print(f"  Shipped checkpoint uses channels {base_channels}, "
              f"attention {base_attention}, lin_neurons {lin_neurons}")
        print(f"  (NOT the ECAPA_TDNN constructor default of "
              f"[512, 512, 512, 512, 1536].)\n")
        variants = ecapa_variants(base_channels, base_attention, lin_neurons)

        # Self-check: scale 1.0 must reproduce the embedding model we loaded.
        full = variants[variants.scale == 1.0]
        if len(full) and not np.isnan(full.iloc[0]["parameters"]):
            rebuilt = int(full.iloc[0]["parameters"])
            match = abs(rebuilt - emb_total) <= 1
            print(f"  self-check: rebuilding at scale 1.0 gives {rebuilt:,} "
                  f"parameters vs {emb_total:,}")
            verdict = ("MATCH" if match
                       else "MISMATCH, the sweep is not anchored correctly")
            print(f"              in the loaded inference backbone -- {verdict}")
            print(f"              This anchors the sweep to the BACKBONE, not the "
                  f"full checkpoint:")
            print(f"              the {checkpoint_total - emb_total:,}-parameter "
                  f"classifier is not part of")
            print(f"              what a replacement encoder would replace.\n")
        print(f"  {'scale':>7}{'channels':>32}{'parameters':>13}{'vs 1M':>9}{'fits':>7}")
        for _, r in variants.iterrows():
            if np.isnan(r["parameters"]):
                print(f"  {r['scale']:>7.3f}{r['channels']:>32}{'failed':>13}")
                continue
            print(f"  {r['scale']:>7.3f}{r['channels']:>32}{int(r['parameters']):>13,}"
                  f"{r['vs_budget']:>8.2f}x{'yes' if r['fits_1M'] else 'no':>7}")

        fitting = variants[variants.fits_1M == True]      # noqa: E712
        if len(fitting):
            best = fitting.iloc[0]
            print(f"\n  Widest configuration that fits: scale {best['scale']:.3f}, "
                  f"{int(best['parameters']):,} parameters")
            print(f"  -- roughly {enc_total / best['parameters']:.0f}x smaller than "
                  f"the shipped model.")
        print(f"\n  Width reduction is only one option. The others, in rough order of")
        print(f"  effort: INT8 quantisation (4x memory, no parameter change),")
        print(f"  knowledge distillation from this encoder into a narrow student,")
        print(f"  and architectures designed for the constraint rather than scaled")
        print(f"  down into it. Choosing between them should use parameters, MACs")
        print(f"  per second and measured latency together -- the three columns")
        print(f"  above -- rather than architecture family.")

    # -- outputs -----------------------------------------------------------
    summary = pd.DataFrame([
        {"component": "encoder: checkpoint total (includes classifier)",
         "parameters": checkpoint_total, "trainable": 0,
         "vs_budget": checkpoint_total / BUDGET, "ships": False},
        {"component": "encoder: inference backbone (ECAPA_TDNN)",
         "parameters": backbone_total, "trainable": 0,
         "vs_budget": backbone_total / BUDGET, "ships": True},
        {"component": "encoder: classifier (VoxCeleb speaker-ID head, 0 calls)",
         "parameters": checkpoint_total - backbone_total, "trainable": 0,
         "vs_budget": (checkpoint_total - backbone_total) / BUDGET,
         "ships": False},
        {"component": "PPO policy", "parameters": trained_only,
         "trainable": trained_only, "vs_budget": trained_only / BUDGET},
        {"component": "hysteresis (hand-tuned)", "parameters": 3,
         "trainable": 0, "vs_budget": 3 / BUDGET},
        {"component": "per-chunk (hand-tuned)", "parameters": 10,
         "trainable": 0, "vs_budget": 10 / BUDGET},
        {"component": "TOTAL shipped (backbone + PPO policy)",
         "parameters": everything, "trainable": trained_only,
         "vs_budget": everything / BUDGET, "ships": True},
    ])
    summary.to_csv(config.TABLES_DIR / "p8_parameter_budget.csv", index=False)
    breakdown.to_csv(config.TABLES_DIR / "p8_encoder_breakdown.csv", index=False)
    if mac_rows:
        pd.DataFrame(mac_rows).to_csv(
            config.TABLES_DIR / "p8_compute_cost.csv", index=False)
    if variants is not None:
        variants.to_csv(config.TABLES_DIR / "p8_encoder_variants.csv", index=False)

    print("\n" + "-" * 76)
    print("OUTPUTS")
    print("-" * 76)
    for name in ("p8_parameter_budget", "p8_encoder_breakdown",
                 "p8_compute_cost", "p8_encoder_variants"):
        path = config.TABLES_DIR / f"{name}.csv"
        if path.exists():
            print(f"  {path}")

    print("\n" + "=" * 76)
    print("PHASE 8 COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
