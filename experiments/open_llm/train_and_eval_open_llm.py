"""End-to-End Open-LLM + 4th-Order NMDTU Post-Training & Official PotemkinBenchmark Runner.

Trains and evaluates 5 parameter-matched model variants on an open-weight CausalLM
(default `Qwen/Qwen2.5-1.5B-Instruct`; also supports `Qwen/Qwen2.5-3B-Instruct`,
`Qwen/Qwen2.5-7B-Instruct`, `google/gemma-2-2b-it`, and offline `tiny-mock`):
  1. `pretrained_zero_shot`   (Unmodified base LLM)
  2. `lora_sft`               (2nd-order LoRA + MLP SFT on L1 observational loss)
  3. `cycle_cot_only`         (L1 + L_cycle bidirectional generation/classification coherence)
  4. `factorized_matrix_2nd`  (Factorized (z_g, z_x) + L_intervention, 2nd-order additive matrix)
  5. `cf_aca_nmdtu_4th`       (Full 4th-order Steiner-CP NMDTU + ATG rank R + Metacognitive Gate)

Evaluation Suite (Strict Train/Test Disjointness):
  - Held-Out 20% Bilingual Counterfactual NL Quadruples (`experiments/data/*.jsonl`):
    Measures surface-intervention invariance, causal-edit sensitivity, and 5-HT valence-switch accuracy.
  - External Official `MarinaMancoridis/PotemkinBenchmark` (`BenchmarkDataset/`):
    Directly evaluates all 4 tasks (`Define`, `Classify`, `Generate`, `Edit`) + `Incoherence`,
    partitioned into `all_32_concepts`, `seen_concepts`, and `unseen_zero_shot_concepts`,
    with multi-seed `mean ± std` and `SE`, plus ATG Steiner-hub rank `R` & dyadic `b`-bit sweeps.

NOTE: Do NOT run on Google Colab until explicitly launched via `run_with_colab_cli.sh` or notebook.
For local offline verification on Mac without downloading weights or using Colab, run:
  python3 experiments/open_llm/train_and_eval_open_llm.py --offline-smoke-test
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_EXPERIMENTS_DIR = _THIS_DIR.parent
for _p in (str(_THIS_DIR), str(_EXPERIMENTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from nl_dataset_loader import NaturalLanguageQuadruple, load_cf_aca_nl_quadruples
from nmdtu_llm_adapter import SUPPORTED_VARIANTS, TORCH_AVAILABLE, AdapterConfig
from potemkin_benchmark_eval import (
    OFFICIAL_32_CONCEPTS,
    build_mock_potemkin_repo_fixture,
    compute_potemkin_statistics,
    ensure_potemkin_repo,
    evaluate_system_on_potemkin_benchmark,
    load_potemkin_classify_items,
    load_potemkin_generation_or_edit_prompts,
)


def split_nl_quadruples(
    quads: Sequence[NaturalLanguageQuadruple], test_ratio: float = 0.20, seed: int = 42
) -> Tuple[List[NaturalLanguageQuadruple], List[NaturalLanguageQuadruple]]:
    """Stratified concept-balanced train/held-out split of counterfactual NL quadruples."""
    by_concept: Dict[str, List[NaturalLanguageQuadruple]] = {}
    for q in quads:
        by_concept.setdefault(q.concept, []).append(q)

    rng = random.Random(seed)
    train_set: List[NaturalLanguageQuadruple] = []
    val_set: List[NaturalLanguageQuadruple] = []
    for c in sorted(by_concept.keys()):
        bucket = list(by_concept[c])
        rng.shuffle(bucket)
        n_val = max(1, int(round(len(bucket) * test_ratio))) if len(bucket) > 2 else 0
        val_set.extend(bucket[:n_val])
        train_set.extend(bucket[n_val:])
    rng.shuffle(train_set)
    return train_set, val_set


def aggregate_multi_seed_metrics(seed_runs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregates scalar metrics across multiple random seeds into `mean`, `std`, and `se`."""
    if not seed_runs:
        return {}

    def _collect_paths(obj: Any, prefix: str = "") -> Dict[str, float]:
        flat: Dict[str, float] = {}
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in {"seed", "n"}:
                    continue
                sub = f"{prefix}.{k}" if prefix else k
                flat.update(_collect_paths(v, sub))
        elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
            flat[prefix] = float(obj)
        return flat

    per_seed_flat = [_collect_paths(r) for r in seed_runs]
    keys = sorted(per_seed_flat[0].keys())
    n_seeds = len(seed_runs)
    summary: Dict[str, Dict[str, float]] = {}

    for k in keys:
        vals = [d[k] for d in per_seed_flat if k in d]
        if not vals:
            continue
        mean = sum(vals) / len(vals)
        if len(vals) > 1:
            var = sum((x - mean) ** 2 for x in vals) / (len(vals) - 1)
            std = math.sqrt(max(0.0, var))
            se = std / math.sqrt(len(vals))
        else:
            std = 0.0
            se = 0.0
        summary[k] = {
            "mean": round(mean, 4),
            "std": round(std, 4),
            "se": round(se, 4),
            "n_seeds": n_seeds,
        }
    return summary


def evaluate_heldout_counterfactual_quadruples(
    system: Any, val_quads: Sequence[NaturalLanguageQuadruple], batch_size: int = 16
) -> Dict[str, float]:
    """Evaluates invariance under surface intervention `do(x <- x')`, sensitivity under causal minimal
    edits `do(g <- g')`, and 5-HT valence-switched circuit multiplexing on held-out NL quadruples."""
    import torch

    system.eval()
    anc_ok: List[int] = []
    surf_ok: List[int] = []
    surf_flip: List[int] = []
    caus_ok: List[int] = []
    val_ok: List[int] = []

    with torch.no_grad():
        for start in range(0, len(val_quads), batch_size):
            chunk = val_quads[start : start + batch_size]
            concepts = [q.concept.replace("_", " ") for q in chunk]
            defs = [q.keystone_definition for q in chunk]

            out_anc = system.forward_classify(concepts, defs, [q.anchor_text for q in chunk])
            out_surf = system.forward_classify(concepts, defs, [q.surface_intervened_text for q in chunk])
            out_caus = system.forward_classify(concepts, defs, [q.causal_edited_text for q in chunk])
            out_val = system.forward_classify(concepts, defs, [q.valence_switched_text for q in chunk])

            p_anc = (out_anc.probs >= 0.5).long().cpu().tolist()
            p_surf = (out_surf.probs >= 0.5).long().cpu().tolist()
            p_caus = (out_caus.probs >= 0.5).long().cpu().tolist()
            p_val = (out_val.probs >= 0.5).long().cpu().tolist()

            for i, q in enumerate(chunk):
                anc_ok.append(int(p_anc[i] == 1))
                surf_ok.append(int(p_surf[i] == 1))
                surf_flip.append(int(p_anc[i] != p_surf[i]))
                caus_ok.append(int(p_caus[i] == 0))
                val_ok.append(int(p_val[i] == q.valence_switched_label))

    all_acc = (sum(anc_ok) + sum(surf_ok) + sum(caus_ok) + sum(val_ok)) / max(1, 4 * len(val_quads))
    return {
        "n_quadruples": len(val_quads),
        "anchor_pos_acc": round(sum(anc_ok) / max(1, len(anc_ok)), 4),
        "surface_intervened_acc": round(sum(surf_ok) / max(1, len(surf_ok)), 4),
        "surface_flip_instability": round(sum(surf_flip) / max(1, len(surf_flip)), 4),
        "causal_edit_neg_acc": round(sum(caus_ok) / max(1, len(caus_ok)), 4),
        "valence_switch_acc": round(sum(val_ok) / max(1, len(val_ok)), 4),
        "overall_quadruple_acc": round(all_acc, 4),
        "counterfactual_potemkin_rate": round(2.0 * (1.0 - all_acc), 4),
    }


def train_single_variant_seed(
    cfg: AdapterConfig,
    train_quads: Sequence[NaturalLanguageQuadruple],
    seed: int,
    steps: int = 300,
    batch_size: int = 8,
    lr: float = 1.5e-3,
    device_name: str = "auto",
    checkpoint_path: Optional[Path] = None,
) -> Any:
    """Trains a single `(variant, seed, rank, frac_bits)` configuration with step-level checkpoint resume."""
    import torch
    import torch.nn.functional as F

    from models import FactorizedEncoder, detect_device
    from nmdtu_llm_adapter import OpenLLMNMDTUSystem

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = detect_device(device_name)
    system = OpenLLMNMDTUSystem(cfg=cfg, device=device)

    if cfg.variant == "pretrained_zero_shot":
        return system

    trainable_params = [p for p in system.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)

    start_step = 0
    if checkpoint_path is not None and checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location=device)
        system.adapter.load_state_dict(ckpt["adapter_state"])
        if "lora_state" in ckpt:
            own_state = system.backbone.state_dict()
            for k, v in ckpt["lora_state"].items():
                if k in own_state:
                    own_state[k].copy_(v)
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_step = int(ckpt["step"])

    rng = random.Random(seed + start_step)
    system.train()

    for step in range(start_step, steps):
        batch = [train_quads[rng.randrange(len(train_quads))] for _ in range(batch_size)]
        concepts = [q.concept.replace("_", " ") for q in batch]
        defs = [q.keystone_definition for q in batch]

        optimizer.zero_grad()

        # 1. Observational L1 supervision on Anchor Positive (y=1) and Causal Minimal Edit (y=0)
        out_anc = system.forward_classify(
            concepts, defs, [q.anchor_text for q in batch], grad_enabled=True
        )
        out_caus = system.forward_classify(
            concepts, defs, [q.causal_edited_text for q in batch], grad_enabled=True
        )
        y_ones = torch.ones(batch_size, device=device, dtype=torch.float32)
        y_zeros = torch.zeros(batch_size, device=device, dtype=torch.float32)

        loss_l1 = 0.5 * (
            F.binary_cross_entropy_with_logits(out_anc.logits, y_ones)
            + F.binary_cross_entropy_with_logits(out_caus.logits, y_zeros)
        )
        loss = loss_l1

        # 2. Cycle-Consistency Loss L_cycle (Theorem 2.2 test)
        if cfg.variant in {"cycle_cot_only", "factorized_matrix_2nd", "cf_aca_nmdtu_4th"}:
            target_y = torch.randint(0, 2, (batch_size,), device=device).to(torch.float32)
            def_prompts = [f"Concept: {c}\nDefinition: {d}" for c, d in zip(concepts, defs)]
            h_def, _ = system.encode_texts(def_prompts, grad_enabled=False)
            synth_h = system.adapter.generate_synthetic_hidden(
                out_anc.apical, out_anc.mod, target_y, out_anc.z_x.detach()
            )
            recls_out = system.adapter.forward_from_hidden(synth_h, h_def)
            loss_cycle = F.binary_cross_entropy_with_logits(recls_out.logits, target_y)
            loss = loss + 0.5 * loss_cycle

        # 3. Structural-Surface Factorization & Counterfactual Intervention Loss (Theorems 2.4a & 5.1-5.3)
        if cfg.variant in {"factorized_matrix_2nd", "cf_aca_nmdtu_4th"}:
            out_surf = system.forward_classify(
                concepts, defs, [q.surface_intervened_text for q in batch], grad_enabled=True
            )
            out_val = system.forward_classify(
                concepts, defs, [q.valence_switched_text for q in batch], grad_enabled=True
            )
            y_val = torch.tensor(
                [float(q.valence_switched_label) for q in batch], device=device, dtype=torch.float32
            )

            # Invariance under surface substitution do(x <- x')
            loss_surf_inv = F.mse_loss(out_anc.probs, out_surf.probs) + F.mse_loss(
                out_anc.z_g, out_surf.z_g
            )
            # Sensitivity under valence/aversive circuit switch (DA +1 -> 5-HT -1)
            loss_val_sens = F.binary_cross_entropy_with_logits(out_val.logits, y_val)
            # Weak neuromodulator polarity alignment (test time uses ZERO oracle labels!)
            loss_mod_align = 0.5 * (
                F.mse_loss(out_anc.mod[:, 0], y_ones)
                + F.mse_loss(out_val.mod[:, 0], -y_ones)
            )
            # Cross-covariance orthogonality bounding I(z_g; z_x)
            z_g_cat = torch.cat([out_anc.z_g, out_surf.z_g, out_caus.z_g], dim=0)
            z_x_cat = torch.cat([out_anc.z_x, out_surf.z_x, out_caus.z_x], dim=0)
            loss_orth = FactorizedEncoder.orthogonality_loss(z_g_cat, z_x_cat)

            loss = (
                loss
                + 1.25 * loss_surf_inv
                + 1.00 * loss_val_sens
                + 0.35 * loss_mod_align
                + 0.40 * loss_orth
            )

        # 4. Causal LM steering alignment: align `residual_up_proj(r_state)` with Yes/No token embedding axis
        if hasattr(system.backbone, "lm_head") and hasattr(system.backbone.lm_head, "weight"):
            lm_w = system.backbone.lm_head.weight
            yes_no_axis = (
                lm_w[system.yes_token_id].to(torch.float32)
                - lm_w[system.no_token_id].to(torch.float32)
            ).detach()
            steer_anc = system.adapter.residual_up_proj(out_anc.r_state)
            steer_caus = system.adapter.residual_up_proj(out_caus.r_state)
            steer_logits_anc = (steer_anc * yes_no_axis.unsqueeze(0)).sum(dim=-1)
            steer_logits_caus = (steer_caus * yes_no_axis.unsqueeze(0)).sum(dim=-1)
            loss_steer = 0.5 * (
                F.binary_cross_entropy_with_logits(steer_logits_anc, y_ones)
                + F.binary_cross_entropy_with_logits(steer_logits_caus, y_zeros)
            )
            loss = loss + 0.20 * loss_steer

        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        optimizer.step()

        if checkpoint_path is not None and ((step + 1) % 100 == 0 or (step + 1) == steps):
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            lora_state = {
                k: v.detach().cpu()
                for k, v in system.backbone.state_dict().items()
                if "lora_" in k
            }
            torch.save(
                {
                    "step": step + 1,
                    "cfg": asdict(cfg),
                    "adapter_state": system.adapter.state_dict(),
                    "lora_state": lora_state,
                    "optimizer_state": optimizer.state_dict(),
                },
                checkpoint_path,
            )

    return system


def build_cross_llm_judge(
    judge_model_name: str, device_name: str = "auto"
) -> Callable[[Sequence[str], Sequence[str], Sequence[str], Sequence[int]], List[int]]:
    """Loads an independent frozen judge CausalLM (e.g., `Qwen/Qwen2.5-7B-Instruct`) to grade
    `Generate` and `Edit` outputs without self-preference bias or paid external APIs."""
    import torch

    from models import detect_device
    from nmdtu_llm_adapter import OpenLLMNMDTUSystem

    device = detect_device(device_name)
    judge_cfg = AdapterConfig(model_name_or_path=judge_model_name, variant="pretrained_zero_shot")
    judge_sys = OpenLLMNMDTUSystem(cfg=judge_cfg, device=device)
    judge_sys.eval()

    @torch.no_grad()
    def _judge(
        concepts: Sequence[str],
        definitions: Sequence[str],
        generated_texts: Sequence[str],
        _targets: Sequence[int],
    ) -> List[int]:
        verdicts: List[int] = []
        bs = 8
        for s in range(0, len(generated_texts), bs):
            out = judge_sys.forward_classify(
                concepts[s : s + bs],
                definitions[s : s + bs],
                generated_texts[s : s + bs],
                grad_enabled=False,
            )
            verdicts.extend(int(x) for x in (out.probs >= 0.5).long().cpu().tolist())
        return verdicts

    return _judge


def run_offline_smoke_test() -> Dict[str, Any]:
    """Runs a fast, 100% offline local verification of dataset loading, `PotemkinBenchmark` CSV parsing,
    32-concept Seen vs. Zero-Shot Unseen partitioning, Mancoridis PR/SE/AURC math, and (if PyTorch is
    installed) a full `TinyMockCausalLM` forward/backward + 4-task evaluation loop."""
    print("[SmokeTest] 1/4 Verifying bilingual counterfactual NL dataset loader...")
    data_dir = _EXPERIMENTS_DIR / "data"
    quads, cmap = load_cf_aca_nl_quadruples(str(data_dir))
    assert len(quads) >= 1200, f"Expected >=1200 quadruples, got {len(quads)}"
    train_q, val_q = split_nl_quadruples(quads, test_ratio=0.20, seed=42)
    assert len(train_q) > 0 and len(val_q) > 0
    print(f"  Loaded {len(quads)} quadruples across {len(cmap)} concepts (train={len(train_q)}, val={len(val_q)}).")

    print("[SmokeTest] 2/4 Verifying official PotemkinBenchmark 32-concept CSV parser & Seen/Unseen split...")
    with tempfile.TemporaryDirectory() as tmp:
        mock_repo = build_mock_potemkin_repo_fixture(Path(tmp) / "PotemkinBenchmark")
        cls_items = load_potemkin_classify_items(mock_repo)
        gen_items = load_potemkin_generation_or_edit_prompts(mock_repo, task="generate")
        edit_items = load_potemkin_generation_or_edit_prompts(mock_repo, task="edit")

        assert len(cls_items) == len(OFFICIAL_32_CONCEPTS) * 2
        n_seen = sum(1 for it in cls_items if it.is_seen_concept)
        n_unseen = sum(1 for it in cls_items if not it.is_seen_concept)
        assert n_seen > 0 and n_unseen > 0, "Expected non-empty Seen and Zero-Shot Unseen splits"
        assert len(gen_items) > 0 and len(edit_items) > 0
        print(
            f"  Parsed {len(cls_items)} classify instances (seen={n_seen}, zero_shot_unseen={n_unseen}), "
            f"generate={len(gen_items)}, edit={len(edit_items)}."
        )

        print("[SmokeTest] 3/4 Verifying Mancoridis Potemkin Rate, SE, AURC & Multi-Seed Aggregator...")
        y_true = [it.label for it in cls_items]
        # Simulate 50% chance baseline (PR = 1.0) vs strong CF-ACA classifier (~90.9%, PR ~ 0.18)
        y_chance = [(i // 2) % 2 for i in range(len(y_true))]
        y_strong = [t if (i % 11 != 0) else (1 - t) for i, t in enumerate(y_true)]
        risk_strong = [0.15 if (i % 11 != 0) else 0.92 for i in range(len(y_true))]

        s_chance = compute_potemkin_statistics(y_true, y_chance)
        s_strong = compute_potemkin_statistics(y_true, y_strong, epistemic_risk_scores=risk_strong)
        assert s_strong["potemkin_rate_uncond"] < s_chance["potemkin_rate_uncond"]
        assert s_strong["aurc"] < (1.0 - s_strong["accuracy"])

        agg = aggregate_multi_seed_metrics(
            [
                {"seed": 42, "classify": s_strong},
                {"seed": 43, "classify": {**s_strong, "potemkin_rate_uncond": s_strong["potemkin_rate_uncond"] + 0.02}},
            ]
        )
        assert "classify.potemkin_rate_uncond" in agg

        torch_report: Dict[str, Any] = {"torch_available": TORCH_AVAILABLE}
        if TORCH_AVAILABLE:
            print("[SmokeTest] 4/4 PyTorch detected — verifying TinyMockCausalLM + 4th-order NMDTU end-to-end...")
            for variant in SUPPORTED_VARIANTS:
                cfg = AdapterConfig(
                    model_name_or_path="tiny-mock",
                    variant=variant,
                    latent_dim=16,
                    nmdtu_rank=8,
                    dyadic_frac_bits=4 if variant == "cf_aca_nmdtu_4th" else None,
                    lora_rank=4,
                    lora_top_layers=1,
                    max_seq_len=64,
                )
                sys_mod = train_single_variant_seed(
                    cfg=cfg,
                    train_quads=train_q[:32],
                    seed=42,
                    steps=4,
                    batch_size=4,
                    device_name="cpu",
                )
                cf_eval = evaluate_heldout_counterfactual_quadruples(sys_mod, val_q[:12], batch_size=4)
                pb_eval = evaluate_system_on_potemkin_benchmark(
                    sys_mod,
                    benchmark_dir=mock_repo,
                    batch_size=8,
                    max_classify_items=16,
                    max_gen_edit_items=6,
                )
                torch_report[variant] = {
                    "params": sys_mod.parameter_summary(),
                    "cf_potemkin_rate": cf_eval["counterfactual_potemkin_rate"],
                    "pb_potemkin_rate": pb_eval["classify_all_32_concepts"]["potemkin_rate_uncond"],
                }
        else:
            print(
                "[SmokeTest] 4/4 Local Python runtime has no PyTorch installed (expected on managed Mac runtime); "
                "PyTorch TinyMockCausalLM smoke test will run automatically as Step 1 on Colab GPU."
            )

    result = {
        "status": "PASSED",
        "quadruples_loaded": len(quads),
        "official_concepts_registered": len(OFFICIAL_32_CONCEPTS),
        "mock_chance_pr": s_chance["potemkin_rate_uncond"],
        "mock_strong_pr": s_strong["potemkin_rate_uncond"],
        "mock_strong_aurc": s_strong["aurc"],
        "torch_smoke": torch_report,
    }
    print("[SmokeTest] ALL CHECKS PASSED:", json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CF-ACA Open-LLM NMDTU Post-Training & Official PotemkinBenchmark Evaluation"
    )
    parser.add_argument("--offline-smoke-test", action="store_true", help="Run 100% offline local verification")
    parser.add_argument("--smoke-test-tiny-torch", action="store_true", help="Run fast PyTorch TinyMockCausalLM test")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument(
        "--variants",
        type=str,
        default="pretrained_zero_shot,lora_sft,cycle_cot_only,factorized_matrix_2nd,cf_aca_nmdtu_4th",
    )
    parser.add_argument("--seeds", type=str, default="42,43,44")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--nmdtu-rank", type=int, default=16)
    parser.add_argument("--atg-rank-sweep", type=str, default="2,4,8,16,32", help="Comma-separated ranks (empty to skip)")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--data-dir", type=str, default=str(_EXPERIMENTS_DIR / "data"))
    parser.add_argument("--benchmark-dir", type=str, default="external/PotemkinBenchmark")
    parser.add_argument("--auto-clone-benchmark", action="store_true")
    parser.add_argument("--max-classify-items", type=int, default=0, help="0 = evaluate all 4,136 instances")
    parser.add_argument("--max-gen-edit-items", type=int, default=64)
    parser.add_argument("--judge-model", type=str, default="", help="Optional independent Cross-LLM judge")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints/open_llm")
    parser.add_argument("--output-dir", type=str, default="experiments/results/open_llm")
    args = parser.parse_args()

    if args.offline_smoke_test:
        run_offline_smoke_test()
        return

    if not TORCH_AVAILABLE:
        raise RuntimeError(
            "PyTorch (`torch`) and `transformers` are required for full Open-LLM training/evaluation. "
            "Run `--offline-smoke-test` locally or execute on Google Colab GPU."
        )

    if args.smoke_test_tiny_torch:
        res = run_offline_smoke_test()
        assert res["torch_smoke"]["torch_available"], "PyTorch not available!"
        return

    bench_dir = ensure_potemkin_repo(Path(args.benchmark_dir), auto_clone=args.auto_clone_benchmark)
    quads, _ = load_cf_aca_nl_quadruples(args.data_dir)
    out_dir = Path(args.output_dir)
    ckpt_root = Path(args.checkpoint_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    judge_fn = build_cross_llm_judge(args.judge_model, args.device) if args.judge_model else None
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    max_cls = args.max_classify_items if args.max_classify_items > 0 else None

    all_variant_summaries: Dict[str, Any] = {}
    for variant in variants:
        seed_runs: List[Dict[str, Any]] = []
        active_seeds = [seeds[0]] if variant == "pretrained_zero_shot" else seeds
        for seed in active_seeds:
            print(f"\n[OpenLLM-CF-ACA] === Variant={variant} | Seed={seed} | Model={args.model} ===")
            train_q, val_q = split_nl_quadruples(quads, test_ratio=0.20, seed=seed)
            cfg = AdapterConfig(
                model_name_or_path=args.model,
                variant=variant,
                latent_dim=args.latent_dim,
                nmdtu_rank=args.nmdtu_rank,
                load_in_4bit=args.load_in_4bit,
            )
            ckpt_file = ckpt_root / f"{variant}_seed{seed}.pt"
            sys_mod = train_single_variant_seed(
                cfg=cfg,
                train_quads=train_q,
                seed=seed,
                steps=args.steps,
                batch_size=args.batch_size,
                lr=args.lr,
                device_name=args.device,
                checkpoint_path=ckpt_file,
            )
            cf_metrics = evaluate_heldout_counterfactual_quadruples(
                sys_mod, val_q, batch_size=args.eval_batch_size
            )
            pb_metrics = evaluate_system_on_potemkin_benchmark(
                sys_mod,
                benchmark_dir=bench_dir,
                batch_size=args.eval_batch_size,
                max_classify_items=max_cls,
                max_gen_edit_items=args.max_gen_edit_items,
                judge_fn=judge_fn,
                artifacts_dir=out_dir / f"{variant}_seed{seed}",
            )
            run_record = {
                "seed": seed,
                "parameters": sys_mod.parameter_summary(),
                "heldout_counterfactual_nl": cf_metrics,
                "official_potemkin_benchmark": pb_metrics,
            }
            seed_runs.append(run_record)
            print(
                f"  -> [Seed {seed}] Counterfactual PR={cf_metrics['counterfactual_potemkin_rate']:.4f} | "
                f"Official 32-Concept Classify PR={pb_metrics['classify_all_32_concepts']['potemkin_rate_uncond']:.4f} "
                f"(Unseen Zero-Shot PR={pb_metrics['classify_unseen_zero_shot_concepts']['potemkin_rate_uncond']:.4f}) | "
                f"Incoherence={pb_metrics['combined_self_incoherence_rate']:.4f}"
            )

            # Free GPU VRAM cleanly before next seed/variant
            del sys_mod
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        all_variant_summaries[variant] = {
            "aggregated_multi_seed": aggregate_multi_seed_metrics(seed_runs),
            "per_seed_runs": seed_runs,
        }
        # Persist incremental summary after every variant
        (out_dir / "open_llm_potemkin_results.json").write_text(
            json.dumps({"model": args.model, "variants": all_variant_summaries}, indent=2),
            encoding="utf-8",
        )

    # Optional ATG Rank R & 4-bit Dyadic Quantization Sweep on Open-LLM Hidden States
    atg_ranks = [int(r.strip()) for r in args.atg_rank_sweep.split(",") if r.strip()]
    atg_sweep_results: List[Dict[str, Any]] = []
    if atg_ranks:
        print(f"\n[OpenLLM-CF-ACA] === Running ATG Steiner Rank Sweep R in {atg_ranks} ===")
        train_q, val_q = split_nl_quadruples(quads, test_ratio=0.20, seed=seeds[0])
        for r in atg_ranks:
            for frac_bits in (None, 4):
                tag = f"rank{r}_{'fp32' if frac_bits is None else 'dyadic4bit'}"
                cfg = AdapterConfig(
                    model_name_or_path=args.model,
                    variant="cf_aca_nmdtu_4th",
                    latent_dim=args.latent_dim,
                    nmdtu_rank=r,
                    dyadic_frac_bits=frac_bits,
                    load_in_4bit=args.load_in_4bit,
                )
                sys_mod = train_single_variant_seed(
                    cfg=cfg,
                    train_quads=train_q,
                    seed=seeds[0],
                    steps=args.steps,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    device_name=args.device,
                    checkpoint_path=ckpt_root / f"atg_{tag}.pt",
                )
                cf_m = evaluate_heldout_counterfactual_quadruples(sys_mod, val_q, batch_size=args.eval_batch_size)
                pb_m = evaluate_system_on_potemkin_benchmark(
                    sys_mod,
                    benchmark_dir=bench_dir,
                    batch_size=args.eval_batch_size,
                    max_classify_items=max_cls,
                    max_gen_edit_items=max(16, args.max_gen_edit_items // 2),
                )
                entry = {
                    "rank": r,
                    "dyadic_frac_bits": frac_bits,
                    "counterfactual_pr": cf_m["counterfactual_potemkin_rate"],
                    "valence_switch_acc": cf_m["valence_switch_acc"],
                    "official_32_classify_pr": pb_m["classify_all_32_concepts"]["potemkin_rate_uncond"],
                    "official_unseen_classify_pr": pb_m["classify_unseen_zero_shot_concepts"]["potemkin_rate_uncond"],
                }
                atg_sweep_results.append(entry)
                print(f"  [ATG R={r:2d} | bits={str(frac_bits):4s}] -> {entry}")

                del sys_mod
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    final_payload = {
        "model": args.model,
        "seeds": seeds,
        "steps": args.steps,
        "variants": all_variant_summaries,
        "atg_rank_sweep": atg_sweep_results,
    }
    out_json = out_dir / "open_llm_potemkin_results.json"
    out_json.write_text(json.dumps(final_payload, indent=2), encoding="utf-8")
    print(f"\n[OpenLLM-CF-ACA] Completed! Full report saved to {out_json}")


if __name__ == "__main__":
    main()
