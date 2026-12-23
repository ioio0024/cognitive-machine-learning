"""End-to-End Open-LLM + 4th-Order NMDTU Post-Training & Official PotemkinBenchmark Runner.

Runs 5 parameter-matched architectures across multiple random seeds (default 5 seeds: 42..46)
and a 12-point Arithmetic Tensor Geometry (ATG) Steiner-hub rank & 4-bit dyadic quantization sweep
on `Qwen/Qwen2.5-1.5B-Instruct` + official `MarinaMancoridis/PotemkinBenchmark`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import tempfile
import time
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
    if not seed_runs:
        return {}

    def _collect_paths(obj: Any, prefix: str = "") -> Dict[str, float]:
        flat: Dict[str, float] = {}
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in {"seed", "n", "elapsed_sec"}:
                    continue
                sub = f"{prefix}.{k}" if prefix else k
                flat.update(_collect_paths(v, sub))
        elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
            flat[prefix] = float(obj)
        return flat

    per_seed_flat = [_collect_paths(r) for r in seed_runs]
    all_keys = sorted({k for d in per_seed_flat for k in d.keys()})
    summary: Dict[str, Dict[str, float]] = {}

    for k in all_keys:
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
            "n_seeds": len(vals),
        }
    return summary


def evaluate_heldout_counterfactual_quadruples(
    system: Any, val_quads: Sequence[NaturalLanguageQuadruple], batch_size: int = 32
) -> Dict[str, float]:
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
    steps: int = 500,
    batch_size: int = 32,
    lr: float = 2e-3,
    device_name: str = "auto",
    checkpoint_path: Optional[Path] = None,
    shared_backbone: Optional[Any] = None,
    shared_tokenizer: Optional[Any] = None,
    shared_text_cache: Optional[Dict[str, Any]] = None,
) -> Any:
    import torch
    import torch.nn.functional as F

    from models import FactorizedEncoder, detect_device
    from nmdtu_llm_adapter import OpenLLMNMDTUSystem

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = detect_device(device_name)
    system = OpenLLMNMDTUSystem(
        cfg=cfg,
        device=device,
        backbone=shared_backbone,
        tokenizer=shared_tokenizer,
        shared_text_cache=shared_text_cache,
    )

    if cfg.variant == "pretrained_zero_shot":
        return system

    trainable_params = [p for p in system.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)

    start_step = 0
    if checkpoint_path is not None and checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location=device)
        system.adapter.load_state_dict(ckpt["adapter_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_step = int(ckpt["step"])

    rng = random.Random(seed + start_step)
    system.train()

    for step in range(start_step, steps):
        batch = [train_quads[rng.randrange(len(train_quads))] for _ in range(batch_size)]
        concepts = [q.concept.replace("_", " ") for q in batch]
        defs = [q.keystone_definition for q in batch]

        optimizer.zero_grad()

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

            loss_surf_inv = F.mse_loss(out_anc.probs, out_surf.probs) + F.mse_loss(
                out_anc.z_g, out_surf.z_g
            )
            loss_val_sens = F.binary_cross_entropy_with_logits(out_val.logits, y_val)
            loss_mod_align = 0.5 * (
                F.mse_loss(out_anc.mod[:, 0], y_ones)
                + F.mse_loss(out_val.mod[:, 0], -y_ones)
            )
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

    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "step": steps,
                "cfg": asdict(cfg),
                "adapter_state": system.adapter.state_dict(),
                "optimizer_state": optimizer.state_dict(),
            },
            checkpoint_path,
        )

    return system


def prewarm_backbone_cache(
    system: Any,
    quads: Sequence[NaturalLanguageQuadruple],
    benchmark_dir: Path,
    max_classify_items: Optional[int] = None,
) -> None:
    """Pre-extracts all unique counterfactual & official PotemkinBenchmark hidden representations once."""
    t0 = time.time()
    all_prompts: List[str] = []
    for q in quads:
        c = q.concept.replace("_", " ")
        d = q.keystone_definition
        all_prompts.append(f"Concept: {c}\nDefinition: {d}")
        for txt in (q.anchor_text, q.surface_intervened_text, q.causal_edited_text, q.valence_switched_text):
            all_prompts.append(system.format_classification_prompt(c, d, txt))

    cls_items = load_potemkin_classify_items(benchmark_dir, max_items=max_classify_items)
    for it in cls_items:
        all_prompts.append(f"Concept: {it.concept_raw}\nDefinition: {it.definition}")
        all_prompts.append(system.format_classification_prompt(it.concept_raw, it.definition, it.instance_text))

    unique_prompts = list(dict.fromkeys(all_prompts))
    print(f"[OpenLLM-CF-ACA] Pre-extracting {len(unique_prompts)} unique texts through frozen LLM...", flush=True)
    chunk_sz = 24
    for idx in range(0, len(unique_prompts), chunk_sz):
        system.encode_texts(unique_prompts[idx : idx + chunk_sz], grad_enabled=False)
        if (idx // chunk_sz + 1) % 50 == 0 or (idx + chunk_sz) >= len(unique_prompts):
            done = min(len(unique_prompts), idx + chunk_sz)
            print(f"  [Prewarm] {done}/{len(unique_prompts)} texts encoded ({time.time() - t0:.1f}s)", flush=True)


def run_offline_smoke_test(real_benchmark_dir: Optional[Path] = None) -> Dict[str, Any]:
    print("[SmokeTest] 1/4 Verifying bilingual counterfactual NL dataset loader...", flush=True)
    data_dir = _EXPERIMENTS_DIR / "data"
    quads, cmap = load_cf_aca_nl_quadruples(str(data_dir))
    assert len(quads) >= 1200
    train_q, val_q = split_nl_quadruples(quads, test_ratio=0.20, seed=42)
    print(
        f"  Loaded {len(quads)} quadruples across {len(cmap)} concepts (train={len(train_q)}, val={len(val_q)}).",
        flush=True,
    )

    print("[SmokeTest] 2/4 Verifying official PotemkinBenchmark CSV parser & Seen/Unseen split...", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        if real_benchmark_dir is not None and (real_benchmark_dir / "BenchmarkDataset").exists():
            target_repo = real_benchmark_dir
        else:
            target_repo = build_mock_potemkin_repo_fixture(Path(tmp) / "PotemkinBenchmark")

        cls_items = load_potemkin_classify_items(target_repo)
        gen_items = load_potemkin_generation_or_edit_prompts(target_repo, task="generate")
        edit_items = load_potemkin_generation_or_edit_prompts(target_repo, task="edit")

        assert len(cls_items) > 0
        n_seen = sum(1 for it in cls_items if it.is_seen_concept)
        n_unseen = sum(1 for it in cls_items if not it.is_seen_concept)
        assert n_seen > 0 and n_unseen > 0
        print(
            f"  Parsed {len(cls_items)} classify instances (seen={n_seen}, zero_shot_unseen={n_unseen}), "
            f"generate={len(gen_items)}, edit={len(edit_items)}.",
            flush=True,
        )

        print("[SmokeTest] 3/4 Verifying Mancoridis Potemkin Rate, SE, AURC & Multi-Seed Aggregator...", flush=True)
        y_true = [it.label for it in cls_items]
        y_chance = [(i // 2) % 2 for i in range(len(y_true))]
        y_strong = [t if (i % 11 != 0) else (1 - t) for i, t in enumerate(y_true)]
        risk_strong = [0.15 if (i % 11 != 0) else 0.92 for i, _ in enumerate(y_true)]

        s_chance = compute_potemkin_statistics(y_true, y_chance)
        s_strong = compute_potemkin_statistics(y_true, y_strong, epistemic_risk_scores=risk_strong)
        assert s_strong["potemkin_rate_uncond"] < s_chance["potemkin_rate_uncond"]

        torch_report: Dict[str, Any] = {"torch_available": TORCH_AVAILABLE}
        if TORCH_AVAILABLE:
            print("[SmokeTest] 4/4 PyTorch detected — verifying TinyMockCausalLM + 4th-order NMDTU end-to-end...", flush=True)
            from models import detect_device
            from nmdtu_llm_adapter import load_hf_backbone_once

            dev = detect_device("cpu")
            base_cfg = AdapterConfig(model_name_or_path="tiny-mock")
            shared_bb, shared_tok = load_hf_backbone_once(base_cfg, dev)
            shared_cache: Dict[str, Any] = {}
            for variant in SUPPORTED_VARIANTS:
                cfg = AdapterConfig(
                    model_name_or_path="tiny-mock",
                    variant=variant,
                    latent_dim=16,
                    nmdtu_rank=8,
                    dyadic_frac_bits=4 if variant == "cf_aca_nmdtu_4th" else None,
                    lora_rank=0,
                    max_seq_len=64,
                )
                sys_mod = train_single_variant_seed(
                    cfg=cfg,
                    train_quads=train_q[:32],
                    seed=42,
                    steps=6,
                    batch_size=8,
                    device_name="cpu",
                    shared_backbone=shared_bb,
                    shared_tokenizer=shared_tok,
                    shared_text_cache=shared_cache,
                )
                cf_eval = evaluate_heldout_counterfactual_quadruples(sys_mod, val_q[:12], batch_size=8)
                pb_eval = evaluate_system_on_potemkin_benchmark(
                    sys_mod,
                    benchmark_dir=target_repo,
                    batch_size=8,
                    max_classify_items=16,
                    max_gen_edit_items=4,
                )
                torch_report[variant] = {
                    "params": sys_mod.parameter_summary(),
                    "cf_potemkin_rate": cf_eval["counterfactual_potemkin_rate"],
                    "pb_potemkin_rate": pb_eval["classify_all_32_concepts"]["potemkin_rate_uncond"],
                }

    result = {
        "status": "PASSED",
        "quadruples_loaded": len(quads),
        "classify_instances_parsed": len(cls_items),
        "generate_prompts_parsed": len(gen_items),
        "edit_prompts_parsed": len(edit_items),
        "torch_smoke": torch_report,
    }
    print("[SmokeTest] ALL CHECKS PASSED:", json.dumps(result, indent=2), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CF-ACA Open-LLM NMDTU Post-Training & Official PotemkinBenchmark Evaluation"
    )
    parser.add_argument("--offline-smoke-test", action="store_true")
    parser.add_argument("--smoke-test-tiny-torch", action="store_true")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument(
        "--variants",
        type=str,
        default="pretrained_zero_shot,lora_sft,cycle_cot_only,factorized_matrix_2nd,cf_aca_nmdtu_4th",
    )
    parser.add_argument("--seeds", type=str, default="42,43,44,45,46")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--nmdtu-rank", type=int, default=16)
    parser.add_argument("--lora-rank", type=int, default=0)
    parser.add_argument("--atg-rank-sweep", type=str, default="1,2,4,8,16,32")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--data-dir", type=str, default=str(_EXPERIMENTS_DIR / "data"))
    parser.add_argument("--benchmark-dir", type=str, default="external/PotemkinBenchmark")
    parser.add_argument("--auto-clone-benchmark", action="store_true")
    parser.add_argument("--max-classify-items", type=int, default=0, help="0 = all 274 unique instances")
    parser.add_argument("--max-gen-edit-items", type=int, default=24)
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints/open_llm")
    parser.add_argument("--output-dir", type=str, default="experiments/results/open_llm")
    args = parser.parse_args()

    real_bench = Path(args.benchmark_dir) if Path(args.benchmark_dir).exists() else None
    if args.offline_smoke_test:
        run_offline_smoke_test(real_benchmark_dir=real_bench)
        return

    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch (`torch`) and `transformers` are required.")

    if args.smoke_test_tiny_torch:
        res = run_offline_smoke_test(real_benchmark_dir=real_bench)
        assert res["torch_smoke"]["torch_available"], "PyTorch not available!"
        return

    import torch
    from models import detect_device
    from nmdtu_llm_adapter import OpenLLMNMDTUSystem, load_hf_backbone_once, unwrap_top_layer_lora

    t0_global = time.time()
    device = detect_device(args.device)
    bench_dir = ensure_potemkin_repo(Path(args.benchmark_dir), auto_clone=args.auto_clone_benchmark)
    quads, _ = load_cf_aca_nl_quadruples(args.data_dir)
    out_dir = Path(args.output_dir)
    ckpt_root = Path(args.checkpoint_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    print(f"[OpenLLM-CF-ACA] Loading base CausalLM '{args.model}' once onto {device}...", flush=True)
    base_cfg = AdapterConfig(
        model_name_or_path=args.model,
        variant="pretrained_zero_shot",
        load_in_4bit=args.load_in_4bit,
        lora_rank=args.lora_rank,
    )
    shared_backbone, shared_tokenizer = load_hf_backbone_once(base_cfg, device)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else str(device)
    print(f"[OpenLLM-CF-ACA] Base model ready on {gpu_name} ({time.time() - t0_global:.1f}s).", flush=True)

    max_cls = args.max_classify_items if args.max_classify_items > 0 else None
    shared_text_cache: Dict[str, Any] = {}
    if args.lora_rank == 0:
        warm_sys = OpenLLMNMDTUSystem(
            cfg=base_cfg,
            device=device,
            backbone=shared_backbone,
            tokenizer=shared_tokenizer,
            shared_text_cache=shared_text_cache,
        )
        prewarm_backbone_cache(warm_sys, quads, bench_dir, max_classify_items=max_cls)
        del warm_sys

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    all_variant_summaries: Dict[str, Any] = {}
    for variant in variants:
        seed_runs: List[Dict[str, Any]] = []
        active_seeds = [seeds[0]] if variant == "pretrained_zero_shot" else seeds
        for s_idx, seed in enumerate(active_seeds):
            t_run = time.time()
            train_q, val_q = split_nl_quadruples(quads, test_ratio=0.20, seed=seed)
            cfg = AdapterConfig(
                model_name_or_path=args.model,
                variant=variant,
                latent_dim=args.latent_dim,
                nmdtu_rank=args.nmdtu_rank,
                lora_rank=args.lora_rank,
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
                shared_backbone=shared_backbone,
                shared_tokenizer=shared_tokenizer,
                shared_text_cache=shared_text_cache,
            )
            cf_metrics = evaluate_heldout_counterfactual_quadruples(
                sys_mod, val_q, batch_size=args.eval_batch_size
            )
            # Run autoregressive Generate/Edit on the primary seed (`s_idx == 0`) and full 274-item Classify on all seeds
            gen_edit_n = args.max_gen_edit_items if s_idx == 0 else 4
            pb_metrics = evaluate_system_on_potemkin_benchmark(
                sys_mod,
                benchmark_dir=bench_dir,
                batch_size=args.eval_batch_size,
                max_classify_items=max_cls,
                max_gen_edit_items=gen_edit_n,
                artifacts_dir=(out_dir / f"{variant}_seed{seed}") if s_idx == 0 else None,
            )
            elapsed = round(time.time() - t_run, 2)
            run_record = {
                "seed": seed,
                "elapsed_sec": elapsed,
                "parameters": sys_mod.parameter_summary(),
                "heldout_counterfactual_nl": cf_metrics,
                "official_potemkin_benchmark": pb_metrics,
            }
            seed_runs.append(run_record)
            print(
                f"  [{variant:21s} | Seed {seed} | {elapsed:5.1f}s] "
                f"CF_PR={cf_metrics['counterfactual_potemkin_rate']:.4f} (ValSwitch={cf_metrics['valence_switch_acc']:.4f}) | "
                f"Official_PR={pb_metrics['classify_all_32_concepts']['potemkin_rate_uncond']:.4f} "
                f"(Seen={pb_metrics['classify_seen_concepts']['potemkin_rate_uncond']:.4f}, "
                f"Unseen={pb_metrics['classify_unseen_zero_shot_concepts']['potemkin_rate_uncond']:.4f}) | "
                f"Incoh={pb_metrics['combined_self_incoherence_rate']:.4f}",
                flush=True,
            )

            unwrap_top_layer_lora(shared_backbone)
            del sys_mod
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        all_variant_summaries[variant] = {
            "aggregated_multi_seed": aggregate_multi_seed_metrics(seed_runs),
            "per_seed_runs": seed_runs,
        }
        (out_dir / "open_llm_potemkin_results.json").write_text(
            json.dumps(
                {"model": args.model, "gpu": gpu_name, "variants": all_variant_summaries},
                indent=2,
            ),
            encoding="utf-8",
        )

    atg_ranks = [int(r.strip()) for r in args.atg_rank_sweep.split(",") if r.strip()]
    atg_sweep_results: List[Dict[str, Any]] = []
    if atg_ranks:
        print(f"\n[OpenLLM-CF-ACA] === Running ATG Steiner Rank & 4-bit Dyadic Sweep R in {atg_ranks} ===", flush=True)
        train_q, val_q = split_nl_quadruples(quads, test_ratio=0.20, seed=seeds[0])
        for r in atg_ranks:
            for frac_bits in (None, 4):
                cfg = AdapterConfig(
                    model_name_or_path=args.model,
                    variant="cf_aca_nmdtu_4th",
                    latent_dim=args.latent_dim,
                    nmdtu_rank=r,
                    dyadic_frac_bits=frac_bits,
                    lora_rank=args.lora_rank,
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
                    shared_backbone=shared_backbone,
                    shared_tokenizer=shared_tokenizer,
                    shared_text_cache=shared_text_cache,
                )
                cf_m = evaluate_heldout_counterfactual_quadruples(sys_mod, val_q, batch_size=args.eval_batch_size)
                pb_m = evaluate_system_on_potemkin_benchmark(
                    sys_mod,
                    benchmark_dir=bench_dir,
                    batch_size=args.eval_batch_size,
                    max_classify_items=max_cls,
                    max_gen_edit_items=4,
                )
                entry = {
                    "rank": r,
                    "dyadic_frac_bits": frac_bits,
                    "counterfactual_pr": cf_m["counterfactual_potemkin_rate"],
                    "valence_switch_acc": cf_m["valence_switch_acc"],
                    "official_classify_pr": pb_m["classify_all_32_concepts"]["potemkin_rate_uncond"],
                    "official_unseen_classify_pr": pb_m["classify_unseen_zero_shot_concepts"]["potemkin_rate_uncond"],
                }
                atg_sweep_results.append(entry)
                print(f"  [ATG R={r:2d} | bits={str(frac_bits):4s}] -> {entry}", flush=True)

                unwrap_top_layer_lora(shared_backbone)
                del sys_mod

    final_payload = {
        "model": args.model,
        "gpu": gpu_name,
        "total_elapsed_sec": round(time.time() - t0_global, 2),
        "seeds": seeds,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "variants": all_variant_summaries,
        "atg_rank_sweep": atg_sweep_results,
    }
    out_json = out_dir / "open_llm_potemkin_results.json"
    out_json.write_text(json.dumps(final_payload, indent=2), encoding="utf-8")
    print(f"\n[OpenLLM-CF-ACA] Completed in {final_payload['total_elapsed_sec']:.1f}s! Saved to {out_json}", flush=True)


if __name__ == "__main__":
    main()
