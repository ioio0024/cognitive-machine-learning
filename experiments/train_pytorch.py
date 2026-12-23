"""CF-ACA Phase-1 & Phase-2 PyTorch Training & Evaluation Runner (M4 Mac MPS / Google Colab CUDA).

Supports:
- Automatic device selection (`cuda` on Colab A100/L4/G4, `mps` on Apple M4, or `cpu`).
- Google Drive checkpointing & automatic step-level resume for Colab's 24-hour runtime cap.
- Experiment A: 4-way ablation (Baseline ERM, Cycle-Only, Factorized Matrix, Full CF-ACA NMDTU).
- Experiment B: Arithmetic Tensor Geometry (ATG) Steiner-hub rank `R` & dyadic bit-width `b` sweep.

Usage:
  # Local M4 Mac (inside a PyTorch venv):
  python3 experiments/train_pytorch.py --output-dir experiments/results_pytorch

  # Google Colab (with Drive mounted for 24h auto-resume):
  python3 experiments/train_pytorch.py \
      --checkpoint-dir /content/drive/MyDrive/cf_aca_ckpt \
      --output-dir /content/drive/MyDrive/cf_aca_out
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

from models import CFACAConceptSystem, FactorizedEncoder, detect_device
from tasks import NeuromodulatedPotemkinBenchmark


def evaluate_model(
    model: CFACAConceptSystem,
    bench: NeuromodulatedPotemkinBenchmark,
    device: torch.device,
    n_eval: int = 3000,
) -> Dict[str, float]:
    model.eval()
    with torch.no_grad():
        app_batch = bench.sample_batch(n_eval, mode="interventional_apply", device=device)
        val_batch = bench.sample_batch(n_eval, mode="valence_inversion", device=device)

        # 1. Definition Keystone Accuracy (D_def)
        concept_targets = torch.argmax(app_batch.apical, dim=-1)
        def_logits = model.def_head(app_batch.apical)
        def_preds = torch.argmax(def_logits, dim=-1)
        def_ok = def_preds == concept_targets
        def_acc = float(def_ok.float().mean().item())

        # 2. Fresh-Instance 3-Way Application Accuracy & Conditional Mancoridis Potemkin Rate
        indep_app_out = model(app_batch.obs, app_batch.apical, app_batch.mod)
        app_preds = (torch.sigmoid(indep_app_out.logits) >= 0.5).float()
        apply_acc = float((app_preds == app_batch.labels).float().mean().item())
        if def_ok.sum().item() > 0:
            fail_given_def = (app_preds[def_ok] != app_batch.labels[def_ok]).float().mean().item()
        else:
            fail_given_def = 0.5
        potemkin_rate = min(1.0, 2.0 * float(fail_given_def))

        # 3. Valence-switched neuromodulatory multiplexing accuracy (5-HT / aversive polarity)
        val_out = model(val_batch.obs, val_batch.apical, val_batch.mod)
        valence_acc = float(((torch.sigmoid(val_out.logits) >= 0.5).float() == val_batch.labels).float().mean().item())

        # 4. Self-Incoherence Score: 2 * P(D_cls(D_gen(c, m, y), c) != y)
        target_y = torch.randint(0, 2, (n_eval,), device=device).float()
        z_seed = F.normalize(torch.randn(n_eval, model.latent_dim, device=device), dim=-1)
        gen_obs = model.generate_instance(app_batch.apical, app_batch.mod, target_y, z_seed)
        recls_out = model(gen_obs, app_batch.apical, app_batch.mod)
        recls_preds = (torch.sigmoid(recls_out.logits) >= 0.5).float()
        mismatch = float((recls_preds != target_y).float().mean().item())
        incoherence_score = min(1.0, 2.0 * mismatch)

    return {
        "definition_keystone_acc": round(def_acc, 4),
        "apply_acc": round(apply_acc, 4),
        "valence_switch_acc": round(valence_acc, 4),
        "potemkin_rate": round(potemkin_rate, 4),
        "incoherence_score": round(incoherence_score, 4),
    }


def train_variant(
    variant: str,
    bench: NeuromodulatedPotemkinBenchmark,
    device: torch.device,
    rank: int = 16,
    frac_bits: Optional[int] = None,
    steps: int = 900,
    batch_size: int = 256,
    checkpoint_path: Optional[Path] = None,
) -> Dict[str, float]:
    torch.manual_seed(42)
    model = CFACAConceptSystem(
        obs_dim=bench.obs_dim,
        apical_dim=bench.apical_dim,
        mod_dim=bench.mod_dim,
        latent_dim=32,
        rank=rank,
        variant=variant,
        frac_bits=frac_bits,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)

    start_step = 0
    if checkpoint_path is not None and checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt["step"])

    model.train()
    for step in range(start_step, steps):
        batch = bench.sample_batch(batch_size, mode="train_observational", device=device)
        optimizer.zero_grad()

        # Declarative definition keystone loss
        concept_targets = torch.argmax(batch.apical, dim=-1)
        loss_def = F.cross_entropy(model.def_head(batch.apical), concept_targets)

        out = model(batch.obs, batch.apical, batch.mod)
        loss_l1 = F.binary_cross_entropy_with_logits(out.logits, batch.labels)
        loss = loss_def + loss_l1

        # Cycle consistency loss L_cycle
        if variant in {"cycle_only", "cf_aca_factorized_matrix", "cf_aca_nmdtu"}:
            target_y = torch.randint(0, 2, (batch_size,), device=device).float()
            gen_obs = model.generate_instance(batch.apical, batch.mod, target_y, out.z_x.detach())
            recls = model(gen_obs, batch.apical, batch.mod)
            loss_cycle = F.binary_cross_entropy_with_logits(recls.logits, target_y)
            loss = loss + 0.6 * loss_cycle

        # Factorized & Counterfactual Interventional Loss L_intervention (Theorem 2.4a)
        if variant in {"cf_aca_factorized_matrix", "cf_aca_nmdtu"}:
            out_surf = model(batch.obs_surf_intervened, batch.apical, batch.mod)
            out_caus = model(batch.obs_caus_intervened, batch.apical, batch.mod)

            loss_surf_inv = F.mse_loss(torch.sigmoid(out.logits), torch.sigmoid(out_surf.logits)) + F.mse_loss(
                out.z_g, out_surf.z_g
            )
            loss_caus_sens = F.binary_cross_entropy_with_logits(out_caus.logits, batch.labels_caus_flipped)
            loss_orth = FactorizedEncoder.orthogonality_loss(out.z_g, out.z_x)

            loss = loss + 1.5 * loss_surf_inv + 1.0 * loss_caus_sens + 0.5 * loss_orth

        loss.backward()
        optimizer.step()

        if checkpoint_path is not None and (step + 1) % 250 == 0:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step + 1},
                checkpoint_path,
            )

    return evaluate_model(model, bench, device=device)


def main() -> None:
    parser = argparse.ArgumentParser(description="CF-ACA PyTorch Empirical Benchmark Runner")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--checkpoint-dir", type=str, default="")
    parser.add_argument("--output-dir", type=str, default="experiments/results_pytorch")
    args = parser.parse_args()

    device = detect_device(args.device)
    print(f"[CF-ACA] Running PyTorch benchmark on device: {device}")
    bench = NeuromodulatedPotemkinBenchmark(num_concepts=16, shortcut_corr=0.96, seed=42)
    ckpt_root = Path(args.checkpoint_dir) if args.checkpoint_dir else None
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ablation_results: Dict[str, Dict[str, float]] = {}
    for variant in ["baseline_matrix_erm", "cycle_only", "cf_aca_factorized_matrix", "cf_aca_nmdtu"]:
        ckpt = (ckpt_root / f"{variant}.pt") if ckpt_root else None
        metrics = train_variant(variant, bench, device=device, rank=16, steps=args.steps, checkpoint_path=ckpt)
        ablation_results[variant] = metrics
        print(f"  {variant:26s} -> {metrics}")

    rank_sweep: List[Dict[str, float]] = []
    for r in [1, 2, 4, 8, 12, 16, 24, 32]:
        m_fp = train_variant("cf_aca_nmdtu", bench, device=device, rank=r, frac_bits=None, steps=args.steps)
        m_q4 = train_variant("cf_aca_nmdtu", bench, device=device, rank=r, frac_bits=4, steps=args.steps)
        entry = {
            "rank": r,
            "potemkin_fp32": m_fp["potemkin_rate"],
            "apply_acc_fp32": m_fp["apply_acc"],
            "potemkin_dyadic_4bit": m_q4["potemkin_rate"],
            "apply_acc_dyadic_4bit": m_q4["apply_acc"],
        }
        rank_sweep.append(entry)
        print(f"  [ATG Rank R={r:2d}] FP32 Potemkin={m_fp['potemkin_rate']:.3f} | 4-bit Dyadic Potemkin={m_q4['potemkin_rate']:.3f}")

    summary = {"device": str(device), "ablation": ablation_results, "atg_rank_sweep": rank_sweep}
    (out_dir / "pytorch_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[CF-ACA] Saved results to {out_dir / 'pytorch_metrics.json'}")


if __name__ == "__main__":
    main()
