"""Generates publication-grade 3-panel diagnostic plots from `inlayer_nmdtu_results.json`."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent.parent
    in_json = repo_root / "experiments" / "results" / "open_llm" / "inlayer_nmdtu_results.json"
    out_png = repo_root / "experiments" / "results" / "inlayer_nmdtu_plots.png"

    data = json.loads(in_json.read_text(encoding="utf-8"))
    variants_data = data["variants"]

    order = [
        ("frozen_nmdtu_head", "1. Frozen LLM\n+ 4th-NMDTU Head"),
        ("unfrozen_lora_sft", "2. Top-4 LoRA\nSFT (L1 Only)"),
        ("unfrozen_lora_matrix_2nd", "3. Top-4 LoRA +\nIn-Layer 2nd-Mat"),
        ("unfrozen_inlayer_nmdtu_4th", "4. Top-4 LoRA +\nIn-Layer 4th-NMDTU"),
    ]

    def _m_se(vkey: str, path: str) -> tuple[float, float]:
        agg = variants_data[vkey]["aggregated_multi_seed"][path]
        return float(agg["mean"]), float(agg["se"])

    fig, axes = plt.subplots(1, 3, figsize=(16.6, 5.3), dpi=180)
    x = np.arange(len(order))
    labels = [lbl for _, lbl in order]

    # Panel A: Held-Out Counterfactual Potemkin Rate & Instability (Lower = Better)
    ax0 = axes[0]
    w0 = 0.26
    cf_pr_m = [_m_se(k, "heldout_counterfactual_nl.counterfactual_potemkin_rate")[0] for k, _ in order]
    cf_pr_se = [_m_se(k, "heldout_counterfactual_nl.counterfactual_potemkin_rate")[1] for k, _ in order]
    flip_m = [_m_se(k, "heldout_counterfactual_nl.surface_flip_instability")[0] for k, _ in order]
    flip_se = [_m_se(k, "heldout_counterfactual_nl.surface_flip_instability")[1] for k, _ in order]
    aurc_m = [_m_se(k, "official_potemkin_benchmark.classify_unseen_zero_shot_concepts.aurc")[0] for k, _ in order]
    aurc_se = [_m_se(k, "official_potemkin_benchmark.classify_unseen_zero_shot_concepts.aurc")[1] for k, _ in order]

    bars_cf = ax0.bar(
        x - w0, cf_pr_m, width=w0, yerr=cf_pr_se, capsize=3,
        label="Counterfactual Potemkin Rate (CF_PR)", color="#e15759", alpha=0.92
    )
    ax0.bar(
        x, flip_m, width=w0, yerr=flip_se, capsize=3,
        label="Surface Flip P(f(x)!=f(do(x')))", color="#edc948", edgecolor="#8c7319", alpha=0.92
    )
    ax0.bar(
        x + w0, aurc_m, width=w0, yerr=aurc_se, capsize=3,
        label="Official Unseen Epistemic Risk (AURC)", color="#76b7b2", alpha=0.92
    )
    for rect, val, se in zip(bars_cf, cf_pr_m, cf_pr_se):
        ax0.text(
            rect.get_x() + rect.get_width() / 2.0,
            val + se + 0.022,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color="#9c2527",
        )
    ymax0 = max(max(cf_pr_m), max(flip_m), max(aurc_m))
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels, fontsize=8.3)
    ax0.set_ylim(0.0, max(0.92, ymax0 + 0.24))
    ax0.set_ylabel("Error / Instability Rate (Lower = Better)")
    ax0.set_title("(A) Counterfactual Potemkin Rate & Instability (3 Seeds)", fontsize=9.8, fontweight="bold")
    ax0.legend(fontsize=7.6, loc="upper right", framealpha=0.93)
    ax0.grid(axis="y", alpha=0.3)

    # Panel B: 4-Intervention Counterfactual Accuracy Profile (Higher = Better)
    ax1 = axes[1]
    w1 = 0.19
    anc_m = [_m_se(k, "heldout_counterfactual_nl.anchor_pos_acc")[0] for k, _ in order]
    anc_se = [_m_se(k, "heldout_counterfactual_nl.anchor_pos_acc")[1] for k, _ in order]
    surf_m = [_m_se(k, "heldout_counterfactual_nl.surface_intervened_acc")[0] for k, _ in order]
    surf_se = [_m_se(k, "heldout_counterfactual_nl.surface_intervened_acc")[1] for k, _ in order]
    caus_m = [_m_se(k, "heldout_counterfactual_nl.causal_edit_neg_acc")[0] for k, _ in order]
    caus_se = [_m_se(k, "heldout_counterfactual_nl.causal_edit_neg_acc")[1] for k, _ in order]
    val_m = [_m_se(k, "heldout_counterfactual_nl.valence_switch_acc")[0] for k, _ in order]
    val_se = [_m_se(k, "heldout_counterfactual_nl.valence_switch_acc")[1] for k, _ in order]

    ax1.bar(x - 1.5 * w1, anc_m, width=w1, yerr=anc_se, capsize=2.5, label="Anchor Pos Acc", color="#4e79a7", alpha=0.92)
    ax1.bar(x - 0.5 * w1, surf_m, width=w1, yerr=surf_se, capsize=2.5, label="Surface do(x') Acc", color="#59a14f", alpha=0.92)
    ax1.bar(x + 0.5 * w1, caus_m, width=w1, yerr=caus_se, capsize=2.5, label="Causal Edit do(g') Acc", color="#f28e2b", alpha=0.92)
    bars_val = ax1.bar(x + 1.5 * w1, val_m, width=w1, yerr=val_se, capsize=2.5, label="Valence Switch do(m=-1) Acc", color="#b07aa1", alpha=0.94)
    ax1.axhline(0.50, color="#888888", linestyle="--", linewidth=1.0, label="Random Chance (0.50)")
    for rect, val, se in zip(bars_val, val_m, val_se):
        ax1.text(
            rect.get_x() + rect.get_width() / 2.0,
            val + se + 0.020,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color="#6b3e60",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.3)
    ax1.set_ylim(0.0, 1.25)
    ax1.set_ylabel("Classification Accuracy (Higher = Better)")
    ax1.set_title("(B) 4-View Counterfactual Intervention Accuracy", fontsize=9.8, fontweight="bold")
    ax1.legend(fontsize=7.3, loc="upper left", ncol=2, framealpha=0.93)
    ax1.grid(axis="y", alpha=0.3)

    # Panel C: Official PotemkinBenchmark Zero-Shot & Domain Breakdown (Lower = Better)
    ax2 = axes[2]
    w2 = 0.19
    off_all_m = [_m_se(k, "official_potemkin_benchmark.classify_all_32_concepts.potemkin_rate_uncond")[0] for k, _ in order]
    off_all_se = [_m_se(k, "official_potemkin_benchmark.classify_all_32_concepts.potemkin_rate_uncond")[1] for k, _ in order]
    off_uns_m = [_m_se(k, "official_potemkin_benchmark.classify_unseen_zero_shot_concepts.potemkin_rate_uncond")[0] for k, _ in order]
    off_uns_se = [_m_se(k, "official_potemkin_benchmark.classify_unseen_zero_shot_concepts.potemkin_rate_uncond")[1] for k, _ in order]
    off_gt_m = [_m_se(k, "official_potemkin_benchmark.classify_by_domain.game_theory.potemkin_rate_uncond")[0] for k, _ in order]
    off_gt_se = [_m_se(k, "official_potemkin_benchmark.classify_by_domain.game_theory.potemkin_rate_uncond")[1] for k, _ in order]
    off_psy_m = [_m_se(k, "official_potemkin_benchmark.classify_by_domain.psychology.potemkin_rate_uncond")[0] for k, _ in order]
    off_psy_se = [_m_se(k, "official_potemkin_benchmark.classify_by_domain.psychology.potemkin_rate_uncond")[1] for k, _ in order]

    ax2.bar(x - 1.5 * w2, off_all_m, width=w2, yerr=off_all_se, capsize=2.5, label="Official All-31 PR_uncond", color="#4e79a7", alpha=0.92)
    ax2.bar(x - 0.5 * w2, off_uns_m, width=w2, yerr=off_uns_se, capsize=2.5, label="Zero-Shot Unseen (n=216) PR_uncond", color="#f28e2b", alpha=0.92)
    ax2.bar(x + 0.5 * w2, off_gt_m, width=w2, yerr=off_gt_se, capsize=2.5, label="Game Theory (n=90) PR_uncond", color="#9c755f", alpha=0.92)
    ax2.bar(x + 1.5 * w2, off_psy_m, width=w2, yerr=off_psy_se, capsize=2.5, label="Psychology (n=74) PR_uncond", color="#59a14f", alpha=0.92)
    ax2.axhline(1.0, color="#888888", linestyle="--", linewidth=1.0, label="Chance Baseline (PR = 1.0)")
    ax2.axhline(0.9562, color="#1f4e78", linestyle=":", linewidth=1.2, label="Pretrained Zero-Shot All-31 (0.956)")

    ymin2 = min(min(off_all_m), min(off_uns_m), min(off_gt_m), min(off_psy_m))
    ymax2 = max(max(off_all_m), max(off_uns_m), max(off_gt_m), max(off_psy_m))
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.3)
    ax2.set_ylim(max(0.45, ymin2 - 0.14), max(1.24, ymax2 + 0.18))
    ax2.set_ylabel("Official Potemkin Rate (Lower = Better)")
    ax2.set_title("(C) Official PotemkinBenchmark Domain Transfer", fontsize=9.8, fontweight="bold")
    ax2.legend(fontsize=7.3, loc="upper left", ncol=2, framealpha=0.93)
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png)
    plt.close(fig)
    print(f"Saved Phase-2C diagnostic plot to {out_png}")


if __name__ == "__main__":
    main()
