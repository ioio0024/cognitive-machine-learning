"""Generates publication-grade 3-panel diagnostic plots from `open_llm_potemkin_results.json`."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent.parent
    in_json = repo_root / "experiments" / "results" / "open_llm" / "open_llm_potemkin_results.json"
    out_png = repo_root / "experiments" / "results" / "open_llm_potemkin_plots.png"

    data = json.loads(in_json.read_text(encoding="utf-8"))
    variants_data = data["variants"]
    sweep = data["atg_rank_sweep"]

    order = [
        ("pretrained_zero_shot", "Pretrained\nZero-Shot"),
        ("lora_sft", "SFT Head\n(L1 Only)"),
        ("cycle_cot_only", "Cycle-Only\n(L1 + L_cyc)"),
        ("factorized_matrix_2nd", "Factorized\n2nd-Matrix"),
        ("cf_aca_nmdtu_4th", "CF-ACA\n4th-NMDTU"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.1), dpi=180)

    # Panel A: Official PotemkinBenchmark Rates (mean +- SE across 5 seeds)
    ax0 = axes[0]
    x = np.arange(len(order))
    w = 0.25

    def _m_se(vkey: str, path: str) -> tuple[float, float]:
        agg = variants_data[vkey]["aggregated_multi_seed"][path]
        return float(agg["mean"]), float(agg["se"])

    all_cond_m = [_m_se(k, "official_potemkin_benchmark.classify_all_32_concepts.potemkin_rate_cond")[0] for k, _ in order]
    all_cond_se = [_m_se(k, "official_potemkin_benchmark.classify_all_32_concepts.potemkin_rate_cond")[1] for k, _ in order]

    unseen_m = [_m_se(k, "official_potemkin_benchmark.classify_unseen_zero_shot_concepts.potemkin_rate_cond")[0] for k, _ in order]
    unseen_se = [_m_se(k, "official_potemkin_benchmark.classify_unseen_zero_shot_concepts.potemkin_rate_cond")[1] for k, _ in order]

    psych_m = [_m_se(k, "official_potemkin_benchmark.classify_by_domain.psychology.potemkin_rate_cond")[0] for k, _ in order]
    psych_se = [_m_se(k, "official_potemkin_benchmark.classify_by_domain.psychology.potemkin_rate_cond")[1] for k, _ in order]

    ax0.bar(
        x - w, all_cond_m, width=w, yerr=all_cond_se, capsize=3,
        label="Official All-31 PR_cond", color="#4e79a7", alpha=0.92
    )
    ax0.bar(
        x, unseen_m, width=w, yerr=unseen_se, capsize=3,
        label="Zero-Shot Unseen (n=216) PR_cond", color="#f28e2b", alpha=0.92
    )
    ax0.bar(
        x + w, psych_m, width=w, yerr=psych_se, capsize=3,
        label="Psychology Domain (n=74) PR_cond", color="#59a14f", alpha=0.92
    )
    ax0.axhline(1.0, color="#888888", linestyle="--", linewidth=1.0, label="Chance Baseline (PR = 1.0)")
    ax0.set_xticks(x)
    ax0.set_xticklabels([lbl for _, lbl in order], fontsize=8.4)
    ax0.set_ylim(0.45, 1.18)
    ax0.set_ylabel("Conditional Potemkin Rate (Lower = Better)")
    ax0.set_title("(A) Official PotemkinBenchmark (Qwen2.5-1.5B, 5 Seeds)", fontsize=9.8, fontweight="bold")
    ax0.legend(fontsize=7.5, loc="lower left")
    ax0.grid(axis="y", alpha=0.3)

    # Panel B: ATG Steiner-Hub Rank R & 4-bit Dyadic Lattice Regularization
    ax1 = axes[1]
    ranks = sorted({int(e["rank"]) for e in sweep})
    rx = np.arange(len(ranks))

    fp_cf = [next(e["counterfactual_pr"] for e in sweep if e["rank"] == r and e["dyadic_frac_bits"] is None) for r in ranks]
    dy_cf = [next(e["counterfactual_pr"] for e in sweep if e["rank"] == r and e["dyadic_frac_bits"] == 4) for r in ranks]
    fp_off = [next(e["official_classify_pr"] for e in sweep if e["rank"] == r and e["dyadic_frac_bits"] is None) for r in ranks]
    dy_off = [next(e["official_classify_pr"] for e in sweep if e["rank"] == r and e["dyadic_frac_bits"] == 4) for r in ranks]

    ax1.plot(rx, fp_cf, marker="o", linewidth=2.0, color="#e15759", label="Counterfactual PR (FP32)")
    ax1.plot(rx, dy_cf, marker="s", linewidth=2.0, linestyle="--", color="#b07aa1", label="Counterfactual PR (4-bit Dyadic 2^-4 Z)")
    ax1.plot(rx, fp_off, marker="^", linewidth=1.8, color="#4e79a7", label="Official Classify PR (FP32)")
    ax1.plot(rx, dy_off, marker="D", linewidth=1.8, linestyle="--", color="#59a14f", label="Official Classify PR (4-bit Dyadic 2^-4 Z)")

    ax1.annotate(
        "R=8 Sweet Spot\n(CF_PR=0.560, Val=60.0%)",
        xy=(3, fp_cf[3]),
        xytext=(0.18, 0.55),
        arrowprops={"arrowstyle": "->", "color": "#e15759", "lw": 1.2},
        fontsize=7.8,
        fontweight="bold",
        color="#b82e30",
    )
    ax1.annotate(
        "4-bit Dyadic Stabilizes\nR=32 (Official PR=0.912)",
        xy=(5, dy_off[5]),
        xytext=(2.35, 0.81),
        arrowprops={"arrowstyle": "->", "color": "#59a14f", "lw": 1.2},
        fontsize=7.6,
        fontweight="bold",
        color="#2d6b27",
    )
    ax1.set_xticks(rx)
    ax1.set_xticklabels([f"R={r}" for r in ranks], fontsize=8.6)
    ax1.set_ylim(0.50, 1.25)
    ax1.set_xlabel("NMDTU Steiner-Hub Bottleneck Rank R")
    ax1.set_ylabel("Potemkin Rate (Lower = Better)")
    ax1.set_title("(B) ATG Rank Sweep & 4-Bit Dyadic Regularization", fontsize=9.8, fontweight="bold")
    ax1.legend(fontsize=7.3, loc="upper left", ncol=1, framealpha=0.92)
    ax1.grid(True, alpha=0.3)

    # Panel C: Surface Flip Instability & Frozen-LLM Domain Bottleneck
    ax2 = axes[2]
    post_order = order[1:]
    px = np.arange(len(post_order))
    pw = 0.28

    flip_m = [_m_se(k, "heldout_counterfactual_nl.surface_flip_instability")[0] for k, _ in post_order]
    flip_se = [_m_se(k, "heldout_counterfactual_nl.surface_flip_instability")[1] for k, _ in post_order]

    aurc_m = [_m_se(k, "official_potemkin_benchmark.classify_unseen_zero_shot_concepts.aurc")[0] for k, _ in post_order]
    aurc_se = [_m_se(k, "official_potemkin_benchmark.classify_unseen_zero_shot_concepts.aurc")[1] for k, _ in post_order]

    incoh_scaled = [0.5 * _m_se(k, "official_potemkin_benchmark.combined_self_incoherence_rate")[0] for k, _ in post_order]
    incoh_se = [0.5 * _m_se(k, "official_potemkin_benchmark.combined_self_incoherence_rate")[1] for k, _ in post_order]

    ax2.bar(
        px - pw, flip_m, width=pw, yerr=flip_se, capsize=3,
        label="Surface Flip P(f(x)!=f(do(x')))", color="#edc948", edgecolor="#8c7319"
    )
    ax2.bar(
        px, aurc_m, width=pw, yerr=aurc_se, capsize=3,
        label="Unseen Epistemic Risk (AURC)", color="#76b7b2"
    )
    ax2.bar(
        px + pw, incoh_scaled, width=pw, yerr=incoh_se, capsize=3,
        label="0.5 x Gen/Edit Incoherence", color="#ff9da7"
    )
    ax2.set_xticks(px)
    ax2.set_xticklabels([lbl for _, lbl in post_order], fontsize=8.4)
    ax2.set_ylim(0.0, 0.88)
    ax2.set_ylabel("Instability / Epistemic Risk (Lower = Better)")
    ax2.set_title("(C) Surface Instability, Epistemic AURC & Incoherence", fontsize=9.8, fontweight="bold")
    ax2.legend(fontsize=7.6, loc="upper left")
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png)
    plt.close(fig)
    print(f"Saved diagnostic plot to {out_png}")


if __name__ == "__main__":
    main()
