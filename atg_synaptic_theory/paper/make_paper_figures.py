#!/usr/bin/env python3
"""Generate publication figures for atg_synaptic_theory/paper/ directly from verified JSON metrics."""

from __future__ import annotations

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(HERE, "..", "experiments", "results", "atg_synaptic_verification_metrics.json")
FIG_DIR = os.path.join(HERE, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

with open(JSON_PATH, "r", encoding="utf-8") as f:
    DATA = json.load(f)


def make_fig1() -> None:
    e1_obs = DATA["exp1"]["1-Obs"]
    e1_cf = DATA["exp1"]["1-CF"]
    keys = [
        "act_free_wide_affine",
        "act_free_unshunted_T4_s1.0",
        "act_free_unshunted_T8_s2.6",
        "standard_tanh_nmdtu_T4_s1.0",
        "act_free_shunted_fp64_T4_s1.0",
        "act_free_shunted_fp64_T8_s2.6",
        "act_free_shunted_b4_idste",
        "act_free_shunted_b4_dzste",
    ]
    xlabels = [
        "Wide\nAffine",
        "Unshunted\n(T=4,s=1)",
        "Unshunted\n(T=8,s=2.6)",
        "Std tanh\n(T=4,s=1)",
        "Shunt FP64\n(T=4,s=1)",
        "Shunt FP64\n(T=8,s=2.6)",
        "Shunt b=4\n(Id-STE)",
        "Shunt b=4\n(DZ-STE)",
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.4))
    x = np.arange(len(keys))
    w = 0.36

    # Panel A: Anti-spurious OOD accuracy
    ax = axes[0]
    obs_m = [e1_obs[k]["acc_anti"]["mean"] if e1_obs[k]["acc_anti"]["n_finite"] > 0 else 0.0 for k in keys]
    obs_s = [e1_obs[k]["acc_anti"]["std"] if e1_obs[k]["acc_anti"]["n_finite"] > 1 else 0.0 for k in keys]
    cf_m = [e1_cf[k]["acc_anti"]["mean"] if e1_cf[k]["acc_anti"]["n_finite"] > 0 else 0.0 for k in keys]
    cf_s = [e1_cf[k]["acc_anti"]["std"] if e1_cf[k]["acc_anti"]["n_finite"] > 1 else 0.0 for k in keys]

    ax.bar(x - w / 2, obs_m, w, yerr=obs_s, capsize=2.5, label="1-Obs (Pure ERM, 96% Spur.)", color="#d97724")
    ax.bar(x + w / 2, cf_m, w, yerr=cf_s, capsize=2.5, label="1-CF (Basis-Blind Surface Inv.)", color="#2471a3")
    ax.axhline(0.5, color="#333333", linestyle="--", linewidth=1.0, label="Chance (0.50)")
    ax.text(2, 0.07, "100%\nDIV", ha="center", va="bottom", color="#a93226", fontweight="bold", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8.0)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Anti-Spurious OOD Accuracy (0% Corr.)", fontsize=9.5)
    ax.set_title("(A) Valence-Multiplexed Anti-Spurious Generalization", fontweight="bold", fontsize=10.5)
    ax.legend(loc="upper left", fontsize=8.0)
    ax.grid(axis="y", alpha=0.3)

    # Panel B: Peak state max|r_T| & SFR in 1-CF
    ax = axes[1]
    maxr_m = [e1_cf[k]["max_r"]["mean"] if e1_cf[k]["max_r"]["n_finite"] > 0 else 2.25 for k in keys]
    maxr_s = [e1_cf[k]["max_r"]["std"] if e1_cf[k]["max_r"]["n_finite"] > 0 else 0.0 for k in keys]
    sfr_m = [e1_cf[k]["pr"]["mean"] if e1_cf[k]["pr"]["n_finite"] > 0 else 1.0 for k in keys]
    bar_colors = ["#279b56" if e1_cf[k]["max_r"]["n_finite"] > 0 else "#c0392b" for k in keys]

    for idx in range(len(keys)):
        lbl = "Peak State max|r_T| (1-CF)" if idx == 0 else None
        ax.bar(x[idx] - w / 2, maxr_m[idx], w, yerr=maxr_s[idx], capsize=2.5, color=bar_colors[idx], label=lbl)
    ax.bar(x + w / 2, sfr_m, w, color="#7d6bb3", label="Surface-Flip Rate SFR (1-CF, lower=better)")
    ax.axhline(2.0, color="#1e8449", linestyle="-.", linewidth=1.2, label="Shunting Asymptote M = 2.0")
    ax.text(
        2 - w / 2,
        2.28,
        "∞ (3/3 div)",
        ha="center",
        va="bottom",
        color="#a93226",
        fontweight="bold",
        fontsize=8.2,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8.0)
    ax.set_ylim(0.0, 2.55)
    ax.set_ylabel("State Magnitude / Flip Rate", fontsize=9.5)
    ax.set_title("(B) Shunted Cortical Homeostasis vs. Cubic Blow-Up", fontweight="bold", fontsize=10.5)
    ax.legend(loc="upper right", fontsize=8.0)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig1_exp1_shunting.png"), dpi=180)
    plt.close(fig)


def make_fig2() -> None:
    e2a = DATA["exp2"]["2A-PureERM"]
    e2b = DATA["exp2"]["2B-BoundedLeak"]
    b_keys = ["FP64", "b=6", "b=4", "b=3", "b=2", "b=1", "b=0"]
    x = np.arange(len(b_keys))

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.3))

    ax = axes[0]
    ax.axvspan(2.6, 4.4, color="#d5f5e3", alpha=0.55, label="Renormalization Window (b in {3, 2})")
    ax.plot(x, [e2a[k]["acc_cf"]["mean"] for k in b_keys], "o--", color="#c0392b", linewidth=2.0,
            label="2A Pure ERM: Counterfactual Acc_CF (Thm 3.2b fails)")
    ax.plot(x, [e2b[k]["acc_cf"]["mean"] for k in b_keys], "s-", color="#1e8449", linewidth=2.2,
            label="2B Bounded Leak: Counterfactual Acc_CF")
    ax.plot(x, [e2b[k]["acc_id"]["mean"] for k in b_keys], "^:", color="#2874a6", linewidth=1.8,
            label="2B Bounded Leak: In-Dist Acc_ID")
    ax.axhline(e2b["FP64_strongL2"]["acc_cf"]["mean"], color="#333333", linestyle="-.", linewidth=1.2,
               label=f"2B FP64 Strong-L2 (5e-2) Acc_CF = {e2b['FP64_strongL2']['acc_cf']['mean']:.4f}")
    ax.set_xticks(x)
    ax.set_xticklabels(b_keys, fontsize=8.8)
    ax.set_ylim(0.0, 1.08)
    ax.set_xlabel("Synaptic & Activation Dyadic Precision (Fractional Bits b)", fontsize=9.2)
    ax.set_ylabel("Classification Accuracy", fontsize=9.5)
    ax.set_title("(A) Pure ERM Failure (Thm 3.2b) vs. Bounded-Leak Window", fontweight="bold", fontsize=10.5)
    ax.legend(loc="lower left", fontsize=7.8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(x, [e2a[k]["pr"]["mean"] for k in b_keys], "o--", color="#c0392b", linewidth=2.0,
            label="2A Pure ERM: Surface-Flip Rate SFR")
    ax.plot(x, [e2b[k]["pr"]["mean"] for k in b_keys], "s-", color="#d35400", linewidth=2.2,
            label="2B Bounded Leak: Surface-Flip Rate SFR (↓)")
    ax.plot(x, [e2b[k]["u_zero_frac"]["mean"] for k in b_keys], "d-", color="#6c5ce7", linewidth=2.0,
            label="2B Exact Weight Zero Sparsity U_zero (↑)")
    ax.axhline(e2b["FP64_strongL2"]["pr"]["mean"], color="#333333", linestyle="-.", linewidth=1.2,
               label=f"2B FP64 Strong-L2 SFR = {e2b['FP64_strongL2']['pr']['mean']:.4f}")
    ax.set_xticks(x)
    ax.set_xticklabels(b_keys, fontsize=8.8)
    ax.set_ylim(-0.04, 1.08)
    ax.set_xlabel("Synaptic & Activation Dyadic Precision (Fractional Bits b)", fontsize=9.2)
    ax.set_ylabel("Surface-Flip Rate / Zero-Weight Fraction", fontsize=9.5)
    ax.set_title("(B) Dead-Zone Weight Annihilation vs. Collapse (b <= 1)", fontweight="bold", fontsize=10.5)
    ax.legend(loc="center left", fontsize=7.8)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig2_exp2_renormalization.png"), dpi=180)
    plt.close(fig)


def make_fig3() -> None:
    e3 = DATA["exp3"]
    e4 = DATA["exp4"]

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.4))

    ax = axes[0]
    variants = ["learned_w_with_bias", "pure_hub_zero_bias"]
    vlabels = ["Biased Readout\n(w + b_out != 0)", "Zero-Bias Homogeneous Hub\n(pure_hub_zero_bias)"]
    x = np.arange(2)
    w = 0.15
    metrics = [
        ("unanimous_seen_cov", "Unanimous Seen Cov (↑)", "#2874a6"),
        ("unanimous_ood_abstain", "Unanimous Orth-OOD Abst (↑)", "#1abc9c"),
        ("unanimous_interp_abstain", "Unanimous Interp-OOD Abst (↑)", "#7d6bb3"),
        ("stoch_aurc", "Val-Calib Stoch AURC (Seen+Orth, ↓)", "#d35400"),
        ("det_aurc", "Val-Calib Det Margin AURC (Seen+Orth, ↓)", "#f1c40f"),
    ]
    for idx, (mkey, mlbl, col) in enumerate(metrics):
        vals = [e3[v][mkey]["mean"] for v in variants]
        ax.bar(x + (idx - 2) * w, vals, w, label=mlbl, color=col)
    ax.set_xticks(x)
    ax.set_xticklabels(vlabels, fontsize=8.8)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Coverage / Abstention / AURC", fontsize=9.5)
    ax.set_title("(A) Exp 3: Stochastic Rounding Gate & Bias/Interp Limits", fontweight="bold", fontsize=10.5)
    ax.legend(loc="upper right", fontsize=7.5)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    k4 = [
        "4-I_naive_4factor_96corr",
        "4-II_orth_apical_96corr",
        "4-III_FP64_decorr",
        "4-III_b4_tdiv_lowLR_stall",
        "4-III_b4_stoch_lowLR",
        "4-III_b4_tdiv_highLR",
        "4-III_b4_tdiv_ungated_leak",
    ]
    l4 = [
        "4-I Naive\n4-Mat",
        "4-II OrthV\n96% Corr",
        "4-III FP64\nDecorr",
        "4-III b=4\ntdiv Stall",
        "4-III b=4\nStoch (LowLR)",
        "4-III b=4\ntdiv HighLR",
        "4-III b=4\ntdiv Leak",
    ]
    x4 = np.arange(len(k4))
    w4 = 0.36
    id_m = [e4[k]["acc_id"]["mean"] for k in k4]
    id_s = [e4[k]["acc_id"]["std"] for k in k4]
    anti_m = [e4[k]["acc_anti"]["mean"] for k in k4]
    anti_s = [e4[k]["acc_anti"]["std"] for k in k4]
    anti_cols = ["#c0392b" if k == "4-III_b4_tdiv_lowLR_stall" else "#279b56" for k in k4]

    ax.bar(x4 - w4 / 2, id_m, w4, yerr=id_s, capsize=2.5, color="#9dc3e6", label="Confounded Test Acc (96% Corr.)")
    for idx in range(len(k4)):
        lbl = "Anti-Spurious OOD Acc (0% Corr.)" if idx == 0 else None
        ax.bar(x4[idx] + w4 / 2, anti_m[idx], w4, yerr=anti_s[idx], capsize=2.5, color=anti_cols[idx], label=lbl)
    ax.axhline(0.5, color="#333333", linestyle="--", linewidth=1.0)
    ax.text(3 + w4 / 2, 0.54, "||U||=0\nStalled", ha="center", va="bottom", color="#a93226",
            fontweight="bold", fontsize=8.0)
    ax.set_xticks(x4)
    ax.set_xticklabels(l4, fontsize=7.8)
    ax.set_ylim(0.0, 1.13)
    ax.set_ylabel("Backprop-Free Classification Accuracy", fontsize=9.5)
    ax.set_title("(B) Exp 4: Local 3-Factor Plasticity (Unaligned Orth. V)", fontweight="bold", fontsize=10.5)
    ax.legend(loc="upper left", fontsize=8.0)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig3_exp3_4_plasticity.png"), dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated fig1, fig2, fig3 cleanly in", FIG_DIR)
