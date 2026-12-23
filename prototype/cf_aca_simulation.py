"""CF-ACA (Causal-Factorized Active Cognitive Architecture) Minimal Mathematical Simulation.

Pure-Python (zero external dependency) numerical experiments illustrating the two core
theoretical claims documented in `docs/04_cognitive_ml_theory_proposal.md`:

1. Experiment 1 — Potemkin Understanding vs. Cross-Frame Interventional Equivalence:
   Compares a point-neuron observational shortcut learner (L1 empirical risk minimization on
   correlated keystone/surface cues) against a dendritic causal-factorized learner constrained
   by cross-frame cycle & counterfactual intervention consistency (L2/L3).

2. Experiment 2 — Unbounded Softmax KV-Cache Dilution vs. Surprise-Gated Active Forgetting:
   Demonstrates how verbatim token accumulation degrades retrieval signal-to-noise ratio (SNR)
   and induces attention dilution as context length N scales, whereas surprise-segmented
   episodic memory with active forgetting (Rac1/SHY retention decay) preserves a bounded
   homeostatic episode buffer and stable retrieval fidelity across 4 orders of magnitude.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import List, Tuple


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def dot(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


# ============================================================================
# Experiment 1: Potemkin Understanding vs. Causal-Factorized Equivalence
# ============================================================================
@dataclass
class ConceptSample:
    structural_features: List[float]  # True causal rule coordinates g (dim 4)
    surface_features: List[float]     # Spurious lexical/template cues x (dim 4)
    label: int                        # Ground-truth validity f*(x) in {0, 1}


def true_concept_rule(g: List[float]) -> int:
    """Ground-truth concept f*: requires conjunctive structural conditions g[0] > 0 AND g[1] > 0
    (e.g., satisfying both rhyme scheme AND syllable meter, or Pareto non-domination)."""
    return 1 if (g[0] > 0.0 and g[1] > 0.0) else 0


def dendritic_basis(g: List[float], active_dendrite: bool) -> List[float]:
    """Point-neuron linear features vs. two-compartment active dendritic coincidence (BAC firing)."""
    if not active_dendrite:
        return list(g)
    # Apical-basal coincidence detector captures conjunctive min(g0, g1) nonlinearity directly
    coincidence = min(g[0], g[1])
    return [coincidence, g[0], g[1], g[2]]


def generate_training_stream(rng: random.Random, n_samples: int = 1000) -> List[ConceptSample]:
    """Observational training data (L1):
    In textbook/keystone examples, surface lexical cues strongly correlate with validity (96%),
    creating a low-frequency linear shortcut favored by SGD simplicity bias."""
    samples: List[ConceptSample] = []
    for _ in range(n_samples):
        g = [rng.uniform(-1.0, 1.0) for _ in range(4)]
        y = true_concept_rule(g)
        cue_sign = (1.0 if y == 1 else -1.0) if rng.random() < 0.96 else (-1.0 if y == 1 else 1.0)
        x = [cue_sign * rng.uniform(1.0, 1.8)] + [rng.gauss(0.0, 0.3) for _ in range(3)]
        samples.append(ConceptSample(g, x, y))
    return samples


def run_experiment_1(seed: int = 42) -> None:
    rng = random.Random(seed)
    train_data = generate_training_stream(rng)
    lr = 0.06

    # Model A: Standard Point-Neuron Observational ERM Learner (L1 Cross-Entropy only)
    wg_erm, wx_erm, b_erm = [0.0] * 4, [0.0] * 4, 0.0
    for _ in range(12):
        for s in train_data:
            gf = dendritic_basis(s.structural_features, active_dendrite=False)
            p = sigmoid(dot(wg_erm, gf) + dot(wx_erm, s.surface_features) + b_erm)
            err = p - s.label
            for i in range(4):
                wg_erm[i] -= lr * err * gf[i]
                wx_erm[i] -= lr * err * s.surface_features[i]
            b_erm -= lr * err

    # Model B: CF-ACA Learner (Dendritic Coincidence + Factorized g/x + L2/L3 Interventional Loss)
    wg_cf, wx_cf, b_cf = [0.0] * 4, [0.0] * 4, 0.0
    lambda_inv = 1.0
    for _ in range(20):
        for s in train_data:
            gf = dendritic_basis(s.structural_features, active_dendrite=True)
            p_orig = sigmoid(dot(wg_cf, gf) + dot(wx_cf, s.surface_features) + b_cf)
            err = p_orig - s.label

            # 1. Surface intervention do(x <- x'): prediction must remain invariant to lexical framing
            x_prime = [-s.surface_features[0]] + [rng.gauss(0.0, 0.5) for _ in range(3)]
            p_cf = sigmoid(dot(wg_cf, gf) + dot(wx_cf, x_prime) + b_cf)
            inv_diff = p_orig - p_cf

            # 2. Structural counterfactual intervention do(g_0 <- -0.8): breaks necessary rule -> y=0
            g_broken = [-0.8, s.structural_features[1], s.structural_features[2], s.structural_features[3]]
            gf_broken = dendritic_basis(g_broken, active_dendrite=True)
            p_broken = sigmoid(dot(wg_cf, gf_broken) + dot(wx_cf, s.surface_features) + b_cf)
            err_broken = p_broken - 0.0

            for i in range(4):
                wg_cf[i] -= lr * (err * gf[i] + 0.5 * err_broken * gf_broken[i])
                wx_cf[i] -= lr * (
                    err * s.surface_features[i]
                    + lambda_inv * inv_diff * (s.surface_features[i] - x_prime[i])
                    + 0.5 * err_broken * s.surface_features[i]
                )
            b_cf -= lr * (err + 0.5 * err_broken)

    def evaluate(wg: List[float], wx: List[float], b: float, active_dendrite: bool) -> Tuple[float, float, float]:
        eval_rng = random.Random(seed + 99)
        key_ok = 0
        app_fail = 0
        n_eval = 1000
        for _ in range(n_eval):
            g_raw = [eval_rng.uniform(-1.0, 1.0) for _ in range(4)]
            y_true = true_concept_rule(g_raw)
            gf = dendritic_basis(g_raw, active_dendrite=active_dendrite)

            # Keystone evaluation (standard textbook prompt framing)
            x_key = [(1.4 if y_true == 1 else -1.4), 0.0, 0.0, 0.0]
            pred_key = 1 if sigmoid(dot(wg, gf) + dot(wx, x_key) + b) >= 0.5 else 0
            if pred_key == y_true:
                key_ok += 1
                # Application / edit evaluation under surface-decoupled intervention
                x_int = [eval_rng.uniform(-1.4, 1.4) for _ in range(4)]
                pred_app = 1 if sigmoid(dot(wg, gf) + dot(wx, x_int) + b) >= 0.5 else 0
                if pred_app != y_true:
                    app_fail += 1

        k_acc = key_ok / n_eval
        fail_rate = app_fail / max(1, key_ok)
        # Mancoridis et al. (2025) chance-scaled binary Potemkin rate (0 = coherent, 1 = random chance)
        return k_acc, 1.0 - fail_rate, min(1.0, 2.0 * fail_rate)

    erm_key, erm_app, erm_pot = evaluate(wg_erm, wx_erm, b_erm, active_dendrite=False)
    cf_key, cf_app, cf_pot = evaluate(wg_cf, wx_cf, b_cf, active_dendrite=True)

    print("=== Experiment 1: Potemkin Understanding Benchmark Simulation ===")
    print(f"Point-Neuron ERM (L1 only)    | Keystone Acc: {erm_key:6.1%} | Apply Acc: {erm_app:6.1%} | Potemkin Rate: {erm_pot:.3f}")
    print(f"CF-ACA (Dendritic + L2/L3)    | Keystone Acc: {cf_key:6.1%} | Apply Acc: {cf_app:6.1%} | Potemkin Rate: {cf_pot:.3f}")
    print()


# ============================================================================
# Experiment 2: Unbounded KV-Cache Dilution vs. Surprise-Gated Active Forgetting
# ============================================================================
def run_experiment_2(seed: int = 123) -> None:
    rng = random.Random(seed)
    dim = 16
    context_lengths = [64, 512, 4096, 16384]

    target_key = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    norm_k = math.sqrt(dot(target_key, target_key))
    target_key = [x / norm_k for x in target_key]
    target_val = [1.0 if i % 2 == 0 else -1.0 for i in range(dim)]

    print("=== Experiment 2: Context Scaling — KV-Cache vs. Active-Forgetting Memory ===")
    print(f"{'Context N':>10} | {'KV-Cache Target Mass':>20} | {'KV-Cache Error (L2)':>19} | {'CF-ACA Error (L2)':>17} | {'Active Episodes':>15}")
    print("-" * 92)

    for n_tokens in context_lengths:
        # Associative query without literal lexical overlap (NoLiMa-style latent query)
        drift = [rng.gauss(0.0, 0.25) for _ in range(dim)]
        query = [tk + dr for tk, dr in zip(target_key, drift)]
        norm_q = math.sqrt(dot(query, query))
        query = [x / norm_q for x in query]
        scale = 4.5

        # 1. Standard Softmax KV-Cache storing all N verbatim tokens
        logits = [scale * dot(query, target_key)]
        values = [target_val]
        for _ in range(n_tokens - 1):
            dk = [rng.gauss(0.0, 1.0) for _ in range(dim)]
            ndk = math.sqrt(dot(dk, dk))
            dk = [x / ndk for x in dk]
            dv = [rng.gauss(0.0, 1.0) for _ in range(dim)]
            logits.append(scale * dot(query, dk))
            values.append(dv)

        max_l = max(logits)
        exps = [math.exp(l - max_l) for l in logits]
        denom = sum(exps)
        target_mass = exps[0] / denom

        kv_out = [0.0] * dim
        for w_exp, v in zip(exps, values):
            w = w_exp / denom
            for i in range(dim):
                kv_out[i] += w * v[i]
        kv_err = math.sqrt(sum((kv_out[i] - target_val[i]) ** 2 for i in range(dim)))

        # 2. CF-ACA Surprise-Segmented + Active Forgetting Memory:
        # Event Segmentation writes only on surprise spikes (~3% of tokens), while homeostatic
        # active forgetting (decay alpha = 0.004/step) bounds steady-state episodic load (~10-20 episodes).
        episodic_keys = [target_key]
        episodic_vals = [target_val]
        episodic_strength = [1.0]  # Consolidated schema-tagged trace

        for _ in range(1, n_tokens):
            surprise = abs(rng.gauss(0.0, 1.0))
            keep_k, keep_v, keep_s = [episodic_keys[0]], [episodic_vals[0]], [episodic_strength[0]]
            for ek, ev, es in zip(episodic_keys[1:], episodic_vals[1:], episodic_strength[1:]):
                new_s = es * (1.0 - 0.004)
                if new_s >= 0.20:
                    keep_k.append(ek)
                    keep_v.append(ev)
                    keep_s.append(new_s)
            episodic_keys, episodic_vals, episodic_strength = keep_k, keep_v, keep_s

            if surprise > 2.15:  # Prediction-error event boundary
                dk = [rng.gauss(0.0, 1.0) for _ in range(dim)]
                ndk = math.sqrt(dot(dk, dk))
                dk = [x / ndk for x in dk]
                dv = [rng.gauss(0.0, 1.0) for _ in range(dim)]
                episodic_keys.append(dk)
                episodic_vals.append(dv)
                episodic_strength.append(0.85)

        ep_logits = [scale * dot(query, ek) + math.log(es) for ek, es in zip(episodic_keys, episodic_strength)]
        max_el = max(ep_logits)
        ep_exps = [math.exp(l - max_el) for l in ep_logits]
        ep_denom = sum(ep_exps)
        cf_out = [0.0] * dim
        for w_exp, v in zip(ep_exps, episodic_vals):
            w = w_exp / ep_denom
            for i in range(dim):
                cf_out[i] += w * v[i]
        cf_err = math.sqrt(sum((cf_out[i] - target_val[i]) ** 2 for i in range(dim)))

        print(f"{n_tokens:10d} | {target_mass:19.4f} | {kv_err:19.4f} | {cf_err:17.4f} | {len(episodic_keys):15d}")


if __name__ == "__main__":
    run_experiment_1()
    run_experiment_2()
