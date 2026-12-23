# Lean 4 Formal Verification Suite (`formal/`)

- **Toolchain:** `leanprover/lean4:v4.37.1`
- **External Dependencies:** None (zero Mathlib dependency)
- **Proof Completeness:** 24 machine-checked theorems, **`0 sorry`**, **zero custom axioms** (relying exclusively on standard Lean kernel axioms `[propext, Classical.choice, Quot.sound]`, with 11 theorems purely constructive requiring zero axioms).

## Verification Command

```bash
cd formal
lake build
lake env lean Verify.lean
.lake/build/bin/verify
```

## Module Overview

1. `CfAca/Potemkin.lean` (Theorems 1.1–1.3): Formalizes keystone sets, human hypothesis spaces, Potemkin understanding, benchmark invalidation outside human hypothesis spaces, and observational $\mathcal{L}_1$ shortcut vulnerability.
2. `CfAca/Factorization.lean` (Theorems 2.1–2.5): Proves that generation–classification cycle coherence eliminates self-incoherence while leaving Potemkin shortcuts intact (`cycle_coherence_alone_insufficient`), establishes tight necessary-and-sufficient single-anchor counterfactual identifiability (`cf_aca_single_anchor_identifiability`), proves ablation necessity of causal sensitivity and single-anchor grounding, and proves structural immunity to the Reversal Curse under quotient symmetry.
3. `CfAca/Dendritic.lean` (Theorems 3.1–3.2b): Proves linear-threshold point-neuron impossibility for bidirectional prediction matching and constructs the two-compartment Apical–Basal Dendritic Predictive Unit (ABDPU) computing exact prediction matching and Larkum BAC coincidence bursts.
4. `CfAca/MemoryHomeostasis.lean` (Theorems 4.1–4.3): Proves unbounded divergence of append-only KV caches, uniform constant homeostatic memory bounds under rational active forgetting $\alpha = p/q \in (0,1]$, and formal soundness of two-threshold variational free-energy and epistemic uncertainty selective abstention.
5. `CfAca/NeuromodulatedTensor.lean` (Theorems 5.1a–5.6): Proves neuromodulator invariance of arbitrary-dimension second-order affine matrix Jacobians and impossibility of affine valence-circuit multiplexing (with $\le 3/4$ bipolar state cap), constructs the 4th-order Steiner-CP Neuromodulated Dendritic Tensor Unit (NMDTU) including exact zero-absorbing trilinear coincidence gating ($0 \cdot q_a \cdot q_m = 0$), proves parameter compression $R(3d+K) < d^3 K$, proves the `Fin d_c` critical-rank accuracy ceiling $\frac{1}{2} + \frac{R}{2d_c}$ ($\mathrm{PR} \ge 1 - R/d_c > 0$ for $R < d_c$), and formalizes the integer-scaled planar 3-terminal Steiner wire gap ($3sn > 2sn$) and bottleneck log-rank corollary deduced under Arithmetic Tensor Geometry's (ATG) two-error stability premise.
