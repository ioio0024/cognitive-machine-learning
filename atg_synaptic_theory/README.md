# Activation-Free Synaptic Tensor Learning & Arithmetic Tensor Renormalization

**Isolated Next-Generation Theory & Machine-Checked Lean 4 Formalization (`v4.37.1`)**

This directory (`atg_synaptic_theory/`) is strictly isolated at the directory level from the base CF-ACA v1.0 release (`formal/`, `paper/`, `experiments/`) so that foundational proofs for **Activation-Free Multilinear Synaptic Learning** and **Arithmetic Tensor Geometry (ATG) Renormalization Mechanics** evolve cleanly without modifying published CF-ACA v1.0 artifacts.

## Theoretical Scope

1. **Activation-Free Expressivity & Synaptic Stabilization (`Modules 1 & 2`)**:
   Proves why arbitrary-width activation-free 2nd-order matrix stacks collapse to degree-1 affine maps and fail valence multiplexing, whereas activation-free 3-way multilinear tensor contractions achieve exact Walsh–Hadamard universality over all $2^8 = 256$ causal-apical-modulatory Boolean rules without hidden `ReLU`, `GELU`, or `tanh` layers—provided unbounded polynomial self-iteration is stabilized by biological **divisive dendritic shunting**, **variational synaptic precision leak**, **dyadic dead-zone conjunctive sparsity**, or **modular dyadic ring closure** ($2^{-b}\mathbb{Z} / 2^q\mathbb{Z}$).
2. **Arithmetic Tensor Renormalization (`Module 3`)**:
   Formalizes how ATG's two-error approximation slack $(\alpha, \beta)$ strictly relaxes required Steiner-hub spectral-price rank demand, induces a critical dyadic coarse-graining window ($\delta \le \tau \le A_{\mathrm{causal}} - \delta$) that annihilates small-margin spurious surface shortcuts while preserving causal polarity, and compresses discrete hypothesis metric entropy linearly in $(R, d, b)$.
3. **Stochastic Dyadic Mechanics & Native Epistemic Gates (`Module 4`)**:
   Demonstrates that non-deterministic stochastic dyadic rounding $\widetilde{Q}_\Delta$ is strictly unbiased in expectation while exhibiting deterministic consensus on on-lattice causal states and non-deterministic dispersion on off-lattice ambiguous states—yielding a zero-parameter unanimous-consensus abstention gate without auxiliary variational heads or `Softmax` temperature calibration.
4. **Inference–Plasticity Tensor Duality & Backpropagation-Free 3-Factor Learning (`Module 5`)**:
   Proves exact algebraic isomorphism between forward 4th-order Steiner-CP NMDTU inference and 1-step 3-factor neo-Hebbian fast-weight plasticity, and establishes bounded, single-shot-generalizing local 3-factor synaptic learning coupled with active forgetting homeostasis without transposed backward Jacobians.

## Machine-Checked Theorem Catalog (18 Theorems, `0 sorry`, Zero Custom Axioms)

| Module | Theorem Identifier | Verified Mathematical Statement |
| :--- | :--- | :--- |
| `ActivationFreeCollapse.lean` | `deep_matrix_stack_collapses_to_single_matrix` (1.1) | Stacking activation-free matrices $W_2(W_1 x)$ collapses identically to $(W_2 W_1)x$. |
| | `activation_free_wide_matrix_cannot_multiplex_valence` (1.2) | No width-$H$ activation-free matrix network can multiplex valence-switched routing. |
| | `activation_free_multilinear_degree_dominates_linear` (1.3) | Activation-free $k$-way multilinear stacks reach degree $k^L \ge 3^L > 1$ vs. linear $1^L = 1$. |
| | `activation_free_multilinear_universal_on_bipolar_cube` (1.4) | All $256$ functions $\{ \pm 1 \}^3 \to \{ \pm 1 \}$ are realized exactly without hidden activations. |
| `SynapticStabilization.lean` | `unbounded_trilinear_self_iteration_diverges` (2.1) | Unregularized cubic iteration $r_{t+1} = r_t^3$ ($r_0 \ge 2$) diverges past every finite bound. |
| | `dendritic_shunting_inhibition_replaces_tanh` (2.2) | Divisive shunting $(M z)/(M + |z|)$ strictly bounds arbitrary outputs in $(-M, M)$ without `tanh`. |
| | `synaptic_precision_leak_lyapunov_bound` (2.3) | Predictive-coding precision leak keeps error uniformly bounded across all $t \in \mathbb{N}$. |
| | `dyadic_deadzone_trilinear_conjunctive_sparsity` (2.4) | Dyadic dead-zone + trilinear product yields exact 3-way sub-threshold annihilation without `ReLU`. |
| | `modular_dyadic_ring_eliminates_overflow` (2.5) | Centered modular wrap $\bmod\, 2^q$ encloses arbitrary-depth tensor cascades without overflow. |
| `ArithmeticRenormalization.lean` | `atg_error_slack_strictly_relaxes_rank_demand` (3.1) | Increasing ATG dyadic error slack $\beta_2 > \beta_1$ strictly lowers required Steiner rank demand. |
| | `arithmetic_renormalization_eliminates_surface_shortcuts` (3.2) | Critical dyadic coarseness $\tau$ annihilates surface shortcuts while preserving causal polarity. |
| | `dyadic_steiner_hypothesis_log_capacity_compression` (3.3) | Rank-$R$ $b$-bit Steiner hubs strictly compress discrete log-capacity below dense 4th-order lattices. |
| `StochasticDyadicEpistemics.lean` | `stochastic_dyadic_rounding_exact_unbiasedness` (4.1) | Uniform stochastic dyadic rounding over `Fin Δ` has exact zero expectation bias. |
| | `stochastic_dyadic_consensus_iff_on_lattice` (4.2) | Zero dispersion on lattice states ($r=0$) vs. strict disagreement on ambiguous states ($0<r<\Delta$). |
| | `native_nondeterministic_epistemic_gate_soundness` (4.3) | Zero-parameter consensus gate abstains on every boundary flip and absorbs dead-zone basal tokens. |
| `ThreeFactorPlasticity.lean` | `inference_plasticity_trilinear_duality` (5.1) | Forward 4th-order NMDTU contraction equals 1-step 3-factor fast-weight associative readout. |
| | `backprop_free_three_factor_single_shot_routing` (5.2) | Local backprop-free 3-factor updates achieve $100\%$ valence generalization across all $8$ states. |
| | `homeostatic_three_factor_bounded_attractor` (5.3) | Active forgetting + local 3-factor plasticity bounds weights uniformly for all infinite streams. |

## Verification Quickstart

```bash
cd atg_synaptic_theory/formal
lake build
lake env lean Verify.lean
.lake/build/bin/verify_atg_learning
```
