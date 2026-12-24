# Activation-Free Synaptic Tensor Learning & Arithmetic Tensor Renormalization

**Isolated Next-Generation Theory, Hardened Lean 4 (`v4.37.1`) Proofs & Empirical Verification**

This directory (`atg_synaptic_theory/`) is strictly isolated at the directory level from the base CF-ACA v1.0 release (`formal/`, `paper/`, `experiments/`) so that foundational proofs and empirical benchmarks for **Activation-Free Multilinear Synaptic Learning** and **Arithmetic Tensor Geometry (ATG) Renormalization Mechanics** evolve cleanly without modifying published CF-ACA v1.0 artifacts.

## Directory Layout

```text
atg_synaptic_theory/
├── README.md                                       # Overview, hardened theorem catalog & empirical summary
├── .gitignore                                      # Ignores formal/.lake/ and local cache files
├── formal/                                         # Standalone Lean 4 (v4.37.1) suite (18 theorems, 0 sorry)
│   ├── lakefile.toml
│   ├── lean-toolchain
│   ├── AtgLearning.lean
│   ├── Verify.lean                                 # Kernel #print axioms audit across all 18 theorems
│   └── AtgLearning/
│       ├── ActivationFreeCollapse.lean             # Theorems 1.1-1.4: Affine collapse & Rank-8 Steiner-CP universality
│       ├── SynapticStabilization.lean              # Theorems 2.1-2.5: Shunting, precision leak, odd tdiv dead-zone, mod ring
│       ├── ArithmeticRenormalization.lean          # Theorems 3.1-3.3: ATG error rank relaxation & shortcut RG window
│       ├── StochasticDyadicEpistemics.lean         # Theorems 4.1-4.3: Unbiased stochastic rounding & pass-gate soundness
│       └── ThreeFactorPlasticity.lean              # Theorems 5.1-5.3: Inference-plasticity duality & ±1 polarity 3-factor learning
└── experiments/
    ├── run_atg_synaptic_verification.py            # Self-contained 4-experiment NumPy/NL verification suite
    └── results/
        ├── atg_synaptic_verification_metrics.json  # Verified quantitative metrics for Modules 1-5
        └── atg_synaptic_verification_plots.png     # 4-panel diagnostic verification figure
```

## Audited & Hardened Lean 4 Theorem Catalog (18 Theorems, `0 sorry`, Zero Custom Axioms)

Following an independent formal-methods audit across all five modules, every definition and theorem statement was hardened to eliminate subtle integer-division asymmetries (`Int.tdiv` replacing Euclidean `Int.ediv` for exact odd symmetry), hidden-layer affine bias omissions, external ceiling assumptions, pre-decomposed quotient inputs, and hardcoded oracle polarities:

| Module | Theorem Identifier | Verified Mathematical Statement |
| :--- | :--- | :--- |
| `ActivationFreeCollapse.lean` | `deep_affine_stack_collapses_to_single_affine` (1.1) | Stacking activation-free affine layers $W_2(W_1 x + b_1) + b_2$ collapses to $(W_2 W_1)x + (W_2 b_1 + b_2)$. |
| | `activation_free_wide_affine_cannot_multiplex_valence` (1.2) | No width-$H$ activation-free affine network (with arbitrary per-unit `bHidden`) can multiplex valence routing. |
| | `multilinear_tree_leaf_degree_dominates_linear` (1.3) | Inductive $k$-ary `MultilinearTree` AST reaches distinct-leaf degree $k^L \ge 3^L > 1$ vs. linear $1^L = 1$. |
| | `activation_free_steiner_cp_universal_on_bipolar_cube` (1.4) | All $2^8 = 256$ functions $\{ \pm 1 \}^3 \to \{ \pm 1 \}$ are realized with exact margin $\pm 8$ by Rank-8 biased Steiner-CP branches without hidden activations. |
| `SynapticStabilization.lean` | `unbounded_trilinear_self_iteration_diverges` (2.1) | Unregularized cubic iteration $r_{t+1} = r_t^3$ satisfies $r_t = r_0^{3^t}$ and diverges for all $r_0 \ge 2$. |
| | `dendritic_shunting_inhibition_replaces_tanh` (2.2) | Divisive shunting $(M z)/(M + |z|)$ satisfies origin scale, exact odd symmetry, strict $(-M, M)$ bound, and global strict monotonicity without `tanh`. |
| | `synaptic_precision_leak_lyapunov_bound` (2.3) | Synthesizes closed-form ceiling $K^* = \max(e_0, \lceil B/p \rceil)$ and proves strict Lyapunov decay when $p e_t > B$. |
| | `dyadic_deadzone_trilinear_conjunctive_sparsity` (2.4) | Truncated `Int.tdiv` dead-zone satisfies exact odd symmetry $Q_\tau(-u) = -Q_\tau(u)$ and 3-way sub-threshold noise annihilation without `ReLU`. |
| | `modular_dyadic_ring_closure_and_inrange_identity` (2.5) | Centered modular wrap $\bmod\, 2^q$ guarantees $[-M/2, M/2)$ enclosure, exact in-range identity, and congruence. |
| `ArithmeticRenormalization.lean` | `atg_error_slack_strictly_relaxes_rank_demand` (3.1) | In valid ATG regimes ($\alpha + \beta_2 < D$), increasing dyadic slack $\beta_2 > \beta_1$ strictly relaxes Steiner rank demand by $(\beta_2 - \beta_1)(p_Y + \mathrm{diam}) > 0$. |
| | `arithmetic_renormalization_eliminates_surface_shortcuts` (3.2) | On identical perturbations $\tau_{\mathrm{fine}} \le \mathrm{spur} < \delta \le \tau$, fine grids leak shortcuts ($\ge 1$) while coarse $\tau$ zeroes shortcuts and preserves odd-symmetric causal polarity. |
| | `dyadic_steiner_hypothesis_log_capacity_compression` (3.3) | Rank-$R$ $b$-bit Steiner hubs strictly compress both bit capacity and hypothesis cardinality $2^{\mathrm{bits}}$ below dense 4th-order lattices ($d \ge 3$). |
| `StochasticDyadicEpistemics.lean` | `stochastic_dyadic_rounding_exact_unbiasedness` (4.1) | Direct signed-integer `stochasticDyadicRoundInt Δ u` sums across `Fin Δ` to $\Delta \cdot u$ for all $u \in \mathbb{Z}$. |
| | `stochastic_dyadic_consensus_iff_on_lattice` (4.2) | Exact equivalence: zero trajectory dispersion holds if and only if $\Delta \mid u$; off-lattice states disperse by $\Delta$. |
| | `native_nondeterministic_epistemic_gate_soundness` (4.3) | Active `stochasticEpistemicPassGate` passes iff unanimous, zeroes disagreeing channels, and absorbs zero-basal tokens under arbitrary apical/modulator jitter. |
| `ThreeFactorPlasticity.lean` | `inference_plasticity_trilinear_duality` (5.1) | Forward 4th-order NMDTU contraction equals linear readout through 1-step 3-factor fast synapse $\Delta S(a, m)$. |
| | `backprop_free_three_factor_single_shot_routing` (5.2) | Consuming external labeled streams of arbitrary unknown polarity `targetPol ∈ {±1}`, local 3-factor updates achieve $100\%$ unseen 8-state accuracy. |
| | `homeostatic_three_factor_bounded_attractor` (5.3) | On a single signed trajectory $w : \mathbb{N} \to \mathbb{Z}$, active forgetting guarantees $|w_t| \le \max(|w_0|, \eta_{\max})$ and preserves $\pm 1$ polarity attractors. |

## Empirical Verification Summary (`experiments/run_atg_synaptic_verification.py`)

| Experiment (Lean Modules Tested) | Control / Baseline Failure | Activation-Free ATG Synaptic Result | Verified Mechanism |
| :--- | :--- | :--- | :--- |
| **1a. Synthetic $d_c=16$ Activation-Free** (Modules 1–2) | Wide Affine ($H=64$) PR `1.0000`; Unstabilized Cubic PR `0.9550` (`MaxNorm = 4e6`) | **Shunt + `tdiv` $2^{-4}\mathbb{Z}$ PR `0.0070`** (Apply `99.65%`, Valence `99.88%`, `MaxNorm = 5.61`) | Divisive shunting + precision leak + `Int.tdiv` dead-zone match `tanh` without any activation functions |
| **1b. Bilingual NL $1{,}217$ Quads** (Modules 1–2) | Act-Free Wide Affine Challenge PR `0.4831` (CausalEdit `45.90%`) | **Act-Free Shunt + $2^{-4}\mathbb{Z}$ Challenge PR `0.1705`** (Anchor `100%`, Surf `99.02%`, Caus `90.82%`, Val `84.59%`) | Zero-activation trilinear hub separates minimal lexical causal edits and valence switches |
| **2. ATG Renormalization Window** (Module 3, $R=32$) | Fine grids (`FP64, b=6, b=4`) PR `1.0000`; Over-coarse (`b=1, 0`) PR `1.0000` | **Critical grid `b=3` ($\tau=0.125$) Counterfactual PR `0.0000`** (`ZeroHubSparsity = 96.9%`) | Sharp U-shaped RG window annihilates 16 redundant shortcut branches while preserving causal branches |
| **3. Non-Deterministic Epistemic Pass-Gate** (Module 4, $S=16$) | Unfiltered ID+OOD Mixed Error `0.2460` (`AURC = 0.2460`) | **Pass-Gate Error `0.0459` (`AURC = 0.0831`)**, Seen Coverage `99.60%`, Unseen OOD Abstention `86.85%` | Off-lattice stochastic rounding disagreement flags unseen OOD concepts with zero auxiliary parameters |
| **4. Backprop-Free 3-Factor Learning** (Module 5, Mixed $\pm 1$ Polarity) | Initial Step-50 PR `0.7807` (periodic $4\sigma$ adversarial bursts every 500 steps) | **PR `0.0587`** (`+Pol 97.72%`, `-Pol 96.38%`, Valence `97.57%`), bounded $\|U\|_F = 1.078$, Spur/Causal `0.073` | Purely local 3-factor neo-Hebbian updates + active forgetting learn both $\pm 1$ polarities without backprop |

## Reproduction Commands

```bash
# 1. Machine-check all 18 hardened Lean 4 theorems
cd atg_synaptic_theory/formal
lake build
lake env lean Verify.lean
.lake/build/bin/verify_atg_learning

# 2. Reproduce all 4 empirical verification experiments & diagnostic plots
cd ../..
python3 atg_synaptic_theory/experiments/run_atg_synaptic_verification.py
```
