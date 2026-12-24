# Activation-Free Synaptic Tensor Learning & Arithmetic Tensor Renormalization (Zero-Cheat v3)

**Independently Audited Lean 4 (`v4.37.1`) Proofs (19 Theorems, `0 sorry`) & Haar-Rotated Empirical Verification**

This directory (`atg_synaptic_theory/`) is strictly isolated from the base CF-ACA v1.0 directories (`formal/`, `paper/`, `experiments/`, `prototype/`) so that next-generation proofs and empirical benchmarks for **Activation-Free Multilinear Synaptic Learning** and **Arithmetic Tensor Geometry (ATG) Renormalization** evolve cleanly without touching published v1.0 files.

Following two rounds of adversarial anti-cheat auditing, **Zero-Cheat v3** eliminates every dimensional trivialization, coordinate slice, assumed recurrence bound, fabricated target projection, sliced regularizer, and pre-aligned routing shortcut, reporting **both** verified successes **and** exact mathematical/empirical failure boundaries.

## Directory Layout

```text
atg_synaptic_theory/
├── README.md                                       # Zero-Cheat v3 theorem catalog, boundaries & empirical summary
├── .gitignore                                      # Ignores formal/.lake/ and local cache files
├── formal/                                         # Standalone Lean 4 (v4.37.1) suite (19 theorems, 0 sorry)
│   ├── lakefile.toml
│   ├── lean-toolchain
│   ├── AtgLearning.lean
│   ├── Verify.lean                                 # Kernel #print axioms audit across all 19 theorems
│   └── AtgLearning/
│       ├── ActivationFreeCollapse.lean             # Theorems 1.1-1.4: L-layer vector collapse, product tree, bipolar cube & non-bipolar leak
│       ├── SynapticStabilization.lean              # Theorems 2.1-2.5: Cubic explosion, quantized shunting, derived vector relaxation, multi-branch Steiner hub
│       ├── ArithmeticRenormalization.lean          # Theorems 3.1, 3.2a, 3.2b, 3.3: ATG premise corollary, vector inner-product condition & high-dim breach
│       ├── StochasticDyadicEpistemics.lean         # Theorems 4.1-4.3: Unbiased stochastic rounding, lattice iff, 1D trajectory gate & on-lattice blindspot
│       └── ThreeFactorPlasticity.lean              # Theorems 5.1-5.3: Multi-dim duality, d x d matrix cross-talk dichotomy & executable Int.tdiv stalling
└── experiments/
    ├── run_atg_synaptic_verification.py            # Haar-rotated O(D) 4-experiment NumPy benchmark (seeds [42, 43, 44])
    └── results/
        ├── atg_synaptic_verification_metrics.json  # Exact 3-seed mean/std metrics including negative boundaries
        └── atg_synaptic_verification_plots.png     # 4-panel diagnostic verification figure
```

## Zero-Cheat v3 Lean 4 Theorem Catalog (19 Theorems, `0 sorry`, Zero Custom Axioms)

| Module | Theorem Identifier | Verified Statement & Explicit Scope / Failure Boundary |
| :--- | :--- | :--- |
| `ActivationFreeCollapse.lean` | `deep_affine_stack_collapses_L_layers` (1.1) | Arbitrary-depth $L$-layer stack of $d \times d$ activation-free affine layers collapses by induction to a single affine layer $(W_{\mathrm{tot}}, b_{\mathrm{tot}})$. |
| | `activation_free_wide_affine_vec_cannot_multiplex_valence` (1.2) | Over arbitrary $(d, d_{\mathrm{mod}})$ and hidden width $H$ (with arbitrary hidden bias $b_{\mathrm{hidden}}$), no activation-free 2-layer affine network computes valence-switched routing across $(\pm x_{\mathrm{axis}}, \pm m_{\mathrm{axis}})$. |
| | `multilinear_product_tree_monomial_semantics_and_degree` (1.3) | `MultilinearProdTree` with multiplicative evaluation `finIntProd` over $k^L$ disjoint leaves ($k \ge 3, L \ge 1$) evaluates to $+1$ on all-ones and flips sign to $-1$ when **any single** leaf $j < k^L$ flips to $-1$. |
| | `steiner_cp_bipolar_universality_and_nonbipolar_boundary` (1.4) | Every 3-input Boolean rule ($2^3 = 8$ minterms) is realized on $\{\pm 1\}^3$ with margin $\pm 8$, **and** breaks branch isolation at non-bipolar $(0, 1, 1)$ (`4 * (f(-,+,+) + f(+,+,+))`). |
| `SynapticStabilization.lean` | `unbounded_trilinear_self_iteration_diverges` (2.1) | Unregularized cubic self-iteration satisfies $r_t = r_0^{3^t}$ and diverges for $r_0 \ge 2$ (while remaining fixed on $\{0, 1\}$). |
| | `dendritic_shunting_inhibition_replaces_tanh` (2.2) | Executable `Int.tdiv` shunting `shuntQuant M z` satisfies zero origin, exact odd symmetry, strict bound $|S_M(z)| < M$, non-trivial response for $M \ge 2$ (degenerate $0$ at $M = 1$), and rational strict monotonicity. |
| | `executable_vector_relaxation_uniform_bound` (2.3) | **Derives** (with zero assumed `hStep`) $\forall t, \forall i \in \mathrm{Fin}\,d, |r_{t,i}| \le \max(|r_{0,i}|, M-1)$ and truncation residue $< q$ directly from `vectorShuntedRelaxTraj`. |
| | `multi_branch_dyadic_steiner_cp_sparsity_and_crosstalk` (2.4) | Rank-$R$ vector dyadic Steiner-CP hub absorbs sub-deadzone pathways to $0$ **and** accumulates $R$ aligned branches constructively as $R \cdot c$. |
| | `modular_dyadic_ring_closure_and_inrange_identity` (2.5) | Centered wrap $\bmod\,2M$ guarantees $[-M, M)$ enclosure, exact in-range identity, and modular congruence. |
| `ArithmeticRenormalization.lean` | `atg_two_error_premise_rank_slack_corollary` (3.1) | Algebraic rank-price relaxation $(\beta_2 - \beta_1)(p_Y + \mathrm{diam}) > 0$ deduced transparently from an explicit `ATGTwoErrorPremise` record. |
| | `vector_inner_product_renormalization_condition` (3.2a) | Over $(d_{\mathrm{causal}}, d_{\mathrm{spur}})$ vector inner products, $Q_\tau$ zeroes pure-spurious activations and preserves $\pm 1$ causal polarity when $|\langle u_s, x_s \rangle| < \tau \le |\langle u_c, g \rangle| - |\langle u_s, x_s \rangle|$. |
| | `high_dim_correlated_shortcuts_breach_deadzone` (3.2b) | **Negative Boundary**: Even when every single coordinate satisfies $0 < w \cdot s < \tau$ ($Q_\tau(w \cdot s) = 0$), $d_{\mathrm{spur}}$ correlated coordinates sum to $d_{\mathrm{spur}}(w \cdot s) \ge \tau$ and breach $Q_\tau \ge 1$ at $g = 0$. |
| | `dyadic_steiner_parameter_bit_compression` (3.3) | Parameter-bit description length $r(3d + k)b_1 < d^3 k b_1$ and finite lattice cardinality $2^{\mathrm{steiner}} < 2^{\mathrm{dense}}$ for $1 \le r \le d$ ($d \ge 3, k \ge 2$). |
| `StochasticDyadicEpistemics.lean` | `stochastic_dyadic_rounding_exact_unbiasedness` (4.1) | Exact unbiasedness $\sum_{\omega \in \mathrm{Fin}\,\Delta} \tilde{Q}_\Delta(u, \omega) = \Delta \cdot u$ for all signed $u \in \mathbb{Z}$. |
| | `stochastic_dyadic_consensus_iff_on_lattice` (4.2) | Zero dispersion across $\mathrm{Fin}\,\Delta$ holds if and only if $\Delta \mid u$; off-lattice inputs exhibit step dispersion $\Delta$. |
| | `trajectory_coupled_epistemic_gate_and_onlattice_blindspot` (4.3) | On a 1D single-branch trilinear channel, `pairwiseTrajectoryPassGate` rejects symmetric sub-lattice $0 < |u_{\mathrm{basal}}| < \Delta$ and $u_{\mathrm{basal}} = 0$, **and** exhibits zero stochastic variance on exact lattice multiples ($\Delta \mid u$). |
| `ThreeFactorPlasticity.lean` | `inference_plasticity_trilinear_duality` (5.1) | Exact $(R, d, K)$ multi-dimensional duality between 4th-order Steiner-CP forward contraction and linear readout through 3-factor fast synapse $\Delta S(a, m)$. |
| | `matrix_three_factor_orthogonality_and_crosstalk_dichotomy` (5.2) | On a $d \times d$ synaptic matrix $U$, outer-product 3-factor updates have zero cross-talk when $\langle k_1, k_2 \rangle = 0$ **and** strictly corrupt $U k_2$ whenever $\langle k_1, k_2 \rangle \ne 0, \eta \cdot \mathrm{mod} \ne 0, \mathrm{target}_i \ne 0$. |
| | `executable_lattice_homeostasis_and_deadzone_stalling_dichotomy` (5.3) | Per-entry executable `Int.tdiv` update satisfies $|w_t| \le \max(|w_0|, \eta_{\max})$, **permanently stalls at $0$** when $w_0 = 0 \land p |d_t| < q$, and escapes to $\pm 1$ when $p d_t \ge q$ / $\le -q$. |

## Zero-Cheat v3 Empirical Summary (`SEEDS = [42, 43, 44]`, Haar-Rotated $O(D)$)

| Experiment | Honest Baseline / Negative Boundary | Verified Activation-Free / ATG Mechanism |
| :--- | :--- | :--- |
| **1. Expressivity & Shunted Homeostasis** ($D=32$ rotated) | Wide Affine $H=64$ fails XOR (`AccAnti = 0.4875`); Unshunted cubic `100%` diverges at $T=8, s=2.6$; Pure ERM `1-Obs` overfits shortcuts (`PR = 0.58–0.74`). | Under coordinate-blind `1-CF`, activation-free divisive shunting achieves **`AccAnti = 0.9750±0.0068, PR = 0.0083`** ($T=4$) and **`0.9875±0.0034`** ($T=8, s=2.6$, `div = 0.00`); `b=4` `tdiv` reaches **`AccAnti = 0.9944±0.0052, PR = 0.0000`**. |
| **2. ATG Renormalization Window** ($d_c=16, d_{\mathrm{spur}}=64$ rotated) | **2A Pure ERM**: Coarse $b$ fails to remove 64-dim correlated shortcuts (`PR = 0.90–0.94` for `FP64..b=3`, collapsing to `0.48` at `b=1,0`, confirming **Thm 3.2b**). | **2B Bounded Leak** (imperfect unlabeled aug): `b=3` (`AccCF = 0.9347, PR = 0.0236, U_zero = 85.5%`) and `b=2` (`AccCF = 0.9556, PR = 0.0236, U_zero = 91.4%`) beat matched-L2 `FP64` (`AccCF = 0.8778, PR = 0.1167`) and `FP64_strongL2` (`AccCF = 0.9278, PR = 0.0556`). |
| **3. Stochastic Epistemic Gate** (Isotropic L2, Val-Calibrated) | Output bias (`learned_w_with_bias`) shifts near-zero OOD logits off $0$ (`Stoch OrthAbst = 0.6361, AURC = 0.5081`); non-orthogonal concept interpolations reduce `Unan` abstention to `0.8056` (`0.47` in 10-seed unit-mix stress test). | Zero-bias homogeneous hub (`pure_hub_zero_bias`) achieves **`SeenCov = 1.0000, OrthAbst = 1.0000`** under zero-parameter sign unanimity (`Stoch AURC = 0.1545`, matching `Det AURC = 0.1545`). |
| **4. Backprop-Free 3-Factor Plasticity** (Unaligned random orth $V$) | **4-I** naive 4-matrix Hebbian fails (`AccAnti = 0.0806`); **4-II** `96%`-confounded stream binds shortcuts (`AccAnti = 0.4792`); **4-III** `b=4` `tdiv` stalls at low LR (`||U|| = 0.00, AccAnti = 0.4917`) and quantizes unevenly at high LR (`0.5861`). | **4-III** unaligned orthogonal apical routing on decorrelated streams achieves **`AccAnti = 1.0000±0.0000`** in `FP64` and **`AccAnti = 1.0000±0.0000`** at low LR via **`b=4` stochastic dyadic rounding** (zero backprop!). |

## Reproduction Commands

```bash
# 1. Machine-check all 19 Zero-Cheat v3 Lean 4 theorems
cd atg_synaptic_theory/formal
lake build
lake env lean Verify.lean
.lake/build/bin/verify_atg_learning

# 2. Reproduce all 4 Haar-rotated Zero-Cheat v3 benchmarks & diagnostic plots
cd ../..
python3 atg_synaptic_theory/experiments/run_atg_synaptic_verification.py
```
