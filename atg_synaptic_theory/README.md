# Transcendental-Free Synaptic Tensor Learning on Dyadic Lattices: Divisive Dendritic Shunting, Dead-Zone Shortcut Dichotomies, Backpropagation-Free Three-Factor Plasticity, and Lean 4 Formalization

**Independently Audited Lean 4 (`v4.37.1`) Component Proofs (19 Theorems, `0 sorry`) & Haar-Rotated Empirical Verification**

- **Author:** Isamu K. Onishi (Independent Researcher, Japan; ORCID: `0009-0009-8467-1373`)
- **Hexagon Preprint:** `hexagon:2612.07244`
- **Zenodo Archive DOI:** `10.5281/zenodo.25604205` (Revision `v1.0.1`)
- **Companion Preprint:** CF-ACA `v1.1.1` (`hexagon:2612.06753v1`; Zenodo DOI: `10.5281/zenodo.25578308`)

This self-contained sequel (`atg_synaptic_theory/`) builds upon the companion **CF-ACA v1.1.1** archive (`hexagon:2612.06753v1`; Zenodo DOI `10.5281/zenodo.25578308`, *"Causal-Factorized Neuromodulated Dendritic Tensor Units for Counterfactual Concept Multiplexing: Lean 4 Formalization, Conditional Arithmetic Tensor Geometry Corollaries, and Open-Weight LLM Evaluation"*) while remaining strictly isolated from the root CF-ACA directories (`formal/`, `paper/`, `experiments/`, `prototype/`). It develops and verifies the **transcendental-free integer/dyadic foundations and backpropagation-free local three-factor learning theory** of 4th-order Steiner-CP synaptic tensors.

Following adversarial code, formal-proof, and manuscript audits, **Zero-Cheat v3** eliminates every dimensional trivialization, coordinate slice, assumed recurrence bound, fabricated target projection, sliced regularizer, and pre-aligned routing shortcut, reporting **both** verified constructive mechanisms **and** exact mathematical/empirical failure boundaries.

## Directory Layout

```text
atg_synaptic_theory/
├── README.md                                       # Theorem catalog, failure boundaries & reproduction guide
├── .gitignore                                      # Ignores formal/.lake/, LaTeX aux files, and local caches
├── paper/                                          # Standalone pdfLaTeX manuscript & publication figures
│   ├── main.tex                                    # Audited 14-page pdfLaTeX manuscript source
│   ├── atg_synaptic_paper.pdf                      # Compiled PDF manuscript (0 warnings, 0 undefined refs)
│   ├── make_paper_figures.py                       # Reproducible figure generator reading verified JSON metrics
│   └── figures/
│       ├── fig1_exp1_shunting.png                  # Exp 1: Divisive shunting vs. tanh & cubic blow-up
│       ├── fig2_exp2_renormalization.png           # Exp 2: Dyadic dead-zone shortcut dichotomy (2A vs. 2B)
│       └── fig3_exp3_4_plasticity.png              # Exp 3 & 4: Stochastic epistemic gate & 3-factor plasticity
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
| `ActivationFreeCollapse.lean` | `deep_affine_stack_collapses_L_layers` (1.1) | Arbitrary-depth $L$-layer stack of $d \times d$ integer affine layers collapses by induction to a single affine layer $(W_{\mathrm{tot}}, b_{\mathrm{tot}})$. |
| | `activation_free_wide_affine_vec_cannot_multiplex_valence` (1.2) | Unconditionally for all $(d, d_{\mathrm{mod}})$, hidden width $H$, hidden bias $b_{\mathrm{hidden}}$, and directions $(x_{\mathrm{axis}}, m_{\mathrm{axis}})$, no activation-free 2-layer affine network computes valence-switched routing across $(\pm x_{\mathrm{axis}}, \pm m_{\mathrm{axis}})$. |
| | `multilinear_product_tree_monomial_semantics_and_degree` (1.3) | `MultilinearProdTree` with multiplicative evaluation `finIntProd` over $k^L$ disjoint leaves ($k \ge 3, L \ge 1$) evaluates to $+1$ on all-ones and flips sign to $-1$ when **any single** leaf $j < k^L$ flips to $-1$. |
| | `steiner_cp_bipolar_universality_and_nonbipolar_boundary` (1.4) | Every 3-input Boolean rule ($2^3 = 8$ minterms) is realized on $\{\pm 1\}^3$ with exact integer output $\pm 8$, **and** breaks branch isolation at non-bipolar $(0, 1, 1)$ (`4 * (f(-,+,+) + f(+,+,+))`). |
| `SynapticStabilization.lean` | `unbounded_trilinear_self_iteration_diverges` (2.1) | Over $\mathbb{N}$, unregularized cubic self-iteration fixes $\{0, 1\}$ at $t=1$ and satisfies $r_t = r_0^{3^t}$ for $r_0 \ge 2$, diverging past every $C \in \mathbb{N}$. |
| | `dendritic_shunting_inhibition_replaces_tanh` (2.2) | Executable `Int.tdiv` shunting `shuntQuant M z` satisfies zero origin, exact odd symmetry, strict bound $|S_M^{\mathbb{Z}}(z)| < M$ (degenerate $0$ at $M = 1$, signed for $M \ge 2$), and cross-multiplied rational strict monotonicity. |
| | `executable_vector_relaxation_uniform_bound` (2.3) | **Derives** (with zero assumed `hStep`) $\forall t, \forall i \in \mathrm{Fin}\,d, |r_{t,i}| \le \max(|r_{0,i}|, M-1)$ and truncation residue $< q$ directly from `vectorShuntedRelaxTraj`. |
| | `multi_branch_dyadic_steiner_cp_sparsity_and_crosstalk` (2.4) | Proves odd symmetry of $Q_\tau$, rank-$R$ vector sub-deadzone $0$-absorption, **and** constructive accumulation $R \cdot c$ across $R$ identical branches. |
| | `modular_dyadic_ring_closure_and_inrange_identity` (2.5) | Centered wrap $\bmod\,2M$ guarantees $[-M, M)$ enclosure, exact in-range identity, and modular congruence. |
| `ArithmeticRenormalization.lean` | `atg_two_error_premise_rank_slack_corollary` (3.1) | Algebraic rank-price relaxation $(\beta - \beta_1)(p_Y + \mathrm{diam}) > 0$ deduced transparently from an explicit assumed `ATGTwoErrorPremise` record. |
| | `vector_inner_product_renormalization_condition` (3.2a) | Over $(d_{\mathrm{causal}}, d_{\mathrm{spur}})$ vector inner products, $Q_\tau$ zeroes pure-spurious activations and preserves $\pm 1$ causal polarity when $|\langle u_s, x_s \rangle| < \tau \le |\langle u_c, g \rangle| - |\langle u_s, x_s \rangle|$. |
| | `high_dim_correlated_shortcuts_breach_deadzone` (3.2b) | **Negative Boundary**: Uniform correlated witness ($u_{s,j}=w, x_{s,j}=s$) where every single coordinate satisfies $0 < w \cdot s < \tau$ ($Q_\tau(w \cdot s) = 0$) yet $d_{\mathrm{spur}}(w \cdot s) \ge \tau$ breaches $Q_\tau \ge 1$ at $g = 0$. |
| | `dyadic_steiner_parameter_bit_compression` (3.3) | Bit-width monotonicity ($b_1 < b_2$), parameter-bit count $r(3d + k)b_1 < d^3 k b_1$, and finite lattice cardinality $2^{\mathrm{steiner}} < 2^{\mathrm{dense}}$ for $1 \le r \le d$ ($d \ge 3, k \ge 2$). |
| `StochasticDyadicEpistemics.lean` | `stochastic_dyadic_rounding_exact_unbiasedness` (4.1) | Exact unbiasedness $\sum_{\omega \in \mathrm{Fin}\,\Delta} \tilde{Q}_\Delta(u, \omega) = \Delta \cdot u$ for all signed $u \in \mathbb{Z}$. |
| | `stochastic_dyadic_consensus_iff_on_lattice` (4.2) | Zero dispersion across $\mathrm{Fin}\,\Delta$ holds if and only if $\Delta \mid u$; off-lattice inputs exhibit step dispersion $\Delta$. |
| | `trajectory_coupled_epistemic_gate_and_onlattice_blindspot` (4.3) | On a 1D unshunted single-branch trilinear channel ($\Delta \ge 2$), `pairwiseTrajectoryPassGate` rejects symmetric sub-lattice $0 < |u_{\mathrm{basal}}| < \Delta$ and $u_{\mathrm{basal}} = 0$, **and** exhibits zero stochastic variance on exact lattice multiples ($\Delta \mid u$). |
| `ThreeFactorPlasticity.lean` | `inference_plasticity_trilinear_duality` (5.1) | Exact $(R, d, K)$ multi-dimensional unshunted duality between 4th-order Steiner-CP forward contraction and linear readout through 3-factor fast synapse $\Delta S(a, m)$. |
| | `matrix_three_factor_orthogonality_and_crosstalk_dichotomy` (5.2) | On a $d \times d$ synaptic matrix $U$, outer-product 3-factor updates have zero cross-talk when $\langle k_1, k_2 \rangle = 0$ **and** strictly corrupt $U k_2$ whenever $\langle k_1, k_2 \rangle \ne 0, \eta \cdot \mathrm{mod} \ne 0, \mathrm{target}_i \ne 0$. |
| | `executable_lattice_homeostasis_and_deadzone_stalling_dichotomy` (5.3) | 1D executable `Int.tdiv` leaky update satisfies $|w_t| \le \max(|w_0|, \eta_{\max})$, **permanently stalls at $0$** when $w_0 = 0 \land p |d_t| < q$, and escapes to $\pm 1$ when $p d_t \ge q$ / $\le -q$. |

## Zero-Cheat v3 Empirical Summary (`SEEDS = [42, 43, 44]`, Haar-Rotated $O(D)$)

| Experiment | Honest Baseline / Negative Boundary | Verified Transcendental-Free / Dyadic Mechanism |
| :--- | :--- | :--- |
| **1. Divisive Shunting vs. $\tanh$** ($D=32$ rotated) | Wide Affine $H=64$ fails XOR (`AccAnti = 0.4875`); Unshunted cubic `100%` diverges at $T=8, s=2.6$; Pure ERM `1-Obs` overfits shortcuts (`SFR = 0.58–0.74`). | Under coordinate-blind `1-CF`, divisive shunting achieves **`AccAnti = 0.9750±0.0068, SFR = 0.0083`** ($T=4$) and **`0.9875±0.0034`** ($T=8, s=2.6$, `div = 0.00`); `b=4` ($2^{-4}\mathbb{Z}$) `tdiv` reaches **`AccAnti = 0.9944±0.0052, SFR = 0.0000`**. |
| **2. Dead-Zone Shortcut Dichotomy** ($d_c=16, d_{\mathrm{spur}}=64$ rotated) | **2A Pure ERM**: Coarse $b$ fails to remove 64-dim correlated shortcuts (`SFR = 0.74–0.94`, collapsing to `0.4806` constant-sign output at `b=1,0`, confirming **Thm 3.2b**). | **2B Bounded Leak** (imperfect unlabeled aug): `b=3` (`AccCF = 0.9347, SFR = 0.0236, U_zero = 85.5%`) and `b=2` (`AccCF = 0.9556, SFR = 0.0236, U_zero = 91.4%`) beat matched-$L_2$ `FP64` (`AccCF = 0.8778, SFR = 0.1167`) and `FP64_strongL2` (`AccCF = 0.9278, SFR = 0.0556`). |
| **3. Stochastic Epistemic Gate** (Isotropic $L_2$, Val-Calibrated) | Output bias (`learned_w_with_bias`) shifts near-zero OOD logits off $0$ (`Unanimous OrthAbst = 0.6917`; `Val-Stoch OrthAbst = 0.6361, Val-Stoch AURC = 0.5081`); non-orthogonal concept interpolations reduce `Unanimous` abstention to `0.8056` (`Val-Stoch 0.8111`) vs. `1.0000` deterministic margin. | Zero-bias homogeneous hub (`pure_hub_zero_bias`) achieves **`SeenCov = 1.0000, OrthAbst = 1.0000`** under zero-parameter sign unanimity (`AURC = n/a`), while validation-calibrated stochastic uncertainty (`Val-Stoch`) achieves **`AURC = 0.1545`** on `Seen + Orth-OOD` (matching `Val-Det AURC = 0.1545`). |
| **4. Backprop-Free 3-Factor Plasticity** (Unaligned random orth $V$) | **4-I** naive 4-matrix Hebbian fails (`AccAnti = 0.0806`); **4-II** `96%`-confounded stream binds shortcuts (`AccAnti = 0.4792`); **4-III** `b=4` `tdiv` stalls at low LR (`||U|| = 0.00, AccAnti = 0.4917`) and oscillates at high LR (`0.5861`). | **4-III** unaligned orthogonal apical routing on decorrelated streams achieves **`AccAnti = 1.0000±0.0000`** in `FP64` and **`AccAnti = 1.0000±0.0000`** at low LR via **`b=4` ($2^{-4}\mathbb{Z}$) stochastic dyadic rounding** (zero backprop!). |

## Reproduction Commands

```bash
# 1. Machine-check all 19 Zero-Cheat v3 Lean 4 theorems
cd atg_synaptic_theory/formal
lake build
lake env lean Verify.lean
.lake/build/bin/verify_atg_learning

# 2. Reproduce all 4 Haar-rotated Zero-Cheat v3 benchmarks
cd ../..
python3 atg_synaptic_theory/experiments/run_atg_synaptic_verification.py

# 3. Regenerate publication figures and compile the pdfLaTeX manuscript
python3 atg_synaptic_theory/paper/make_paper_figures.py
cd atg_synaptic_theory/paper
pdflatex -interaction=nonstopmode -halt-on-error -jobname=atg_synaptic_paper main.tex
pdflatex -interaction=nonstopmode -halt-on-error -jobname=atg_synaptic_paper main.tex
```
