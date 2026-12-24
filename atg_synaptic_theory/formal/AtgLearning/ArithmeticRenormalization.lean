/-
  ATG Synaptic Tensor Learning Theory — Module 3: Arithmetic Renormalization & Rank Compression
  Formalizes how Arithmetic Tensor Geometry (ATG) approximation errors `(α, β)` simplify machine
  learning by compressing required Steiner-hub rank and inducing an algebraic renormalization window
  that erases spurious surface shortcuts while preserving causal invariants:
  1. Theorem 3.1 (`atg_error_slack_strictly_relaxes_rank_demand`):
     Under ATG's two-error spectral-price stability inequality, increasing dyadic rounding slack
     from `β₁` to `β₂ > β₁` (coarser `2^{-b} ℤ` lattice, within `α + β₂ ≤ D`) strictly lowers the
     required Steiner-hub spectral-price demand `(D - (α + β)) * pY` and net rank floor when `pY > 0`.
  2. Theorem 3.2 (`arithmetic_renormalization_eliminates_surface_shortcuts`):
     For latent representations `z(s_g, c_x, ξ) = A_causal * s_g + A_spur * c_x + ξ` where surface
     shortcuts and finite-sample noise satisfy `|A_spur * c_x + ξ| < δ` while true causal invariants
     have amplitude `A_causal ≥ τ + δ`:
     - Fine-lattice overfitting (`τ_fine ≤ A_spur` at zero noise) leaks non-zero spurious surface
       shortcuts when causal rule `s_g = 0`;
     - Renormalized dyadic coarseness `δ ≤ τ ≤ A_causal - δ` identically annihilates ALL surface
       shortcuts and noise when `s_g = 0` (`Q_τ(z) = 0`), while strictly preserving positive and
       negative causal polarity (`Q_τ(z) ≥ 1` for `s_g = +1` and `Q_τ(z) ≤ -1` for `s_g = -1`).
  3. Theorem 3.3 (`dyadic_steiner_hypothesis_log_capacity_compression`):
     Restricting a Rank-`R` 4th-order Steiner-CP NMDTU over `L` discrete dyadic lattice levels
     compresses discrete log-hypothesis capacity from dense `d^3 * K * bitsPerWeight` down to
     `R * (3d + K) * bitsPerWeight`, strictly reducing metric entropy for all `d ≥ 4, K ≥ 2, 1 ≤ R ≤ d`.
-/

import AtgLearning.SynapticStabilization

namespace AtgLearning

/-- Net lower-bound numerator on `denom * pZ + denom * deltaLog3` imposed by ATG's two-error
    stability inequality `(denom - err) * pY ≤ denom * pZ + err * diam + denom * deltaLog3`,
    namely `(denom - err) * pY - err * diam`. -/
def atgNetRankDemand (denom err pY diam : Int) : Int :=
  (denom - err) * pY - err * diam

/-- Theorem 3.1 (ATG Approximation-Error Slack Strictly Relaxes Steiner-Hub Rank Demand):
    Whenever target 3-terminal causal price is positive (`pY > 0, diam ≥ 0`) and dyadic rounding
    slack increases from `β₁` to `β₂ > β₁`, the net spectral-price demand `atgNetRankDemand`
    decreases strictly by `(β₂ - β₁) * (pY + diam) > 0`, permitting lower-rank Steiner-CP circuits. -/
theorem atg_error_slack_strictly_relaxes_rank_demand
    (denom alpha beta1 beta2 pY diam : Int)
    (hBeta : beta1 < beta2)
    (hNonTrivial : pY > 0 ∧ diam ≥ 0) :
    atgNetRankDemand denom (alpha + beta1) pY diam -
      atgNetRankDemand denom (alpha + beta2) pY diam =
      (beta2 - beta1) * (pY + diam) ∧
    atgNetRankDemand denom (alpha + beta2) pY diam <
      atgNetRankDemand denom (alpha + beta1) pY diam := by
  unfold atgNetRankDemand
  have hDiffPos : beta2 - beta1 > 0 := by omega
  have hSumPos : pY + diam > 0 := by omega
  have hProdPos : (beta2 - beta1) * (pY + diam) > 0 := Int.mul_pos hDiffPos hSumPos
  have hAlgebra :
      ((denom - (alpha + beta1)) * pY - (alpha + beta1) * diam) -
      ((denom - (alpha + beta2)) * pY - (alpha + beta2) * diam) =
      (beta2 - beta1) * (pY + diam) := by
    have h1 : (denom - (alpha + beta1)) * pY = denom * pY - (alpha + beta1) * pY := Int.sub_mul _ _ _
    have h2 : (denom - (alpha + beta2)) * pY = denom * pY - (alpha + beta2) * pY := Int.sub_mul _ _ _
    have h3 : (alpha + beta1) * pY = alpha * pY + beta1 * pY := Int.add_mul _ _ _
    have h4 : (alpha + beta2) * pY = alpha * pY + beta2 * pY := Int.add_mul _ _ _
    have h5 : (alpha + beta1) * diam = alpha * diam + beta1 * diam := Int.add_mul _ _ _
    have h6 : (alpha + beta2) * diam = alpha * diam + beta2 * diam := Int.add_mul _ _ _
    have h7 : (beta2 - beta1) * (pY + diam) =
              beta2 * pY + beta2 * diam - beta1 * pY - beta1 * diam := by
      rw [Int.sub_mul, Int.mul_add, Int.mul_add]
      omega
    omega
  refine ⟨hAlgebra, ?_⟩
  omega

/-- Composite pre-quantization latent signal `z = aCausal * sg + spurPlusNoise`. -/
def compositeLatentSignal (aCausal : Nat) (sg : Int) (spurPlusNoise : Int) : Int :=
  (aCausal : Int) * sg + spurPlusNoise

/-- Theorem 3.2 (Arithmetic Renormalization Window — Eliminating Spurious Surface Shortcuts via `2^{-b} ℤ`):
    Suppose spurious surface cues + finite-sample noise satisfy `|spurPlusNoise| < δ` (`δ ≥ 1`),
    while true causal signal amplitude satisfies `aCausal ≥ τ + δ` and lattice threshold satisfies `τ ≥ δ`:
    1. **Fine-Lattice Overfitting Leakage**: At fine precision `1 ≤ τ_fine ≤ spur`, even when causal
       signal `sg = 0`, `dyadicDeadzoneQuant τ_fine` leaks non-zero shortcut activation `≥ 1`.
    2. **Renormalized Causal Isolation (`δ ≤ τ ≤ aCausal - δ`)**:
       - When causal state `sg = 0`, `dyadicDeadzoneQuant τ` outputs exact `0` for ALL spurious/noisy perturbations;
       - When causal state `sg = +1`, `dyadicDeadzoneQuant τ` outputs strictly positive `≥ 1`;
       - When causal state `sg = -1`, `dyadicDeadzoneQuant τ` outputs strictly negative `≤ -1`. -/
theorem arithmetic_renormalization_eliminates_surface_shortcuts
    (aCausal delta tau : Nat)
    (hDelta : delta ≥ 1)
    (hTauLo : tau ≥ delta)
    (hTauHi : aCausal ≥ tau + delta) :
    (∀ (tauFine : Nat) (spur : Int),
      tauFine ≥ 1 → spur ≥ (tauFine : Int) →
      dyadicDeadzoneQuant tauFine (compositeLatentSignal aCausal 0 spur) ≥ 1) ∧
    (∀ (spurNoise : Int),
      spurNoise.natAbs < delta →
      dyadicDeadzoneQuant tau (compositeLatentSignal aCausal 0 spurNoise) = 0 ∧
      dyadicDeadzoneQuant tau (compositeLatentSignal aCausal 1 spurNoise) ≥ 1 ∧
      dyadicDeadzoneQuant tau (compositeLatentSignal aCausal (-1) spurNoise) ≤ -1) := by
  constructor
  · intro tauFine spur hFinePos hSpurGe
    unfold compositeLatentSignal dyadicDeadzoneQuant
    simp only [Int.mul_zero, Int.zero_add]
    have hNotLt : ¬ (spur.natAbs < tauFine) := by omega
    simp only [hNotLt, ↓reduceIte]
    have hDivGe1 : spur / (tauFine : Int) ≥ (tauFine : Int) / (tauFine : Int) :=
      Int.ediv_le_ediv (by omega) hSpurGe
    have hSelf : (tauFine : Int) / (tauFine : Int) = 1 := Int.ediv_self (by omega)
    omega
  · intro spurNoise hBound
    have hZeroCase : dyadicDeadzoneQuant tau (compositeLatentSignal aCausal 0 spurNoise) = 0 := by
      unfold compositeLatentSignal dyadicDeadzoneQuant
      simp only [Int.mul_zero, Int.zero_add]
      have hLtTau : spurNoise.natAbs < tau := Nat.lt_of_lt_of_le hBound hTauLo
      simp [hLtTau]
    have hPosCase : dyadicDeadzoneQuant tau (compositeLatentSignal aCausal 1 spurNoise) ≥ 1 := by
      unfold compositeLatentSignal dyadicDeadzoneQuant
      simp only [Int.mul_one]
      have hValGeTau : (aCausal : Int) + spurNoise ≥ (tau : Int) := by omega
      have hNotLt : ¬ (((aCausal : Int) + spurNoise).natAbs < tau) := by omega
      simp only [hNotLt, ↓reduceIte]
      have hDivGe : ((aCausal : Int) + spurNoise) / (tau : Int) ≥ (tau : Int) / (tau : Int) :=
        Int.ediv_le_ediv (by omega) hValGeTau
      have hSelf : (tau : Int) / (tau : Int) = 1 := Int.ediv_self (by omega)
      omega
    have hNegCase : dyadicDeadzoneQuant tau (compositeLatentSignal aCausal (-1) spurNoise) ≤ -1 := by
      unfold compositeLatentSignal dyadicDeadzoneQuant
      have hValLeNegTau : (aCausal : Int) * (-1) + spurNoise ≤ -(tau : Int) := by omega
      have hNotLt : ¬ (((aCausal : Int) * (-1) + spurNoise).natAbs < tau) := by omega
      simp only [hNotLt, ↓reduceIte]
      have hDivLe : ((aCausal : Int) * (-1) + spurNoise) / (tau : Int) ≤
                    (-(tau : Int)) / (tau : Int) :=
        Int.ediv_le_ediv (by omega) hValLeNegTau
      have hNegSelf : (-(tau : Int)) / (tau : Int) = -1 := by
        rw [Int.neg_ediv_of_dvd (Int.dvd_refl (tau : Int)), Int.ediv_self (by omega)]
      omega
    exact ⟨hZeroCase, hPosCase, hNegCase⟩

/-- Discrete description-length / metric-entropy bit capacity of a quantized dense 4th-order tensor. -/
def denseLatticeBitCapacity (d k bitsPerEntry : Nat) : Nat :=
  (d * d * d * k) * bitsPerEntry

/-- Discrete description-length / metric-entropy bit capacity of a Rank-`R` dyadic Steiner-CP NMDTU. -/
def steinerLatticeBitCapacity (r d k bitsPerEntry : Nat) : Nat :=
  (r * (3 * d + k)) * bitsPerEntry

/-- Theorem 3.3 (Implicit Lattice Generalization — Metric-Entropy Compression of Dyadic Steiner Hubs):
    For `d ≥ 4`, `k ≥ 2`, `1 ≤ r ≤ d`, and finite lattice bit-width `b₁ ≥ 1`, constraining Steiner-CP
    factors to `b₁`-bit dyadic levels bounds total hypothesis description length linearly in `(r, d, b₁)`
    and strictly below the dense 4th-order lattice capacity (`r*(3d+k)*b₁ < d^3*k*b₁`), while lowering
    bit-width from `b₂` to `b₁ < b₂` strictly reduces capacity without explicit L2 weight decay. -/
theorem dyadic_steiner_hypothesis_log_capacity_compression
    (r d k b1 b2 : Nat)
    (hd : d ≥ 4) (hk : k ≥ 2) (hr1 : r ≥ 1) (hrd : r ≤ d)
    (hb1 : b1 ≥ 1) (hb12 : b1 < b2) :
    steinerLatticeBitCapacity r d k b1 < steinerLatticeBitCapacity r d k b2 ∧
    steinerLatticeBitCapacity r d k b1 < denseLatticeBitCapacity d k b1 := by
  unfold steinerLatticeBitCapacity denseLatticeBitCapacity
  have hParamPos : r * (3 * d + k) > 0 := by
    have h3dk : 3 * d + k > 0 := by omega
    exact Nat.mul_pos (by omega) h3dk
  have hBitMono : (r * (3 * d + k)) * b1 < (r * (3 * d + k)) * b2 :=
    Nat.mul_lt_mul_of_pos_left hb12 hParamPos
  have hdd : d * d ≥ 16 := Nat.mul_le_mul hd hd
  have hInner : 3 * d + k < d * d * k := by
    have h1 : d * d * 2 ≤ d * d * k := Nat.mul_le_mul_left (d * d) hk
    have h2 : 16 * k ≤ d * d * k := Nat.mul_le_mul_right k hdd
    have h3 : 4 * d ≤ d * d := Nat.mul_le_mul_right d hd
    omega
  have hRankLe : r * (3 * d + k) ≤ d * (3 * d + k) :=
    Nat.mul_le_mul_right (3 * d + k) hrd
  have hDenseGt : d * (3 * d + k) < d * (d * d * k) :=
    Nat.mul_lt_mul_of_pos_left hInner (by omega)
  have hAssoc : d * (d * d * k) = d * d * d * k := by
    rw [← Nat.mul_assoc, ← Nat.mul_assoc]
  rw [hAssoc] at hDenseGt
  have hParamLt : r * (3 * d + k) < d * d * d * k := Nat.lt_of_le_of_lt hRankLe hDenseGt
  have hCapLt : (r * (3 * d + k)) * b1 < (d * d * d * k) * b1 :=
    Nat.mul_lt_mul_of_pos_right hParamLt (by omega)
  exact ⟨hBitMono, hCapLt⟩

end AtgLearning
