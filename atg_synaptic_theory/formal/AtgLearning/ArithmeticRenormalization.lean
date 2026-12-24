/-
  ATG Synaptic Tensor Learning Theory — Module 3: Arithmetic Renormalization & Rank Compression
  Audited & Hardened Formalization:
  1. Theorem 3.1 (`atg_error_slack_strictly_relaxes_rank_demand`):
     Enforces valid physical ATG error-slack regimes (`denom > 0`, `0 ≤ α`, `0 ≤ β₁ < β₂`,
     `α + β₂ < denom`), couples `atgNetRankDemand` directly to ATG's two-error spectral-price
     inequality `(denom - err) * pY ≤ denom * pZ + err * diam + denom * delta`, and proves strict
     monotonic relaxation `(β₂ - β₁) * (pY + diam) > 0` of required Steiner-hub rank demand.
  2. Theorem 3.2 (`arithmetic_renormalization_eliminates_surface_shortcuts`):
     Using odd-symmetric `dyadicDeadzoneQuant` (`Int.tdiv`), proves on the EXACT SAME spurious
     perturbation `τ_fine ≤ spur < δ ≤ τ` that fine quantization (`1 ≤ τ_fine < δ`) leaks spurious
     surface shortcuts (`Q_{τ_fine} ≥ 1`) while coarse renormalized quantization (`δ ≤ τ ≤ A_causal - δ`)
     simultaneously annihilates `sg = 0` shortcuts (`Q_τ = 0`) and preserves odd-symmetric causal
     polarities (`Q_τ ≥ 1` for `sg = +1`, `Q_τ ≤ -1` for `sg = -1`, with `Q_τ(-z) = -Q_τ(z)`).
  3. Theorem 3.3 (`dyadic_steiner_hypothesis_log_capacity_compression`):
     Proves both linear bit-capacity compression AND strict exponential hypothesis-space cardinality
     compression `2 ^ steinerBits < 2 ^ denseBits` for all `d ≥ 3, k ≥ 2, 1 ≤ r ≤ d`.
-/

import AtgLearning.SynapticStabilization

namespace AtgLearning

/-- Net lower-bound numerator `(denom - err) * pY - err * diam` on `denom * (pZ + delta)`
    deduced from ATG's two-error spectral-price stability inequality. -/
def atgNetRankDemand (denom err pY diam : Int) : Int :=
  (denom - err) * pY - err * diam

/-- Theorem 3.1 (ATG Approximation-Error Slack Strictly Relaxes Valid Steiner-Hub Rank Demand):
    In the valid ATG error regime (`denom > 0`, `0 ≤ alpha`, `0 ≤ beta1 < beta2`, `alpha + beta2 < denom`)
    with `pY > 0` and `diam ≥ 0`:
    1. Whenever `pZ, delta` satisfy ATG's two-error inequality at error `err = alpha + beta2`,
       `atgNetRankDemand denom (alpha + beta2) pY diam ≤ denom * (pZ + delta)`;
    2. Increasing dyadic rounding slack from `beta1` to `beta2` strictly decreases `atgNetRankDemand`
       by `(beta2 - beta1) * (pY + diam) > 0`. -/
theorem atg_error_slack_strictly_relaxes_rank_demand
    (denom alpha beta1 beta2 pY diam pZ delta : Int)
    (hDenom : denom > 0)
    (hAlpha : 0 ≤ alpha)
    (hBetaLo : 0 ≤ beta1)
    (hBeta : beta1 < beta2)
    (hRegime : alpha + beta2 < denom)
    (hNonTrivial : pY > 0 ∧ diam ≥ 0) :
    (((denom - (alpha + beta2)) * pY ≤ denom * pZ + (alpha + beta2) * diam + denom * delta) →
      atgNetRankDemand denom (alpha + beta2) pY diam ≤ denom * (pZ + delta)) ∧
    atgNetRankDemand denom (alpha + beta1) pY diam -
      atgNetRankDemand denom (alpha + beta2) pY diam =
      (beta2 - beta1) * (pY + diam) ∧
    atgNetRankDemand denom (alpha + beta2) pY diam <
      atgNetRankDemand denom (alpha + beta1) pY diam := by
  unfold atgNetRankDemand
  have _ := hDenom; have _ := hAlpha; have _ := hBetaLo; have _ := hRegime
  have hDiffPos : beta2 - beta1 > 0 := by omega
  have hSumPos : pY + diam > 0 := by omega
  have hProdPos : (beta2 - beta1) * (pY + diam) > 0 := Int.mul_pos hDiffPos hSumPos
  have hC1 :
      ((denom - (alpha + beta2)) * pY ≤ denom * pZ + (alpha + beta2) * diam + denom * delta) →
      (denom - (alpha + beta2)) * pY - (alpha + beta2) * diam ≤ denom * (pZ + delta) := by
    intro hAtg
    have hDist : denom * (pZ + delta) = denom * pZ + denom * delta := Int.mul_add denom pZ delta
    omega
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
  exact ⟨hC1, hAlgebra, by omega⟩

/-- Composite pre-quantization latent signal `z = aCausal * sg + spurPlusNoise`. -/
def compositeLatentSignal (aCausal : Nat) (sg : Int) (spurPlusNoise : Int) : Int :=
  (aCausal : Int) * sg + spurPlusNoise

/-- Theorem 3.2 (Odd-Symmetric Arithmetic Renormalization Window — Shortcut Annihilation vs. Fine Leakage):
    Suppose spurious surface shortcuts + finite-sample noise satisfy `|spurNoise| < δ` (`δ ≥ 2` when
    comparing strictly finer lattices `1 ≤ τ_fine < δ`), while causal amplitude satisfies `aCausal ≥ τ + δ`
    and coarse renormalized threshold satisfies `τ ≥ δ`:
    1. **Simultaneous Fine-Scale Leakage vs. Coarse-Scale Annihilation**: For any fine grid `1 ≤ τ_fine < δ`
       and spurious shortcut `τ_fine ≤ spur < δ` under null causal state `sg = 0`, fine quantization
       leaks `Q_{τ_fine}(z) ≥ 1` while renormalized quantization annihilates it (`Q_τ(z) = 0`)!
    2. **Odd-Symmetric Causal Polarity Preservation**: Across ALL perturbations `|spurNoise| < δ`,
       `Q_τ` annihilates `sg = 0` to `0`, maps `sg = +1` to `≥ 1`, maps `sg = -1` to `≤ -1`, and
       satisfies exact odd symmetry `Q_τ(compositeLatentSignal aCausal (-sg) (-spurNoise)) = -Q_τ(...)`. -/
theorem arithmetic_renormalization_eliminates_surface_shortcuts
    (aCausal delta tau : Nat)
    (hDelta : delta ≥ 1)
    (hTauLo : tau ≥ delta)
    (hTauHi : aCausal ≥ tau + delta) :
    (∀ (tauFine : Nat) (spur : Int),
      1 ≤ tauFine → tauFine < delta → (tauFine : Int) ≤ spur → spur < (delta : Int) →
      dyadicDeadzoneQuant tauFine (compositeLatentSignal aCausal 0 spur) ≥ 1 ∧
      dyadicDeadzoneQuant tau (compositeLatentSignal aCausal 0 spur) = 0) ∧
    (∀ (spurNoise : Int),
      spurNoise.natAbs < delta →
      dyadicDeadzoneQuant tau (compositeLatentSignal aCausal 0 spurNoise) = 0 ∧
      dyadicDeadzoneQuant tau (compositeLatentSignal aCausal 1 spurNoise) ≥ 1 ∧
      dyadicDeadzoneQuant tau (compositeLatentSignal aCausal (-1) spurNoise) ≤ -1 ∧
      dyadicDeadzoneQuant tau (compositeLatentSignal aCausal (-1) (-spurNoise)) =
        -dyadicDeadzoneQuant tau (compositeLatentSignal aCausal 1 spurNoise)) := by
  have hMod2 := dyadic_deadzone_trilinear_conjunctive_sparsity tau (by omega)
  constructor
  · intro tauFine spur hFine1 _hFineLt hSpurLo hSpurHi
    have hFineProps := dyadic_deadzone_trilinear_conjunctive_sparsity tauFine hFine1
    unfold compositeLatentSignal
    simp only [Int.mul_zero, Int.zero_add]
    have hLeak : dyadicDeadzoneQuant tauFine spur ≥ 1 := hFineProps.2.2.1 spur hSpurLo
    have hSpurAbsLt : spur.natAbs < tau := by omega
    have hKill : dyadicDeadzoneQuant tau spur = 0 := dyadicDeadzoneQuant_deadzone_zero tau spur hSpurAbsLt
    exact ⟨hLeak, hKill⟩
  · intro spurNoise hBound
    have hZero : dyadicDeadzoneQuant tau (compositeLatentSignal aCausal 0 spurNoise) = 0 := by
      unfold compositeLatentSignal
      simp only [Int.mul_zero, Int.zero_add]
      exact dyadicDeadzoneQuant_deadzone_zero tau spurNoise (Nat.lt_of_lt_of_le hBound hTauLo)
    have hPos : dyadicDeadzoneQuant tau (compositeLatentSignal aCausal 1 spurNoise) ≥ 1 := by
      unfold compositeLatentSignal
      exact hMod2.2.2.1 ((aCausal : Int) * 1 + spurNoise) (by omega)
    have hNeg : dyadicDeadzoneQuant tau (compositeLatentSignal aCausal (-1) spurNoise) ≤ -1 := by
      unfold compositeLatentSignal
      exact hMod2.2.2.2.1 ((aCausal : Int) * (-1) + spurNoise) (by omega)
    have hSym : dyadicDeadzoneQuant tau (compositeLatentSignal aCausal (-1) (-spurNoise)) =
                -dyadicDeadzoneQuant tau (compositeLatentSignal aCausal 1 spurNoise) := by
      unfold compositeLatentSignal
      have hNegArg : (aCausal : Int) * (-1) + (-spurNoise) = -((aCausal : Int) * 1 + spurNoise) := by omega
      rw [hNegArg, dyadicDeadzoneQuant_odd_symmetry]
    exact ⟨hZero, hPos, hNeg, hSym⟩

/-- Discrete description-length bit capacity of a quantized dense 4th-order tensor `(d, d, k, d)`. -/
def denseLatticeBitCapacity (d k bitsPerEntry : Nat) : Nat :=
  (d * d * d * k) * bitsPerEntry

/-- Discrete description-length bit capacity of a Rank-`R` dyadic Steiner-CP NMDTU (`U, V, M, wOut`). -/
def steinerLatticeBitCapacity (r d k bitsPerEntry : Nat) : Nat :=
  (r * (3 * d + k)) * bitsPerEntry

private theorem pow2_strict_mono : {a b : Nat} → a < b → (2 : Nat) ^ a < (2 : Nat) ^ b
  | a, b, hLt => by
    induction b with
    | zero => omega
    | succ b' ih =>
      rw [Nat.pow_succ]
      have hPos : (2 : Nat) ^ b' ≥ 1 := Nat.one_le_pow b' 2 (by omega)
      by_cases hEq : a = b'
      · subst hEq; omega
      · have hLt' : a < b' := by omega
        have hPrev := ih hLt'
        omega

/-- Theorem 3.3 (Implicit Lattice Generalization — Bit-Capacity & Hypothesis-Cardinality Compression):
    For `d ≥ 3`, `k ≥ 2`, `1 ≤ r ≤ d`, and `1 ≤ b₁ < b₂`, Rank-`r` `b₁`-bit Steiner-CP hubs strictly
    compress both bit description length AND discrete hypothesis-class cardinality `2 ^ bits` below
    higher-precision `b₂` hubs and dense 4th-order lattices. -/
theorem dyadic_steiner_hypothesis_log_capacity_compression
    (r d k b1 b2 : Nat)
    (hd : d ≥ 3) (hk : k ≥ 2) (hr1 : r ≥ 1) (hrd : r ≤ d)
    (hb1 : b1 ≥ 1) (hb12 : b1 < b2) :
    steinerLatticeBitCapacity r d k b1 < steinerLatticeBitCapacity r d k b2 ∧
    steinerLatticeBitCapacity r d k b1 < denseLatticeBitCapacity d k b1 ∧
    (2 : Nat) ^ steinerLatticeBitCapacity r d k b1 <
      (2 : Nat) ^ denseLatticeBitCapacity d k b1 := by
  unfold steinerLatticeBitCapacity denseLatticeBitCapacity
  have hParamPos : r * (3 * d + k) > 0 := Nat.mul_pos (by omega) (by omega)
  have hBitMono : (r * (3 * d + k)) * b1 < (r * (3 * d + k)) * b2 :=
    Nat.mul_lt_mul_of_pos_left hb12 hParamPos
  have hdd : d * d ≥ 9 := Nat.mul_le_mul hd hd
  have hInner : 3 * d + k < d * d * k := by
    have h1 : d * d * 2 ≤ d * d * k := Nat.mul_le_mul_left (d * d) hk
    have h2 : 9 * k ≤ d * d * k := Nat.mul_le_mul_right k hdd
    have h3 : 3 * d ≤ d * d := Nat.mul_le_mul_right d hd
    omega
  have hRankLe : r * (3 * d + k) ≤ d * (3 * d + k) := Nat.mul_le_mul_right (3 * d + k) hrd
  have hDenseGt : d * (3 * d + k) < d * (d * d * k) := Nat.mul_lt_mul_of_pos_left hInner (by omega)
  have hAssoc : d * (d * d * k) = d * d * d * k := by rw [← Nat.mul_assoc, ← Nat.mul_assoc]
  rw [hAssoc] at hDenseGt
  have hParamLt : r * (3 * d + k) < d * d * d * k := Nat.lt_of_le_of_lt hRankLe hDenseGt
  have hCapLt : (r * (3 * d + k)) * b1 < (d * d * d * k) * b1 :=
    Nat.mul_lt_mul_of_pos_right hParamLt (by omega)
  exact ⟨hBitMono, hCapLt, pow2_strict_mono hCapLt⟩

end AtgLearning
