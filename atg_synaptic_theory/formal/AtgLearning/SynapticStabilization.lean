/-
  ATG Synaptic Tensor Learning Theory — Module 2: Biological Synaptic & Lattice Stabilization
  Audited & Hardened Formalization:
  1. Theorem 2.1 (`unbounded_trilinear_self_iteration_diverges`):
     Pure unregularized cubic self-contraction `r_{t+1} = r_t^3` satisfies the exact doubly
     exponential closed form `r_t = r_0 ^ (3 ^ t)` and diverges past every finite ceiling `C`
     whenever `r_0 ≥ 2`.
  2. Theorem 2.2 (`dendritic_shunting_inhibition_replaces_tanh`):
     Divisive GABAergic shunting `S_M(z) = (M * z) / (M + |z|)` (`M ≥ 1`) satisfies ALL five
     defining squashing properties without transcendental functions: (i) exact zero & unit-scale
     origin denominator, (ii) exact odd symmetry `S_M(-z) = -S_M(z)`, (iii) strict `(-M, M)`
     saturation, (iv) sign conservation, and (v) global strict monotonicity (`z₁ < z₂ ⟹ S_M(z₁) < S_M(z₂)`).
  3. Theorem 2.3 (`synaptic_precision_leak_lyapunov_bound`):
     Synthesizes the explicit closed-form Lyapunov attractor ceiling `K* = max(e_0, (B + p - 1) / p)`
     (eliminating external `K` assumptions) and proves both global uniform boundedness `e_t ≤ K*`
     for all `t ∈ ℕ` AND strict step-wise Lyapunov contraction `e_{t+1} < e_t` whenever `p * e_t > B`.
  4. Theorem 2.4 (`dyadic_deadzone_trilinear_conjunctive_sparsity`):
     Uses symmetric truncated integer division `Int.tdiv` (fixing Euclidean `Int.ediv` negative
     asymmetry!), proving exact odd symmetry `Q_τ(-u) = -Q_τ(u)` for ALL `u ∈ ℤ`, 3-way conjunctive
     sub-threshold noise annihilation, and exact suprathreshold parity routing.
  5. Theorem 2.5 (`modular_dyadic_ring_closure_and_inrange_identity`):
     Proves centered two's-complement modular wrap onto `[-halfMod, halfMod)` satisfies strict range
     enclosure, exact in-range identity (`-halfMod ≤ z < halfMod ⟹ wrap(z) = z`), and exact modular
     congruence `(z - wrap(z)) % (2 * halfMod) = 0`.
-/

namespace AtgLearning

/-- Pure unregularized trilinear self-iteration `r_{t+1} = r_t^3`. -/
def trilinearSelfIter (r0 : Nat) : Nat → Nat
  | 0 => r0
  | t + 1 =>
    let rt := trilinearSelfIter r0 t
    rt * rt * rt

/-- Theorem 2.1 (Exact Doubly-Exponential Growth & Divergence of Unregularized Multilinear Iteration):
    `trilinearSelfIter r0 t = r0 ^ (3 ^ t)` for all `t`, and for `r0 ≥ 2` it exceeds every ceiling `C`. -/
theorem unbounded_trilinear_self_iteration_diverges
    (r0 : Nat) (hr0 : r0 ≥ 2) :
    (∀ t : Nat, trilinearSelfIter r0 t = r0 ^ (3 ^ t)) ∧
    (∀ C : Nat, ∃ t : Nat, trilinearSelfIter r0 t > C) := by
  have hClosed : ∀ t : Nat, trilinearSelfIter r0 t = r0 ^ (3 ^ t) := by
    intro t
    induction t with
    | zero => simp [trilinearSelfIter]
    | succ k ih =>
      simp only [trilinearSelfIter, ih]
      have hPow3 : 3 ^ (k + 1) = 3 ^ k + 3 ^ k + 3 ^ k := by
        rw [Nat.pow_succ]
        omega
      rw [hPow3, Nat.pow_add, Nat.pow_add]
  have hLinearFloor : ∀ t : Nat, trilinearSelfIter r0 t ≥ 2 + 3 * t := by
    intro t
    induction t with
    | zero => simp [trilinearSelfIter]; exact hr0
    | succ k ih =>
      simp only [trilinearSelfIter]
      have hk2 : trilinearSelfIter r0 k ≥ 2 := by omega
      have hSq4 : trilinearSelfIter r0 k * trilinearSelfIter r0 k ≥ 4 := Nat.mul_le_mul hk2 hk2
      have hCub : trilinearSelfIter r0 k * trilinearSelfIter r0 k * trilinearSelfIter r0 k ≥
                  4 * trilinearSelfIter r0 k :=
        Nat.mul_le_mul_right (trilinearSelfIter r0 k) hSq4
      omega
  refine ⟨hClosed, ?_⟩
  intro C
  refine ⟨C + 1, ?_⟩
  have hAt := hLinearFloor (C + 1)
  omega

/-- Integer-scaled divisive dendritic shunting numerator `M * z` and positive denominator `M + |z|`. -/
def shuntingNumerator (cap : Nat) (z : Int) : Int :=
  (cap : Int) * z

def shuntingDenominator (cap : Nat) (z : Int) : Nat :=
  cap + z.natAbs

/-- Cross-multiplied strict monotonicity helper for `S_M(z) = (M * z) / (M + |z|)`. -/
private theorem shunting_cross_strict_mono
    (M : Nat) (hM : M ≥ 1) (z1 z2 : Int) (hLt : z1 < z2) :
    shuntingNumerator M z1 * (shuntingDenominator M z2 : Int) <
    shuntingNumerator M z2 * (shuntingDenominator M z1 : Int) := by
  unfold shuntingNumerator shuntingDenominator
  have hmPos : (M : Int) > 0 := by omega
  have hmmPos : (M : Int) * (M : Int) > 0 := Int.mul_pos hmPos hmPos
  by_cases hz1 : z1 ≥ 0
  · have hCast1 : ((M + z1.natAbs : Nat) : Int) = (M : Int) + z1 := by omega
    have hCast2 : ((M + z2.natAbs : Nat) : Int) = (M : Int) + z2 := by omega
    rw [hCast1, hCast2]
    have hExpandL : ((M : Int) * z1) * ((M : Int) + z2) =
                    ((M : Int) * (M : Int)) * z1 + (M : Int) * (z1 * z2) := by
      rw [Int.mul_add, Int.mul_right_comm (M : Int) z1 (M : Int), Int.mul_assoc (M : Int) z1 z2]
    have hExpandR : ((M : Int) * z2) * ((M : Int) + z1) =
                    ((M : Int) * (M : Int)) * z2 + (M : Int) * (z1 * z2) := by
      rw [Int.mul_add, Int.mul_right_comm (M : Int) z2 (M : Int), Int.mul_assoc (M : Int) z2 z1, Int.mul_comm z2 z1]
    rw [hExpandL, hExpandR]
    have hCore : ((M : Int) * (M : Int)) * z1 < ((M : Int) * (M : Int)) * z2 :=
      Int.mul_lt_mul_of_pos_left hLt hmmPos
    omega
  · by_cases hz2 : z2 ≥ 0
    · have hz1Neg : z1 < 0 := by omega
      have hDen1Nonneg : 0 ≤ ((M + z1.natAbs : Nat) : Int) := by omega
      have hDen2Pos : ((M + z2.natAbs : Nat) : Int) > 0 := by omega
      have hNum1Neg : (M : Int) * z1 < 0 := Int.mul_neg_of_pos_of_neg hmPos hz1Neg
      have hLhsNeg : ((M : Int) * z1) * ((M + z2.natAbs : Nat) : Int) < 0 :=
        Int.mul_neg_of_neg_of_pos hNum1Neg hDen2Pos
      have hNum2Nonneg : 0 ≤ (M : Int) * z2 := Int.mul_nonneg (by omega) hz2
      have hRhsNonneg : 0 ≤ ((M : Int) * z2) * ((M + z1.natAbs : Nat) : Int) :=
        Int.mul_nonneg hNum2Nonneg hDen1Nonneg
      exact Int.lt_of_lt_of_le hLhsNeg hRhsNonneg
    · have hCast1 : ((M + z1.natAbs : Nat) : Int) = (M : Int) - z1 := by omega
      have hCast2 : ((M + z2.natAbs : Nat) : Int) = (M : Int) - z2 := by omega
      rw [hCast1, hCast2]
      have hExpandL : ((M : Int) * z1) * ((M : Int) - z2) =
                      ((M : Int) * (M : Int)) * z1 - (M : Int) * (z1 * z2) := by
        rw [Int.mul_sub, Int.mul_right_comm (M : Int) z1 (M : Int), Int.mul_assoc (M : Int) z1 z2]
      have hExpandR : ((M : Int) * z2) * ((M : Int) - z1) =
                      ((M : Int) * (M : Int)) * z2 - (M : Int) * (z1 * z2) := by
        rw [Int.mul_sub, Int.mul_right_comm (M : Int) z2 (M : Int), Int.mul_assoc (M : Int) z2 z1, Int.mul_comm z2 z1]
      rw [hExpandL, hExpandR]
      have hCore : ((M : Int) * (M : Int)) * z1 < ((M : Int) * (M : Int)) * z2 :=
        Int.mul_lt_mul_of_pos_left hLt hmmPos
      omega

/-- Theorem 2.2 (Divisive Dendritic Shunting Replaces `tanh` with Exact Odd Symmetry & Strict Monotonicity):
    For any capacity `M ≥ 1` and integers `z, z₁, z₂ ∈ ℤ`, rational divisive shunting `(M * z) / (M + |z|)`
    preserves origin zero & scale, satisfies exact odd symmetry `S_M(-z) = -S_M(z)`, strictly saturates
    inside `(-M, M)`, preserves sign, and is strictly monotonically increasing across all of `ℤ`. -/
theorem dendritic_shunting_inhibition_replaces_tanh
    (M : Nat) (hM : M ≥ 1) (z z1 z2 : Int) :
    shuntingNumerator M 0 = 0 ∧
    shuntingDenominator M 0 = M ∧
    shuntingNumerator M (-z) = -shuntingNumerator M z ∧
    shuntingDenominator M (-z) = shuntingDenominator M z ∧
    (shuntingNumerator M z).natAbs < M * shuntingDenominator M z ∧
    (z > 0 → shuntingNumerator M z > 0) ∧
    (z < 0 → shuntingNumerator M z < 0) ∧
    (z1 < z2 →
      shuntingNumerator M z1 * (shuntingDenominator M z2 : Int) <
      shuntingNumerator M z2 * (shuntingDenominator M z1 : Int)) := by
  have hMono := shunting_cross_strict_mono M hM z1 z2
  unfold shuntingNumerator shuntingDenominator
  have hAbsMul : ((M : Int) * z).natAbs = M * z.natAbs := by
    rw [Int.natAbs_mul]; simp
  have hStrict : M * z.natAbs < M * (M + z.natAbs) :=
    Nat.mul_lt_mul_of_pos_left (by omega) (by omega)
  have hMPos : (M : Int) > 0 := by omega
  refine ⟨by simp, by simp, ?_, ?_, ?_, ?_, ?_, hMono⟩
  · exact Int.mul_neg (M : Int) z
  · simp [Int.natAbs_neg]
  · rw [hAbsMul]; exact hStrict
  · intro hzPos; exact Int.mul_pos hMPos hzPos
  · intro hzNeg; exact Int.mul_neg_of_pos_of_neg hMPos hzNeg

/-- Closed-form equilibrium attractor ceiling `max(e₀, ⌈B / p⌉)` for leaky precision relaxation. -/
def precisionLeakCeiling (e0 p B : Nat) : Nat :=
  Nat.max e0 ((B + p - 1) / p)

/-- Theorem 2.3 (Closed-Form Variational Synaptic Precision Leak Bound & Strict Lyapunov Decay):
    Under `q * e (t + 1) ≤ (q - p) * e t + B` with `1 ≤ p ≤ q`:
    1. `e t ≤ precisionLeakCeiling (e 0) p B` holds unconditionally for ALL `t ∈ ℕ`;
    2. Whenever current error exceeds equilibrium (`p * e t > B`), error strictly decreases (`e (t + 1) < e t`). -/
theorem synaptic_precision_leak_lyapunov_bound
    (e : Nat → Nat) (p q B : Nat)
    (hpPos : p ≥ 1) (hpq : p ≤ q)
    (hStep : ∀ t : Nat, q * e (t + 1) ≤ (q - p) * e t + B) :
    (∀ t : Nat, e t ≤ precisionLeakCeiling (e 0) p B) ∧
    (∀ t : Nat, p * e t > B → e (t + 1) < e t) := by
  let K := precisionLeakCeiling (e 0) p B
  have hCeilDiv : B ≤ p * ((B + p - 1) / p) := by
    have hDivMod := Nat.div_add_mod (B + p - 1) p
    have hModLt : (B + p - 1) % p < p := Nat.mod_lt (B + p - 1) (by omega)
    omega
  have hCeilK : B ≤ p * K := by
    have hLeK : (B + p - 1) / p ≤ K := Nat.le_max_right (e 0) ((B + p - 1) / p)
    exact Nat.le_trans hCeilDiv (Nat.mul_le_mul_left p hLeK)
  have hBound : ∀ t : Nat, e t ≤ K := by
    intro t
    induction t with
    | zero => exact Nat.le_max_left (e 0) ((B + p - 1) / p)
    | succ t' ih =>
      have h1 := hStep t'
      have h2 : (q - p) * e t' ≤ (q - p) * K := Nat.mul_le_mul_left (q - p) ih
      have hSplit : (q - p) * K + p * K = q * K := by
        rw [← Nat.add_mul, Nat.sub_add_cancel hpq]
      have hqBound : q * e (t' + 1) ≤ q * K := by omega
      exact Nat.le_of_mul_le_mul_left hqBound (by omega)
  refine ⟨hBound, ?_⟩
  intro t hAbove
  have h1 := hStep t
  have hExpand : (q - p) * e t + p * e t = q * e t := by
    rw [← Nat.add_mul, Nat.sub_add_cancel hpq]
  have hStrictQ : q * e (t + 1) < q * e t := by omega
  by_cases hGe : e (t + 1) ≥ e t
  · have hMulGe : q * e (t + 1) ≥ q * e t := Nat.mul_le_mul_left q hGe
    omega
  · omega

/-- Odd-symmetric dyadic dead-zone quantizer using truncated division toward zero `Int.tdiv`:
    annihilates `|u| < τ` to `0` AND satisfies exact odd symmetry `Q_τ(-u) = -Q_τ(u)` for ALL `u ∈ ℤ`! -/
def dyadicDeadzoneQuant (tau : Nat) (u : Int) : Int :=
  Int.tdiv u (tau : Int)

/-- Activation-free trilinear Steiner-hub channel with odd-symmetric dyadic dead-zone quantization. -/
def activationFreeDyadicHub (tau : Nat) (wOut uBasal vApical mMod : Int) : Int :=
  let qb := dyadicDeadzoneQuant tau uBasal
  let qa := dyadicDeadzoneQuant tau vApical
  let qm := dyadicDeadzoneQuant tau mMod
  wOut * (qb * qa * qm)

theorem dyadicDeadzoneQuant_odd_symmetry (tau : Nat) (u : Int) :
    dyadicDeadzoneQuant tau (-u) = -dyadicDeadzoneQuant tau u := by
  unfold dyadicDeadzoneQuant
  exact Int.neg_tdiv u (tau : Int)

theorem dyadicDeadzoneQuant_deadzone_zero (tau : Nat) (u : Int) (hLt : u.natAbs < tau) :
    dyadicDeadzoneQuant tau u = 0 := by
  unfold dyadicDeadzoneQuant
  cases u with
  | ofNat m =>
    have hmLt : m < tau := hLt
    change ((m / tau : Nat) : Int) = 0
    have hDiv0 : m / tau = 0 := Nat.div_eq_zero_iff.mpr (Or.inr hmLt)
    simp [hDiv0]
  | negSucc m =>
    have hmLt : m + 1 < tau := hLt
    change -(((m + 1) / tau : Nat) : Int) = 0
    have hDiv0 : (m + 1) / tau = 0 := Nat.div_eq_zero_iff.mpr (Or.inr hmLt)
    simp [hDiv0]

private theorem dyadicDeadzoneQuant_pos_ge_one (tau : Nat) (u : Int)
    (hTau : tau ≥ 1) (hGe : u ≥ (tau : Int)) :
    dyadicDeadzoneQuant tau u ≥ 1 := by
  unfold dyadicDeadzoneQuant
  cases u with
  | ofNat m =>
    have hmGe : m ≥ tau := by simp at hGe; omega
    change ((m / tau : Nat) : Int) ≥ 1
    have hDivGe : m / tau ≥ tau / tau := Nat.div_le_div_right hmGe
    have hSelf : tau / tau = 1 := Nat.div_self (by omega)
    omega
  | negSucc m =>
    have hNeg : Int.negSucc m < 0 := Int.negSucc_lt_zero m
    omega

/-- Theorem 2.4 (Odd-Symmetric Dyadic Dead-Zone + Trilinear 3-Way Conjunctive Sparsity):
    For any threshold `τ ≥ 1`:
    1. **Exact Odd Symmetry**: `dyadicDeadzoneQuant τ (-u) = -dyadicDeadzoneQuant τ u` for ALL `u ∈ ℤ`;
    2. **3-Way Conjunctive Noise Annihilation**: Sub-threshold noise on ANY branch (`|u| < τ ∨ |v| < τ ∨ |m| < τ`)
       forces exact `0` hub output regardless of large signals/biases on the remaining branches;
    3. **Exact Suprathreshold Polarity & Monotonic Unit Response**: Inputs `±τ` produce exact bipolar parity `±1`,
       and any `u ≥ τ` (resp. `u ≤ -τ`) maps to `≥ 1` (resp. `≤ -1`). -/
theorem dyadic_deadzone_trilinear_conjunctive_sparsity
    (tau : Nat) (hTau : tau ≥ 1) :
    (∀ u : Int, dyadicDeadzoneQuant tau (-u) = -dyadicDeadzoneQuant tau u) ∧
    (∀ wOut u v m : Int,
      (u.natAbs < tau ∨ v.natAbs < tau ∨ m.natAbs < tau) →
      activationFreeDyadicHub tau wOut u v m = 0) ∧
    (∀ u : Int, u ≥ (tau : Int) → dyadicDeadzoneQuant tau u ≥ 1) ∧
    (∀ u : Int, u ≤ -(tau : Int) → dyadicDeadzoneQuant tau u ≤ -1) ∧
    (∀ bx ba bm : Bool,
      let s (b : Bool) : Int := if b then (tau : Int) else -(tau : Int)
      activationFreeDyadicHub tau 1 (s bx) (s ba) (s bm) =
        (if bx then 1 else -1) * (if ba then 1 else -1) * (if bm then 1 else -1)) := by
  have hUnitPos : dyadicDeadzoneQuant tau (tau : Int) = 1 := by
    unfold dyadicDeadzoneQuant
    change ((tau / tau : Nat) : Int) = 1
    rw [Nat.div_self (by omega)]
    rfl
  have hUnitNeg : dyadicDeadzoneQuant tau (-(tau : Int)) = -1 := by
    rw [dyadicDeadzoneQuant_odd_symmetry, hUnitPos]
  refine ⟨dyadicDeadzoneQuant_odd_symmetry tau, ?_, ?_, ?_, ?_⟩
  · intro wOut u v m hSub
    unfold activationFreeDyadicHub
    rcases hSub with hu | hv | hm
    · rw [dyadicDeadzoneQuant_deadzone_zero tau u hu]; simp
    · rw [dyadicDeadzoneQuant_deadzone_zero tau v hv]; simp
    · rw [dyadicDeadzoneQuant_deadzone_zero tau m hm]; simp
  · intro u hGe
    exact dyadicDeadzoneQuant_pos_ge_one tau u hTau hGe
  · intro u hLe
    have hNegGe : -u ≥ (tau : Int) := by omega
    have hPos := dyadicDeadzoneQuant_pos_ge_one tau (-u) hTau hNegGe
    rw [dyadicDeadzoneQuant_odd_symmetry] at hPos
    omega
  · intro bx ba bm
    cases bx <;> cases ba <;> cases bm <;>
    (dsimp only
     unfold activationFreeDyadicHub
     simp [hUnitPos, hUnitNeg])

/-- Centered two's-complement modular dyadic wrap onto `[-halfMod, halfMod)`. -/
def centeredModularWrap (halfMod : Nat) (z : Int) : Int :=
  ((z + (halfMod : Int)) % ((2 * halfMod : Nat) : Int)) - (halfMod : Int)

/-- Theorem 2.5 (Centered Modular Dyadic Ring Range Enclosure, In-Range Identity & Congruence):
    For any `halfMod ≥ 1` and `z ∈ ℤ` with modulus `M = 2 * halfMod`:
    1. **Fixed-Width Enclosure**: `-halfMod ≤ centeredModularWrap halfMod z < halfMod`;
    2. **Exact In-Range Identity**: Whenever `-halfMod ≤ z < halfMod`, `centeredModularWrap halfMod z = z`;
    3. **Exact Modular Congruence**: `(z - centeredModularWrap halfMod z) % M = 0`. -/
theorem modular_dyadic_ring_closure_and_inrange_identity
    (halfMod : Nat) (hHalf : halfMod ≥ 1) (z : Int) :
    (-(halfMod : Int) ≤ centeredModularWrap halfMod z ∧
      centeredModularWrap halfMod z < (halfMod : Int)) ∧
    (-(halfMod : Int) ≤ z ∧ z < (halfMod : Int) →
      centeredModularWrap halfMod z = z) ∧
    ((z - centeredModularWrap halfMod z) % ((2 * halfMod : Nat) : Int) = 0) := by
  unfold centeredModularWrap
  have hMne : ((2 * halfMod : Nat) : Int) ≠ 0 := by omega
  have hMpos : ((2 * halfMod : Nat) : Int) > 0 := by omega
  have hModNonneg : 0 ≤ (z + (halfMod : Int)) % ((2 * halfMod : Nat) : Int) :=
    Int.emod_nonneg _ hMne
  have hModLt : (z + (halfMod : Int)) % ((2 * halfMod : Nat) : Int) < ((2 * halfMod : Nat) : Int) :=
    Int.emod_lt_of_pos _ hMpos
  refine ⟨⟨by omega, by omega⟩, ?_, ?_⟩
  · intro ⟨hLo, hHi⟩
    have hShiftedNonneg : 0 ≤ z + (halfMod : Int) := by omega
    have hShiftedLt : z + (halfMod : Int) < ((2 * halfMod : Nat) : Int) := by omega
    have hModEq : (z + (halfMod : Int)) % ((2 * halfMod : Nat) : Int) = z + (halfMod : Int) :=
      Int.emod_eq_of_lt hShiftedNonneg hShiftedLt
    omega
  · have hDivMod := Int.mul_ediv_add_emod (z + (halfMod : Int)) ((2 * halfMod : Nat) : Int)
    have hDiff : z - (((z + (halfMod : Int)) % ((2 * halfMod : Nat) : Int)) - (halfMod : Int)) =
                 ((2 * halfMod : Nat) : Int) * ((z + (halfMod : Int)) / ((2 * halfMod : Nat) : Int)) := by
      omega
    rw [hDiff, Int.mul_emod_right]

end AtgLearning
