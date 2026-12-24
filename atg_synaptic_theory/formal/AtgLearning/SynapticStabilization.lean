/-
  ATG Synaptic Tensor Learning Theory — Module 2: Biological Synaptic & Lattice Stabilization
  Formalizes why activation-free multilinear iterations diverge in vacuum, and how three biological
  synaptic / arithmetic mechanisms replace traditional squashing activations (`tanh`, `ReLU`, `Softmax`):
  1. Theorem 2.1 (`unbounded_trilinear_self_iteration_diverges`):
     Pure unregularized cubic self-contraction `r_{t+1} = r_t^3` starting from `r_0 ≥ 2` satisfies
     `r_t ≥ 2 + 3 * t` and diverges past every finite bound `C` (proving homeostatic damping is essential).
  2. Theorem 2.2 (`dendritic_shunting_inhibition_replaces_tanh`):
     Divisive GABAergic shunting normalization `S_M(z) = (M * z) / (M + |z|)` strictly bounds
     arbitrary-degree multilinear outputs within `(-M, M)` (`|M * z| < M * (M + |z|)`), preserves
     exact zero and sign, and requires zero transcendental functions.
  3. Theorem 2.3 (`synaptic_precision_leak_lyapunov_bound`):
     Under variational predictive-coding leak `q * e_{t+1} ≤ (q - p) * e_t + B` (`0 < p ≤ q`, bounded
     shunted dendritic drive `B`), prediction error `e_t` (and free energy `F ∝ e_t^2`) remains
     uniformly bounded by `max(e_0, ⌈B/p⌉)` across all `t ∈ ℕ` without `tanh`.
  4. Theorem 2.4 (`dyadic_deadzone_trilinear_conjunctive_sparsity`):
     Symmetric dyadic dead-zone quantization `Q_τ` (`|u| < τ ↦ 0`) coupled with trilinear contraction
     implements exact 3-way NMDA-like conjunctive sparsity: sub-threshold noise on ANY single pathway
     (`basal`, `apical`, or `modulator`) forces exact `0` output without `ReLU`, while suprathreshold
     bipolar signals preserve exact trilinear sign.
  5. Theorem 2.5 (`modular_dyadic_ring_eliminates_overflow`):
     Centered modular dyadic wrap (`cong_bits` in `2^{-b} ℤ / 2^q ℤ`) encloses arbitrary-depth
     activation-free multilinear cascades strictly inside `[-halfMod, halfMod)`.
-/

namespace AtgLearning

/-- Pure unregularized trilinear self-iteration `r_{t+1} = r_t^3`. -/
def trilinearSelfIter (r0 : Nat) : Nat → Nat
  | 0 => r0
  | t + 1 =>
    let rt := trilinearSelfIter r0 t
    rt * rt * rt

/-- Theorem 2.1 (Necessity of Synaptic Homeostasis — Unregularized Multilinear Divergence):
    Without synaptic leak or shunting normalization, pure trilinear self-iteration `r_{t+1} = r_t^3`
    from any `r_0 ≥ 2` grows unboundedly (`r_t ≥ 2 + 3 * t`) and exceeds every finite ceiling `C`. -/
theorem unbounded_trilinear_self_iteration_diverges
    (r0 : Nat) (hr0 : r0 ≥ 2) :
    (∀ t : Nat, trilinearSelfIter r0 t ≥ 2 + 3 * t) ∧
    (∀ C : Nat, ∃ t : Nat, trilinearSelfIter r0 t > C) := by
  have hLinearFloor : ∀ t : Nat, trilinearSelfIter r0 t ≥ 2 + 3 * t := by
    intro t
    induction t with
    | zero =>
      simp [trilinearSelfIter]
      exact hr0
    | succ k ih =>
      simp only [trilinearSelfIter]
      have hkGe2 : trilinearSelfIter r0 k ≥ 2 := by omega
      have hSqGe4 : trilinearSelfIter r0 k * trilinearSelfIter r0 k ≥ 4 :=
        Nat.mul_le_mul hkGe2 hkGe2
      have hCubeGe4x : trilinearSelfIter r0 k * trilinearSelfIter r0 k * trilinearSelfIter r0 k ≥
                       4 * trilinearSelfIter r0 k :=
        Nat.mul_le_mul_right (trilinearSelfIter r0 k) hSqGe4
      omega
  refine ⟨hLinearFloor, ?_⟩
  intro C
  refine ⟨C + 1, ?_⟩
  have hAt := hLinearFloor (C + 1)
  omega

/-- Integer-scaled divisive dendritic shunting numerator `M * z` and positive denominator `M + |z|`. -/
def shuntingNumerator (cap : Nat) (z : Int) : Int :=
  (cap : Int) * z

def shuntingDenominator (cap : Nat) (z : Int) : Nat :=
  cap + z.natAbs

/-- Theorem 2.2 (Divisive Dendritic Shunting Replaces Transcendental `tanh` Squashing):
    For any capacity `M ≥ 1` and arbitrary multilinear polynomial output `z ∈ ℤ`:
    1. Exact zero preservation: `shuntingNumerator M 0 = 0`;
    2. Strict rational saturation: `|(M * z)| < M * (M + |z|)`, so `(M * z) / (M + |z|) ∈ (-M, M)`;
    3. Exact polarity conservation: `z > 0 ⟹ M * z > 0` and `z < 0 ⟹ M * z < 0`. -/
theorem dendritic_shunting_inhibition_replaces_tanh
    (M : Nat) (hM : M ≥ 1) (z : Int) :
    shuntingNumerator M 0 = 0 ∧
    (shuntingNumerator M z).natAbs < M * shuntingDenominator M z ∧
    (z > 0 → shuntingNumerator M z > 0) ∧
    (z < 0 → shuntingNumerator M z < 0) := by
  unfold shuntingNumerator shuntingDenominator
  have hAbsMul : ((M : Int) * z).natAbs = M * z.natAbs := by
    rw [Int.natAbs_mul]
    simp
  have hStrict : M * z.natAbs < M * (M + z.natAbs) := by
    have hLt : z.natAbs < M + z.natAbs := by omega
    exact Nat.mul_lt_mul_of_pos_left hLt (by omega)
  have hMPos : (M : Int) > 0 := by omega
  refine ⟨by simp, ?_, ?_, ?_⟩
  · rw [hAbsMul]
    exact hStrict
  · intro hzPos
    exact Int.mul_pos hMPos hzPos
  · intro hzNeg
    exact Int.mul_neg_of_pos_of_neg hMPos hzNeg

/-- Theorem 2.3 (Variational Synaptic Precision Leak Lyapunov Contraction without `tanh`):
    Let `e : ℕ → ℕ` denote scaled prediction-error magnitude (`|r_t - b̂|`) evolving under rational
    precision leak `p / q ∈ (0, 1]` (`1 ≤ p ≤ q`) and shunted multilinear drive `B`:
      `q * e (t + 1) ≤ (q - p) * e t + B`.
    Then for any equilibrium ceiling `K` satisfying `B ≤ p * K` and `e 0 ≤ K`, we have
    `e t ≤ K` uniformly for ALL `t ∈ ℕ` (preventing cortical state explosion without `tanh`). -/
theorem synaptic_precision_leak_lyapunov_bound
    (e : Nat → Nat) (p q B K : Nat)
    (hpPos : p ≥ 1) (hpq : p ≤ q)
    (hStep : ∀ t : Nat, q * e (t + 1) ≤ (q - p) * e t + B)
    (hInit : e 0 ≤ K)
    (hCeil : B ≤ p * K) :
    ∀ t : Nat, e t ≤ K := by
  intro t
  induction t with
  | zero => exact hInit
  | succ t' ih =>
    have h1 := hStep t'
    have h2 : (q - p) * e t' ≤ (q - p) * K := Nat.mul_le_mul_left (q - p) ih
    have hSplit : (q - p) * K + p * K = q * K := by
      rw [← Nat.add_mul]
      have hSubAdd : q - p + p = q := Nat.sub_add_cancel hpq
      rw [hSubAdd]
    have hqBound : q * e (t' + 1) ≤ q * K := by omega
    have hqPos : q > 0 := by omega
    exact Nat.le_of_mul_le_mul_left hqBound hqPos

/-- Symmetric dyadic dead-zone quantizer with integer half-step threshold `τ ≥ 1`:
    annihilates sub-threshold fluctuations `|u| < τ` to `0`, and quantizes suprathreshold signals
    by integer division `(u / τ)` preserving sign. -/
def dyadicDeadzoneQuant (tau : Nat) (u : Int) : Int :=
  if u.natAbs < tau then 0 else u / (tau : Int)

/-- Activation-free trilinear Steiner-hub channel with dyadic dead-zone quantization. -/
def activationFreeDyadicHub (tau : Nat) (wOut uBasal vApical mMod : Int) : Int :=
  let qb := dyadicDeadzoneQuant tau uBasal
  let qa := dyadicDeadzoneQuant tau vApical
  let qm := dyadicDeadzoneQuant tau mMod
  wOut * (qb * qa * qm)

private theorem dyadicDeadzoneQuant_pos_unit (tau : Nat) (hTau : tau ≥ 1) :
    dyadicDeadzoneQuant tau (tau : Int) = 1 := by
  unfold dyadicDeadzoneQuant
  have hNotLt : ¬ ((tau : Int).natAbs < tau) := by simp
  simp only [hNotLt, ↓reduceIte]
  exact Int.ediv_self (by omega)

private theorem dyadicDeadzoneQuant_neg_unit (tau : Nat) (hTau : tau ≥ 1) :
    dyadicDeadzoneQuant tau (-(tau : Int)) = -1 := by
  unfold dyadicDeadzoneQuant
  have hNotLt : ¬ ((-(tau : Int)).natAbs < tau) := by simp
  simp only [hNotLt, ↓reduceIte]
  rw [Int.neg_ediv_of_dvd (Int.dvd_refl (tau : Int)), Int.ediv_self (by omega)]

/-- Theorem 2.4 (Dyadic Dead-Zone + Trilinear Absorption Replaces `ReLU` with 3-Way Conjunctive Sparsity):
    For any threshold `τ ≥ 1`:
    1. **3-Way Sub-Threshold Noise Annihilation**: If ANY of `|uBasal| < τ`, `|vApical| < τ`, or
       `|mMod| < τ` holds, `activationFreeDyadicHub` outputs exact `0` (zero leakage even under
       arbitrarily large biases on the other two branches — strictly stronger than 1-way `ReLU`).
    2. **Exact Suprathreshold Polarity Routing**: When inputs attain lattice unit amplitude `±τ`
       with `wOut = 1`, the activation-free hub outputs exact bipolar parity `(±1)`. -/
theorem dyadic_deadzone_trilinear_conjunctive_sparsity
    (tau : Nat) (hTau : tau ≥ 1) :
    (∀ wOut u v m : Int,
      (u.natAbs < tau ∨ v.natAbs < tau ∨ m.natAbs < tau) →
      activationFreeDyadicHub tau wOut u v m = 0) ∧
    (∀ bx ba bm : Bool,
      let s (b : Bool) : Int := if b then (tau : Int) else -(tau : Int)
      activationFreeDyadicHub tau 1 (s bx) (s ba) (s bm) =
        (if bx then 1 else -1) * (if ba then 1 else -1) * (if bm then 1 else -1)) := by
  constructor
  · intro wOut u v m hSub
    unfold activationFreeDyadicHub dyadicDeadzoneQuant
    rcases hSub with hu | hv | hm
    · simp [hu]
    · simp [hv]
    · simp [hm]
  · intro bx ba bm
    have hPos := dyadicDeadzoneQuant_pos_unit tau hTau
    have hNeg := dyadicDeadzoneQuant_neg_unit tau hTau
    cases bx <;> cases ba <;> cases bm <;>
    (dsimp only
     unfold activationFreeDyadicHub
     simp [hPos, hNeg])

/-- Centered modular dyadic congruence wrap (`cong_bits` in `2^{-b} ℤ / (2 * halfMod) ℤ`),
    mapping any unbounded integer `z` into `[-halfMod, halfMod - 1]`. -/
def centeredModularWrap (halfMod : Nat) (z : Int) : Int :=
  ((z + (halfMod : Int)) % ((2 * halfMod : Nat) : Int)) - (halfMod : Int)

/-- Theorem 2.5 (Finite Modular Dyadic Ring Closure Eliminates Activation Overflow at Arbitrary Depth):
    For any half-modulus `halfMod ≥ 1` and ANY arbitrarily large multilinear tensor output `z ∈ ℤ`,
    `centeredModularWrap halfMod z` lies strictly inside `[-halfMod, halfMod)` — guaranteeing zero
    numerical overflow across arbitrarily deep activation-free tensor networks. -/
theorem modular_dyadic_ring_eliminates_overflow
    (halfMod : Nat) (hHalf : halfMod ≥ 1) (z : Int) :
    -(halfMod : Int) ≤ centeredModularWrap halfMod z ∧
    centeredModularWrap halfMod z < (halfMod : Int) := by
  unfold centeredModularWrap
  have hMne : ((2 * halfMod : Nat) : Int) ≠ 0 := by omega
  have hMpos : ((2 * halfMod : Nat) : Int) > 0 := by omega
  have hModNonneg : 0 ≤ (z + (halfMod : Int)) % ((2 * halfMod : Nat) : Int) :=
    Int.emod_nonneg _ hMne
  have hModLt : (z + (halfMod : Int)) % ((2 * halfMod : Nat) : Int) < ((2 * halfMod : Nat) : Int) :=
    Int.emod_lt_of_pos _ hMpos
  omega

end AtgLearning
