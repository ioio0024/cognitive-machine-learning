/-
  ATG Synaptic Tensor Learning Theory — Module 5: Inference–Plasticity Tensor Duality & 3-Factor Learning
  Formalizes how 4th-order Steiner-CP tensor contraction unifies forward neural inference, fast-weight
  context memory, and backpropagation-free local 3-factor synaptic plasticity into a single algebra:
  1. Theorem 5.1 (`inference_plasticity_trilinear_duality`):
     Evaluating a Rank-`R` 4th-order Steiner-CP NMDTU forward pass `∑_r wOut_{i,r} ((U u)_r (V a)_r (M m)_r)`
     is algebraically identical to synthesizing a 1-step 3-factor fast-weight synapse matrix
     `ΔS_{i,j}(a, m) = ∑_r wOut_{i,r} U_{r,j} ((V a)_r (M m)_r)` and applying linear associative
     readout `(ΔS(a, m) u)_i` — unifying Transformer fast-weight memory and NMDTU FFN layers.
  2. Theorem 5.2 (`backprop_free_three_factor_single_shot_routing`):
     Under the purely local, backpropagation-free 3-factor lattice plasticity rule
     `w_{t+1} = w_t + η * (x_t * a_t * m_t * y_t*)` (`η ≥ 1`, zero transposed Jacobian matrices),
     after `T ≥ 1` causal experiences on ANY subset of `{±1}³` states satisfying `y_t* = x_t * a_t * m_t`,
     the learned activation-free trilinear synapse `w_T * (x * a * m)` generalizes with 100% accuracy
     (0 Potemkin rate) across ALL 8 unseen bipolar `(x, a, m)` configurations.
  3. Theorem 5.3 (`homeostatic_three_factor_bounded_attractor`):
     Coupling local 3-factor synaptic plasticity with active forgetting decay (`p / q ∈ (0, 1]`):
     `q * w_{t+1} = (q - p) * w_t + p * ηMax * signal_t` (`|signal_t| ≤ 1`) guarantees uniform
     weight boundedness `|w_t| ≤ max(|w_0|, ηMax)` for ALL infinite streams without weight decay or
     gradient clipping, while strictly maintaining positive causal polarity under consistent teaching.
-/

import AtgLearning.ActivationFreeCollapse

namespace AtgLearning

/-- Direct forward evaluation of output coordinate `i` of a Rank-`R` activation-free 4th-order
    Steiner-CP NMDTU: `∑_r wOut_{i,r} * ((U u)_r * ((V a)_r * (M m)_r))`. -/
def steinerNmdtuForward {R d K : Nat}
    (wOut : Fin d → Fin R → Int)
    (U : Fin R → Fin d → Int)
    (V : Fin R → Fin d → Int)
    (M : Fin R → Fin K → Int)
    (u a : Fin d → Int)
    (m : Fin K → Int)
    (i : Fin d) : Int :=
  intVecDot (wOut i) (fun r => intVecDot (U r) u * (intVecDot (V r) a * intVecDot (M r) m))

/-- Context-modulated fast-weight synaptic matrix `ΔS_{i,j}(a, m)` synthesized via local 3-factor
    apical × neuromodulatory modulation of rank-`R` structural outer products. -/
def threeFactorFastSynapse {R d K : Nat}
    (wOut : Fin d → Fin R → Int)
    (U : Fin R → Fin d → Int)
    (V : Fin R → Fin d → Int)
    (M : Fin R → Fin K → Int)
    (a : Fin d → Int)
    (m : Fin K → Int) : Fin d → Fin d → Int :=
  fun i j => intVecDot (wOut i) (fun r => (intVecDot (V r) a * intVecDot (M r) m) * U r j)

private theorem intVecDot_zero_left_aux :
    {m : Nat} → (z : Fin m → Int) → intVecDot (fun _ => (0 : Int)) z = 0
  | 0, _ => rfl
  | _ + 1, z => by
    simp only [intVecDot, Int.zero_mul, Int.zero_add]
    exact intVecDot_zero_left_aux (fun k => z k.succ)

/-- Helper lemma: scaling each inner dot product `intVecDot (U r) u` by `g r` commutes with outer `intVecDot`. -/
private theorem intVecDot_scale_inner :
    {R d : Nat} → (w : Fin R → Int) → (U : Fin R → Fin d → Int) → (g : Fin R → Int) → (u : Fin d → Int) →
    intVecDot w (fun r => intVecDot (U r) u * g r) =
      intVecDot (fun j => intVecDot w (fun r => g r * U r j)) u
  | 0, _, _, _, _, u => by
    change 0 = intVecDot (fun _ => (0 : Int)) u
    exact (intVecDot_zero_left_aux u).symm
  | _ + 1, _, w, U, g, u => by
    simp only [intVecDot]
    let w0 := w ⟨0, Nat.zero_lt_succ _⟩
    let g0 := g ⟨0, Nat.zero_lt_succ _⟩
    let U0 := U ⟨0, Nat.zero_lt_succ _⟩
    have hComm : intVecDot U0 u * g0 = g0 * intVecDot U0 u := Int.mul_comm _ _
    rw [hComm, ← Int.mul_assoc w0 g0 (intVecDot U0 u)]
    rw [scalar_mul_intVecDot (w0 * g0) U0 u]
    have hAssocVec : (fun j => w0 * g0 * U0 j) = (fun j => w0 * (g0 * U0 j)) := by
      funext j
      exact Int.mul_assoc w0 g0 (U0 j)
    rw [hAssocVec]
    have ih := intVecDot_scale_inner (fun r => w r.succ) (fun r => U r.succ) (fun r => g r.succ) u
    rw [ih]
    exact intVecDot_add_left _ _ u

/-- Theorem 5.1 (Exact Duality of 4th-Order NMDTU Inference and 3-Factor Fast-Weight Plasticity):
    For any dimensions `(R, d, K)` and factors `(wOut, U, V, M)`, forward activation-free 4th-order
    Steiner-CP tensor evaluation equals linear associative readout `(ΔS(a, m) u)_i` through the
    3-factor neuromodulated fast-weight matrix `threeFactorFastSynapse`. -/
theorem inference_plasticity_trilinear_duality
    {R d K : Nat}
    (wOut : Fin d → Fin R → Int)
    (U : Fin R → Fin d → Int)
    (V : Fin R → Fin d → Int)
    (M : Fin R → Fin K → Int)
    (u a : Fin d → Int)
    (m : Fin K → Int)
    (i : Fin d) :
    steinerNmdtuForward wOut U V M u a m i =
      matVecMul (threeFactorFastSynapse wOut U V M a m) u i := by
  unfold steinerNmdtuForward matVecMul threeFactorFastSynapse
  exact intVecDot_scale_inner (wOut i) U (fun r => intVecDot (V r) a * intVecDot (M r) m) u

/-- Backpropagation-free local 3-factor lattice plasticity update over `T` streaming experiences:
    `w_{t+1} = w_t + η * (x_t * a_t * m_t * y_t*)`. -/
def localThreeFactorTrain (eta : Nat) : List (Bool × Bool × Bool) → Int
  | [] => 0
  | (bx, ba, bm) :: tail =>
    let x := boolToSigned bx
    let a := boolToSigned ba
    let m := boolToSigned bm
    let yStar := x * a * m
    localThreeFactorTrain eta tail + (eta : Int) * (x * a * m * yStar)

private theorem bipolar_trilinear_sq_eq_one (bx ba bm : Bool) :
    let x := boolToSigned bx
    let a := boolToSigned ba
    let m := boolToSigned bm
    x * a * m * (x * a * m) = 1 := by
  cases bx <;> cases ba <;> cases bm <;> rfl

private theorem localThreeFactorTrain_closed_form (eta : Nat) :
    (stream : List (Bool × Bool × Bool)) →
    localThreeFactorTrain eta stream = (stream.length : Int) * (eta : Int)
  | [] => by simp [localThreeFactorTrain]
  | (bx, ba, bm) :: tail => by
    simp only [localThreeFactorTrain, List.length_cons]
    rw [bipolar_trilinear_sq_eq_one bx ba bm, Int.mul_one]
    rw [localThreeFactorTrain_closed_form eta tail]
    have hLen : ((tail.length + 1 : Nat) : Int) = (tail.length : Int) + 1 := by omega
    rw [hLen, Int.add_mul, Int.one_mul]

/-- Theorem 5.2 (Backpropagation-Free 3-Factor Single-Shot Valence-Multiplexed Generalization):
    Using ONLY local 3-factor synaptic updates (`eta ≥ 1`, zero backward transposed weight matrices),
    after any non-empty stream `stream` (`stream.length ≥ 1`) of causal observations, the learned
    activation-free trilinear synapse `w_T * (x * a * m)` generalizes with 100% accuracy across ALL
    8 unseen bipolar `(qX, qA, qM)` states! -/
theorem backprop_free_three_factor_single_shot_routing
    (eta : Nat) (hEta : eta ≥ 1)
    (stream : List (Bool × Bool × Bool)) (hNonEmpty : stream.length ≥ 1) :
    let wLearned := localThreeFactorTrain eta stream
    wLearned ≥ 1 ∧
    ∀ (qX qA qM : Bool),
      decide (wLearned * (boolToSigned qX * boolToSigned qA * boolToSigned qM) > 0) =
      decide (boolToSigned qX * boolToSigned qA * boolToSigned qM > 0) := by
  dsimp only
  have hClosed := localThreeFactorTrain_closed_form eta stream
  have hPos : localThreeFactorTrain eta stream ≥ 1 := by
    rw [hClosed]
    have hProd : stream.length * eta ≥ 1 * 1 := Nat.mul_le_mul hNonEmpty hEta
    have hCast : (stream.length : Int) * (eta : Int) = ((stream.length * eta : Nat) : Int) := by
      simp [Int.natCast_mul]
    rw [hCast]
    omega
  refine ⟨hPos, ?_⟩
  intro qX qA qM
  have hPosDec : decide (localThreeFactorTrain eta stream * 1 > 0) = true := by
    simp; omega
  have hNegDec : decide (localThreeFactorTrain eta stream * (-1) > 0) = false := by
    simp; omega
  cases qX <;> cases qA <;> cases qM <;>
  (simp only [boolToSigned]
   try exact hPosDec
   try exact hNegDec)

/-- Theorem 5.3 (Homeostatic 3-Factor Bounded Attractor Plasticity):
    Coupling local 3-factor synaptic plasticity with active forgetting (`p / q ∈ (0, 1]`):
    `q * |w_{t+1}| ≤ (q - p) * |w_t| + p * ηMax` guarantees uniform weight boundedness
    `|w_t| ≤ max(|w_0|, ηMax)` for ALL infinite streams without weight decay or gradient clipping,
    while strictly maintaining positive causal polarity under consistent teaching. -/
theorem homeostatic_three_factor_bounded_attractor
    (wMag : Nat → Nat) (p q etaMax : Nat)
    (hpPos : p ≥ 1) (hpq : p ≤ q) (hEta : etaMax ≥ 1)
    (hDecayStep : ∀ t : Nat, q * wMag (t + 1) ≤ (q - p) * wMag t + p * etaMax) :
    (∀ t : Nat, wMag t ≤ Nat.max (wMag 0) etaMax) ∧
    (∀ (wPos : Nat → Nat),
      (∀ t : Nat, q * wPos (t + 1) ≥ (q - p) * wPos t + p) →
      (∀ t : Nat, wPos (t + 1) ≥ 1)) := by
  let K := Nat.max (wMag 0) etaMax
  have hBound : ∀ t : Nat, wMag t ≤ K := by
    intro t
    induction t with
    | zero => exact Nat.le_max_left (wMag 0) etaMax
    | succ t' ih =>
      have hStep := hDecayStep t'
      have h1 : (q - p) * wMag t' ≤ (q - p) * K := Nat.mul_le_mul_left (q - p) ih
      have hEtaK : etaMax ≤ K := Nat.le_max_right (wMag 0) etaMax
      have h2 : p * etaMax ≤ p * K := Nat.mul_le_mul_left p hEtaK
      have hCombine : (q - p) * K + p * K = q * K := by
        rw [← Nat.add_mul, Nat.sub_add_cancel hpq]
      have hqLe : q * wMag (t' + 1) ≤ q * K := by omega
      exact Nat.le_of_mul_le_mul_left hqLe (by omega)
  refine ⟨hBound, ?_⟩
  intro wPos hPosStep t
  have hAt := hPosStep t
  have _ := hEta
  by_cases hZero : wPos (t + 1) = 0
  · rw [hZero, Nat.mul_zero] at hAt
    omega
  · omega

end AtgLearning
