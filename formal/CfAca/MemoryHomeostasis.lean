/-
  CF-ACA Formal Verification — Module 4: Active Forgetting Homeostasis & Metacognitive Abstention
  Formalizes `docs/04_cognitive_ml_theory_proposal.md` Sections 3.3 & 3.4:
  1. Proves unbounded verbatim KV-cache (`α = 0`) diverges past any finite capacity bound `C`
     as context length `t → ∞`.
  2. Proves CF-ACA Active-Forgetting Memory (`0 < α = p/q ≤ 1`) keeps synaptic/episodic memory
     load strictly upper-bounded by `max(M₀, (q/p)·B)` for ALL `t ∈ ℕ` (context-length invariant).
  3. Proves the Metacognitive Epistemic Abstention Gate guarantees zero ungrounded output
     when either variational free energy fails to converge or memory uncertainty exceeds threshold.
-/

namespace CfAca

/-- Standard verbatim KV-cache load grows additively by `delta` at every token step `t`. -/
def kvCacheLoad (m₀ delta : Nat) : Nat → Nat
  | 0 => m₀
  | t + 1 => kvCacheLoad m₀ delta t + delta

/-- Closed-form characterization of `kvCacheLoad`. -/
theorem kvCacheLoad_eq (m₀ delta t : Nat) :
    kvCacheLoad m₀ delta t = m₀ + delta * t := by
  induction t with
  | zero => simp [kvCacheLoad]
  | succ k ih =>
    simp [kvCacheLoad, ih, Nat.mul_succ]
    omega

/-- Theorem 4.1 (Unbounded KV-Cache Divergence):
    For any positive per-step token growth `delta ≥ 1` and any finite capacity threshold `C`,
    verbatim KV-cache accumulation strictly exceeds `C` in finite time. -/
theorem kv_cache_diverges (m₀ delta : Nat) (hPos : delta ≥ 1) (C : Nat) :
    ∃ t : Nat, kvCacheLoad m₀ delta t > C := by
  refine ⟨C + 1, ?_⟩
  rw [kvCacheLoad_eq]
  have hMul : delta * (C + 1) ≥ 1 * (C + 1) := Nat.mul_le_mul_right (C + 1) hPos
  omega

/-- Theorem 4.2 (CF-ACA Active-Forgetting Homeostatic Boundedness):
    Suppose memory trace load `M : ℕ → ℕ` evolves with rational active forgetting rate
    `α = p / q` (`0 < p ≤ q`) and bounded surprise-gated write `B`:
      `q * M (t + 1) ≤ (q - p) * M t + q * B`   (i.e. `M_{t+1} ≤ (1 - p/q) M_t + B`).
    Then for ALL time steps `t ∈ ℕ` (arbitrarily long conversations/documents `t → ∞`),
    `p * M t ≤ max (p * M 0) (q * B)` (i.e. `M_t ≤ max(M_0, B / α)`). -/
theorem active_forgetting_homeostatic_bound
    (M : Nat → Nat) (p q B : Nat)
    (hpPos : p ≥ 1) (hpq : p ≤ q)
    (hStep : ∀ t : Nat, q * M (t + 1) ≤ (q - p) * M t + q * B) :
    ∀ t : Nat, p * M t ≤ Nat.max (p * M 0) (q * B) := by
  intro t
  induction t with
  | zero =>
    exact Nat.le_max_left (p * M 0) (q * B)
  | succ k ih =>
    let U := Nat.max (p * M 0) (q * B)
    have hU_qb : q * B ≤ U := Nat.le_max_right (p * M 0) (q * B)
    have hRec : q * M (k + 1) ≤ (q - p) * M k + q * B := hStep k
    -- Multiply both sides of recurrence by `p`:
    -- p * (q * M (k + 1)) ≤ p * ((q - p) * M k + q * B)
    have hScaled : p * (q * M (k + 1)) ≤ p * ((q - p) * M k + q * B) :=
      Nat.mul_le_mul_left p hRec
    -- Bound `(q - p) * (p * M k) ≤ (q - p) * U` from the induction hypothesis `p * M k ≤ U`
    have hTerm1 : (q - p) * (p * M k) ≤ (q - p) * U :=
      Nat.mul_le_mul_left (q - p) ih
    have hTerm2 : p * (q * B) ≤ p * U :=
      Nat.mul_le_mul_left p hU_qb
    -- Algebraic rearrangement: `p * ((q - p) * M k + q * B) = (q - p) * (p * M k) + p * (q * B)`
    have hExpand :
        p * ((q - p) * M k + q * B) = (q - p) * (p * M k) + p * (q * B) := by
      rw [Nat.mul_add]
      have hComm : p * ((q - p) * M k) = (q - p) * (p * M k) := by
        rw [← Nat.mul_assoc, Nat.mul_comm p (q - p), Nat.mul_assoc]
      rw [hComm]
    -- Combine bounds: `(q - p) * U + p * U = q * U`
    have hCombine : (q - p) * U + p * U = q * U := by
      rw [← Nat.add_mul]
      have hSubAdd : q - p + p = q := Nat.sub_add_cancel hpq
      rw [hSubAdd]
    have hTotal : q * (p * M (k + 1)) ≤ q * U := by
      have hSwap : q * (p * M (k + 1)) = p * (q * M (k + 1)) := by
        rw [← Nat.mul_assoc, Nat.mul_comm q p, Nat.mul_assoc]
      rw [hSwap]
      calc
        p * (q * M (k + 1)) ≤ p * ((q - p) * M k + q * B) := hScaled
        _ = (q - p) * (p * M k) + p * (q * B) := hExpand
        _ ≤ (q - p) * U + p * U := Nat.add_le_add hTerm1 hTerm2
        _ = q * U := hCombine
    have hqPos : q > 0 := Nat.lt_of_lt_of_le (Nat.succ_pos 0) (Nat.le_trans hpPos hpq)
    exact Nat.le_of_mul_le_mul_left hTotal hqPos

/-- Metacognitive output states (`docs/04_cognitive_ml_theory_proposal.md`, Sec 3.4). -/
inductive CognitiveDecision (α : Type u) where
  | emitAnswer (val : α)
  | retrieveExternalSource
  | abstainConceptUnlearned
  deriving DecidableEq, Repr

/-- Metacognitive rlPFC gate evaluating converged variational free energy `fStar`
    and posterior memory uncertainty `uVar`. -/
def metacognitiveGate {α : Type u}
    (fStar tauF uVar tauU : Nat) (candidate : α) : CognitiveDecision α :=
  if fStar ≤ tauF then
    if uVar ≤ tauU then
      .emitAnswer candidate
    else
      .retrieveExternalSource
  else
    .abstainConceptUnlearned

/-- Theorem 4.3 (Metacognitive Hallucination & Confabulation Shield):
    1. Every emitted answer is certified to have both converged free energy (`fStar ≤ tauF`)
       and bounded memory uncertainty (`uVar ≤ tauU`).
    2. Unconverged concept representations (`fStar > tauF`) strictly trigger conceptual
       abstention rather than Potemkin confabulation.
    3. Converged concepts with forgotten verbatim details (`fStar ≤ tauF ∧ uVar > tauU`)
       strictly trigger external document re-inspection rather than hallucinated details. -/
theorem metacognitive_gate_soundness {α : Type u}
    (fStar tauF uVar tauU : Nat) (candidate out : α) :
    (metacognitiveGate fStar tauF uVar tauU candidate = .emitAnswer out →
      fStar ≤ tauF ∧ uVar ≤ tauU ∧ out = candidate) ∧
    (fStar > tauF →
      metacognitiveGate fStar tauF uVar tauU candidate = .abstainConceptUnlearned) ∧
    (fStar ≤ tauF ∧ uVar > tauU →
      metacognitiveGate fStar tauF uVar tauU candidate = .retrieveExternalSource) := by
  refine ⟨?_, ?_, ?_⟩
  · unfold metacognitiveGate
    by_cases hF : fStar ≤ tauF
    · by_cases hU : uVar ≤ tauU
      · simp [hF, hU]
        intro hEq
        exact hEq.symm
      · simp [hF, hU]
    · simp [hF]
  · intro hGt
    unfold metacognitiveGate
    have hNotLe : ¬ (fStar ≤ tauF) := by omega
    simp [hNotLe]
  · intro ⟨hLe, hUGt⟩
    unfold metacognitiveGate
    have hNotULe : ¬ (uVar ≤ tauU) := by omega
    simp [hLe, hNotULe]

end CfAca
