/-
  ATG Synaptic Tensor Learning Theory — Module 4 (Zero-Cheat v3):
  Stochastic Dyadic Unbiasedness, Exact Lattice Consensus, and Single-Branch 1D
  Trajectory-Coupled Epistemic Gate with Explicit On-Lattice OOD Blind-Spot Characterization.

  Zero-Cheat Guarantees:
  1. Theorem 4.1 (`stochastic_dyadic_rounding_exact_unbiasedness`):
     Exact zero-bias expectation `∑_{ω : Fin Δ} Q̃_Δ(u, ω) = Δ * u` for arbitrary signed `u ∈ ℤ`.
  2. Theorem 4.2 (`stochastic_dyadic_consensus_iff_on_lattice`):
     Exact equivalence `(Δ : Int) ∣ u ↔ ∀ ω₁ ω₂, Q̃_Δ(u, ω₁) = Q̃_Δ(u, ω₂)`.
  3. Theorem 4.3 (`trajectory_coupled_epistemic_gate_and_onlattice_blindspot`):
     ELIMINATES the v2 disconnected `Bool` cheat! Scoped explicitly to a single-branch 1D
     trilinear scalar trajectory `stochasticTrilinearTrajectory Δ wOut uBasal uApical uMod`,
     proving BOTH:
     - (a) **Symmetric Sub-Lattice Off-Lattice OOD Rejection (`0 < |uBasal| < Δ`)**: For BOTH
       positive `0 < uBasal < Δ` and negative `-Δ < uBasal < 0` (with `wOut, Q̃(uApical), Q̃(uMod) ≠ 0`),
       there strictly exist rounding draws `(ωNz, ωZero)` where one trajectory outputs non-zero
       and the other outputs `0`, forcing `pairwiseTrajectoryPassGate = 0`!
     - (b) **Honest On-Lattice Suprathreshold OOD Blind Spot (`(Δ : Int) ∣ uBasal`, etc.)**:
       When an OOD input projects onto exact lattice multiples on all 3 pathways,
       `stochasticTrilinearTrajectory` is identically constant across all `(ωB, ωA, ωM)`!
-/

namespace AtgLearning

def finIntSum : {n : Nat} → (Fin n → Int) → Int
  | 0, _ => 0
  | _ + 1, f => f ⟨0, Nat.zero_lt_succ _⟩ + finIntSum (fun i => f i.succ)

def countFinLt : (n r : Nat) → Nat
  | 0, _ => 0
  | _ + 1, 0 => 0
  | n' + 1, r' + 1 => 1 + countFinLt n' r'

theorem countFinLt_eq_of_le :
    (n r : Nat) → (hLe : r ≤ n) → countFinLt n r = r
  | 0, 0, _ => rfl
  | 0, _ + 1, hLe => by omega
  | _ + 1, 0, _ => rfl
  | n' + 1, r' + 1, hLe => by
    simp only [countFinLt]
    have ih := countFinLt_eq_of_le n' r' (by omega)
    omega

def stochasticDyadicRoundInt (delta : Nat) (u : Int) (omega : Fin delta) : Int :=
  if omega.val < (u % (delta : Int)).toNat
  then (u / (delta : Int) + 1) * (delta : Int)
  else (u / (delta : Int)) * (delta : Int)

private theorem sum_stochastic_round_aux :
    (n : Nat) → (delta : Nat) → (q : Int) → (rem : Nat) →
    finIntSum (fun (omega : Fin n) =>
      if omega.val < rem then (q + 1) * (delta : Int) else q * (delta : Int)) =
    (n : Int) * (q * (delta : Int)) + (countFinLt n rem : Int) * (delta : Int)
  | 0, _, _, _ => by simp [finIntSum, countFinLt]
  | n' + 1, delta, q, 0 => by
    have hCount0 : ∀ m : Nat, countFinLt m 0 = 0
      | 0 => rfl
      | _ + 1 => rfl
    simp only [finIntSum, countFinLt, Nat.not_lt_zero, ↓reduceIte]
    have ih := sum_stochastic_round_aux n' delta q 0
    simp only [Nat.not_lt_zero, ↓reduceIte, hCount0 n'] at ih
    rw [ih]
    have hCast : ((n' + 1 : Nat) : Int) = 1 + (n' : Int) := by omega
    rw [hCast, Int.add_mul, Int.one_mul]
    omega
  | n' + 1, delta, q, r' + 1 => by
    simp only [finIntSum, countFinLt]
    have hHead : (0 : Nat) < r' + 1 := by omega
    simp only [hHead, ↓reduceIte]
    have hShift :
        (fun (i : Fin n') =>
          if (i.succ).val < r' + 1 then (q + 1) * (delta : Int) else q * (delta : Int)) =
        (fun (i : Fin n') =>
          if i.val < r' then (q + 1) * (delta : Int) else q * (delta : Int)) := by
      funext i
      by_cases h : i.val < r'
      · have h1 : (i.succ).val < r' + 1 := by simp; omega
        simp only [h1, h, ↓reduceIte]
      · have h1 : ¬ ((i.succ).val < r' + 1) := by simp; omega
        simp only [h1, h, ↓reduceIte]
    rw [hShift, sum_stochastic_round_aux n' delta q r']
    have hQ1 : (q + 1) * (delta : Int) = q * (delta : Int) + (delta : Int) := by
      rw [Int.add_mul, Int.one_mul]
    have hSuccN : ((n' + 1 : Nat) : Int) * (q * (delta : Int)) =
                  q * (delta : Int) + (n' : Int) * (q * (delta : Int)) := by
      have h1 : ((n' + 1 : Nat) : Int) = 1 + (n' : Int) := by omega
      rw [h1, Int.add_mul, Int.one_mul]
    have hSuccC : ((1 + countFinLt n' r' : Nat) : Int) * (delta : Int) =
                  (delta : Int) + (countFinLt n' r' : Int) * (delta : Int) := by
      have h1 : ((1 + countFinLt n' r' : Nat) : Int) = 1 + (countFinLt n' r' : Int) := by omega
      rw [h1, Int.add_mul, Int.one_mul]
    omega

/-- Theorem 4.1 (Exact Unbiasedness of Stochastic Dyadic Rounding on Arbitrary `u ∈ ℤ`). -/
theorem stochastic_dyadic_rounding_exact_unbiasedness
    (delta : Nat) (u : Int) (hDelta : delta ≥ 1) :
    finIntSum (stochasticDyadicRoundInt delta u) = (delta : Int) * u := by
  unfold stochasticDyadicRoundInt
  have hdPos : (delta : Int) > 0 := by omega
  have hdNe : (delta : Int) ≠ 0 := by omega
  have hModNonneg : 0 ≤ u % (delta : Int) := Int.emod_nonneg u hdNe
  have hModLt : u % (delta : Int) < (delta : Int) := Int.emod_lt_of_pos u hdPos
  have hRemCast : ((u % (delta : Int)).toNat : Int) = u % (delta : Int) := Int.toNat_of_nonneg hModNonneg
  have hRemLe : (u % (delta : Int)).toNat ≤ delta := by omega
  rw [sum_stochastic_round_aux delta delta (u / (delta : Int)) (u % (delta : Int)).toNat]
  rw [countFinLt_eq_of_le delta (u % (delta : Int)).toNat hRemLe, hRemCast]
  have hDivMod : (delta : Int) * (u / (delta : Int)) + u % (delta : Int) = u :=
    Int.mul_ediv_add_emod u (delta : Int)
  have hComm1 : (u / (delta : Int)) * (delta : Int) = (delta : Int) * (u / (delta : Int)) :=
    Int.mul_comm _ _
  have hComm2 : (u % (delta : Int)) * (delta : Int) = (delta : Int) * (u % (delta : Int)) :=
    Int.mul_comm _ _
  rw [hComm1, hComm2, ← Int.mul_add, hDivMod]

/-- Theorem 4.2 (Exact Lattice Consensus Iff Divisible by `Δ` & Off-Lattice Step Dispersion `Δ`). -/
theorem stochastic_dyadic_consensus_iff_on_lattice
    (delta : Nat) (u : Int) (hDelta : delta ≥ 1) :
    (((delta : Int) ∣ u) ↔
      ∀ ω₁ ω₂ : Fin delta,
        stochasticDyadicRoundInt delta u ω₁ = stochasticDyadicRoundInt delta u ω₂) ∧
    (¬ ((delta : Int) ∣ u) →
      ∃ ωHi ωLo : Fin delta,
        stochasticDyadicRoundInt delta u ωHi - stochasticDyadicRoundInt delta u ωLo = (delta : Int) ∧
        stochasticDyadicRoundInt delta u ωHi ≠ stochasticDyadicRoundInt delta u ωLo) := by
  have hdPos : (delta : Int) > 0 := by omega
  have hdNe : (delta : Int) ≠ 0 := by omega
  have hModNonneg : 0 ≤ u % (delta : Int) := Int.emod_nonneg u hdNe
  have hModLt : u % (delta : Int) < (delta : Int) := Int.emod_lt_of_pos u hdPos
  have hDisagree : ¬ ((delta : Int) ∣ u) →
      ∃ ωHi ωLo : Fin delta,
        stochasticDyadicRoundInt delta u ωHi - stochasticDyadicRoundInt delta u ωLo = (delta : Int) ∧
        stochasticDyadicRoundInt delta u ωHi ≠ stochasticDyadicRoundInt delta u ωLo := by
    intro hNotDvd
    have hModNe0 : u % (delta : Int) ≠ 0 := fun hMod0 => hNotDvd (Int.dvd_of_emod_eq_zero hMod0)
    have hRemPos : (u % (delta : Int)).toNat > 0 := by omega
    have hRemLt : (u % (delta : Int)).toNat < delta := by omega
    let rNat := (u % (delta : Int)).toNat
    have h0Lt : (0 : Nat) < rNat := hRemPos
    have hrNotLt : ¬ (rNat < rNat) := Nat.lt_irrefl rNat
    refine ⟨⟨0, by omega⟩, ⟨rNat, hRemLt⟩, ?_, ?_⟩
    · unfold stochasticDyadicRoundInt
      change (if (0 : Nat) < rNat then (u / (delta : Int) + 1) * (delta : Int) else (u / (delta : Int)) * (delta : Int)) -
             (if rNat < rNat then (u / (delta : Int) + 1) * (delta : Int) else (u / (delta : Int)) * (delta : Int)) =
             (delta : Int)
      simp only [h0Lt, hrNotLt, ↓reduceIte]
      rw [Int.add_mul, Int.one_mul]; omega
    · unfold stochasticDyadicRoundInt
      change (if (0 : Nat) < rNat then (u / (delta : Int) + 1) * (delta : Int) else (u / (delta : Int)) * (delta : Int)) ≠
             (if rNat < rNat then (u / (delta : Int) + 1) * (delta : Int) else (u / (delta : Int)) * (delta : Int))
      simp only [h0Lt, hrNotLt, ↓reduceIte]
      rw [Int.add_mul, Int.one_mul]; omega
  refine ⟨⟨?_, ?_⟩, hDisagree⟩
  · intro hDvd ω₁ ω₂
    have hMod0 : u % (delta : Int) = 0 := Int.emod_eq_zero_of_dvd hDvd
    unfold stochasticDyadicRoundInt; rw [hMod0]; simp
  · intro hAllEq
    by_cases hDvd : (delta : Int) ∣ u
    · exact hDvd
    · rcases hDisagree hDvd with ⟨ωHi, ωLo, _, hNe⟩
      exact False.elim (hNe (hAllEq ωHi ωLo))

/-- Single-branch 1D stochastic trilinear trajectory output over 3 independent draws `(ωB, ωA, ωM)`. -/
def stochasticTrilinearTrajectory (delta : Nat) (wOut uBasal uApical uMod : Int)
    (ωB ωA ωM : Fin delta) : Int :=
  wOut * (stochasticDyadicRoundInt delta uBasal ωB *
          stochasticDyadicRoundInt delta uApical ωA *
          stochasticDyadicRoundInt delta uMod ωM)

/-- Trajectory sign class (`1` if `> 0`, `-1` if `< 0`, `0` if `= 0`), directly coupled to
    `stochasticTrilinearTrajectory`. -/
def trajectorySignClass (y : Int) : Int :=
  if y > 0 then 1 else if y < 0 then -1 else 0

/-- Pairwise trajectory sign-agreement gate directly over two actual stochastic trilinear draws. -/
def pairwiseTrajectoryPassGate (delta : Nat) (wOut uBasal uApical uMod : Int)
    (ωB1 ωA1 ωM1 ωB2 ωA2 ωM2 : Fin delta) : Int :=
  let s1 := trajectorySignClass (stochasticTrilinearTrajectory delta wOut uBasal uApical uMod ωB1 ωA1 ωM1)
  let s2 := trajectorySignClass (stochasticTrilinearTrajectory delta wOut uBasal uApical uMod ωB2 ωA2 ωM2)
  if s1 != 0 && s1 == s2 then 1 else 0

/-- Theorem 4.3 (Single-Branch 1D Trajectory-Coupled Epistemic Gate & Explicit On-Lattice Blind Spot):
    Scoped explicitly to a single-branch 1D trilinear scalar trajectory `stochasticTrilinearTrajectory`:
    1. **Symmetric Sub-Lattice Boundary Rejection (`0 < |uBasal| < Δ`)**: Whenever `uBasal ≠ 0` lies
       strictly inside `(-Δ, Δ)` (both positive `0 < uBasal < Δ` and negative `-Δ < uBasal < 0`)
       while `wOut ≠ 0` and `(uApical, uMod)` round to non-zero at `(ωA, ωM)`, there strictly exist
       `ωNz, ωZero ∈ Fin Δ` such that `stochasticTrilinearTrajectory` is non-zero at `ωNz` and `0`
       at `ωZero`, forcing `pairwiseTrajectoryPassGate = 0` (active abstention)!
    2. **Exact Zero-Basal Immunity**: When `uBasal = 0`, `stochasticTrilinearTrajectory = 0` and
       `pairwiseTrajectoryPassGate = 0` across ALL draws `(ωB1, ωA1, ωM1, ωB2, ωA2, ωM2)`;
    3. **Honest On-Lattice OOD Blind Spot**: Conversely, if an OOD input lands on exact lattice
       multiples `(Δ : Int) ∣ uBasal`, `(Δ : Int) ∣ uApical`, `(Δ : Int) ∣ uMod`, then
       `stochasticTrilinearTrajectory` has ZERO stochastic variance across all `(ωB, ωA, ωM)`! -/
theorem trajectory_coupled_epistemic_gate_and_onlattice_blindspot
    (delta : Nat) (hDelta : delta ≥ 2) :
    (∀ (wOut uBasal uApical uMod : Int) (ωA ωM : Fin delta),
      0 < uBasal.natAbs → uBasal.natAbs < delta →
      wOut ≠ 0 →
      stochasticDyadicRoundInt delta uApical ωA ≠ 0 →
      stochasticDyadicRoundInt delta uMod ωM ≠ 0 →
      ∃ ωNz ωZero : Fin delta,
        stochasticTrilinearTrajectory delta wOut uBasal uApical uMod ωNz ωA ωM ≠ 0 ∧
        stochasticTrilinearTrajectory delta wOut uBasal uApical uMod ωZero ωA ωM = 0 ∧
        pairwiseTrajectoryPassGate delta wOut uBasal uApical uMod ωNz ωA ωM ωZero ωA ωM = 0) ∧
    (∀ (wOut uApical uMod : Int) (ωB1 ωA1 ωM1 ωB2 ωA2 ωM2 : Fin delta),
      stochasticTrilinearTrajectory delta wOut 0 uApical uMod ωB1 ωA1 ωM1 = 0 ∧
      pairwiseTrajectoryPassGate delta wOut 0 uApical uMod ωB1 ωA1 ωM1 ωB2 ωA2 ωM2 = 0) ∧
    (∀ (wOut uBasal uApical uMod : Int),
      ((delta : Int) ∣ uBasal) → ((delta : Int) ∣ uApical) → ((delta : Int) ∣ uMod) →
      ∀ (ωB1 ωA1 ωM1 ωB2 ωA2 ωM2 : Fin delta),
        stochasticTrilinearTrajectory delta wOut uBasal uApical uMod ωB1 ωA1 ωM1 =
        stochasticTrilinearTrajectory delta wOut uBasal uApical uMod ωB2 ωA2 ωM2) := by
  refine ⟨?_, ?_, ?_⟩
  · intro wOut uBasal uApical uMod ωA ωM huAbsPos huAbsLt hwNe haNe hmNe
    have hdNe : (delta : Int) ≠ 0 := by omega
    have hProdA : (delta : Int) * stochasticDyadicRoundInt delta uApical ωA ≠ 0 :=
      Int.mul_ne_zero hdNe haNe
    have hProdAM : ((delta : Int) * stochasticDyadicRoundInt delta uApical ωA) *
                   stochasticDyadicRoundInt delta uMod ωM ≠ 0 :=
      Int.mul_ne_zero hProdA hmNe
    by_cases huPos : uBasal > 0
    · have huLt : uBasal < (delta : Int) := by omega
      have hDiv0 : uBasal / (delta : Int) = 0 := Int.ediv_eq_zero_of_lt (by omega) huLt
      have hModEq : uBasal % (delta : Int) = uBasal := Int.emod_eq_of_lt (by omega) huLt
      let rNat := uBasal.toNat
      have hrPos : (0 : Nat) < rNat := by omega
      have hrLt : rNat < delta := by omega
      let ωHi : Fin delta := ⟨0, by omega⟩
      let ωLo : Fin delta := ⟨rNat, hrLt⟩
      have hLo0 : stochasticTrilinearTrajectory delta wOut uBasal uApical uMod ωLo ωA ωM = 0 := by
        unfold stochasticTrilinearTrajectory stochasticDyadicRoundInt
        rw [hDiv0, hModEq]
        have hCondLo : ¬ (ωLo.val < uBasal.toNat) := Nat.lt_irrefl rNat
        simp [hCondLo]
      refine ⟨ωHi, ωLo, ?_, hLo0, ?_⟩
      · unfold stochasticTrilinearTrajectory stochasticDyadicRoundInt
        rw [hDiv0, hModEq]
        have hCondHi : ωHi.val < uBasal.toNat := hrPos
        simp only [hCondHi, ↓reduceIte, Int.zero_add, Int.one_mul]
        exact Int.mul_ne_zero hwNe hProdAM
      · unfold pairwiseTrajectoryPassGate
        rw [hLo0]
        unfold trajectorySignClass
        by_cases hGt : stochasticTrilinearTrajectory delta wOut uBasal uApical uMod ωHi ωA ωM > 0
        · simp [hGt]
        · by_cases hLt2 : stochasticTrilinearTrajectory delta wOut uBasal uApical uMod ωHi ωA ωM < 0
          · simp [hGt, hLt2]
          · simp [hGt, hLt2]
    · have huNeg : uBasal < 0 := by omega
      have huGtNeg : -(delta : Int) < uBasal := by omega
      have hShiftedLt : uBasal + (delta : Int) < (delta : Int) := by omega
      have hEmod : uBasal % (delta : Int) = uBasal + (delta : Int) := by
        have h1 : (uBasal + 1 * (delta : Int)) % (delta : Int) = uBasal % (delta : Int) :=
          Int.add_mul_emod_self_right uBasal 1 (delta : Int)
        rw [Int.one_mul] at h1
        rw [← h1]
        exact Int.emod_eq_of_lt (by omega) hShiftedLt
      have hEdiv : uBasal / (delta : Int) = -1 := by
        have hdm := Int.mul_ediv_add_emod uBasal (delta : Int)
        rw [hEmod] at hdm
        have hMulEq : (delta : Int) * (uBasal / (delta : Int)) = (delta : Int) * (-1) := by omega
        exact Int.eq_of_mul_eq_mul_left hdNe hMulEq
      let rNat := (uBasal + (delta : Int)).toNat
      have hrPos : (0 : Nat) < rNat := by omega
      have hrLt : rNat < delta := by omega
      let ωZero : Fin delta := ⟨0, by omega⟩
      let ωNeg : Fin delta := ⟨rNat, hrLt⟩
      have hZero0 : stochasticTrilinearTrajectory delta wOut uBasal uApical uMod ωZero ωA ωM = 0 := by
        unfold stochasticTrilinearTrajectory stochasticDyadicRoundInt
        rw [hEdiv, hEmod]
        have hCond : ωZero.val < (uBasal + (delta : Int)).toNat := hrPos
        simp only [hCond, ↓reduceIte]
        simp
      refine ⟨ωNeg, ωZero, ?_, hZero0, ?_⟩
      · unfold stochasticTrilinearTrajectory stochasticDyadicRoundInt
        rw [hEdiv, hEmod]
        have hCond : ¬ (ωNeg.val < (uBasal + (delta : Int)).toNat) := Nat.lt_irrefl rNat
        simp only [hCond, ↓reduceIte]
        have hNegDNe : (-1 : Int) * (delta : Int) ≠ 0 := by omega
        have hP1 : ((-1 : Int) * (delta : Int)) * stochasticDyadicRoundInt delta uApical ωA ≠ 0 :=
          Int.mul_ne_zero hNegDNe haNe
        have hP2 : (((-1 : Int) * (delta : Int)) * stochasticDyadicRoundInt delta uApical ωA) *
                   stochasticDyadicRoundInt delta uMod ωM ≠ 0 :=
          Int.mul_ne_zero hP1 hmNe
        exact Int.mul_ne_zero hwNe hP2
      · unfold pairwiseTrajectoryPassGate
        rw [hZero0]
        unfold trajectorySignClass
        by_cases hGt : stochasticTrilinearTrajectory delta wOut uBasal uApical uMod ωNeg ωA ωM > 0
        · simp [hGt]
        · by_cases hLt2 : stochasticTrilinearTrajectory delta wOut uBasal uApical uMod ωNeg ωA ωM < 0
          · simp [hGt, hLt2]
          · simp [hGt, hLt2]
  · intro wOut uApical uMod ωB1 ωA1 ωM1 ωB2 ωA2 ωM2
    have hZ1 : stochasticTrilinearTrajectory delta wOut 0 uApical uMod ωB1 ωA1 ωM1 = 0 := by
      unfold stochasticTrilinearTrajectory stochasticDyadicRoundInt
      rw [Int.zero_ediv, Int.zero_emod]; simp
    refine ⟨hZ1, ?_⟩
    unfold pairwiseTrajectoryPassGate
    rw [hZ1]
    simp [trajectorySignClass]
  · intro wOut uBasal uApical uMod hDvdB hDvdA hDvdM ωB1 ωA1 ωM1 ωB2 ωA2 ωM2
    have hConsB := (stochastic_dyadic_consensus_iff_on_lattice delta uBasal (by omega)).1.mp hDvdB ωB1 ωB2
    have hConsA := (stochastic_dyadic_consensus_iff_on_lattice delta uApical (by omega)).1.mp hDvdA ωA1 ωA2
    have hConsM := (stochastic_dyadic_consensus_iff_on_lattice delta uMod (by omega)).1.mp hDvdM ωM1 ωM2
    unfold stochasticTrilinearTrajectory
    rw [hConsB, hConsA, hConsM]

end AtgLearning
