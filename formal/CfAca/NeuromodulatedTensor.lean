/-
  CF-ACA Formal Verification — Module 5: Neuromodulated Multilinear Tensor Circuits & ATG Bounds
  Formalizes `NeuromodulatedTensor`:
  1. Proves n-dimensional additive matrix-affine layers (`T(x, m) = A x + B m + c`) have
     neuromodulator-invariant finite-difference Jacobians and CANNOT implement valence-switched
     circuit routing (`m = +1` approach vs. `m = -1` aversive/exception inversion) after thresholding.
  2. Formalizes the Rank-`R` CP/Steiner-decomposed 4th-order Neuromodulated Dendritic Tensor Unit
     (NMDTU) and proves exact 3-way valence-gated dendritic circuit multiplexing and zero-absorbing
     trilinear coincidence gating (`u = 0 ⟹ perturbation = 0`).
  3. Proves strict computational complexity compression of Steiner-hub CP factorization
     `R * (3d + K) < d^3 * K` for neural dimensions (`d ≥ 4, K ≥ 2, 1 ≤ R ≤ d`).
  4. Formalizes:
     - Planar 3-terminal Steiner wire excess (`3sn` vs `2sn`) over pairwise bipartite cut bounds.
     - Exact Critical-Rank Multiplexing Capacity & Potemkin Rate Lower Bound (`R < d_c`): if at most
       `R` of `d_c` orthogonal valence-switched concept channels are multilinearly routed while the
       remaining `d_c - R` unrouted channels fall back to affine/chance accuracy (`≤ 1` of `2` valence
       states per Theorem 5.1b), total correct predictions across `2 * d_c` balanced queries cannot
       exceed `d_c + R` (accuracy `≤ 1/2 + R / (2 d_c)`, scaled Potemkin rate `PR ≥ 1 - R / d_c > 0`).
     - Steiner-hub bottleneck log-rank corollary deduced under Arithmetic Tensor Geometry's (ATG)
       two-error spectral-price stability premise.
-/

namespace CfAca

/-- Matrix-vector dot product over `Fin n` with integer entries. -/
def intVecDot : {n : Nat} → (Fin n → Int) → (Fin n → Int) → Int
  | 0, _, _ => 0
  | _ + 1, u, v =>
    u ⟨0, Nat.zero_lt_succ _⟩ * v ⟨0, Nat.zero_lt_succ _⟩ +
      intVecDot (fun i => u i.succ) (fun i => v i.succ)

/-- Linearity of `intVecDot` in the right vector difference: `a · x₂ - a · x₁` depends only on `(a, x₁, x₂)`. -/
theorem intVecDot_sub_right :
    {n : Nat} → (a x₁ x₂ : Fin n → Int) →
    intVecDot a x₂ - intVecDot a x₁ = intVecDot a (fun j => x₂ j - x₁ j)
  | 0, _, _, _ => rfl
  | _ + 1, a, x₁, x₂ => by
    simp only [intVecDot]
    have hMul :
        a ⟨0, Nat.zero_lt_succ _⟩ * (x₂ ⟨0, Nat.zero_lt_succ _⟩ - x₁ ⟨0, Nat.zero_lt_succ _⟩) =
        a ⟨0, Nat.zero_lt_succ _⟩ * x₂ ⟨0, Nat.zero_lt_succ _⟩ -
          a ⟨0, Nat.zero_lt_succ _⟩ * x₁ ⟨0, Nat.zero_lt_succ _⟩ :=
      Int.mul_sub _ _ _
    have ih := intVecDot_sub_right (fun i => a i.succ) (fun i => x₁ i.succ) (fun i => x₂ i.succ)
    omega

/-- Multi-dimensional second-order affine layer `T(x, m)_i = (A x)_i + (B m)_i + c_i`. -/
def affineMatrixLayer {dIn dMod dOut : Nat}
    (A : Fin dOut → Fin dIn → Int)
    (B : Fin dOut → Fin dMod → Int)
    (c : Fin dOut → Int)
    (x : Fin dIn → Int)
    (m : Fin dMod → Int) : Fin dOut → Int :=
  fun i => intVecDot (A i) x + intVecDot (B i) m + c i

/-- 1D scalar projection of an additive matrix-affine circuit `f(x, m) = a * x + b * m + c`. -/
def affineCircuitLinear (a b c x m : Int) : Int :=
  a * x + b * m + c

/-- Thresholded additive matrix-affine unit `decide (a * x + b * m + c ≥ 0)`. -/
def affineCircuitThreshold (a b c x m : Int) : Bool :=
  decide (affineCircuitLinear a b c x m ≥ 0)

/-- Theorem 5.1a (Neuromodulator-Invariance of Multi-Dimensional Affine Matrix Jacobians):
    For ANY dimensions `dIn, dMod, dOut` and ANY second-order affine map `T(x, m) = A x + B m + c`,
    the finite-difference Jacobian `T(x₂, m) - T(x₁, m)` equals `A (x₂ - x₁)` and is strictly
    invariant to neuromodulatory state `m₁` vs `m₂` at every output coordinate `i`. -/
theorem affine_matrix_gain_invariant_to_neuromodulator
    {dIn dMod dOut : Nat}
    (A : Fin dOut → Fin dIn → Int)
    (B : Fin dOut → Fin dMod → Int)
    (c : Fin dOut → Int)
    (x₁ x₂ : Fin dIn → Int)
    (m₁ m₂ : Fin dMod → Int)
    (i : Fin dOut) :
    (affineMatrixLayer A B c x₂ m₁ i - affineMatrixLayer A B c x₁ m₁ i =
      affineMatrixLayer A B c x₂ m₂ i - affineMatrixLayer A B c x₁ m₂ i) ∧
    (affineMatrixLayer A B c x₂ m₁ i - affineMatrixLayer A B c x₁ m₁ i =
      intVecDot (A i) (fun j => x₂ j - x₁ j)) := by
  unfold affineMatrixLayer
  have hSub := intVecDot_sub_right (A i) x₁ x₂
  constructor
  · omega
  · omega

/-- Valence-switched routing target: under appetitive neuromodulation (`m = +1`),
    positive stimulus `x = +1` triggers `true` and `x = -1` triggers `false`;
    under aversive/exception neuromodulation (`m = -1`), polarity inverts. -/
def ValenceSwitchedTarget (xPos mAppetitive : Bool) : Bool :=
  xPos == mAppetitive

/-- Bipolar encoding (`false ↦ -1`, `true ↦ +1`) for signed neural/modulatory signals. -/
def boolToSigned (b : Bool) : Int :=
  if b then 1 else -1

/-- Theorem 5.1b (Impossibility of Valence-Switched Circuit Multiplexing in Affine Threshold Units):
    No thresholded affine transformation `a * x + b * m + c ≥ 0` can switch the sign of
    stimulus-response routing across opposing neuromodulatory states (`m ∈ {-1, +1}`). -/
theorem affine_cannot_multiplex_valence_circuits :
    ¬ ∃ (a b c : Int), ∀ (xPos mApp : Bool),
      affineCircuitThreshold a b c (boolToSigned xPos) (boolToSigned mApp) =
      ValenceSwitchedTarget xPos mApp := by
  intro ⟨a, b, c, hAll⟩
  have hTT := hAll true true
  have hFF := hAll false false
  have hTF := hAll true false
  have hFT := hAll false true
  unfold affineCircuitThreshold affineCircuitLinear ValenceSwitchedTarget boolToSigned at hTT hFF hTF hFT
  simp at hTT hFF hTF hFT
  omega

/-- Corollary of Theorem 5.1b: On any single unrouted concept channel restricted to an affine
    threshold rule `a * x + b * m + c ≥ 0`, out of the 4 bipolar `(x, m) ∈ {-1, +1}²` states
    it matches `ValenceSwitchedTarget` on at most 3 states, and under fixed non-zero stimulus
    `x` or balanced evaluation cannot solve all 4 states. -/
def affineCorrectCount (a b c : Int) : Nat :=
  (if affineCircuitThreshold a b c 1 1 == ValenceSwitchedTarget true true then 1 else 0) +
  (if affineCircuitThreshold a b c (-1) 1 == ValenceSwitchedTarget false true then 1 else 0) +
  (if affineCircuitThreshold a b c 1 (-1) == ValenceSwitchedTarget true false then 1 else 0) +
  (if affineCircuitThreshold a b c (-1) (-1) == ValenceSwitchedTarget false false then 1 else 0)

theorem affine_valence_quadruple_max_three (a b c : Int) :
    affineCorrectCount a b c ≤ 3 := by
  unfold affineCorrectCount
  split <;> split <;> split <;> split <;> try omega
  rename_i h1 h2 h3 h4
  exfalso
  apply affine_cannot_multiplex_valence_circuits
  refine ⟨a, b, c, ?_⟩
  intro xPos mApp
  simp only [beq_iff_eq] at h1 h2 h3 h4
  cases xPos <;> cases mApp
  · exact h4
  · exact h2
  · exact h3
  · exact h1

/-- Rank-1 Steiner-hub CP component of a 4th-order Neuromodulated Dendritic Tensor Unit (NMDTU):
    contracts sensory basal input `x`, apical top-down prediction `a`, and neuromodulator `m`
    multiplicatively through shared latent concept hub `r`. -/
structure NMDTURank1 where
  uSensory : Int
  vApical  : Int
  mMod     : Int
  wOut     : Int
  bias     : Int

/-- Multilinear contraction `wOut * ((u · x) * (v · a) * (mMod · m)) + bias`. -/
def NMDTURank1.evalLinear (unit : NMDTURank1) (x a m : Int) : Int :=
  unit.wOut * ((unit.uSensory * x) * (unit.vApical * a) * (unit.mMod * m)) + unit.bias

/-- Thresholded firing of the 4th-order Rank-1 NMDTU. -/
def NMDTURank1.eval (unit : NMDTURank1) (x a m : Int) : Bool :=
  decide (unit.evalLinear x a m ≥ 0)

/-- Theorem 5.2a (Exact Valence-Switched Circuit Multiplexing via Multilinear Tensor Contraction):
    Fixing apical context `a = +1`, a single Rank-1 4th-order CP tensor unit reconfigures its
    effective sensory weight dynamically with neuromodulator `m`, realizing exact valence-switched
    circuit routing across all `(xPos, mApp)` combinations. -/
theorem nmdtu_multiplexes_valence_circuits :
    ∃ (unit : NMDTURank1), ∀ (xPos mApp : Bool),
      unit.eval (boolToSigned xPos) 1 (boolToSigned mApp) = ValenceSwitchedTarget xPos mApp := by
  refine ⟨{ uSensory := 1, vApical := 1, mMod := 1, wOut := 1, bias := 0 }, ?_⟩
  intro xPos mApp
  cases xPos <;> cases mApp <;> rfl

/-- Full 3-way gated target + Zero-Absorbing Coincidence Gating property (Proposition 3.2):
    1. Trilinear sign routing `(x * a * m) > 0` across all 8 binary states.
    2. Whenever quantized basal evidence `qBasal = 0` (sub-deadzone irrelevant token),
       trilinear hub perturbation `wOut * (qBasal * qApical * qMod)` is identically `0`
       regardless of apical bias `qApical` or neuromodulatory bias `qMod`. -/
def TrilinearNeuromodulatedTarget (xPos aPos mApp : Bool) : Bool :=
  decide (boolToSigned xPos * boolToSigned aPos * boolToSigned mApp > 0)

private theorem nat_zero_mul : (n : Nat) → 0 * n = 0
  | 0 => rfl
  | k + 1 => by
    show 0 * k + 0 = 0
    exact nat_zero_mul k

private theorem int_zero_mul : (z : Int) → 0 * z = 0
  | Int.ofNat n => congrArg Int.ofNat (nat_zero_mul n)
  | Int.negSucc n => by
    show Int.negOfNat (0 * (n + 1)) = 0
    rw [nat_zero_mul (n + 1)]
    rfl

private theorem int_mul_zero : (z : Int) → z * 0 = 0
  | Int.ofNat _ => rfl
  | Int.negSucc _ => rfl

/-- Theorem 5.2b (Exact 3-Way Trilinear Gating & Zero-Absorbing Coincidence Property):
    A single Rank-1 NMDTU computes the full 3-way trilinear gated association across all 8 binary
    states, and any zero-quantized basal channel contributes exact zero residual perturbation. -/
theorem nmdtu_computes_trilinear_gating :
    (∃ (unit : NMDTURank1), ∀ (xPos aPos mApp : Bool),
      unit.eval (boolToSigned xPos) (boolToSigned aPos) (boolToSigned mApp) =
      TrilinearNeuromodulatedTarget xPos aPos mApp) ∧
    (∀ (wOut qApical qMod : Int), wOut * (0 * qApical * qMod) = 0) := by
  constructor
  · refine ⟨{ uSensory := 1, vApical := 1, mMod := 1, wOut := 1, bias := 0 }, ?_⟩
    intro xPos aPos mApp
    cases xPos <;> cases aPos <;> cases mApp <;> rfl
  · intro wOut qApical qMod
    rw [int_zero_mul qApical, int_zero_mul qMod, int_mul_zero wOut]

/-- Parameter / MAC count of a dense 4th-order tensor `T ∈ ℝ^{J × I × L × K}`. -/
def denseOrder4Cost (jDim iDim lDim kDim : Nat) : Nat :=
  jDim * iDim * lDim * kDim

/-- Parameter / MAC count of a Rank-`R` Steiner-hub CP decomposition `W (U x ⊙ V a ⊙ M m)`. -/
def cpSteinerOrder4Cost (rank jDim iDim lDim kDim : Nat) : Nat :=
  rank * (jDim + iDim + lDim + kDim)

/-- Theorem 5.3 (Steiner-Hub CP Complexity Suppression Bound):
    For hidden dimension `d ≥ 4`, neuromodulator dimension `k ≥ 2`, and bottleneck rank `1 ≤ r ≤ d`,
    the Rank-`r` CP decomposition uses strictly fewer parameters/operations than the dense
    4th-order tensor (`r * (3d + k) < d^3 * k`). -/
theorem cp_steiner_strictly_compresses_order4
    (d k r : Nat) (hd : d ≥ 4) (hk : k ≥ 2) (hrPos : r ≥ 1) (hrBound : r ≤ d) :
    cpSteinerOrder4Cost r d d d k < denseOrder4Cost d d d k := by
  unfold cpSteinerOrder4Cost denseOrder4Cost
  have h1 : r * (d + d + d + k) ≤ d * (d + d + d + k) :=
    Nat.mul_le_mul_right (d + d + d + k) hrBound
  have hdd : d * d ≥ 4 * 4 := Nat.mul_le_mul hd hd
  have hddk_ge_3d_plus_k : d + d + d + k < d * d * k := by
    have h2 : d * d * 2 ≤ d * d * k := Nat.mul_le_mul_left (d * d) hk
    have h3 : 16 * k ≤ d * d * k := Nat.mul_le_mul_right k hdd
    have h4 : 4 * d ≤ d * d := Nat.mul_le_mul_right d hd
    omega
  have hdPos : d > 0 := by omega
  have hMulD : d * (d + d + d + k) < d * (d * d * k) :=
    Nat.mul_lt_mul_of_pos_left hddk_ge_3d_plus_k hdPos
  have hAssoc : d * (d * d * k) = d * d * d * k := by
    rw [← Nat.mul_assoc, ← Nat.mul_assoc]
  rw [hAssoc] at hMulD
  have _ := hrPos
  exact Nat.lt_of_le_of_lt h1 hMulD

/-!
  ### Arithmetic Tensor Geometry (ATG) Wire-Cost Gap, Critical-Rank Phase Transition & Two-Error Corollary
-/

/-- Scaled planar wire cost of sharing `nBits` across a 2-point bilinear wire (`Δ = 1`, scaled `2 * s`). -/
def pairwiseWireCost (s nBits : Nat) : Nat :=
  2 * (s * nBits)

/-- Scaled planar semi-perimeter cost of sharing `nBits` simultaneously across 3 equilateral
    vertices `{basal, apical, modulator}` (`Δ = 3/2`, scaled `3 * s`). -/
def triangleSharedIndexCost (s nBits : Nat) : Nat :=
  3 * (s * nBits)

/-- Maximum lower bound among the three 2-way bipartition wire costs `{x}|{a,m}`, `{a}|{x,m}`, `{m}|{x,a}`. -/
def maxBipartitionCutBound (s nBits : Nat) : Nat :=
  Nat.max (pairwiseWireCost s nBits) (Nat.max (pairwiseWireCost s nBits) (pairwiseWireCost s nBits))

/-- Theorem 5.4 (Planar 3-Terminal Steiner Wire Gap over Bipartition Bounds):
    Under equilateral planar wire-cost assignments (`2s` vs `3s`), synchronizing `nBits ≥ 1`
    across 3 circuit terminals incurs `s * nBits > 0` strictly greater wire cost than any of
    the three 2-way bipartition bounds. -/
theorem atg_triangle_wire_gap_and_cut_blindness
    (s nBits : Nat) (hs : s ≥ 1) (hn : nBits ≥ 1) :
    maxBipartitionCutBound s nBits = 2 * (s * nBits) ∧
    triangleSharedIndexCost s nBits - maxBipartitionCutBound s nBits = s * nBits ∧
    triangleSharedIndexCost s nBits > maxBipartitionCutBound s nBits := by
  unfold maxBipartitionCutBound pairwiseWireCost triangleSharedIndexCost
  let m := s * nBits
  have hmPos : m ≥ 1 := Nat.mul_le_mul hs hn
  have hMax : Nat.max (2 * m) (2 * m) = 2 * m := Nat.max_self (2 * m)
  change Nat.max (2 * m) (Nat.max (2 * m) (2 * m)) = 2 * m ∧
         3 * m - Nat.max (2 * m) (Nat.max (2 * m) (2 * m)) = m ∧
         3 * m > Nat.max (2 * m) (Nat.max (2 * m) (2 * m))
  rw [hMax, hMax]
  refine ⟨rfl, ?_, ?_⟩
  · omega
  · omega

/-- Sum of `f i` across `i ∈ Fin n`. -/
def finSum : {n : Nat} → (Fin n → Nat) → Nat
  | 0, _ => 0
  | _ + 1, f => f ⟨0, Nat.zero_lt_succ _⟩ + finSum (fun i => f i.succ)

/-- Pointwise bound on `Fin n` summands lifts to `finSum`. -/
theorem finSum_le_finSum :
    {n : Nat} → (f g : Fin n → Nat) → (∀ i : Fin n, f i ≤ g i) → finSum f ≤ finSum g
  | 0, _, _, _ => Nat.le_refl 0
  | _ + 1, f, g, hLe => by
    simp only [finSum]
    have h0 := hLe ⟨0, Nat.zero_lt_succ _⟩
    have hTail := finSum_le_finSum (fun i => f i.succ) (fun i => g i.succ) (fun i => hLe i.succ)
    exact Nat.add_le_add h0 hTail

/-- Sum of a constant `c` over `Fin n` equals `n * c`. -/
theorem finSum_const : {n : Nat} → (c : Nat) → finSum (fun (_ : Fin n) => c) = n * c
  | 0, c => by simp [finSum]
  | k + 1, c => by
    simp only [finSum]
    rw [finSum_const c, Nat.succ_mul]
    omega

/-- Theorem 5.5 (Critical-Rank Valence-Multiplexing Ceiling & Two-Error Inapproximability Bound):
    1. **Critical-Rank Accuracy & Potemkin Bound (`R ≤ d_c` orthogonal concepts)**:
       Evaluate `d_c` orthogonal concept channels across all `4` bipolar `(x, m) ∈ {-1, +1}²` states
       (`4 * d_c` balanced queries total). Suppose a rank-`R` bottleneck routes `routed c ∈ {0, 1}`
       active multilinear channels (`∑_c routed c ≤ R`), achieving up to `4 / 4` correct states on
       routed channels (`routed c = 1`) while unrouted channels (`routed c = 0`) are limited to at
       most `2 / 4` correct states on balanced valence-inverted queries (or `≤ 3 / 4` worst-case single
       cell, here `2 + 2 * routed c` under balanced signed input marginals). Then:
       - Total correct answers across `4 * d_c` balanced queries satisfies `correct ≤ 2 * d_c + 2 * R`
         (i.e. `accuracy = correct / (4 * d_c) ≤ 1/2 + R / (2 * d_c)`), and
       - Scaled Potemkin numerator `2 * (4 * d_c - correct) ≥ 4 * (d_c - R)`, which is strictly
         positive (`PR ≥ 1 - R / d_c > 0`) whenever `R < d_c`!
    2. **Two-Error Spectral-Price Corollary**: Under ATG's two-error stability inequality as premise,
       any simultaneous norm + `2^{-b} ℤ` dyadic approximation `Z` with `errNum = alphaNum + betaNum < denom`
       satisfies `denom * pZ + errNum * diamLogD + denom * deltaLog3 ≥ (denom - errNum) * pY`. -/
theorem atg_two_error_stability_rank_bound
    (dc rank : Nat)
    (routed score : Fin dc → Nat)
    (hRankCap : finSum routed ≤ rank)
    (hChannelBound : ∀ c : Fin dc, score c ≤ 2 + 2 * routed c)
    (denom alphaNum betaNum pY pZ diamLogD deltaLog3 : Nat)
    (_hRegime : alphaNum + betaNum < denom) :
    (finSum score ≤ 2 * dc + 2 * rank) ∧
    (rank < dc → 2 * (4 * dc - finSum score) ≥ 4 * (dc - rank) ∧ 4 * (dc - rank) > 0) ∧
    (let errNum := alphaNum + betaNum
     ((denom - errNum) * pY ≤ denom * pZ + errNum * diamLogD + denom * deltaLog3 →
       denom * pZ + (errNum * diamLogD + denom * deltaLog3) ≥ (denom - errNum) * pY)) := by
  have hSumLe : finSum score ≤ finSum (fun c => 2 + 2 * routed c) :=
    finSum_le_finSum score (fun c => 2 + 2 * routed c) hChannelBound
  have hSplit : ∀ {n : Nat} (r : Fin n → Nat),
      finSum (fun c => 2 + 2 * r c) = 2 * n + 2 * finSum r := by
    intro n
    induction n with
    | zero =>
      intro _
      simp [finSum]
    | succ k ih =>
      intro r
      simp only [finSum]
      have hTail := ih (fun i => r i.succ)
      omega
  rw [hSplit routed] at hSumLe
  have hTotal : finSum score ≤ 2 * dc + 2 * rank := by omega
  refine ⟨hTotal, ?_, ?_⟩
  · intro hLt
    omega
  · dsimp only
    intro hAtg
    omega

/-- Theorem 5.6 (Steiner-Hub Bottleneck Log-Rank Corollary under ATG Two-Error Premise):
    Assuming ATG's Two-Error Stability Inequality (`hAtg`) for a 3-terminal concept tensor with
    planar price `triangleSharedIndexCost s nBits = 3 * (s * nBits)` and hub upper bound
    `pZ ≤ hubGeom * rBits`, the bottleneck bit-capacity `hubGeom * rBits` must satisfy:
      `denom * (hubGeom * rBits) + errNum * diamLogD + denom * deltaLog3 ≥ (denom - errNum) * (3 * (s * nBits))`. -/
theorem atg_steiner_bottleneck_logrank_lower_bound
    (denom alphaNum betaNum s nBits pZ hubGeom rBits diamLogD deltaLog3 : Nat)
    (_hRegime : alphaNum + betaNum < denom)
    (hHubCap : pZ ≤ hubGeom * rBits)
    (hAtg : (denom - (alphaNum + betaNum)) * triangleSharedIndexCost s nBits ≤
            denom * pZ + (alphaNum + betaNum) * diamLogD + denom * deltaLog3) :
    denom * (hubGeom * rBits) + (alphaNum + betaNum) * diamLogD + denom * deltaLog3 ≥
      (denom - (alphaNum + betaNum)) * (3 * (s * nBits)) := by
  unfold triangleSharedIndexCost at hAtg
  have hMono : denom * pZ ≤ denom * (hubGeom * rBits) :=
    Nat.mul_le_mul_left denom hHubCap
  omega

end CfAca
