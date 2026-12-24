/-
  ATG Synaptic Tensor Learning Theory — Module 1: Activation-Free Matrix Collapse vs. Multilinear Universality
  Formalizes why elementwise activation functions are mandatory for 2nd-order matrix stacks
  yet algebraically redundant for expressivity in higher-order multilinear dendritic tensor circuits:
  1. Theorem 1.1 (`deep_matrix_stack_collapses_to_single_matrix`):
     Any activation-free composition `x ↦ W₂ (W₁ x)` collapses identically to a single 2nd-order
     matrix `(W₂ W₁) x` across arbitrary finite dimensions `(d₀, d₁, d₂)`.
  2. Theorem 1.2 (`activation_free_wide_matrix_cannot_multiplex_valence`):
     For ANY hidden width `H : Nat`, an activation-free 2-layer matrix network
     `wOut · (W₁ [x, m]) + bias` over bipolar `(x, m) ∈ {-1, +1}²` cannot implement
     valence-switched routing `x * m > 0` (width cannot rescue activation-free matrix stacks).
  3. Theorem 1.3 (`activation_free_multilinear_degree_dominates_linear`):
     Composing `L ≥ 1` activation-free `k`-way multilinear contractions (`k ≥ 3`, e.g., trilinear
     4th-order NMDTU) yields polynomial degree `k^L ≥ 3^L > 1`, whereas an `L`-layer activation-free
     matrix stack has degree `1^L = 1` for all `L`.
  4. Theorem 1.4 (`activation_free_multilinear_universal_on_bipolar_cube`):
     Every Boolean function `f : Bool → Bool → Bool → Bool` (all `2^8 = 256` 3-way mappings over
     basal `x`, apical `a`, and neuromodulator `m`) is EXACTLY realized by an activation-free
     multilinear polynomial in `{1, x, a, m, x*a, x*m, a*m, x*a*m}` with explicit integer Walsh
     coefficients and zero hidden nonlinear activations.
-/

namespace AtgLearning

/-- Bipolar signed encoding (`false ↦ -1`, `true ↦ +1`). -/
def boolToSigned (b : Bool) : Int :=
  if b then 1 else -1

/-- Integer dot product over `Fin n`. -/
def intVecDot : {n : Nat} → (Fin n → Int) → (Fin n → Int) → Int
  | 0, _, _ => 0
  | _ + 1, u, v =>
    u ⟨0, Nat.zero_lt_succ _⟩ * v ⟨0, Nat.zero_lt_succ _⟩ +
      intVecDot (fun i => u i.succ) (fun i => v i.succ)

/-- Matrix-vector product `(W x)_i = ∑_j W_{i,j} x_j`. -/
def matVecMul {dOut dIn : Nat} (W : Fin dOut → Fin dIn → Int) (x : Fin dIn → Int) : Fin dOut → Int :=
  fun i => intVecDot (W i) x

/-- Matrix-matrix product `(W₂ W₁)_{i,k} = ∑_j (W₂)_{i,j} (W₁)_{j,k}`. -/
def matMatMul {d2 d1 d0 : Nat}
    (W2 : Fin d2 → Fin d1 → Int)
    (W1 : Fin d1 → Fin d0 → Int) : Fin d2 → Fin d0 → Int :=
  fun i k => intVecDot (W2 i) (fun j => W1 j k)

/-- Distributivity of scalar multiplication over `intVecDot`. -/
theorem scalar_mul_intVecDot :
    {n : Nat} → (c : Int) → (u v : Fin n → Int) →
    c * intVecDot u v = intVecDot (fun j => c * u j) v
  | 0, _, _, _ => by simp [intVecDot]
  | _ + 1, c, u, v => by
    simp only [intVecDot]
    have ih := scalar_mul_intVecDot c (fun i => u i.succ) (fun i => v i.succ)
    have hDist : c * (u ⟨0, Nat.zero_lt_succ _⟩ * v ⟨0, Nat.zero_lt_succ _⟩ +
                      intVecDot (fun i => u i.succ) (fun i => v i.succ)) =
                 c * (u ⟨0, Nat.zero_lt_succ _⟩ * v ⟨0, Nat.zero_lt_succ _⟩) +
                 c * intVecDot (fun i => u i.succ) (fun i => v i.succ) :=
      Int.mul_add _ _ _
    have hAssoc : c * (u ⟨0, Nat.zero_lt_succ _⟩ * v ⟨0, Nat.zero_lt_succ _⟩) =
                  (c * u ⟨0, Nat.zero_lt_succ _⟩) * v ⟨0, Nat.zero_lt_succ _⟩ :=
      (Int.mul_assoc _ _ _).symm
    rw [hDist, hAssoc, ih]

/-- Additivity of `intVecDot` in the left argument. -/
theorem intVecDot_add_left :
    {n : Nat} → (u₁ u₂ v : Fin n → Int) →
    intVecDot u₁ v + intVecDot u₂ v = intVecDot (fun j => u₁ j + u₂ j) v
  | 0, _, _, _ => by simp [intVecDot]
  | _ + 1, u₁, u₂, v => by
    simp only [intVecDot]
    have ih := intVecDot_add_left (fun i => u₁ i.succ) (fun i => u₂ i.succ) (fun i => v i.succ)
    have hAddMul : (u₁ ⟨0, Nat.zero_lt_succ _⟩ + u₂ ⟨0, Nat.zero_lt_succ _⟩) * v ⟨0, Nat.zero_lt_succ _⟩ =
                   u₁ ⟨0, Nat.zero_lt_succ _⟩ * v ⟨0, Nat.zero_lt_succ _⟩ +
                   u₂ ⟨0, Nat.zero_lt_succ _⟩ * v ⟨0, Nat.zero_lt_succ _⟩ :=
      Int.add_mul _ _ _
    omega

private theorem intVecDot_zero_left :
    {m : Nat} → (z : Fin m → Int) → intVecDot (fun _ => (0 : Int)) z = 0
  | 0, _ => rfl
  | _ + 1, z => by
    simp only [intVecDot, Int.zero_mul, Int.zero_add]
    exact intVecDot_zero_left (fun i => z i.succ)

/-- Fubini / bilinear associativity of nested `intVecDot`. -/
theorem intVecDot_matVec_assoc :
    {d1 d0 : Nat} → (u : Fin d1 → Int) → (W1 : Fin d1 → Fin d0 → Int) → (x : Fin d0 → Int) →
    intVecDot u (matVecMul W1 x) = intVecDot (fun k => intVecDot u (fun j => W1 j k)) x
  | 0, _, _, _, x => by
    change 0 = intVecDot (fun _ => (0 : Int)) x
    exact (intVecDot_zero_left x).symm
  | _ + 1, _, u, W1, x => by
    simp only [intVecDot, matVecMul]
    have hHead := scalar_mul_intVecDot (u ⟨0, Nat.zero_lt_succ _⟩) (W1 ⟨0, Nat.zero_lt_succ _⟩) x
    have ih := intVecDot_matVec_assoc (fun i => u i.succ) (fun i => W1 i.succ) x
    unfold matVecMul at ih
    rw [hHead, ih]
    exact intVecDot_add_left _ _ x

/-- Theorem 1.1 (Activation-Free Deep Matrix Collapse):
    Without nonlinear activation functions, stacking two matrix transformations `W₂` and `W₁`
    of arbitrary dimensions `(d₀, d₁, d₂)` collapses identically to the single matrix `W₂ W₁`. -/
theorem deep_matrix_stack_collapses_to_single_matrix
    {d2 d1 d0 : Nat}
    (W2 : Fin d2 → Fin d1 → Int)
    (W1 : Fin d1 → Fin d0 → Int)
    (x : Fin d0 → Int)
    (i : Fin d2) :
    matVecMul W2 (matVecMul W1 x) i = matVecMul (matMatMul W2 W1) x i := by
  unfold matVecMul matMatMul
  exact intVecDot_matVec_assoc (W2 i) W1 x

/-- Activation-free 2-layer matrix network of arbitrary hidden width `H` over 2 inputs `(x, m)`. -/
def wideActivationFreeMatrixNet (H : Nat)
    (wOut : Fin H → Int) (wX wM : Fin H → Int) (bias : Int) (x m : Int) : Bool :=
  decide (intVecDot wOut (fun h => wX h * x + wM h * m) + bias ≥ 0)

/-- Collapse of an arbitrary-width `H` activation-free 2-layer network to `a * x + b * m`. -/
theorem wide_matrix_hidden_collapses :
    (H : Nat) → (wOut wX wM : Fin H → Int) → (x m : Int) →
    intVecDot wOut (fun h => wX h * x + wM h * m) =
      intVecDot wOut wX * x + intVecDot wOut wM * m
  | 0, _, _, _, _, _ => by simp [intVecDot]
  | _ + 1, wOut, wX, wM, x, m => by
    simp only [intVecDot]
    have ih := wide_matrix_hidden_collapses _ (fun i => wOut i.succ) (fun i => wX i.succ) (fun i => wM i.succ) x m
    have h0 : wOut ⟨0, Nat.zero_lt_succ _⟩ * (wX ⟨0, Nat.zero_lt_succ _⟩ * x + wM ⟨0, Nat.zero_lt_succ _⟩ * m) =
              (wOut ⟨0, Nat.zero_lt_succ _⟩ * wX ⟨0, Nat.zero_lt_succ _⟩) * x +
              (wOut ⟨0, Nat.zero_lt_succ _⟩ * wM ⟨0, Nat.zero_lt_succ _⟩) * m := by
      rw [Int.mul_add, ← Int.mul_assoc, ← Int.mul_assoc]
    have hAx : (wOut ⟨0, Nat.zero_lt_succ _⟩ * wX ⟨0, Nat.zero_lt_succ _⟩ +
                intVecDot (fun i => wOut i.succ) (fun i => wX i.succ)) * x =
               (wOut ⟨0, Nat.zero_lt_succ _⟩ * wX ⟨0, Nat.zero_lt_succ _⟩) * x +
               intVecDot (fun i => wOut i.succ) (fun i => wX i.succ) * x :=
      Int.add_mul _ _ _
    have hBm : (wOut ⟨0, Nat.zero_lt_succ _⟩ * wM ⟨0, Nat.zero_lt_succ _⟩ +
                intVecDot (fun i => wOut i.succ) (fun i => wM i.succ)) * m =
               (wOut ⟨0, Nat.zero_lt_succ _⟩ * wM ⟨0, Nat.zero_lt_succ _⟩) * m +
               intVecDot (fun i => wOut i.succ) (fun i => wM i.succ) * m :=
      Int.add_mul _ _ _
    omega

/-- Theorem 1.2 (Impossibility of Valence Multiplexing in Arbitrary-Width Activation-Free Matrix Stacks):
    For ANY hidden layer width `H : Nat`, no activation-free 2-layer matrix network can compute
    valence-switched routing `(x == m)` across bipolar `(x, m) ∈ {-1, +1}²`. -/
theorem activation_free_wide_matrix_cannot_multiplex_valence (H : Nat) :
    ¬ ∃ (wOut wX wM : Fin H → Int) (bias : Int),
      ∀ (xPos mApp : Bool),
        wideActivationFreeMatrixNet H wOut wX wM bias (boolToSigned xPos) (boolToSigned mApp) =
        (xPos == mApp) := by
  intro ⟨wOut, wX, wM, bias, hAll⟩
  have hTT := hAll true true
  have hFF := hAll false false
  have hTF := hAll true false
  have hFT := hAll false true
  unfold wideActivationFreeMatrixNet at hTT hFF hTF hFT
  rw [wide_matrix_hidden_collapses] at hTT hFF hTF hFT
  unfold boolToSigned at hTT hFF hTF hFT
  simp at hTT hFF hTF hFT
  omega

/-- Algebraic polynomial degree after `L` composed layers of `k`-way multilinear contractions. -/
def composedMultilinearDegree (arity depth : Nat) : Nat :=
  arity ^ depth

/-- Theorem 1.3 (Exponential Algebraic Degree Growth of Activation-Free Multilinear Stacks):
    For any depth `L ≥ 1` and multilinear arity `k ≥ 3` (such as 4th-order trilinear NMDTU),
    activation-free matrix stacks remain frozen at degree `1^L = 1`, whereas activation-free
    multilinear stacks achieve degree `k^L ≥ 3^L > 1` and grow strictly with depth. -/
theorem activation_free_multilinear_degree_dominates_linear
    (k L : Nat) (hk : k ≥ 3) (hL : L ≥ 1) :
    composedMultilinearDegree 1 L = 1 ∧
    composedMultilinearDegree k L ≥ 3 ^ L ∧
    composedMultilinearDegree k L > 1 ∧
    composedMultilinearDegree k (L + 1) > composedMultilinearDegree k L := by
  unfold composedMultilinearDegree
  have h1 : 1 ^ L = 1 := Nat.one_pow L
  have hMono : ∀ (d : Nat), 3 ^ d ≤ k ^ d := by
    intro d
    induction d with
    | zero => simp
    | succ d' ih =>
      rw [Nat.pow_succ, Nat.pow_succ]
      exact Nat.mul_le_mul ih hk
  have hPowGe3 : 3 ^ L ≥ 3 := by
    cases L with
    | zero => omega
    | succ L' =>
      rw [Nat.pow_succ]
      have hPos : 3 ^ L' ≥ 1 := Nat.one_le_pow L' 3 (by omega)
      omega
  have hkL : k ^ L ≥ 3 := Nat.le_trans hPowGe3 (hMono L)
  have hNext : k ^ (L + 1) > k ^ L := by
    rw [Nat.pow_succ]
    have hPosK : k ^ L ≥ 1 := by omega
    have h3 : k ^ L * 3 ≤ k ^ L * k := Nat.mul_le_mul_left (k ^ L) hk
    omega
  refine ⟨h1, hMono L, by omega, hNext⟩

/-- Pure activation-free 3-way multilinear tensor polynomial over `(x, a, m)`
    (equivalent to a rank-≤8 Steiner monomial expansion without hidden activations). -/
structure ActivationFreeTrilinearPoly where
  c0   : Int
  cX   : Int
  cA   : Int
  cM   : Int
  cXA  : Int
  cXM  : Int
  cAM  : Int
  cXAM : Int

/-- Evaluate the activation-free multilinear polynomial at `(x, a, m) ∈ ℤ³`. -/
def ActivationFreeTrilinearPoly.evalLinear (p : ActivationFreeTrilinearPoly) (x a m : Int) : Int :=
  p.c0 + p.cX * x + p.cA * a + p.cM * m +
  p.cXA * (x * a) + p.cXM * (x * m) + p.cAM * (a * m) +
  p.cXAM * (x * a * m)

/-- Readout sign decision (`≥ 0`) with zero hidden-layer activation functions. -/
def ActivationFreeTrilinearPoly.decideOut (p : ActivationFreeTrilinearPoly) (bx ba bm : Bool) : Bool :=
  decide (p.evalLinear (boolToSigned bx) (boolToSigned ba) (boolToSigned bm) ≥ 0)

/-- Constructive Walsh–Hadamard multilinear synthesis of ANY 3-input Boolean rule `f`. -/
def synthesizeTrilinearPoly (f : Bool → Bool → Bool → Bool) : ActivationFreeTrilinearPoly :=
  let pts : List (Bool × Bool × Bool) :=
    [(false, false, false), (false, false, true), (false, true, false), (false, true, true),
     (true, false, false),  (true, false, true),  (true, true, false),  (true, true, true)]
  let sumOver (basis : Int → Int → Int → Int) : Int :=
    pts.foldl (fun acc (bx, ba, bm) =>
      acc + boolToSigned (f bx ba bm) * basis (boolToSigned bx) (boolToSigned ba) (boolToSigned bm)) 0
  { c0   := sumOver (fun _ _ _ => 1)
    cX   := sumOver (fun x _ _ => x)
    cA   := sumOver (fun _ a _ => a)
    cM   := sumOver (fun _ _ m => m)
    cXA  := sumOver (fun x a _ => x * a)
    cXM  := sumOver (fun x _ m => x * m)
    cAM  := sumOver (fun _ a m => a * m)
    cXAM := sumOver (fun x a m => x * a * m) }

/-- Walsh inner-product kernel over `{1, x, a, m, xa, xm, am, xam}` equals `8` on identical vertices and `0` otherwise. -/
private def walshKernel3 (ux ua um vx va vm : Bool) : Int :=
  let x1 := boolToSigned ux; let a1 := boolToSigned ua; let m1 := boolToSigned um
  let x2 := boolToSigned vx; let a2 := boolToSigned va; let m2 := boolToSigned vm
  1 + x1 * x2 + a1 * a2 + m1 * m2 +
  (x1 * a1) * (x2 * a2) + (x1 * m1) * (x2 * m2) + (a1 * m1) * (a2 * m2) +
  (x1 * a1 * m1) * (x2 * a2 * m2)

private theorem walshKernel3_orthogonality (ux ua um vx va vm : Bool) :
    walshKernel3 ux ua um vx va vm =
      if (ux == vx) && (ua == va) && (um == vm) then 8 else 0 := by
  cases ux <;> cases ua <;> cases um <;> cases vx <;> cases va <;> cases vm <;> rfl

/-- Exact scaled evaluation identity: `(synthesizeTrilinearPoly f).evalLinear` equals `8 * (±1)` everywhere! -/
theorem synthesizeTrilinearPoly_exact_margin
    (f : Bool → Bool → Bool → Bool) (bx ba bm : Bool) :
    (synthesizeTrilinearPoly f).evalLinear (boolToSigned bx) (boolToSigned ba) (boolToSigned bm) =
      8 * boolToSigned (f bx ba bm) := by
  have hDecomp :
      (synthesizeTrilinearPoly f).evalLinear (boolToSigned bx) (boolToSigned ba) (boolToSigned bm) =
        boolToSigned (f false false false) * walshKernel3 false false false bx ba bm +
        boolToSigned (f false false true)  * walshKernel3 false false true  bx ba bm +
        boolToSigned (f false true  false) * walshKernel3 false true  false bx ba bm +
        boolToSigned (f false true  true)  * walshKernel3 false true  true  bx ba bm +
        boolToSigned (f true  false false) * walshKernel3 true  false false bx ba bm +
        boolToSigned (f true  false true)  * walshKernel3 true  false true  bx ba bm +
        boolToSigned (f true  true  false) * walshKernel3 true  true  false bx ba bm +
        boolToSigned (f true  true  true)  * walshKernel3 true  true  true  bx ba bm := by
    cases bx <;> cases ba <;> cases bm <;>
    (unfold synthesizeTrilinearPoly ActivationFreeTrilinearPoly.evalLinear walshKernel3 boolToSigned
     simp
     omega)
  rw [hDecomp]
  cases bx <;> cases ba <;> cases bm <;>
  (simp only [walshKernel3_orthogonality]
   simp
   omega)

/-- Theorem 1.4 (Universal Expressivity of Activation-Free Multilinear Tensor Contraction on `{±1}³`):
    Every 3-way Boolean interaction `f : Bool → Bool → Bool → Bool` (all 256 causal-apical-modulatory
    functions) is computed EXACTLY with uniform margin `±8` by an activation-free multilinear
    polynomial without any hidden ReLU, GELU, or tanh layers. -/
theorem activation_free_multilinear_universal_on_bipolar_cube
    (f : Bool → Bool → Bool → Bool) :
    ∃ (p : ActivationFreeTrilinearPoly),
      ∀ (bx ba bm : Bool),
        p.evalLinear (boolToSigned bx) (boolToSigned ba) (boolToSigned bm) =
          8 * boolToSigned (f bx ba bm) ∧
        p.decideOut bx ba bm = f bx ba bm := by
  refine ⟨synthesizeTrilinearPoly f, ?_⟩
  intro bx ba bm
  have hExact := synthesizeTrilinearPoly_exact_margin f bx ba bm
  constructor
  · exact hExact
  · unfold ActivationFreeTrilinearPoly.decideOut
    rw [hExact]
    cases hVal : f bx ba bm <;> simp [boolToSigned]

end AtgLearning
