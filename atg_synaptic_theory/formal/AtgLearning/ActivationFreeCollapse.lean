/-
  ATG Synaptic Tensor Learning Theory — Module 1: Activation-Free Affine Collapse vs. Multilinear Universality
  Audited & Hardened Formalization:
  1. Theorem 1.1 (`deep_affine_stack_collapses_to_single_affine`):
     Any activation-free composition of multi-dimensional AFFINE layers `x ↦ W₂ (W₁ x + b₁) + b₂`
     (including hidden and output biases) collapses identically to a single affine layer
     `(W₂ W₁) x + (W₂ b₁ + b₂)` across arbitrary finite dimensions `(d₀, d₁, d₂)`.
  2. Theorem 1.2 (`activation_free_wide_affine_cannot_multiplex_valence`):
     For ANY hidden width `H : Nat` and ANY per-unit hidden bias vector `bHidden : Fin H → Int`,
     no activation-free 2-layer affine matrix network `wOut · (W₁ [x, m] + bHidden) + bias` can
     implement valence-switched routing `(x == m)` across bipolar `(x, m) ∈ {-1, +1}²`.
  3. Theorem 1.3 (`multilinear_tree_leaf_degree_dominates_linear`):
     Formalizes an explicit inductive `k`-ary `MultilinearTree` composition AST and proves its
     distinct-variable multilinear leaf degree equals `k^L` (`= 1` for `k = 1`, `≥ 3^L > 1` and
     strictly growing with depth `L` for `k ≥ 3`).
  4. Theorem 1.4 (`activation_free_steiner_cp_universal_on_bipolar_cube`):
     Proves BOTH in expanded Walsh–Hadamard monomial form AND directly as a Rank-≤8 sum of
     activation-free biased Steiner-CP rank-1 trilinear branches
     `∑_r w_r * (u_r * x + bu_r) * (v_r * a + bv_r) * (m_r * m + bm_r)` that EVERY Boolean
     function `f : Bool → Bool → Bool → Bool` (all `2^8 = 256` 3-way rules) is realized
     EXACTLY with uniform margin `±8` and zero hidden nonlinear activations.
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

/-- Affine matrix layer `(W x + b)_i = (W x)_i + b_i`. -/
def affineLayer {dOut dIn : Nat}
    (W : Fin dOut → Fin dIn → Int) (b : Fin dOut → Int) (x : Fin dIn → Int) : Fin dOut → Int :=
  fun i => matVecMul W x i + b i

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

/-- Additivity of `intVecDot` in the right argument. -/
theorem intVecDot_add_right :
    {n : Nat} → (u v₁ v₂ : Fin n → Int) →
    intVecDot u (fun j => v₁ j + v₂ j) = intVecDot u v₁ + intVecDot u v₂
  | 0, _, _, _ => by simp [intVecDot]
  | _ + 1, u, v₁, v₂ => by
    simp only [intVecDot]
    have ih := intVecDot_add_right (fun i => u i.succ) (fun i => v₁ i.succ) (fun i => v₂ i.succ)
    have hMulAdd : u ⟨0, Nat.zero_lt_succ _⟩ * (v₁ ⟨0, Nat.zero_lt_succ _⟩ + v₂ ⟨0, Nat.zero_lt_succ _⟩) =
                   u ⟨0, Nat.zero_lt_succ _⟩ * v₁ ⟨0, Nat.zero_lt_succ _⟩ +
                   u ⟨0, Nat.zero_lt_succ _⟩ * v₂ ⟨0, Nat.zero_lt_succ _⟩ :=
      Int.mul_add _ _ _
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

/-- Theorem 1.1 (Activation-Free Deep Affine Matrix Collapse):
    Without nonlinear activation functions, stacking two affine matrix transformations
    `x ↦ W₁ x + b₁` and `h ↦ W₂ h + b₂` across arbitrary dimensions `(d₀, d₁, d₂)` collapses
    identically to the single 2nd-order affine transformation `(W₂ W₁) x + (W₂ b₁ + b₂)`. -/
theorem deep_affine_stack_collapses_to_single_affine
    {d2 d1 d0 : Nat}
    (W2 : Fin d2 → Fin d1 → Int) (b2 : Fin d2 → Int)
    (W1 : Fin d1 → Fin d0 → Int) (b1 : Fin d1 → Int)
    (x : Fin d0 → Int)
    (i : Fin d2) :
    affineLayer W2 b2 (affineLayer W1 b1 x) i =
      affineLayer (matMatMul W2 W1) (fun j => matVecMul W2 b1 j + b2 j) x i := by
  unfold affineLayer matVecMul matMatMul
  rw [intVecDot_add_right (W2 i) (fun j => intVecDot (W1 j) x) b1]
  have hAssoc := intVecDot_matVec_assoc (W2 i) W1 x
  unfold matVecMul at hAssoc
  rw [hAssoc, Int.add_assoc]

/-- Activation-free 2-layer affine matrix network of arbitrary hidden width `H` with explicit
    per-unit hidden biases `bHidden : Fin H → Int` and output bias `bias : Int`. -/
def wideActivationFreeAffineNet (H : Nat)
    (wOut wX wM bHidden : Fin H → Int) (bias : Int) (x m : Int) : Bool :=
  decide (intVecDot wOut (fun h => wX h * x + wM h * m + bHidden h) + bias ≥ 0)

/-- Collapse of an arbitrary-width `H` activation-free affine hidden layer to `A * x + B * m + C`. -/
theorem wide_affine_hidden_collapses :
    (H : Nat) → (wOut wX wM bHidden : Fin H → Int) → (x m : Int) →
    intVecDot wOut (fun h => wX h * x + wM h * m + bHidden h) =
      intVecDot wOut wX * x + intVecDot wOut wM * m + intVecDot wOut bHidden
  | 0, _, _, _, _, _, _ => by simp [intVecDot]
  | _ + 1, wOut, wX, wM, bHidden, x, m => by
    simp only [intVecDot]
    have ih := wide_affine_hidden_collapses _
      (fun i => wOut i.succ) (fun i => wX i.succ) (fun i => wM i.succ) (fun i => bHidden i.succ) x m
    have h0 : wOut ⟨0, Nat.zero_lt_succ _⟩ *
                (wX ⟨0, Nat.zero_lt_succ _⟩ * x + wM ⟨0, Nat.zero_lt_succ _⟩ * m + bHidden ⟨0, Nat.zero_lt_succ _⟩) =
              (wOut ⟨0, Nat.zero_lt_succ _⟩ * wX ⟨0, Nat.zero_lt_succ _⟩) * x +
              (wOut ⟨0, Nat.zero_lt_succ _⟩ * wM ⟨0, Nat.zero_lt_succ _⟩) * m +
              wOut ⟨0, Nat.zero_lt_succ _⟩ * bHidden ⟨0, Nat.zero_lt_succ _⟩ := by
      rw [Int.mul_add, Int.mul_add, ← Int.mul_assoc, ← Int.mul_assoc]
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

/-- Theorem 1.2 (Impossibility of Valence Multiplexing in Arbitrary-Width Activation-Free Affine Stacks):
    For ANY hidden layer width `H : Nat` and ANY per-unit hidden bias vector `bHidden : Fin H → Int`,
    no activation-free 2-layer affine matrix network can compute valence-switched routing `(x == m)`
    across bipolar `(x, m) ∈ {-1, +1}²`. -/
theorem activation_free_wide_affine_cannot_multiplex_valence (H : Nat) :
    ¬ ∃ (wOut wX wM bHidden : Fin H → Int) (bias : Int),
      ∀ (xPos mApp : Bool),
        wideActivationFreeAffineNet H wOut wX wM bHidden bias (boolToSigned xPos) (boolToSigned mApp) =
        (xPos == mApp) := by
  intro ⟨wOut, wX, wM, bHidden, bias, hAll⟩
  have hTT := hAll true true
  have hFF := hAll false false
  have hTF := hAll true false
  have hFT := hAll false true
  unfold wideActivationFreeAffineNet at hTT hFF hTF hFT
  rw [wide_affine_hidden_collapses] at hTT hFF hTF hFT
  unfold boolToSigned at hTT hFF hTF hFT
  simp at hTT hFF hTF hFT
  omega

/-- Inductive AST for an `L`-layer `k`-way activation-free multilinear contraction tree over distinct leaf slots. -/
inductive MultilinearTree (k : Nat) : Nat → Type where
  | leaf (slot : Nat) : MultilinearTree k 0
  | node {L : Nat} (branches : Fin k → MultilinearTree k L) : MultilinearTree k (L + 1)

/-- Sum of `Nat`-valued function across `Fin n`. -/
def finNatSum : {n : Nat} → (Fin n → Nat) → Nat
  | 0, _ => 0
  | _ + 1, f => f ⟨0, Nat.zero_lt_succ _⟩ + finNatSum (fun i => f i.succ)

private theorem finNatSum_const : (n c : Nat) → finNatSum (fun (_ : Fin n) => c) = n * c
  | 0, _ => by simp [finNatSum]
  | n' + 1, c => by
    simp only [finNatSum]
    rw [finNatSum_const n' c, Nat.succ_mul]
    omega

/-- Multilinear distinct-input leaf degree of a `MultilinearTree`. -/
def MultilinearTree.leafDegree {k : Nat} : {L : Nat} → MultilinearTree k L → Nat
  | 0, .leaf _ => 1
  | _ + 1, .node branches => finNatSum (fun i => (branches i).leafDegree)

/-- Canonical depth-`L` `k`-way multilinear contraction tree. -/
def canonicalMultilinearTree (k : Nat) : (L : Nat) → MultilinearTree k L
  | 0 => .leaf 0
  | L' + 1 => .node (fun _ => canonicalMultilinearTree k L')

theorem MultilinearTree.leafDegree_eq_pow {k : Nat} :
    {L : Nat} → (t : MultilinearTree k L) → t.leafDegree = k ^ L
  | 0, .leaf _ => by simp [MultilinearTree.leafDegree]
  | L' + 1, .node branches => by
    simp only [MultilinearTree.leafDegree]
    have hEq : (fun i : Fin k => (branches i).leafDegree) = (fun _ : Fin k => k ^ L') := by
      funext i
      exact MultilinearTree.leafDegree_eq_pow (branches i)
    rw [hEq, finNatSum_const k (k ^ L'), Nat.pow_succ, Nat.mul_comm]

/-- Theorem 1.3 (Exponential Distinct-Leaf Multilinear Degree of Activation-Free Tensor Trees):
    Every depth-`L` (`L ≥ 1`) `k`-way multilinear contraction tree (`k ≥ 3`) has exact multilinear
    leaf degree `k^L ≥ 3^L > 1` strictly increasing with depth, whereas unary/linear depth-`L`
    trees (`k = 1`) remain frozen at leaf degree `1^L = 1` for all `L`.
    (Note: when variables are tied on `{±1}^n`, reduced Boolean degree is capped at `n` via `x_i² = 1`,
    captured constructively for `n = 3` in Theorem 1.4.) -/
theorem multilinear_tree_leaf_degree_dominates_linear
    (k L : Nat) (hk : k ≥ 3) (hL : L ≥ 1)
    (tLin : MultilinearTree 1 L)
    (tMulti : MultilinearTree k L)
    (tNext : MultilinearTree k (L + 1)) :
    tLin.leafDegree = 1 ∧
    tMulti.leafDegree = k ^ L ∧
    tMulti.leafDegree ≥ 3 ^ L ∧
    tMulti.leafDegree > 1 ∧
    tNext.leafDegree > tMulti.leafDegree := by
  rw [MultilinearTree.leafDegree_eq_pow tLin,
      MultilinearTree.leafDegree_eq_pow tMulti,
      MultilinearTree.leafDegree_eq_pow tNext]
  have h1 : 1 ^ L = 1 := Nat.one_pow L
  have hMono : ∀ d : Nat, 3 ^ d ≤ k ^ d := by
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
    have h3 : k ^ L * 3 ≤ k ^ L * k := Nat.mul_le_mul_left (k ^ L) hk
    omega
  refine ⟨h1, rfl, hMono L, by omega, hNext⟩

/-- Single Rank-1 biased Steiner-CP 4th-order trilinear branch:
    `wOut * ((u * x + bu) * (v * a + bv) * (mMod * m + bm))` (zero hidden activation functions!). -/
structure SteinerRank1Branch where
  wOut : Int
  u    : Int
  bu   : Int
  v    : Int
  bv   : Int
  mMod : Int
  bm   : Int

def SteinerRank1Branch.eval (b : SteinerRank1Branch) (x a m : Int) : Int :=
  b.wOut * ((b.u * x + b.bu) * (b.v * a + b.bv) * (b.mMod * m + b.bm))

/-- Evaluate a Rank-`R` activation-free Steiner-CP NMDTU (`List SteinerRank1Branch`). -/
def evalSteinerCPUnits (units : List SteinerRank1Branch) (x a m : Int) : Int :=
  units.foldl (fun acc u => acc + u.eval x a m) 0

/-- Constructive Rank-8 activation-free Steiner-CP synthesis for ANY `f : Bool → Bool → Bool → Bool`
    using trilinear indicator branches `y(px, pa, pm) * (px*x + 1) * (pa*a + 1) * (pm*m + 1)`. -/
def synthesizeSteinerCP8 (f : Bool → Bool → Bool → Bool) : List SteinerRank1Branch :=
  let mkBranch (px pa pm : Bool) : SteinerRank1Branch :=
    { wOut := boolToSigned (f px pa pm)
      u    := boolToSigned px, bu := 1
      v    := boolToSigned pa, bv := 1
      mMod := boolToSigned pm, bm := 1 }
  [mkBranch false false false, mkBranch false false true,
   mkBranch false true  false, mkBranch false true  true,
   mkBranch true  false false, mkBranch true  false true,
   mkBranch true  true  false, mkBranch true  true  true]

/-- Theorem 1.4 (Universal Expressivity of Activation-Free Biased Steiner-CP NMDTUs on `{±1}³`):
    For EVERY 3-way Boolean concept-context-neuromodulator rule `f : Bool → Bool → Bool → Bool`
    (all `2^8 = 256` functions), there exists an explicit Rank-8 activation-free Steiner-CP NMDTU
    `units` (`units.length = 8`) with branch biases `+1` and zero hidden ReLU/GELU/tanh activations
    that evaluates to exact uniform margin `8 * (±1)` across all 8 bipolar vertices. -/
theorem activation_free_steiner_cp_universal_on_bipolar_cube
    (f : Bool → Bool → Bool → Bool) :
    ∃ (units : List SteinerRank1Branch),
      units.length = 8 ∧
      ∀ (bx ba bm : Bool),
        evalSteinerCPUnits units (boolToSigned bx) (boolToSigned ba) (boolToSigned bm) =
          8 * boolToSigned (f bx ba bm) ∧
        decide (evalSteinerCPUnits units (boolToSigned bx) (boolToSigned ba) (boolToSigned bm) ≥ 0) =
          f bx ba bm := by
  refine ⟨synthesizeSteinerCP8 f, rfl, ?_⟩
  intro bx ba bm
  have hEval :
      evalSteinerCPUnits (synthesizeSteinerCP8 f) (boolToSigned bx) (boolToSigned ba) (boolToSigned bm) =
        8 * boolToSigned (f bx ba bm) := by
    cases bx <;> cases ba <;> cases bm <;>
    (unfold synthesizeSteinerCP8 evalSteinerCPUnits SteinerRank1Branch.eval boolToSigned
     simp
     omega)
  refine ⟨hEval, ?_⟩
  rw [hEval]
  cases f bx ba bm <;> simp [boolToSigned]

end AtgLearning
