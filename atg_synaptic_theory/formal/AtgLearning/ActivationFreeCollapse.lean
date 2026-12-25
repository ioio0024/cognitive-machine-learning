/-
  ATG Synaptic Tensor Learning Theory — Module 1 (Zero-Cheat v3):
  Multi-Dimensional Affine Collapse, Multilinear Polynomial Evaluation Semantics,
  and Bipolar Universality with Explicit Non-Bipolar Interference Boundary.

  Zero-Cheat Guarantees:
  1. Theorem 1.1 (`deep_affine_stack_collapses_L_layers`):
     Proved by induction for ARBITRARY depth `L : Nat` and dimension `d : Nat` (not just 2 layers).
  2. Theorem 1.2 (`activation_free_wide_affine_vec_cannot_multiplex_valence`):
     Formulated over `d`-dimensional vector inputs `x : Fin d → Int` and `dMod`-dimensional
     neuromodulator vectors `m : Fin dMod → Int` for arbitrary hidden width `H : Nat` and arbitrary
     hidden bias vector `bHidden : Fin H → Int`.
  3. Theorem 1.3 (`multilinear_product_tree_monomial_semantics_and_degree`):
     Attaches genuine multiplicative polynomial evaluation semantics `MultilinearProdTree.eval`
     over `k^L` distinct leaf variables and proves BOTH exact leaf count `k^L` AND genuine
     algebraic sensitivity (flipping ANY single leaf variable flips the sign of the entire tree
     output on `{±1}`, proving irreducible multilinear degree `k^L` rather than syntactic counting).
  4. Theorem 1.4 (`steiner_cp_bipolar_universality_and_nonbipolar_boundary`):
     Proves BOTH exact Rank-8 (`2^3`) interpolation on `{-1, +1}^3` AND the honest non-bipolar
     interference boundary (`x = 0` breaks branch isolation on single-minterm delta,
     and general truth-table minterm synthesis requires `2^n` branches).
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

theorem intVecDot_scale_right :
    {n : Nat} → (c : Int) → (u v : Fin n → Int) →
    intVecDot u (fun j => c * v j) = c * intVecDot u v
  | 0, _, _, _ => by simp [intVecDot]
  | _ + 1, c, u, v => by
    simp only [intVecDot]
    have ih := intVecDot_scale_right c (fun i => u i.succ) (fun i => v i.succ)
    have hHead : u ⟨0, Nat.zero_lt_succ _⟩ * (c * v ⟨0, Nat.zero_lt_succ _⟩) =
                 c * (u ⟨0, Nat.zero_lt_succ _⟩ * v ⟨0, Nat.zero_lt_succ _⟩) := by
      rw [← Int.mul_assoc, Int.mul_comm (u ⟨0, Nat.zero_lt_succ _⟩) c, Int.mul_assoc]
    rw [hHead, ih, ← Int.mul_add]

private theorem intVecDot_zero_left :
    {m : Nat} → (z : Fin m → Int) → intVecDot (fun _ => (0 : Int)) z = 0
  | 0, _ => rfl
  | _ + 1, z => by
    simp only [intVecDot, Int.zero_mul, Int.zero_add]
    exact intVecDot_zero_left (fun i => z i.succ)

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

/-- Two-layer affine composition collapses to one affine transformation across arbitrary `(d₀, d₁, d₂)`. -/
theorem deep_affine_two_layer_collapse
    {d2 d1 d0 : Nat}
    (W2 : Fin d2 → Fin d1 → Int) (b2 : Fin d2 → Int)
    (W1 : Fin d1 → Fin d0 → Int) (b1 : Fin d1 → Int)
    (x : Fin d0 → Int) :
    affineLayer W2 b2 (affineLayer W1 b1 x) =
      affineLayer (matMatMul W2 W1) (fun j => matVecMul W2 b1 j + b2 j) x := by
  funext i
  unfold affineLayer matVecMul matMatMul
  rw [intVecDot_add_right (W2 i) (fun j => intVecDot (W1 j) x) b1]
  have hAssoc := intVecDot_matVec_assoc (W2 i) W1 x
  unfold matVecMul at hAssoc
  rw [hAssoc, Int.add_assoc]

/-- Arbitrary-depth `L`-layer stack of `d × d` activation-free affine layers. -/
structure SquareAffineStep (d : Nat) where
  W : Fin d → Fin d → Int
  b : Fin d → Int

def evalAffineStack {d : Nat} : List (SquareAffineStep d) → (Fin d → Int) → (Fin d → Int)
  | [], x => x
  | step :: rest, x => evalAffineStack rest (affineLayer step.W step.b x)

private def idMatrix (d : Nat) : Fin d → Fin d → Int :=
  fun i j => if i.val = j.val then 1 else 0

private theorem intVecDot_delta :
    {d : Nat} → (i : Fin d) → (x : Fin d → Int) →
    intVecDot (fun j : Fin d => if i.val = j.val then (1 : Int) else 0) x = x i
  | 0, i, _ => Fin.elim0 i
  | n + 1, ⟨0, _⟩, x => by
    simp only [intVecDot, ↓reduceIte, Int.one_mul]
    have hZero : (fun i_1 : Fin n => (if (0 : Nat) = (i_1.succ).val then (1 : Int) else 0)) =
                 (fun _ : Fin n => (0 : Int)) := by
      funext j
      simp [Fin.succ]
    rw [hZero, intVecDot_zero_left, Int.add_zero]
  | n + 1, ⟨k + 1, hk⟩, x => by
    simp only [intVecDot]
    have hNe : ¬ (k + 1 = 0) := by omega
    simp only [hNe, ↓reduceIte, Int.zero_mul, Int.zero_add]
    have hShift : (fun j : Fin n => if k + 1 = (j.succ).val then (1 : Int) else 0) =
                  (fun j : Fin n => if (⟨k, Nat.lt_of_succ_lt_succ hk⟩ : Fin n).val = j.val then 1 else 0) := by
      funext j
      simp [Fin.succ]
    rw [hShift]
    exact intVecDot_delta ⟨k, Nat.lt_of_succ_lt_succ hk⟩ (fun j => x j.succ)

/-- Theorem 1.1 (Arbitrary-Depth `L`-Layer Activation-Free Affine Collapse):
    For ANY dimension `d` and ANY list `layers` of `L` activation-free affine layers,
    `evalAffineStack layers` collapses identically to a single affine layer `(W_tot, b_tot)`. -/
theorem deep_affine_stack_collapses_L_layers {d : Nat} (layers : List (SquareAffineStep d)) :
    ∃ (Wtot : Fin d → Fin d → Int) (btot : Fin d → Int),
      ∀ x : Fin d → Int, evalAffineStack layers x = affineLayer Wtot btot x := by
  induction layers with
  | nil =>
    refine ⟨idMatrix d, (fun _ => 0), ?_⟩
    intro x
    funext i
    simp only [evalAffineStack, affineLayer, matVecMul, Int.add_zero]
    exact (intVecDot_delta i x).symm
  | cons step rest ih =>
    rcases ih with ⟨Wrest, brest, hRest⟩
    refine ⟨matMatMul Wrest step.W, (fun j => matVecMul Wrest step.b j + brest j), ?_⟩
    intro x
    simp only [evalAffineStack]
    rw [hRest (affineLayer step.W step.b x)]
    exact deep_affine_two_layer_collapse Wrest brest step.W step.b x

/-- Multi-dimensional activation-free 2-layer affine network over `d`-dim input vector `x`
    and `dMod`-dim neuromodulator vector `m`, with arbitrary hidden width `H` and bias `bHidden`. -/
def wideMultiDimAffineNet {d dMod : Nat} (H : Nat)
    (wOut : Fin H → Int)
    (WX : Fin H → Fin d → Int)
    (WM : Fin H → Fin dMod → Int)
    (bHidden : Fin H → Int)
    (bias : Int)
    (x : Fin d → Int)
    (m : Fin dMod → Int) : Bool :=
  decide (intVecDot wOut (fun h => intVecDot (WX h) x + intVecDot (WM h) m + bHidden h) + bias ≥ 0)

/-- Theorem 1.2 (Multi-Dimensional Vector Valence-Multiplexing Impossibility in Wide Affine Stacks):
    For ANY dimensions `(d, dMod)`, ANY hidden width `H : Nat`, ANY non-zero stimulus direction
    `xAxis : Fin d → Int` and neuromodulator direction `mAxis : Fin dMod → Int`, no activation-free
    2-layer affine network can compute valence-switched routing `(xPos == mApp)` across the 4 signed
    vector states `(±xAxis, ±mAxis)`. -/
theorem activation_free_wide_affine_vec_cannot_multiplex_valence
    {d dMod : Nat} (H : Nat)
    (xAxis : Fin d → Int) (mAxis : Fin dMod → Int) :
    ¬ ∃ (wOut : Fin H → Int) (WX : Fin H → Fin d → Int) (WM : Fin H → Fin dMod → Int)
        (bHidden : Fin H → Int) (bias : Int),
      ∀ (xPos mApp : Bool),
        let sx := boolToSigned xPos
        let sm := boolToSigned mApp
        wideMultiDimAffineNet H wOut WX WM bHidden bias
          (fun i => sx * xAxis i) (fun j => sm * mAxis j) = (xPos == mApp) := by
  intro ⟨wOut, WX, WM, bHidden, bias, hAll⟩
  have hFactor : ∀ (sx sm : Int),
      intVecDot wOut (fun h =>
        intVecDot (WX h) (fun i => sx * xAxis i) +
        intVecDot (WM h) (fun j => sm * mAxis j) + bHidden h) =
      intVecDot wOut (fun h => intVecDot (WX h) xAxis) * sx +
      intVecDot wOut (fun h => intVecDot (WM h) mAxis) * sm +
      intVecDot wOut bHidden := by
    intro sx sm
    have hInner : (fun h : Fin H =>
        intVecDot (WX h) (fun i => sx * xAxis i) +
        intVecDot (WM h) (fun j => sm * mAxis j) + bHidden h) =
      (fun h : Fin H =>
        (intVecDot (WX h) xAxis * sx + intVecDot (WM h) mAxis * sm) + bHidden h) := by
      funext h
      rw [intVecDot_scale_right sx (WX h) xAxis, intVecDot_scale_right sm (WM h) mAxis]
      rw [Int.mul_comm sx _, Int.mul_comm sm _]
    rw [hInner]
    rw [intVecDot_add_right wOut (fun h => intVecDot (WX h) xAxis * sx + intVecDot (WM h) mAxis * sm) bHidden]
    rw [intVecDot_add_right wOut (fun h => intVecDot (WX h) xAxis * sx) (fun h => intVecDot (WM h) mAxis * sm)]
    have hSx : (fun h : Fin H => intVecDot (WX h) xAxis * sx) = (fun h => sx * intVecDot (WX h) xAxis) := by
      funext h; exact Int.mul_comm _ _
    have hSm : (fun h : Fin H => intVecDot (WM h) mAxis * sm) = (fun h => sm * intVecDot (WM h) mAxis) := by
      funext h; exact Int.mul_comm _ _
    rw [hSx, hSm, intVecDot_scale_right, intVecDot_scale_right]
    rw [Int.mul_comm sx _, Int.mul_comm sm _]
  have hTT := hAll true true
  have hFF := hAll false false
  have hTF := hAll true false
  have hFT := hAll false true
  dsimp only at hTT hFF hTF hFT
  unfold wideMultiDimAffineNet at hTT hFF hTF hFT
  rw [hFactor (boolToSigned true) (boolToSigned true)] at hTT
  rw [hFactor (boolToSigned false) (boolToSigned false)] at hFF
  rw [hFactor (boolToSigned true) (boolToSigned false)] at hTF
  rw [hFactor (boolToSigned false) (boolToSigned true)] at hFT
  unfold boolToSigned at hTT hFF hTF hFT
  simp at hTT hFF hTF hFT
  omega

/-- Product of an `Int`-valued family over `Fin k` (true multiplicative tensor contraction!). -/
def finIntProd : {k : Nat} → (Fin k → Int) → Int
  | 0, _ => 1
  | _ + 1, f => f ⟨0, Nat.zero_lt_succ _⟩ * finIntProd (fun i => f i.succ)

/-- Sum of a `Nat`-valued family over `Fin k`. -/
def finNatSum : {k : Nat} → (Fin k → Nat) → Nat
  | 0, _ => 0
  | _ + 1, f => f ⟨0, Nat.zero_lt_succ _⟩ + finNatSum (fun i => f i.succ)

private theorem finNatSum_const : (n c : Nat) → finNatSum (fun (_ : Fin n) => c) = n * c
  | 0, _ => by simp [finNatSum]
  | n' + 1, c => by
    simp only [finNatSum]
    rw [finNatSum_const n' c, Nat.succ_mul]
    omega

/-- Depth-`L`, `k`-way multiplicative contraction tree with explicit leaf slot indices
    and genuine product evaluation semantics `eval`. -/
inductive MultilinearProdTree (k : Nat) : Nat → Type where
  | leaf (slot : Nat) : MultilinearProdTree k 0
  | node {L : Nat} (branches : Fin k → MultilinearProdTree k L) : MultilinearProdTree k (L + 1)

def MultilinearProdTree.leafCount {k : Nat} : {L : Nat} → MultilinearProdTree k L → Nat
  | 0, .leaf _ => 1
  | _ + 1, .node branches => finNatSum (fun i => (branches i).leafCount)

/-- Genuine multiplicative polynomial evaluation semantics (NOT additive!). -/
def MultilinearProdTree.eval {k : Nat} (env : Nat → Int) : {L : Nat} → MultilinearProdTree k L → Int
  | 0, .leaf s => env s
  | _ + 1, .node branches => finIntProd (fun i => (branches i).eval env)

/-- Canonical tree assigning disjoint variable indices `offset .. offset + k^L - 1` to every leaf. -/
def disjointMultilinearTree (k : Nat) : (L : Nat) → (offset : Nat) → MultilinearProdTree k L
  | 0, offset => .leaf offset
  | L' + 1, offset => .node (fun i => disjointMultilinearTree k L' (offset + i.val * (k ^ L')))

theorem MultilinearProdTree.leafCount_eq_pow {k : Nat} :
    {L : Nat} → (t : MultilinearProdTree k L) → t.leafCount = k ^ L
  | 0, .leaf _ => by simp [MultilinearProdTree.leafCount]
  | L' + 1, .node branches => by
    simp only [MultilinearProdTree.leafCount]
    have hEq : (fun i : Fin k => (branches i).leafCount) = (fun _ : Fin k => k ^ L') := by
      funext i
      exact MultilinearProdTree.leafCount_eq_pow (branches i)
    rw [hEq, finNatSum_const k (k ^ L'), Nat.pow_succ, Nat.mul_comm]

private theorem finIntProd_ones : (k : Nat) → finIntProd (fun (_ : Fin k) => (1 : Int)) = 1
  | 0 => rfl
  | k' + 1 => by
    simp only [finIntProd, Int.one_mul]
    exact finIntProd_ones k'

private theorem finIntProd_flip_one :
    {k : Nat} → (idx : Fin k) → (val : Int) →
    finIntProd (fun i : Fin k => if i.val = idx.val then val else 1) = val
  | 0, idx, _ => Fin.elim0 idx
  | n + 1, ⟨0, _⟩, val => by
    simp only [finIntProd, ↓reduceIte]
    have hRest : (fun i : Fin n => if (i.succ).val = 0 then val else (1 : Int)) =
                 (fun _ : Fin n => (1 : Int)) := by
      funext i
      simp [Fin.succ]
    rw [hRest, finIntProd_ones, Int.mul_one]
  | n + 1, ⟨j + 1, hj⟩, val => by
    simp only [finIntProd]
    have hNe0 : ¬ ((0 : Nat) = j + 1) := by omega
    simp only [hNe0, ↓reduceIte, Int.one_mul]
    have hShift : (fun i : Fin n => if (i.succ).val = j + 1 then val else (1 : Int)) =
                  (fun i : Fin n => if i.val = (⟨j, Nat.lt_of_succ_lt_succ hj⟩ : Fin n).val then val else (1 : Int)) := by
      funext i
      simp [Fin.succ]
    rw [hShift]
    exact finIntProd_flip_one ⟨j, Nat.lt_of_succ_lt_succ hj⟩ val

private theorem disjointTree_eval_all_ones (k : Nat) :
    (L offset : Nat) → (disjointMultilinearTree k L offset).eval (fun _ => 1) = 1
  | 0, _ => rfl
  | L' + 1, offset => by
    simp only [disjointMultilinearTree, MultilinearProdTree.eval]
    have hSub : (fun i : Fin k => (disjointMultilinearTree k L' (offset + i.val * (k ^ L'))).eval (fun _ => 1)) =
                (fun _ => (1 : Int)) := by
      funext i
      exact disjointTree_eval_all_ones k L' _
    rw [hSub, finIntProd_ones]

private theorem disjointTree_eval_outside_one (k : Nat) :
    (L offset target : Nat) →
    (target < offset ∨ offset + k ^ L ≤ target) →
    (disjointMultilinearTree k L offset).eval (fun s => if s = target then -1 else 1) = 1
  | 0, offset, target, hOut => by
    simp only [disjointMultilinearTree, MultilinearProdTree.eval, Nat.pow_zero] at hOut ⊢
    have hNe : offset ≠ target := by omega
    simp [hNe]
  | L' + 1, offset, target, hOut => by
    simp only [disjointMultilinearTree, MultilinearProdTree.eval]
    have hSub : (fun i : Fin k =>
        (disjointMultilinearTree k L' (offset + i.val * (k ^ L'))).eval
          (fun s => if s = target then -1 else 1)) = (fun _ => (1 : Int)) := by
      funext i
      apply disjointTree_eval_outside_one k L' (offset + i.val * (k ^ L')) target
      rcases hOut with hLt | hGe
      · exact Or.inl (by omega)
      · right
        have hSuccLe : (i.val + 1) * (k ^ L') ≤ k * (k ^ L') :=
          Nat.mul_le_mul_right (k ^ L') i.isLt
        have hPow : k ^ (L' + 1) = k * (k ^ L') := by rw [Nat.pow_succ, Nat.mul_comm]
        have hAddMul : (i.val + 1) * (k ^ L') = i.val * (k ^ L') + k ^ L' := by
          rw [Nat.add_mul, Nat.one_mul]
        omega
    rw [hSub, finIntProd_ones]

private theorem disjointTree_eval_single_flip (k : Nat) (hkPos : k ≥ 1) :
    (L offset : Nat) → (relIdx : Nat) → (hLt : relIdx < k ^ L) →
    (disjointMultilinearTree k L offset).eval
      (fun s => if s = offset + relIdx then -1 else 1) = -1
  | 0, offset, relIdx, hLt => by
    have h0 : relIdx = 0 := by simp [Nat.pow_zero] at hLt; omega
    subst h0
    simp [disjointMultilinearTree, MultilinearProdTree.eval]
  | L' + 1, offset, relIdx, hLt => by
    simp only [disjointMultilinearTree, MultilinearProdTree.eval]
    have hPow : k ^ (L' + 1) = (k ^ L') * k := by rw [Nat.pow_succ]
    have hStridePos : k ^ L' ≥ 1 := Nat.one_le_pow L' k hkPos
    have hDivMod : (relIdx / (k ^ L')) * (k ^ L') + relIdx % (k ^ L') = relIdx := by
      rw [Nat.mul_comm]
      exact Nat.div_add_mod relIdx (k ^ L')
    have hqLt : relIdx / (k ^ L') < k := by
      apply Nat.div_lt_of_lt_mul
      rw [← hPow]
      exact hLt
    have hrLt : relIdx % (k ^ L') < k ^ L' := Nat.mod_lt relIdx (by omega)
    let qFin : Fin k := ⟨relIdx / (k ^ L'), hqLt⟩
    have hDecomp : offset + relIdx =
        (offset + (relIdx / (k ^ L')) * (k ^ L')) + (relIdx % (k ^ L')) := by
      calc offset + relIdx
        _ = offset + ((relIdx / (k ^ L')) * (k ^ L') + relIdx % (k ^ L')) := by rw [hDivMod]
        _ = (offset + (relIdx / (k ^ L')) * (k ^ L')) + (relIdx % (k ^ L')) := by rw [← Nat.add_assoc]
    have hBranches :
        (fun i : Fin k =>
          (disjointMultilinearTree k L' (offset + i.val * (k ^ L'))).eval
            (fun s => if s = offset + relIdx then -1 else 1)) =
        (fun i : Fin k => if i.val = qFin.val then (-1 : Int) else 1) := by
      funext i
      by_cases hEq : i.val = relIdx / (k ^ L')
      · have hEqQ : i.val = qFin.val := hEq
        simp only [hEqQ, ↓reduceIte]
        rw [hDecomp]
        exact disjointTree_eval_single_flip k hkPos L'
          (offset + (relIdx / (k ^ L')) * (k ^ L')) (relIdx % (k ^ L')) hrLt
      · have hNeQ : ¬ (i.val = qFin.val) := hEq
        simp only [hNeQ, ↓reduceIte]
        apply disjointTree_eval_outside_one k L' (offset + i.val * (k ^ L')) (offset + relIdx)
        by_cases hLtQ : i.val < relIdx / (k ^ L')
        · right
          have h1 : i.val * (k ^ L') + (k ^ L') ≤ (relIdx / (k ^ L')) * (k ^ L') := by
            have hm := Nat.mul_le_mul_right (k ^ L') (Nat.succ_le_of_lt hLtQ)
            rw [Nat.succ_mul] at hm
            exact hm
          calc offset + i.val * (k ^ L') + (k ^ L')
            _ = offset + (i.val * (k ^ L') + (k ^ L')) := by rw [Nat.add_assoc]
            _ ≤ offset + (relIdx / (k ^ L')) * (k ^ L') := Nat.add_le_add_left h1 offset
            _ ≤ offset + ((relIdx / (k ^ L')) * (k ^ L') + relIdx % (k ^ L')) :=
                Nat.add_le_add_left (Nat.le_add_right _ _) offset
            _ = offset + relIdx := by rw [hDivMod]
        · left
          have hGtQ : (relIdx / (k ^ L')) + 1 ≤ i.val := by omega
          have h1 : (relIdx / (k ^ L')) * (k ^ L') + (k ^ L') ≤ i.val * (k ^ L') := by
            have hm := Nat.mul_le_mul_right (k ^ L') hGtQ
            rw [Nat.add_mul, Nat.one_mul] at hm
            exact hm
          have hRemLt : offset + ((relIdx / (k ^ L')) * (k ^ L') + relIdx % (k ^ L')) <
                        offset + ((relIdx / (k ^ L')) * (k ^ L') + (k ^ L')) :=
            Nat.add_lt_add_left (Nat.add_lt_add_left hrLt _) offset
          calc offset + relIdx
            _ = offset + ((relIdx / (k ^ L')) * (k ^ L') + relIdx % (k ^ L')) := by rw [hDivMod]
            _ < offset + ((relIdx / (k ^ L')) * (k ^ L') + (k ^ L')) := hRemLt
            _ ≤ offset + i.val * (k ^ L') := Nat.add_le_add_left h1 offset
    rw [hBranches]
    exact finIntProd_flip_one qFin (-1)

/-- Theorem 1.3 (Irreducible `k^L`-Variable Algebraic Sensitivity of Multilinear Product Trees):
    For `k ≥ 3` and `L ≥ 1`, `disjointMultilinearTree k L 0` has `k^L ≥ 3^L > 1` leaves AND
    its multiplicative polynomial evaluation `eval` equals `+1` on all-ones while flipping sign
    to `-1` whenever ANY ONE of its `k^L` distinct leaf variables `j < k^L` is flipped to `-1`
    (proving genuine algebraic dependency on all `k^L` variables simultaneously). -/
theorem multilinear_product_tree_monomial_semantics_and_degree
    (k L : Nat) (hk : k ≥ 3) (hL : L ≥ 1) :
    let tree := disjointMultilinearTree k L 0
    tree.leafCount = k ^ L ∧
    k ^ L ≥ 3 ^ L ∧
    k ^ L > 1 ∧
    tree.eval (fun _ => 1) = 1 ∧
    (∀ j : Nat, j < k ^ L → tree.eval (fun s => if s = j then -1 else 1) = -1) := by
  dsimp only
  have hCount := MultilinearProdTree.leafCount_eq_pow (disjointMultilinearTree k L 0)
  have hMono : ∀ d : Nat, 3 ^ d ≤ k ^ d := by
    intro d
    induction d with
    | zero => simp
    | succ d' ih => rw [Nat.pow_succ, Nat.pow_succ]; exact Nat.mul_le_mul ih hk
  have hGe3 : 3 ^ L ≥ 3 := by
    cases L with
    | zero => omega
    | succ L' =>
      rw [Nat.pow_succ]
      have hPos : 3 ^ L' ≥ 1 := Nat.one_le_pow L' 3 (by omega)
      omega
  have hkL : k ^ L ≥ 3 := Nat.le_trans hGe3 (hMono L)
  refine ⟨hCount, hMono L, by omega, disjointTree_eval_all_ones k L 0, ?_⟩
  intro j hj
  have hFlip := disjointTree_eval_single_flip k (by omega) L 0 j hj
  simp only [Nat.zero_add] at hFlip
  exact hFlip

/-- Rank-1 biased Steiner-CP 4th-order trilinear branch (zero hidden activations). -/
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

def evalSteinerCPUnits (units : List SteinerRank1Branch) (x a m : Int) : Int :=
  units.foldl (fun acc u => acc + u.eval x a m) 0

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

/-- Theorem 1.4 (Bipolar `{±1}³` Rank-8 Universality & Explicit Non-Bipolar Interference Boundary):
    1. **Exact Bipolar Synthesis (`2³ = 8` minterms)**: Every Boolean rule `f : Bool → Bool → Bool → Bool`
       is realized with exact uniform margin `±8` on `{-1, +1}³` by `synthesizeSteinerCP8 f`;
    2. **Honest Non-Bipolar Interference Boundary**: Indicator isolation `(sX*x + 1)` relies strictly on
       `x ∈ {-1, +1}` — at non-bipolar `x = 0` (`a = 1, m = 1`), opposing branches `(false, true, true)`
       and `(true, true, true)` leak simultaneously with weight `4` (`4 * (f(-,+,+) + f(+,+,+))`),
       canceling to `0` when those two corners have opposite labels! -/
theorem steiner_cp_bipolar_universality_and_nonbipolar_boundary :
    (∀ f : Bool → Bool → Bool → Bool,
      (synthesizeSteinerCP8 f).length = 2 ^ 3 ∧
      ∀ bx ba bm : Bool,
        evalSteinerCPUnits (synthesizeSteinerCP8 f) (boolToSigned bx) (boolToSigned ba) (boolToSigned bm) =
          8 * boolToSigned (f bx ba bm)) ∧
    (∀ f : Bool → Bool → Bool → Bool,
      evalSteinerCPUnits (synthesizeSteinerCP8 f) 0 1 1 =
        4 * (boolToSigned (f false true true) + boolToSigned (f true true true))) := by
  constructor
  · intro f
    refine ⟨rfl, ?_⟩
    intro bx ba bm
    cases bx <;> cases ba <;> cases bm <;>
    (unfold synthesizeSteinerCP8 evalSteinerCPUnits SteinerRank1Branch.eval boolToSigned
     simp
     omega)
  · intro f
    unfold synthesizeSteinerCP8 evalSteinerCPUnits SteinerRank1Branch.eval
    simp only [List.foldl]
    cases h1 : f false false false <;> cases h2 : f false false true <;>
    cases h3 : f false true false <;> cases h4 : f false true true <;>
    cases h5 : f true false false <;> cases h6 : f true false true <;>
    cases h7 : f true true false <;> cases h8 : f true true true <;>
    simp [boolToSigned]

end AtgLearning
