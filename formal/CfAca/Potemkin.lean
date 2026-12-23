/-
  CF-ACA Formal Verification — Module 1: Potemkin Understanding & Observational (L1) Vulnerability
  Formalizes Definition 2.1 and Benchmark Validity Corollary of Mancoridis, Weeks, Vafa, &
  Mullainathan (ICML 2025, arXiv:2506.21521) and proves why pure observational (L1) keystone
  risk minimization admits Potemkin shortcut solutions.
-/

namespace CfAca

/-- An interpretation of a concept over domain `α` maps each instance to validity (`Bool`). -/
abbrev Interpretation (α : Type u) := α → Bool

/-- `f` and `fStar` agree on every instance belonging to keystone set `S`. -/
def AgreesOn {α : Type u} (S : α → Prop) (f fStar : Interpretation α) : Prop :=
  ∀ x, S x → f x = fStar x

/-- `S` is a valid keystone set for hypothesis space `F_h` with respect to ground truth `fStar`
    if matching `fStar` on `S` uniquely pins down `f = fStar` within `F_h`. -/
def IsKeystoneFor {α : Type u}
    (F_h : Interpretation α → Prop) (S : α → Prop) (fStar : Interpretation α) : Prop :=
  ∀ f, F_h f → AgreesOn S f fStar → f = fStar

/-- Definition 2.1 (Mancoridis et al., 2025): `f` exhibits Potemkin understanding if it
    passes all keystone items in `S` yet diverges from `fStar` on at least one instance. -/
def HasPotemkinUnderstanding {α : Type u}
    (S : α → Prop) (f fStar : Interpretation α) : Prop :=
  AgreesOn S f fStar ∧ ∃ x, f x ≠ fStar x

/-- Any specific witness `x` where `f x ≠ fStar x` despite `AgreesOn S f fStar` is a Potemkin. -/
def IsPotemkinInstance {α : Type u}
    (S : α → Prop) (f fStar : Interpretation α) (x : α) : Prop :=
  AgreesOn S f fStar ∧ f x ≠ fStar x

/-- Theorem 1.1: Within a structured human concept space `F_h` for which `S` is a valid
    keystone set, Potemkin understanding is impossible. -/
theorem no_potemkin_in_human_space {α : Type u}
    {F_h : Interpretation α → Prop} {S : α → Prop} {f fStar : Interpretation α}
    (hKey : IsKeystoneFor F_h S fStar) (hHuman : F_h f) :
    ¬ HasPotemkinUnderstanding S f fStar := by
  intro ⟨hAgree, x, hDiff⟩
  have hEq : f = fStar := hKey f hHuman hAgree
  rw [hEq] at hDiff
  exact hDiff rfl

/-- Theorem 1.2 (Benchmark Invalidity Corollary): If any model interpretation `f` in `F_l`
    exhibits Potemkin understanding on a human keystone set `S`, then `f ∉ F_h`, proving
    that the model hypothesis space `F_l` is misaligned with human interpretations `F_h`. -/
theorem potemkin_implies_outside_human_space {α : Type u}
    {F_h F_l : Interpretation α → Prop} {S : α → Prop} {f fStar : Interpretation α}
    (hKey : IsKeystoneFor F_h S fStar) (_hModel : F_l f)
    (hPot : HasPotemkinUnderstanding S f fStar) :
    ¬ F_h f ∧ (F_l ≠ F_h) := by
  have hNotHuman : ¬ F_h f := fun hH => no_potemkin_in_human_space hKey hH hPot
  refine ⟨hNotHuman, ?_⟩
  intro hSpaceEq
  rw [hSpaceEq] at _hModel
  exact hNotHuman _hModel

/-- Ground-truth concept over a factorized (Structural `G` × Surface `X`) domain depends
    solely on the causal/structural coordinate `g : G`. -/
def GroundTruth {G X : Type u} (rule : G → Bool) : Interpretation (G × X) :=
  fun p => rule p.1

/-- Observational textbook/keystone distribution where surface lexical cue `cue : X → Bool`
    co-occurs with true structural validity `rule : G → Bool`. -/
def CorrelatedKeystoneSet {G X : Type u} (rule : G → Bool) (cue : X → Bool) : (G × X) → Prop :=
  fun p => cue p.2 = rule p.1

/-- Pure surface-shortcut learner that ignores causal structure `G` and predicts via `cue`. -/
def SurfaceShortcut {G X : Type u} (cue : X → Bool) : Interpretation (G × X) :=
  fun p => cue p.2

/-- Theorem 1.3 (Existence of Potemkin Solutions under L1 Observational ERM):
    Whenever observational keystone training examples exhibit surface-cue correlation,
    a pure surface shortcut achieves zero keystone error (`AgreesOn`) yet exhibits
    Potemkin understanding whenever any non-canonical application instance `(g₀, x₀)` exists
    where surface cue and causal rule decouple. -/
theorem observational_erm_admits_potemkin {G X : Type u}
    (rule : G → Bool) (cue : X → Bool)
    (g₀ : G) (x₀ : X) (hDecouple : cue x₀ ≠ rule g₀) :
    HasPotemkinUnderstanding
      (CorrelatedKeystoneSet rule cue)
      (SurfaceShortcut cue)
      (GroundTruth rule) := by
  constructor
  · intro p hp
    exact hp
  · exact ⟨(g₀, x₀), hDecouple⟩

end CfAca
