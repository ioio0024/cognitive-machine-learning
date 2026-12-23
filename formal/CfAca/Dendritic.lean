/-
  CF-ACA Formal Verification — Module 3: Point-Neuron Insufficiency vs. Two-Compartment Dendritic Unit
  Formalizes `docs/02_neuroscience_vs_ann_cognition.md` & `docs/04_cognitive_ml_theory_proposal.md` Sec 3.1:
  1. Proves a single McCulloch-Pitts linear threshold point neuron cannot compute bidirectional
     apical-basal prediction match (`apical = basal`, zero prediction-error coincidence across
     both active and inactive states).
  2. Proves the Two-Compartment Apical-Basal Dendritic Predictive Unit (ABDPU) computes both
     Larkum BAC conjunctive burst (`apical = 1 ∧ basal = 1`) and prediction-error match (`apical = basal`)
     within a single unit.
-/

namespace CfAca

/-- Discrete binary compartment input (`0` or `1` encoded in `Int` for exact linear algebra). -/
def bitToInt (b : Bool) : Int :=
  if b then 1 else 0

/-- Classical McCulloch-Pitts / point-neuron linear threshold unit over two inputs. -/
def PointNeuron (wBasal wApical bias : Int) (basal apical : Bool) : Bool :=
  decide (wBasal * bitToInt basal + wApical * bitToInt apical + bias ≥ 0)

/-- Bidirectional prediction-match target: fires `true` iff bottom-up basal evidence matches
    top-down apical prediction (`basal == apical`, i.e., zero prediction error). -/
def PredictionMatch (basal apical : Bool) : Bool :=
  basal == apical

/-- Theorem 3.1 (Point-Neuron Linear Inseparability of Apical-Basal Prediction Match):
    No single linear threshold point neuron can verify whether bottom-up sensory evidence
    matches top-down conceptual prediction across both positive `(true, true)` and
    negative `(false, false)` states. -/
theorem point_neuron_cannot_verify_prediction_match :
    ¬ ∃ (wB wA bias : Int), ∀ (b a : Bool), PointNeuron wB wA bias b a = PredictionMatch b a := by
  intro ⟨wB, wA, bias, hAll⟩
  have h00 := hAll false false
  have h11 := hAll true true
  have h10 := hAll true false
  have h01 := hAll false true
  unfold PointNeuron PredictionMatch bitToInt at h00 h11 h10 h01
  simp at h00 h11 h10 h01
  omega

/-- Two-Compartment Apical-Basal Dendritic Predictive Unit (ABDPU):
    Combines basal feedforward current `b`, apical top-down prediction `a`, precision-weighted
    residual prediction error `|b - a|`, and multiplicative NMDA/BAC coincidence `b * a`. -/
structure ABDPU where
  wError : Int
  wBac   : Int
  bias   : Int

/-- Evaluation of a single ABDPU cell. -/
def ABDPU.eval (cell : ABDPU) (basal apical : Bool) : Bool :=
  let b := bitToInt basal
  let a := bitToInt apical
  let predErrSq := (b - a) * (b - a)
  let bacCoincidence := b * a
  decide (cell.wError * predErrSq + cell.wBac * bacCoincidence + cell.bias ≥ 0)

/-- Theorem 3.2a: A single ABDPU cell exactly computes bidirectional prediction-error matching
    (`basal == apical`). -/
theorem abdpu_computes_prediction_match :
    ∃ (cell : ABDPU), ∀ (b a : Bool), cell.eval b a = PredictionMatch b a := by
  refine ⟨{ wError := -2, wBac := 0, bias := 1 }, ?_⟩
  intro b a
  cases b <;> cases a <;> rfl

/-- Theorem 3.2b: A single ABDPU cell also computes Larkum's BAC firing coincidence burst
    (`basal && apical`, top-down hypothesis confirmed by bottom-up sensory evidence). -/
theorem abdpu_computes_bac_coincidence :
    ∃ (cell : ABDPU), ∀ (b a : Bool), cell.eval b a = (b && a) := by
  refine ⟨{ wError := 0, wBac := 2, bias := -1 }, ?_⟩
  intro b a
  cases b <;> cases a <;> rfl

end CfAca
