# 第5部：Lean 4 による CF-ACA 第1段階の形式証明（機械検証）

**Toolchain:** `leanprover/lean4:v4.37.1`（外部ライブラリ依存ゼロ、`0 sorry`、独自公理ゼロ）

## 1. なぜ第1段階の数理機構を形式証明したのか

新しい機械学習理論や損失関数を提案する際、自然言語や紙上の数式展開だけでは「損失関数を最小化した極限（$\mathcal{L} = 0$）で本当に目的の概念獲得（$f = f^*$）が一意に保証されるのか」「不要な仮定や、逆に欠落している必要条件はないか」が見落とされやすい。

`formal/` ディレクトリでは、第4部で提案した **CF-ACA（因果因数分解型・能動認知アーキテクチャ）** の4つの基礎機構を Lean 4 の依存型理論上に定式化し、全16定理を `sorry` および独自公理（custom axioms）なしで機械検証した。さらに形式化の過程で、当初想定していた商空間同値仮定を不要にする**「単一アンカー＋反事実介入による最小必要十分識別定理（Theorem 2.4a–c）」**が導出された。

---

## 2. 再現・検証コマンド

```bash
cd formal
lake build
.lake/build/bin/verify
```

`lake build` 実行時に `Verify.lean` 内の `#print axioms` がコンパイラによって評価され、すべての定理が `sorryAx` を一切含まないこと（半数以上の定理が古典論理公理すら不要な純粋構成的証明であること）が検査される。

---

## 3. 機械検証された全16定理の一覧と数理的意義

### Module 1: `CfAca/Potemkin.lean` ― ポチョムキン理解と観測学習（$\mathcal{L}_1$）の脆弱性

| 定理名 | 検証された主張 | 公理依存 |
| :--- | :--- | :--- |
| `no_potemkin_in_human_space` | キーストーン集合 $S$ が有効である人間の解釈空間 $\mathcal{F}_h$ 内では、ポチョムキン理解（キーストーン全問正解かつ $f \neq f^*$）は発生し得ない。 | なし（純粋構成的） |
| `potemkin_implies_outside_human_space` | モデル解釈 $f \in \mathcal{F}_l$ がポチョムキン理解を示すとき、$f \notin \mathcal{F}_h$ かつ $\mathcal{F}_l \neq \mathcal{F}_h$ が成立する（Mancoridis et al., ICML 2025 のベンチマーク無効化系の形式証明）。 | なし（純粋構成的） |
| `observational_erm_admits_potemkin` | 教科書・キーストーン分布上で表層特徴 `cue` が真の規則 `rule` と共起しているとき、因果構造を無視する表層ショートカット学習器はキーストーン誤差ゼロを達成しながら、非定型応用事例 $(g_0, x_0)$ で確実にポチョムキン理解を起こす。 | なし（純粋構成的） |

### Module 2: `CfAca/Factorization.lean` ― 因数分解・サイクル整合性・最小必要十分識別定理

| 定理名 | 検証された主張 | 公理依存 |
| :--- | :--- | :--- |
| `cycle_coherent_eliminates_incoherence` | 生成―分類サイクル整合性（$\mathcal{L}_{\text{cycle}} = 0$）を満たすモデルは、自己不整合（Incoherence）が恒等的にゼロとなり、正例生成と反例生成が単射的に分離される。 | なし（純粋構成的） |
| `cycle_coherence_alone_insufficient` | **【推論モデルの限界定理】** キーストーン誤差ゼロかつサイクル整合性ゼロ（自己不整合ゼロ）を同時に満たしていても、反事実介入不変性を欠く場合はポチョムキン理解を起こすモデルが存在する（`o3-mini` や `DeepSeek-R1` で自己不整合が `0.03〜0.04` に下がってもポチョムキン率が `0.50〜0.66` 残る現象の数理的証明）。 | なし（純粋構成的） |
| `cf_aca_structural_coverage_eliminates_potemkin` | 各構造状態 $g \in G$ に少なくとも1つのキーストーン例が存在し、かつ表層介入不変性（`SurfaceInvariant`）を満たせば、全域 $G \times X$ で $f = f^*$ となりポチョムキン理解は消滅する。 | `Quot.sound`（関数外延性） |
| `cf_aca_single_anchor_identifiability` | **【単一アンカー反事実識別定理】** 非自明な概念 `rule` に対し、**たった1点の接地例 $(g_0, x_0)$ での一致**と、(1) 表層介入不変性（`SurfaceInvariant`）、(2) 反事実的因果感度（`CausallySensitive`）の計3条件のみで、別個の商空間仮定を置かずとも構造同値類が自動誘導され、全域 $G \times X$ で一意に `cls = GroundTruth rule`（ポチョムキン率 $= 0$）が確定する。 | `propext`, `Quot.sound` |
| `causal_sensitivity_necessary` | 上記3条件から `CausallySensitive` を外すと、定数崩壊解が許容され `GroundTruth` の識別に失敗する（必要性の証明）。 | なし（純粋構成的） |
| `single_anchor_necessary` | 上記3条件から単一アンカー接地を外すと、真理値が大域的に反転した `!rule` が許容され `GroundTruth` の識別に失敗する（必要性の証明）。 | `propext` |
| `quotient_symmetry_eliminates_reversal_curse` | 潜在商空間への射影 $\Phi$ が対称関係を同一代表元へ写像すれば（$\mathcal{L}_{\text{symmetry}} = 0$）、任意のデコーダにおいて Reversal Curse（$A=B \not\Rightarrow B=A$）が構造的に発生しない。 | なし（純粋構成的） |

### Module 3: `CfAca/Dendritic.lean` ― 点ニューロンの限界と二区画樹状突起ユニット（ABDPU）

| 定理名 | 検証された主張 | 公理依存 |
| :--- | :--- | :--- |
| `point_neuron_cannot_verify_prediction_match` | 単一のMcCulloch-Pitts型線形閾値点ニューロンでは、ボトムアップ基底入力とトップダウン尖端予測の双方向一致判定（`basal == apical`：正例一致と反例一致の双方での予測誤差ゼロ検出）を表現できない。 | 標準公理（`omega` 決定手続き） |
| `abdpu_computes_prediction_match` | 単一の二区画樹状突起予測ユニット（ABDPU）は双方向予測誤差一致判定を厳密に表現できる。 | なし（純粋構成的） |
| `abdpu_computes_bac_coincidence` | 同一のABDPU構造は Larkum (2013) のBAC発火（トップダウン仮説とボトムアップ証拠の論理積バースト）も単一素子で厳密に表現できる。 | なし（純粋構成的） |

### Module 4: `CfAca/MemoryHomeostasis.lean` ― 能動的忘却による記憶恒常性とメタ認知的棄却

| 定理名 | 検証された主張 | 公理依存 |
| :--- | :--- | :--- |
| `kv_cache_diverges` | 忘却を持たない逐語的KVキャッシュ（ステップあたり増分 $\delta \ge 1$）は、任意の有限容量上限 $C$ に対して有限ステップで必ず $C$ を突破して発散する。 | 標準公理（`omega`） |
| `active_forgetting_homeostatic_bound` | 有理忘却率 $\alpha = p/q \in (0, 1]$ とサプライズ上限 $B$ を持つ能動的忘却メモリ $M_{t+1} \le (1 - p/q) M_t + B$ は、**いかに文脈長 $t \to \infty$ が増大しても**常に定数上界 $M_t \le \max(M_0, \frac{q}{p}B)$ 内に収まる。 | `propext` |
| `metacognitive_gate_soundness` | メタ認知ゲートが出力を許可した回答は必ず自由エネルギー収束（$F^* \le \tau_F$）かつ記憶不確実性閾値以下（$U_t \le \tau_U$）を満たし、未収束時は概念未理解の申告、記憶不確実時は外部資料再参照へ厳密に分岐する。 | 標準公理（`omega`） |

---

## 4. 形式証明から得られた理論的発見

今回の形式化によって得られた最大の知見は、**Theorem 2.2 と Theorem 2.4a–c の対比**にある。

1. **なぜ「推論（CoT）の強化」だけではポチョムキン理解が消えないのか（Theorem 2.2）**：
   モデル内部の論理整合性（`CycleCoherent`）を極限まで高めても、表層表現への介入不変性（$\mathcal{L}_2$）が拘束されていなければ、「自分の誤ったショートカット規則に対して首尾一貫した生成と判定を行うポチョムキンモデル」が数学的な不動点として生き残る。
2. **最小必要十分条件の確定（Theorem 2.4a–c）**：
   逆に、構造 $G$ と表層 $X$ を分離したうえで **(i) 単一の接地アンカー、(ii) 表層介入不変性、(iii) 反事実的因果感度** の3つを課すと、追加の商空間仮定なしに真の概念 $f^*$ が全域で一意に識別され、かつ3条件のうちどれか1つでも欠けると反例が生じる（冗長な項が一切ない最小構成である）ことが機械的に保証された。
