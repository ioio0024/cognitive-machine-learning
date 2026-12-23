# 第4部：新AI理論提案 ― CF-ACA（因果因数分解型・能動認知アーキテクチャ）

**Causal-Factorized Active Cognitive Architecture (CF-ACA)**

第1部〜第3部の調査から明らかになった通り、ポチョムキン理解とコンテキスト制限は別個の問題ではなく、**「受動的な観測トークン列の尤度最大化（$\mathcal{L}_1$）と無差別な逐語的記憶（KVキャッシュ）」**という現行パラダイムの表裏一体の欠陥である。本章では、Transformerや従来の点ニューロン逆伝播の延長ではなく、脳神経生理学と因果・変分推論および多重線形テンソル幾何の数理からフラットに再設計した新たな機械学習理論 **CF-ACA** を提案する。

---

## 1. 理論の5つの基本公理（First-Principles Axioms）

1. **公理1（構造と感覚の因数分解公理）**：
   知能の内部表現は、具体例や表面トークンに依存しない**抽象的関係・因果構造 $\mathbf{g} \in \mathcal{G}$**（嗅内皮質・皮質コラムの座標系に相当）と、個別事例の**感覚・表層内容 $\mathbf{x} \in \mathcal{X}$** に因数分解されなければならない（Tolman-Eichenbaum / Thousand Brains原理）。
2. **公理2（介入・タスク横断同値性公理）**：
   「概念 $c$ を理解している」とは、単一の潜在因果構造 $\mathbf{z}_c = (\mathbf{g}_c, \theta_c)$ から、定義・分類・生成・反事実編集のすべてのタスク演算子が**可換（Commutative）かつ自己整合的**に導出される商空間上の不変性として定義される（ポチョムキン理解の排除）。
3. **公理3（二区画予測照合・神経修飾テンソル多重化と動的緩和公理）**：
   基本計算素子は2階行列アフィン変換の点ニューロンではなく、ボトムアップ証拠（基底区画）・トップダウン予測（尖端区画）・神経修飾評価ベクトル $\mathbf{m}$（快・不快・報酬・不確実性精度）を乗算的に結合する**4階多重線形テンソル素子（ABDPU / NMDTU）**とし、推論は自由エネルギー $\mathcal{F}$ の局所動的緩和として実行される（Larkum / Bargmann / 予測符号化原理）。
4. **公理4（予測誤差分節化と能動的忘却公理）**：
   記憶の目的は過去の逐語的保存ではなく未来の変分自由エネルギー最小化である。連続入力は予測誤差スパイクによって離散エピソードに分節化され、記憶書き込みは常に**能動的忘却（Retention正則化と睡眠恒常性ダウンスケーリング）**と対になって実行される（EST / CLS / Rac1 / SHY原理）。
5. **公理5（メタ認知的不確実性と認識的棄却公理）**：
   システムは一次推論状態だけでなくその事後分散（不確実性 $\Sigma = \Pi^{-1}$）を明示的に追跡し、自由エネルギーが閾値以下に収束しない場合は流暢な補間出力を抑制して**「理解不能／情報不足／外部介入（質問・検索）要求」**を出力しなければならない（rlPFC / 能動的推論原理）。

---

## 2. アーキテクチャ全体像

```mermaid
flowchart TB
    Input["外部入力ストリーム / 対話・資料 o_t"] --> Basal["4階神経修飾テンソル皮質層 (ABDPU / NMDTU)<br/>基底区画: ボトムアップ感覚証拠 b_t"]
    TopDown["抽象世界モデル (構造 g × 内容 x)"] --> Apical["4階神経修飾テンソル皮質層 (ABDPU / NMDTU)<br/>尖端区画: トップダウン予測・概念仮説 a_t"]
    Neuromod["神経修飾・報酬情動系 m_t<br/>(DA: 快・報酬 / 5-HT: 不快・罰回避 / ACh・NE: 精度 Π_t)"] --> Err["Steiner-CP 3重線形縮約 & 予測誤差<br/>ε_t = Π_t(m_t) (b_t - μ(a_t, m_t))"]
    Basal --> Err
    Apical --> Err

    Err -->|"動的緩和 ∂F/∂z = 0"| TopDown
    Err -->|"サプライズ ||ε_t|| > τ_event (イベント境界)"| Hippo["Tier 2: 海馬高速エピソード記憶 M_epi<br/>(サプライズ駆動Fast-Weight + 能動的忘却ゲート α_t)"]
    Err -->|"低サプライズ (予測通り)"| WorkBuf["Tier 1: 有界ワーキングバッファ W_local<br/>(θ-γ 局所窓: 表現崩壊の防止)"]

    WorkBuf <--> TopDown
    Hippo <-->|"連想補完・構造結合"| TopDown
    Hippo -->|"オフライン睡眠リプレイ & SHY重み正規化"| Neo["Tier 3: 新皮質構造スキーマ Θ_sem<br/>(不変因果グラフ・Gistの長期統合)"]
    Neo --> TopDown

    Err --> Meta["メタ認知モニタ (rlPFC相当)<br/>事後分散 Σ_t & 残差自由エネルギー F* 監視"]
    Meta -->|"F* ≤ τ_conf (収束)"| ActOut["整合的出力生成 (定義・分類・編集すべて同一 z_c から導出)"]
    Meta -->|"F* > τ_conf (未収束 / 高不確実性)"| Epistemic["認識的棄却・質問・外部資料再参照 (ハルシネーション遮断)"]
```

---

## 3. 数理定式化

### 3.1 基本素子：二区画樹状突起・神経修飾4階テンソル素子（ABDPU / NMDTU）

従来の点ニューロン $\mathbf{h}^{(\ell)} = \sigma(W^{(\ell)} \mathbf{h}^{(\ell-1)} + \mathbf{b}^{(\ell)})$（2階行列アフィン代数）を廃し、大脳皮質第5層錐体細胞の基底（Basal）・尖端（Apical）二区画統合と、複数の神経修飾物質ベクトル $\mathbf{m}(t) = (m_{\text{DA}}, m_{\text{5-HT}}, m_{\text{ACh}}, m_{\text{NE}}, \dots)^\top \in \mathbb{R}^K$ による機能回路の動的再構成（Circuit Multiplexing；詳細は [第6部](06_neuromodulated_tensor_and_atg.md) 参照）をモデル化する。

1. **基底区画（ボトムアップ感覚・下位層入力）**：
   $$\mathbf{b}^{(\ell)}(t) = \phi_{\text{NMDA}}\!\left( W_{\text{ff}}^{(\ell)} \mathbf{r}^{(\ell-1)}(t) \right)$$
   ここで $\phi_{\text{NMDA}}(\mathbf{u}) = \sum_{m=1}^{M} \sigma(U_m \mathbf{u}) \odot (V_m \mathbf{u})$ は樹状突起ブランチごとの局所乗算的NMDA非線形性を表す低ランク多区画近似である。
2. **尖端区画（トップダウン概念予測・記憶想起入力）**：
   $$\mathbf{a}^{(\ell)}(t) = \psi\!\left( W_{\text{fb}}^{(\ell)} \mathbf{r}^{(\ell+1)}(t) + W_{\text{ctx}}^{(\ell)} \mathbf{c}_t^{\text{mem}} \right)$$
   ここで $\mathbf{c}_t^{\text{mem}}$ は海馬メモリからの想起文脈である。
3. **Steinerハブ CP 分解された4階神経修飾テンソル結合（NMDTU）と ATG ランク設計条件**：
   基底入力 $\mathbf{b}^{(\ell)}$・尖端予測 $\mathbf{a}^{(\ell)}$・神経修飾ベクトル $\mathbf{m}(t)$ の3重線形結合を表す4階テンソル $\mathcal{T}^{(\ell)} \in \mathbb{R}^{d_\ell \times d_\ell \times d_\ell \times K}$ を、ランク $R$ の共通潜在概念ハブ（Steiner点）を介した CP 分解により計算量 $O\big(R(3d_\ell + K)\big)$ へ圧縮して実装する：

   $$\mathbf{g}_{\text{tensor}}^{(\ell)}(t) = W_{\text{out}}^{(\ell)} \Big( \big({U^{(\ell)}}^\top \mathbf{b}^{(\ell)}(t)\big) \odot \big({V^{(\ell)}}^\top \mathbf{a}^{(\ell)}(t)\big) \odot \big({M^{(\ell)}}^\top \mathbf{m}(t)\big) \Big)$$

   ここでボトルネックランク $R$ および量子化ビット幅 $b$ は、*Arithmetic Tensor Geometry*（ATG Theorem 1.1）の2誤差安定性スペクトル不等式から導かれる3者共有インデックス下界 $\log_2 R \ge c_{\text{hub}}^{-1}\big[(1-\alpha-\beta)\frac{3}{2}\log_2 d_c - (\alpha+\beta)\operatorname{diam}(S)\log_2 D_Y - \Delta(S)\log_2 3\big]$ を満たすよう設定し、過剰圧縮によるポチョムキン化を防止する（[第6部 第4節](06_neuromodulated_tensor_and_atg.md) および `formal/CfAca/NeuromodulatedTensor.lean` 参照）。
4. **精度重み付け予測誤差とBAC一致バースト緩和ダイナミクス**：
   神経修飾ベクトル $\mathbf{m}(t)$ から導かれる精度行列 $\Pi^{(\ell)}(\mathbf{m}(t)) = \mathrm{diag}(\exp(\boldsymbol{\pi}^{(\ell)}(\mathbf{m}(t))))$ のもとで、状態緩和ダイナミクスを次式で定義する：

   $$\boldsymbol{\varepsilon}^{(\ell)}(t) = \Pi^{(\ell)}(\mathbf{m}(t)) \Big( \mathbf{b}^{(\ell)}(t) - \hat{\mathbf{b}}^{(\ell)}\big(\mathbf{a}^{(\ell)}(t), \mathbf{m}(t)\big) \Big)$$

   $$\tau_r \frac{d\mathbf{r}^{(\ell)}(t)}{dt} = -\boldsymbol{\varepsilon}^{(\ell)}(t) + \left(\frac{\partial \mathbf{b}^{(\ell+1)}}{\partial \mathbf{r}^{(\ell)}}\right)^{\!\top} \boldsymbol{\varepsilon}^{(\ell+1)}(t) + \gamma_{\text{BAC}} \, \mathbf{g}_{\text{tensor}}^{(\ell)}(t)$$

   第3項が Larkum の **BAC発火**と Bargmann の**神経修飾多重回路切り替え**を統合した3重線形ゲートであり、トップダウン概念仮説・ボトムアップ証拠・現在の報酬／不確実性モードが整合した経路のみを選択的に増幅する。

---

### 3.2 ポチョムキン理解を解消する「因果因数分解・商空間同値損失」

表面トークン空間での次トークン交差エントロピー最小化を主目的関数から外し、**因数分解された潜在概念空間**における予測・介入整合性を最適化する。

#### (1) 構造 $\mathbf{g}$ と内容 $\mathbf{x}$ の因数分解
任意の入力文脈 $o$ をエンコードする際、表現を**関係・論理構造表現 $\mathbf{g} \in \mathcal{G}$**（対象に依存しない規則・役割グラフ）と**対象フィラー表現 $\mathbf{x} \in \mathcal{X}$**（具体的な語彙・数値）に直交分離する：

$$\mathbf{z} = \mathcal{B}(\mathbf{g}, \mathbf{x}) \quad \text{subject to} \quad I(\mathbf{g}; \mathbf{x}) \le \delta$$

#### (2) タスク横断・反事実サイクル整合性損失（Cross-Frame & Counterfactual Equivalence Loss）
単一の概念構造表現 $\mathbf{g}_c$ に対して、4つのタスク射影デコーダ（定義 $\mathcal{D}_{\text{def}}$、分類判定 $\mathcal{D}_{\text{cls}}$、制約付き生成 $\mathcal{D}_{\text{gen}}$、介入編集 $\mathcal{D}_{\text{edit}}$）をすべて**同一の $\mathbf{g}_c$ の読み出し関数**として定義し、以下の複合目的関数を最小化する：

$$\mathcal{L}_{\text{CF-ACA}} = \mathcal{L}_{\text{JEPA}} + \lambda_{\text{cyc}} \mathcal{L}_{\text{cycle}} + \lambda_{\text{int}} \mathcal{L}_{\text{intervention}} + \lambda_{\text{sym}} \mathcal{L}_{\text{symmetry}}$$

1. **潜在空間予測損失 $\mathcal{L}_{\text{JEPA}}$**：トークン表面ではなく抽象潜在状態 $\mathbf{z}$ の遷移を予測する。
2. **生成―分類自己整合サイクル損失 $\mathcal{L}_{\text{cycle}}$**：
   $$\mathcal{L}_{\text{cycle}} = \mathbb{E}_{\mathbf{g}_c, \mathbf{x}_0, y}\Big[ D_{\mathrm{KL}}\big( y \,\|\, \mathcal{D}_{\text{cls}}(\mathcal{D}_{\text{gen}}(\mathbf{g}_c, \mathbf{x}_0, y), \mathbf{g}_c) \big) \Big]$$
3. **反事実介入損失 $\mathcal{L}_{\text{intervention}}$（Pearlの第2・第3層 $\mathcal{L}_2/\mathcal{L}_3$ の拘束）**：
   $$\mathcal{L}_{\text{intervention}} = \underbrace{\big\|\mathcal{D}_{\text{cls}}(\mathcal{B}(\mathbf{g}_c, \mathbf{x}), \mathbf{g}_c) - \mathcal{D}_{\text{cls}}(\mathcal{B}(\mathbf{g}_c, \mathbf{x}'), \mathbf{g}_c)\big\|^2}_{\text{表層変更に対する不変性}} + \underbrace{\max\!\big(0, m - |\mathcal{D}_{\text{cls}}(\mathbf{z}, \mathbf{g}_c) - \mathcal{D}_{\text{cls}}(\tilde{\mathbf{z}}_{\text{do}}, \mathbf{g}_c)|\big)}_{\text{因果的必要条件への介入感度}}$$
   （※Lean 4 定理 `cf_aca_single_anchor_identifiability` により、単一の接地アンカーと上記2項のゼロ化が全域 $G \times X$ での $f = f^*$ 識別の最小必要十分条件であることが機械検証されている。）
4. **双方向対称性・Myhill-Nerode圧縮損失 $\mathcal{L}_{\text{symmetry}}$**：
   同値関係にある任意の2表現が潜在商空間上で同一の同値類代表元へ写像されるよう距離ペナルティ $\|\Phi(s_1) - \Phi(s_2)\|_2^2$ を課す。

---

### 3.3 コンテキスト制限を解消する「予測誤差分節化・3階層CLS能動忘却メモリ」

1. **Tier 1：有界ワーキングバッファ $\mathcal{W}_{\text{local}}$（$\theta$-$\gamma$ 局所注意窓）**
   直近の単一イベント区間のみを厳密な局所注意で保持し、$N \to \infty$ でのSoftmax分母希釈と表現崩壊を原理的に遮断する。
2. **Tier 2：イベント境界ゲート付き海馬高速重みメモリ $\mathcal{M}_{\text{epi}}$（能動的忘却付き）**
   予測誤差スパイク $s_t = \|\boldsymbol{\varepsilon}_t\|_2 > \tau_{\text{event}}$ 時のみエピソード要約を書き込み、能動的忘却率 $\alpha_t \in (0, 1)$（Retention正則化）によって低価値な逐語ノイズを常時減衰させる：
   $$\mathbf{W}_t^{\text{fast}} = \operatorname*{arg\,min}_{\mathbf{W}} \left\{ g_{\text{event}}(t) \, \mathcal{L}_{\text{assoc}}\!\big(\mathcal{M}_{\text{epi}}(\mathbf{k}_t; \mathbf{W}), \mathbf{v}_t\big) + \frac{1}{2} (\mathbf{W} - (1 - \alpha_t)\mathbf{W}_{t-1}^{\text{fast}})^\top \boldsymbol{\Omega}_t (\mathbf{W} - (1 - \alpha_t)\mathbf{W}_{t-1}^{\text{fast}}) \right\}$$
3. **Tier 3：オフライン睡眠リプレイとシナプス恒常性統合 $\Theta_{\text{sem}}$**
   休止フェーズに高サプライズ記憶を再生して新皮質パラメータ $\Theta_{\text{sem}}$ へ不変スキーマ（Gist）を蒸留し、高速重みを恒常性ダウンスケーリング（SHY）してS/N比を回復する。

---

### 3.4 メタ認知的棄却ゲート（Metacognitive Epistemic Abstention）

緩和収束後の残差自由エネルギー $\mathcal{F}^*$ と事後共分散トレース $U_t = \mathrm{Tr}(\boldsymbol{\Sigma}_t)$ に基づき出力を厳密に分岐する：

$$\text{Decision}(t) = \begin{cases} \text{回答出力} & (\mathcal{F}^* \le \tau_{\mathcal{F}} \ \land\ U_t \le \tau_U) \\ \text{外部メモリ再検索 / ユーザーへの確認質問} & (\mathcal{F}^* \le \tau_{\mathcal{F}} \ \land\ U_t > \tau_U) \\ \text{概念未理解の明示的申告（棄却）} & (\mathcal{F}^* > \tau_{\mathcal{F}}) \end{cases}$$

---

## 4. 現行LLM（Transformer）とCF-ACAの理論比較

| 特性 | 現行LLM（Autoregressive Transformer） | 提案理論：CF-ACA（認知機械学習アーキテクチャ） |
| :--- | :--- | :--- |
| **基本素子と回路代数** | 点ニューロン（2階行列アフィン変換 $\mathbf{y}=A\mathbf{x}+\mathbf{b}$） | **4階神経修飾テンソル素子（NMDTU）**（Steiner-CP分解で $O(R(3d+K))$ に圧縮、ATG下界でランク保証） |
| **学習の目的関数** | 観測トークン列の次トークン負対数尤度（$\mathcal{L}_1$ 観測共起のみ） | 潜在空間予測＋構造・内容因数分解＋生成・分類サイクル＆反事実介入整合性（$\mathcal{L}_2/\mathcal{L}_3$） |
| **ポチョムキン理解への耐性** | 定義と適用が別部分空間のショートカットに分裂し高頻度で発生 | 定義・分類・生成・編集が同一の因果構造表現 $\mathbf{g}_c$ から可換に導出されるため構造的に抑制 |
| **長期文脈の処理方式** | 全トークンを逐語的にKVキャッシュへ追加（$O(N^2)$ / 表現崩壊） | 予測誤差分節化＋有界局所窓（Tier 1）＋能動的忘却付き高速重み（Tier 2）＋睡眠スキーマ統合（Tier 3） |
| **知らない・忘れた場合の挙動** | 確率最大の次トークンを強制サンプリングし流暢にハルシネーション | 残差自由エネルギー $\mathcal{F}^*$ と不確実性 $U_t$ の閾値判定により「未理解の自覚」「外部資料再参照」へ分岐 |

---

## 5. 反証可能な検証仮説と段階的実装ロードマップ

### 5.1 検証プロトコル（Falsifiable Predictions）
1. **ポチョムキン率と自己不整合スコアの同時削減**：`Potemkin Benchmark` において定義正解率を維持したまま分類・生成・編集のポチョムキン率および自己不整合スコアを同時にゼロ方向へ縮小すること。
2. **ATG ボトルネックランク閾値転移の検証**：NMDTU の Steiner ハブランク $R$ と量子化ビット幅 $b$ を変化させた際、ATG 2誤差安定性不等式が予測する臨界ランク $R_{\text{crit}}$ を境に3者共有概念の適用精度が相転移すること。
3. **長文連想・多段推論の定常スケーリング**：`NoLiMa` および `BABILong` において、文脈長 $N$ を伸ばした際の実効精度減衰が能動的忘却（$\alpha_t > 0$）＋睡眠リプレイにより平坦化すること。

### 5.2 段階的実装ロードマップ
- **Phase 1（最小概念実証モデル：Micro-CF-ACA）**：DFAナビゲーション・記号論理規則・情動報酬切り替え課題において、NMDTU 素子と因数分解＋$\mathcal{L}_{\text{cycle}} + \mathcal{L}_{\text{intervention}}$ を実装し、標準Transformerとのポチョムキン率および ATG 臨界ランクを定量検証する。
- **Phase 2（3階層CLS能動忘却メモリの統合）**：有界局所注意（Tier 1）＋サプライズ・忘却ゲート付き高速重みメモリ（Tier 2）＋睡眠蒸留・SHY正規化（Tier 3）を統合し、長文資料読解における干渉ハルシネーション率を測定する。
- **Phase 3（能動的介入・メタ認知ループの実装）**：残差自由エネルギーに基づく認識的棄却ゲートを接続し、不確実性が高い場合に自ら仮説検証クエリを発行して因果モデルを更新する能動推論システムへ拡張する。
