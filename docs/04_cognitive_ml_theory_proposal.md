# 第4部：新AI理論提案 ― CF-ACA（因果因数分解型・能動認知アーキテクチャ）

**Causal-Factorized Active Cognitive Architecture (CF-ACA)**

第1部〜第3部の調査から明らかになった通り、ポチョムキン理解とコンテキスト制限は別個の問題ではなく、**「受動的な観測トークン列の尤度最大化（$\mathcal{L}_1$）と無差別な逐語的記憶（KVキャッシュ）」**という現行パラダイムの表裏一体の欠陥である。本章では、Transformerや従来の点ニューロン逆伝播の延長ではなく、脳神経生理学と因果・変分推論の数理からフラットに再設計した新たな機械学習理論 **CF-ACA** を提案する。

---

## 1. 理論の5つの基本公理（First-Principles Axioms）

1. **公理1（構造と感覚の因数分解公理）**：
   知能の内部表現は、具体例や表面トークンに依存しない**抽象的関係・因果構造 $\mathbf{g} \in \mathcal{G}$**（嗅内皮質・皮質コラムの座標系に相当）と、個別事例の**感覚・表層内容 $\mathbf{x} \in \mathcal{X}$** に因数分解されなければならない（Tolman-Eichenbaum / Thousand Brains原理）。
2. **公理2（介入・タスク横断同値性公理）**：
   「概念 $c$ を理解している」とは、単一の潜在因果構造 $\mathbf{z}_c = (\mathbf{g}_c, \theta_c)$ から、定義・分類・生成・反事実編集のすべてのタスク演算子が**可換（Commutative）かつ自己整合的**に導出される商空間上の不変性として定義される（ポチョムキン理解の排除）。
3. **公理3（二区画予測照合と動的緩和公理）**：
   基本計算素子は点ニューロンではなく、ボトムアップ証拠（基底区画）とトップダウン予測（尖端区画）を精度（逆分散 $\Pi$）重み付けで照合する**二区画樹状突起ユニット**とし、推論は自由エネルギー $\mathcal{F}$ の局所動的緩和として実行される（Larkum / 予測符号化原理）。
4. **公理4（予測誤差分節化と能動的忘却公理）**：
   記憶の目的は過去の逐語的保存ではなく未来の変分自由エネルギー最小化である。連続入力は予測誤差スパイクによって離散エピソードに分節化され、記憶書き込みは常に**能動的忘却（Retention正則化と睡眠恒常性ダウンスケーリング）**と対になって実行される（EST / CLS / Rac1 / SHY原理）。
5. **公理5（メタ認知的不確実性と認識的棄却公理）**：
   システムは一次推論状態だけでなくその事後分散（不確実性 $\Sigma = \Pi^{-1}$）を明示的に追跡し、自由エネルギーが閾値以下に収束しない場合は流暢な補間出力を抑制して**「理解不能／情報不足／外部介入（質問・検索）要求」**を出力しなければならない（rlPFC / 能動的推論原理）。

---

## 2. アーキテクチャ全体像

```mermaid
flowchart TB
    Input["外部入力ストリーム / 対話・資料 o_t"] --> Basal["二区画樹状突起皮質層 (ABDPU)<br/>基底区画: ボトムアップ感覚証拠"]
    TopDown["抽象世界モデル (構造 g × 内容 x)"] --> Apical["二区画樹状突起皮質層 (ABDPU)<br/>尖端区画: トップダウン予測・概念仮説"]
    Basal --> Err["精度重み付け予測誤差 ε_t = Π_t (b_t - μ(a_t))"]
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

### 3.1 基本素子：二区画樹状突起予測ユニット（Apical-Basal Dendritic Predictive Unit: ABDPU）

従来の点ニューロン $\mathbf{h}^{(\ell)} = \sigma(W^{(\ell)} \mathbf{h}^{(\ell-1)})$ を廃し、大脳皮質第5層錐体細胞の基底（Basal）・尖端（Apical）二区画統合と神経修飾ゲイン $\Pi^{(\ell)}$ をモデル化する。第 $\ell$ 層の状態変数を潜在活動 $\mathbf{r}^{(\ell)} \in \mathbb{R}^{d_\ell}$ とする：

1. **基底区画（ボトムアップ感覚・下位層入力）**：
   $$\mathbf{b}^{(\ell)}(t) = \phi_{\text{NMDA}}\!\left( W_{\text{ff}}^{(\ell)} \mathbf{r}^{(\ell-1)}(t) \right)$$
   ここで $\phi_{\text{NMDA}}(\mathbf{u}) = \sum_{m=1}^{M} \sigma(U_m \mathbf{u}) \odot (V_m \mathbf{u})$ は樹状突起ブランチごとの局所乗算的NMDA非線形性を表す低ランク多区画近似であり、単一素子に多層相当の論理選択性を持たせる。
2. **尖端区画（トップダウン概念予測・文脈入力）**：
   $$\mathbf{a}^{(\ell)}(t) = \psi\!\left( W_{\text{fb}}^{(\ell)} \mathbf{r}^{(\ell+1)}(t) + W_{\text{ctx}}^{(\ell)} \mathbf{m}_t \right)$$
   ここで $\mathbf{m}_t$ は海馬メモリからの想起文脈である。
3. **精度重み付け予測誤差とBAC一致バースト更新**：
   神経修飾モジュール（ACh/NE相当）が推定する対角または低ランク精度行列 $\Pi^{(\ell)}(t) = \mathrm{diag}(\exp(\boldsymbol{\pi}^{(\ell)}(t)))$ のもとで、予測誤差 $\boldsymbol{\varepsilon}^{(\ell)}(t)$ と状態緩和ダイナミクスを次式で定義する：

   $$\boldsymbol{\varepsilon}^{(\ell)}(t) = \Pi^{(\ell)}(t) \Big( \mathbf{b}^{(\ell)}(t) - \hat{\mathbf{b}}^{(\ell)}\big(\mathbf{a}^{(\ell)}(t)\big) \Big)$$

   $$\tau_r \frac{d\mathbf{r}^{(\ell)}(t)}{dt} = -\boldsymbol{\varepsilon}^{(\ell)}(t) + \left(\frac{\partial \mathbf{b}^{(\ell+1)}}{\partial \mathbf{r}^{(\ell)}}\right)^{\!\top} \boldsymbol{\varepsilon}^{(\ell+1)}(t) + \gamma_{\text{BAC}} \, \mathbf{b}^{(\ell)}(t) \odot \sigma\!\big(\mathbf{a}^{(\ell)}(t)\big)$$

   第3項がLarkumの**BAC発火（ボトムアップ証拠とトップダウン仮説が一致したときのみ増幅される非線形ゲート）**に対応する。これにより、トップダウン仮説と矛盾する表層的ショートカット特徴は自動的に抑制される。

---

### 3.2 ポチョムキン理解を解消する「因果因数分解・商空間同値損失」

表面トークン空間での次トークン交差エントロピー最小化を主目的関数から外し、**因数分解された潜在概念空間**における予測・介入整合性を最適化する。

#### (1) 構造 $\mathbf{g}$ と内容 $\mathbf{x}$ の因数分解
任意の入力文脈 $o$ をエンコードする際、表現を**関係・論理構造表現 $\mathbf{g} \in \mathcal{G}$**（対象に依存しない規則・役割グラフ）と**対象フィラー表現 $\mathbf{x} \in \mathcal{X}$**（具体的な語彙・数値）に直交分離する：

$$\mathbf{z} = \mathcal{B}(\mathbf{g}, \mathbf{x}) \quad \text{subject to} \quad I(\mathbf{g}; \mathbf{x}) \le \delta$$

ここで $\mathcal{B}$ はテンソル積またはホログラフィック縮小表現（Vector Symbolic Architecture / 高速ヘブ結合）による役割―フィラー束縛演算子、$I(\mathbf{g}; \mathbf{x})$ は相互情報量ペナルティである。これにより、たとえば「ABAB韻律」や「パレート最適」の**規則構造 $\mathbf{g}_c$** が特定の教科書の例文語彙 $\mathbf{x}$ から完全に切り離される。

#### (2) タスク横断・反事実サイクル整合性損失（Cross-Frame & Counterfactual Equivalence Loss）
単一の概念構造表現 $\mathbf{g}_c$ に対して、4つのタスク射影デコーダ（定義 $\mathcal{D}_{\text{def}}$、分類判定 $\mathcal{D}_{\text{cls}}$、制約付き生成 $\mathcal{D}_{\text{gen}}$、介入編集 $\mathcal{D}_{\text{edit}}$）をすべて**同一の $\mathbf{g}_c$ の読み出し関数**として定義し、以下の複合目的関数を最小化する：

$$\mathcal{L}_{\text{CF-ACA}} = \mathcal{L}_{\text{JEPA}} + \lambda_{\text{cyc}} \mathcal{L}_{\text{cycle}} + \lambda_{\text{int}} \mathcal{L}_{\text{intervention}} + \lambda_{\text{sym}} \mathcal{L}_{\text{symmetry}}$$

1. **潜在空間予測損失 $\mathcal{L}_{\text{JEPA}}$**：
   トークン表面ではなく抽象潜在状態 $\mathbf{z}$ の遷移を予測し、無意味な表層語彙ノイズへの容量浪費を防ぐ。
2. **生成―分類自己整合サイクル損失 $\mathcal{L}_{\text{cycle}}$**（自己不整合スコアの直接ゼロ化）：
   モデル自身が概念 $\mathbf{g}_c$ と目標真理値 $y \in \{0, 1\}$（正例／反例）から生成した潜在インスタンス $\tilde{\mathbf{z}} = \mathcal{D}_{\text{gen}}(\mathbf{g}_c, \mathbf{x}_0, y)$ を、分類器 $\mathcal{D}_{\text{cls}}(\tilde{\mathbf{z}}, \mathbf{g}_c)$ に再入力した際に必ず $y$ と一致することを強制する：
   $$\mathcal{L}_{\text{cycle}} = \mathbb{E}_{\mathbf{g}_c, \mathbf{x}_0, y}\Big[ D_{\mathrm{KL}}\big( y \,\|\, \mathcal{D}_{\text{cls}}(\mathcal{D}_{\text{gen}}(\mathbf{g}_c, \mathbf{x}_0, y), \mathbf{g}_c) \big) \Big]$$
3. **反事実介入損失 $\mathcal{L}_{\text{intervention}}$（Pearlの第2・第3層 $\mathcal{L}_2/\mathcal{L}_3$ の拘束）**：
   構造変数 $\mathbf{g}_c$ の必要条件成分 $k$ に介入 $\mathrm{do}(g_{c,k} \leftarrow \neg g_{c,k})$ を行った最小編集 $\tilde{\mathbf{z}}_{\text{do}}$ に対しては分類判定が反転し、概念と無関係な表層変数 $\mathbf{x}$ に介入 $\mathrm{do}(\mathbf{x} \leftarrow \mathbf{x}')$ しても分類判定が不変（Invariance）であることを課す：
   $$\mathcal{L}_{\text{intervention}} = \underbrace{\big\|\mathcal{D}_{\text{cls}}(\mathcal{B}(\mathbf{g}_c, \mathbf{x}), \mathbf{g}_c) - \mathcal{D}_{\text{cls}}(\mathcal{B}(\mathbf{g}_c, \mathbf{x}'), \mathbf{g}_c)\big\|^2}_{\text{表層変更に対する不変性}} + \underbrace{\max\!\big(0, m - |\mathcal{D}_{\text{cls}}(\mathbf{z}, \mathbf{g}_c) - \mathcal{D}_{\text{cls}}(\tilde{\mathbf{z}}_{\text{do}}, \mathbf{g}_c)|\big)}_{\text{因果的必要条件への介入感度}}$$
4. **双方向対称性・Myhill-Nerode圧縮損失 $\mathcal{L}_{\text{symmetry}}$**：
   同値関係にある任意の2表現（例：「$A$ は $B$」と「$B$ は $A$」、あるいは同一状態へ至る異なる推論経路 $s_1, s_2$）が潜在商空間上で同一の同値類代表元へ写像されるよう距離ペナルティ $\|\Phi(s_1) - \Phi(s_2)\|_2^2$ を課し、Reversal Curseと暗黙の世界モデルの分裂を解消する。

---

### 3.3 コンテキスト制限を解消する「予測誤差分節化・3階層CLS能動忘却メモリ」

無制限に肥大化するKVキャッシュを廃止し、人間の記憶生理学に基づく**定数〜準線形計算量の3階層メモリ**を導入する。

#### Tier 1：有界ワーキングバッファ $\mathcal{W}_{\text{local}}$（$\theta$-$\gamma$ 局所注意窓）
直近の単一イベント区間（例：$L_{\text{local}} \le 512 \sim 2048$ チャンク）のみを厳密な局所注意で保持する。注意スパンが常に有界 $L_{\text{local}}$ に制限されるため、Barbero et al. (2024) が証明した $N \to \infty$ でのSoftmax分母希釈と表現崩壊（Representational Collapse）が**原理的に発生しない**。

#### Tier 2：イベント境界ゲート付き海馬高速重みメモリ $\mathcal{M}_{\text{epi}}$（能動的忘却付き）
すべてのトークンを記憶に書き込むのではなく、自由エネルギー（予測誤差）の急増 $s_t = \|\boldsymbol{\varepsilon}_t\|_2$ を監視する**イベント分節化ゲート（Event Boundary Gate）** $g_{\text{event}}(t) = \mathbb{I}[s_t > \tau_{\text{event}}]$ が発火したときのみ、区間要約ベクトル $(\mathbf{k}_t, \mathbf{v}_t)$ を深層連想メモリ $\mathcal{M}_{\text{epi}}(\cdot; \mathbf{W}_t^{\text{fast}})$ に書き込む。

更新則は、Titans/Mirasのサプライズ・モメンタムとGated DeltaNetの選択的消去に、**Rac1型の適応的能動忘却（Retention正則化 $\alpha_t$）**を統合した非線形オンライン最適化として定式化する：

$$\mathbf{W}_t^{\text{fast}} = \operatorname*{arg\,min}_{\mathbf{W}} \left\{ g_{\text{event}}(t) \, \mathcal{L}_{\text{assoc}}\!\big(\mathcal{M}_{\text{epi}}(\mathbf{k}_t; \mathbf{W}), \mathbf{v}_t\big) + \frac{1}{2} (\mathbf{W} - (1 - \alpha_t)\mathbf{W}_{t-1}^{\text{fast}})^\top \boldsymbol{\Omega}_t (\mathbf{W} - (1 - \alpha_t)\mathbf{W}_{t-1}^{\text{fast}}) \right\}$$

- $\mathcal{L}_{\text{assoc}}$ には外れ値ノイズ（誤字や単発の無関係発話）に過学習しないロバストなHuber型損失（Miras-Yaad型）を採用する。
- **能動的忘却率 $\alpha_t \in (0, 1)$** は「情報の因果的再利用期待度（将来の自由エネルギー削減寄与度）」が低い痕跡ほど大きくなるよう制御され、**逐語的ノイズ（Verbatim）を積極的に忘却し、干渉によるハルシネーションを未然に防ぐ**。
- $\boldsymbol{\Omega}_t$ は重要シナプスを保護するFisher情報量（Elastic Weight Consolidation / シナプスタグ相当）である。

#### Tier 3：オフライン睡眠リプレイとシナプス恒常性統合 $\Theta_{\text{sem}}$
対話セッションの休止時または一定エピソード蓄積ごとに**「睡眠フェーズ（Consolidation & SHY Phase）」**を実行する：
1. **構造リプレイ抽出**：海馬メモリ $\mathbf{W}^{\text{fast}}$ から高サプライズかつ繰り返し参照されたエピソード群をサンプリング再生し、第3.2節のサイクル・反事実整合性損失 $\mathcal{L}_{\text{CF-ACA}}$ を満たすように新皮質の遅い構造パラメータ $\Theta_{\text{sem}}$ へ抽象スキーマ（Gist）を蒸留する。
2. **シナプス恒常性ダウンスケーリング（SHY）**：統合完了後、高速重み全体に対してノルム再正規化 $\mathbf{W}^{\text{fast}} \leftarrow \kappa \mathbf{W}^{\text{fast}}$（$0 < \kappa < 1$）と微小重みの閾値刈り込み（Pruning）を施し、記憶容量の飽和を防いで高いS/N比を永続的に維持する。

---

### 3.4 メタ認知的棄却ゲート（Metacognitive Epistemic Abstention）

推論時の動的緩和（第3.1節）が $K$ ステップ経過した後の収束残差自由エネルギー $\mathcal{F}^*$ と、潜在事後分布の共分散トレース $U_t = \mathrm{Tr}(\boldsymbol{\Sigma}_t)$ をメタ認知ヘッド（rlPFC相当）で評価する：

$$\text{Decision}(t) = \begin{cases} \text{回答出力} & (\mathcal{F}^* \le \tau_{\mathcal{F}} \ \land\ U_t \le \tau_U) \\ \text{外部メモリ再検索 / ユーザーへの確認質問} & (\mathcal{F}^* \le \tau_{\mathcal{F}} \ \land\ U_t > \tau_U \text{：記憶痕跡の不確実性大}) \\ \text{概念未理解の明示的申告（棄却）} & (\mathcal{F}^* > \tau_{\mathcal{F}} \text{：内部生成モデルで整合的説明が構成不能}) \end{cases}$$

これにより、人間と同じく**「そもそも概念モデルが形成できていないときは、分かったふりをして誤適用するのではなく説明段階で詰まって無知を自覚する」**および**「詳細な数値を忘却したときは、ハルシネーションで穴埋めせず資料を再参照する」**という振る舞いが数理的に実現される。

---

## 4. 現行LLM（Transformer）とCF-ACAの理論比較

| 特性 | 現行LLM（Autoregressive Transformer） | 提案理論：CF-ACA（認知機械学習アーキテクチャ） |
| :--- | :--- | :--- |
| **基本素子** | 点ニューロン＋単方向フィードフォワード／Softmax内積注意 | 二区画樹状突起ユニット（ABDPU：基底証拠×尖端予測のBAC一致検出） |
| **学習の目的関数** | 観測トークン列の次トークン負対数尤度（$\mathcal{L}_1$ 観測共起のみ） | 潜在空間予測＋構造・内容因数分解＋生成・分類サイクル＆反事実介入整合性（$\mathcal{L}_2/\mathcal{L}_3$） |
| **ポチョムキン理解への耐性** | 定義と適用が別部分空間のショートカットに分裂し高頻度で発生 | 定義・分類・生成・編集が同一の因果構造表現 $\mathbf{g}_c$ から可換に導出されるため構造的に抑制 |
| **長期文脈の処理方式** | 全トークンを逐語的にKVキャッシュへ追加（$O(N^2)$ / Softmax希釈・表現崩壊） | 予測誤差分節化＋有界局所窓（Tier 1）＋能動的忘却付き高速重み（Tier 2）＋睡眠スキーマ統合（Tier 3） |
| **忘却の位置づけ** | 忘却機能なし（ウィンドウ上限を超えると突然切断されるのみ） | 過学習と干渉ノイズを防ぐ能動的Retention正則化およびSHY恒常性ダウンスケーリング |
| **知らない・忘れた場合の挙動** | 確率最大の次トークンを強制サンプリングし流暢にハルシネーション | 残差自由エネルギー $\mathcal{F}^*$ と不確実性 $U_t$ の閾値判定により「未理解の自覚」「外部資料再参照」へ分岐 |

---

## 5. 反証可能な検証仮説と段階的実装ロードマップ

科学理論として成立するため、CF-ACAは以下の具体的なベンチマーク指標によって明確に反証・検証可能である。

### 5.1 検証プロトコル（Falsifiable Predictions）
1. **ポチョムキン率と自己不整合スコアの同時削減**：
   `Potemkin Benchmark`（Mancoridis et al., 2025）において、従来の次トークン予測モデルと比較し、同一パラメータ規模で $\mathcal{L}_{\text{cycle}} + \mathcal{L}_{\text{intervention}}$ を導入したモデルが、定義正解率を維持したまま分類・生成・編集のポチョムキン率および自己不整合スコアを有意にゼロ方向へ縮小すること（CoT推論モデルで残存したMMLUポチョムキン下限 0.50〜0.66 の打破）。
2. **Myhill-Nerode状態圧縮テスト**：
   Vafa et al. (2024) のDFA世界モデル評価（迂回路ナビゲーション・論理パズル）において、同一状態へ至る異なる履歴からの未来遷移分布間JSダイバージェンスが単調減少すること。
3. **長文連想・多段推論の定常スケーリング**：
   `NoLiMa`（語彙重複なし連想）および `BABILong`（100万トークン級多段推論）において、文脈長 $N$ を 4K → 128K → 1M へ伸ばした際の実効精度減衰が、能動的忘却（$\alpha_t > 0$）＋睡眠リプレイの有効化によって平坦化（長文干渉耐性の獲得）すること。

### 5.2 段階的実装ロードマップ
- **Phase 1（最小概念実証モデル：Micro-CF-ACA）**：
  小規模な合成因果ドメイン（DFAナビゲーション、記号論理規則、ゲーム理論利得表）において、構造 $\mathbf{g}$・内容 $\mathbf{x}$ の因数分解エンコーダと $\mathcal{L}_{\text{cycle}} + \mathcal{L}_{\text{intervention}}$ を実装し、標準Transformerとのポチョムキン率の差を定量検証する。
- **Phase 2（二区画予測ユニットと3階層CLSメモリの統合）**：
  局所スライディング注意（Tier 1）＋サプライズ・忘却ゲート付き深層高速重みメモリ（Tier 2：Titans/Miras拡張）＋オフライン蒸留・重みダウンスケーリング（Tier 3）を統合し、長期マルチセッション対話および長文資料読解における干渉ハルシネーション率を測定する。
- **Phase 3（能動的介入・メタ認知ループの実装）**：
  残差自由エネルギーに基づく認識的棄却ゲートを接続し、不確実性が高い場合に自ら仮説検証クエリ（検索・コード実行・ユーザー質問）を発行して因果モデルを更新する能動推論エージェントへと拡張する。
