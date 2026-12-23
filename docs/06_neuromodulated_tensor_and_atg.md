# 第6部：神経修飾多重回路のテンソル代数定式化と Arithmetic Tensor Geometry による計算量・ランク評価

## 1. 問題提起：単一回路の行列代数 $\mathbf{y} = A\mathbf{x} + \mathbf{b}$ を超えて

人間の脳神経回路では、グルタミン酸（興奮性）やGABA（抑制性）による高速なシナプス伝達だけでなく、ドーパミン（DA）、セロトニン（5-HT）、アセチルコリン（ACh）、ノルアドレナリン（NE）をはじめとする多様な**神経修飾物質（Neuromodulators）**が快・不快（Valence）、報酬予測誤差、注意精度、予期せぬ不確実性を符号化し、学習と推論の双方をリアルタイムに制御している。

この生理学的現実から、機械学習の基礎方程式に対して3つの根本的な問いが生じる。

1. **同一の入力信号群に対して、1種類ではなく複数種類の機能的回路が重なり合って関与しているのではないか？**
2. **それは $\mathbf{y} = A\mathbf{x} + \mathbf{b}$ のような2階の行列代数では原理的に表現できず、高階のテンソル代数を必要とするのではないか？（現行深層学習の `Tensor` と何が違うのか？）**
3. **高階テンソル化に伴う計算量爆発をどう抑制し、またどこまで低ランク化・量子化してよいかの限界評価に *Arithmetic Tensor Geometry*（ATG）および関連理論の定式化を応用できないか？**

本章ではこれら3つの問いを神経生理学と多重線形代数・計算複雑性理論から定式化し、`formal/CfAca/NeuromodulatedTensor.lean` における機械検証定理（Theorem 5.1a〜5.6）と接続する。

---

## 2. 神経修飾による「多重回路の再構成（Circuit Multiplexing）」

### 2.1 「コネクトームを超えて」：1つの解剖学的配線に宿る複数の機能回路
線虫（*C. elegans*）から哺乳類大脳皮質に至るまで、解剖学的なシナプス配線図（コネクトーム）が固定されていても、拡散性の神経修飾物質の濃度ベクトル $\mathbf{m}(t) \in \mathbb{R}^K$ が変化するだけで、イオンチャネルのコンダクタンス・放出確率・樹状突起ゲインが書き換わり、**同一の神経回路が全く異なる入出力関数（接近回路・回避回路・探索回路）へと動的に切り替わる**（[Bargmann, *BioEssays*, 2012](https://www.semanticscholar.org/paper/Beyond-the-connectome%3A-How-neuromodulators-shape-Bargmann/1218940f0f92b83e3140c350c56e1c25df484148)）。

代表的な修飾軸だけでも以下のように機能的に分離されている：
- **ドーパミン（DA）**：報酬接近行動・報酬予測誤差・行動活力（vigor）および方策精度を駆動。
- **セロトニン（5-HT）**：罰・不快（嫌悪刺激）学習への感度向上、衝動的行動の抑制、報酬の時間割引の低減を担い、DA系と機能的に解離して働く（[JAMA Psychiatry Meta-Analysis, 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12159863/)）。
- **アセチルコリン（ACh）**：ボトムアップ感覚予測誤差の精度（Precision）を増幅し、既知の事前分布よりも目の前の感覚証拠を優先させる。
- **ノルアドレナリン（NE）**：環境ルール自体が変化した「予期せぬ不確実性（サプライズ）」で一過性発火し、既存の内部仮説をリセットして高速適応を促す。

### 2.2 「データ配列としてのTensor」と「演算子としてのテンソル代数」の決定的な違い

PyTorchやJAXなどの深層学習フレームワークでは多次元配列を `Tensor` と呼ぶため、「現行LLMもすでにテンソル演算をしている」と誤解されやすい。しかし代数的には両者は明確に異なる。

- **現行LLMの基本層（バッチ化された2階行列代数）**：
  入力配列が `(batch, seq, dim)` の3次元であっても、線形層 $\mathbf{y} = A\mathbf{x} + \mathbf{b}$ の演算子 $A \in \mathbb{R}^{J \times I}$ は**2階テンソル（行列＝1次線形写像）**である。もしここに神経修飾ベクトル $\mathbf{m} \in \mathbb{R}^K$ を加法的に結合して
  $$\mathbf{y} = A\mathbf{x} + B\mathbf{m} + \mathbf{b}$$
  と定式化しても、入力 $\mathbf{x}$ に対するヤコビアン（回路ゲイン）は $\frac{\partial \mathbf{y}}{\partial \mathbf{x}} = A$ のままであり、**$\mathbf{m}$ に一切依存しない**。すなわち、発火ベースラインが平行移動するだけで、快（$m = +1$）と不快（$m = -1$）で刺激に対する応答極性を反転させるような**回路切り替え（Valence-Switched Multiplexing）は閾値非線形性を後置しても不可能**である（Lean 4 定理 `affine_matrix_gain_invariant_to_neuromodulator` および `affine_cannot_multiplex_valence_circuits` で厳密に証明済）。
- **乗算的ゲイン変調（Multiplicative Gain Modulation）＝高階多重線形テンソル縮約**：
  生理学的な神経修飾および樹状突起統合は加算ではなく**乗算的**（[Salinas & Sejnowski, 2001](https://core.ac.uk/download/pdf/429732061.pdf)）に作用する。感覚基底入力 $\mathbf{x} \in \mathbb{R}^I$、尖端トップダウン予測 $\mathbf{a} \in \mathbb{R}^L$、神経修飾ベクトル $\mathbf{m} \in \mathbb{R}^K$ から出力 $\mathbf{y} \in \mathbb{R}^J$ への変換は、**4階の結合テンソル** $\mathcal{T} \in \mathbb{R}^{J \times I \times L \times K}$ による3重線形（Trilinear）縮約として表現される：

  $$y_j = \sum_{i=1}^{I} \sum_{\ell=1}^{L} \sum_{k=1}^{K} \mathcal{T}_{j,i,\ell,k} \, x_i \, a_\ell \, m_k + b_j \quad \Longleftrightarrow \quad \mathbf{y} = \mathcal{T}(\cdot, \mathbf{x}, \mathbf{a}, \mathbf{m}) + \mathbf{b}$$

  このとき、神経修飾状態 $\mathbf{m}$ で第4モードを縮約した3階作用素 $\mathcal{T}_{\text{eff}}(\mathbf{m}) = \mathcal{T} \times_4 \mathbf{m} = \sum_{k=1}^K m_k \mathcal{T}^{(k)}$（さらに尖端文脈 $\mathbf{a}$ も固定すれば実効行列 $A_{\text{eff}}(\mathbf{a}, \mathbf{m}) = \mathcal{T}(\cdot, \cdot, \mathbf{a}, \mathbf{m})$）が動的に生成されるため、**単一の構造テンソル $\mathcal{T}$ の内部に $K$ 種類の機能回路が重ね合わされ、情動・報酬・不確実性ベクトル $\mathbf{m}$ によって瞬時に回路トポロジーが切り替わる**。

  さらにシナプス可塑性（学習）も、前シナプス基底活動 $\mathbf{x}$・尖端活動 $\mathbf{a}$・後シナプス出力 $\mathbf{y}$・遅れて届く神経修飾誤差第4因子 $\boldsymbol{\delta}_{\text{mod}}$ の適格度トレース外積として、テンソル代数上で完全に閉じた形で書ける：

  $$\tau_e \frac{d\mathcal{E}(t)}{dt} = -\mathcal{E}(t) + \mathbf{y}(t) \otimes \mathbf{x}(t) \otimes \mathbf{a}(t), \qquad \frac{d\mathcal{T}(t)}{dt} = \eta \, \mathcal{E}(t) \otimes \boldsymbol{\delta}_{\text{mod}}(t)$$

---

## 3. 計算量の抑制：Steinerハブ（共有概念コア）を介した低ランク CP / Tucker 分解

密な4階テンソル $\mathcal{T} \in \mathbb{R}^{J \times I \times L \times K}$ をそのまま保持すると、パラメータ数と積和演算量は $O(J I L K)$（隠れ次元 $d$ に対して $O(d^3 K)$）となり計算量が爆発する。

これを抑制するため、CF-ACA の基本素子を **ランク $R$ の共通潜在概念ハブ（Steiner点）を介した CP（Canonical Polyadic）多重線形分解**（**NMDTU: Neuromodulated Dendritic Tensor Unit**）として定式化する（[Low-Rank Tensor Decompositions for the Theory of Neural Networks, arXiv:2508.18408](https://arxiv.org/html/2508.18408v1)）：

$$\mathcal{T}_{j,i,\ell,k} = \sum_{r=1}^{R} W_{j,r} \, U_{i,r} \, V_{\ell,r} \, M_{k,r}$$

$$\mathbf{y} = W_{\text{out}} \Big( (U^\top \mathbf{x}) \odot (V^\top \mathbf{a}) \odot (M^\top \mathbf{m}) \Big) + \mathbf{b}$$

ここで $U \in \mathbb{R}^{I \times R}$、$V \in \mathbb{R}^{L \times R}$、$M \in \mathbb{R}^{K \times R}$、$W_{\text{out}} \in \mathbb{R}^{J \times R}$ であり、$\odot$ は要素ごとのアダマール積である。

- **計算量の劇的な圧縮**：
  密テンソルの計算量 $J \cdot I \cdot L \cdot K$ に対し、SteinerハブCP分解のパラメータ数・積和演算量は
  $$\mathrm{Cost}_{\text{CP}}(R) = R(J + I + L + K)$$
  となる。$I = L = J = d \ge 4,\ K \ge 2,\ R \le d$ において $R(3d + K) < d^3 K$ が常に厳密成立し（Lean 4 定理 `cp_steiner_strictly_compresses_order4` で証明済）、たとえば $d = 1024, K = 8, R = 256$ では密テンソル（約 $8.6 \times 10^9$ パラメータ）に対して約 $7.9 \times 10^5$ パラメータへと **約10,000分の1以下** に圧縮され、通常の線形層と変わらない計算速度で3重線形回路切り替えが動作する。

---

## 4. Arithmetic Tensor Geometry (ATG) による必要ランク・量子化限界の厳密評価

低ランクCP分解で計算量を $O(R(3d+K))$ に抑える際、次に問題になるのは**「ボトルネックランク $R$ や数値精度（量子化ビット幅 $b$）をどこまで削ってよいのか？ 削りすぎたときになぜポチョムキン理解や表現崩壊が起きるのか？」**を評価する理論である。ここに **Euclidean Tensor Geometry (ETG)**（2026年11月）および **Arithmetic Tensor Geometry (ATG)**（[OpenAI Preprint, Dec 2026](https://raw.githubusercontent.com/openai/math/main/preprints/Arithmetic-tensor-geometry-December-11-2026/paper.pdf); [Bryant & Tupper / arXiv:2612.34058](https://arxiv.org/html/2612.34058v1); [Williams, Dec 2026](https://people.csail.mit.edu/rrw/ai-findings/spiky-blocky-relu-rank.pdf)）の定式化が直接応用できる。

> **学術的ステータスに関する注記**：
> 2026年11〜12月に `openai/math` リポジトリで公開されたプレプリント群のうち、数論の大予想への応用主張については現在数学コミュニティによる査読・検証が進行中の段階にある。一方、その基礎として定式化された **Strassen の漸近スペクトル上のユークリッド配置・半周長コスト（Diversity 価格）および2誤差安定性不等式（ATG Theorem 1.1）** は純粋な多重線形代数・計算複雑性理論の定理であり、すでに Ryan Williams (MIT, 2026年12月) による確率的誤差下の ReLU 回路ランク指数下界証明などへ独立に応用されている。本研究ではこの検証済みの多重線形スペクトル不等式部分のみを厳密に採用する。

### 4.1 なぜ従来の「行列カットランク」では3回路結合の破綻を見抜けないのか

感覚 $\mathbf{x}$・概念予測 $\mathbf{a}$・神経修飾 $\mathbf{m}$ の3つの回路モードすべてで、$d = 2^{n}$ 通りの概念インデックス（$n$ ビットの共有概念ID）を同時に一致させる3階単位対角テンソル

$$Y = D_{\{x, a, m\}}(d) = \sum_{j=1}^{d} \mathbf{e}_j \otimes \mathbf{e}_j \otimes \mathbf{e}_j$$

を考える。ATG / ETG では、テンソルの各モードをユークリッド平面上の点集合 $S$（ここでは1辺 $1$ の正三角形の3頂点 $\{x, a, m\}$）に配置（Placement）し、部分集合 $I \subseteq S$ 間で次元 $d_\nu$ のインデックスを共有する幾何学的ワイヤコストを**凸包の半周長 $\Delta(I_\nu) \times \log_2 d_\nu$** で評価する：

$$w(Y) = \sum_{\nu} \Delta(I_\nu) \log_2 d_\nu$$

- **従来の行列カットランク（2分割展開）の盲点**：
  $\{x\} \mid \{a, m\}$、$\{a\} \mid \{x, m\}$、$\{m\} \mid \{x, a\}$ のどの2分割で行列化しても、行列ランクはすべて $d$（対数コスト $\log_2 d = n$）にしかならない。実際、2点間ワイヤ3本の和で作れる Little Coppersmith-Winograd テンソル $U$ もすべてのカットで同じ行列ランク $d$ を持つため、**行列ランクだけを見ていると「2変数間の浅い双線形結合の足し合わせ」で3者同時概念結合が代替できるように錯覚してしまう**。
- **ATG の平面スペクトル価格による分離**：
  正三角形の3頂点 $\{x, a, m\}$ の凸包の周長は $3$、半周長は $\Delta(\{x, a, m\}) = \frac{3}{2}$ である。したがって真の3者共有概念テンソル $Y$ のスペクトル価格は
  $$P(Y) = w(Y) = \frac{3}{2} \log_2 d = \frac{3}{2} n$$
  となる一方、2点間ワイヤ（長さ $1$）の直和・局所線形写像で作られる $U$ の価格は $\log_2(d-1) + \frac{3}{2}\log_2 3$ にとどまり、$d \to \infty$ で両者のギャップ $\frac{1}{2}\log_2 d$ は無限大に発散する（Lean 4 定理 `atg_triangle_wire_gap_and_cut_blindness` でこの半周長ギャップと全カットランクに対する厳密優越性を証明済）。

### 4.2 ATG の2誤差安定性定理（Theorem 1.1）による最小ランク・量子化ビット幅の評価式

さらに実機のニューラルネットワークでは、(1) 学習・近似による**連続ノルム誤差 $L$** と、(2) `bf16` / `int8` / `int4` 等の**2進有限精度量子化（分母 $2^{-b}\mathbb{Z}$ と上位ビット飽和・合同誤差 $G \in 2^q\mathbb{Z}$）** が必ず混入する。「量子化や微小誤差を許せば、必要なランク $R$ を劇的に誤魔化せるのではないか？」という疑問を封じるのが ATG の **Theorem 1.1（Two-Error Stability Bound, Eq. 1.1）** である：

$$Y = Z + G + L \qquad \left(Z \in 2^{-b}\mathbb{Z},\ G \in 2^q\mathbb{Z}\right)$$

において、相対フロベニウス誤差項 $\alpha = \log_2\!\big(1 + 3\|L\|_F / \|Y\|_F\big)$ と2進量子化ビット比 $\beta = \frac{b}{b + q}$ が $\alpha + \beta < 1$ を満たすとき、近似テンソル $Z$ の平面スペクトル価格 $P(Z)$ は必ず次の下界を満たさなければならない：

$$(1 - \alpha - \beta) P(Y) - P(Z) \le (\alpha + \beta)\operatorname{diam}(S)\log_2 D_Y + \Delta(S)\log_2 3$$

これを私たちのランク $R$ Steinerハブ素子 $Z$（ハブのワイヤ幾何係数を $c_{\text{hub}}$ とすると $P(Z) \le c_{\text{hub}} \log_2 R$）に代入すると、$d$ 個の概念を誤差 $(\alpha, \beta)$ 以内で破綻なく多重回路共有するために必要な**最小ボトルネックランク $R$ の設計不等式**が直ちに得られる（Lean 4 定理 `atg_two_error_stability_rank_bound` および `atg_steiner_bottleneck_logrank_lower_bound` で証明済）：

$$\log_2 R \ge \frac{(1 - \alpha - \beta)\,\frac{3}{2}\log_2 d - (\alpha + \beta)\operatorname{diam}(S)\log_2 D_Y - \Delta(S)\log_2 3}{c_{\text{hub}}}$$

この不等式は CF-ACA の実装に対して3つの明確な設計指針を与える：
1. **ポチョムキン崩壊の予防**：ボトルネックランク $R$ をこの下界未満に削ると、個々の2変数間相関（定義文の再生など、カットランク領域）は維持できても、感覚・概念・報酬の3者が同時に整合すべき応用・介入局面で数学的に近似誤差が爆発する。
2. **量子化ビット幅 $b$ の下限設計**：低ビット量子化で $\alpha$（丸め誤差 $\|L\|_F$）や $\beta = b/(b+q)$ が増大し $\alpha + \beta \to 1$ に近づくと、右辺の保証が消失して表現崩壊（Representational Collapse）が起きる。
3. **Steiner星型ハブ配置の正当化**：平面正三角形の重心（Fermat–Steiner点）に共通ハブを置くと、3頂点へのワイヤ総長は $3 \times \frac{1}{\sqrt{3}} = \sqrt{3} \approx 1.732$ となり、外周を2本迂回するワイヤ長 $2.0$ よりも幾何学的配線コストを最小化しつつ $\frac{3}{2} = 1.5$ の理論下界に最も効率よく迫ることができる。
