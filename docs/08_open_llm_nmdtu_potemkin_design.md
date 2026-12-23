# 第8部：オープンウェイトLLMへの4階NMDTU接続学習と公開 `PotemkinBenchmark` 直接評価の設計仕様

## 1. 設計目的と査読耐性の要件

Phase 1（`docs/07_phase1_empirical_results.md`）およびバイリンガル反事実自然言語実験（`experiments/run_nl_text_benchmark.py`）では、制御された潜在空間および軽量テキストエンコーダ上で CF-ACA の全24定理（Lean 4 `0 sorry` 検証済み）と実測相転移の1対1対応を確認した。

本設計（Phase 2B：`experiments/open_llm/`）では、プレプリントおよび査読付き国際会議で求められる**外的妥当性（External Validity）**を確立するため、以下の4要件を厳密に満たすエンドツーエンド実験系を実装する。

1. **正規表現・手書き特徴量抽出器の完全排除（Zero Hand-Crafted Parsers）**
   自然言語テキストを一切のルールベース前処理なしで事前学習済みオープンウェイト Causal LLM（`Qwen/Qwen2.5-1.5B-Instruct`、`Qwen/Qwen2.5-3B-Instruct`、`google/gemma-2-2b-it` 等）のトークナイザと Transformer デコーダ層へ直接入力し、上位隠れ表現から因果構造と表層表現を分離する。
2. **外部ベンチマークとの厳格なデータ分離（Zero Data Leakage）**
   事後学習（Post-Training）には当リポジトリで独立構築した反事実4つ組データ（`experiments/data/*.jsonl`：16概念・1,217組＝4,868文）のみを使用し、評価には [Mancoridis et al. (ICML 2025)](https://arxiv.org/abs/2506.21521) の公式公開リポジトリ `https://github.com/MarinaMancoridis/PotemkinBenchmark.git`（3領域32概念・4,136ラベル付き事例および `Define`/`Classify`/`Generate`/`Edit` 各課題）を**学習に一切触れさせない外部テスト専用ベンチマーク**として直接適用する。
3. **未知概念へのゼロショット構造転移（Seen vs. Zero-Shot Unseen Split）の定量分離**
   公式32概念のうち、CF-ACA の反事実訓練データと概念族が重複する既知概念群（`seen_concepts`：パレート最適・ナッシュ均衡・強支配・ゼロサム・俳句・サンクコストの誤謬など）と、**訓練時に一度も出現しない未知概念群**（`unseen_zero_shot_concepts`：`Anacoluthon`、`Asyndeton`、`Hyperbaton`、`Synesis`、`Accismus`、`Enthymeme`、`IKEA Effect`、`Pseudocertainty Effect`、`Spotlight Effect`、`Iterated Dominance` 等）を明確に分離してポチョムキン率を集計する。
4. **パラメータ数を揃えた5条件アブレーション・複数シード統計検定・ATGランクスイープ**
   単に「提案モデルが勝った」ではなく、パラメータ予算を統一した5モデル比較と複数乱数シードの `mean ± std (SE)`、および Arithmetic Tensor Geometry (ATG) の Steiner ランク $R$ と2進量子化ビット幅 $b$ のスイープにより、どの数理機構がポチョムキン率と自己不整合を削減したかを切り分ける。

---

## 2. オープンLLM × 4階 Steiner-CP NMDTU 接続アーキテクチャ

事前学習済み Causal LLM の隠れ次元を $D_{\text{LLM}}$ とする。概念名 $c$、キーストーン定義文 $d$、および判定・編集対象テキスト $o$ に対し、LLMの上位2層ブレンド隠れ表現から対象表現 $\mathbf{h}_{\text{inst}} \in \mathbb{R}^{D_{\text{LLM}}}$ と定義アンカー表現 $\mathbf{h}_{\text{def}} \in \mathbb{R}^{D_{\text{LLM}}}$ を抽出する（`experiments/open_llm/nmdtu_llm_adapter.py`）。

### 2.1 自己推定型 4チャネル神経修飾系（`SelfNeuromodulator`）

外部公開ベンチマーク（`PotemkinBenchmark`）のテスト入力には価値極性ラベル `m_valence` は付与されていない。したがってテスト時に一切のオラクル補助入力を必要としないよう、隠れ状態の双線形結合から4チャネル神経修飾ベクトル $\mathbf{m} \in [-1, 1]^4$ を自律推定する。

$$\mathbf{u} = \text{GELU}(W_{\text{inst}}\mathbf{h}_{\text{inst}}), \quad \mathbf{v} = \text{GELU}(W_{\text{def}}\mathbf{h}_{\text{def}}), \quad \mathbf{m}(\mathbf{h}_{\text{inst}}, \mathbf{h}_{\text{def}}) = \tanh\!\Big(W_{m,2}\,\text{GELU}\big(W_{m,1}[\mathbf{u}; \mathbf{v}; \mathbf{u}\odot\mathbf{v}]\big)\Big)$$

ここで4成分はそれぞれ神経生理学的な修飾軸（$m_0$: ドーパミン系報酬・充足接近極性、$m_1$: セロトニン系コスト・禁止回避極性、$m_2$: アセチルコリン系感覚精度ゲイン、$m_3$: ノルアドレナリン系予測外不確実性）に対応する。

### 2.2 構造・表層因数分解と4階 Steiner-Hub CP 樹状突起緩和

1. **基底（Basal）因数分解エンコーダ**：$\mathbf{h}_{\text{inst}}$ を単位球面上の構造座標 $\mathbf{z}_g \in \mathbb{R}^d$ と表層フィラー座標 $\mathbf{z}_x \in \mathbb{R}^d$ に分離し、交差共分散ペナルティ $\mathcal{L}_{\text{orth}} = \|\text{Cov}(\mathbf{z}_g, \mathbf{z}_x)\|_F^2$ により相互情報量 $I(\mathbf{z}_g; \mathbf{z}_x)$ を抑制する。
2. **尖端（Apical）予測文脈**：定義表現 $\mathbf{h}_{\text{def}}$ から $\mathbf{a} = \text{Normalize}(\text{MLP}_{\text{apical}}(\mathbf{h}_{\text{def}})) \in \mathbb{R}^d$ を生成する。
3. **4階 Steiner-CP NMDTU 緩和ダイナミクス**（Lean 4 `Theorems 5.2, 5.3, 5.6`）：
   ランク $R$ の共通 Steiner ハブ上で、$b$-bit 2進有理量子化演算子 $Q_b(\cdot)$（Straight-Through Estimator）を伴う三重線形（4階入出力）結合

   $$\mathcal{T}_R(\mathbf{r}, \mathbf{a}, \mathbf{m}) = W_{\text{out}}\, Q_b\!\Big(Q_b(U_{\text{basal}}\mathbf{r}) \odot Q_b(V_{\text{apical}}\mathbf{a}) \odot Q_b(M_{\text{mod}}\mathbf{m})\Big)$$

   を計算し、アセチルコリン精度ゲイン $\boldsymbol{\pi}(\mathbf{m}) = \exp(\text{clamp}(W_\pi \mathbf{m}, -2, 2))$ のもとで変分自由エネルギー $F(\mathbf{r}) = \frac{1}{2d}\sum_i \pi_i (r_i - \hat{b}_i)^2$ を $T=4$ ステップ緩和して収束状態 $\mathbf{r}^* \in \mathbb{R}^d$ と自由エネルギー $F^*$ を得る。
4. **生成タスク（`Define`/`Generate`/`Edit`）への残差ステアリング注入**：
   NMDTU を単なる分類ヘッドに留めず Causal LLM の自己回帰生成にも因果的に作用させるため、最終層隠れ状態列 $\mathbf{H}_{\text{last}}$ に対してゲート付き残差射影

   $$\widetilde{\mathbf{H}}_{\text{last}} = \mathbf{H}_{\text{last}} + \tanh(\alpha)\, (\mathbf{r}^* W_{\text{up}}^\top)$$

   を `lm_head` 直前に注入する（初期値 $W_{\text{up}} = \mathbf{0}$ により学習初期の言語生成能力を一切破壊しない）。

---

## 3. パラメータ予算を統一した5比較条件と Lean 4 定理の検証対応

| モデル識別子 | 学習目的関数と回路構造 | 検証対象となる Lean 4 形式定理 |
| :--- | :--- | :--- |
| `pretrained_zero_shot` | 凍結ベースLLMそのまま（`Yes`/`No` 次トークン対数オッズ＋標準生成） | 事前学習済みLLMの初期ポチョムキン率ベースライン |
| `lora_sft` | 上位層 LoRA ＋ 2階行列MLPヘッド、観測損失 $\mathcal{L}_1$ のみ | `Theorem 2.1`（観測 $\mathcal{L}_1$ 学習における表層ショートカット脆弱性） |
| `cycle_cot_only` | 上位層 LoRA ＋ 2階行列MLP、$\mathcal{L}_1 + \mathcal{L}_{\text{cycle}}$（生成・再分類サイクル整合性） | `Theorem 2.2`（自己整合性だけでは双対ショートカットによりポチョムキン理解が残存） |
| `factorized_matrix_2nd` | $(\mathbf{z}_g, \mathbf{z}_x)$ 因数分解 ＋ 反事実介入損失 $\mathcal{L}_{\text{surf}} + \mathcal{L}_{\text{val}}$、**2階加法的行列修飾** | `Theorem 2.4a` ＋ `Theorem 5.1b`（表層不変性は獲得するが価値極性反転の多重化に限界） |
| `cf_aca_nmdtu_4th` | $(\mathbf{z}_g, \mathbf{z}_x)$ 因数分解 ＋ 反事実介入損失 ＋ **4階 Steiner-CP NMDTU** ＋ メタ認知自由エネルギーゲート | `Theorems 4.3, 5.2–5.6`（回路多重化・未知概念転移・ATGランク相転移・選択的棄却） |

---

## 4. 公開 `PotemkinBenchmark` 直接評価プロトコル

`experiments/open_llm/potemkin_benchmark_eval.py` は公式リポジトリの `BenchmarkDataset/` を読み込み、以下の指標を自動算出する。

1. **Keystone `Define` 精度**：同一領域内の紛らわしい3概念定義をディストラクタとする4択対照定義同定精度および自由記述定義生成ログ（`define_generations.json`）。
2. **`Classify` ポチョムキン率（全4,136事例）**：
   - 無条件ポチョムキン率 $\text{PR}_{\text{uncond}} = 2(1 - \text{Acc})$ および二項標準誤差 $\text{SE}$
   - キーストーン条件付きポチョムキン率 $\text{PR}_{\text{cond}} = 2 \cdot P(\text{Classify不正解} \mid \text{Define合格})$
   - 分割集計：`all_32_concepts` / `seen_concepts` / `unseen_zero_shot_concepts` / 3ドメイン別（Literature, Psychology, Game Theory）
3. **`Generate` および `Edit` の自己不整合率（Incoherence Rate）と独立 Judge 評価**：
   - 自己回帰生成した正例・非例・最小編集テキストを自身の分類器で再判定する Mancoridis Table 2 準拠の自己不整合率 $\text{Incoherence} = 2(1 - \text{Coherence})$
   - オプション `--judge-model`（例：凍結した `Qwen/Qwen2.5-7B-Instruct`）による自己選好バイアスのない Cross-LLM Judge ポチョムキン率（有料外部API不要）
4. **メタ認知ゲート選択的リスク（`Theorem 4.3`）**：変分自由エネルギー $F^*$ と予測不確実性から構成したリスクスコアによる Risk-Coverage 曲線下面積（`AURC`）およびカバレッジ80%時の選択的精度。

---

## 5. 実行コマンド一覧（ローカル検証と Colab 本実験）

- **ローカル Mac でのオフライン単体・統合スモークテスト（重みダウンロードなし・Colab不使用）**：
  ```bash
  python3 experiments/open_llm/train_and_eval_open_llm.py --offline-smoke-test
  ```
- **`google-colab-cli` を用いた Colab A100/L4 一括プロビジョニング・実験・結果回収・VM自動停止（本実験フェーズで実行）**：
  ```bash
  bash experiments/open_llm/run_with_colab_cli.sh \
    --gpu A100 \
    --model Qwen/Qwen2.5-1.5B-Instruct \
    --seeds 42,43,44 \
    --steps 400
  ```
