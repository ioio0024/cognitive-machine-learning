# Cognitive Machine Learning (認知機械学習理論)

**― ポチョムキン理解とコンテキスト制限を克服するための数理・神経科学的調査、新AI理論 CF-ACA、神経修飾テンソル代数（ATG評価）、Lean 4 形式証明、および実証実験・自然言語反事実データセット・オープンLLM公開ベンチマーク検証 ―**

## 1. 背景と問題意識

現在の深層学習および大規模言語モデル（LLM）は、高度な言語運用能力を示す一方で、人間の認知とは本質的に異なる構造的欠陥を抱えている。

1. **ポチョムキン理解（Potemkin Understanding）**
   人間に対してはある概念の定義や核心的設問（キーストーン）に正解すれば、その概念の応用・分類・編集も一貫して行えることが期待できる。しかしLLMは、概念の定義を94%以上の精度で正確に説明できるにもかかわらず、具体的な分類・制約付き生成・編集タスクで高い確率で破綻し、さらには自らが生成した例を別クエリで自ら否定する自己不整合（Incoherence）を起こす（[Mancoridis et al., ICML 2025](https://arxiv.org/abs/2506.21521)）。
2. **単一回路の行列代数（$\mathbf{y}=A\mathbf{x}+\mathbf{b}$）の限界と神経修飾多重回路の不在**
   人間の脳ではドーパミン（報酬接近）・セロトニン（罰・不快回避）・アセチルコリン（感覚精度）・ノルアドレナリン（予期せぬ不確実性）などの神経修飾物質が乗算的に作用し、同一の解剖学的配線から複数の機能的回路を動的に切り替えている（Circuit Multiplexing）。加法的な2階行列モデルではこの回路ゲイン切り替えを原理的に表現できない。
3. **コンテキストサイズの制限と長文ハルシネーション**
   現在のTransformer系LLMは過去のやり取りや膨大な資料をそのままコンテキスト（KVキャッシュ）に逐語蓄積するため、公称ウィンドウ長よりはるかに短い長さで情報過剰圧縮（Over-squashing）・表現崩壊（Representational Collapse）・中間情報の喪失（Lost in the Middle）を起こす。対して人間は能動的忘却と構造的抽象化・メタ認知によって少ない記憶容量で整合性を維持している。

本研究リポジトリでは、**現行機械学習の数理的限界**と**脳神経科学・多重線形テンソル幾何学（Arithmetic Tensor Geometry: ATG）**を統合した新理論 **CF-ACA（Causal-Factorized Active Cognitive Architecture：因果因数分解型・能動認知アーキテクチャ）** を構築し、**全24定理の Lean 4 形式証明（`0 sorry`）**、**Phase 1 勾配降下実証実験**、**オラクル検証付き自然言語反事実データセット（計1,217組・4,868文）**、および**オープンウェイトLLM（`Qwen/Qwen2.5-1.5B-Instruct`）× 4階NMDTU 下流接続（Phase-2B）・デコーダ層内埋め込み（Phase-2C）による公式 `PotemkinBenchmark` 直接評価**を一貫して収録している。

---

## 2. 核心的結論の要約

| 問い | 調査・形式証明・実証実験から導かれた核心的結論 |
| :--- | :--- |
| **なぜLLMはポチョムキン理解を起こし、人は起こさないのか？** | LLMは観測テキストの次トークン尤度最大化（Pearlの因果階層 第1層 $\mathcal{L}_1$）に依拠しており、適用・編集に必要な介入・反事実（$\mathcal{L}_2/\mathcal{L}_3$）やタスク横断同値性を拘束しないため、SGDの単純性バイアスにより定義用と適用用の表層ショートカットが別部分空間に分裂する。人間は感覚運動ループと能動的推論で内部モデルを検証しており、理解が浅い場合は段階的説明時に予測誤差が生じて無知を自覚する。 |
| **複数種類の神経修飾回路はテンソル代数と ATG でどう扱えるか？** | 現行MLP層の演算子は2階行列アフィン写像であり神経修飾による回路極性反転を表現できない（実測でも適用精度 `0.501` に崩壊）。基底感覚 $\mathbf{x}$・尖端予測 $\mathbf{a}$・神経修飾 $\mathbf{m}$ を結ぶ**4階テンソル素子（NMDTU）**を共通ハブ（Steiner点）を介したランク $R$ の CP 分解で実装することで計算量を $O(R(3d+K))$ へ圧縮しつつポチョムキン率 `0.000` を達成でき、さらに **Arithmetic Tensor Geometry (ATG)** が予測する臨界ランク相転移および 4-bit 2進有理格子（$2^{-4}\mathbb{Z}$）の正則化効果を実測確認した。 |
| **なぜ人は記憶容量が小さいのに長文・長期対話で破綻しないのか？** | すべてを逐語保持しない**能動的忘却（Rac1経路・睡眠中シナプス恒常性SHYによる過学習防止の正則化）**、予測誤差スパイクによるイベント分節化、海馬と新皮質の相補的学習システム（CLS）、および前頭前野（rlPFC）のメタ認知的不確実性監視が協調しているためである（$N=16{,}384$ 長文実験でも一時重みノルムが定数範囲に収まり検索誤差 `0.2101` を維持）。 |
| **実オープンLLM・公開ベンチマーク評価（凍結接続 vs. デコーダ層内埋め込み）での到達点と限界は？** | Google Colab `Tesla T4` 上での `Qwen2.5-1.5B-Instruct` 実証（Phase-2B 凍結5条件×5シード＋ATG 12点スイープ、および Phase-2C 上位4層 Attention LoRA＋デコーダ層内 FFN 埋め込み4条件×3シード）により、(1) 凍結バックボーン接続でも4階 NMDTU が `Psychology` 条件付きポチョムキン率を `0.8525 → 0.7347`（最良 `0.5405`）、4-bit量子化 $R=32$ で全体 `0.9124` へ改善すること、(2) 上位4層 LoRA 解凍によって離散領域 `Game Theory` の天井が実際に打破（`1.0000 → 0.9037`）され、ホールドアウト反事実ポチョムキン率がほぼ半減（`0.6132 → 0.3104 / 0.3681`、極性反転 `49.17% → 66.39%〜72.22%`）すること、(3) 単一パラメータ同数（層内 `201,092` パラメータ完全一致）の層内 **2階加法的 FFN** が未知概念へ無差別バイアスを注入して公開ベンチマークで破滅的干渉（`Official_PR = 1.0365`）を起こすのに対し、**層内4階乗算的 Steiner-CP NMDTU（$2^{-4}\mathbb{Z}$）** はゼロ吸収元と量子化デッドゾーンにより無関係トークンの残差ストリームを保護し、干渉を完全回避して全条件最良の全体 `PR_cond = 0.9522`（最良 `0.9057`）・`Psychology PR = 0.8648`・`Edit` 整合性（`0.8056`）を達成することを実証した。 |

---

## 3. リポジトリ構成

```text
cognitive-machine-learning/
├── README.md                                       # 研究概要・結論サマリ・構成マップ
├── docs/
│   ├── 01_potemkin_understanding_and_ml_math.md    # 第1部：ポチョムキン理解の実証分析と現行機械学習理論の数理的限界
│   ├── 02_neuroscience_vs_ann_cognition.md         # 第2部：脳神経生理学・計算論的神経科学と人工ニューラルネットの根本的差異
│   ├── 03_memory_forgetting_and_context_limits.md  # 第3部：コンテキスト制限の数理と人間の記憶・能動的忘却・次世代記憶モデル
│   ├── 04_cognitive_ml_theory_proposal.md          # 第4部：新AI理論提案「CF-ACA（因果因数分解型・能動認知アーキテクチャ）」
│   ├── 05_lean4_formal_verification.md             # 第5部：Lean 4 による CF-ACA 数理機構（全24定理）の形式証明と理論的知見
│   ├── 06_neuromodulated_tensor_and_atg.md         # 第6部：神経修飾多重回路の4階テンソル定式化と Arithmetic Tensor Geometry ランク評価
│   ├── 07_phase1_empirical_results.md              # 第7部：Phase 1 実証実験結果（4モデル比較・ATG臨界ランク相転移・能動忘却スケーリング）
│   ├── 08_open_llm_nmdtu_potemkin_design.md        # 第8部：オープンLLMへの4階NMDTU接続学習と公開 PotemkinBenchmark 直接評価の設計仕様
│   ├── 09_open_llm_potemkin_results.md             # 第9部：Phase-2B 凍結 Qwen2.5-1.5B × 4階NMDTU 公式 PotemkinBenchmark・ATG 12点スイープ実証結果
│   ├── 10_inlayer_nmdtu_lora_results.md            # 第10部：Phase-2C デコーダ層内 4階NMDTU ＋ 上位4層 Attention LoRA 連結学習の実証結果
│   └── references.md                               # 一次文献・学術参考文献一覧（61文献）
├── formal/                                         # Lean 4 (v4.37.1) 形式証明パッケージ（0 sorry・外部依存ゼロ・全24定理）
│   ├── lakefile.toml
│   ├── lean-toolchain
│   ├── CfAca.lean
│   ├── Verify.lean                                 # 全24定理の公理監査 (#print axioms) & 検証実行バイナリ
│   └── CfAca/
│       ├── Potemkin.lean                           # ポチョムキン理解の定義・ベンチマーク無効化系・L1脆弱性の証明
│       ├── Factorization.lean                      # サイクル整合性の限界と単一アンカー反事実識別の最小必要十分定理
│       ├── Dendritic.lean                          # 点ニューロンの線形分離不可能性と二区画樹状突起 (ABDPU) の表現力証明
│       ├── MemoryHomeostasis.lean                  # KVキャッシュ発散と能動的忘却による定数上界・メタ認知棄却の健全性証明
│       └── NeuromodulatedTensor.lean               # 行列アフィンの回路切替不可能性・4階CPテンソル素子 (NMDTU)・ATGスペクトル下界証明
├── experiments/                                    # Phase 1〜2 実証実験スイート・自然言語反事実データ・Open-LLM 接続評価系
│   ├── models.py                                   # NMDTU 4階テンソル素子・2進量子化・能動忘却メモリ・メタ認知ゲートの PyTorch 実装
│   ├── tasks.py                                    # 3モード反事実ポチョムキンベンチマーク & DFA Myhill-Nerode 世界モデル課題
│   ├── nl_dataset_loader.py                        # 自然言語反事実データセット (JSONL) 一括ローダー
│   ├── train_pytorch.py                            # PyTorch 学習・ATGランクスイープ・Google Drive 自動チェックポイント再開ランナー
│   ├── cf_aca_colab.ipynb                          # Google Colab (L4/A100/G4) 実行用ノートブック
│   ├── run_numpy_benchmark.py                      # ローカル Apple Silicon 高速実測 & 3パネル相転移グラフ生成スクリプト
│   ├── run_nl_text_benchmark.py                    # バイリンガル反事実自然言語データ (4,868文) 上の4モデル実証ランナー
│   ├── requirements.txt                            # Python 依存パッケージ定義
│   ├── open_llm/                                   # オープンウェイトLLM (Qwen2.5 / Gemma-2 等) × 4階NMDTU 接続・デコーダ層内埋め込み評価系
│   │   ├── nmdtu_llm_adapter.py                    # 正規表現ゼロの CausalLM 隠れ空間 4階 Steiner-CP NMDTU + 自己推定神経修飾アダプタ
│   │   ├── potemkin_benchmark_eval.py              # 公式 MarinaMancoridis/PotemkinBenchmark (31概念274事例・4課題+不整合率) 直接評価器
│   │   ├── train_and_eval_open_llm.py              # Phase-2B 5条件比較・5シード統計・ATG 12点ランク/量子化スイープ統合ランナー
│   │   ├── inlayer_nmdtu_runner.py                 # Phase-2C デコーダ層内 (layers[-4:]) 4階NMDTU + Attention LoRA パラメータ同数比較ランナー
│   │   ├── plot_open_llm_results.py                # Phase-2B 3パネル診断プロット生成スクリプト
│   │   ├── plot_inlayer_results.py                 # Phase-2C 層内NMDTU 3パネル診断プロット生成スクリプト
│   │   ├── run_with_colab_cli.sh                   # Phase-2B google-colab-cli 自動実行・回収・停止スクリプト
│   │   └── run_inlayer_colab.sh                    # Phase-2C google-colab-cli 自動実行・回収・即時VM停止スクリプト
│   ├── data/                                       # 外部API不要の自然言語反事実データセット（3領域・全16概念）
│   │   ├── README.md                               # データスキーマと拡張手順
│   │   ├── curated_potemkin_counterfactuals.jsonl  # 全16概念を網羅した日英厳選反事実シード（17組 = 68文）
│   │   ├── generated_potemkin_nl_dataset.jsonl     # オラクル検証付き自然言語反事実データ（1,200組 = 4,800文）
│   │   ├── generate_nl_counterfactuals.py          # 数理・音韻・ベイズ確率オラクル付き自然言語生成器
│   │   └── dataset_summary.json                    # オラクル検証通過サマリ
│   └── results/
│       ├── phase1_metrics.json                     # Phase 1 実測メトリクスデータ
│       ├── phase1_benchmark_plots.png              # 4モデル比較・ATGランク相転移・長文スケーリング診断プロット
│       ├── nl_text_benchmark_metrics.json          # 自然言語反事実ベンチマーク実測メトリクス
│       ├── nl_text_benchmark_plots.png             # 自然言語ポチョムキン率削減プロット
│       ├── open_llm_potemkin_plots.png             # Phase-2B Qwen2.5-1.5B × 公式 PotemkinBenchmark & ATG 12点スイーププロット
│       ├── inlayer_nmdtu_plots.png                 # Phase-2C デコーダ層内 4階NMDTU vs 2階加法的FFN + Top-4 LoRA 診断プロット
│       └── open_llm/
│           ├── open_llm_potemkin_results.json      # Phase-2B Colab Tesla T4 実測メトリクスデータ（5条件×5シード + ATG 12点スイープ）
│           └── inlayer_nmdtu_results.json          # Phase-2C Colab Tesla T4 実測メトリクスデータ（層内4条件×3シード）
└── prototype/
    └── cf_aca_simulation.py                        # Python 標準ライブラリのみで動く最小概念実証コード
```

## 4. 再現・実行方法

- **Lean 4 形式証明（全24定理）のビルド・公理検証**：
  ```bash
  cd formal && lake build && .lake/build/bin/verify
  ```
- **Phase 1 実証ベンチマーク＆自然言語反事実ベンチマーク（ローカル Mac）**：
  ```bash
  python3 experiments/run_numpy_benchmark.py
  python3 experiments/run_nl_text_benchmark.py
  ```
- **自然言語反事実データセットの検証・追加生成（外部 API 不要）**：
  ```bash
  python3 experiments/data/generate_nl_counterfactuals.py --num-quadruples 1200
  ```
- **オープンLLM × 4階NMDTU（Phase-2B 下流接続 / Phase-2C デコーダ層内埋め込み）ローカルスモーク検証（Colab不使用）**：
  ```bash
  python3 experiments/open_llm/train_and_eval_open_llm.py --offline-smoke-test
  python3 experiments/open_llm/inlayer_nmdtu_runner.py --smoke-test
  ```
- **Google Colab GPU 実験（Phase-2B / Phase-2C）と診断プロット再生成**：
  ```bash
  bash experiments/open_llm/run_with_colab_cli.sh --gpu A100 --model Qwen/Qwen2.5-1.5B-Instruct --seeds 42,43,44,45,46 --steps 500
  python3 experiments/open_llm/plot_open_llm_results.py
  bash experiments/open_llm/run_inlayer_colab.sh --gpu A100 --model Qwen/Qwen2.5-1.5B-Instruct --seeds 42,43,44 --steps 240 --batch-size 12
  python3 experiments/open_llm/plot_inlayer_results.py
  ```
