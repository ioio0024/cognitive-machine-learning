# CF-ACA Natural-Language Counterfactual Intervention Dataset (`experiments/data/`)

Google AI Studio 等の外部 API を一切使用せず、**厳選自然言語シード（3領域・全16概念・日英バイリンガル）**と**決定論的オラクル検証付きコンポジショナル自然言語生成器**によって構築された、ポチョムキン汚染ゼロの反事実介入データセットです。

## 1. 収録ファイル一覧

| ファイル名 | 規模 | 内容 |
| :--- | :--- | :--- |
| `curated_potemkin_counterfactuals.jsonl` | **17組（計68文 + 定義17件）** | `Potemkin Benchmark` の3領域（ゲーム理論・文学技法・心理バイアス）にわたる **全16種類の概念**（パレート最適、ナッシュ均衡、強支配戦略、ゼロサムゲーム、ABAB韻律、定型五七五俳句、状況的皮肉、頭韻法、交差配列法、サンクコストの誤謬、生存者バイアス、ベースレート無視、確証バイアス、ギャンブラーの誤謬、フレーミング効果、アンカリング効果）を網羅した厳選自然言語レコード。 |
| `generated_potemkin_nl_dataset.jsonl` | **1,200組（計4,800文 + 定義）** | 数理・音韻・ベイズ確率オラクルによって真偽ラベルが100%機械保証された自然言語反事実4つ組データセット（`--num-quadruples` 引数により数万〜数十万組へ任意に拡張可能）。 |
| `generate_nl_counterfactuals.py` | Python生成器 | 外部依存・API課金ゼロの決定論的オラクル検証付きデータセット生成スクリプト。 |
| `dataset_summary.json` | 監査レポート | 生成件数・ドメイン分布・全オラクル検証アサーションの通過記録。 |

（親ディレクトリの [`experiments/nl_dataset_loader.py`](../nl_dataset_loader.py) から合計 **1,217組・4,868文** のペアバッチとして一括ロード可能。）

## 2. データスキーマ（Lean 4 定理 2.4a & 5.2 との1対1対応）

各 JSONL 行は、単一の概念 `concept` に対して以下の構造を持つ **反事実4つ組（Counterfactual Quadruple）** を格納しています。

- `keystone_definition` ($\mathcal{D}_{\text{def}}$)：概念の形式的な定義文（キーストーン設問）。
- `anchor_positive` ($(\mathbf{g}, \mathbf{x}),\ m=+1 \implies y=1$)：概念の因果条件 $\mathbf{g}$ を満たす標準的な自然言語正例。
- `surface_intervention` ($\mathrm{do}(\mathbf{x} \leftarrow \mathbf{x}'),\ m=+1 \implies y=1$)：因果構造 $\mathbf{g}$ を完全に保ったまま、話題ジャンル（例：企業契約→離島医療、自然詩→サーバー運用詩）や撹乱語彙を書き換えた表層介入文（`SurfaceInvariant` 学習用）。
- `causal_counterfactual_edit` ($\mathrm{do}(g_k \leftarrow \neg g_k),\ m=+1 \implies y=0$)：元の正例と90%以上の表層語彙（例：「すでに5億円を投じた」「既存システムを継続した」等）を共有しつつ、**必要因果条件を1箇所だけ変更して真理値を厳密に反転させた最小反事実編集文**（ショートカット学習器を確実に炙り出す `CausallySensitive` 学習用）。
- `valence_switched_counterfactual` ($\mathrm{do}(m \leftarrow -1) \implies y \text{ 反転}$)：同一の数値・構造に対して評価極性を「利益・報酬最大化（快：$m=+1$）」から「損失・負担・ペナルティ最小化や除外規定（不快・抑制：$m=-1$）」へ反転させた文（4階テンソル素子 NMDTU の多重回路切り替え学習用）。

## 3. 再生成・スケールアップ方法

```bash
# デフォルト（1,200組 = 4,800文）の生成と検証
python3 experiments/data/generate_nl_counterfactuals.py --num-quadruples 1200

# Google Colab 等での大規模学習向けに 20,000組（80,000文）へ拡張する場合
python3 experiments/data/generate_nl_counterfactuals.py --num-quadruples 20000
```
