# CF-ACA Natural-Language Counterfactual Intervention Dataset (`experiments/data/`)

A zero-API, Potemkin-contamination-free bilingual (English and Japanese) counterfactual natural-language benchmark built from **hand-curated seed quadruples** across 16 formal concepts and a **deterministic compositional generator verified by exact mathematical, phonological/moraic, and Bayesian probability oracles**.

## 1. Included Files

| File | Scale | Description |
| :--- | :--- | :--- |
| `curated_potemkin_counterfactuals.jsonl` | **17 quadruples (68 texts + 17 definitions)** | Hand-curated bilingual seed quadruples covering all **16 concepts** across Game Theory (Pareto optimality, Nash equilibrium, strict dominance, zero-sum games), Literary Techniques (ABAB rhyme, 5-7-5 haiku, situational irony, alliteration, chiasmus), and Psychological Biases (sunk-cost fallacy, survivorship bias, base-rate neglect, confirmation bias, gambler's fallacy, framing effect, anchoring). |
| `generated_potemkin_nl_dataset.jsonl` | **1,200 quadruples (4,800 texts + definitions)** | Procedurally generated bilingual counterfactual quadruples whose ground-truth labels are 100% verified by exact mathematical, phonological, and Bayesian programmatic oracles. |
| `generate_nl_counterfactuals.py` | Python Generator | Zero-dependency, zero-API deterministic counterfactual generator with built-in oracle assertions. |
| `dataset_summary.json` | Audit Report | Domain distribution and 100% oracle assertion pass record. |

Combined via [`experiments/nl_dataset_loader.py`](../nl_dataset_loader.py), the suite provides **1,217 counterfactual quadruples (4,868 paired natural-language sentences)**.

## 2. Schema (1-to-1 Alignment with Lean 4 Theorems 2.4a & 5.2)

Each JSONL record stores a **Counterfactual Quadruple** for a target `concept`:

- `keystone_definition` ($\mathcal{D}_{\mathrm{def}}$): Formal necessary-and-sufficient conceptual definition.
- `anchor_positive` ($(\mathbf{g}, \mathbf{x}),\ m=+1 \implies y=1$): Canonical natural-language instance satisfying structural causal predicate $\mathbf{g}$.
- `surface_intervention` ($\mathrm{do}(\mathbf{x} \leftarrow \mathbf{x}'),\ m=+1 \implies y=1$): Surface domain/register shift preserving exact structural invariants $\mathbf{g}$ (`SurfaceInvariant` supervision).
- `causal_counterfactual_edit` ($\mathrm{do}(g_k \leftarrow \neg g_k),\ m=+1 \implies y=0$): Minimal causal edit sharing $>90\%$ surface lexical overlap with `anchor_positive` while altering a single necessary structural condition to flip truth value (`CausallySensitive` supervision).
- `valence_switched_counterfactual` ($\mathrm{do}(m \leftarrow -1)$): Reverses evaluative polarity from reward maximization ($m=+1$) to loss/penalty minimization or statutory exception framing ($m=-1$), balanced $50\%/50\%$ across positive and negative labels (`NMDTU` valence-multiplexing supervision).

## 3. Regeneration and Scaling

```bash
# Regenerate and verify the default 1,200 quadruples (4,800 sentences)
python3 experiments/data/generate_nl_counterfactuals.py --num-quadruples 1200

# Scale up to 20,000 quadruples (80,000 sentences) for large-scale GPU training
python3 experiments/data/generate_nl_counterfactuals.py --num-quadruples 20000
```
