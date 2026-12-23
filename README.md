# Causal-Factorized Active Cognitive Architecture (CF-ACA)

**Overcoming Potemkin Understanding via 4th-Order Steiner-CP Neuromodulated Dendritic Tensor Units: Formal Verification in Lean 4, Arithmetic Tensor Geometry Bounds, and Open-Weight LLM Evaluation**

- **Author:** Isamu K. Onishi (Independent Researcher, Japan; ORCID: `0009-0009-8467-1373`)
- **Zenodo Archive DOI:** `10.5281/zenodo.25578308`
- **Primary Subject:** Artificial Intelligence (`cs.AI`)
- **License:** Software & Lean 4 Formalization under **MIT License**; Paper Manuscript, Figures & Counterfactual Dataset under **CC BY 4.0** (see [`LICENSE`](LICENSE))

## Overview

Large language models (LLMs) frequently exhibit **Potemkin understanding**: they articulate formal definitions of abstract concepts with $>94\%$ accuracy while failing basic classification, constrained generation, and minimal causal-editing tasks on the same concepts, and often contradict their own generated exemplars across queries (Mancoridis et al., ICML 2025).

This repository provides a complete, self-contained theoretical, formal, and empirical framework addressing Potemkin understanding through **Causal-Factorized Active Cognitive Architecture (CF-ACA)** and **4th-Order Steiner-CP Neuromodulated Dendritic Tensor Units (NMDTUs)** operating over dyadic rational lattices $2^{-b}\mathbb{Z}$:

1. **Preprint Manuscript (`paper/`)**: Full `pdfLaTeX` source (`paper/main.tex`, `paper/figures/`) and compiled PDF (`paper/cf_aca_paper.pdf`).
2. **Machine-Checked Formal Verification (`formal/`)**: **24 theorems** proved in **Lean 4 (`v4.37.1`)** with **zero `sorry`**, **zero custom axioms** (relying solely on standard Lean kernel axioms `[propext, Classical.choice, Quot.sound]`, with 11 purely constructive zero-axiom theorems), and zero external dependencies.
3. **Zero-API Oracle-Verified Counterfactual Dataset (`experiments/data/`)**: **1,217 counterfactual quadruples (4,868 bilingual sentences)** spanning 16 concepts across Game Theory, Literary Techniques, and Psychological Biases, verified by deterministic mathematical, phonological/moraic, and Bayesian probability oracles.
4. **Phase 1 Synthetic, Critical-Rank, Memory & Semi-Symbolic NL Benchmarks (`experiments/`)**: Gradient-based validation of synthetic Potemkin elimination (`0.9790 -> 0.0000`), exact critical-rank phase transition at $R_{\mathrm{crit}} = d_c = 16$, unlabeled-stream two-timescale active forgetting up to $N = 16,384$ tokens (`L2 error 0.2587` vs. KV-cache `0.9945`, $\|\mathbf{S}_t^{\mathrm{fast}}\|_F = 0.2532$), and semi-symbolic natural-language Potemkin rate reduction (`1.0000 -> 0.1267` across all 1,217 quadruples / 16 concepts).
5. **Phase 2 Open-Weight LLM Evaluation on Official `PotemkinBenchmark` (`experiments/open_llm/`)**: Strict zero-leakage post-training and direct zero-shot evaluation of `Qwen/Qwen2.5-1.5B-Instruct` (with zero regex or handcrafted parsers) on the upstream `MarinaMancoridis/PotemkinBenchmark` (`274` human-labeled instances across `31` concepts; `58` seen-concept instances across `6` overlapping concepts and `216` strictly unseen zero-shot instances across `25` concepts), covering both frozen-backbone downstream NMDTU attachment with a 12-point ATG rank/dyadic sweep (Phase-2B) and single-parameter-matched In-Layer Transformer Decoder integration (`layers[24..27]`) with Top-4 Attention LoRA (Phase-2C).

## Key Empirical Summary

| Evaluation Regime | Baseline / Control | Proposed 4th-Order Steiner-CP NMDTU | Principal Finding |
| :--- | :--- | :--- | :--- |
| **Phase 1 Synthetic ($d_c=16$)** | Matrix ERM PR `0.9790`; Cycle-Only PR `0.9795`; 2nd-Matrix PR `0.9985` | **PR `0.0000`**, Incoherence **`0.0000`**, Valence **`1.0000`** | Sharp critical-rank phase transition at $R_{\mathrm{crit}} = 16$ |
| **Unlabeled-Stream Memory ($N=16,384$)** | Softmax KV-Cache L2 Error `0.9945` | **Two-Timescale Active Forgetting L2 Error `0.2587`** ($\|\mathbf{S}_t^{\mathrm{fast}}\|_F = 0.2532$) | Uniform fast-weight norm bound without oracle target masks |
| **Semi-Symbolic Counterfactual NL ($1,217$ quads)** | Matrix ERM PR `1.0000`; 2nd-Matrix PR `0.4289` (Valence `0.5800`) | **Challenge PR `0.1267`** (4-View PR `0.1517`; Valence **`0.8133`**) | Eliminates valence-switch additive circuit interference |
| **Phase-2B Frozen `Qwen2.5-1.5B` (5 seeds)** | Zero-Shot All-31 $\mathrm{PR}_{\mathrm{uncond}}$ `0.9562` (Psych $\mathrm{PR}_{\mathrm{cond}}$ `0.8525`); SFT Head Unseen $\mathrm{PR}_{\mathrm{cond}}$ `1.0478` | **$R=32, 2^{-4}\mathbb{Z}$ All-31 $\mathrm{PR}_{\mathrm{uncond}}$ `0.9124`** (Unseen `0.9167`); $R=16$ Psych $\mathrm{PR}_{\mathrm{cond}}$ `0.7347 ± 0.0803`, AURC **`0.4624`** | $2^{-4}\mathbb{Z}$ dyadic lattice acts as implicit high-rank regularizer |
| **Phase-2C In-Layer Decoder + Top-4 LoRA (3 seeds, exact param parity)** | Frozen `CF_PR` `0.6132`; In-Layer 2nd-Order Additive FFN Official $\mathrm{PR}_{\mathrm{uncond}}$ `1.0365 ± 0.0126` (degrades >1.0) | **`CF_PR` `0.3681 ± 0.0343`** (Valence `66.39%`); **Official $\mathrm{PR}_{\mathrm{uncond}}$ `0.9586 ± 0.0064`** ($\mathrm{PR}_{\mathrm{cond}}$ `0.9522`, Seen **`0.9310`**) | Zero-absorbing trilinear gating ($0 \cdot \tilde{v} \cdot \tilde{m} = 0$) prevents additive OOD collapse |

## Repository Structure

```text
cognitive-machine-learning/
├── README.md                                       # Project overview, key findings, and reproduction instructions
├── LICENSE                                         # MIT License (code & Lean 4) + CC BY 4.0 (paper & dataset)
├── CITATION.cff                                    # Citation File Format metadata (ORCID & Zenodo DOI)
├── .zenodo.json                                    # Zenodo archival metadata descriptor
├── paper/
│   ├── main.tex                                    # Self-contained pdfLaTeX manuscript source
│   ├── cf_aca_paper.pdf                            # Compiled PDF manuscript
│   └── figures/                                    # High-resolution diagnostic figures (Figures 1-4)
├── formal/                                         # Lean 4 (v4.37.1) formal verification suite (24 theorems, 0 sorry)
│   ├── lakefile.toml
│   ├── lean-toolchain
│   ├── CfAca.lean
│   ├── Verify.lean                                 # Executable kernel axiom audit (#print axioms) for all 24 theorems
│   └── CfAca/
│       ├── Potemkin.lean                           # Theorems 1.1-1.3: Potemkin definition, benchmark invalidation, L1 shortcuts
│       ├── Factorization.lean                      # Theorems 2.1-2.5: Cycle gap & tight single-anchor identifiability
│       ├── Dendritic.lean                          # Theorems 3.1-3.2b: Point-neuron limit & two-compartment ABDPU coincidence
│       ├── MemoryHomeostasis.lean                  # Theorems 4.1-4.3: KV divergence, homeostatic bound, metacognitive gate
│       └── NeuromodulatedTensor.lean               # Theorems 5.1a-5.6: Multi-dim affine impossibility, NMDTU, critical-rank & ATG bounds
├── experiments/
│   ├── models.py                                   # PyTorch 4th-order NMDTU, dyadic quantizer, active forgetting, gate
│   ├── tasks.py                                    # Synthetic 3-mode counterfactual benchmark & Myhill-Nerode tasks
│   ├── nl_dataset_loader.py                        # Bilingual counterfactual quadruple loader
│   ├── train_pytorch.py                            # PyTorch trainer & ATG rank/dyadic sweep runner
│   ├── cf_aca_colab.ipynb                          # Google Colab GPU execution notebook
│   ├── run_numpy_benchmark.py                      # Fast local Phase 1 benchmark & diagnostic plot generator
│   ├── run_nl_text_benchmark.py                    # 4,868-sentence semi-symbolic counterfactual NL benchmark runner
│   ├── requirements.txt                            # Python dependencies
│   ├── open_llm/                                   # Pretrained CausalLM (Qwen2.5-1.5B) NMDTU & PotemkinBenchmark suite
│   │   ├── nmdtu_llm_adapter.py                    # Downstream 4th-order Steiner-CP NMDTU + SelfNeuromodulator adapter
│   │   ├── potemkin_benchmark_eval.py              # Official MarinaMancoridis/PotemkinBenchmark direct zero-shot evaluator
│   │   ├── train_and_eval_open_llm.py              # Phase-2B 5-condition x 5-seed + 12-point ATG sweep runner
│   │   ├── inlayer_nmdtu_runner.py                 # Phase-2C parameter-matched In-Layer Decoder NMDTU + Top-4 LoRA runner
│   │   ├── plot_open_llm_results.py                # Phase-2B 3-panel figure generator
│   │   ├── plot_inlayer_results.py                 # Phase-2C 3-panel figure generator
│   │   ├── run_with_colab_cli.sh                   # Automated Colab GPU runner for Phase-2B
│   │   └── run_inlayer_colab.sh                    # Automated Colab GPU runner for Phase-2C (with auto-teardown trap)
│   ├── data/                                       # Zero-API oracle-verified counterfactual dataset (1,217 quadruples)
│   │   ├── README.md                               # Schema specification and scaling commands
│   │   ├── curated_potemkin_counterfactuals.jsonl  # 17 hand-curated seed quadruples across all 16 concepts (68 texts)
│   │   ├── generated_potemkin_nl_dataset.jsonl     # 1,200 oracle-verified quadruples (4,800 bilingual texts)
│   │   ├── generate_nl_counterfactuals.py          # Deterministic mathematical/phonological/Bayesian oracle generator
│   │   └── dataset_summary.json                    # Oracle audit summary
│   └── results/                                    # Verified JSON metrics and generated diagnostic plots
└── prototype/
    └── cf_aca_simulation.py                        # Zero-dependency standard-library minimal proof-of-concept
```

## Reproducibility Quickstart

### 1. Machine-Check All 24 Theorems in Lean 4 (`v4.37.1`)

```bash
cd formal
lake build
lake env lean Verify.lean
.lake/build/bin/verify
```

### 2. Run Phase 1 Synthetic, Critical-Rank & Semi-Symbolic Natural-Language Benchmarks (CPU / Laptop)

```bash
python3 experiments/run_numpy_benchmark.py
python3 experiments/run_nl_text_benchmark.py
python3 experiments/data/generate_nl_counterfactuals.py --num-quadruples 1200
```

### 3. Run Local Smoke Tests & Parameter-Parity Assertions for Open-LLM Pipelines

```bash
python3 experiments/open_llm/train_and_eval_open_llm.py --offline-smoke-test
python3 experiments/open_llm/inlayer_nmdtu_runner.py --smoke-test
```

### 4. Reproduce Full `Qwen/Qwen2.5-1.5B-Instruct` × Official `PotemkinBenchmark` GPU Experiments

```bash
# Phase-2B: Frozen backbone + downstream NMDTU (5 conditions x 5 seeds + 12-point ATG sweep)
python3 experiments/open_llm/train_and_eval_open_llm.py \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --seeds 42,43,44,45,46 \
  --steps 500 \
  --auto-clone-benchmark

# Phase-2C: In-Layer Decoder NMDTU vs. 2nd-Order Additive FFN + Top-4 Attention LoRA (3 seeds)
python3 experiments/open_llm/inlayer_nmdtu_runner.py \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --seeds 42,43,44 \
  --steps 240 \
  --batch-size 12 \
  --top-layers 4 \
  --lora-rank 8 \
  --inlayer-rank 16 \
  --auto-clone-benchmark
```

### 5. Compile the Paper Manuscript (`pdfLaTeX`)

```bash
cd paper
pdflatex main.tex && pdflatex main.tex
```

## AI Assistance and Verification Disclosure

Google Gemini (Gemini 4 Carbon) assisted with literature synthesis, mathematical formulation discussions, Lean 4 (`v4.37.1`) proof implementation, deterministic counterfactual dataset generator coding, PyTorch / Google Colab experimental pipeline implementation, and English manuscript drafting. All 24 theorems in `formal/` were mechanically verified by the Lean 4 kernel (`0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only), all 1,217 counterfactual quadruples were verified by deterministic mathematical, phonological, and Bayesian oracles without external generative LLM API labeling, and all reported empirical figures come directly from executed local and Google Colab NVIDIA Tesla T4 GPU benchmark runs audited by the author (Isamu K. Onishi).
