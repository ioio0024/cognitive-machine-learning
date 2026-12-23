# Empirical Benchmark Summary (`experiments/`)

This document summarizes the verified experimental artifacts archived under `experiments/results/`.

## 1. Phase 1 Synthetic, ATG & Long-Context Scaling (`phase1_metrics.json`)

- **4-Model Compositional Ablation ($d_c = 16$, $4,000$ test instances)**:
  - `baseline_matrix_erm`: Define `1.0000`, Apply `0.5105`, Valence `0.4930`, Potemkin Rate `0.9790`, Incoherence `1.0000`.
  - `cycle_only`: Define `1.0000`, Apply `0.5102`, Valence `0.4940`, Potemkin Rate `0.9795`, Incoherence `0.0000`.
  - `cf_aca_factorized_matrix` (2nd-order additive): Define `1.0000`, Apply `0.5008`, Valence `0.5260`, Potemkin Rate `0.9985`, Incoherence `0.0000`.
  - `cf_aca_nmdtu` (4th-order Steiner-CP, $R=16$): Define **`1.0000`**, Apply **`1.0000`**, Valence **`1.0000`**, Potemkin Rate **`0.0000`**, Incoherence **`0.0000`**.
- **ATG Steiner-Hub Rank Sweep ($R \in \{1, 2, 4, 8, 12, 16, 24, 32\}$)**:
  Tracks theoretical ceiling $0.5 + R/(2d_c)$ and undergoes an exact phase transition to `PR = 0.0000` at $R_{\mathrm{crit}} = d_c = 16$ (`0.0305` dyadic boundary residual at $2^{-4}\mathbb{Z}$, vanishing to `0.0000` at $R=24$).
- **Long-Context Active Forgetting ($N = 64 \dots 16,384$)**:
  At $N = 16,384$, softmax KV-cache retrieval L2 error degrades to `0.9965` (target attention mass `0.0042`), whereas CF-ACA active forgetting maintains L2 error **`0.2101`** with bounded fast-weight Frobenius norm $\|\mathbf{S}_t\|_F = 0.2053$.

## 2. Bilingual Counterfactual Natural-Language Benchmark (`nl_text_benchmark_metrics.json`)

Evaluated on $1,200$ held-out sentences ($300$ quadruples; zero oracle access at test time):
- `baseline_matrix_erm`: NL Potemkin Rate `1.0000`, Valence Switch `0.1767`, Incoherence `0.8133`.
- `cycle_only`: NL Potemkin Rate `1.0000`, Valence Switch `0.1900`, Incoherence `0.0000`.
- `cf_aca_factorized_matrix` (2nd-order): NL Potemkin Rate `0.4333`, Valence Switch `0.4400`, Incoherence `0.0000`.
- `cf_aca_nmdtu` (4th-order): NL Potemkin Rate **`0.1222`** (87.8% reduction), Anchor **`0.9633`**, Surface **`1.0000`**, Causal Edit **`0.9533`**, Valence Switch **`0.8633`**, Incoherence **`0.0000`**.

## 3. Phase-2B & Phase-2C Open-Weight LLM (`Qwen/Qwen2.5-1.5B-Instruct`) Evaluations

Executed on NVIDIA Tesla T4 GPUs with strict zero-leakage separation between counterfactual post-training (`977` train / `240` held-out validation quadruples) and official zero-shot `MarinaMancoridis/PotemkinBenchmark` evaluation (`274` human-labeled instances across `31` concepts; `216` unseen zero-shot instances):

- **Phase-2B (`open_llm/open_llm_potemkin_results.json`, Frozen Backbone, 5 Seeds `42..46`)**:
  - `pretrained_zero_shot`: Define `0.8065`, Official $\mathrm{PR}_{\mathrm{cond}} = 0.9593$, Psychology $\mathrm{PR}_{\mathrm{cond}} = 0.8525$, Causal-Edit counterexample accuracy `0.0000`.
  - `lora_sft` ($\mathcal{L}_1$ head): Unseen $\mathrm{PR}_{\mathrm{cond}}$ degrades to `1.0478 ± 0.0193`.
  - `cf_aca_nmdtu_4th` ($R=16$): Best Official All-31 $\mathrm{PR}_{\mathrm{cond}} = 0.9442 \pm 0.0231$, Unseen $\mathrm{PR}_{\mathrm{cond}} = 0.9452 \pm 0.0262$, Psychology $\mathrm{PR}_{\mathrm{cond}} = \mathbf{0.7347 \pm 0.0803}$ (best seed `0.5405`), Unseen AURC `0.4624 ± 0.0165`. Across the 12-point ATG sweep, $2^{-4}\mathbb{Z}$ dyadic quantization stabilizes $R=32$ to achieve Official $\mathrm{PR}_{\mathrm{uncond}} = \mathbf{0.9124}$ (Unseen `0.9167`).
- **Phase-2C (`open_llm/inlayer_nmdtu_results.json`, In-Layer Decoder `layers[24..27]` + Top-4 Attention LoRA, 3 Seeds `42..44`, Exact Parameter Parity)**:
  - `frozen_nmdtu_head`: Held-out `CF_PR = 0.6132 ± 0.0014` (Valence `0.4917 ± 0.0024`), Official $\mathrm{PR}_{\mathrm{uncond}} = 0.9635 \pm 0.0112$.
  - `unfrozen_lora_sft` ($\mathcal{L}_1$ only): Unlocks Game Theory (`1.0000 -> 0.9037 ± 0.0323`, $\mathrm{PR}_{\mathrm{cond}} = 0.8489 \pm 0.0247$) and Anchor/CausalEdit separation (`87.50% / 87.92%`), but fails Surface shift (`64.72%`) and Valence switch (`45.56%`).
  - `unfrozen_lora_matrix_2nd` (`311,296` LoRA + `201,092` In-Layer 2nd-order additive FFN params): Cuts `CF_PR` to `0.3104 ± 0.0120` (Valence `0.7222`), but suffers zero-shot out-of-distribution degradation across all 3 seeds on Official `PotemkinBenchmark` ($\mathrm{PR}_{\mathrm{uncond}} = 1.0365 \pm 0.0126$, Unseen `1.0278 ± 0.0245`).
  - `unfrozen_inlayer_nmdtu_4th` (`311,296` LoRA + `201,092` In-Layer 4th-order Steiner-CP NMDTU params, $R=16, 2^{-4}\mathbb{Z}$): Cuts `CF_PR` to **`0.3681 ± 0.0343`** (best seed `0.3104`, Valence **`0.6639 ± 0.0097`**) while completely preventing additive zero-shot interference ($\mathrm{PR}_{\mathrm{uncond}} = \mathbf{0.9586 \pm 0.0064}$, best All-31 $\mathrm{PR}_{\mathrm{cond}} = \mathbf{0.9522 \pm 0.0332}$ [Seed 43 `0.9057`], best Seen $\mathrm{PR} = \mathbf{0.9310 \pm 0.0199}$, best Psychology $\mathrm{PR} = \mathbf{0.8648 \pm 0.0413}$ [Seed 44 `0.8108`], best Literature $\mathrm{PR}_{\mathrm{cond}} = \mathbf{0.9422 \pm 0.0395}$, and best Edit self-incoherence **`0.8056 ± 0.1389`**).
