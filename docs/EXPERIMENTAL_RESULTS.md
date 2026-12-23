# Empirical Benchmark Summary (`experiments/`)

This document summarizes the verified experimental artifacts archived under `experiments/results/`.

## 1. Phase 1 Synthetic, Critical-Rank Sweep & Long-Context Scaling (`phase1_metrics.json`)

- **4-Model Compositional Ablation ($d_c = 16$, $4,000$ test instances)**:
  - `baseline_matrix_erm`: Define `1.0000`, Apply `0.5105`, Valence `0.4930`, Potemkin Rate `0.9790`, Incoherence `1.0000`.
  - `cycle_only`: Define `1.0000`, Apply `0.5102`, Valence `0.4940`, Potemkin Rate `0.9795`, Incoherence `0.0000`.
  - `cf_aca_factorized_matrix` (2nd-order additive): Define `1.0000`, Apply `0.5008`, Valence `0.5260`, Potemkin Rate `0.9985`, Incoherence `0.0000`.
  - `cf_aca_nmdtu` (4th-order Steiner-CP, $R=16$): Define **`1.0000`**, Apply **`1.0000`**, Valence **`1.0000`**, Potemkin Rate **`0.0000`**, Incoherence **`0.0000`**.
- **ATG Steiner-Hub Rank Sweep ($R \in \{1, 2, 4, 8, 12, 16, 24, 32\}$)**:
  Tracks theoretical ceiling $0.5 + R/(2d_c)$ (Theorem 5.5) and undergoes an exact phase transition to `PR = 0.0000` at $R_{\mathrm{crit}} = d_c = 16$ (`0.0305` dyadic boundary residual at $2^{-4}\mathbb{Z}$, vanishing to `0.0000` at $R=24$).
- **Unlabeled-Stream Two-Timescale Active Forgetting ($N = 64 \dots 16,384$, 16-trial mean, zero oracle target mask)**:
  At $N = 16,384$, softmax KV-cache retrieval L2 error degrades to `0.9945` (target attention mass `0.0056`), whereas CF-ACA two-timescale surprise-gated active forgetting ($\tau_{\mathrm{cons}}=4.0, \tau_{\mathrm{fast}}=2.2$) maintains L2 error **`0.2587`** (`0.2085` at $N=4,096$) with homeostatically bounded fast-weight Frobenius norm $\|\mathbf{S}_t^{\mathrm{fast}}\|_F = 0.2532$ (total $\|\mathbf{S}_t^{\mathrm{cons}} + \mathbf{S}_t^{\mathrm{fast}}\|_F = 2.3097$).

## 2. Semi-Symbolic Bilingual Counterfactual Natural-Language Benchmark (`nl_text_benchmark_metrics.json`)

Evaluated across all $1,217$ quadruples ($4,868$ sentences spanning $16$ concepts: $917$ train / $300$ held-out test quadruples $= 1,200$ test sentences) using a 12D valence-agnostic structural parser + 128D hashed character 3-grams and model-agnostic paired latent surface invariance $\|\mathbf{b}(\omega) - \mathbf{b}(\mathrm{do}(x'))\|_2^2$:
- `baseline_matrix_erm`: Challenge NL PR `1.0000` (4-View PR `0.8617`), Valence Switch `0.1667`, Incoherence `1.0000`.
- `cycle_only`: Challenge NL PR `1.0000` (4-View PR `0.8600`), Valence Switch `0.1700`, Incoherence `0.0000`.
- `cf_aca_factorized_matrix` (2nd-order): Challenge NL PR `0.4289` (4-View PR `0.5467`), Anchor `0.5500`, Valence Switch `0.5800`, Incoherence `0.0000`.
- `cf_aca_nmdtu` (4th-order): Challenge NL PR **`0.1267`** (87.3% reduction; 4-View PR **`0.1517`**), Anchor **`0.8867`**, Surface **`1.0000`**, Causal Edit **`0.9967`**, Valence Switch **`0.8133`**, Incoherence **`0.0000`**.

## 3. Phase-2B & Phase-2C Open-Weight LLM (`Qwen/Qwen2.5-1.5B-Instruct`) Evaluations

Executed on NVIDIA Tesla T4 GPUs with zero regex/handcrafted parsers and strict zero-leakage separation between counterfactual post-training (`977` train / `240` held-out validation quadruples) and official zero-shot `MarinaMancoridis/PotemkinBenchmark` evaluation (`274` human-labeled instances across `31` concepts; `58` seen-concept instances across `6` overlapping concepts and `216` unseen zero-shot instances across `25` concepts):

- **Phase-2B (`open_llm/open_llm_potemkin_results.json`, Frozen Backbone `lora_rank = 0`, 5 Seeds `42..46`)**:
  - `pretrained_zero_shot`: Define `0.8065`, Official All-31 $\mathrm{PR}_{\mathrm{uncond}} = 0.9562$ ($\mathrm{PR}_{\mathrm{cond}} = 0.9593$), Unseen $\mathrm{PR}_{\mathrm{uncond}} = 0.9537$ ($\mathrm{PR}_{\mathrm{cond}} = 0.9595$), Psychology $\mathrm{PR}_{\mathrm{uncond}} = 0.7838$ ($\mathrm{PR}_{\mathrm{cond}} = 0.8525$), Causal-Edit counterexample accuracy `0.0000`.
  - `sft_head` (logged under key `lora_sft` with `lora_rank = 0`, $\mathcal{L}_1$ MLP head): Seen $\mathrm{PR}_{\mathrm{uncond}} = 0.8690 \pm 0.0201$, but Unseen degrades to $\mathrm{PR}_{\mathrm{uncond}} = 0.9945 \pm 0.0063$ ($\mathrm{PR}_{\mathrm{cond}} = 1.0478 \pm 0.0193$).
  - `cf_aca_nmdtu_4th` ($R=16$): Preserves Official All-31 $\mathrm{PR}_{\mathrm{uncond}} = 0.9562 \pm 0.0129$ (best $\mathrm{PR}_{\mathrm{cond}} = 0.9442 \pm 0.0231$, Define `0.5226`), Unseen $\mathrm{PR}_{\mathrm{cond}} = 0.9452 \pm 0.0262$ ($\mathrm{PR}_{\mathrm{uncond}} = 0.9611 \pm 0.0179$), Psychology $\mathrm{PR}_{\mathrm{cond}} = \mathbf{0.7347 \pm 0.0803}$ ($\mathrm{PR}_{\mathrm{uncond}} = 0.8216 \pm 0.0369$; Seed 43 $\mathrm{PR}_{\mathrm{uncond}} = 0.7297$ / $\mathrm{PR}_{\mathrm{cond}} = 0.5405$), and best Unseen AURC **`0.4624 ± 0.0165`**. Across the 12-point ATG sweep, $2^{-4}\mathbb{Z}$ dyadic quantization stabilizes $R=32$ to improve **unconditional** Official All-31 $\mathrm{PR}_{\mathrm{uncond}}$ past the zero-shot baseline to **`0.9124`** (Unseen $\mathrm{PR}_{\mathrm{uncond}} = \mathbf{0.9167}$).
- **Phase-2C (`open_llm/inlayer_nmdtu_results.json`, In-Layer Decoder `layers[24..27]` + Top-4 Attention LoRA, 3 Seeds `42..44`, Exact Parameter Parity)**:
  - `frozen_nmdtu_head`: Held-out `CF_PR = 0.6132 ± 0.0014` (Valence `0.4917 ± 0.0024`), Official All-31 $\mathrm{PR}_{\mathrm{uncond}} = 0.9635 \pm 0.0112$ ($\mathrm{PR}_{\mathrm{cond}} = 0.9604 \pm 0.0227$).
  - `unfrozen_lora_sft` ($\mathcal{L}_1$ only): Unlocks Game Theory (`1.0000 -> 0.9037 ± 0.0323`, $\mathrm{PR}_{\mathrm{cond}} = 0.8489 \pm 0.0247$) and Anchor/CausalEdit separation (`87.50% / 87.92%`), but fails Surface shift (`64.72%`, flip `41.67%`) and Valence switch (`45.56%`).
  - `unfrozen_lora_matrix_2nd` (`311,296` LoRA + `201,092` In-Layer 2nd-order additive FFN params): Cuts `CF_PR` to `0.3104 ± 0.0120` (Valence `0.7222`), but suffers zero-shot out-of-distribution degradation worse than random chance across all 3 seeds on Official `PotemkinBenchmark` ($\mathrm{PR}_{\mathrm{uncond}} = 1.0365 \pm 0.0126$, Unseen $\mathrm{PR}_{\mathrm{uncond}} = 1.0278 \pm 0.0245$, Psychology $\mathrm{PR}_{\mathrm{uncond}} = 0.9820 \pm 0.0238$).
  - `unfrozen_inlayer_nmdtu_4th` (`311,296` LoRA + `201,092` In-Layer 4th-order Steiner-CP NMDTU params, $R=16, 2^{-4}\mathbb{Z}$): Cuts `CF_PR` to **`0.3681 ± 0.0343`** (Seed 42 `0.3104`, Valence **`0.6639 ± 0.0097`**) while completely preventing additive zero-shot OOD interference ($\mathrm{PR}_{\mathrm{uncond}} = \mathbf{0.9586 \pm 0.0064}$, matching zero-shot `0.9562`; best All-31 $\mathrm{PR}_{\mathrm{cond}} = \mathbf{0.9522 \pm 0.0332}$ [Seed 43 `0.9057`]; best Seen $\mathrm{PR}_{\mathrm{uncond}} = \mathbf{0.9310 \pm 0.0199}$; best post-trained Psychology $\mathrm{PR}_{\mathrm{uncond}} = \mathbf{0.8648 \pm 0.0413}$ [Seed 44 `0.8108`, $\mathrm{PR}_{\mathrm{cond}} = 0.9500 \pm 0.0629$ at Define `0.4946`]; best Literature $\mathrm{PR}_{\mathrm{cond}} = \mathbf{0.9422 \pm 0.0395}$; and best Edit self-incoherence **`0.8056 ± 0.1389`**).
