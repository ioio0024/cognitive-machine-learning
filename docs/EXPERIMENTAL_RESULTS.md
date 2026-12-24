# Empirical Benchmark Summary (`experiments/`, Revision v1.1.1)

This document summarizes the verified experimental artifacts archived under `experiments/results/` following the Zero-Cheat v1.1 basis-blind overhaul and v1.1.1 manuscript precision revision.

## 1. Phase 1 Haar-Rotated Synthetic, Critical-Rank Sweep & Endogenous-Surprise Memory (`phase1_metrics.json`)

- **Haar-Rotated 4-Model Compositional Ablation ($d_c = 16$, $Q_{\mathrm{obs}} \in O(32), Q_{\mathrm{api}} \in O(16), Q_{\mathrm{mod}} \in O(4)$, $4,000$ test instances, zero coordinate slicing)**:
  - `baseline_matrix_erm`: Define `1.0000`, Apply `0.5105`, Valence `0.4930`, Potemkin Rate `0.9790`, Incoherence `1.0000` (generator untrained under $\mathcal{L}_1$-only ablation).
  - `cycle_only`: Define `1.0000`, Apply `0.5108`, Valence `0.4938`, Potemkin Rate `0.9785`, Incoherence `0.0000`.
  - `cf_aca_factorized_matrix` (full rank-16 bilinear $(\mathbf{b}, \mathbf{a})$ + 2nd-order additive $\mathbf{m}$): Define `1.0000`, Apply `0.4980`, Valence `0.5045`, Potemkin Rate `1.0000`, Incoherence `0.0000`.
  - `cf_aca_nmdtu` (4th-order Steiner-CP, $R=16$): Define **`1.0000`**, Apply **`0.9875`**, Valence **`0.9872`**, Potemkin Rate **`0.0250`**, Incoherence **`0.0000`** (reaching Apply **`1.0000`**, Potemkin Rate **`0.0000`** at $R = 24, 32$).
- **ATG Steiner-Hub Rank Sweep ($R \in \{1, 2, 4, 8, 12, 16, 24, 32\}$)**:
  - `R=1`: FP64 PR `0.9155` (`b=4`: `0.9160`, `b=0`: `0.8685`)
  - `R=2`: FP64 PR `0.8545` (`b=4`: `0.8425`, `b=0`: `0.7955`)
  - `R=4`: FP64 PR `0.7095` (`b=4`: `0.7025`, `b=0`: `0.7225`)
  - `R=8`: FP64 PR `0.4600` (`b=4`: `0.4535`, `b=0`: `0.4585`)
  - `R=12`: FP64 PR `0.1870` (`b=4`: `0.1825`, `b=0`: `0.1960`)
  - `R=16`: FP64 PR **`0.0250`** (`b=4`: **`0.0250`**, `b=0`: `0.0400`)
  - `R=24, 32`: FP64 PR **`0.0000`**, `b=4` **`0.0000`**, `b=0` **`0.0000`**.
- **Fair Endogenous-Surprise Two-Timescale Active Forgetting ($N = 64 \dots 16,384$, $d=32$, 16-trial mean, zero external surprise tags)**:
  Surprise is computed endogenously as $e_t = \|\mathbf{v}_t - (\mathbf{S}_t^{\mathrm{cons}} + \mathbf{S}_t^{\mathrm{fast}})\mathbf{k}_t\|_2$ within fixed $2d^2 = 2,048$ floats ($512\times$ smaller than $1,048,576$ KV floats at $N=16,384$).
  - **Static Novel Fact Retrieval ($N=16,384$)**: Diffuse KV ($\beta=5.5$) degrades to `1.0369`; sharp $O(Nd)$ KV ($\beta=20.0$) achieves near-exact static lookup **`0.0004`** vs. compressed $O(d^2)$ CF-ACA `0.6218` (`0.3444` at $N=1,024$).
  - **Non-Stationary Mid-Stream Fact Update ($\mathbf{v}_0^{\mathrm{old}} \to \mathbf{v}_0^{\mathrm{new}}$ at $N=16,384$)**: Append-only sharp KV ($\beta=20.0$) averages stale and new values (`0.7148`), whereas CF-ACA's Delta rule overwrites in-place with L2 error **`0.3583`** while keeping $\|\mathbf{S}_t^{\mathrm{fast}}\|_F = 1.7600 \le 1.7638$ bounded.
  - **Linear Associative Rank-Capacity Sweep ($N=4,096, d=32$)**: `K=4`: KV20 `0.0000` vs. CF-ACA `0.2391`; `K=16`: `0.0000` vs. `0.3154`; `K=28`: `0.0014` vs. `0.9794`; `K=32`: `0.0024` vs. `1.0142`; `K=64`: `0.0040` vs. `1.2202` (confirming the $K + r_{\mathrm{bg}} \le d$ linear fast-weight rank ceiling).

## 2. Haar-Rotated Semi-Symbolic Counterfactual Natural-Language Benchmark (`nl_text_benchmark_metrics.json`)

Evaluated across all $1,217$ quadruples ($4,868$ sentences spanning $16$ concepts: $917$ train / $300$ held-out test quadruples $= 1,200$ test sentences) under dense Haar-orthogonal rotations ($Q_{\mathrm{obs}} \in O(140), Q_{\mathrm{api}} \in O(16), Q_{\mathrm{mod}} \in O(4), Q_{\mathrm{def}} \in O(128)$), train-only keystone sampling, test-time predicted keystone routing, and coordinate-blind paired latent invariance $\|\mathbf{b}(\omega) - \mathbf{b}(\mathrm{do}(x'))\|_2^2$:
- `baseline_matrix_erm`: Define `1.0000`, Anchor `1.0000`, Surface `0.3700`, Causal Edit `0.8867`, Valence `0.2200`, Challenge PR `1.0000` (4-View PR `0.7617`), Incoherence `0.9800`.
- `cycle_only`: Define `1.0000`, Anchor `1.0000`, Surface `0.5933`, Causal Edit `0.8867`, Valence `0.1567`, Challenge PR `0.9089` (4-View PR `0.6817`), Incoherence `0.0000`.
- `cf_aca_factorized_matrix` (2nd-order): Define `1.0000`, Anchor `0.6700`, Surface `0.8433`, Causal Edit `0.9333`, Valence `0.4867`, Challenge PR `0.4911` (4-View PR `0.5333`), Incoherence `0.0000`.
- `cf_aca_nmdtu` (4th-order): Define **`1.0000`**, Anchor **`0.9067`**, Surface **`1.0000`**, Causal Edit **`0.9900`**, Valence **`0.8067`**, Challenge PR **`0.1356`** (86.4% reduction; 4-View PR **`0.1483`**), Incoherence **`0.0000`**.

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
