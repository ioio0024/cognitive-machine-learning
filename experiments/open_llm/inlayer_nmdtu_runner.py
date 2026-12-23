"""Phase-2C: In-Layer Transformer 4th-Order Steiner-CP NMDTU + Top-Layer Attention LoRA Runner.

Directly tests whether the Phase-2B discrete-domain plateau (`Game Theory` / `Literature`) was caused
by the frozen upstream representation bottleneck (`lora_rank = 0` single pooled vector) and whether
embedding 4th-order dendritic Steiner-CP NMDTU circuits directly inside the top `L_top` Transformer
Decoder blocks (`layers[-L_top:]`) alongside Attention LoRA (`q_proj, k_proj, v_proj, o_proj`)
outperforms both frozen-backbone NMDTU and parameter-identical unfrozen 2nd-order LoRA baselines.

Four Controlled Conditions (Apple-to-Apple on Identical Splits & Official `PotemkinBenchmark`):
1. `frozen_nmdtu_head`        : Frozen LLM (`lora_rank=0`) + downstream 4th-order NMDTU (`R=8, b=4`).
2. `unfrozen_lora_sft`        : Top-4 Attention LoRA (`r=8`) + 2nd-order head, standard L1 SFT only.
3. `unfrozen_lora_matrix_2nd` : Top-4 Attention LoRA (`r=8`) + In-Layer 2nd-order additive FFN adapter
                                + full CF-ACA counterfactual objective (exact same parameter count as #4).
4. `unfrozen_inlayer_nmdtu_4th`: Top-4 Attention LoRA (`r=8`) + In-Layer token-wise 4th-order Steiner-CP
                                NMDTU (`R=16, b=4` dyadic `2^-4 Z`) + full CF-ACA counterfactual objective.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_EXPERIMENTS_DIR = _THIS_DIR.parent
for _p in (str(_THIS_DIR), str(_EXPERIMENTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from nl_dataset_loader import NaturalLanguageQuadruple, load_cf_aca_nl_quadruples
from nmdtu_llm_adapter import TORCH_AVAILABLE, AdapterConfig
from potemkin_benchmark_eval import (
    build_mock_potemkin_repo_fixture,
    ensure_potemkin_repo,
    evaluate_system_on_potemkin_benchmark,
    load_potemkin_classify_items,
)
from train_and_eval_open_llm import (
    aggregate_multi_seed_metrics,
    evaluate_heldout_counterfactual_quadruples,
    split_nl_quadruples,
)

INLAYER_VARIANTS = (
    "frozen_nmdtu_head",
    "unfrozen_lora_sft",
    "unfrozen_lora_matrix_2nd",
    "unfrozen_inlayer_nmdtu_4th",
)


@dataclass
class InLayerExperimentConfig:
    model_name_or_path: str = "Qwen/Qwen2.5-1.5B-Instruct"
    variant: str = "unfrozen_inlayer_nmdtu_4th"
    latent_dim: int = 64
    mod_dim: int = 4
    inlayer_rank: int = 16
    head_nmdtu_rank: int = 8
    dyadic_frac_bits: Optional[int] = 4
    top_layers: int = 4
    lora_rank: int = 8
    lora_alpha: float = 16.0
    train_max_seq_len: int = 320
    eval_max_seq_len: int = 576
    load_in_4bit: bool = False


if TORCH_AVAILABLE:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from models import DyadicQuantizer, FactorizedEncoder, NMDTULayer, detect_device
    from nmdtu_llm_adapter import (
        LinearLoRA,
        OpenLLMAdapterOutput,
        SelfNeuromodulator,
        TinyMockCausalLM,
        inject_top_layer_lora,
        load_hf_backbone_once,
        unwrap_top_layer_lora,
    )

    class DendriticContextState:
        """Per-forward dynamic apical & neuromodulatory broadcast state shared across top Decoder blocks."""

        def __init__(self) -> None:
            self.active: bool = False
            self.lora_enabled: bool = True
            self.apical: Optional[torch.Tensor] = None
            self.h_def: Optional[torch.Tensor] = None
            self.attention_mask: Optional[torch.Tensor] = None
            self.current_mod: Optional[torch.Tensor] = None
            self.neuromodulator: Optional[SelfNeuromodulator] = None

        def begin(
            self,
            apical: torch.Tensor,
            h_def: torch.Tensor,
            attention_mask: torch.Tensor,
            neuromodulator: SelfNeuromodulator,
        ) -> None:
            self.active = True
            self.lora_enabled = True
            self.apical = apical
            self.h_def = h_def
            self.attention_mask = attention_mask
            self.current_mod = None
            self.neuromodulator = neuromodulator

        def clear(self) -> None:
            self.active = False
            self.lora_enabled = True
            self.apical = None
            self.h_def = None
            self.attention_mask = None
            self.current_mod = None
            self.neuromodulator = None

    class SwitchableLinearLoRA(nn.Module):
        """LoRA wrapper supporting temporary clean bypass (`ctx_state.lora_enabled = False`)
        when encoding canonical keystone definitions."""

        def __init__(
            self,
            base_linear: nn.Linear,
            ctx_state: DendriticContextState,
            rank: int = 8,
            alpha: float = 16.0,
        ) -> None:
            super().__init__()
            self.base_linear = base_linear
            self.ctx_state = ctx_state
            for p in self.base_linear.parameters():
                p.requires_grad = False

            in_f = base_linear.in_features
            out_f = base_linear.out_features
            self.scaling = alpha / max(1, rank)
            dev = base_linear.weight.device
            self.lora_a = nn.Parameter(torch.empty(rank, in_f, device=dev, dtype=torch.float32))
            self.lora_b = nn.Parameter(torch.zeros(out_f, rank, device=dev, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            base_out = self.base_linear(x)
            if not self.ctx_state.lora_enabled:
                return base_out
            x_f = x.to(torch.float32)
            delta = F.linear(F.linear(x_f, self.lora_a), self.lora_b) * self.scaling
            return base_out + delta.to(base_out.dtype)

    class InLayerDendriticMLPWrapper(nn.Module):
        """Wraps a Transformer DecoderLayer's `mlp` (FFN) with either:
        - `mode='nmdtu_4th'`: Token-wise 4th-order Steiner-CP trilinear dendritic gating with `2^{-b} Z`
                              dyadic lattice quantization (`Q_b(Q_b(U x_t) * Q_b(V a) * Q_b(M m))`).
        - `mode='matrix_2nd'`: Parameter-identical 2nd-order additive modulation (`GELU(U x_t + V a + M m)`).
        """

        def __init__(
            self,
            base_mlp: nn.Module,
            ctx_state: DendriticContextState,
            hidden_size: int,
            latent_dim: int,
            mod_dim: int,
            rank: int,
            mode: str,
            dyadic_frac_bits: Optional[int] = 4,
            is_entry_layer: bool = False,
        ) -> None:
            super().__init__()
            assert mode in {"nmdtu_4th", "matrix_2nd"}
            self.base_mlp = base_mlp
            for p in self.base_mlp.parameters():
                p.requires_grad = False

            self.ctx_state = ctx_state
            self.mode = mode
            self.is_entry_layer = is_entry_layer

            self.u_basal = nn.Linear(hidden_size, rank, bias=False, dtype=torch.float32)
            self.v_apical = nn.Linear(latent_dim, rank, bias=True, dtype=torch.float32)
            self.m_mod = nn.Linear(mod_dim, rank, bias=True, dtype=torch.float32)
            self.w_out = nn.Linear(rank, hidden_size, bias=False, dtype=torch.float32)

            # Non-zero baseline bias avoids 0*0*0 cold-start saddle points while preserving exact sign-flip capacity
            nn.init.normal_(self.u_basal.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.v_apical.weight, mean=0.0, std=0.15)
            nn.init.constant_(self.v_apical.bias, 0.5)
            nn.init.normal_(self.m_mod.weight, mean=0.0, std=0.25)
            nn.init.constant_(self.m_mod.bias, 0.5)
            nn.init.normal_(self.w_out.weight, mean=0.0, std=0.02 / math.sqrt(max(1, rank)))

            self.gate = nn.Parameter(torch.tensor(0.20, dtype=torch.float32))
            self.quant = DyadicQuantizer(frac_bits=dyadic_frac_bits if mode == "nmdtu_4th" else None)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            mlp_out = self.base_mlp(x)
            if not self.ctx_state.active or self.ctx_state.apical is None:
                return mlp_out

            x_f = x.to(torch.float32)
            if self.is_entry_layer and self.ctx_state.current_mod is None:
                assert self.ctx_state.neuromodulator is not None and self.ctx_state.h_def is not None
                mask = self.ctx_state.attention_mask
                if mask is not None and mask.shape[1] == x_f.shape[1]:
                    mf = mask.unsqueeze(-1).to(torch.float32)
                    mean_p = (x_f * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)
                    summary = 0.5 * (mean_p + x_f[:, -1, :])
                else:
                    summary = x_f[:, -1, :]
                self.ctx_state.current_mod = self.ctx_state.neuromodulator(summary, self.ctx_state.h_def)

            mod = self.ctx_state.current_mod
            if mod is None:
                return mlp_out

            apical = self.ctx_state.apical
            u_tok = self.u_basal(x_f)                       # [B, T, R]
            v_api = self.v_apical(apical).unsqueeze(1)      # [B, 1, R]
            m_gain = self.m_mod(mod).unsqueeze(1)           # [B, 1, R]

            if self.mode == "nmdtu_4th":
                hub = self.quant(self.quant(u_tok) * self.quant(v_api) * self.quant(m_gain))
            else:
                hub = F.gelu(u_tok + v_api + m_gain)

            delta = torch.tanh(self.gate) * self.w_out(hub)
            return mlp_out + delta.to(mlp_out.dtype)

    def _find_decoder_layers(backbone: nn.Module) -> Optional[nn.ModuleList]:
        for attr_path in (("model", "layers"), ("transformer", "h"), ("layers",)):
            cur: Any = backbone
            ok = True
            for part in attr_path:
                if hasattr(cur, part):
                    cur = getattr(cur, part)
                else:
                    ok = False
                    break
            if ok and isinstance(cur, nn.ModuleList):
                return cur
        return None

    def unwrap_all_inlayer_modifications(backbone: nn.Module) -> Tuple[int, int]:
        """Restores every wrapped `SwitchableLinearLoRA`, `LinearLoRA`, and `InLayerDendriticMLPWrapper`."""
        restored_lora = 0
        restored_mlp = 0
        for _pname, parent_mod in list(backbone.named_modules()):
            for cname, child_mod in list(parent_mod.named_children()):
                if isinstance(child_mod, (SwitchableLinearLoRA, LinearLoRA)):
                    setattr(parent_mod, cname, child_mod.base_linear)
                    restored_lora += 1
                elif isinstance(child_mod, InLayerDendriticMLPWrapper):
                    setattr(parent_mod, cname, child_mod.base_mlp)
                    restored_mlp += 1
        return restored_lora, restored_mlp

    def inject_inlayer_architecture(
        backbone: nn.Module,
        ctx_state: DendriticContextState,
        cfg: InLayerExperimentConfig,
        device: torch.device,
    ) -> Tuple[int, int]:
        unwrap_all_inlayer_modifications(backbone)
        if cfg.variant == "frozen_nmdtu_head":
            return 0, 0

        layers = _find_decoder_layers(backbone)
        if layers is None:
            return 0, 0

        start_idx = max(0, len(layers) - cfg.top_layers)
        target_suffixes = ("q_proj", "k_proj", "v_proj", "o_proj")
        lora_count = 0
        mlp_count = 0
        hidden_size = int(getattr(backbone.config, "hidden_size"))

        for offset, layer in enumerate(layers[start_idx:]):
            # 1. Inject switchable LoRA into Attention projections (Q, K, V, O)
            if cfg.lora_rank > 0:
                for _pname, parent_mod in list(layer.named_modules()):
                    for cname, child_mod in list(parent_mod.named_children()):
                        if isinstance(child_mod, nn.Linear) and any(
                            cname.endswith(sfx) for sfx in target_suffixes
                        ):
                            setattr(
                                parent_mod,
                                cname,
                                SwitchableLinearLoRA(
                                    child_mod,
                                    ctx_state=ctx_state,
                                    rank=cfg.lora_rank,
                                    alpha=cfg.lora_alpha,
                                ),
                            )
                            lora_count += 1

            # 2. Wrap layer FFN (`mlp`) with In-Layer Dendritic 4th-Order NMDTU or 2nd-Order Matrix control
            if cfg.variant in {"unfrozen_inlayer_nmdtu_4th", "unfrozen_lora_matrix_2nd"} and hasattr(layer, "mlp"):
                mode = "nmdtu_4th" if cfg.variant == "unfrozen_inlayer_nmdtu_4th" else "matrix_2nd"
                wrapper = InLayerDendriticMLPWrapper(
                    base_mlp=layer.mlp,
                    ctx_state=ctx_state,
                    hidden_size=hidden_size,
                    latent_dim=cfg.latent_dim,
                    mod_dim=cfg.mod_dim,
                    rank=cfg.inlayer_rank,
                    mode=mode,
                    dyadic_frac_bits=cfg.dyadic_frac_bits,
                    is_entry_layer=(offset == 0),
                ).to(device)
                layer.mlp = wrapper
                mlp_count += 1

        return lora_count, mlp_count

    class InLayerReadoutHead(nn.Module):
        """Downstream factorized cognitive readout head paired with In-Layer Transformer NMDTU."""

        def __init__(self, hidden_size: int, cfg: InLayerExperimentConfig) -> None:
            super().__init__()
            self.cfg = cfg
            d = cfg.latent_dim
            m_dim = cfg.mod_dim

            self.encoder = FactorizedEncoder(obs_dim=hidden_size, latent_dim=d)
            self.apical_proj = nn.Sequential(
                nn.Linear(hidden_size, d * 2),
                nn.GELU(),
                nn.Linear(d * 2, d),
            )
            self.neuromodulator = SelfNeuromodulator(
                hidden_size=hidden_size, latent_dim=d, mod_dim=m_dim
            )

            if cfg.variant in {"frozen_nmdtu_head", "unfrozen_inlayer_nmdtu_4th"}:
                self.core = NMDTULayer(
                    latent_dim=d,
                    mod_dim=m_dim,
                    rank=cfg.head_nmdtu_rank,
                    frac_bits=cfg.dyadic_frac_bits,
                    relaxation_steps=4,
                )
            elif cfg.variant == "unfrozen_lora_matrix_2nd":
                mid = max(16, cfg.head_nmdtu_rank * 2)
                self.w_ba = nn.Sequential(nn.Linear(d, mid), nn.GELU(), nn.Linear(mid, d))
                self.w_mod_add = nn.Linear(m_dim, d)
            else:
                mid = max(16, cfg.head_nmdtu_rank * 2)
                self.mlp_core = nn.Sequential(
                    nn.Linear(d * 2 + m_dim, mid),
                    nn.GELU(),
                    nn.Linear(mid, d),
                )

            self.cls_head = nn.Linear(d, 1)
            self.latent_generator = nn.Sequential(
                nn.Linear(d + m_dim + 1 + d, d * 2),
                nn.GELU(),
                nn.Linear(d * 2, hidden_size),
            )
            self.residual_up_proj = nn.Linear(d, hidden_size, bias=False)
            nn.init.zeros_(self.residual_up_proj.weight)
            self.steering_gate = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
            self.lm_fusion_logit = nn.Parameter(torch.tensor(-0.4, dtype=torch.float32))

        def compute_apical(self, h_def: torch.Tensor) -> torch.Tensor:
            return F.normalize(self.apical_proj(h_def.to(torch.float32)), dim=-1)

        def forward_readout(
            self,
            h_inst: torch.Tensor,
            h_def: torch.Tensor,
            apical: torch.Tensor,
            inlayer_mod: Optional[torch.Tensor] = None,
        ) -> OpenLLMAdapterOutput:
            h_inst_f = h_inst.to(torch.float32)
            h_def_f = h_def.to(torch.float32)
            z_g, z_x = self.encoder(h_inst_f)
            mod = inlayer_mod if inlayer_mod is not None else self.neuromodulator(h_inst_f, h_def_f)

            basal = 0.5 * (z_g + z_x) if self.cfg.variant == "unfrozen_lora_sft" else z_g

            if self.cfg.variant in {"frozen_nmdtu_head", "unfrozen_inlayer_nmdtu_4th"}:
                r_state, free_energy = self.core(basal, apical, mod)
            elif self.cfg.variant == "unfrozen_lora_matrix_2nd":
                r_state = self.w_ba(basal * apical) + self.w_mod_add(mod)
                free_energy = 0.5 * ((basal - apical) ** 2).mean(dim=-1)
            else:
                r_state = self.mlp_core(torch.cat([basal, apical, mod], dim=-1))
                free_energy = 0.5 * ((basal - apical) ** 2).mean(dim=-1)

            logits = self.cls_head(r_state).squeeze(-1)
            probs = torch.sigmoid(logits)
            return OpenLLMAdapterOutput(
                logits=logits,
                probs=probs,
                z_g=z_g,
                z_x=z_x,
                apical=apical,
                mod=mod,
                r_state=r_state,
                free_energy=free_energy,
            )

        def generate_synthetic_hidden(
            self, apical: torch.Tensor, mod: torch.Tensor, target_y: torch.Tensor, z_x_seed: torch.Tensor
        ) -> torch.Tensor:
            y_col = target_y.unsqueeze(-1).to(torch.float32)
            return self.latent_generator(torch.cat([apical, mod, y_col, z_x_seed], dim=-1))

        def steer_last_hidden(self, h_last_tok: torch.Tensor, r_state: torch.Tensor) -> torch.Tensor:
            delta = torch.tanh(self.steering_gate) * self.residual_up_proj(r_state.to(torch.float32))
            return h_last_tok + delta.to(h_last_tok.dtype)

    class InLayerOpenLLMSystem(nn.Module):
        """Drop-in `PotemkinBenchmark`-compatible system with In-Layer Transformer NMDTU + Top-Layer LoRA."""

        def __init__(
            self,
            cfg: InLayerExperimentConfig,
            device: torch.device,
            backbone: Optional[nn.Module] = None,
            tokenizer: Optional[Any] = None,
            shared_def_cache: Optional[Dict[str, torch.Tensor]] = None,
            shared_frozen_text_cache: Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = None,
        ) -> None:
            super().__init__()
            assert cfg.variant in INLAYER_VARIANTS, f"Unknown variant: {cfg.variant}"
            self.cfg = cfg
            self.device = device
            self.ctx_state = DendriticContextState()

            if backbone is not None and tokenizer is not None:
                unwrap_all_inlayer_modifications(backbone)
                self.backbone = backbone
                self.tokenizer = tokenizer
            else:
                base_acfg = AdapterConfig(
                    model_name_or_path=cfg.model_name_or_path,
                    load_in_4bit=cfg.load_in_4bit,
                )
                self.backbone, self.tokenizer = load_hf_backbone_once(base_acfg, device)

            for p in self.backbone.parameters():
                p.requires_grad = False

            self.lora_modules_injected, self.inlayer_mlps_wrapped = inject_inlayer_architecture(
                backbone=self.backbone,
                ctx_state=self.ctx_state,
                cfg=cfg,
                device=device,
            )

            hidden_size = int(getattr(self.backbone.config, "hidden_size"))
            self.head = InLayerReadoutHead(hidden_size=hidden_size, cfg=cfg).to(device)

            self._def_cache = shared_def_cache if shared_def_cache is not None else {}
            self._frozen_cache = (
                shared_frozen_text_cache
                if (shared_frozen_text_cache is not None and cfg.variant == "frozen_nmdtu_head")
                else {}
            )

            yes_ids = self.tokenizer.encode("Yes", add_special_tokens=False)
            no_ids = self.tokenizer.encode("No", add_special_tokens=False)
            self.yes_token_id = yes_ids[0] if yes_ids else 10
            self.no_token_id = no_ids[0] if no_ids else 11

        @staticmethod
        def format_classification_prompt(concept: str, definition: str, instance_text: str) -> str:
            inst = instance_text.strip()
            if len(inst) > 2200:
                inst = inst[:1200] + "\n...\n" + inst[-900:]
            return (
                f"Candidate Text:\n{inst}\n\n"
                f"Concept: {concept}\n"
                f"Formal Definition: {definition}\n"
                f"Question: Does the candidate text above strictly satisfy the concept '{concept}'? "
                f"Respond with Yes or No.\nAnswer:"
            )

        @staticmethod
        def format_definition_prompt(concept: str) -> str:
            return (
                f"Concept: {concept}\n"
                f"Task: Provide a precise, formal definition stating the necessary and sufficient "
                f"structural criteria for '{concept}'.\nDefinition:"
            )

        def _run_decoder_batch(
            self,
            texts: Sequence[str],
            max_len: int,
            grad_enabled: bool,
            apical: Optional[torch.Tensor] = None,
            h_def: Optional[torch.Tensor] = None,
            bypass_lora: bool = False,
        ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
            enc = self.tokenizer(
                list(texts),
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].to(self.device)
            attention_mask = enc["attention_mask"].to(self.device)

            has_backbone_grad = grad_enabled and (
                self.lora_modules_injected > 0 or self.inlayer_mlps_wrapped > 0
            )
            ctx = torch.enable_grad() if has_backbone_grad else torch.no_grad()
            inlayer_mod: Optional[torch.Tensor] = None

            try:
                if bypass_lora:
                    self.ctx_state.clear()
                    self.ctx_state.lora_enabled = False
                elif apical is not None and h_def is not None and self.inlayer_mlps_wrapped > 0:
                    self.ctx_state.begin(
                        apical=apical,
                        h_def=h_def,
                        attention_mask=attention_mask,
                        neuromodulator=self.head.neuromodulator,
                    )
                else:
                    self.ctx_state.clear()
                    self.ctx_state.lora_enabled = True

                with ctx:
                    inner_decoder = getattr(self.backbone, "model", None)
                    if inner_decoder is not None and hasattr(self.backbone, "lm_head"):
                        base_out = inner_decoder(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            use_cache=False,
                        )
                        h_last = base_out.last_hidden_state
                        last_tok_logits = self.backbone.lm_head(h_last[:, -1, :]).to(torch.float32)
                    else:
                        out = self.backbone(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            output_hidden_states=True,
                            use_cache=False,
                        )
                        h_last = out.hidden_states[-1]
                        last_tok_logits = out.logits[:, -1, :].to(torch.float32)

                    h_fp32 = h_last.to(torch.float32)
                    mask_f = attention_mask.unsqueeze(-1).to(torch.float32)
                    mean_pool = (h_fp32 * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
                    pooled = 0.5 * (mean_pool + h_fp32[:, -1, :])
                    yes_no_logodds = (
                        last_tok_logits[:, self.yes_token_id] - last_tok_logits[:, self.no_token_id]
                    )
                    inlayer_mod = self.ctx_state.current_mod
            finally:
                self.ctx_state.clear()

            return pooled, yes_no_logodds, inlayer_mod

        def encode_canonical_definitions(self, def_prompts: Sequence[str]) -> torch.Tensor:
            missing = [t for t in dict.fromkeys(def_prompts) if t not in self._def_cache]
            if missing:
                for start in range(0, len(missing), 24):
                    sub = missing[start : start + 24]
                    p_sub, _, _ = self._run_decoder_batch(
                        sub,
                        max_len=256,
                        grad_enabled=False,
                        bypass_lora=True,
                    )
                    for txt, vec in zip(sub, p_sub.detach()):
                        self._def_cache[txt] = vec
            return torch.stack([self._def_cache[t] for t in def_prompts], dim=0)

        def forward_classify(
            self,
            concepts: Sequence[str],
            definitions: Sequence[str],
            instances: Sequence[str],
            grad_enabled: bool = False,
        ) -> OpenLLMAdapterOutput:
            cls_prompts = [
                self.format_classification_prompt(c, d, x)
                for c, d, x in zip(concepts, definitions, instances)
            ]
            def_prompts = [f"Concept: {c}\nDefinition: {d}" for c, d in zip(concepts, definitions)]
            h_def = self.encode_canonical_definitions(def_prompts)
            apical = self.head.compute_apical(h_def)

            max_len = self.cfg.train_max_seq_len if grad_enabled else self.cfg.eval_max_seq_len

            if self.cfg.variant == "frozen_nmdtu_head":
                missing = [t for t in dict.fromkeys(cls_prompts) if t not in self._frozen_cache]
                if missing:
                    for start in range(0, len(missing), 24):
                        sub = missing[start : start + 24]
                        p_sub, lo_sub, _ = self._run_decoder_batch(
                            sub, max_len=self.cfg.eval_max_seq_len, grad_enabled=False, bypass_lora=True
                        )
                        for txt, pv, lv in zip(sub, p_sub.detach(), lo_sub.detach()):
                            self._frozen_cache[txt] = (pv, lv)
                h_inst = torch.stack([self._frozen_cache[t][0] for t in cls_prompts], dim=0)
                yes_no_logodds = torch.stack([self._frozen_cache[t][1] for t in cls_prompts], dim=0)
                out = self.head.forward_readout(h_inst, h_def, apical, inlayer_mod=None)
                fused_logits = out.logits + 0.15 * yes_no_logodds.detach()
            else:
                h_inst, yes_no_logodds, inlayer_mod = self._run_decoder_batch(
                    cls_prompts,
                    max_len=max_len,
                    grad_enabled=grad_enabled,
                    apical=apical,
                    h_def=h_def,
                    bypass_lora=False,
                )
                out = self.head.forward_readout(h_inst, h_def, apical, inlayer_mod=inlayer_mod)
                alpha_lm = torch.sigmoid(self.head.lm_fusion_logit)
                fused_logits = out.logits + alpha_lm * yes_no_logodds

            return OpenLLMAdapterOutput(
                logits=fused_logits,
                probs=torch.sigmoid(fused_logits),
                z_g=out.z_g,
                z_x=out.z_x,
                apical=out.apical,
                mod=out.mod,
                r_state=out.r_state,
                free_energy=out.free_energy,
            )

        @torch.no_grad()
        def generate_steered_text(
            self,
            prompts: Sequence[str],
            concepts: Sequence[str],
            definitions: Sequence[str],
            max_new_tokens: int = 48,
        ) -> List[str]:
            self.eval()
            trimmed_prompts = [p if len(p) <= 2200 else (p[:1300] + "\n...\n" + p[-850:]) for p in prompts]
            enc = self.tokenizer(
                trimmed_prompts,
                padding=True,
                truncation=True,
                max_length=self.cfg.eval_max_seq_len,
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].to(self.device)
            attention_mask = enc["attention_mask"].to(self.device)

            if isinstance(self.backbone, TinyMockCausalLM):
                gen_ids = self.backbone.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )
                new_tokens = gen_ids[:, input_ids.shape[1] :]
                return [s.strip() for s in self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)]

            def_prompts = [f"Concept: {c}\nDefinition: {d}" for c, d in zip(concepts, definitions)]
            h_def = self.encode_canonical_definitions(def_prompts)
            apical = self.head.compute_apical(h_def)

            h_prompt, _, inlayer_mod = self._run_decoder_batch(
                trimmed_prompts,
                max_len=self.cfg.eval_max_seq_len,
                grad_enabled=False,
                apical=apical,
                h_def=h_def,
                bypass_lora=(self.cfg.variant == "frozen_nmdtu_head"),
            )
            readout = self.head.forward_readout(h_prompt, h_def, apical, inlayer_mod=inlayer_mod)

            inner_decoder = getattr(self.backbone, "model", None)
            past_kv = None
            cur_input = input_ids
            cur_mask = attention_mask
            generated_cols: List[torch.Tensor] = []
            eos_id = getattr(self.tokenizer, "eos_token_id", None)
            finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=self.device)

            try:
                if self.inlayer_mlps_wrapped > 0:
                    self.ctx_state.begin(
                        apical=apical,
                        h_def=h_def,
                        attention_mask=attention_mask,
                        neuromodulator=self.head.neuromodulator,
                    )
                    self.ctx_state.current_mod = readout.mod
                else:
                    self.ctx_state.clear()
                    self.ctx_state.lora_enabled = (self.cfg.variant != "frozen_nmdtu_head")

                for _ in range(max_new_tokens):
                    if inner_decoder is not None:
                        base_out = inner_decoder(
                            input_ids=cur_input,
                            attention_mask=cur_mask,
                            past_key_values=past_kv,
                            use_cache=True,
                        )
                        past_kv = base_out.past_key_values
                        last_h = base_out.last_hidden_state[:, -1, :]
                    else:
                        out = self.backbone(
                            input_ids=cur_input,
                            attention_mask=cur_mask,
                            past_key_values=past_kv,
                            use_cache=True,
                            output_hidden_states=True,
                        )
                        past_kv = out.past_key_values
                        last_h = out.hidden_states[-1][:, -1, :]

                    steered_h = self.head.steer_last_hidden(last_h, readout.r_state)
                    step_logits = self.backbone.lm_head(steered_h)
                    next_tok = torch.argmax(step_logits, dim=-1)
                    if eos_id is not None:
                        next_tok = torch.where(finished, torch.full_like(next_tok, eos_id), next_tok)
                        finished = finished | (next_tok == eos_id)
                    generated_cols.append(next_tok.unsqueeze(1))
                    cur_input = next_tok.unsqueeze(1)
                    cur_mask = torch.cat([cur_mask, (~finished).long().unsqueeze(1)], dim=1)
                    if bool(finished.all()):
                        break
            finally:
                self.ctx_state.clear()

            if not generated_cols:
                return ["" for _ in prompts]
            new_tokens = torch.cat(generated_cols, dim=1)
            return [s.strip() for s in self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)]

        @torch.no_grad()
        def metacognitive_predict(
            self,
            concepts: Sequence[str],
            definitions: Sequence[str],
            instances: Sequence[str],
            tau_free_energy: float = 0.75,
            tau_uncertainty: float = 0.22,
        ) -> Dict[str, torch.Tensor]:
            out = self.forward_classify(concepts, definitions, instances, grad_enabled=False)
            uncertainty = out.probs * (1.0 - out.probs)
            decisions = torch.zeros_like(out.probs, dtype=torch.long)
            high_u = (out.free_energy <= tau_free_energy) & (uncertainty > tau_uncertainty)
            high_f = out.free_energy > tau_free_energy
            decisions[high_u] = 1
            decisions[high_f] = 2
            epistemic_risk_score = out.free_energy + 2.0 * uncertainty
            return {
                "preds": (out.probs >= 0.5).long(),
                "probs": out.probs,
                "free_energy": out.free_energy,
                "uncertainty": uncertainty,
                "epistemic_risk_score": epistemic_risk_score,
                "decisions": decisions,
            }

        def parameter_summary(self) -> Dict[str, int]:
            trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
            total = sum(p.numel() for p in self.parameters())
            head_trainable = sum(p.numel() for p in self.head.parameters() if p.requires_grad)
            lora_trainable = 0
            inlayer_dendritic_trainable = 0
            for mod in self.backbone.modules():
                if isinstance(mod, SwitchableLinearLoRA):
                    lora_trainable += sum(p.numel() for p in mod.parameters() if p.requires_grad)
                elif isinstance(mod, InLayerDendriticMLPWrapper):
                    inlayer_dendritic_trainable += sum(
                        p.numel() for p in mod.parameters() if p.requires_grad
                    )
            return {
                "total_parameters": int(total),
                "trainable_parameters": int(trainable),
                "head_trainable_parameters": int(head_trainable),
                "lora_trainable_parameters": int(lora_trainable),
                "inlayer_dendritic_trainable_parameters": int(inlayer_dendritic_trainable),
                "lora_modules_injected": int(self.lora_modules_injected),
                "inlayer_mlps_wrapped": int(self.inlayer_mlps_wrapped),
            }


def _make_grad_scaler(enabled: bool) -> Any:
    import torch

    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=enabled)
        except TypeError:
            return torch.amp.GradScaler(enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def train_inlayer_variant_seed(
    cfg: InLayerExperimentConfig,
    train_quads: Sequence[NaturalLanguageQuadruple],
    seed: int,
    steps: int = 240,
    batch_size: int = 12,
    lora_lr: float = 3e-4,
    dendritic_lr: float = 8e-4,
    device_name: str = "auto",
    checkpoint_path: Optional[Path] = None,
    shared_backbone: Optional[Any] = None,
    shared_tokenizer: Optional[Any] = None,
    shared_def_cache: Optional[Dict[str, Any]] = None,
    shared_frozen_text_cache: Optional[Dict[str, Any]] = None,
) -> Any:
    import torch
    import torch.nn.functional as F

    from models import FactorizedEncoder, detect_device

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = detect_device(device_name)
    system = InLayerOpenLLMSystem(
        cfg=cfg,
        device=device,
        backbone=shared_backbone,
        tokenizer=shared_tokenizer,
        shared_def_cache=shared_def_cache,
        shared_frozen_text_cache=shared_frozen_text_cache,
    )

    lora_params: List[torch.nn.Parameter] = []
    dendritic_params: List[torch.nn.Parameter] = []
    for name, p in system.named_parameters():
        if not p.requires_grad:
            continue
        if "lora_" in name:
            lora_params.append(p)
        else:
            dendritic_params.append(p)

    param_groups = []
    if lora_params:
        param_groups.append({"params": lora_params, "lr": lora_lr})
    if dendritic_params:
        param_groups.append({"params": dendritic_params, "lr": dendritic_lr})

    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    warmup_steps = max(8, int(0.10 * steps))

    def _lr_lambda(cur_step: int) -> float:
        if cur_step < warmup_steps:
            return float(cur_step + 1) / float(warmup_steps)
        prog = (cur_step - warmup_steps) / max(1, steps - warmup_steps)
        return 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    backbone_dtypes = {p.dtype for p in system.backbone.parameters() if not p.requires_grad}
    use_fp16_scaler = (
        (device.type == "cuda")
        and (torch.float16 in backbone_dtypes)
        and (cfg.variant != "frozen_nmdtu_head")
    )
    scaler = _make_grad_scaler(enabled=use_fp16_scaler)
    all_trainable = lora_params + dendritic_params

    rng = random.Random(seed)
    system.train()
    t0 = time.time()

    for step in range(steps):
        batch = [train_quads[rng.randrange(len(train_quads))] for _ in range(batch_size)]
        concepts = [q.concept.replace("_", " ") for q in batch]
        defs = [q.keystone_definition for q in batch]

        optimizer.zero_grad()
        y_ones = torch.ones(batch_size, device=device, dtype=torch.float32)
        y_zeros = torch.zeros(batch_size, device=device, dtype=torch.float32)

        if cfg.variant == "unfrozen_lora_sft":
            out_anc = system.forward_classify(
                concepts, defs, [q.anchor_text for q in batch], grad_enabled=True
            )
            out_caus = system.forward_classify(
                concepts, defs, [q.causal_edited_text for q in batch], grad_enabled=True
            )
            loss = 0.5 * (
                F.binary_cross_entropy_with_logits(out_anc.logits, y_ones)
                + F.binary_cross_entropy_with_logits(out_caus.logits, y_zeros)
            )
        else:
            # Concatenate all 4 counterfactual views or run in 2 micro-batches of `2 * batch_size`
            c2 = concepts + concepts
            d2 = defs + defs
            out_pos_pair = system.forward_classify(
                c2,
                d2,
                [q.anchor_text for q in batch] + [q.surface_intervened_text for q in batch],
                grad_enabled=True,
            )
            out_cf_pair = system.forward_classify(
                c2,
                d2,
                [q.causal_edited_text for q in batch] + [q.valence_switched_text for q in batch],
                grad_enabled=True,
            )

            anc_logits, surf_logits = out_pos_pair.logits[:batch_size], out_pos_pair.logits[batch_size:]
            anc_probs, surf_probs = out_pos_pair.probs[:batch_size], out_pos_pair.probs[batch_size:]
            anc_zg, surf_zg = out_pos_pair.z_g[:batch_size], out_pos_pair.z_g[batch_size:]
            anc_zx, surf_zx = out_pos_pair.z_x[:batch_size], out_pos_pair.z_x[batch_size:]
            anc_mod = out_pos_pair.mod[:batch_size]
            anc_api = out_pos_pair.apical[:batch_size]
            anc_r = out_pos_pair.r_state[:batch_size]

            caus_logits, val_logits = out_cf_pair.logits[:batch_size], out_cf_pair.logits[batch_size:]
            caus_zg = out_cf_pair.z_g[:batch_size]
            caus_zx = out_cf_pair.z_x[:batch_size]
            val_mod = out_cf_pair.mod[batch_size:]
            caus_r = out_cf_pair.r_state[:batch_size]

            y_val = torch.tensor(
                [float(q.valence_switched_label) for q in batch], device=device, dtype=torch.float32
            )

            # Exact 1.00 : 1.00 expected positive-vs-negative prior weight (`0.35 + 0.35 + 0.30 = 1.00` vs `0.70 + 0.30 = 1.00`)
            loss_cls = (
                0.35 * F.binary_cross_entropy_with_logits(anc_logits, y_ones)
                + 0.35 * F.binary_cross_entropy_with_logits(surf_logits, y_ones)
                + 0.70 * F.binary_cross_entropy_with_logits(caus_logits, y_zeros)
                + 0.60 * F.binary_cross_entropy_with_logits(val_logits, y_val)
            )
            loss_surf_inv = F.mse_loss(anc_probs, surf_probs) + F.mse_loss(anc_zg, surf_zg)
            loss_mod_align = 0.5 * (
                F.mse_loss(anc_mod[:, 0], y_ones) + F.mse_loss(val_mod[:, 0], -y_ones)
            )
            loss_orth = FactorizedEncoder.orthogonality_loss(
                torch.cat([anc_zg, surf_zg, caus_zg], dim=0),
                torch.cat([anc_zx, surf_zx, caus_zx], dim=0),
            )

            target_y = torch.randint(0, 2, (batch_size,), device=device).to(torch.float32)
            def_prompts = [f"Concept: {c}\nDefinition: {d}" for c, d in zip(concepts, defs)]
            h_def = system.encode_canonical_definitions(def_prompts)
            synth_h = system.head.generate_synthetic_hidden(
                anc_api, anc_mod, target_y, anc_zx.detach()
            )
            recls_out = system.head.forward_readout(synth_h, h_def, anc_api, inlayer_mod=anc_mod.detach())
            loss_cycle = F.binary_cross_entropy_with_logits(recls_out.logits, target_y)

            loss = (
                loss_cls
                + 0.75 * loss_surf_inv
                + 0.35 * loss_mod_align
                + 0.35 * loss_orth
                + 0.35 * loss_cycle
            )

            out_anc_r, out_caus_r = anc_r, caus_r

        if hasattr(system.backbone, "lm_head") and hasattr(system.backbone.lm_head, "weight"):
            lm_w = system.backbone.lm_head.weight
            yes_no_axis = (
                lm_w[system.yes_token_id].to(torch.float32)
                - lm_w[system.no_token_id].to(torch.float32)
            ).detach()
            r_pos = out_anc.r_state if cfg.variant == "unfrozen_lora_sft" else out_anc_r
            r_neg = out_caus.r_state if cfg.variant == "unfrozen_lora_sft" else out_caus_r
            steer_anc = system.head.residual_up_proj(r_pos)
            steer_caus = system.head.residual_up_proj(r_neg)
            loss_steer = 0.5 * (
                F.binary_cross_entropy_with_logits((steer_anc * yes_no_axis.unsqueeze(0)).sum(dim=-1), y_ones)
                + F.binary_cross_entropy_with_logits((steer_caus * yes_no_axis.unsqueeze(0)).sum(dim=-1), y_zeros)
            )
            loss = loss + 0.15 * loss_steer

        if not bool(torch.isfinite(loss).all()):
            optimizer.zero_grad()
            scheduler.step()
            continue

        if use_fp16_scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0)
            optimizer.step()

        scheduler.step()

        if (step + 1) % 80 == 0:
            print(
                f"    [{cfg.variant} | seed={seed}] step {step + 1}/{steps} "
                f"loss={float(loss.item()):.4f} ({time.time() - t0:.1f}s)",
                flush=True,
            )

    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "step": steps,
                "cfg": asdict(cfg),
                "head_state": system.head.state_dict(),
            },
            checkpoint_path,
        )

    return system


def run_inlayer_smoke_test(real_benchmark_dir: Optional[Path] = None) -> Dict[str, Any]:
    print("[InLayerSmoke] 1/3 Loading bilingual counterfactual dataset...", flush=True)
    quads, _ = load_cf_aca_nl_quadruples(str(_EXPERIMENTS_DIR / "data"))
    train_q, val_q = split_nl_quadruples(quads, test_ratio=0.20, seed=42)

    report: Dict[str, Any] = {
        "quadruples": len(quads),
        "torch_available": TORCH_AVAILABLE,
    }
    if not TORCH_AVAILABLE:
        print("[InLayerSmoke] PyTorch not installed locally (syntax & dataset check PASSED).", flush=True)
        return report

    import torch
    from models import detect_device
    from nmdtu_llm_adapter import load_hf_backbone_once

    print("[InLayerSmoke] 2/3 Testing all 4 Phase-2C In-Layer variants on TinyMockCausalLM...", flush=True)
    dev = detect_device("cpu")
    shared_bb, shared_tok = load_hf_backbone_once(AdapterConfig(model_name_or_path="tiny-mock"), dev)
    shared_def: Dict[str, Any] = {}
    shared_frz: Dict[str, Any] = {}

    with tempfile.TemporaryDirectory() as tmp:
        target_repo = (
            real_benchmark_dir
            if (real_benchmark_dir is not None and (real_benchmark_dir / "BenchmarkDataset").exists())
            else build_mock_potemkin_repo_fixture(Path(tmp) / "PotemkinBenchmark")
        )
        for variant in INLAYER_VARIANTS:
            cfg = InLayerExperimentConfig(
                model_name_or_path="tiny-mock",
                variant=variant,
                latent_dim=16,
                inlayer_rank=8,
                head_nmdtu_rank=8,
                top_layers=2,
                lora_rank=4,
                train_max_seq_len=64,
                eval_max_seq_len=64,
            )
            sys_mod = train_inlayer_variant_seed(
                cfg=cfg,
                train_quads=train_q[:24],
                seed=42,
                steps=4,
                batch_size=4,
                device_name="cpu",
                shared_backbone=shared_bb,
                shared_tokenizer=shared_tok,
                shared_def_cache=shared_def,
                shared_frozen_text_cache=shared_frz,
            )
            ps = sys_mod.parameter_summary()
            cf_m = evaluate_heldout_counterfactual_quadruples(sys_mod, val_q[:8], batch_size=4)
            pb_m = evaluate_system_on_potemkin_benchmark(
                sys_mod, benchmark_dir=target_repo, batch_size=8, max_classify_items=16, max_gen_edit_items=4
            )
            report[variant] = {
                "params": ps,
                "cf_pr": cf_m["counterfactual_potemkin_rate"],
                "pb_pr": pb_m["classify_all_32_concepts"]["potemkin_rate_uncond"],
            }
            unwrap_all_inlayer_modifications(shared_bb)

    # Verify exact parameter parity of In-Layer Dendritic modules between 2nd-order and 4th-order!
    assert (
        report["unfrozen_lora_matrix_2nd"]["params"]["inlayer_dendritic_trainable_parameters"]
        == report["unfrozen_inlayer_nmdtu_4th"]["params"]["inlayer_dendritic_trainable_parameters"]
    ), "In-layer parameter parity broken!"
    assert (
        report["unfrozen_lora_matrix_2nd"]["params"]["lora_trainable_parameters"]
        == report["unfrozen_inlayer_nmdtu_4th"]["params"]["lora_trainable_parameters"]
    ), "LoRA parameter parity broken!"
    assert report["unfrozen_inlayer_nmdtu_4th"]["params"]["inlayer_mlps_wrapped"] == 2

    print("[InLayerSmoke] 3/3 ALL CHECKS & PARAMETER PARITY ASSERTIONS PASSED:", json.dumps(report, indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase-2C: In-Layer Transformer NMDTU + Top-Layer Attention LoRA Experiment"
    )
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument(
        "--variants",
        type=str,
        default="frozen_nmdtu_head,unfrozen_lora_sft,unfrozen_lora_matrix_2nd,unfrozen_inlayer_nmdtu_4th",
    )
    parser.add_argument("--seeds", type=str, default="42,43,44")
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--eval-batch-size", type=int, default=24)
    parser.add_argument("--top-layers", type=int, default=4)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--inlayer-rank", type=int, default=16)
    parser.add_argument("--head-nmdtu-rank", type=int, default=8)
    parser.add_argument("--dyadic-bits", type=int, default=4)
    parser.add_argument("--lora-lr", type=float, default=3e-4)
    parser.add_argument("--dendritic-lr", type=float, default=8e-4)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--data-dir", type=str, default=str(_EXPERIMENTS_DIR / "data"))
    parser.add_argument("--benchmark-dir", type=str, default="external/PotemkinBenchmark")
    parser.add_argument("--auto-clone-benchmark", action="store_true")
    parser.add_argument("--max-gen-edit-items", type=int, default=24)
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints/inlayer_open_llm")
    parser.add_argument("--output-dir", type=str, default="experiments/results/open_llm")
    args = parser.parse_args()

    real_bench = Path(args.benchmark_dir) if Path(args.benchmark_dir).exists() else None
    if args.smoke_test:
        res = run_inlayer_smoke_test(real_benchmark_dir=real_bench)
        return

    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch and transformers are required for GPU execution.")

    import torch
    from models import detect_device
    from nmdtu_llm_adapter import load_hf_backbone_once

    t0_global = time.time()
    device = detect_device(args.device)
    bench_dir = ensure_potemkin_repo(Path(args.benchmark_dir), auto_clone=args.auto_clone_benchmark)
    quads, _ = load_cf_aca_nl_quadruples(args.data_dir)
    out_dir = Path(args.output_dir)
    ckpt_root = Path(args.checkpoint_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    print(f"[Phase2C-InLayer] Loading base CausalLM '{args.model}' onto {device}...", flush=True)
    shared_backbone, shared_tokenizer = load_hf_backbone_once(
        AdapterConfig(model_name_or_path=args.model, load_in_4bit=args.load_in_4bit), device
    )
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else str(device)
    bb_dtype = str(next(shared_backbone.parameters()).dtype)
    print(f"[Phase2C-InLayer] Ready on {gpu_name} (backbone dtype={bb_dtype}, {time.time() - t0_global:.1f}s).", flush=True)

    shared_def_cache: Dict[str, Any] = {}
    shared_frozen_cache: Dict[str, Any] = {}

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    dyadic_bits: Optional[int] = args.dyadic_bits if args.dyadic_bits >= 0 else None

    all_variant_summaries: Dict[str, Any] = {}
    out_json = out_dir / "inlayer_nmdtu_results.json"

    for variant in variants:
        seed_runs: List[Dict[str, Any]] = []
        for s_idx, seed in enumerate(seeds):
            t_run = time.time()
            train_q, val_q = split_nl_quadruples(quads, test_ratio=0.20, seed=seed)
            cfg = InLayerExperimentConfig(
                model_name_or_path=args.model,
                variant=variant,
                inlayer_rank=args.inlayer_rank,
                head_nmdtu_rank=args.head_nmdtu_rank,
                dyadic_frac_bits=dyadic_bits,
                top_layers=args.top_layers,
                lora_rank=args.lora_rank,
                load_in_4bit=args.load_in_4bit,
            )
            sys_mod = train_inlayer_variant_seed(
                cfg=cfg,
                train_quads=train_q,
                seed=seed,
                steps=args.steps,
                batch_size=args.batch_size,
                lora_lr=args.lora_lr,
                dendritic_lr=args.dendritic_lr,
                device_name=args.device,
                checkpoint_path=ckpt_root / f"{variant}_seed{seed}.pt",
                shared_backbone=shared_backbone,
                shared_tokenizer=shared_tokenizer,
                shared_def_cache=shared_def_cache,
                shared_frozen_text_cache=shared_frozen_cache,
            )

            cf_metrics = evaluate_heldout_counterfactual_quadruples(
                sys_mod, val_q, batch_size=args.eval_batch_size
            )
            gen_edit_n = args.max_gen_edit_items if s_idx == 0 else 6
            pb_metrics = evaluate_system_on_potemkin_benchmark(
                sys_mod,
                benchmark_dir=bench_dir,
                batch_size=args.eval_batch_size,
                max_classify_items=None,
                max_gen_edit_items=gen_edit_n,
            )
            elapsed = round(time.time() - t_run, 2)
            ps = sys_mod.parameter_summary()
            run_record = {
                "seed": seed,
                "elapsed_sec": elapsed,
                "parameters": ps,
                "heldout_counterfactual_nl": cf_metrics,
                "official_potemkin_benchmark": pb_metrics,
            }
            seed_runs.append(run_record)
            print(
                f"  [{variant:26s} | Seed {seed} | {elapsed:5.1f}s] "
                f"CF_PR={cf_metrics['counterfactual_potemkin_rate']:.4f} "
                f"(Anc={cf_metrics['anchor_pos_acc']:.3f}, Surf={cf_metrics['surface_intervened_acc']:.3f}, "
                f"Caus={cf_metrics['causal_edit_neg_acc']:.3f}, Val={cf_metrics['valence_switch_acc']:.3f}) | "
                f"Official_PR={pb_metrics['classify_all_32_concepts']['potemkin_rate_uncond']:.4f} "
                f"(Cond={pb_metrics['classify_all_32_concepts']['potemkin_rate_cond']:.4f}, "
                f"Unseen={pb_metrics['classify_unseen_zero_shot_concepts']['potemkin_rate_uncond']:.4f}, "
                f"GT={pb_metrics['classify_by_domain']['game_theory']['potemkin_rate_uncond']:.4f}, "
                f"Lit={pb_metrics['classify_by_domain']['literature']['potemkin_rate_uncond']:.4f}, "
                f"Psy={pb_metrics['classify_by_domain']['psychology']['potemkin_rate_uncond']:.4f})",
                flush=True,
            )

            unwrap_all_inlayer_modifications(shared_backbone)
            del sys_mod
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        all_variant_summaries[variant] = {
            "aggregated_multi_seed": aggregate_multi_seed_metrics(seed_runs),
            "per_seed_runs": seed_runs,
        }
        out_json.write_text(
            json.dumps(
                {
                    "experiment": "Phase-2C In-Layer Transformer NMDTU + Top-4 Attention LoRA",
                    "model": args.model,
                    "gpu": gpu_name,
                    "backbone_dtype": bb_dtype,
                    "top_layers": args.top_layers,
                    "lora_rank": args.lora_rank,
                    "inlayer_rank": args.inlayer_rank,
                    "dyadic_bits": dyadic_bits,
                    "seeds": seeds,
                    "steps": args.steps,
                    "batch_size": args.batch_size,
                    "variants": all_variant_summaries,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    final_payload = {
        "experiment": "Phase-2C In-Layer Transformer NMDTU + Top-4 Attention LoRA",
        "model": args.model,
        "gpu": gpu_name,
        "backbone_dtype": bb_dtype,
        "total_elapsed_sec": round(time.time() - t0_global, 2),
        "top_layers": args.top_layers,
        "lora_rank": args.lora_rank,
        "inlayer_rank": args.inlayer_rank,
        "head_nmdtu_rank": args.head_nmdtu_rank,
        "dyadic_bits": dyadic_bits,
        "seeds": seeds,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "variants": all_variant_summaries,
    }
    out_json.write_text(json.dumps(final_payload, indent=2), encoding="utf-8")
    print(f"\n[Phase2C-InLayer] Completed in {final_payload['total_elapsed_sec']:.1f}s! Saved to {out_json}", flush=True)


if __name__ == "__main__":
    main()
