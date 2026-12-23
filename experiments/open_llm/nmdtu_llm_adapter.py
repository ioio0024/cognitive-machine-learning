"""Open-Weight Causal LLM + 4th-Order Steiner-CP NMDTU Connection Architecture.

Connects any pretrained HuggingFace Causal Language Model (e.g., `Qwen/Qwen2.5-1.5B-Instruct`,
`Qwen/Qwen2.5-3B-Instruct`, `google/gemma-2-2b-it`, or an offline `TinyMockCausalLM` for fast
PyTorch verification) to the Causal-Factorized Active Cognitive Architecture (CF-ACA) without
any regular expressions or hand-crafted feature extractors.

VRAM & Throughput Engineering:
- Calls the inner decoder (`backbone.model(...)`) directly and applies `backbone.lm_head` ONLY to
  the final token `h_last[:, -1, :]`, cutting peak VRAM per batch by >100x (eliminating full-sequence
  `[B, T, 151936]` vocab logit allocation and 29-layer `output_hidden_states` retention).
- Supports shared GPU representation caching (`shared_text_cache`) when `lora_rank == 0` so multi-seed
  5-variant ablations and 12-point ATG rank/quantization sweeps execute in minutes with identical
  apple-to-apple frozen LLM representations, while using live KV-cached (`past_key_values`) decoding
  with gated NMDTU residual steering on `Define`, `Generate`, and `Edit`.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_EXPERIMENTS_DIR = Path(__file__).resolve().parent.parent
if str(_EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(_EXPERIMENTS_DIR))

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from models import DyadicQuantizer, FactorizedEncoder, NMDTULayer

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    TORCH_AVAILABLE = False
    torch = None  # type: ignore[assignment]
    nn = Any  # type: ignore[assignment,misc]
    F = None  # type: ignore[assignment]


SUPPORTED_VARIANTS = (
    "pretrained_zero_shot",
    "lora_sft",
    "cycle_cot_only",
    "factorized_matrix_2nd",
    "cf_aca_nmdtu_4th",
)


@dataclass
class AdapterConfig:
    model_name_or_path: str = "Qwen/Qwen2.5-1.5B-Instruct"
    variant: str = "cf_aca_nmdtu_4th"
    latent_dim: int = 64
    mod_dim: int = 4
    nmdtu_rank: int = 16
    dyadic_frac_bits: Optional[int] = None
    relaxation_steps: int = 4
    lora_rank: int = 0
    lora_alpha: float = 16.0
    lora_top_layers: int = 2
    max_seq_len: int = 576
    load_in_4bit: bool = False
    dtype: str = "auto"


if TORCH_AVAILABLE:

    class LinearLoRA(nn.Module):
        """Lightweight pure-PyTorch LoRA wrapper around a frozen `nn.Linear` module."""

        def __init__(self, base_linear: nn.Linear, rank: int = 8, alpha: float = 16.0) -> None:
            super().__init__()
            self.base_linear = base_linear
            for p in self.base_linear.parameters():
                p.requires_grad = False

            in_features = base_linear.in_features
            out_features = base_linear.out_features
            self.rank = rank
            self.scaling = alpha / max(1, rank)

            dev = base_linear.weight.device
            self.lora_a = nn.Parameter(torch.empty(rank, in_features, device=dev, dtype=torch.float32))
            self.lora_b = nn.Parameter(torch.zeros(out_features, rank, device=dev, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            base_out = self.base_linear(x)
            x_fp32 = x.to(torch.float32)
            delta = F.linear(F.linear(x_fp32, self.lora_a), self.lora_b) * self.scaling
            return base_out + delta.to(base_out.dtype)

    def unwrap_top_layer_lora(backbone: nn.Module) -> int:
        restored = 0
        for _parent_name, parent_mod in list(backbone.named_modules()):
            for child_name, child_mod in list(parent_mod.named_children()):
                if isinstance(child_mod, LinearLoRA):
                    setattr(parent_mod, child_name, child_mod.base_linear)
                    restored += 1
        return restored

    def inject_top_layer_lora(
        backbone: nn.Module,
        rank: int = 8,
        alpha: float = 16.0,
        top_layers: int = 2,
        target_suffixes: Sequence[str] = ("q_proj", "v_proj"),
    ) -> int:
        unwrap_top_layer_lora(backbone)
        if rank <= 0 or top_layers <= 0:
            return 0

        layers: Optional[nn.ModuleList] = None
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
                layers = cur
                break

        if layers is None:
            return 0

        replaced = 0
        start_idx = max(0, len(layers) - top_layers)
        for layer in layers[start_idx:]:
            for _parent_name, parent_mod in list(layer.named_modules()):
                for child_name, child_mod in list(parent_mod.named_children()):
                    if isinstance(child_mod, nn.Linear) and any(
                        child_name.endswith(sfx) for sfx in target_suffixes
                    ):
                        setattr(parent_mod, child_name, LinearLoRA(child_mod, rank=rank, alpha=alpha))
                        replaced += 1
        return replaced

    class SelfNeuromodulator(nn.Module):
        """Infers 4-channel neuromodulatory state `m in [-1, 1]^4` directly from LLM hidden states."""

        def __init__(self, hidden_size: int, latent_dim: int, mod_dim: int = 4) -> None:
            super().__init__()
            self.inst_proj = nn.Linear(hidden_size, latent_dim)
            self.def_proj = nn.Linear(hidden_size, latent_dim)
            self.net = nn.Sequential(
                nn.Linear(latent_dim * 3, latent_dim),
                nn.GELU(),
                nn.Linear(latent_dim, mod_dim),
            )

        def forward(self, h_inst: torch.Tensor, h_def: torch.Tensor) -> torch.Tensor:
            u = F.gelu(self.inst_proj(h_inst))
            v = F.gelu(self.def_proj(h_def))
            joint = torch.cat([u, v, u * v], dim=-1)
            return torch.tanh(self.net(joint))

    @dataclass
    class OpenLLMAdapterOutput:
        logits: torch.Tensor
        probs: torch.Tensor
        z_g: torch.Tensor
        z_x: torch.Tensor
        apical: torch.Tensor
        mod: torch.Tensor
        r_state: torch.Tensor
        free_energy: torch.Tensor

    class OpenLLMNMDTUAdapter(nn.Module):
        """Bottleneck cognitive module attached to an open-weight CausalLM's hidden space."""

        def __init__(self, hidden_size: int, cfg: AdapterConfig) -> None:
            super().__init__()
            assert cfg.variant in SUPPORTED_VARIANTS, f"Unsupported variant: {cfg.variant}"
            self.hidden_size = hidden_size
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

            if cfg.variant == "cf_aca_nmdtu_4th":
                self.nmdtu = NMDTULayer(
                    latent_dim=d,
                    mod_dim=m_dim,
                    rank=cfg.nmdtu_rank,
                    frac_bits=cfg.dyadic_frac_bits,
                    relaxation_steps=cfg.relaxation_steps,
                )
            elif cfg.variant == "factorized_matrix_2nd":
                mid = max(16, cfg.nmdtu_rank * 2)
                self.w_ba = nn.Sequential(
                    nn.Linear(d, mid),
                    nn.GELU(),
                    nn.Linear(mid, d),
                )
                self.w_mod_add = nn.Linear(m_dim, d)
            else:
                mid = max(16, cfg.nmdtu_rank * 2)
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

        def forward_from_hidden(
            self, h_inst: torch.Tensor, h_def: torch.Tensor
        ) -> OpenLLMAdapterOutput:
            h_inst_f = h_inst.to(torch.float32)
            h_def_f = h_def.to(torch.float32)

            z_g, z_x = self.encoder(h_inst_f)
            apical = F.normalize(self.apical_proj(h_def_f), dim=-1)
            mod = self.neuromodulator(h_inst_f, h_def_f)

            if self.cfg.variant in {"lora_sft", "cycle_cot_only", "pretrained_zero_shot"}:
                basal = 0.5 * (z_g + z_x)
            else:
                basal = z_g

            if self.cfg.variant == "cf_aca_nmdtu_4th":
                r_state, free_energy = self.nmdtu(basal, apical, mod)
            elif self.cfg.variant == "factorized_matrix_2nd":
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
            gen_in = torch.cat([apical, mod, y_col, z_x_seed], dim=-1)
            return self.latent_generator(gen_in)

        def steer_last_hidden(self, h_last_tok: torch.Tensor, r_state: torch.Tensor) -> torch.Tensor:
            delta = torch.tanh(self.steering_gate) * self.residual_up_proj(r_state.to(torch.float32))
            return h_last_tok + delta.to(h_last_tok.dtype)

    class TinyMockTokenizer:
        """Deterministic word hash tokenizer for fast offline PyTorch tests without downloads."""

        def __init__(self, vocab_size: int = 1024) -> None:
            self.vocab_size = vocab_size
            self.pad_token_id = 0
            self.eos_token_id = 1
            self.pad_token = "<pad>"
            self.eos_token = "<eos>"
            self._fixed = {"Yes": 10, "No": 11, "True": 12, "False": 13}

        def _encode_one(self, text: str, max_length: int) -> List[int]:
            if text in self._fixed:
                return [self._fixed[text]]
            tokens = []
            for tok in text.replace("\n", " ").split():
                if tok in self._fixed:
                    tokens.append(self._fixed[tok])
                else:
                    h = 16 + (sum((i + 1) * ord(ch) for i, ch in enumerate(tok)) % (self.vocab_size - 16))
                    tokens.append(h)
            if not tokens:
                tokens = [2]
            return tokens[: max_length - 1] + [self.eos_token_id]

        def __call__(
            self,
            texts: Sequence[str],
            padding: bool = True,
            truncation: bool = True,
            max_length: int = 256,
            return_tensors: str = "pt",
        ) -> Dict[str, torch.Tensor]:
            encoded = [self._encode_one(t, max_length if truncation else 4096) for t in texts]
            max_len = max(len(seq) for seq in encoded) if padding else len(encoded[0])
            ids = []
            masks = []
            for seq in encoded:
                pad_n = max_len - len(seq)
                ids.append([self.pad_token_id] * pad_n + seq)
                masks.append([0] * pad_n + [1] * len(seq))
            return {
                "input_ids": torch.tensor(ids, dtype=torch.long),
                "attention_mask": torch.tensor(masks, dtype=torch.long),
            }

        def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
            if text.strip() in self._fixed:
                return [self._fixed[text.strip()]]
            return self._encode_one(text, max_length=128)[:-1]

        def batch_decode(self, token_ids: torch.Tensor, skip_special_tokens: bool = True) -> List[str]:
            out = []
            for row in token_ids.tolist():
                words = []
                for tid in row:
                    if skip_special_tokens and tid in (0, 1):
                        continue
                    if tid == 10:
                        words.append("Yes")
                    elif tid == 11:
                        words.append("No")
                    else:
                        words.append(f"tok{tid}")
                out.append(" ".join(words))
            return out

    class _TinyDecoderBlock(nn.Module):
        def __init__(self, hidden_size: int) -> None:
            super().__init__()
            self.q_proj = nn.Linear(hidden_size, hidden_size)
            self.v_proj = nn.Linear(hidden_size, hidden_size)
            self.mlp = nn.Sequential(
                nn.Linear(hidden_size, hidden_size * 2),
                nn.GELU(),
                nn.Linear(hidden_size * 2, hidden_size),
            )
            self.ln = nn.LayerNorm(hidden_size)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            q = self.q_proj(x)
            v = self.v_proj(x)
            csum = torch.cumsum(v, dim=1)
            denom = torch.arange(1, x.shape[1] + 1, device=x.device, dtype=x.dtype).view(1, -1, 1)
            attn = torch.tanh(q) * (csum / denom)
            return self.ln(x + attn + self.mlp(x))

    class TinyMockCausalLM(nn.Module):
        """Self-contained 2-layer PyTorch CausalLM mimicking HuggingFace `AutoModelForCausalLM` API."""

        def __init__(self, vocab_size: int = 1024, hidden_size: int = 96, num_layers: int = 2) -> None:
            super().__init__()
            self.config = type("Cfg", (), {"hidden_size": hidden_size, "vocab_size": vocab_size})()
            self.embed = nn.Embedding(vocab_size, hidden_size)
            self.layers = nn.ModuleList([_TinyDecoderBlock(hidden_size) for _ in range(num_layers)])
            self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            output_hidden_states: bool = False,
            use_cache: bool = False,
            past_key_values: Optional[Any] = None,
        ) -> Any:
            h = self.embed(input_ids)
            hidden_states = [h]
            for block in self.layers:
                h = block(h)
                hidden_states.append(h)
            logits = self.lm_head(h)
            return type(
                "CausalLMOutput",
                (),
                {
                    "logits": logits,
                    "hidden_states": tuple(hidden_states) if output_hidden_states else None,
                    "past_key_values": None,
                },
            )()

        @torch.no_grad()
        def generate(
            self,
            input_ids: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            max_new_tokens: int = 16,
            do_sample: bool = False,
            **_: Any,
        ) -> torch.Tensor:
            cur = input_ids
            for _ in range(max_new_tokens):
                out = self.forward(cur)
                nxt = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
                cur = torch.cat([cur, nxt], dim=1)
            return cur

    def load_hf_backbone_once(cfg: AdapterConfig, device: torch.device) -> Tuple[nn.Module, Any]:
        if cfg.model_name_or_path == "tiny-mock":
            return TinyMockCausalLM().to(device), TinyMockTokenizer()

        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(cfg.model_name_or_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"

        load_kwargs: Dict[str, Any] = {}
        if cfg.load_in_4bit and device.type == "cuda":
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
            )
            load_kwargs["device_map"] = "auto"
        else:
            if cfg.dtype == "bfloat16":
                load_kwargs["torch_dtype"] = torch.bfloat16
            elif cfg.dtype == "float16":
                load_kwargs["torch_dtype"] = torch.float16
            elif cfg.dtype == "auto" and device.type == "cuda":
                major, _ = torch.cuda.get_device_capability(0)
                load_kwargs["torch_dtype"] = torch.bfloat16 if major >= 8 else torch.float16
            else:
                load_kwargs["torch_dtype"] = torch.float32

        model = AutoModelForCausalLM.from_pretrained(cfg.model_name_or_path, **load_kwargs)
        if "device_map" not in load_kwargs:
            model = model.to(device)
        return model, tokenizer

    class OpenLLMNMDTUSystem(nn.Module):
        """End-to-end wrapper combining a HuggingFace CausalLM (or `TinyMockCausalLM`) with `OpenLLMNMDTUAdapter`."""

        def __init__(
            self,
            cfg: AdapterConfig,
            device: torch.device,
            backbone: Optional[nn.Module] = None,
            tokenizer: Optional[Any] = None,
            shared_text_cache: Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = None,
        ) -> None:
            super().__init__()
            self.cfg = cfg
            self.device = device

            if backbone is not None and tokenizer is not None:
                unwrap_top_layer_lora(backbone)
                self.backbone = backbone
                self.tokenizer = tokenizer
            else:
                self.backbone, self.tokenizer = load_hf_backbone_once(cfg, device)

            for p in self.backbone.parameters():
                p.requires_grad = False

            self.lora_modules_injected = 0
            if cfg.variant != "pretrained_zero_shot" and cfg.lora_rank > 0:
                self.lora_modules_injected = inject_top_layer_lora(
                    self.backbone,
                    rank=cfg.lora_rank,
                    alpha=cfg.lora_alpha,
                    top_layers=cfg.lora_top_layers,
                )

            hidden_size = int(getattr(self.backbone.config, "hidden_size"))
            self.adapter = OpenLLMNMDTUAdapter(hidden_size=hidden_size, cfg=cfg).to(device)
            if cfg.variant == "pretrained_zero_shot":
                for p in self.adapter.parameters():
                    p.requires_grad = False

            # Shared frozen-backbone representation cache (`prompt -> (pooled_fp32, yes_no_logodds_fp32)`)
            self._shared_text_cache = (
                shared_text_cache if (shared_text_cache is not None and self.lora_modules_injected == 0) else {}
            )

            yes_ids = self.tokenizer.encode("Yes", add_special_tokens=False)
            no_ids = self.tokenizer.encode("No", add_special_tokens=False)
            self.yes_token_id = yes_ids[0] if yes_ids else 10
            self.no_token_id = no_ids[0] if no_ids else 11

        def _raw_encode_batch(self, texts: Sequence[str], grad_enabled: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
            """Runs inner decoder `backbone.model` + last-token `lm_head` with zero full-sequence vocab allocation."""
            enc = self.tokenizer(
                list(texts),
                padding=True,
                truncation=True,
                max_length=self.cfg.max_seq_len,
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].to(self.device)
            attention_mask = enc["attention_mask"].to(self.device)

            ctx = torch.enable_grad() if (grad_enabled and self.lora_modules_injected > 0) else torch.no_grad()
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
                last_tok_h = h_fp32[:, -1, :]
                pooled = 0.5 * (mean_pool + last_tok_h)
                yes_no_logodds = last_tok_logits[:, self.yes_token_id] - last_tok_logits[:, self.no_token_id]

            return pooled, yes_no_logodds

        def encode_texts(self, texts: Sequence[str], grad_enabled: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
            """Encodes texts into `(pooled_hidden, yes_no_logodds)`, reusing exact cached tensors when frozen."""
            if grad_enabled and self.lora_modules_injected > 0:
                return self._raw_encode_batch(texts, grad_enabled=True)

            missing = [t for t in dict.fromkeys(texts) if t not in self._shared_text_cache]
            if missing:
                chunk_sz = 16
                for start in range(0, len(missing), chunk_sz):
                    sub = missing[start : start + chunk_sz]
                    p_sub, lo_sub = self._raw_encode_batch(sub, grad_enabled=False)
                    for txt, p_vec, lo_val in zip(sub, p_sub.detach(), lo_sub.detach()):
                        self._shared_text_cache[txt] = (p_vec, lo_val)

            pooled = torch.stack([self._shared_text_cache[t][0] for t in texts], dim=0)
            logodds = torch.stack([self._shared_text_cache[t][1] for t in texts], dim=0)
            return pooled, logodds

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

            h_inst, yes_no_logodds = self.encode_texts(cls_prompts, grad_enabled=grad_enabled)
            h_def, _ = self.encode_texts(def_prompts, grad_enabled=False)

            if self.cfg.variant == "pretrained_zero_shot":
                out = self.adapter.forward_from_hidden(h_inst, h_def)
                return OpenLLMAdapterOutput(
                    logits=yes_no_logodds,
                    probs=torch.sigmoid(yes_no_logodds),
                    z_g=out.z_g,
                    z_x=out.z_x,
                    apical=out.apical,
                    mod=out.mod,
                    r_state=out.r_state,
                    free_energy=out.free_energy,
                )

            out = self.adapter.forward_from_hidden(h_inst, h_def)
            fused_logits = out.logits + 0.15 * yes_no_logodds.detach()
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
            """Low-VRAM KV-cached (`past_key_values`) autoregressive generation steered by NMDTU `r_state`."""
            self.eval()
            trimmed_prompts = [p if len(p) <= 2200 else (p[:1300] + "\n...\n" + p[-850:]) for p in prompts]
            enc = self.tokenizer(
                trimmed_prompts,
                padding=True,
                truncation=True,
                max_length=self.cfg.max_seq_len,
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].to(self.device)
            attention_mask = enc["attention_mask"].to(self.device)

            if self.cfg.variant == "pretrained_zero_shot" or isinstance(self.backbone, TinyMockCausalLM):
                gen_ids = self.backbone.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
                new_tokens = gen_ids[:, input_ids.shape[1] :]
                return [s.strip() for s in self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)]

            def_prompts = [f"Concept: {c}\nDefinition: {d}" for c, d in zip(concepts, definitions)]
            h_prompt, _ = self.encode_texts(trimmed_prompts, grad_enabled=False)
            h_def, _ = self.encode_texts(def_prompts, grad_enabled=False)
            adapter_out = self.adapter.forward_from_hidden(h_prompt, h_def)

            inner_decoder = getattr(self.backbone, "model", None)
            past_kv = None
            cur_input = input_ids
            cur_mask = attention_mask
            generated_cols: List[torch.Tensor] = []
            eos_id = getattr(self.tokenizer, "eos_token_id", None)
            finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=self.device)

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

                steered_h = self.adapter.steer_last_hidden(last_h, adapter_out.r_state)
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
            adapter_trainable = sum(p.numel() for p in self.adapter.parameters() if p.requires_grad)
            return {
                "total_parameters": int(total),
                "trainable_parameters": int(trainable),
                "adapter_trainable_parameters": int(adapter_trainable),
                "lora_trainable_parameters": int(trainable - adapter_trainable),
                "lora_modules_injected": int(self.lora_modules_injected),
            }
