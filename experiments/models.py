"""CF-ACA Phase-1 & Phase-2 Neural Architectures (PyTorch: CUDA / Apple MPS / CPU).

Implements the four formal comparison models and memory modules from `docs/04` and `docs/06`:
1. `BaselineMatrixERM`: 2nd-order additive matrix-affine network (y = A x + B m + b) trained with L1 loss.
2. `CycleOnlyModel`: Reasoning-LLM analog (L1 + L_cycle, no interventional invariance — tests Theorem 2.2).
3. `CFACAFactorizedMatrix`: Factorized (g, x) + L_cycle + L_intervention, but additive 2nd-order neuromodulation
   (tests Theorem 5.1b impossibility of valence-switched circuit multiplexing in matrix-affine layers).
4. `CFACAFullNMDTU`: Full CF-ACA with 4th-order Steiner-Hub CP Neuromodulated Dendritic Tensor Unit (NMDTU),
   configurable bottleneck rank `R`, `b`-bit dyadic quantization (testing ATG Theorem 1.1), iterative
   variational free-energy relaxation, and Metacognitive Epistemic Abstention Gate (Theorem 4.3).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def detect_device(preferred: str = "auto") -> torch.device:
    """Selects CUDA (Colab A100/L4/G4), Apple MPS (M1-M4 Metal), or CPU."""
    if preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class DyadicQuantizer(nn.Module):
    """Simulates dyadic rational tensor entries in `2^{-b} Z` with optional `2^q` congruence wrap
    using a Straight-Through Estimator (STE) to empirically test ATG Theorem 1.1 stability."""

    def __init__(self, frac_bits: Optional[int] = None, cong_bits: Optional[int] = None) -> None:
        super().__init__()
        self.frac_bits = frac_bits
        self.cong_bits = cong_bits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.frac_bits is None:
            return x
        scale = float(2 ** self.frac_bits) if self.frac_bits > 0 else 1.0
        q = torch.round(x * scale) / scale
        if self.cong_bits is not None:
            modulus = float(2 ** self.cong_bits)
            q = torch.remainder(q + 0.5 * modulus, modulus) - 0.5 * modulus
        return x + (q - x).detach()


class FactorizedEncoder(nn.Module):
    """Separates raw input observation `o = [g_noisy, x_surface]` into disentangled
    structural coordinates `z_g` and surface filler `z_x` with orthogonality penalty."""

    def __init__(self, obs_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.struct_net = nn.Sequential(
            nn.Linear(obs_dim, latent_dim * 2),
            nn.GELU(),
            nn.Linear(latent_dim * 2, latent_dim),
        )
        self.surf_net = nn.Sequential(
            nn.Linear(obs_dim, latent_dim * 2),
            nn.GELU(),
            nn.Linear(latent_dim * 2, latent_dim),
        )

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z_g = F.normalize(self.struct_net(obs), dim=-1)
        z_x = F.normalize(self.surf_net(obs), dim=-1)
        return z_g, z_x

    @staticmethod
    def orthogonality_loss(z_g: torch.Tensor, z_x: torch.Tensor) -> torch.Tensor:
        """Empirical cross-covariance penalty bounding mutual information `I(g; x)`."""
        zg_c = z_g - z_g.mean(dim=0, keepdim=True)
        zx_c = z_x - z_x.mean(dim=0, keepdim=True)
        cov = (zg_c.T @ zx_c) / max(1, z_g.shape[0] - 1)
        return (cov ** 2).mean()


class NMDTULayer(nn.Module):
    """4th-Order Steiner-Hub CP Neuromodulated Dendritic Tensor Unit (Theorems 5.2, 5.3, 5.6)."""

    def __init__(
        self,
        latent_dim: int,
        mod_dim: int,
        rank: int,
        frac_bits: Optional[int] = None,
        relaxation_steps: int = 4,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.rank = rank
        self.relaxation_steps = relaxation_steps

        self.u_basal = nn.Linear(latent_dim, rank, bias=False)
        self.v_apical = nn.Linear(latent_dim, rank, bias=False)
        self.m_mod = nn.Linear(mod_dim, rank, bias=False)
        self.w_out = nn.Linear(rank, latent_dim, bias=True)

        self.top_down_pred = nn.Linear(latent_dim + mod_dim, latent_dim)
        self.precision_log_gain = nn.Linear(mod_dim, latent_dim)
        self.quant = DyadicQuantizer(frac_bits=frac_bits)

    def trilinear_hub(
        self, basal: torch.Tensor, apical: torch.Tensor, mod: torch.Tensor
    ) -> torch.Tensor:
        hb = self.quant(self.u_basal(basal))
        ha = self.quant(self.v_apical(apical))
        hm = self.quant(self.m_mod(mod))
        hub = hb * ha * hm
        return self.w_out(self.quant(hub))

    def forward(
        self, basal: torch.Tensor, apical: torch.Tensor, mod: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        precision = torch.exp(torch.clamp(self.precision_log_gain(mod), -2.0, 2.0))
        b_hat = self.top_down_pred(torch.cat([apical, mod], dim=-1))

        r = basal.clone()
        step_lr = 0.25
        free_energy = torch.zeros(basal.shape[0], device=basal.device)

        for _ in range(self.relaxation_steps):
            pred_err = precision * (r - b_hat)
            bac_gate = self.trilinear_hub(r, apical, mod)
            r = r - step_lr * pred_err + step_lr * torch.tanh(bac_gate)
            free_energy = 0.5 * (precision * ((r - b_hat) ** 2)).mean(dim=-1)

        return r, free_energy


@dataclass
class ConceptModelOutput:
    logits: torch.Tensor
    z_g: torch.Tensor
    z_x: torch.Tensor
    free_energy: torch.Tensor
    generated_obs: Optional[torch.Tensor] = None


class CFACAConceptSystem(nn.Module):
    """Unified experimental harness supporting all 4 ablation variants on identical I/O."""

    def __init__(
        self,
        obs_dim: int,
        apical_dim: int,
        mod_dim: int,
        latent_dim: int = 32,
        rank: int = 16,
        variant: str = "cf_aca_nmdtu",
        frac_bits: Optional[int] = None,
    ) -> None:
        super().__init__()
        assert variant in {
            "baseline_matrix_erm",
            "cycle_only",
            "cf_aca_factorized_matrix",
            "cf_aca_nmdtu",
        }
        self.variant = variant
        self.obs_dim = obs_dim
        self.latent_dim = latent_dim

        self.def_head = nn.Linear(apical_dim, apical_dim)
        self.encoder = FactorizedEncoder(obs_dim, latent_dim)
        self.apical_proj = nn.Linear(apical_dim, latent_dim)

        if variant == "cf_aca_nmdtu":
            self.core_nmdtu = NMDTULayer(
                latent_dim=latent_dim, mod_dim=mod_dim, rank=rank, frac_bits=frac_bits
            )
        elif variant == "cf_aca_factorized_matrix":
            # Strictly additive 2nd-order neuromodulation (Theorem 5.1b test)
            self.w_ba = nn.Linear(latent_dim, latent_dim)
            self.w_mod_add = nn.Linear(mod_dim, latent_dim)
        else:
            self.affine_core = nn.Sequential(
                nn.Linear(latent_dim * 2 + mod_dim, latent_dim),
                nn.GELU(),
                nn.Linear(latent_dim, latent_dim),
            )

        self.cls_head = nn.Linear(latent_dim, 1)

        self.generator = nn.Sequential(
            nn.Linear(latent_dim + mod_dim + 1 + latent_dim, latent_dim * 2),
            nn.GELU(),
            nn.Linear(latent_dim * 2, obs_dim),
        )

    def classify_from_latents(
        self, z_g: torch.Tensor, z_x: torch.Tensor, apical: torch.Tensor, mod: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        a_lat = self.apical_proj(apical)
        if self.variant in {"baseline_matrix_erm", "cycle_only"}:
            basal_in = 0.5 * (z_g + z_x)
        else:
            basal_in = z_g

        if self.variant == "cf_aca_nmdtu":
            r_state, free_e = self.core_nmdtu(basal_in, a_lat, mod)
        elif self.variant == "cf_aca_factorized_matrix":
            r_state = self.w_ba(basal_in * a_lat) + self.w_mod_add(mod)
            free_e = torch.zeros(z_g.shape[0], device=z_g.device)
        else:
            r_state = self.affine_core(torch.cat([basal_in, a_lat, mod], dim=-1))
            free_e = torch.zeros(z_g.shape[0], device=z_g.device)

        logits = self.cls_head(r_state).squeeze(-1)
        return logits, free_e

    def forward(
        self, obs: torch.Tensor, apical: torch.Tensor, mod: torch.Tensor
    ) -> ConceptModelOutput:
        z_g, z_x = self.encoder(obs)
        logits, free_e = self.classify_from_latents(z_g, z_x, apical, mod)
        return ConceptModelOutput(logits=logits, z_g=z_g, z_x=z_x, free_energy=free_e)

    def generate_instance(
        self, apical: torch.Tensor, mod: torch.Tensor, target_y: torch.Tensor, z_x_seed: torch.Tensor
    ) -> torch.Tensor:
        a_lat = self.apical_proj(apical)
        y_col = target_y.unsqueeze(-1).float()
        gen_in = torch.cat([a_lat, mod, y_col, z_x_seed], dim=-1)
        return self.generator(gen_in)

    @torch.no_grad()
    def metacognitive_predict(
        self,
        obs: torch.Tensor,
        apical: torch.Tensor,
        mod: torch.Tensor,
        tau_free_energy: float = 0.85,
        tau_uncertainty: float = 0.22,
    ) -> Dict[str, torch.Tensor]:
        """Implements Theorem 4.3 Metacognitive Epistemic Abstention Gate."""
        out = self.forward(obs, apical, mod)
        probs = torch.sigmoid(out.logits)
        uncertainty = probs * (1.0 - probs)
        decisions = torch.zeros_like(out.logits, dtype=torch.long)
        high_u = (out.free_energy <= tau_free_energy) & (uncertainty > tau_uncertainty)
        high_f = out.free_energy > tau_free_energy
        decisions[high_u] = 1
        decisions[high_f] = 2
        return {
            "preds": (probs >= 0.5).long(),
            "probs": probs,
            "free_energy": out.free_energy,
            "uncertainty": uncertainty,
            "decisions": decisions,
        }


class ActiveForgettingFastWeightMemory(nn.Module):
    """Two-Timescale Surprise-Segmented Synaptic Memory with Active Forgetting (Theorem 4.2).

    Processes a single unlabeled stream `(k_t, v_t, F_t)` without any oracle target mask:
    - High-surprise novel schema bindings (`F_t > tau_consolidate`) consolidate via Delta projection
      into slow cortical weights `S_cons`.
    - Moderate-surprise episodic events (`tau_event < F_t <= tau_consolidate`) enter fast weights
      `S_fast` and decay homeostatically at rate `alpha_forget > 0`.
    """

    def __init__(
        self,
        dim: int,
        alpha_forget: float = 0.025,
        beta_write: float = 0.40,
        tau_event: float = 2.20,
        tau_consolidate: float = 4.00,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.alpha_forget = alpha_forget
        self.beta_write = beta_write
        self.tau_event = tau_event
        self.tau_consolidate = tau_consolidate

    @torch.no_grad()
    def run_stream(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        surprises: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, float]:
        """Processes stream `(keys, values)`. When `surprises` is omitted (`None`), computes
        endogenous associative prediction-error surprise `||v_t - (S_cons + S_fast) k_t||_2`
        internally with zero external oracle surprise tags."""
        device = keys.device
        s_fast = torch.zeros(self.dim, self.dim, device=device)
        s_cons = torch.zeros(self.dim, self.dim, device=device)
        eye = torch.eye(self.dim, device=device)

        for t in range(keys.shape[0]):
            k = F.normalize(keys[t], dim=-1).unsqueeze(-1)
            v = values[t].unsqueeze(-1)
            if surprises is None:
                v_hat = (s_cons + s_fast) @ k
                ft = float(torch.norm(v - v_hat, p=2).item())
            else:
                ft = float(surprises[t].item())
            s_fast = (1.0 - self.alpha_forget) * s_fast
            if ft > self.tau_consolidate:
                s_cons = s_cons @ (eye - (k @ k.T)) + (v @ k.T)
            elif ft > self.tau_event:
                s_fast = s_fast @ (eye - self.beta_write * (k @ k.T)) + self.beta_write * (v @ k.T)

        total_mem = s_cons + s_fast
        return total_mem, float(torch.norm(s_fast, p="fro").item())
