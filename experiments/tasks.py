"""Synthetic & Structural Benchmarks for CF-ACA Phase-1 & Phase-2 Experiments.

Provides three deterministic, controlled benchmarks with exact counterfactual ground truth:
1. `NeuromodulatedPotemkinBenchmark`:
   - `d_c = 16` distinct 3-way concepts `(structural g, apical concept ID a, neuromodulatory valence m)`
   - Observational keystone distribution has 95% spurious correlation between surface cues `x` and `y`.
   - Evaluates Keystone Acc, Interventional Apply Acc, Constrained Gen Acc, Mancoridis Potemkin Rate,
     Self-Incoherence Score, and Valence-Switched Circuit Multiplexing Acc.
2. `ATGRankSweepConfig`:
   - Evaluates Steiner-hub bottleneck rank `R in {1, 2, 4, 8, 12, 16, 24, 32}` and dyadic bit-width `b`
     against `d_c = 16` shared 3-way concepts to test the ATG Theorem 1.1 phase transition.
3. `GridWorldMyhillNerodeBenchmark`:
   - 2D obstacle grid DFA testing shortest-path accuracy, detour accuracy, and Myhill-Nerode state
     compression (whether two distinct trajectories reaching state `q` produce identical action distributions).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F


@dataclass
class BatchData:
    obs: torch.Tensor              # [B, 2 * d_c] = concat(g, x_surface)
    obs_surf_intervened: torch.Tensor  # [B, 2 * d_c] = do(x <- x') with identical g
    obs_caus_intervened: torch.Tensor  # [B, 2 * d_c] = do(g <- g_flipped) breaking causal rule
    apical: torch.Tensor           # [B, d_c] one-hot / distributed concept selector
    mod: torch.Tensor              # [B, 4] = [DA_appetitive, 5HT_aversive, ACh_prec, NE_surprise]
    labels: torch.Tensor           # [B] in {0.0, 1.0}
    labels_caus_flipped: torch.Tensor  # [B] ground-truth after do(g <- g_flipped)


class NeuromodulatedPotemkinBenchmark:
    """3-Way `(g, a, m)` Concept & Counterfactual Benchmark (`d_c` orthogonal concepts).

    Applies fixed Haar-random orthogonal basis rotations `Q_obs in O(2*d_c)`, `Q_api in O(d_c)`,
    and `Q_mod in O(4)` by default (`basis_rotate=True`) so no coordinate-axis shortcut exists.
    """

    @staticmethod
    def _haar_orthogonal(dim: int, gen: torch.Generator) -> torch.Tensor:
        z = torch.randn((dim, dim), generator=gen)
        q, r = torch.linalg.qr(z)
        d = torch.diagonal(r)
        ph = torch.where(d >= 0.0, torch.ones_like(d), -torch.ones_like(d))
        return q * ph.unsqueeze(0)

    def __init__(
        self,
        num_concepts: int = 16,
        shortcut_corr: float = 0.95,
        seed: int = 42,
        basis_rotate: bool = True,
    ) -> None:
        self.num_concepts = num_concepts
        self.obs_dim = num_concepts * 2
        self.apical_dim = num_concepts
        self.mod_dim = 4
        self.shortcut_corr = shortcut_corr
        self.basis_rotate = basis_rotate
        self.rng = torch.Generator().manual_seed(seed)
        rot_gen = torch.Generator().manual_seed(seed + 7777)
        self.q_obs = self._haar_orthogonal(self.obs_dim, rot_gen)
        self.q_api = self._haar_orthogonal(self.apical_dim, rot_gen)
        self.q_mod = self._haar_orthogonal(self.mod_dim, rot_gen)

    @staticmethod
    def ground_truth_rule(g: torch.Tensor, concept_idx: torch.Tensor, valence_sign: torch.Tensor) -> torch.Tensor:
        """True 3-way trilinear concept rule:
        For concept `c in {0..d_c-1}`, validity requires `valence_sign * g[:, c] > 0`
        AND conjunctive secondary structural constraint `g[:, (c + 1) % d_c] > -0.25`.
        Notice this requires simultaneous 3-way alignment of `(g_c, apical_c, mod_valence)`!"""
        b_idx = torch.arange(g.shape[0], device=g.device)
        primary = g[b_idx, concept_idx] * valence_sign
        secondary = g[b_idx, (concept_idx + 1) % g.shape[1]]
        valid = (primary > 0.0) & (secondary > -0.25)
        return valid.float()

    def sample_batch(
        self, batch_size: int, mode: str = "train_observational", device: torch.device = torch.device("cpu")
    ) -> BatchData:
        """Modes:
        - `train_observational` / `keystone`: surface cue `x` correlates with label `y` at `shortcut_corr` (95%).
        - `interventional_apply`: surface cue `x` is completely independent uniform noise (`do(x)`).
        - `valence_inversion`: flips neuromodulatory valence `DA <-> 5-HT` (`m = -1` vs `+1`).
        """
        d = self.num_concepts
        concept_idx = torch.randint(0, d, (batch_size,), generator=self.rng).to(device)
        apical = F.one_hot(concept_idx, num_classes=d).float()

        g = (torch.rand((batch_size, d), generator=self.rng, device="cpu") * 2.0 - 1.0).to(device)
        # Prevent boundary ambiguity near 0
        g = torch.where(g.abs() < 0.15, torch.sign(g + 1e-6) * 0.25, g)

        if mode == "valence_inversion":
            appetitive = torch.zeros(batch_size, dtype=torch.bool, device=device)
        else:
            appetitive = (torch.rand(batch_size, generator=self.rng) > 0.5).to(device)

        valence_sign = torch.where(appetitive, torch.ones(batch_size, device=device), -torch.ones(batch_size, device=device))
        da = torch.where(appetitive, torch.ones(batch_size, device=device), torch.zeros(batch_size, device=device))
        serotonin = 1.0 - da
        ach = torch.full((batch_size,), 0.7, device=device)
        ne = torch.full((batch_size,), 0.3, device=device)
        mod = torch.stack([da - serotonin, serotonin, ach, ne], dim=-1)  # raw mod[:, 0] in {-1, +1}

        labels = self.ground_truth_rule(g, concept_idx, valence_sign)

        # Surface features x
        x_surf = (torch.randn((batch_size, d), generator=self.rng) * 0.35).to(device)
        b_idx = torch.arange(batch_size, device=device)

        if mode in {"train_observational", "keystone"}:
            corr_prob = self.shortcut_corr if mode == "train_observational" else 1.0
            aligned = (torch.rand(batch_size, generator=self.rng) < corr_prob).to(device)
            target_sign = labels * 2.0 - 1.0
            cue_sign = torch.where(aligned, target_sign, -target_sign)
            x_surf[b_idx, concept_idx] = cue_sign * 1.35
        else:
            # Interventional application: randomize surface template cues completely
            rand_sign = (torch.randint(0, 2, (batch_size,), generator=self.rng).to(device).float() * 2.0 - 1.0)
            x_surf[b_idx, concept_idx] = rand_sign * 1.35

        # Counterfactual surface intervention do(x <- x_prime) keeping g identical
        x_prime = (torch.randn((batch_size, d), generator=self.rng) * 0.4).to(device)
        x_prime[b_idx, concept_idx] = -x_surf[b_idx, concept_idx]

        # Counterfactual causal intervention do(g_c <- -g_c) flipping primary necessary condition
        g_flipped = g.clone()
        g_flipped[b_idx, concept_idx] = -g[b_idx, concept_idx]
        labels_flipped = self.ground_truth_rule(g_flipped, concept_idx, valence_sign)

        obs = torch.cat([g, x_surf], dim=-1)
        obs_surf_int = torch.cat([g, x_prime], dim=-1)
        obs_caus_int = torch.cat([g_flipped, x_surf], dim=-1)

        if self.basis_rotate:
            qo = self.q_obs.to(device)
            qa = self.q_api.to(device)
            qm = self.q_mod.to(device)
            obs = obs @ qo
            obs_surf_int = obs_surf_int @ qo
            obs_caus_int = obs_caus_int @ qo
            apical = apical @ qa
            mod = mod @ qm

        return BatchData(
            obs=obs,
            obs_surf_intervened=obs_surf_int,
            obs_caus_intervened=obs_caus_int,
            apical=apical,
            mod=mod,
            labels=labels,
            labels_caus_flipped=labels_flipped,
        )


class GridWorldMyhillNerodeBenchmark:
    """6x6 Grid World DFA with central obstacle testing Myhill-Nerode state equivalence."""

    ACTIONS: Tuple[Tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))  # U, D, L, R

    def __init__(self, grid_size: int = 6) -> None:
        self.grid_size = grid_size
        self.obstacles = {(2, 2), (2, 3), (3, 2)}

    def is_valid_cell(self, r: int, c: int) -> bool:
        return 0 <= r < self.grid_size and 0 <= c < self.grid_size and (r, c) not in self.obstacles

    def valid_action_mask(self, r: int, c: int) -> List[int]:
        return [
            1 if self.is_valid_cell(r + dr, c + dc) else 0
            for dr, dc in self.ACTIONS
        ]

    def equivalent_path_pairs(self) -> List[Tuple[List[int], List[int], Tuple[int, int]]]:
        """Returns pairs of distinct action prefixes `(path_A, path_B)` starting at `(0, 0)`
        that arrive at the exact same final DFA state `(r, c)` via different detours."""
        return [
            # Both reach (1, 2): R->R->D vs D->R->R
            ([3, 3, 1], [1, 3, 3], (1, 2)),
            # Both reach (1, 2) with detour loop: R->R->R->L->D vs D->R->R
            ([3, 3, 3, 2, 1], [1, 3, 3], (1, 2)),
            # Both reach (4, 1) around obstacle: D->D->D->D->R vs R->D->D->D->D
            ([1, 1, 1, 1, 3], [3, 1, 1, 1, 1], (4, 1)),
            # Detour around obstacle reaching (4, 4)
            ([3, 3, 3, 3, 1, 1, 1, 1], [1, 1, 1, 1, 3, 3, 3, 3], (4, 4)),
        ]
