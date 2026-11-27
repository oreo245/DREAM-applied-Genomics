"""Residue-aligned, bridge-only protein conditioning for frozen ProtiCelli.

H is the frozen CELL-Diff sequence-only representation, with special tokens
already removed. D and its four availability flags retain the frozen dynamics
normalizer. No image, protein identifier, VAE posterior or target enters here.
"""
from __future__ import annotations

import torch
from torch import nn


def masked_pool(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if values.ndim != 3 or mask.shape != values.shape[:2] or mask.dtype != torch.bool:
        raise ValueError("Expected [B,L,D] values and Boolean [B,L] residue mask")
    lengths = mask.sum(1, keepdim=True)
    if torch.any(lengths == 0):
        raise ValueError("Every protein needs at least one residue")
    return torch.where(mask[..., None], values, torch.zeros_like(values)).sum(1) / lengths


class ProteinConditioningBridge(nn.Module):
    """Matched static/stage-aware nonlinear aligned fusion and projection.

    Unused dynamics and noise slots are zeroed, while all arms retain the same
    graph. The residual output alone is zero-initialized; sigmoid gates start
    nonzero. At initialization the bridge equals its sequence-only base path,
    not every pretrained protein-ID vector.
    """

    def __init__(self, sequence_dim: int, output_dim: int, hidden_dim: int = 128,
                 dynamics_dim: int = 4, stage_aware: bool = False,
                 use_dynamics: bool = True, max_length: int = 2048):
        super().__init__()
        self.sequence_dim, self.output_dim = sequence_dim, output_dim
        self.dynamics_dim, self.hidden_dim = dynamics_dim, hidden_dim
        self.stage_aware, self.use_dynamics = stage_aware, use_dynamics
        self.max_length = max_length
        self.base = nn.Sequential(nn.Linear(sequence_dim, hidden_dim), nn.SiLU(),
                                  nn.Linear(hidden_dim, output_dim))
        self.fusion = nn.Sequential(nn.Linear(sequence_dim + 2 * dynamics_dim, hidden_dim),
                                    nn.SiLU(), nn.Linear(hidden_dim, hidden_dim), nn.SiLU())
        self.gate = nn.Sequential(nn.Linear(hidden_dim + 1, hidden_dim), nn.SiLU(),
                                  nn.Linear(hidden_dim, output_dim))
        self.residual = nn.Sequential(nn.Linear(hidden_dim + 1, hidden_dim), nn.SiLU(),
                                      nn.Linear(hidden_dim, output_dim))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)
        self.last_statistics = {}

    def configuration(self):
        return dict(sequence_dim=self.sequence_dim, output_dim=self.output_dim,
                    hidden_dim=self.hidden_dim, dynamics_dim=self.dynamics_dim,
                    stage_aware=self.stage_aware, use_dynamics=self.use_dynamics,
                    max_length=self.max_length)

    def parameter_counts(self):
        # Active gradient counts are observational; zero slots do not imply
        # matched effective capacity. Call after backward for that diagnostic.
        return {"nominal_trainable": sum(p.numel() for p in self.parameters() if p.requires_grad),
                "with_gradient": sum(p.numel() for p in self.parameters()
                                     if p.requires_grad and p.grad is not None),
                "nonzero_gradient_elements": sum(int(torch.count_nonzero(p.grad))
                                                for p in self.parameters() if p.grad is not None)}

    def _validate(self, h, mask):
        if h.ndim != 3 or h.shape[-1] != self.sequence_dim:
            raise ValueError("Unexpected frozen CELL-Diff representation dimensions")
        if h.shape[1] > self.max_length:
            raise ValueError("Sequence exceeds supported length; truncation is forbidden")
        if mask is None:
            mask = torch.ones(h.shape[:2], dtype=torch.bool, device=h.device)
        if mask.shape != h.shape[:2] or mask.dtype != torch.bool:
            raise ValueError("Residue mask shape/type mismatch")
        if not torch.isfinite(h[mask]).all():
            raise ValueError("Nonfinite sequence features at valid residues")
        return mask

    def base_embedding(self, h, mask=None):
        mask = self._validate(h, mask)
        return self.base(masked_pool(h, mask))

    def forward(self, h, dynamics=None, available=None, mask=None, *, sigma=None, c_noise=None):
        mask = self._validate(h, mask)
        shape = (*h.shape[:2], self.dynamics_dim)
        if self.use_dynamics:
            if dynamics is None or available is None or dynamics.shape != shape or available.shape != shape:
                raise ValueError("Aligned dynamics and availability must match every residue/descriptor")
            availability = available.to(device=h.device, dtype=torch.bool)
            valid = availability & mask[..., None]
            if not torch.isfinite(dynamics[valid]).all():
                raise ValueError("Nonfinite available dynamics")
            d = torch.where(valid, dynamics.to(h), torch.zeros(shape, device=h.device, dtype=h.dtype))
            a = availability.to(h.dtype)
        else:
            d = torch.zeros(shape, device=h.device, dtype=h.dtype)
            a = torch.zeros_like(d)
        # Avoid padded NaNs entering a linear operator before pooling.
        clean_h = torch.where(mask[..., None], h, torch.zeros_like(h))
        u = masked_pool(self.fusion(torch.cat((clean_h, d, a), dim=-1)), mask)
        if sigma is not None and c_noise is not None:
            raise ValueError("Supply sigma or its upstream EDM encoding, not both")
        if self.stage_aware:
            if sigma is not None:
                sigma = torch.as_tensor(sigma, device=h.device, dtype=h.dtype)
                if torch.any(sigma <= 0):
                    raise ValueError("EDM sigma must be positive at denoiser evaluations")
                noise = sigma.log() / 4
            elif c_noise is not None:
                noise = torch.as_tensor(c_noise, device=h.device, dtype=h.dtype)
            else:
                raise ValueError("Stage-aware conditioning requires actual EDM sigma/c_noise")
            noise = noise.reshape(-1)
            if noise.numel() == 1:
                noise = noise.expand(h.shape[0])
            if noise.numel() != h.shape[0] or not torch.isfinite(noise).all():
                raise ValueError("Noise encoding batch/finite mismatch")
            noise = noise[:, None]
        else:
            noise = torch.zeros((h.shape[0], 1), device=h.device, dtype=h.dtype)
        joint = torch.cat((u, noise), dim=-1)
        gate = torch.sigmoid(self.gate(joint))
        residual = self.residual(joint)
        base = self.base(masked_pool(clean_h, mask))
        self.last_statistics = {"gate_mean": float(gate.detach().mean()),
                                "residual_rms": float(residual.detach().square().mean().sqrt()),
                                "base_rms": float(base.detach().square().mean().sqrt()),
                                "c_noise_mean": float(noise.detach().mean())}
        return base + gate * residual
