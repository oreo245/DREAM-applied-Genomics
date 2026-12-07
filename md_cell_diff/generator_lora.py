"""Rank-eight Q/V-only adapters for the *actual* released ProtiCelli DiT.

The released 24-block model uses separate diffusers attn1.to_q/to_k/to_v
image-token self-attention projections, not protein cross-attention. Wrappers
retain original weight/bias objects and state-dict keys. Only added factors train.
"""
from __future__ import annotations

import math
from typing import Iterator

import torch
from torch import nn
from torch.nn import functional as F

VERSION = "proticelli-generator-lora-qv-v1"
LORA_SUFFIXES = (".lora_A", ".lora_B")


class UnsupportedLoRATarget(ValueError):
    """The pinned attention projection contract is absent or changed."""


class QVLoRALinear(nn.Linear):
    """A linear projection with frozen original tensors and zero-start delta.

    No full base-weight allocation/copy is made. A is normally distributed and B
    starts at zero; both must not start at zero. There is no dropout or bias delta.
    """

    def __init__(self, base: nn.Linear, *, rank: int, alpha: float,
                 generator: torch.Generator):
        nn.Module.__init__(self)
        if not isinstance(base, nn.Linear) or isinstance(base, QVLoRALinear):
            raise UnsupportedLoRATarget("Expected an unadapted torch.nn.Linear")
        self.in_features, self.out_features = base.in_features, base.out_features
        self.weight = base.weight
        self.bias = base.bias
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)
        self.rank, self.alpha, self.scaling = int(rank), float(alpha), float(alpha / rank)
        self.lora_A = nn.Parameter(torch.empty(rank, self.in_features,
                                             device=base.weight.device, dtype=base.weight.dtype))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank,
                                             device=base.weight.device, dtype=base.weight.dtype))
        with torch.no_grad():
            self.lora_A.normal_(mean=0., std=.02, generator=generator)
        self.train(base.training)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return F.linear(input, self.weight, self.bias) + self.scaling * F.linear(
            F.linear(input, self.lora_A), self.lora_B)


def _is_factor(name: str) -> bool:
    return name.endswith(LORA_SUFFIXES)


def lora_named_parameters(model: nn.Module) -> Iterator[tuple[str, nn.Parameter]]:
    for name, parameter in model.named_parameters():
        if _is_factor(name):
            yield name, parameter


def lora_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [p for _, p in lora_named_parameters(model)]


def base_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Canonical original names/tensors, excluding only added LoRA factors.

    Tensors are references to detached model state, not copied base checkpoints.
    Compare or hash them before/after an update; clone only in small unit tests.
    """
    return {name: value for name, value in model.state_dict().items() if not _is_factor(name)}


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Small CPU-only factor package; never includes pretrained weights."""
    result = {name: p.detach().cpu().clone() for name, p in lora_named_parameters(model)}
    if not result:
        raise UnsupportedLoRATarget("No LoRA factors are installed")
    return result


def load_lora_state_dict(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    current = dict(lora_named_parameters(model))
    if not current or set(current) != set(state):
        raise UnsupportedLoRATarget("LoRA checkpoint key set differs from installed targets")
    for name, parameter in current.items():
        value = state[name]
        if not isinstance(value, torch.Tensor) or value.shape != parameter.shape:
            raise UnsupportedLoRATarget("LoRA checkpoint tensor shape differs: " + name)
        if value.dtype != parameter.dtype or not bool(torch.isfinite(value).all()):
            raise UnsupportedLoRATarget("LoRA checkpoint must be finite and retain model dtype: " + name)
    with torch.no_grad():
        for name, parameter in current.items():
            parameter.copy_(state[name].to(device=parameter.device))


def freeze_backbone_eval(model: nn.Module) -> None:
    """Freeze/eval all original modules while keeping low-rank factors trainable.

    Call explicitly after any parent .train(); factors need gradients, not a
    changed module train mode. Attention/backbone dropout stays disabled.
    """
    model.eval()
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(_is_factor(name))


def install_lora(model: nn.Module, *, seed: int = 17, rank: int = 8,
                 alpha: float = 8.) -> dict:
    """Validate then wrap final ceil(blocks/4) attn1 Q/V projections.

    Missing matches, cross-attention substitutions and fused-QKV execution fail
    loudly. The pinned model has separate projections; adapting fused QKV is not
    silently substituted. This function never changes global RNG state.
    """
    if rank != 8 or float(alpha) != 8.:
        raise UnsupportedLoRATarget("This locked experiment requires rank8/alpha8")
    if lora_parameters(model):
        raise UnsupportedLoRATarget("LoRA already installed")
    blocks = getattr(model, "transformer_blocks", None)
    if not isinstance(blocks, nn.ModuleList) or not len(blocks):
        raise UnsupportedLoRATarget("Ordered transformer_blocks ModuleList missing")
    config = getattr(model, "config", None)
    if config is not None:
        configured = getattr(config, "num_layers", len(blocks))
        cross_dim = getattr(config, "cross_attention_dim", None)
        if configured != len(blocks) or cross_dim is not None:
            raise UnsupportedLoRATarget("Released layer-count/self-attention config differs")
    selected = list(range(len(blocks) - math.ceil(len(blocks) / 4), len(blocks)))
    targets = []
    for i in selected:
        block = blocks[i]
        attention = getattr(block, "attn1", None)
        if attention is None or getattr(block, "only_cross_attention", False):
            raise UnsupportedLoRATarget(f"Block{i} lacks image-token attn1")
        if getattr(attention, "fused_projections", False) or getattr(attention, "to_qkv", None) is not None:
            raise UnsupportedLoRATarget(f"Block{i} uses fused QKV; separate pinned path required")
        for projection in ("to_q", "to_k", "to_v"):
            linear = getattr(attention, projection, None)
            if not isinstance(linear, nn.Linear) or isinstance(linear, QVLoRALinear):
                raise UnsupportedLoRATarget(f"Block{i}.attn1.{projection} is not a plain linear")
            if not linear.weight.is_floating_point() or linear.weight.dtype != torch.float32:
                raise UnsupportedLoRATarget("FP32 projection contract required")
        for projection in ("to_q", "to_v"):
            linear = getattr(attention, projection)
            if rank > min(linear.in_features, linear.out_features):
                raise UnsupportedLoRATarget("Rank exceeds projection size")
            targets.append((i, projection, attention, linear))
    devices = {str(linear.weight.device) for _, _, _, linear in targets}
    if len(devices) != 1:
        raise UnsupportedLoRATarget("Pinned single-device projection contract required")
    device = targets[0][3].weight.device
    if device.type == "meta":
        raise UnsupportedLoRATarget("Install only after real pretrained weights are loaded")
    generator = torch.Generator(device=device).manual_seed(int(seed))
    records = []
    original_keys = set(model.state_dict())
    for i, projection, attention, linear in targets:
        wrapper = QVLoRALinear(linear, rank=rank, alpha=alpha, generator=generator)
        setattr(attention, projection, wrapper)
        records.append({"path": f"transformer_blocks.{i}.attn1.{projection}",
                        "block_index": i, "projection": projection,
                        "original_class": type(linear).__module__ + "." + type(linear).__qualname__,
                        "weight_shape": list(linear.weight.shape),
                        "bias_shape": list(linear.bias.shape) if linear.bias is not None else None,
                        "lora_A_shape": list(wrapper.lora_A.shape),
                        "lora_B_shape": list(wrapper.lora_B.shape),
                        "trainable_parameters": wrapper.lora_A.numel() + wrapper.lora_B.numel(),
                        "attention_class": type(attention).__module__ + "." + type(attention).__qualname__,
                        "processor_class": type(getattr(attention, "processor", None)).__name__})
    freeze_backbone_eval(model)
    if set(base_state_dict(model)) != original_keys:
        raise RuntimeError("LoRA installation changed canonical original checkpoint keys")
    return {"version": VERSION, "rank": rank, "alpha": float(alpha), "scale": alpha / rank,
            "dropout": 0., "trained_base_biases": False, "total_blocks": len(blocks),
            "selected_block_indices": selected, "ordered_module_paths": [r["path"] for r in records],
            "modules": records, "module_count": len(records),
            "trainable_parameters": sum(r["trainable_parameters"] for r in records),
            "initialization": {"A": "normal(mean=0,std=0.02)", "B": "zeros", "private_generator_seed": int(seed)},
            "original_tensors_reused_without_copy": True,
            "semantics": "attn1 image-token self-attention Q/V; protein enters existing modulation override",
            "module_behavior": "all base modules eval; LoRA dropout0; factors train via autograd",
            "K_and_output_projections_adapted": False}
