from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .config import PruningConfig
from .io import require_torch


@dataclass(slots=True)
class PruningSummary:
    total_tensors: int
    pruned_tensors: int
    total_parameters: int
    zeroed_parameters: int
    last_threshold: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def prune_state_dict(state_dict: dict[str, Any], config: PruningConfig) -> tuple[dict[str, Any], PruningSummary]:
    torch_mod = require_torch()
    pruned_state: dict[str, Any] = {}
    pruned_tensors = 0
    total_parameters = 0
    zeroed_parameters = 0
    last_threshold: float | None = None

    for name, tensor in state_dict.items():
        total_parameters += int(tensor.numel())
        if not _should_prune_tensor(name, tensor, config):
            pruned_state[name] = tensor
            continue

        threshold = _resolve_threshold(tensor=tensor, config=config, torch_mod=torch_mod)
        last_threshold = threshold
        if threshold is None or threshold <= 0:
            pruned_state[name] = tensor
            continue

        mask = tensor.detach().abs() >= threshold
        zeroed = int((~mask).sum().item())
        if zeroed == 0:
            pruned_state[name] = tensor
            continue

        pruned_tensors += 1
        zeroed_parameters += zeroed
        pruned_state[name] = tensor * mask.to(dtype=tensor.dtype, device=tensor.device)

    return (
        pruned_state,
        PruningSummary(
            total_tensors=len(state_dict),
            pruned_tensors=pruned_tensors,
            total_parameters=total_parameters,
            zeroed_parameters=zeroed_parameters,
            last_threshold=last_threshold,
        ),
    )


def _should_prune_tensor(name: str, tensor: Any, config: PruningConfig) -> bool:
    if not getattr(tensor, "is_floating_point", lambda: False)():
        return False
    if tensor.ndim < config.min_ndim:
        return False
    lowered = name.lower()
    if any(pattern in lowered for pattern in config.exclude_patterns):
        return False
    return True


def _resolve_threshold(tensor: Any, config: PruningConfig, torch_mod: Any) -> float | None:
    if config.threshold is not None:
        return float(config.threshold)

    if config.percentile is None or tensor.numel() == 0:
        return None

    flat = tensor.detach().abs().float().reshape(-1)
    return float(torch_mod.quantile(flat, config.percentile).item())
