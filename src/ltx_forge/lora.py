from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .io import require_torch


PAIR_SUFFIXES = {
    ".lora_A.weight": "down",
    ".lora_B.weight": "up",
    ".lora_down.weight": "down",
    ".lora_up.weight": "up",
    ".lora.down.weight": "down",
    ".lora.up.weight": "up",
}

ALPHA_SUFFIXES = (".alpha", ".lora_alpha")
PREFIX_CANDIDATES = (
    "base_model.model.",
    "base_model.",
    "model.",
)


@dataclass(slots=True)
class LoRAPair:
    stem: str
    up_key: str | None = None
    down_key: str | None = None
    alpha: float | None = None


@dataclass(slots=True)
class LoRAMergeSummary:
    merged_pairs: int
    skipped_pairs: int
    matched_targets: list[str]
    missing_targets: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def collect_lora_pairs(lora_state_dict: dict[str, Any]) -> dict[str, LoRAPair]:
    pairs: dict[str, LoRAPair] = {}
    for key, value in lora_state_dict.items():
        matched = False
        for suffix, role in PAIR_SUFFIXES.items():
            if key.endswith(suffix):
                stem = key[: -len(suffix)]
                pair = pairs.setdefault(stem, LoRAPair(stem=stem))
                if role == "up":
                    pair.up_key = key
                else:
                    pair.down_key = key
                matched = True
                break
        if matched:
            continue

        for suffix in ALPHA_SUFFIXES:
            if key.endswith(suffix):
                stem = key[: -len(suffix)]
                pair = pairs.setdefault(stem, LoRAPair(stem=stem))
                if hasattr(value, "item"):
                    pair.alpha = float(value.item())
                else:
                    pair.alpha = float(value)
                break

    return pairs


def candidate_base_keys(stem: str) -> list[str]:
    stems = [stem]
    for prefix in PREFIX_CANDIDATES:
        if stem.startswith(prefix):
            stems.append(stem[len(prefix) :])

    deduped_stems: list[str] = []
    for candidate in stems:
        if candidate not in deduped_stems:
            deduped_stems.append(candidate)

    keys: list[str] = []
    for candidate in deduped_stems:
        keys.append(candidate)
        if not candidate.endswith(".weight"):
            keys.append(f"{candidate}.weight")
    return keys


def merge_lora_weights(
    base_state_dict: dict[str, Any],
    lora_state_dict: dict[str, Any],
    adapter_scale: float = 1.0,
) -> tuple[dict[str, Any], LoRAMergeSummary]:
    pairs = collect_lora_pairs(lora_state_dict)
    merged_state = dict(base_state_dict)
    matched_targets: list[str] = []
    missing_targets: list[str] = []
    merged_pairs = 0
    skipped_pairs = 0

    for stem, pair in pairs.items():
        if not pair.up_key or not pair.down_key:
            skipped_pairs += 1
            continue

        target_key = next((candidate for candidate in candidate_base_keys(stem) if candidate in merged_state), None)
        if target_key is None:
            missing_targets.append(stem)
            skipped_pairs += 1
            continue

        merged_state[target_key] = _merge_single_target(
            target=merged_state[target_key],
            down=lora_state_dict[pair.down_key],
            up=lora_state_dict[pair.up_key],
            alpha=pair.alpha,
            adapter_scale=adapter_scale,
        )
        matched_targets.append(target_key)
        merged_pairs += 1

    return (
        merged_state,
        LoRAMergeSummary(
            merged_pairs=merged_pairs,
            skipped_pairs=skipped_pairs,
            matched_targets=matched_targets,
            missing_targets=missing_targets,
        ),
    )


def _merge_single_target(target: Any, down: Any, up: Any, alpha: float | None, adapter_scale: float) -> Any:
    torch_mod = require_torch()
    if target.ndim < 2:
        raise ValueError("LoRA merge expects target tensors with at least 2 dimensions.")

    target_fp32 = target.detach().float()
    target_shape = target_fp32.shape
    target_matrix_shape = (target_shape[0], int(target_fp32.numel() / target_shape[0]))

    down_matrix = down.detach().float().reshape(down.shape[0], -1)
    up_matrix = up.detach().float().reshape(up.shape[0], -1)
    delta = up_matrix @ down_matrix

    if tuple(delta.shape) != target_matrix_shape:
        if tuple(delta.T.shape) == target_matrix_shape:
            delta = delta.T
        else:
            raise ValueError(
                f"LoRA shapes do not match target shape {tuple(target_shape)}: "
                f"up={tuple(up.shape)} down={tuple(down.shape)}"
            )

    rank = max(int(down_matrix.shape[0]), 1)
    scaling = adapter_scale * ((alpha / rank) if alpha is not None else 1.0)
    merged = target_fp32 + delta.reshape(target_shape) * scaling
    return merged.to(dtype=target.dtype, device=target.device if hasattr(target, "device") else None)
