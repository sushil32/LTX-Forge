from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any


ROLE_PATTERNS = {
    "attention": ["attn", "attention", "to_q", "to_k", "to_v", "q_proj", "k_proj", "v_proj", "o_proj", "to_out"],
    "mlp": ["mlp", "ff", "feed_forward", "gate_proj", "up_proj", "down_proj"],
    "norm": ["norm", "layernorm", "ln_"],
    "embedding": ["embedding", "embed", "wte", "tok_embeddings"],
    "output": ["final", "lm_head", "proj_out", "conv_out", "to_rgb", "head"],
    "convolution": ["conv"],
}


@dataclass(slots=True)
class TensorInfo:
    name: str
    role: str
    shape: list[int]
    dtype: str
    numel: int


@dataclass(slots=True)
class GraphAnalysis:
    tensor_count: int
    total_parameters: int
    role_parameter_counts: dict[str, int]
    role_tensor_counts: dict[str, int]
    dtype_counts: dict[str, int]
    tensors: list[TensorInfo]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def classify_tensor(name: str) -> str:
    lowered = name.lower()
    for role in ("attention", "mlp", "norm", "embedding", "output", "convolution"):
        if any(pattern in lowered for pattern in ROLE_PATTERNS[role]):
            return role
    return "other"


def analyze_state_dict(state_dict: dict[str, Any]) -> GraphAnalysis:
    role_parameter_counts: Counter[str] = Counter()
    role_tensor_counts: Counter[str] = Counter()
    dtype_counts: Counter[str] = Counter()
    tensor_infos: list[TensorInfo] = []

    for name, tensor in state_dict.items():
        role = classify_tensor(name)
        numel = int(tensor.numel())
        role_parameter_counts[role] += numel
        role_tensor_counts[role] += 1
        dtype_counts[str(tensor.dtype)] += 1
        tensor_infos.append(
            TensorInfo(
                name=name,
                role=role,
                shape=list(tensor.shape),
                dtype=str(tensor.dtype),
                numel=numel,
            )
        )

    total_parameters = sum(role_parameter_counts.values())
    return GraphAnalysis(
        tensor_count=len(state_dict),
        total_parameters=total_parameters,
        role_parameter_counts=dict(role_parameter_counts),
        role_tensor_counts=dict(role_tensor_counts),
        dtype_counts=dict(dtype_counts),
        tensors=tensor_infos,
    )
