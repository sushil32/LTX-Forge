from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

from .config import QuantizationConfig
from .graph import classify_tensor
from .io import require_torch, tensor_num_bytes


@dataclass(slots=True)
class QuantizedTensorRecord:
    name: str
    precision: str
    role: str
    stored_tensors: dict[str, Any]
    metadata: dict[str, Any]
    original_shape: list[int]
    original_dtype: str
    original_numel: int

    def to_metadata(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "precision": self.precision,
            "role": self.role,
            "stored_tensor_names": sorted(self.stored_tensors),
            "original_shape": self.original_shape,
            "original_dtype": self.original_dtype,
            "original_numel": self.original_numel,
            **self.metadata,
        }


@dataclass(slots=True)
class QuantizationSummary:
    records: dict[str, QuantizedTensorRecord]
    precision_counts: dict[str, int]
    original_bytes: int
    stored_bytes: int

    def compression_ratio(self) -> float:
        if self.stored_bytes == 0:
            return 0.0
        return self.original_bytes / self.stored_bytes

    def to_dict(self) -> dict[str, Any]:
        return {
            "precision_counts": self.precision_counts,
            "original_bytes": self.original_bytes,
            "stored_bytes": self.stored_bytes,
            "compression_ratio": self.compression_ratio(),
        }


def quantize_state_dict(
    state_dict: dict[str, Any],
    quantization_config: QuantizationConfig,
) -> QuantizationSummary:
    records: dict[str, QuantizedTensorRecord] = {}
    precision_counts: Counter[str] = Counter()
    original_bytes = 0
    stored_bytes = 0

    for name, tensor in state_dict.items():
        role = classify_tensor(name)
        precision = resolve_precision(name=name, role=role, tensor=tensor, config=quantization_config)
        record = quantize_tensor(name=name, tensor=tensor, precision=precision, role=role, config=quantization_config)
        records[name] = record
        precision_counts[precision] += 1
        original_bytes += tensor_num_bytes(tensor)
        stored_bytes += sum(tensor_num_bytes(stored) for stored in record.stored_tensors.values())

    return QuantizationSummary(
        records=records,
        precision_counts=dict(precision_counts),
        original_bytes=original_bytes,
        stored_bytes=stored_bytes,
    )


def resolve_precision(name: str, role: str, tensor: Any, config: QuantizationConfig) -> str:
    if not getattr(tensor, "is_floating_point", lambda: False)():
        return "fp32"

    lowered = name.lower()
    if any(pattern in lowered for pattern in config.skip_patterns):
        return "fp16"
    if tensor.ndim <= 1 or any(pattern in lowered for pattern in config.sensitive_patterns):
        return config.sensitive_precision
    if role == "attention":
        return config.attention_precision
    if role == "output":
        return config.output_precision
    return config.default_precision


def quantize_tensor(name: str, tensor: Any, precision: str, role: str, config: QuantizationConfig) -> QuantizedTensorRecord:
    if precision == "fp32":
        return _wrap_passthrough(name=name, source=tensor, stored=tensor.float(), precision=precision, role=role)
    if precision == "fp16":
        return _wrap_passthrough(name=name, source=tensor, stored=tensor.half(), precision=precision, role=role)
    if precision == "int8":
        return _quantize_int8(name=name, tensor=tensor, role=role, config=config)
    if precision == "int4":
        return _quantize_int4(name=name, tensor=tensor, role=role, config=config)
    raise ValueError(f"Unsupported precision: {precision}")


def _wrap_passthrough(name: str, source: Any, stored: Any, precision: str, role: str) -> QuantizedTensorRecord:
    return QuantizedTensorRecord(
        name=name,
        precision=precision,
        role=role,
        stored_tensors={"data": stored.detach().cpu().contiguous()},
        metadata={"scheme": "passthrough"},
        original_shape=list(source.shape),
        original_dtype=str(source.dtype),
        original_numel=int(source.numel()),
    )


def _quantize_int8(name: str, tensor: Any, role: str, config: QuantizationConfig) -> QuantizedTensorRecord:
    quantized, scale = _symmetric_quantize(
        tensor=tensor,
        levels=127,
        per_channel=config.per_channel and tensor.ndim > 1,
        axis=config.channel_axis,
    )
    return QuantizedTensorRecord(
        name=name,
        precision="int8",
        role=role,
        stored_tensors={"data": quantized, "scale": scale},
        metadata={
            "scheme": "symmetric",
            "axis": config.channel_axis if config.per_channel and tensor.ndim > 1 else None,
        },
        original_shape=list(tensor.shape),
        original_dtype=str(tensor.dtype),
        original_numel=int(tensor.numel()),
    )


def _quantize_int4(name: str, tensor: Any, role: str, config: QuantizationConfig) -> QuantizedTensorRecord:
    torch_mod = require_torch()
    quantized, scale = _symmetric_quantize(
        tensor=tensor,
        levels=7,
        per_channel=config.per_channel and tensor.ndim > 1,
        axis=config.channel_axis,
    )
    packed = pack_int4_tensor(quantized)
    return QuantizedTensorRecord(
        name=name,
        precision="int4",
        role=role,
        stored_tensors={"data": packed, "scale": scale},
        metadata={
            "scheme": "symmetric_packed_int4",
            "axis": config.channel_axis if config.per_channel and tensor.ndim > 1 else None,
            "numel": int(tensor.numel()),
            "packed_dtype": str(torch_mod.uint8),
        },
        original_shape=list(tensor.shape),
        original_dtype=str(tensor.dtype),
        original_numel=int(tensor.numel()),
    )


def _symmetric_quantize(tensor: Any, levels: int, per_channel: bool, axis: int) -> tuple[Any, Any]:
    torch_mod = require_torch()
    source = tensor.detach().float().cpu()
    if per_channel and source.ndim > 1:
        reduce_dims = tuple(index for index in range(source.ndim) if index != axis)
        max_abs = source.abs().amax(dim=reduce_dims, keepdim=True)
    else:
        max_abs = source.abs().max()

    max_abs = torch_mod.clamp(max_abs, min=1e-8)
    scale = max_abs / float(levels)
    quantized = torch_mod.round(source / scale).clamp(-levels, levels)
    return quantized.to(torch_mod.int8), scale.to(torch_mod.float32)


def pack_int4_tensor(values: Any) -> Any:
    torch_mod = require_torch()
    flat = values.reshape(-1).to(torch_mod.int16)
    if flat.numel() % 2 == 1:
        flat = torch_mod.cat([flat, torch_mod.zeros(1, dtype=torch_mod.int16)])

    unsigned = torch_mod.remainder(flat, 16).to(torch_mod.uint8)
    high = unsigned[0::2] << 4
    low = unsigned[1::2]
    return (high | low).contiguous()


def unpack_int4_tensor(packed: Any, numel: int) -> Any:
    torch_mod = require_torch()
    unpacked = torch_mod.empty(packed.numel() * 2, dtype=torch_mod.int16)
    unpacked[0::2] = ((packed >> 4) & 0x0F).to(torch_mod.int16)
    unpacked[1::2] = (packed & 0x0F).to(torch_mod.int16)
    unpacked = unpacked[:numel]
    unpacked[unpacked >= 8] -= 16
    return unpacked.to(torch_mod.int8)


def dequantize_record(record: QuantizedTensorRecord) -> Any:
    torch_mod = require_torch()
    if record.precision in {"fp32", "fp16"}:
        return record.stored_tensors["data"].float()
    if record.precision == "int8":
        return record.stored_tensors["data"].float() * record.stored_tensors["scale"].float()
    if record.precision == "int4":
        unpacked = unpack_int4_tensor(record.stored_tensors["data"], record.metadata["numel"])
        restored = unpacked.reshape(record.original_shape).float()
        return restored * record.stored_tensors["scale"].float()
    raise ValueError(f"Unsupported precision for dequantization: {record.precision}")
