from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .io import save_tensor_payload, write_json
from .quantization import QuantizationSummary


@dataclass(slots=True)
class PackageArtifact:
    artifact_path: str
    metadata_path: str
    format: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def package_quantized_component(
    output_dir: str | Path,
    stem: str,
    quantization_summary: QuantizationSummary,
    prefer_safetensors: bool = True,
) -> PackageArtifact:
    root = Path(output_dir)
    tensor_payload: dict[str, Any] = {}
    weight_metadata: dict[str, Any] = {}

    for name, record in quantization_summary.records.items():
        tensor_keys: dict[str, str] = {}
        for field_name, tensor in record.stored_tensors.items():
            key = f"{name}::{field_name}"
            tensor_payload[key] = tensor
            tensor_keys[field_name] = key
        weight_metadata[name] = {**record.to_metadata(), "tensor_keys": tensor_keys}

    base_path = root / stem
    artifact_path = save_tensor_payload(base_path, tensor_payload, prefer_safetensors=prefer_safetensors)
    metadata_path = write_json(
        artifact_path.with_suffix(".metadata.json"),
        {
            "format": "ltx-forge.quantized.v1",
            "artifact_path": str(artifact_path),
            "weights": weight_metadata,
            "summary": quantization_summary.to_dict(),
        },
    )

    return PackageArtifact(
        artifact_path=str(artifact_path),
        metadata_path=str(metadata_path),
        format=artifact_path.suffix.lstrip("."),
    )
