from __future__ import annotations

import json
from pathlib import Path
from typing import Any

try:
    import torch
except ImportError:  # pragma: no cover - exercised when torch is absent
    torch = None

try:
    from safetensors.torch import load_file as safetensors_load_file
    from safetensors.torch import save_file as safetensors_save_file
except ImportError:  # pragma: no cover - exercised when safetensors is absent
    safetensors_load_file = None
    safetensors_save_file = None


MODEL_SUFFIXES = (".safetensors", ".pt", ".pth", ".bin")


def require_torch():
    if torch is None:
        raise RuntimeError("PyTorch is required to use LTX-Forge.")
    return torch


def safetensors_available() -> bool:
    return safetensors_load_file is not None and safetensors_save_file is not None


def load_state_dict(path: str | Path) -> dict[str, Any]:
    torch_mod = require_torch()
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Model path does not exist: {source}")

    if source.is_dir():
        merged: dict[str, Any] = {}
        files = sorted(candidate for candidate in source.iterdir() if candidate.suffix in MODEL_SUFFIXES)
        if not files:
            raise FileNotFoundError(f"No supported model files found in directory: {source}")
        for file_path in files:
            chunk = load_state_dict(file_path)
            overlap = set(merged).intersection(chunk)
            if overlap:
                sample = sorted(overlap)[0]
                raise ValueError(f"Duplicate tensor key {sample!r} found while loading {source}")
            merged.update(chunk)
        return merged

    if source.suffix == ".safetensors":
        if safetensors_load_file is None:
            raise RuntimeError("safetensors is required to load .safetensors files.")
        return dict(safetensors_load_file(str(source)))

    if source.suffix in {".pt", ".pth", ".bin"}:
        payload = torch_mod.load(source, map_location="cpu")
        return _unwrap_state_dict(payload)

    raise ValueError(f"Unsupported model file: {source}")


def _unwrap_state_dict(payload: Any) -> dict[str, Any]:
    if isinstance(payload, dict):
        if payload and all(isinstance(key, str) for key in payload.keys()):
            if all(hasattr(value, "shape") for value in payload.values()):
                return dict(payload)
        for candidate_key in ("state_dict", "model", "weights"):
            candidate = payload.get(candidate_key)
            if isinstance(candidate, dict) and all(isinstance(key, str) for key in candidate.keys()):
                return dict(candidate)
    raise ValueError("Unable to locate a state_dict in the provided checkpoint.")


def choose_artifact_path(base_path: Path, prefer_safetensors: bool) -> Path:
    if prefer_safetensors and safetensors_available():
        return base_path.with_suffix(".safetensors")
    return base_path.with_suffix(".pt")


def save_tensor_payload(base_path: Path, tensors: dict[str, Any], prefer_safetensors: bool = True) -> Path:
    torch_mod = require_torch()
    base_path.parent.mkdir(parents=True, exist_ok=True)
    output_path = choose_artifact_path(base_path, prefer_safetensors=prefer_safetensors)
    normalized = {name: tensor.detach().cpu().contiguous() for name, tensor in tensors.items()}

    if output_path.suffix == ".safetensors":
        safetensors_save_file(normalized, str(output_path))
    else:
        torch_mod.save(normalized, output_path)

    return output_path


def write_json(path: str | Path, payload: dict[str, Any]) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    return destination


def tensor_num_bytes(tensor: Any) -> int:
    return int(tensor.numel() * tensor.element_size())


def summarize_state_dict(state_dict: dict[str, Any]) -> dict[str, int]:
    total_params = sum(int(tensor.numel()) for tensor in state_dict.values())
    total_bytes = sum(tensor_num_bytes(tensor) for tensor in state_dict.values())
    return {"tensor_count": len(state_dict), "total_parameters": total_params, "total_bytes": total_bytes}
