from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import json
from pathlib import Path
from typing import Any


SUPPORTED_PRECISIONS = {"fp32", "fp16", "int8", "int4"}


DEFAULT_ATTENTION_PATTERNS = [
    "attn",
    "attention",
    "to_q",
    "to_k",
    "to_v",
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
]

DEFAULT_OUTPUT_PATTERNS = [
    "final",
    "lm_head",
    "output",
    "to_rgb",
    "proj_out",
    "conv_out",
]

DEFAULT_SENSITIVE_PATTERNS = [
    "bias",
    "norm",
    "layernorm",
    "embedding",
    "embed",
]

COMPONENT_DEFAULT_PRECISIONS = {
    "core": {"default_precision": "int4", "attention_precision": "int8", "output_precision": "fp16"},
    "text_encoder": {"default_precision": "int4", "attention_precision": "int8", "output_precision": "fp16"},
    "vae": {"default_precision": "int8", "attention_precision": "int8", "output_precision": "fp16"},
    "upscaler": {"default_precision": "int8", "attention_precision": "int8", "output_precision": "fp16"},
}

COMPONENT_OUTPUT_STEMS = {
    "core": "ltx_core",
    "text_encoder": "text_encoder",
    "vae": "vae",
    "upscaler": "upscaler",
}


@dataclass(slots=True)
class ComponentSpec:
    name: str
    path: str | None = None
    kind: str = "core"
    enabled: bool = True
    lora_paths: list[str] = field(default_factory=list)
    output_stem: str | None = None
    default_precision: str | None = None
    attention_precision: str | None = None
    output_precision: str | None = None
    skip_patterns: list[str] = field(default_factory=list)

    def resolved_output_stem(self, default_precision: str) -> str:
        if self.output_stem:
            return self.output_stem
        stem = COMPONENT_OUTPUT_STEMS.get(self.kind, self.name.replace(" ", "_").lower())
        return f"{stem}_{default_precision}"


@dataclass(slots=True)
class QuantizationConfig:
    default_precision: str = "int4"
    attention_precision: str = "int8"
    output_precision: str = "fp16"
    sensitive_precision: str = "fp16"
    per_channel: bool = True
    channel_axis: int = 0
    attention_patterns: list[str] = field(default_factory=lambda: list(DEFAULT_ATTENTION_PATTERNS))
    output_patterns: list[str] = field(default_factory=lambda: list(DEFAULT_OUTPUT_PATTERNS))
    sensitive_patterns: list[str] = field(default_factory=lambda: list(DEFAULT_SENSITIVE_PATTERNS))
    skip_patterns: list[str] = field(default_factory=list)


@dataclass(slots=True)
class PruningConfig:
    threshold: float | None = None
    percentile: float | None = 0.01
    min_ndim: int = 2
    exclude_patterns: list[str] = field(default_factory=lambda: ["norm", "bias", "embedding", "embed"])


@dataclass(slots=True)
class DiffusionConfig:
    source_scheduler: str = "ddpm"
    target_scheduler: str = "dpm_solver++"
    source_steps: int = 50
    target_steps: int = 12


@dataclass(slots=True)
class RuntimeOptimizationConfig:
    enable_flash_attention: bool = True
    enable_xformers: bool = True
    enable_kv_cache: bool = True
    enable_torch_compile: bool = False


@dataclass(slots=True)
class PackagingConfig:
    output_dir: str = "./artifacts/ltx_compressed"
    prefer_safetensors: bool = True
    manifest_name: str = "manifest.json"
    scheduler_name: str = "scheduler_config.json"
    runtime_name: str = "runtime_config.json"
    save_analysis: bool = True


@dataclass(slots=True)
class PipelineConfig:
    components: list[ComponentSpec]
    quantization: QuantizationConfig = field(default_factory=QuantizationConfig)
    pruning: PruningConfig = field(default_factory=PruningConfig)
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)
    runtime: RuntimeOptimizationConfig = field(default_factory=RuntimeOptimizationConfig)
    packaging: PackagingConfig = field(default_factory=PackagingConfig)
    notes: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PipelineConfig":
        components = [ComponentSpec(**item) for item in data.get("components", [])]
        config = cls(
            components=components,
            quantization=QuantizationConfig(**data.get("quantization", {})),
            pruning=PruningConfig(**data.get("pruning", {})),
            diffusion=DiffusionConfig(**data.get("diffusion", {})),
            runtime=RuntimeOptimizationConfig(**data.get("runtime", {})),
            packaging=PackagingConfig(**data.get("packaging", {})),
            notes=list(data.get("notes", [])),
        )
        config.validate()
        return config

    @classmethod
    def from_json_file(cls, path: str | Path) -> "PipelineConfig":
        with Path(path).open("r", encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def validate(self) -> None:
        if not self.components:
            raise ValueError("Config must define at least one component.")

        seen_names: set[str] = set()
        for component in self.components:
            if component.name in seen_names:
                raise ValueError(f"Duplicate component name: {component.name}")
            seen_names.add(component.name)
            if component.enabled and not component.path:
                raise ValueError(f"Enabled component {component.name!r} is missing a path.")

        for precision in [
            self.quantization.default_precision,
            self.quantization.attention_precision,
            self.quantization.output_precision,
            self.quantization.sensitive_precision,
        ]:
            if precision not in SUPPORTED_PRECISIONS:
                raise ValueError(f"Unsupported precision: {precision}")

        if self.pruning.percentile is not None and not 0.0 <= self.pruning.percentile <= 1.0:
            raise ValueError("Pruning percentile must be between 0 and 1.")

        if self.diffusion.target_steps <= 0:
            raise ValueError("Diffusion target_steps must be positive.")

    def effective_quantization(self, component: ComponentSpec) -> QuantizationConfig:
        defaults = COMPONENT_DEFAULT_PRECISIONS.get(component.kind, {})
        resolved = replace(
            self.quantization,
            default_precision=component.default_precision or defaults.get("default_precision", self.quantization.default_precision),
            attention_precision=component.attention_precision
            or defaults.get("attention_precision", self.quantization.attention_precision),
            output_precision=component.output_precision or defaults.get("output_precision", self.quantization.output_precision),
            skip_patterns=list(self.quantization.skip_patterns) + list(component.skip_patterns),
        )

        for precision in [
            resolved.default_precision,
            resolved.attention_precision,
            resolved.output_precision,
            resolved.sensitive_precision,
        ]:
            if precision not in SUPPORTED_PRECISIONS:
                raise ValueError(f"Unsupported precision on component {component.name}: {precision}")
        return resolved
