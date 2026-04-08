from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import ComponentSpec, PipelineConfig
from .graph import analyze_state_dict
from .io import load_state_dict, summarize_state_dict, write_json
from .lora import merge_lora_weights
from .optimization import build_runtime_config, build_scheduler_config, detect_available_backends
from .packaging import package_quantized_component
from .pruning import prune_state_dict
from .quantization import quantize_state_dict


@dataclass(slots=True)
class ComponentRunResult:
    component: ComponentSpec
    source_summary: dict[str, int]
    lora_merges: list[dict[str, Any]]
    graph_analysis: dict[str, Any]
    pruning: dict[str, Any]
    quantization: dict[str, Any]
    artifact: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.component.name,
            "kind": self.component.kind,
            "source_path": self.component.path,
            "lora_paths": self.component.lora_paths,
            "source_summary": self.source_summary,
            "lora_merges": self.lora_merges,
            "graph_analysis": self.graph_analysis,
            "pruning": self.pruning,
            "quantization": self.quantization,
            "artifact": self.artifact,
        }


class CompressionPipeline:
    def __init__(self, config: PipelineConfig):
        self.config = config

    @classmethod
    def from_json_file(cls, path: str | Path) -> "CompressionPipeline":
        return cls(PipelineConfig.from_json_file(path))

    def plan(self) -> dict[str, Any]:
        component_plan = []
        for component in self.config.components:
            if not component.enabled:
                continue
            effective_quant = self.config.effective_quantization(component)
            component_plan.append(
                {
                    "name": component.name,
                    "kind": component.kind,
                    "path": component.path,
                    "lora_paths": component.lora_paths,
                    "output_stem": component.resolved_output_stem(effective_quant.default_precision),
                    "quantization": {
                        "default_precision": effective_quant.default_precision,
                        "attention_precision": effective_quant.attention_precision,
                        "output_precision": effective_quant.output_precision,
                        "sensitive_precision": effective_quant.sensitive_precision,
                    },
                }
            )

        return {
            "format": "ltx-forge.plan.v1",
            "components": component_plan,
            "pruning": {
                "threshold": self.config.pruning.threshold,
                "percentile": self.config.pruning.percentile,
                "min_ndim": self.config.pruning.min_ndim,
            },
            "scheduler": build_scheduler_config(self.config.diffusion),
            "runtime": build_runtime_config(self.config.runtime),
            "available_backends": detect_available_backends(),
            "notes": self.config.notes,
        }

    def run(self, dry_run: bool = False) -> dict[str, Any]:
        if dry_run:
            return {
                "dry_run": True,
                "created_at": _utc_now(),
                "plan": self.plan(),
            }

        output_dir = Path(self.config.packaging.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        component_results: list[ComponentRunResult] = []
        for component in self.config.components:
            if not component.enabled:
                continue
            component_results.append(self._run_component(component))

        scheduler_config = build_scheduler_config(self.config.diffusion)
        runtime_config = build_runtime_config(self.config.runtime)
        scheduler_path = write_json(output_dir / self.config.packaging.scheduler_name, scheduler_config)
        runtime_path = write_json(output_dir / self.config.packaging.runtime_name, runtime_config)

        manifest = {
            "format": "ltx-forge.bundle.v1",
            "created_at": _utc_now(),
            "output_dir": str(output_dir),
            "plan": self.plan(),
            "components": [result.to_dict() for result in component_results],
            "scheduler_config_path": str(scheduler_path),
            "runtime_config_path": str(runtime_path),
        }

        manifest_path = write_json(output_dir / self.config.packaging.manifest_name, manifest)
        manifest["manifest_path"] = str(manifest_path)
        return manifest

    def _run_component(self, component: ComponentSpec) -> ComponentRunResult:
        state_dict = load_state_dict(component.path)
        source_summary = summarize_state_dict(state_dict)
        lora_reports: list[dict[str, Any]] = []

        for lora_path in component.lora_paths:
            lora_state = load_state_dict(lora_path)
            state_dict, merge_summary = merge_lora_weights(state_dict, lora_state)
            lora_reports.append({"path": lora_path, **merge_summary.to_dict()})

        pruned_state_dict, pruning_summary = prune_state_dict(state_dict, self.config.pruning)
        graph_analysis = analyze_state_dict(pruned_state_dict)
        effective_quant = self.config.effective_quantization(component)
        quantization_summary = quantize_state_dict(pruned_state_dict, effective_quant)
        artifact = package_quantized_component(
            output_dir=self.config.packaging.output_dir,
            stem=component.resolved_output_stem(effective_quant.default_precision),
            quantization_summary=quantization_summary,
            prefer_safetensors=self.config.packaging.prefer_safetensors,
        )

        if self.config.packaging.save_analysis:
            analysis_dir = Path(self.config.packaging.output_dir) / "analysis"
            write_json(analysis_dir / f"{component.name}.json", graph_analysis.to_dict())

        return ComponentRunResult(
            component=component,
            source_summary=source_summary,
            lora_merges=lora_reports,
            graph_analysis=graph_analysis.to_dict(),
            pruning=pruning_summary.to_dict(),
            quantization=quantization_summary.to_dict(),
            artifact=artifact.to_dict(),
        )


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
