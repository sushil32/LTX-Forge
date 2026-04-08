from __future__ import annotations

from importlib.util import find_spec

from .config import DiffusionConfig, RuntimeOptimizationConfig


OPTIONAL_BACKENDS = {
    "auto_gptq": "auto_gptq",
    "bitsandbytes": "bitsandbytes",
    "flash_attention": "flash_attn",
    "xformers": "xformers",
}


def detect_available_backends() -> dict[str, bool]:
    return {name: find_spec(module_name) is not None for name, module_name in OPTIONAL_BACKENDS.items()}


def build_runtime_config(config: RuntimeOptimizationConfig) -> dict[str, object]:
    backends = detect_available_backends()
    return {
        "attention": {
            "enable_flash_attention": bool(config.enable_flash_attention and backends["flash_attention"]),
            "enable_xformers": bool(config.enable_xformers and backends["xformers"]),
            "enable_kv_cache": config.enable_kv_cache,
        },
        "execution": {
            "enable_torch_compile": config.enable_torch_compile,
        },
        "available_backends": backends,
    }


def build_scheduler_config(config: DiffusionConfig) -> dict[str, object]:
    return {
        "source_scheduler": config.source_scheduler,
        "target_scheduler": config.target_scheduler,
        "source_steps": config.source_steps,
        "target_steps": config.target_steps,
        "step_reduction_factor": round(config.source_steps / config.target_steps, 4),
    }
