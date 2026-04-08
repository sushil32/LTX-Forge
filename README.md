# LTX-Forge

LTX-Forge turns the design notes in this repository into a runnable offline compression toolkit for LTX-style model pipelines.

It implements the workflow described in `LTX_Forge_complete_plan.md`:

1. Load model weights into PyTorch
2. Merge LoRA adapters into base weights
3. Analyze the model graph from tensor names
4. Prune low-magnitude weights
5. Quantize with mixed precision
6. Emit runtime and scheduler configs
7. Package compressed artifacts and manifests

## What This Version Does

- Compresses model state dicts from `.safetensors`, `.pt`, `.pth`, or `.bin`
- Merges common LoRA formats into base weights
- Classifies tensors into attention / MLP / norm / embedding / output roles
- Applies light magnitude pruning
- Quantizes to `INT4`, `INT8`, `FP16`, or `FP32`
- Packs INT4 tensors into `uint8` storage with sidecar metadata
- Exports per-component artifacts plus runtime and scheduler configs
- Records an end-to-end manifest so the output bundle is inspectable

## Current Scope

This is an offline compressor and packager, not a full inference runtime. The output artifacts include everything needed to reconstruct tensors, but a downstream loader still needs to dequantize or implement quantized execution.

Optional backends such as `bitsandbytes`, `AutoGPTQ`, `FlashAttention`, and `xFormers` are detected and surfaced in the generated runtime config, but this repository does not embed those runtimes directly into a serving stack.

## Layout

```text
src/ltx_forge/
  cli.py
  config.py
  graph.py
  io.py
  lora.py
  optimization.py
  packaging.py
  pipeline.py
  pruning.py
  quantization.py
tests/
examples/
```

## Usage

Install in editable mode:

```bash
python3 -m pip install -e .
```

Inspect the execution plan:

```bash
python3 -m ltx_forge plan --config examples/ltx_forge_config.json
```

Run the compressor:

```bash
python3 -m ltx_forge compress --config examples/ltx_forge_config.json
```

Dry run without loading model files:

```bash
python3 -m ltx_forge compress --config examples/ltx_forge_config.json --dry-run
```

## Example Output

```text
artifacts/ltx_compressed/
  ltx_core_int4.safetensors
  ltx_core_int4.metadata.json
  text_encoder_int4.safetensors
  text_encoder_int4.metadata.json
  vae_int8.safetensors
  vae_int8.metadata.json
  upscaler_int8.safetensors
  upscaler_int8.metadata.json
  analysis/
    ltx-core.json
    text-encoder.json
  runtime_config.json
  scheduler_config.json
  manifest.json
```

If `safetensors` is unavailable at runtime, LTX-Forge falls back to `.pt` artifacts and records the chosen format in the manifest.

## Configuration

The example config in [examples/ltx_forge_config.json](/Users/sushil/Documents/LTX-Forge/examples/ltx_forge_config.json) is the easiest starting point. Each component can override the default quantization profile and specify one or more LoRA files to merge before pruning and quantization.

## Validation

Run the lightweight unit suite:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests
```
