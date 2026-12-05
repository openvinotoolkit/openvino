---
name: ov-model-conversion
description: >
  Convert models from PyTorch, TensorFlow, ONNX, TensorFlow Lite, PaddlePaddle,
  Keras, or JAX/Flax into OpenVINO IR (.xml/.bin), or load framework formats for
  inference. Use when the user asks to convert a model, export IR, run ovc /
  openvino.convert_model / openvino.save_model, set conversion parameters or
  input shapes, or choose between direct framework loading and explicit IR.
  Do NOT use for GenAI/LLM export via Optimum Intel (use ov-genai), plugin
  device selection (use ov-runtime-plugins), or GGUF frontend work (use ov-gguf).
---

# Convert models to OpenVINO IR

Guide conversion from supported frameworks into OpenVINO Intermediate
Representation (IR) and related load paths. Prefer repository docs over memory.

## Read first

- User-facing workflow:
  [model-preparation.rst](../../../docs/articles_en/openvino-workflow/model-preparation.rst)
- IR conversion overview:
  [convert-model-to-ir.rst](../../../docs/articles_en/openvino-workflow/model-preparation/convert-model-to-ir.rst)
- Parameters and shapes:
  [conversion-parameters.rst](../../../docs/articles_en/openvino-workflow/model-preparation/conversion-parameters.rst),
  [setting-input-shapes.rst](../../../docs/articles_en/openvino-workflow/model-preparation/setting-input-shapes.rst)
- Per-framework guides under
  `docs/articles_en/openvino-workflow/model-preparation/convert-model-*.rst`
- Public docs:
  [Model preparation](https://docs.openvino.ai/2026/openvino-workflow/model-preparation.html)

## Model representations

OpenVINO treats a model as one of:

1. **On disk** — IR (`.xml` + `.bin`), ONNX, TF/TFLite, Paddle, etc.
1. **Loaded** — `ov.Model` in memory (not device-bound; reshape, preprocess,
   optimize).
1. **Compiled** — `ov.CompiledModel` on one or more devices (ready to infer).

Explicit IR conversion is the recommended production path: lower first-inference
latency, easier optimization, and a stable deployable artifact.

## Python: `convert_model` and `save_model`

```python
import openvino as ov

# Framework object or path, depending on frontend
ov_model = ov.convert_model(source_model)  # add example_input when required
ov.save_model(ov_model, "model.xml")       # writes model.xml + model.bin

compiled = ov.compile_model(ov_model, "AUTO")
```

Notes grounded in the docs:

- **PyTorch / JAX**: Python `convert_model` only (not `ovc` alone for live
  modules).
- Provide `example_input` (tensor or dict) when the framework graph needs a
  trace.
- After conversion you may optimize with NNCF, then `save_model`, then compile.
- TensorFlow, ONNX, TFLite, and Paddle can also be read/compiled directly;
  conversion still happens internally with fewer tuning knobs.

## CLI: `ovc`

```sh
ovc path/to/model.onnx
ovc path_to_saved_model_dir
ovc your_model_file.pb
```

Use `ovc` for file-based models. See the matching `convert-model-*.rst` page for
framework-specific paths (SavedModel, checkpoints, MetaGraph, external ONNX
data).

## Decision guide

| Goal | Prefer |
| --- | --- |
| Production deploy | `convert_model`/`ovc` → `save_model` → IR |
| Quick ONNX/TF/Paddle/TFLite try | `read_model` / `compile_model` on source |
| PyTorch `nn.Module` | `ov.convert_model(..., example_input=...)` |
| HF LLM / diffusion for GenAI | `ov-genai` (Optimum Intel / OV Hub) |

## Related skills

- `ov-runtime-plugins` — compile and run on CPU/GPU/NPU/AUTO
- `ov-genai` — generative pipelines and LLM preparation
- `ov-gguf` — GGUF frontend and llama.cpp OpenVINO backend
- `ov-update-pytorch-version` — PyTorch test stack bumps (not day-to-day
  conversion)
