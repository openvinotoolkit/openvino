---
name: ov-runtime-plugins
description: >
  Choose and configure OpenVINO Runtime hardware plugins (CPU, GPU, NPU) and
  automated modes (AUTO, HETERO, automatic batching). Use when the user asks
  which device to run on, how to compile_model for CPU/GPU/NPU, query device
  properties, set performance hints or threading, debug GPU/NPU setup, or
  explain plugin source layout under src/plugins. Do NOT use for model
  conversion/IR export (ov-model-conversion), GenAI pipelines (ov-genai), or
  deep CPU/GPU inference failure debugging dumps (ov-debug).
---

# Runtime and hardware plugins

Help select devices and configure OpenVINO Runtime plugins for inference.

## Read first

- Devices and modes:
  [inference-devices-and-modes.rst](../../../docs/articles_en/openvino-workflow/running-inference/inference-devices-and-modes.rst)
- Per-device guides:
  [cpu-device.rst](../../../docs/articles_en/openvino-workflow/running-inference/inference-devices-and-modes/cpu-device.rst),
  [gpu-device.rst](../../../docs/articles_en/openvino-workflow/running-inference/inference-devices-and-modes/gpu-device.rst),
  [npu-device.rst](../../../docs/articles_en/openvino-workflow/running-inference/inference-devices-and-modes/npu-device.rst)
- AUTO / HETERO / batching / properties under the same directory
- Supported devices:
  [supported-devices.rst](../../../docs/articles_en/documentation/compatibility-and-support/supported-devices.rst)
- Plugin sources: `src/plugins/intel_cpu`, `intel_gpu`, `intel_npu`, `auto`,
  `hetero`, `template`
- Public docs:
  [Inference devices and modes](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes.html)

## Device modes

**Single-device** — all inference on one plugin:

- `CPU` — Intel x86-64 and Arm CPUs (Arm Windows not supported for CPU
  inference)
- `GPU` / `GPU.0` / `GPU.X` — Intel integrated and discrete GPUs (OpenCL);
  tiles as `GPU.X.Y`
- `NPU` — Intel Core Ultra Neural Processing Unit (requires NPU driver)

**Automated modes:**

- `AUTO` — automatic device selection
- `HETERO` — split the graph across device types
- Automatic batching — groups requests for throughput

Enumerate devices with the Hello Query Device sample or:

```python
import openvino as ov

core = ov.Core()
print(core.available_devices)
for name in core.available_devices:
    print(name, core.get_property(name, "FULL_DEVICE_NAME"))
```

## Compile for a device

```python
import openvino as ov

core = ov.Core()
model = core.read_model("model.xml")
compiled = core.compile_model(model, "CPU")   # or "GPU", "NPU", "AUTO"
```

Common configuration themes (see the device RST for exact properties):

- **CPU** — performance hints, thread / stream scheduling, inference precision,
  caching
- **GPU** — driver/OpenCL setup, remote tensors, memory / throughput hints;
  configure per install docs
- **NPU** — install OS NPU driver; compiler may come from driver or package
  (`ov::intel_npu::compiler_type`)

## Contributor map

| Concern | Location |
| --- | --- |
| CPU plugin | `src/plugins/intel_cpu` (+ `docs/` under that tree) |
| GPU plugin | `src/plugins/intel_gpu` |
| NPU plugin | `src/plugins/intel_npu` |
| AUTO | `src/plugins/auto` |
| HETERO | `src/plugins/hetero` |
| Writing a plugin | `docs/.../openvino-plugin-library*` |

## Related skills

- `ov-model-conversion` — build IR before compile
- `ov-debug` — CPU/GPU inference accuracy, dumps, profiling
- `ov-genai` — GenAI pipelines that still pick a device string
  (`CPU`/`GPU`/`NPU`)
- `code-review` — plugin-focused review checklist under
  `code-review/references/plugins.md`
