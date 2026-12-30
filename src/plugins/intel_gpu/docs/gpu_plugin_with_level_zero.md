# GPU plugin Level Zero support

OpenVINO GPU plugin can be compiled with **experimental** Level Zero support. When enabled, plugin will use Level Zero as GPU compute API instead of OpenCL.
Level Zero is the better-performing runtime on Xe3 and newer Intel GPU architectures, which is where the COMBINED build selects it. It also runs on Xe2 GPUs; on pre-Xe2 GPUs, it is not supported.

For an example of integrating OpenVINO into a Level Zero application, see the [Hello Remote Tensor C++ sample](../../../../samples/cpp/hello_remote_tensor/README.md).

## How to build with Level Zero support

1. Configure cmake with the following additional option:
    - `-DGPU_RT_TYPE=ZE`
2. Build OpenVINO
    - `cmake --build . --config Release`

## How to check what runtime is used
### With [DEBUG_CAPS cmake option](gpu_debug_utils.md)
0. Prerequisite: Build OpenVINO with [DEBUG_CAPS cmake option](gpu_debug_utils.md)
1. Set `OV_VERBOSE=1` environment variable.
2. Run workload
3. Find what variant of stream is reported in the logs (`ze_stream` or `ocl_stream`)
    - Example output for Level Zero runtime: `ze_stream: [GPU] Created Level Zero stream`
### Without DEBUG_CAPS
* Check which libraries are loaded at runtime.
  * On Linux, use `strace` to confirm that Level Zero libraries are loaded.
  * On Windows, use `Process Explorer` to confirm that Level Zero libraries are loaded.
  * If you see Level Zero libraries such as `ze_loader.dll` and `ze_intel_gpu64.dll`, Level Zero is in use.
* Use [clintercept](https://github.com/intel/opencl-intercept-layer/tree/main) to check whether any OpenCL calls are made.
  * If no OpenCL calls appear, Level Zero is in use.

## Requirements

* Minimum GPU driver version for Level Zero runtime:
  * Windows: Intel Graphics Driver 32.0.101.9261 or newer.
  * Linux: Intel compute-runtime [26.44.40734.11](https://github.com/intel/compute-runtime/releases/tag/26.44.40734.11) or newer.
* Older drivers are affected by an issue with counter-based events on Xe3/Xe3p, which are enabled by default.

## Limitations

* This is an experimental, single-runtime build: the resulting plugin binary talks to the GPU over Level Zero only and cannot fall back to OpenCL.
* To ship both OpenCL and Level Zero runtimes side by side, with automatic per-device selection, see [GPU dual-runtime dispatch (COMBINED build)](gpu_dual_runtime_dispatch.md) instead.
* For OpenCL-based remote context/tensor interop while running on the Level Zero runtime, see [Level Zero - OpenCL interoperability](blog/ze_ocl_interop_2026_3.md).
