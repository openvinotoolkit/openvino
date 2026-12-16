# OpenVINO Intel GPU Plugin

GPU plugin in [OpenVINO toolkit](https://github.com/openvinotoolkit/openvino) supports inference on Intel® GPUs starting from Gen8 architecture.

## Key Contacts

For assistance regarding GPU, contact a member of openvino-ie-gpu-maintainers group.

## Components

GPU Plugin contains the following components:

* [docs](./docs/) - developer documentation pages for the component.
* [include](./include/) - public API.
* [src](./src/) - sources of the component.
* [tests](./tests/) - tests for OpenVINO Plugin component.
* [thirdparty](./thirdparty/) - third-party modules.

## Tutorials

* [Simplified workflow](./docs/simplified_workflow.md)
  * [Graph Optimization Passes](./docs/graph_optimization_passes.md)
  * [Execution of Inference](./docs/execution_of_inference.md)
* [Source code structure](./docs/source_code_structure.md)
  * [Basic data structures of gpu graph and overall flow](./docs/basic_data_structures.md)
  * [Memory allocation in GPU plugin](./docs/memory_allocation_gpu_plugin.md)
* [Memory formats](./docs/gpu_memory_formats.md)
* [Kernels and kernel selectors](./docs/gpu_kernels.md)
  * [Intel Xe OpenCL kernel guide: development, optimization and debugging](./docs/ocl_perf_guide/README.md)
* [Kernel synchronization](./docs/gpu_kernel_synchronization.md)
* [GPU plugin operations enabling flow](./docs/gpu_plugin_ops_enabling.md)
* [GPU plugin unit test](./docs/gpu_plugin_unit_test.md)
* [Run benchmark from device_mem](./docs/use_device_mem.md)
* [GPU dual-runtime dispatch (COMBINED build)](./docs/gpu_dual_runtime_dispatch.md)

## Documentation on dynamic-shape
This contents explain the internal implementation of dynamic shape support in the GPU Plugin. For general usage of dynamic shape and limitations of the GPU plugin, please refer to this link: [GPU Device — OpenVINO™ documentation - Version(2026)](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/gpu-device.html#dynamic-shapes).

* [Overall flow for dynamic shape execution](./docs/dynamic_shape/overall_flow.md)
* Implementation details
  * [Preprocessing: Shape inference / update weight / realloc memory](./docs/dynamic_shape/preprocessing.md)
  * [dynamic impl of kernels](./docs/dynamic_shape/dynamic_impl.md)
  * [in-memory kernel cache](./docs/dynamic_shape/in_memory_cache.md)
  * [async kernel compilation](./docs/dynamic_shape/async_compilation.md)
  <!-- * weight compression (TBD)) -->
* Optimization features
  * [Memory preallocation](./docs/dynamic_shape/memory_preallocation.md)
  * [Runtime operation skip](./docs/dynamic_shape/runtime_skip.md)
  * [KV cache optimization](./docs/dynamic_shape/kv_cache.md)
<!--  * Fake alignment of shape (TBD)
  * Shape-of subgraph on CPU (TBD)
  * Runtime buffer fusing (TBD)
  * Runtime reorder skip (TBD)
  * KV cache (TBD)
* Performance analysis and debugging features (TBD)
* Model caching for dynamic shape (TBD)
-->

## Additional Documentation
* [How to build with DPC++ support](./docs/gpu_plugin_with_sycl.md)
* [GPU plugin Level Zero support](./docs/gpu_plugin_with_level_zero.md)
* [GPU plugin Vulkan support](./docs/gpu_plugin_with_vulkan.md)
* [Experimental MLIR execution path in GPU plugin](./docs/mlir/overall_flow.md)

## Troubleshooting / Debugging
* [Debug utils](./docs/gpu_debug_utils.md)
* [Debugging guide](./docs/debugging_guide.md)
* [OpenCL Runtime issues troubleshooting](./docs/gpu_plugin_driver_troubleshooting.md)

## Blog posting
* [INT4 KV Cache Compression for LLM Inference on Intel GPU: New in OpenVINO 2026.2](./docs/blog/int4_kv_cache_support_in_2026_2.md)
* [Activations Scale Factor from Model rt_info: Behavior Change in OpenVINO 2026.5](./docs/blog/activations_scale_factor_rt_info_in_2026_5.md)

## Attached licenses

GPU plugin uses 3<sup>rd</sup>-party components licensed under following licenses:
- *googletest* under [Google License](https://github.com/google/googletest/blob/master/LICENSE)
- *OpenCL™ ICD and C++ Wrapper under [Khronos™ License](https://github.com/KhronosGroup/OpenCL-CLHPP/blob/master/LICENSE.txt)
- *RapidJSON* under [Tencent License](https://github.com/Tencent/rapidjson/blob/master/license.txt)

## Support

To report issues and make suggestions, see [GitHub issues](https://github.com/openvinotoolkit/openvino/issues).

## How to Contribute

Community contributions to GPU plugin are highly welcome. If you have a suggestion on how to improve the library:

- Share your proposal via
 [GitHub issues](https://github.com/openvinotoolkit/openvino/issues)
- Ensure you can build the product and run all the tests with your patch
- In case of a larger feature, create a test
- Submit a [pull request](https://github.com/openvinotoolkit/openvino/pulls)

We will review your contribution and, if any additional fixes or modifications
are necessary, we may provide feedback to guide you. Once your pull request 
has been approved, it will be merged into our GitHub repository.

## System Requirements

GPU plugin supports Intel® HD Graphics, Intel® Iris® Graphics and Intel® Arc™ Graphics and is optimized for Gen9-Gen12LP, Gen12HP architectures

GPU plugin currently uses OpenCL™ with multiple Intel OpenCL™ extensions and requires Intel® Graphics Driver to run.

GPU plugin requires CPU with Intel® SSE/Intel® AVX support.

---

The software dependencies are:
- [CMake](https://cmake.org/download/) 3.5 or later
- C++ compiler with C++11 standard support compatible with:
    * GNU Compiler Collection 4.8 or later
    * clang 3.5 or later
    * [Intel® C++ Compiler](https://software.intel.com/en-us/intel-parallel-studio-xe) 17.0 or later
    * Visual C++ 2015 (MSVC++ 19.0) or later
- [python™](https://www.python.org/downloads/) 3.8 or later.

## Trademark Information

Intel, the Intel logo, Intel Atom, Intel Core, Intel Xeon Phi, Iris, OpenVINO,
the OpenVINO logo, Pentium, VTune, and Xeon are trademarks
of Intel Corporation or its subsidiaries.

\* Other names and brands may be claimed as the property of others.

Microsoft, Windows, and the Windows logo are trademarks, or registered
trademarks of Microsoft Corporation in the United States and/or other
countries.

OpenCL and the OpenCL logo are trademarks of Apple Inc. used by permission
by Khronos.

Copyright © 2023, Intel Corporation

## See also

 * [OpenVINO™ README](../../../README.md)
 * [OpenVINO Core Components](../../README.md)
 * [OpenVINO Plugins](../README.md)
 * [Developer documentation](../../../docs/dev/index.md)
