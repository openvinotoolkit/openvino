# Vulkan runtime for the OpenVINO GPU plugin

Select the Vulkan runtime with `-DENABLE_INTEL_GPU=ON -DGPU_RT_TYPE=VULKAN`.
The build requires Vulkan 1.3 headers and a loader. The target needs a Vulkan
driver that exposes a Vulkan 1.3 integrated or discrete GPU with a
compute-capable queue and `synchronization2`.

The GPU plugin can enumerate devices and create a default remote context.
Use that context to allocate a remote tensor and copy data between host and
device tensors. This runtime supports linear buffers and synchronous
transfers for fixed-size element types.

Staging buffer reuse and cached readback are planned for repeated transfers.
[Transfer performance tasks in issue #40219](https://github.com/openvinotoolkit/openvino/issues/40219#issuecomment-7175397988)

The `GPU_MEMORY_STATISTICS` property reports live Vulkan buffer bytes under
`vk_buffer`.

Model compilation, model import, and external GPU handle interop are
unavailable in this runtime.

The Vulkan foundation builds the common plugin entry point and remote tensor
code. The Vulkan variant of model operations lives under `src/plugin/vulkan/`.
The runtime reports that it does not support external GPU handle interop.

The execution follow-up will build the common graph and kernel selector with
the Vulkan implementation and SPIR-V generation. The compilation plan uses
compatible OpenCL C kernel sources as inputs to CLSPV. The Vulkan build will
select its own graph implementation sources and link the Vulkan loader.

## macOS runtime dependencies

Vulkan Loader and MoltenVK are runtime dependencies on macOS. Provide both
through the application's package dependencies or include them in the app
bundle. Configure the application to resolve `libvulkan.1.dylib`. For a
self-contained bundle, ship MoltenVK with its driver manifest and use
paths relative to the bundle.
[Vulkan SDK deployment on macOS](https://vulkan.lunarg.com/doc/view/latest/mac/getting_started.html)

For development from a shell, set `VULKAN_SDK` to the private SDK's `macOS`
directory. Set these variables before launching OpenVINO from that shell.

```sh
export DYLD_LIBRARY_PATH="$VULKAN_SDK/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
export VK_DRIVER_FILES="$VULKAN_SDK/share/vulkan/icd.d/MoltenVK_icd.json"
```
