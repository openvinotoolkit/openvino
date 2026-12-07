# Weight streaming

Weight streaming runs models whose constants do not fit in device memory. The weights of decoder layer modules
(`layers.<N>`, `h.<N>`, `blocks.<N>`, `blk.<N>`) are kept outside the device and copied or read into a small set of shared
slots right before the layer executes. The feature is experimental and available for the OpenCL runtime.

Implementation: `src/graph/weight_streaming.cpp`, `src/graph/include/weight_streaming.hpp`, planning in
`src/plugin/weight_streaming_plan.cpp`. Unit tests: `tests/unit/module_tests/weight_streaming_test.cpp`.

## Properties

All names are in `internal_properties.hpp`.

| Property | Meaning |
|---|---|
| `GPU_WEIGHTS_STREAMING_BUDGET` | Device bytes for model constants, including the slots. 0 disables streaming. |
| `GPU_WEIGHTS_STREAMING_BUDGET_PERCENT` | Percentage of the streamable weights kept on the device. Exclusive with the byte budget. |
| `GPU_WEIGHTS_STREAMING_SSD_DIR` | Directory for the temporary weights file. Enables the SSD source. Windows only. |
| `GPU_WEIGHTS_STREAMING_HOST_BUDGET` | Discrete GPU with an SSD directory: bytes that stay in pinned host memory. |
| `GPU_WEIGHTS_STREAMING_STREAMABLE_BYTES`, `_MIN_BUDGET` | Read-only, available on the compiled model. |

The environment variables `OV_GPU_<NAME>` work for the same options; `GPU_WEIGHTS_STREAMING_SSD_DIRECT` and
`GPU_WEIGHTS_STREAMING_VERBOSE` can only be set that way.

## Weight sources

- Pinned host memory (no SSD directory): each unit is copied to a device slot (discrete GPU).
- SSD file: units are written once at compile time to a temporary, unbuffered file (`FILE_FLAG_DELETE_ON_CLOSE`).
  A reader thread reads the next units while the current one computes.
  - Integrated GPU, or `SSD_DIRECT`: three `usm_host` slots, read in place by the kernels.
  - Discrete GPU: reads go to a pinned staging buffer, then a blocking copy fills one of two device slots.
- Discrete GPU with a host budget: some units, spread evenly, stay in pinned host memory and skip the file reads.

Time per token is the bytes streamed per token divided by the SSD bandwidth (about 7 GB/s on a PCIe 4.0 NVMe on an
integrated GPU, about 5 GB/s through the staging copy on a discrete GPU).

## Model cache

With `ov::cache_dir` the blob is exported with the streamed constants aligned to 4 KiB (`data::file_alignment`). On import
the plugin gets the blob file path and offset from the memory-mapped tensor (`ov::get_tensor_file_region`), creates
`blob_file_memory` constants that point into the blob, and reads units straight from the blob file. No temporary file is
written. A blob imported from a memory stream, an encrypted blob, or an unaligned constant falls back to the temporary file.

The streaming options (`ssd_dir`, `host_budget`, `ssd_direct`) are not part of the blob; the import uses the options of the
import call, and the plan is recomputed for the requested budget.

Compiling from an `ov::Model` makes the core hash all weights to build the cache key, which reads the whole model file through
the memory mapping and keeps those pages in the working set while the model object is alive. Compile from the model path
(`compile_model(path, ...)`), or release the model after compiling, to keep memory low when a cached blob is used.

## Errors

`compile_model` throws when the SSD directory does not exist, when it has less free space than the streamed weights need,
or when a write fails (the message names the Windows error, and mentions a full disk). A read error during inference is
reported by the infer call that waits for the unit. The temporary file is removed when the compiled model is destroyed.

## Validation

```
ov_gpu_unit_tests --gtest_filter=weight_streaming*
```

A real model is compared bit-exactly with and without streaming by setting `OV_GPU_WS_TEST_MODEL` (IR xml),
`OV_GPU_WS_TEST_BUDGET` (bytes or `N%`), and optionally `OV_GPU_WEIGHTS_STREAMING_SSD_DIR` and `OV_GPU_WS_TEST_CACHE_DIR`
(compiles a second time from the cache) and running `--gtest_filter=*real_language_model*`.
