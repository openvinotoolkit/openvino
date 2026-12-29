# GPU dual-runtime dispatch (COMBINED build)

The GPU plugin can be built for a single compute runtime (OpenCL or Level Zero), selected
at compile time by `GPU_RT_TYPE`. It can also be built in a **COMBINED** mode that ships
**both** runtime libraries side by side under the single public device name `GPU` and picks
the right one **per physical device at runtime**.

Starting with OpenVINO 2027.0 **COMBINED** is the new default build. In order to build the plugin with single runtime `-DGPU_RT_TYPE=OCL|ZE|SYCL` option must be provided.

## How to build

```sh
cmake -DGPU_RT_TYPE=COMBINED -DBUILD_SHARED_LIBS=ON <other options> ..
cmake --build . --config Release
```

`COMBINED` requires `BUILD_SHARED_LIBS=ON` (it ships two plugin libraries via `plugins.xml`);
a static build fallbacks to `OCL` single runtime build or fails fast at configure time if `COMBINED` was specified explicitly. Building it produces two
libraries:

- `openvino_intel_gpu_plugin_ocl` — the OpenCL (OCL) build (listed first);
- `openvino_intel_gpu_plugin` — the Level Zero (ZE) build.

Both are shipped in the `gpu` package/component, and `plugins.xml` registers them under one
device name, in that order:

```xml
<plugin name="GPU">
    <location>libopenvino_intel_gpu_plugin_ocl.so</location>
    <location>libopenvino_intel_gpu_plugin.so</location>
</plugin>
```

The order matters for **numbering**: `GPU.0`, `GPU.1`, … are assigned in the order the
libraries enumerate devices, first library first. OCL is listed first so the numbering matches
a single-runtime OCL build for every device OpenCL can see, and a `COMBINED` install does not
renumber the GPUs your scripts already address. Devices only Level Zero enumerates are appended
after. Order does not affect *which* runtime is chosen — that is decided per device by score.
If scores tie, Core keeps its registry order and the first-listed library wins; the current
OCL/ZE score table cannot produce a tie.

Single-runtime builds (`-DGPU_RT_TYPE=OCL` / `ZE` / `SYCL`) are unaffected and keep the
single-`location` registration.

`ov_gpu_unit_tests` links one runtime stack directly, so in a `COMBINED` build it is built for
the runtime selected by `-DGPU_UNIT_TEST_RT_TYPE=ZE|OCL` (default `OCL`). The option is ignored
in single-runtime builds, where the unit tests follow `GPU_RT_TYPE`.

## How a runtime is chosen per device

`ov::Core` asks each library which devices it can serve and how well, via a lightweight
enumeration probe (no engine is constructed), then picks the best-scoring library per device:

- **Level Zero** is preferred on **Xe3 and newer** GPUs that support ZE↔OCL interop
  (`supports_leo`) — the better runtime there, without breaking OpenCL-interop applications.
- **OpenCL** serves everything else: pre-Xe3 Intel GPUs (better runtime there), Xe3+ GPUs
  whose driver lacks interop, and all non-Intel GPUs. Level Zero is never selected for a
  non-Intel GPU.

Different physical GPUs in one system can therefore resolve to different runtimes (e.g.
`GPU.0` → ZE, `GPU.1` → OCL); both plugin instances coexist in the process.

For a single available Intel OpenCL GPU with PCI and architecture information and no
subdevices, the probe can read device information without creating an OpenCL context.
Other configurations use the standard detector. The winning plugin still initializes
its devices normally when Core creates the plugin instance.

## Forcing a runtime for debugging

Set `OV_GPU_RUNTIME=OCL` or `OV_GPU_RUNTIME=ZE` to force a runtime for Intel GPUs, bypassing
the automatic selection. It is an environment variable rather than a config property because the
enumeration probe reads it before any plugin config exists, and it works in a regular build. An
unrecognized value is ignored, and it can never attach Level Zero to a non-Intel GPU.

An Intel GPU that the forced runtime cannot serve becomes **unavailable** while the variable is
set: it is dropped from `available_devices` and addressing it reports that no library can serve
it. Its `GPU.N` slot is still reserved, so the override never renumbers the other GPUs.

## Opt-in OpenCL shortcut for Windows CI

The [CI helper](../../../../.github/scripts/prepare_gpu_ocl_ci.py) checks the worker once,
before launching test processes. It enables direct OpenCL registration only on a Windows
worker with a single enabled, allowlisted Intel PCI adapter (currently UHD 770 `8086:4680`)
and exactly one available, non-partitionable GPU with the same vendor and device ID in OpenCL.
When OpenCL reports a graphics IP version, its major must be below `20` (pre-Xe2).

Call the helper using the test executable from a flat COMBINED build where the runtime DLLs
are beside the executable, and a new job-local staging directory. The helper prints the path
to pass to the existing test runner. Keep the original working directory, test data and
cache configuration. For example:

```powershell
$testExe = python .github/scripts/prepare_gpu_ocl_ci.py $originalTestExe $stagingDir
if ($LASTEXITCODE -ne 0) { throw 'Failed to prepare GPU tests' }
python gtest_parallel.py $testExe '--gtest_filter=*smoke*'
```

The staged copy registers only the OpenCL GPU plugin and leaves the source artifact untouched.
If the inventory is ambiguous, the layout already has a plugin registry, or `OV_GPU_RUNTIME`
is set, the helper returns the original executable. It also returns the original executable
on non-Windows workers. `OV_GPU_RUNTIME=OCL` is not a substitute: it changes scores but still
probes both candidates.

For a CI rollout, compare the baseline and staged test runs on the same worker using the
same test filters, cache state and parallelism. Check that device IDs and test outcomes agree.
Keep normal COMBINED coverage for Xe2+, mixed-device and explicit Level Zero runs.

## On-disk cache

The compile-time runtime tag (`OCL`/`ZE`/`SYCL`) is part of the key of every on-disk GPU
cache (model blob, kernel `.cl_cache`, oneDNN `.onednn.cl_cache`), so OpenCL and Level Zero
never share a cache file and a binary compiled by one runtime is never loaded by the other.
Both runtimes' caches persist in `cache_dir` and are independently reusable.
