# OpenVINO Intel CPU Plugin

## Key Contacts

For assistance regarding CPU, contact a member of openvino-ie-cpu-maintainers group.

## Components

CPU Plugin contains the following components:

* [docs](./docs/) - developer documentation pages for the component.
* [src](./src/) - sources of the core component.
* [tests](./tests/) - tests for OpenVINO Plugin components.
* [thirdparty](./thirdparty/) - third-party modules.
* [tools](./tools/) - tools and helpers for OpenVINO Plugin components.

## Tutorials

* [Debug capabilities](./docs/debug_capabilities/README.md)
* [Performance analysis using ITT counters](../../docs/performance_analysis_ITT_counters.md)
* [Intel Software Development Emulator (CPU emulation)](./docs/cpu_emulation.md)
* [Runtime parameters cache](./docs/runtime_parameters_cache.md)
* [Internal CPU Plugin Optimizations](./docs/internal_cpu_plugin_optimization.md)
* [FakeQuantize insights and optimizations](./docs/fake_quantize.md)
* [Selective build (Conditional Compilation)](./docs/selective_build.md)
* [CPU plugin transformations](./src/transformations/README.md)
* [Workaround for python stack size on AMX hosts](./docs/wa_amx_python_sigaltstack.md)

## Experimental constant eviction

For single-model, single-stream experiments, set `OV_CPU_ENABLE_CONSTANT_EVICTION=1` and compile with `ov::streams::num(1)`.
The internal switch is off by default. The CPU plugin can advise the OS to evict file-mapped weights
in two ways:

* Once the graph is created and its constant nodes have run, the pages of each weights mapping that the graph no
  longer reads: weights that a fusion replaced with a new constant, constants read only by constant nodes, and
  constants the graph copied. There is no size threshold. Ranges less than a page apart are merged, and the OS
  mapping rounds a range outwards to pages, so a page shared by two such constants is evicted too.
* Constants of at least one page after an actual oneDNN weight repack that is expected to happen only once:
  weights of a FullyConnected/Convolution/Deconvolution whose shapes are static, weights of a dynamic
  FullyConnected in an LLM, or constant MatMul weights a Snippets Subgraph repacks at compile time (x64). It skips
  shared or overlapping inputs and does not issue advice on a cache hit. Embedding tables read by Gather are never
  evicted.

## See also

 * [OpenVINO™ README](../../../README.md)
 * [OpenVINO Core Components](../../README.md)
 * [OpenVINO Plugins](../README.md)
 * [Developer documentation](../../../docs/dev/index.md)
