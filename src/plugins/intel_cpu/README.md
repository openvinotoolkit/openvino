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

* Once the graph is created and its constant nodes have run, evict the ranges of each weights mapping that the graph
  no longer reads. Examples include weights that a fusion replaced with a new constant, constants read only by
  constant nodes, and constants the graph copied.
* After a node is prepared, evict the constant if the node reads only its packed copy for all
  subsequent input shapes. Shared or overlapping inputs are skipped.
  Current support includes repacked weights for static `FullyConnected`, `Convolution`, and `Deconvolution`
  nodes, and for dynamic `FullyConnected` nodes in LLMs at first inference. Weights packed by `LLMMLP` and
  `QKVProjection` are eligible at compile time even with dynamic activations, as are constant inputs repacked by a
  Snippets `Subgraph`. Other nodes can opt in by implementing
  `Node::isInputReleased` when they can guarantee they will not read the original input again.

## See also

 * [OpenVINO™ README](../../../README.md)
 * [OpenVINO Core Components](../../README.md)
 * [OpenVINO Plugins](../README.md)
 * [Developer documentation](../../../docs/dev/index.md)
