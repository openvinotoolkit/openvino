# Constant Eviction

The CPU plugin can advise the OS to drop resident pages of memory-mapped model weights. The original weights
remain mapped, and the hint does not discard packed copies.

## Enable constant eviction

For single-model, single-stream workloads, set `OV_CPU_ENABLE_CONSTANT_EVICTION=1` and compile the model with
`ov::streams::num(1)`. This internal switch is off by default and applies to file-mapped weights.

## When pages are evicted

* **Unread sweep.** Once the graph is created and its constant nodes have run, the plugin can evict ranges of
  each weights mapping that the graph no longer reads. Examples include weights replaced by a fusion, constants
  read only by constant nodes, and constants copied by the graph. The plugin registers mappings before CPU
  transformations so it can also sweep a mapping whose constants were all replaced. The sweep is disabled
  for nested CPU graphs. A Snippets `Subgraph` does not create a nested CPU graph.
* **After repacking.** Once an eligible node has prepared its own packed copy, the plugin can evict the pages
  of the original constant. It skips shared or overlapping constants. With nested CPU graphs, only top-level
  constants that do not share pages with constants in a nested graph are eligible.

## Operators that support eviction after repacking

| Operator | When its weights are eligible |
| --- | --- |
| Static `FullyConnected`, `Convolution`, and `Deconvolution` | After repacking during graph compilation. |
| Dynamic `FullyConnected` in LLMs | After weight preparation, provided the model's allowed input shapes exclude Conv1x1. If an empty input causes preparation to be skipped, the candidate is kept for a later inference. |
| `LLMMLP`, `QKVProjection`, and Snippets `Subgraph` | When the constant inputs are repacked during graph compilation, even with dynamic activations. |
| `GatherMatMul` and `GroupedMatMul` | When their x86-64 oneDNN executors create an independent packed copy during graph compilation. |

## See also

* [OpenVINO Intel CPU Plugin](../README.md)