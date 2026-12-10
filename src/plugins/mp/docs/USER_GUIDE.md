# Model Parallel plugin — User Guide

## What It Does

`MP` (Model Parallel) is an OpenVINO meta-device that runs a single transformer
model across two or more Intel discrete GPUs. The kind of parallelism is chosen
with `ov::mp::parallelism`; today it is **tensor parallelism**
(`ov::mp::Parallelism::TENSOR`), Megatron style:

- Q/K/V/gate/up MatMul weights are sharded column-wise across ranks —
  each rank computes a subset of attention heads / FFN channels (including
  **Gated Output Attention**, where `q_proj` packs queries and a per-head
  sigmoid output gate).
- O/down MatMul weights are sharded row-wise; the partial sums are
  reduced across ranks via in-graph AllReduce.
- Tiled 3-GEMM MoE layers use **Expert-Intermediate TP**: every rank keeps all
  experts and a replicated router, shards each expert's intermediate dimension
  (and any co-sharded shared expert) evenly across ranks, and sums routed and
  shared partial outputs with a single **Combined MoE AllReduce**.
- Linear-attention layers in hybrid models (`PagedGatedDeltaNet`,
  `PagedCausalConv1D`, `PagedSelectiveSSM`) run as **Replicated Layer**s on
  every rank with no extra collectives.
- The vocabulary projection is split along the vocabulary axis and the
  slices are gathered into rank 0, whose outputs the caller reads. A
  vocabulary the number of ranks does not divide stays whole on every rank.
- LayerNorm, RoPE, attention softmax, residual add, and embedding lookup
  are replicated on every rank.
- KV-cache shapes and head counts are adjusted so each rank only stores the
  KV heads its query heads use; hybrid models expose both sharded `KEY_VALUE`
  and replicated `LINEAR_ATTENTION_STATE` groups via a **Hybrid Cache**.

The cross-device sum is performed directly on device USM via a shared
Level Zero context — no host round-trip and no copy through CPU memory.

## Requirements

**Hardware and driver**

- Two or more Intel discrete GPUs, all served by the **same** Level Zero
  driver instance. The GPU plugin builds one Level Zero context spanning every
  rank device and refuses a group whose devices sit on different drivers.
- Cross-device USM peer copies and `zeContextCreateEx`.
- The Level Zero loader of the system (`libze_loader.so.1`): OpenVINO does not
  bundle one.
- `zeCommandListImmediateAppendCommandListsExp` is optional: with it the
  collectives ride the model's own queue, without it they fall back to
  private queues automatically.

**Build**

- intel_gpu built on the Level Zero runtime (`-DGPU_RT_TYPE=L0` or `COMBINED`).
  The MP plugin itself is built by default with any runtime; on the default
  OpenCL one compiling for `MP` fails with the GPU plugin's reason. See
  [DEVELOPER_GUIDE.md § Build](DEVELOPER_GUIDE.md#build).

**Model**

- A decoder whose full attention is `PagedAttentionExtension` or
  `ScaledDotProductAttention` (standard or **Gated Output Attention**), with
  dense MLP or tiled 3-GEMM MoE (with optional gated shared expert) projections
  being MatMuls over constant-derived weights. Fused projections (one
  `qkv_proj`, one `gate_up_proj`) and hybrid linear-attention layers
  (`PagedGatedDeltaNet`, `PagedCausalConv1D`, `PagedSelectiveSSM`) are supported.
- **Even-Split Invariant**: the number of ranks divides the KV heads and every
  dense/MoE MLP intermediate dimension in whole quantization groups (e.g. 8 KV
  heads: 2, 4 or 8 GPUs; `moe_intermediate_size=1024`, `group_size=128`: 2, 4
  or 8 GPUs). More ranks than KV heads are supported when the rank count is a
  multiple of the KV head count and divides the query head count (e.g. 2 KV
  heads and 32 query heads on 4 GPUs: two ranks share each KV head).

## Is It Worth It

For small models the per-call dispatch and the cost of the replicated
norms and softmax dominate, and tensor parallelism can be **slower** than a single GPU.
The larger the model, the better the collectives amortize; the ceiling is the
interconnect on the AllReduce critical path. Measure on your own model and
hardware rather than assuming a break-even point.

## Quick Start

### C++

```cpp
#include <openvino/openvino.hpp>
#include <openvino/runtime/mp/properties.hpp>

ov::Core core;
auto model = core.read_model("openvino_model.xml");

// One rank per listed device, in rank order. The kind of parallelism has no default.
auto compiled = core.compile_model(model, "MP:GPU.0,GPU.1", ov::mp::parallelism(ov::mp::Parallelism::TENSOR));

auto request = compiled.create_infer_request();
request.set_input_tensor(input_tensor);
request.infer();
auto output = request.get_output_tensor();
```

### Python

```python
import openvino as ov
import openvino.properties.mp as mp

core = ov.Core()
model = core.read_model("openvino_model.xml")

compiled = core.compile_model(model, "MP:GPU.0,GPU.1", {mp.parallelism: mp.Parallelism.TENSOR})

request = compiled.create_infer_request()
request.infer({0: input_data})
output = request.get_output_tensor().data
```

### OpenVINO GenAI

```python
import openvino_genai

pipe = openvino_genai.LLMPipeline(model_dir, "MP:GPU.0,GPU.1", MP_PARALLELISM="TENSOR")
print(pipe.generate("What is OpenVINO?", max_new_tokens=32))
```

For multimodal models (`VLMPipeline`), pass the same `MP:<devices>` string and
`MP_PARALLELISM="TENSOR"`: GenAI automatically routes the `InputsEmbedder`
sub-models (text embeddings and vision encoder/merger/positional models) to rank
0's device with `MP_*` properties stripped, and compiles the language model on
`MP:<devices>`.

The same goes for the benchmarking tools: `llm_bench ... -d MP:GPU.0,GPU.1 --ov-config '{"MP_PARALLELISM":"TENSOR"}'`.

## Configuration Properties

The rank devices are part of the device name, as for `HETERO`:
`"MP:GPU.0,GPU.1,GPU.2,GPU.3"` runs one rank per listed device, in rank order
(the list is `ov::device::priorities`). At least two devices of one device type
are required; `compile_model` throws otherwise. Whether the devices can run
the collectives is the device plugin's answer, asked before anything is
compiled (GPU: Level Zero devices of one driver with peer access between every
pair, each listed once). Only GPU devices can host ranks today.

What `compile_model` checks, in this order, before any rank model is compiled:

| Input | Result |
|---|---|
| a value a property does not take (`MP_PARALLELISM` `ROW_ONLY`, a negative `MP_COMMUNICATION_TIMEOUT_MS`) | `Invalid value: <value> for property: <key>` |
| `ov::num_streams` other than 1, also in `ov::device::properties` | `[MP] supports one stream per device (ov::num_streams = 1), got N.` |
| fewer than two entries (`MP`, `MP:`, `MP:GPU.0`, `MP.0`) | `[MP] requires at least 2 devices, got N ("<list>")` |
| an empty entry (`MP:GPU.0,,GPU.1`) | `[MP] the device list "<list>" has an empty entry` |
| two device types (`MP:GPU.0,CPU`), another virtual device (`MP:HETERO:GPU.0,GPU.1`) | `[MP] all rank devices must have one device type, got <list>` |
| no `MP_PARALLELISM` | `[MP] compile_model needs the kind of parallelism: set MP_PARALLELISM, ...` |
| `MP_PARALLELISM` `PIPELINE` or `DATA` | `[MP] MP_PARALLELISM PIPELINE is not supported yet; supported: TENSOR` |
| a device type without collectives (`MP:CPU,CPU`, `MP:AUTO,AUTO`) | `[MP] the CPU plugin does not support model-parallel collectives` |
| a device type nobody registered (`MP:NPU.0,NPU.1` without an NPU plugin) | the core's `Device with "NPU" name is not registered` |
| intel_gpu built on the OpenCL runtime (the default `GPU_RT_TYPE`) | the device plugin's reason: `communication backend L0_P2P needs the Level Zero runtime (GPU_RT_TYPE=ZE), this GPU plugin runs on OpenCL` |
| a device that does not exist (`MP:GPU.0,GPU.6`, `GPU.-1`, `GPU.x`) | the device plugin's reason: `device GPU.6 of the group does not exist` |
| one device twice, also by another name (`MP:GPU.0,GPU.0`, `MP:GPU,GPU.0`) | the device plugin's reason: `device GPU.0 appears in the group more than once` |
| a communication backend the devices do not have | the device plugin's reason: `Unknown communication backend "X"` |
| a model the plugin cannot split over N devices | `[MP][TP] ...`, see [Troubleshooting](#troubleshooting) |
| weights (and a fixed staging) that do not fit a device | see [Troubleshooting](#mp-the-model-does-not-fit-even-split-over-n-devices) |

Every reason of the device plugin comes with the communication backends that do
serve the devices, e.g. `; communication backends available for GPU.0,GPU.1: L0_P2P`
(`none` when no backend does).

Entries are trimmed of spaces; names are case-sensitive, like every OpenVINO
device name.

The properties are declared in `openvino/runtime/mp/properties.hpp` (`ov::mp`), in
Python in `openvino.properties.mp`.

| Property                       | Type          | Default | Description |
|--------------------------------|---------------|---------|-------------|
| `MP_PARALLELISM` (`ov::mp::parallelism`) | `ov::mp::Parallelism` | none, required | The kind of parallelism: `TENSOR`; `PIPELINE` and `DATA` are named but not supported yet. `compile_model` without it is rejected. Part of the cache key. |
| `MP_COMMUNICATION_BACKEND` (`ov::mp::communication_backend`) | `string` | `AUTO` | Communication backend of the rank devices' plugin, passed to it unchanged. GPU: `L0_P2P`; a name the devices do not have is rejected with the ones they have. |
| `MP_COMMUNICATION_TIMEOUT_MS` (`ov::mp::communication_timeout_ms`) | `int64_t` | `5000` | Longest a rank waits inside a collective before the group is aborted. `0` waits forever; a negative value is rejected. |
| `MP_COMMUNICATION_BUFFER_SIZE` (`ov::mp::communication_buffer_size`) | `size_t` | `0` | Bytes of collective staging per rank, allocated once when the model is compiled. Larger messages are split into chunks. `0` lets the staging grow with the largest message. More than a device allocates at once is refused by name; the GPU rounds it down to a multiple of 512 bytes and refuses less than 512. |

A collective needs all ranks to participate. If one rank never arrives or its
device work never completes, `MP_COMMUNICATION_TIMEOUT_MS` is what turns that into
a thrown error instead of a frozen process: the group is marked failed, all
waiting ranks are released and each of them throws. A rank whose inference
throws -- out of device memory, say -- does not leave the others to the
timeout: it fails the group at once, and their errors carry its reason. The
compiled model is not reusable afterwards, see [Limitations](#limitations).

Raise the value for very large payloads on slow interconnects; lower it if you
want a stuck rank reported sooner.

The collectives pass every message through a staging buffer on each rank.
Without `MP_COMMUNICATION_BUFFER_SIZE` it grows to the largest message seen:
a prompt's prefill, which is the hidden size times the prompt length, allocated when that prompt
first arrives. Setting it reserves the memory up front, before the KV cache is
sized, and caps it; a message that does not fit is sent in chunks. Every chunk
adds a little to the time to first token, more on more ranks. Decode
messages are small and never split. On more than two ranks a chunked prompt
is summed in a different order, so the outputs may differ from the unchunked
run in the last bits, the same way on every run.

The vocabulary projection (LM head) is split across the ranks too. When it shares its weight
with the embedding (tied weights), the embedding table stays whole on every rank and the split
adds a cut copy of the table, `table / N`, on each; `OV_MP_VERBOSE=LOG_INFO` (a build with
`-DENABLE_MP_DEBUG_CAPS=ON`) reports its size.
The environment variable `OV_MP_TP_DISABLE_LM_HEAD_SHARDING=YES` keeps the LM head whole instead:
less device memory, a slower decode step. It is part of the model cache key.

Any additional properties are passed through to the device plugin that
compiles each rank model. Properties for one
device or device type go through `ov::device::properties`, e.g.
`ov::device::properties("GPU.1", ...)` reaches rank 1 only. Every rank runs
one stream (`ov::num_streams`, see the checks above).

The compiled model's context (`compiled.get_context()`) gives out host tensors
(`create_host_tensor()`, readable by every rank device); `create_tensor()` is
rejected, because an MP model has no single device. The compiled model reports
the rank devices as `ov::execution_devices` and the rank count as `MP_WORLD_SIZE`;
any other property it answers is rank 0's.

## Profiling

`request.get_profiling_info()` returns **rank 0's** per-op profile, not an
average over ranks. Use it to spot ops that dominate the per-step cost,
typically attention SDPA or the largest column/row-parallel MatMuls. The
collectives themselves do not appear there as a separate entry; their
measurements are the GPU plugin's `OV_GPU_MP_PROFILING` (a build with
`-DENABLE_DEBUG_CAPS=ON`), and the MP plugin's own timings are ITT tasks, see
[DEVELOPER_GUIDE.md § Tunables](DEVELOPER_GUIDE.md#tunables).

## Model Caching

Compiling a large model once per rank is expensive, so `MP` supports
both explicit export/import and the standard `ov::cache_dir` flow:

```cpp
core.set_property(ov::cache_dir("/path/to/cache"));
// First call compiles every rank and writes one cache entry.
auto compiled = core.compile_model(model, "MP:GPU.0,GPU.1", ov::mp::parallelism(ov::mp::Parallelism::TENSOR));
// Any later call with the same model, devices and properties imports it.
```

Explicit form:

```cpp
std::stringstream blob;
compiled.export_model(blob);
// The blob holds the parallelism; an import may restate it, but not ask for another.
auto imported = core.import_model(blob, "MP:GPU.0,GPU.1");
```

Things to know:

- **The blob is bound to the topology it was produced on.** It records the
  device of every rank, and rank `r`'s graph only makes sense on that device.
  Importing it against a different device set is rejected rather than silently
  retargeted. The device list is part of the cache hash, so different
  topologies get separate cache entries. The ranks write no cache entries of
  their own: the MP entry already contains them.
- **It is not portable.** Like any GPU blob, it is tied to the driver and
  hardware it was compiled on.
- **Weightless caching works** (`ov::cache_mode(ov::CacheMode::OPTIMIZE_SIZE)`
  with a model read from IR). A rank weight that is a contiguous slice of a
  weight in the model's `.bin` is read back from there; the others (slices
  across rows) stay in the entry, so for a compressed model it holds a fraction of the weights.
- **Properties for the rank devices are part of the cache key**, whether given
  in the call (`ov::device::properties(...)`) or set on `MP`.
- `compiled.get_property(ov::loaded_from_cache)` tells you which path was
  taken.

## Paged Attention and Continuous Batching

The paged caches of an MP model live on the rank GPUs, so the application does
not allocate them directly. The compiled model offers `ov::plugin_managed_cache`
instead; OpenVINO GenAI's continuous-batching pipeline uses it automatically.
Every group reports model-level shapes and `block_size_in_bytes`:

- Full-attention models expose one sharded `KEY_VALUE` group
  (`key_cache.N` / `value_cache.N`).
- Hybrid attention models expose a **Hybrid Cache** with both a sharded
  `KEY_VALUE` group and a replicated `LINEAR_ATTENTION_STATE` group
  (`*_state_table.N`). Each group is allocated and managed independently by
  group index, and `get_available_memory()` reports the minimum per-rank free
  memory across ranks (capped by `max_allocation`) so mixed KV + linear-attention
  budgets cannot oversubscribe any rank.

```cpp
auto cache = compiled.get_property(ov::plugin_managed_cache);
for (size_t g = 0; g < cache.get_groups().size(); ++g) {
    // KEY_VALUE (sharded) and/or LINEAR_ATTENTION_STATE (replicated)
    cache.allocate(g, blocks_for_group[g], /*zero_initialize=*/false);
}
// ... reallocate(), copy_blocks(), zero_blocks(), deallocate()
```

In Python, `compiled.get_property(openvino.properties.plugin_managed_cache())`
returns the same object.

- The cache inputs of every group cannot be set or read through the infer request.
- Inference before every group is allocated (or after any group is deallocated) fails.
- A failed `reallocate()` keeps the previous cache and its contents.

## Limitations

- **Architecture coverage.** The plugin recognizes attention and MLP blocks by
  their structure, then proves that the split computes what the model does. A
  block it recognizes only partly fails the compilation with a message naming
  the node (`[MP][TP] Sharding verification failed at node ...`) instead of producing
  wrong output. A weight fed from a live parameter rather than a constant (a LoRA
  adapter) is not supported.
- **Quantized weights.** Weights of 8 bits and more (f32, f16, bf16, f8e4m3,
  f8e5m2, i8, u8) and 4-bit ones (u4, i4, nf4, f4e2m1) are split; a model with
  weights of 1, 2, 3 or 6 bits is rejected, naming the weight. A quantized
  weight is cut on quantization-group boundaries; when the split does not line
  up with them, the compilation fails, naming the weight (see below).
- **Single-process.** All ranks execute in the same process on plugin-owned
  threads. Multi-process / multi-host configurations are out of scope.
- **One MP request at a time per device.** MP requests of every MP model in
  the process that shares a device with another run one after another.
- **Linear-attention layers are replicated.** In hybrid models, linear-attention
  layers (`PagedGatedDeltaNet`, `PagedCausalConv1D`, `PagedSelectiveSSM`) run as
  **Replicated Layer**s rather than head-sharded: every rank keeps a full copy of
  their weights and per-sequence `LINEAR_ATTENTION_STATE` blocks.
- **No KV-cache eviction.** A paged-attention model compiled for cache
  eviction (GenAI `SchedulerConfig::use_cache_eviction`) fails the compilation
  (`The block around it is not fully recognized by any TP block pass`).
- **No user-supplied remote context.** The plugin always creates the rank
  contexts of its device group itself, so importing into a caller-provided
  context is rejected.
- **A failed collective is terminal.** After a timeout, an abort or a rank
  whose inference threw, the device queues may still hold unfinished work, so
  the compiled model refuses every later inference with the original reason; it
  has to be rebuilt.
- **World sizes 2, 3 and 4** are covered by the functional suite. Nothing
  prevents larger ones, but they are untested.

## Troubleshooting

### `Device with "MP" name is not registered`

The plugin was not built or failed to load. Check:

- OpenVINO was built with the plugin (see [Requirements](#requirements));
  a build with `-DENABLE_MP=OFF` has no MP at all.
- The shared object exists next to the runtime, e.g.
  `bin/intel64/Release/libopenvino_mp_plugin.so`: the list of plugins is fixed
  when OpenVINO is built, the library is loaded from there on first use.
- `LD_LIBRARY_PATH` includes the runtime libs and the Level Zero loader is
  reachable.

`MP` is a virtual device, like `HETERO`: `core.get_available_devices()` does
not list it.

### `[MP] requires at least 2 devices, got 1`

The device name lists fewer than two rank devices (`"MP"` alone lists none). Name
them: `"MP:GPU.0,GPU.1"`; `core.get_available_devices()` shows which exist.

### `[MP] compile_model needs the kind of parallelism`

Set `MP_PARALLELISM` to `TENSOR`, in the call or once on the plugin
(`core.set_property("MP", ov::mp::parallelism(ov::mp::Parallelism::TENSOR))`).
In GenAI and its tools it is one more entry of the configuration:
`{"MP_PARALLELISM": "TENSOR"}`.

### `[MP] The model does not fit even split over N devices`

Before building any rank, the plugin compares each rank's weights with its
device's free memory (total minus what every context of the process uses) and
stops if they alone do not fit. The message gives the rank, both sizes, the part
of the weights every rank keeps whole (embedding, norms, layers no block pass
splits) and the fewest devices with that much free memory that would hold the
rest -- or that no number would, when the whole part alone is too big. The
weights are counted low (a cut weight by its share, f32 at two bytes per
element), so a model that passes can still run out of memory during compilation
or in the KV cache; one that fails cannot fit.

### Compilation fails on rank > 0 with an out-of-memory error

The weights fit, but what comes on top does not. The current sharding divides
the weights of the column- and row-parallel MatMuls and the vocabulary
projection across ranks, but does **not** shard the embedding table or
activation memory (a vocabulary projection that shares its weight with the
embedding adds its slice on top of the whole table, see
[Configuration Properties](#configuration-properties)). Effective memory per rank is
roughly `(sharded weights / N) + (unsharded weights) + (full activation
budget)`; `OV_MP_VERBOSE=LOG_INFO` (a build with `-DENABLE_MP_DEBUG_CAPS=ON`) prints each
rank's weights next to its device's free memory.

### Outputs differ slightly from the single-GPU baseline

Expected, within floating-point rounding. The baseline does the
attention/MLP MatMuls in a single accumulator order; tensor parallelism splits them
across ranks and re-sums via the AllReduce kernel, which changes the
order of additions. The functional suite pins the inference precision on
both sides and compares at `1e-2` for f16 and `1e-5` for f32.

### The first inference is much slower than the rest

Expected. Each collective records its command lists on first use and, unless
`MP_COMMUNICATION_BUFFER_SIZE` fixes it, the staging arena grows to fit the
payload; both are one-time costs per shape.
A shorter sequence afterwards reuses what is already there, a longer one pays
again.

### `[MP][TP] '<weight>' (<block>) cannot be split over N ranks: ...`

Every weight is cut at compile time, at the rank boundaries. The message says why this one
cannot be. Usually a rank's boundary falls inside a quantization group of the attention output
projection: a rank's query heads x `head_dim` is not a whole number of groups (e.g. a `head_dim`
of 64, an odd number of query heads per rank and groups of 128). Choose a number of devices that
gives every rank whole groups, or a model compressed with a group size that divides a rank's
share; the message gives that share. A weight chain with an operation the plugin does not know
how to cut is named the same way; such a model is not supported as it is.

### `[MP][TP] '<down projection>' (<block>): world size N does not divide the MLP's intermediate size ...`

Every rank takes an equal share of the MLP, in whole quantization groups. The message gives the
number of units the intermediate dimension has; use a number of devices that divides it.

### `[MP][TP] Model has H Q heads and K KV heads; world size N does not divide them evenly`

Every rank takes an equal share of the attention heads: N has to divide the KV
head count, or, with more ranks than KV heads, be a multiple of the KV head
count and divide the query head count. Use a number of devices that fits.

### `[MP][TP] Sharding verification failed at node ...`

The plugin could not prove that the split model computes what the original
does: a block of the model is recognized only partly, or an operation on split
data has no sharding rule. The message names the node, its type, the input
shapes and states, and where each state came from. The model is not supported
as it is; please report it with the message.

### A collective times out or the group aborts

The error names the rank and the stage it gave up at. A rank that never
arrives usually means the surrounding application is doing something
uneven across ranks; device work that never completes usually means a
driver-level problem; a large payload on a slow interconnect needs a larger
`MP_COMMUNICATION_TIMEOUT_MS`.

For what each rank's collectives were doing, build with `-DENABLE_DEBUG_CAPS=ON` and set
`OV_GPU_MP_VERBOSE=LOG_INFO` (group set-up, staging growth); every call is an ITT task of the
`ov::mp::collective` domain, see [DEVELOPER_GUIDE.md § Tunables](DEVELOPER_GUIDE.md#tunables).

## Pointers

- Internal architecture and the device-side AllReduce pipeline:
  [ARCHITECTURE.md](ARCHITECTURE.md).
- Profiling, debugging recipes, environment variables, and how to add
  sharding patterns: [DEVELOPER_GUIDE.md](DEVELOPER_GUIDE.md).
