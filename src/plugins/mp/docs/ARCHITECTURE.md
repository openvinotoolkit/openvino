# Model Parallel plugin — Architecture

## Terminology

The terms a user meets -- rank, world size, rank device and rank model, collective (AllReduce, Gather),
group, payload, staging buffer, communication backend, KV head, attention cache -- are defined in
[USER_GUIDE.md § Terminology](USER_GUIDE.md#terminology). Inside the plugins:

| Term | Meaning |
|---|---|
| rank context | The remote context of one rank (the MP context of the rank), created by the rank device's plugin from the parameters of the collective contract; a rank model compiled or imported with it runs its collectives with the other ranks. |
| device group | The rank devices in rank order (`MP_DEVICE_GROUP`); on GPU they share one Level Zero context. |
| collective group | The ranks that run collectives together, keyed by a group id (`MP_GROUPS`); only group 0, all ranks, exists today. A collective op's `group_rank` and `group_size` are a rank and the number of ranks within its group. |
| exchange, setup payload | The setup channel between the ranks (`IExchange`): every rank context publishes its setup payload (`ov::mp::Payload`) when it is created and collects the others' when the first model is bound. No tensor data goes through it. |
| channel | A lane of collectives of a rank context, one per stream of the models bound to it (`MP_CHANNELS`, `MP_CHANNEL_BASE`); the GPU's `L0_P2P` has one. |
| cache group | The KV-cache tensors that share one block layout (`MP_CACHE_GROUPS`, `ov::AttentionCache::GroupInfo`). |
| block | Two meanings, told apart by context: a part of the model a block pass recognizes and splits (an attention or MLP block), and a block of the attention cache, a fixed number of tokens (`block_size`). |
| model queue, spliced, synchronous fallback | The model queue is the in-order queue a rank model runs on. A collective is spliced into it: its recorded commands are appended there and the call returns. Without the driver's support for that it runs on the rank's own queue and the call waits for it: the synchronous fallback. |
| input staging | The MP plugin's copy of a small user input into a host tensor of every rank context, which the ranks then read directly (`MP_INPUT_STAGE_MAX_BYTES`); unrelated to the staging buffer of the collectives. |

## Overview

The Model Parallel (`MP`) plugin is the plugin of the OpenVINO virtual device `MP`, which
runs a single transformer model across multiple devices. The kind
of parallelism is the caller's choice (`ov::mp::parallelism`). **Tensor parallelism**
(`TENSOR`, TP) is Megatron style: weights of large MatMuls are sharded
across ranks and partial sums are summed back via in-graph AllReduce
collectives. In this plugin a `TP` prefix in a name (`TPLayerAnalyzer`, the
`tp_role` / `tp_shard` annotations, the `MP_TP_*` options) marks what serves
tensor parallelism only. The collectives run in the device plugin of the ranks; this
plugin talks to them only through the private collective contract
(`openvino/runtime/mp/collective_contract.hpp`). How intel_gpu runs them is in
[GPU_PLUGIN_COLLECTIVE_IMPLEMENTATION.md](GPU_PLUGIN_COLLECTIVE_IMPLEMENTATION.md);
what the implementation does not support yet is in
[USER_GUIDE.md § Current Limitations](USER_GUIDE.md#current-limitations).

```
┌──────────────────────────────────────────────────────────────┐
│                     User Application                         │
│   core.compile_model(model, "MP:GPU.0,GPU.1", config)        │
│   request = compiled.create_infer_request()                  │
│   request.infer()                                            │
└─────────────────────────────┬────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────┐
│                         MP Plugin                            │
│                                                              │
│  compile_model():                                            │
│    1. Parse config (device list from "MP:<devices>", the     │
│       kind of parallelism from MP_PARALLELISM); reject what  │
│       the implementation does not support yet                │
│       (USER_GUIDE.md, Current Limitations); ask the device   │
│       plugin (MP_COMMUNICATION_SUPPORT) whether it can serve │
│       the device group -- a refusal lists its backends       │
│       (MP_COMMUNICATION_BACKENDS).                           │
│    2. Analyze a clone of the model once (TPLayerAnalyzer):   │
│       block passes annotate the projections, shape constants │
│       and KV-cache variables of every attention and MLP      │
│       block; TPShardingVerifier proves the annotations or    │
│       fails the compilation naming the node. Each rank's     │
│       weights, read off the annotations, are compared with   │
│       its device's free memory (MP_DEVICE_MEMORY)            │
│       and the compilation stops if they do not fit, naming   │
│       the fewest devices that would do.                      │
│    3. Create one remote context per rank with the MP         │
│       parameters of the collective contract: device group +  │
│       the rank's endpoint of an InProcessExchange. Each      │
│       context publishes its setup payload and returns.       │
│    4. For each rank: clone the analyzed model,               │
│       TPWeightShardingPass cuts the annotated constants and  │
│       gives shape constants the rank's sizes,                │
│       TPInsertCollectives inserts CollectiveAllReduce after  │
│       each row-parallel MatMul and a CollectiveGather after  │
│       the split vocabulary projection; annotations are       │
│       stripped.                                              │
│    5. Compile each per-rank model with its rank context. The │
│       device plugin binds the model to the context's         │
│       communicator; the first binding collects the setup     │
│       payloads and connects the group.                       │
└─────────────────────────────┬────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────┐
│              CompiledModel (ICompiledModel)                  │
│                                                              │
│  Owns the rank models and everything the ranks share: the    │
│  worker threads, the paged-attention cache, the device       │
│  locks and the MP remote context (see Component Map).        │
│                                                              │
│  create_infer_request() → InferRequest                       │
└─────────────────────────────┬────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────┐
│              InferRequest (ISyncInferRequest)                │
│                                                              │
│  Stores: m_rank_requests[N]  (one inference request per rank)│
│                                                              │
│  infer():                                                    │
│    1. Replicate user inputs across ranks.                    │
│    2. Hand every rank to its persistent worker thread; the   │
│       calling thread waits for all of them.                  │
│    3. Each rank's graph executes locally; whenever it hits a │
│       CollectiveAllReduce or CollectiveGather node, the      │
│       device plugin runs the collective with the other       │
│       ranks' devices.                                        │
│    4. All ranks return. Output tensors are rank 0's: getting │
│       or setting one goes to rank 0's request.               │
└──────────────────────────────────────────────────────────────┘
```

## Layers

The code is split in five layers, each tested where it lives.

| Layer                  | What                                                                                   | Where                                                                  | Tested by                                                        |
|------------------------|----------------------------------------------------------------------------------------|------------------------------------------------------------------------|------------------------------------------------------------------|
| MP transformations     | Block passes, verifier, rank passes                                                    | `src/plugins/mp/src/transformations/` (`openvino_mp_transformations`)  | `ov_mp_unit_tests`                                               |
| Collective ops         | `CollectiveAllReduce`, `CollectiveGather` on the core base `ov::op::util::MPCollectiveBase` | `src/core/dev_api/openvino/op/collective_*.hpp`, `src/core/src/op/collective_*.cpp` | `ov_core_unit_tests` (`type_prop`, `attributes`)                 |
| Collective contract    | What an orchestrator and a device plugin agree on                                      | `src/inference/dev_api/openvino/runtime/mp/collective_contract.hpp`    | `ov_inference_unit_tests`, the shared `MPCollectiveContractTest` |
| Device collectives     | A device plugin's communicator, group state, primitives, impls                         | intel_gpu, `src/runtime/ze/mp/`, `src/graph/impls/ocl_v2/tp/`          | `ov_gpu_unit_tests`, `ov_gpu_func_tests`                         |
| MP plugin              | Compile and import, rank contexts, compiled model, infer request, cache                | `src/plugins/mp/src/`, public properties in `openvino/runtime/mp/properties.hpp` | `ov_mp_func_tests`                                               |

## Sharding Strategy (Megatron-style)

For a standard decoder block with hidden size `H`,
`num_heads` query heads, `num_kv_heads` (GQA), and intermediate size `I`,
the analysis shards the following MatMul weights:

| MatMul        | Parallel kind     | Weight slice axis | Shard size                         | Notes                                        |
|---------------|-------------------|-------------------|------------------------------------|----------------------------------------------|
| `q_proj`      | column-parallel   | output (axis 0)   | `H × (num_heads/N · head_dim)`     | whole query groups per rank                  |
| `k_proj`      | column-parallel   | output (axis 0)   | `H × (num_kv_heads/N · head_dim)`  | the KV heads of the rank's query heads       |
| `v_proj`      | column-parallel   | output (axis 0)   | `H × (num_kv_heads/N · head_dim)`  |                                              |
| `o_proj`      | row-parallel      | input (axis 1)    | `(num_heads/N · head_dim) × H`     | output → **AllReduce(sum)**                  |
| `gate_proj`   | column-parallel   | output (axis 0)   | `H × I/N`                          |                                              |
| `up_proj`     | column-parallel   | output (axis 0)   | `H × I/N`                          |                                              |
| `down_proj`   | row-parallel      | input (axis 1)    | `I/N × H`                          | output → **AllReduce(sum)**                  |

Splits are in whole units: query groups (or, with fewer KV heads than ranks, equal shares of one
group), KV heads, and for the MLP the coarsest step any of its weights needs (quantization
groups). Every rank takes the same number of units; a world size `N` that does not divide them
fails the compilation, naming the dimension. An uneven split would give the ranks rank models of
different shapes, so a device rewrite that depends on a shape could order the independent
collectives of parallel branches differently on different ranks; the busiest rank would also
pace the group.

**Fewer KV heads than ranks** (`N % num_kv_heads == 0` and `num_heads % N == 0`): every rank
keeps the one KV head its query heads use, `r / (N / num_kv_heads)`, and an equal share of that
head's query group. The `N / num_kv_heads` ranks sharing a KV head compute its K/V projections
alike and keep it in their own KV caches; the GQA expansion of a rank goes to its share of the
group only.

**Fused projections** (one `qkv_proj` split into Q, K and V; one `gate_up_proj` split into gate
and up): the weight is cut per part, so every rank holds its share of every part,
and the `VariadicSplit` lengths or `Slice` bounds after it are the rank's; equal chunks (`Split`)
stay equal.

Operations that remain replicated on every rank (cheap relative to MatMul):
LayerNorm/RMSNorm, RoPE, attention softmax, residual add, SiLU, embedding lookup.
SDPA and the KV-cache are **not** explicitly parallelized —
they fall out for free because Q/K/V are already head-sharded and the cache
shape constants get patched to `local_kv_heads`.

The vocabulary projection is sharded too, along the vocabulary axis, and its
slices are collected into rank 0 by a `CollectiveGather` rather than summed:
each rank owns a distinct band of logits, so there is nothing to reduce.
Only rank 0's buffer is written, because that is the only rank whose outputs the infer
request reads. `MP_TP_DISABLE_LM_HEAD_SHARDING` (a release-internal option, environment only, part of
the cache key) turns this off. When the LM head shares its weight
with the embedding (tied weights), the embedding table stays whole and the LM head gets a copy of
the chain to cut: the split costs `table / N` more device memory per rank, and in exchange each
rank computes only its share of the vocabulary projection, one of the largest MatMuls of a decode
step.

**Collectives per inference**: `2 × num_layers` AllReduce calls — one after
attention `o_proj`, one after MLP `down_proj` — plus one Gather for the
vocabulary projection when it is sharded. The device plugin counts the collectives of each rank
model itself when it binds the model.
The AllReduce count is the lower bound for Megatron-style TP and cannot be reduced without changing the parallelism scheme.

## Data Flow Inside a Decoder Layer (Tensor Parallelism)

```
  X (replicated on rank 0 and rank 1)
   │
   ├──────────────────────────────┬──────────────────────────
   ▼                              ▼
 LayerNorm  (replicated)        LayerNorm  (replicated)
   │                              │
 q,k,v_proj column-shard        q,k,v_proj column-shard
   │  (local heads only)          │  (local heads only)
 RoPE / SDPA / KV-cache         RoPE / SDPA / KV-cache
   │                              │
 o_proj row-shard               o_proj row-shard
   │  partial sum (rank 0)        │  partial sum (rank 1)
   ▼                              ▼
   └──  CollectiveAllReduce (sum) on the devices ─┐
            via the device plugin's communicator  │
   ┌──────────────────────────────┬───────────────┘
   ▼                              ▼
 + residual                     + residual
 LayerNorm                      LayerNorm
   │                              │
 gate, up_proj column-shard     gate, up_proj column-shard
 SiLU * up                      SiLU * up
 down_proj row-shard            down_proj row-shard
   │  partial sum                 │  partial sum
   ▼                              ▼
   └─  CollectiveAllReduce (sum) ─┘
   │                              │
 + residual                     + residual
   ▼                              ▼
 (next layer)                   (next layer)
```

## Transformations

The graph work is a static library, `src/transformations/` (`openvino_mp_transformations`),
that depends on OpenVINO core and the collective ops only. It runs in three stages:

1. **`TPLayerAnalyzer`**, once per model, on a clone of it. Block passes, one per block type,
   recognize a block structurally and annotate it in `rt_info`:
   `TPPagedAttentionBlock`, `TPStatefulSDPABlock` (both also for a fused `qkv_proj`),
   `TPGatedMLPBlock`, `TPFusedGateUpMLPBlock`, `TPDenseMLPBlock`, `TPVocabParallelBlock`.
   A projection gets a `tp_role` (column- or row-parallel, the collective after it, and that
   collective's id: the analyzer numbers the collectives once, in graph order, so every rank
   model and every compilation of the model gets the same ids); every
   constant to cut gets a `tp_shard` (axis and segments; a segment is split in whole units, can
   be shared by consecutive ranks or split into shares of a group); shape constants get the
   elements that hold a split size, a fused part's length or a fused part's bound; KV-cache
   variables and PagedAttention head counts get the KV-head split. A weight shared with another
   reader (a tied embedding) is given a source of its own first, so cutting it leaves the other
   reader whole. Linear layers no pass claims stay whole on every rank, with a warning giving
   their number, their size and the first of them.
   Packed 4-bit constants (weights, zero points) are cut at any element, copying
   element by element where a rank's range starts or ends inside a byte. Every weight is cut at
   compile time.
2. **`TPShardingVerifier`**, the last pass of the analysis, propagates a state through every
   tensor: Replicated, Split (per-rank ranges along one or more axes), Partial (the sum over
   ranks is the value) or rank-dependent sizes (a shape vector from `ShapeOf` of a split tensor
   or an annotated shape constant, tracked per element). Each op type has a rule; a row-parallel
   role must produce a Partial sum, which becomes Replicated at its `CollectiveAllReduce`; a model output
   must be Replicated. A Split, VariadicSplit or Slice along a split axis is proven by simulating
   every rank with its own lengths or bounds. Anything it cannot prove fails the compilation with
   the node, its type, the input shapes and states, and where each state came from.
3. **Per rank**, on a clone of the analyzed model: `TPWeightShardingPass(rank, N)` cuts the
   annotated constants (a zero-copy view of a single contiguous range, a copy otherwise) and gives
   the annotated shape elements, variable shapes and `rt_info` head counts the rank's values;
   `TPInsertCollectives(rank, N)` inserts the collectives the roles
   name. A collective takes over its projection's `rt_info` and output tensor names; a cut
   constant keeps the `rt_info` of the one it replaces. The annotations are then stripped.

The analysis also reports what the plugin logs and keeps: the block counts, the geometry, the
KV-cache variables split by head and how many ranks share each KV head.

## Component Map

The plugin builds the pieces but keeps none of them: everything is moved into
the `CompiledModel`, which is what owns the topology for as long as the model
is alive. The collective state lives in the device plugin, reached through the
rank contexts.

```
Plugin (IPlugin)                       stateless apart from its own config
  │   creates the rank contexts (create_context with ov::mp::internal
  │   parameters) and the per-rank device models, then moves the
  │   models into:
  ▼
CompiledModel (ICompiledModel)
  ├── rank_compiled[N]                 the rank device's ICompiledModel; each
  │                                    holds its rank context
  ├── CacheController                  paged-attention cache, one per model
  │                                    (ov::AttentionCache); binds the
  │                                    cache to every registered request
  ├── sharded_state_ids[]              which variables hold a KV-cache slice
  │                                    rather than a replica
  ├── device locks                     process-wide, one per device (by UUID),
  │                                    taken in one order for an MP request;
  │                                    rank execution inside it stays parallel
  ├── RemoteContext                    get_context(): host tensors through rank
  │                                    0's context; device tensors rejected
  └── RankWorkers                      one thread per rank, created on
                                       first use and kept for the life of the
                                       model. Declared last, joined first.
        ▲
        │ borrowed by every request, owned by none of them
        │
InferRequest (ISyncInferRequest)       one per create_infer_request()
  ├── m_rank_requests[N]               per-rank IAsyncInferRequest
  ├── m_fanout_states[]                FanOutVariableState: one user-visible
  │                                    state over N per-rank states, gathering
  │                                    and scattering the sharded ones
  └── m_input_stage[][]                small user inputs copied into host
                                       tensors of each rank's own context
                                       (create_host_tensor), read directly

Device plugin, per rank                the MP context, its communicator and the
                                       collectives (intel_gpu: see
                                       GPU_PLUGIN_COLLECTIVE_IMPLEMENTATION.md)
```

During `infer()`:

```
every rank runs on its RankWorker; the calling thread dispatches and waits
    ↓ a rank's graph reaches a CollectiveAllReduce or CollectiveGather node
the device plugin runs the collective with the other ranks
```

The files of every component: [DEVELOPER_GUIDE.md § Source Layout](DEVELOPER_GUIDE.md#source-layout).

## Device Plugin Side

A device plugin takes MP ranks by implementing the private collective contract
(`openvino/runtime/mp/collective_contract.hpp`); the MP plugin knows nothing else of it:

- `create_context()` with `ov::mp::internal::device_group` and the rank's `IExchange` endpoint
  creates the context of one rank;
- `MP_COMMUNICATION_BACKENDS` and `MP_COMMUNICATION_SUPPORT` answer, before anything is
  compiled, whether and through which backends the plugin serves a device group;
- a rank model compiled or imported with such a context is bound to the collective group, and its
  `CollectiveAllReduce` and `CollectiveGather` nodes run with the other ranks;
- `MP_DEVICE_MEMORY` and `MP_CACHE_GROUPS` report a device's memory and the paged-attention
  cache of a rank model, from which the MP plugin sizes and builds the model-level cache.

How intel_gpu implements it -- the shared Level Zero context, the communicator and the group
state, the recorded and spliced collectives, their schedules and staging -- is in
[GPU_PLUGIN_COLLECTIVE_IMPLEMENTATION.md](GPU_PLUGIN_COLLECTIVE_IMPLEMENTATION.md).

## Attention Cache

The paged-attention cache of an MP model is split by KV head across the rank
devices, so the application cannot allocate it through one remote context.
The compiled model offers the internal property `ov::internal::attention_cache`
instead (absent when the rank models report no cache groups): the
`CacheController`, an `ov::IAttentionCache`, which `ov::AttentionCache::from_compiled_model()`
wraps for the application:

- **One KEY_VALUE group, model-level.** The tensors, layers, precisions and
  tokens per block the rank devices report through `MP_CACHE_GROUPS`, with the
  KV heads (dimension 1, by the contract) summed over the ranks, a KV head kept by
  several ranks (fewer KV heads than ranks) counted once, and `block_size_in_bytes` is the block
  of the whole model. A block index means the same tokens on every rank; every
  operation is the same request repeated per rank and layer. A shared KV head needs no
  mapping: each rank allocates from its own ports.
- **Available memory**: the minimum over the ranks of
  `(total - 1.1 * used) / rank block bytes`, capped by
  `max_allocation / largest rank tensor block`, times the model block bytes.
- **allocate / reallocate** build the complete new cache on every rank (kept
  blocks copied device-to-device), then bind it; a failure rebinds the old
  cache (or nothing) and leaves the size unchanged. **deallocate** binds
  zero-block host placeholders so the rank requests let go of the memory.
  **copy_blocks** and **zero_blocks** run on every rank tensor.
- **Binding is eager.** Every infer request registers with the controller on
  creation (unregisters on destruction) and is bound when it registers and on
  every allocation change; `infer()` only checks that a cache is allocated.
  `set_tensor` / `get_tensor` on a cache input are refused.
- **Lifetime.** The facade holds the MP library (the `ov::Any` that
  `ov::CompiledModel::get_property` returns carries it, and the facade keeps
  that `ov::Any`), and the controller holds every rank context with its device
  plugin's library and the core. The facade may outlive the compiled model;
  what it allocates then binds to no request.

GenAI's continuous batching asks for the cache with `ov::AttentionCache::from_compiled_model()`
before looking for cache inputs and takes its memory budget from
`get_available_memory()`.

## Compiled Blob

`CompiledModel::export_model` writes an HSM container
([`hsm_format.hpp`](../../../inference/dev_api/openvino/runtime/hsm_format.hpp)), the
section-based format of the device plugins' own blobs, around one
device-plugin blob per rank. `HsmWriterHandler` adds the sections to a
`DeferredWriter`; what they hold is defined in one place,
[`hsm_common.hpp`](../src/hsm_common.hpp):

| Section | Device, tag | Content |
|---|---|---|
| runtime requirements | Core (`any`), `runtime_requirements` | `meta=1.0;ov=<major.minor.patch>;mp=<format version>` |
| metadata | `mp`, `model` | world size, parallelism, the sharded state ids and their replica count, the device of every rank, the model-level input and output ports |
| rank blob, one per rank | `mp`, device tag 0, the rank in the reserved tag bytes | the blob the rank's device plugin exports, page-aligned |

Each rank's device plugin exports straight into its section, in whatever
format it uses; MP neither copies nor parses it.

The weight shards are already baked
into each rank's blob, so no shard metadata is stored, and the device plugin
counts the collectives of each imported rank model when it binds it. The
sharded state ids and the replica count are there because the infer request has to know which
states are per-rank slices rather than replicas, and which ranks hold the same slice (fewer KV
heads than ranks): `get_state` reads one copy of each, `set_state` writes it to all of them. The
ports are the
model-level ports the compiled model reported, so an imported model reports
the same ones (rank 0's would carry its sharded cache shapes).

`Plugin::import_model` checks the runtime requirements before anything else,
so a blob of another release or MP format is refused before any payload is read;
for the `ov::runtime_requirements` string a compiled model reports,
`ov::compatibility_check` gives the same answer. It then collects the sections
(`HsmReaderHandler`): one metadata section and one rank section for each of the
ranks 0..n-1; sections it does not know are skipped, so that a later release
can add some. It reads the metadata, refuses a requested topology or parallelism
other than the blob's, asks the device plugin whether
it can serve the recorded devices, creates the rank contexts over them and
hands each rank section to the device plugin with that rank's context, which
binds it exactly as after `compile_model`. The resulting `CompiledModel` has
no `ov::Model`; its ports are built from the recorded descriptions.

The plugin reports `ov::internal::emit_hsm_format`, so the core caches the
container as it is, without a header of its own, and
`ov::internal::caching_with_mmap`, so a cache load hands the plugin the mapped
entry as a tensor. A rank whose device plugin reports `caching_with_mmap` too
imports a view of its section instead of a copy; any other
rank, and every rank of an import from a stream, reads its section through a
stream.

Everything read back is untrusted input (a stale, truncated or corrupt
cache entry): the HSM reader checks the header and the manifest against the
size of the container, and each metadata length is bounds-checked before it is
used to size an allocation. A blob is bound to its topology:
importing it against a different device set is rejected.

`ov::cache_dir` works because the plugin advertises
`ov::device::capability::EXPORT_IMPORT` and answers
`ov::internal::caching_properties` — the rank device plugin's list plus the
device list (`ov::device::priorities`), `MP_PARALLELISM`, `MP_COMMUNICATION_BACKEND`, `MP_TP_DISABLE_LM_HEAD_SHARDING` and
`ov::device::properties`, so two topologies, or two configurations of the
rank devices, cannot collide on one hash. A device plugin's caching property
set on `MP` is taken as it is; otherwise the device plugin's values are
aggregated across the rank devices and joined with `;`.

Weightless caching (`OPTIMIZE_SIZE`): the weight sharding pass gives a rank weight that is
a contiguous slice of an unconverted constant its own offset and size in the
model's `.bin` (`WeightlessCacheAttribute`), and drops the attribute from any
other slice, which then stays in the blob. On import the core passes
`ov::weights_path`, which the plugin supports and forwards to the ranks.

## Lifetime and Threading

- The MP `CompiledModel` holds no device state of its own: each rank's compiled model holds its
  MP context, through which the device plugin keeps the group's collective state alive
  (intel_gpu: [GPU_PLUGIN_COLLECTIVE_IMPLEMENTATION.md § Lifetime and Threading](GPU_PLUGIN_COLLECTIVE_IMPLEMENTATION.md#lifetime-and-threading)).
- `RankWorkers` belongs to the `CompiledModel`, not to a request: one thread
  per rank, created on first use and reused by every infer request of
  that model. Starting them per inference costs tens of microseconds of
  start-up skew, and that skew would be paid again at every collective.
  It is declared last so its threads are joined before anything they touch
  goes away.
- `infer_request.cpp` dispatches every rank, rank 0 included, to those
  workers and waits for all of them. The MP plugin owns the rank threads:
  FIFO per rank and concurrent
  ranks follow from one worker per rank under the device locks, and the
  GPU plugin's async machinery (task executor, `EXCLUSIVE_ASYNC_REQUESTS`,
  external queues) is not on the path. Running rank 0 on the calling thread
  instead measured slower to first token on short
  prompts; a rank request on the GPU plugin's `start_async()` measured the
  same as a worker.
- `CompiledModel::lock_inference()` takes a process-wide lock of every
  device of the model, in one order (by device UUID), for the whole MP
  request: the group's collective state on the devices
  serves one request at a time, and MP models whose devices overlap (a main
  and a draft model) must not run their collectives concurrently, or a
  device queue waiting for a peer could hold the other model back. Rank
  execution inside the request stays parallel.

## Options

Every knob is a plugin option declared in one table `include/mp/options.inl`,
where an X-macro gives each entry a typed getter, a default, validation,
and support for the environment.

The table has three tiers:

| Tier             | Reachable through       | Exists in                        |
|------------------|-------------------------|----------------------------------|
| release          | public API, environment | every build                      |
| release-internal | environment             | every build                      |
| debug            | environment             | only `-DENABLE_DEBUG_CAPS=ON`    |

The debug tier is compiled out rather than ignored: without the flag those
options have no getters, so the code they guard folds away instead of costing a
branch at run time.

The options that change the architecture described above are named where they
apply — `MP_TP_DISABLE_LM_HEAD_SHARDING` under sharding.

The collectives are tuned in the device plugin that runs them (intel_gpu:
[GPU_PLUGIN_COLLECTIVE_IMPLEMENTATION.md § Options](GPU_PLUGIN_COLLECTIVE_IMPLEMENTATION.md#options)).
The MP plugin passes no option of a device plugin down:
it does not know which device plugin runs its ranks.

Every option with its default: public properties in
[USER_GUIDE.md § Configuration Properties](USER_GUIDE.md#configuration-properties),
the others in [DEVELOPER_GUIDE.md § Tunables](DEVELOPER_GUIDE.md#tunables).

## Design Constraints

Every rank has to run its collectives in one order. With the collectives on
one chain (the residual stream of a sequential block) that is given; with
collectives on parallel branches (attention and MLP computed in parallel from one norm)
it holds only while the device plugin rewrites every rank model
alike. A rewrite that depends on a rank's constants (a multiplication by one
removed on one rank) can reorder them; intel_gpu then fails the first
call (`ranks disagree on call ...`) instead of mixing them up. This is also why
every split is even (see [Sharding Strategy](#sharding-strategy-megatron-style)).

## Pointers

- Detailed correctness/perf debugging steps and tunables: see [DEVELOPER_GUIDE.md](DEVELOPER_GUIDE.md).
- External API and configuration: see [USER_GUIDE.md](USER_GUIDE.md).
- How intel_gpu runs the collectives: see [GPU_PLUGIN_COLLECTIVE_IMPLEMENTATION.md](GPU_PLUGIN_COLLECTIVE_IMPLEMENTATION.md).
- What the implementation does not support yet: see
  [USER_GUIDE.md § Current Limitations](USER_GUIDE.md#current-limitations).
