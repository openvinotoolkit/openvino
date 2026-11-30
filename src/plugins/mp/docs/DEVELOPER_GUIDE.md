# Model Parallel plugin — Developer Guide

## Build

The plugin is **off** by default, and it needs the intel_gpu plugin built on
the Level Zero runtime rather than the default OpenCL one:

```bash
cd openvino/build
cmake -DENABLE_MP=ON -DGPU_RT_TYPE=L0 ..
make -j$(nproc) openvino_mp_plugin
```

`GPU_RT_TYPE` defaults to `OCL`, so leaving it out fails configuration outright.
`L0` is an alias for `ZE`; both work and are normalized to `ZE`. `COMBINED`
works too: the MP code is built into its Level Zero twin only, and the OpenCL
twin refuses an MP context.
The collectives run on Level Zero inside intel_gpu, which an OpenCL-backed
intel_gpu cannot do.

`ENABLE_INTEL_GPU` must be on as well. It is on by default where the GPU plugin
is supported at all. With `ENABLE_MP` intel_gpu compiles its MP code: the
collective primitives and the communicator under `src/runtime/ze/mp/`
(`ENABLE_MP` is defined for every target of the Level Zero stack, in
`ov_gpu_set_runtime_interface_for`). Without it none of that code is built.

Produces `bin/intel64/Release/libopenvino_mp_plugin.so`, registered as the
device `MP` (the list of plugins is fixed when OpenVINO is built).

The public properties are in `src/inference/include/openvino/runtime/mp/properties.hpp`
(`ov::mp`), as for the other plugins, and in Python in `openvino.properties.mp`.

The MP plugin's debug option tier needs `-DENABLE_MP_DEBUG_CAPS=ON` (implied by
`-DENABLE_DEBUG_CAPS=ON`). Without it the debug options do not exist at all,
and the code they guard folds away. They are read from the environment
(`OV_` + the key) only, never as properties. The collectives' debug
options (`GPU_MP_*`) follow the GPU plugin's own switch,
`ENABLE_GPU_DEBUG_CAPS`.

The two plugins share no code and no headers: the MP plugin reaches the
collectives only through the private collective contract
(`src/inference/dev_api/openvino/runtime/mp/collective_contract.hpp`), so each
can be rebuilt on its own. After a change to the contract, rebuild both:

```bash
cmake --build . --target openvino_mp_plugin openvino_intel_gpu_plugin -j$(nproc)
```

The plugin links against `openvino::runtime::dev` only. The collective ops
(`ov::op::internal::TPAllReduce`, `TPGather`) live in
`src/common/transformations/include/ov_ops/tp_all_reduce.hpp` and `tp_gather.hpp`;
their base `ov::op::util::MPCollectiveBase` in
`src/core/dev_api/openvino/op/util/mp_collective_base.hpp`.

## Source Layout

See [ARCHITECTURE.md § Source Tree](ARCHITECTURE.md#source-tree-current)
for the current file layout. Key entry points:

| File                            | Role                                                                                                                                                                             |
|---------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `src/plugin.cpp`                | `Plugin::compile_model` — config parse, rank context creation, the analysis once and the rank passes per rank, per-rank intel_gpu compilation; `import_blob` for the cached path. |
| `src/transformations/`          | The static library `openvino_mp_transformations`: `annotations.*` (`tp_shard` / `tp_role`, rank ranges), `attention_blocks.cpp` / `mlp_blocks.cpp` (block passes), `block_utils.*` (projection, weight-chain and shape-constant helpers), `analyzer.cpp` (`TPLayerAnalyzer`), `verifier.cpp` (`TPShardingVerifier`), `rank_passes.cpp` (`TPWeightShardingPass`, `TPInsertCollectives`). |
| `src/infer_request.cpp`         | Rank fan-out, input replication, output collection from rank 0.                                                                                                                  |
| `src/rank_workers.hpp`          | The persistent worker thread per rank.                                                                                                                                      |
| `src/cache_controller.cpp`      | `ov::plugin_managed_cache`: the paged-attention cache on every rank, request registry, available memory.                                                                         |
| `src/compiled_model.cpp`        | `export_model` / state plumbing / port derivation.                                                                                                                               |
| `src/mp_blob.hpp`               | The container format shared by export and import.                                                                                                                                |
| `src/mp_config.cpp`             | Device-name resolution and validation.                                                                                                                                           |
| `include/mp/options.inl`    | The option table: defaults, validators, tiers.                                                                                                                                   |
| intel_gpu `src/plugin/plugin.cpp` | `Plugin::create_mp_context` — the MP context from the `ov::mp::internal` parameters; `Graph::bind_collectives` in `graph.cpp` binds a model to it.                            |
| intel_gpu `src/runtime/ze/mp/`  | `rank_communicator.cpp` (publish, connect, bind, group registry), `group_state.cpp` (the group's resources: call rendezvous, staging, peer events, fallback queues, watchdog, profiling report), `collective_backend.cpp` (backend names, the `L0_P2P` support check, resolving `AUTO`), `mp_l0_shared_context.cpp`. |
| intel_gpu `impls/ocl_v2/tp/`, `impls/ocl_v2/tp_allreduce.cl` | `tp_allreduce.*`: the AllReduce impl, builds the reduction kernel with the model. `tp_allreduce_recorder.*`: the three schedules, their staging layout and the chunking of messages larger than a fixed staging. `tp_gather_recorder.*`: the gather's band copies into the root's output and its `ready` handshake. `tp_recording.*`: a primitive instance's command lists, completion events and splice. `tp_common.hpp`: what the impls and the recorders share (overflow-checked sizes, timestamps, the abort guard, the MP channel and the model queue of a network). Registered from `graph/registry/tp_allreduce_impls.cpp`. |
| intel_gpu `impls/ocl_v2/tp/tp_gather.*`  | The gather impl (no kernel); runs `TPGatherRecorder`. Registered from `graph/registry/tp_gather_impls.cpp`. |

## Tunables

They are plugin options, not bare environment reads: the table lives in
`include/mp/options.inl` and the X-macro there gives each entry a typed
getter, a default, validation, and environment support. An
option's environment variable is `OV_` plus its property key.

The device list (`"MP:GPU.0,GPU.1"`), `MP_PARALLELISM`, `MP_COMMUNICATION_BACKEND`,
`MP_COMMUNICATION_TIMEOUT_MS` and `MP_COMMUNICATION_BUFFER_SIZE` are
documented in [USER_GUIDE.md § Configuration Properties](USER_GUIDE.md#configuration-properties).
Everything below is reachable through the environment only.

The collectives are tuned in intel_gpu, which runs them: the `GPU_MP_*`
options, environment `OV_GPU_MP_*`. They are read when a rank context is
created. Each plugin reads only its own options: the MP plugin does not know
which device plugin runs its ranks, so it passes none of them down. The MP
plugin's own timings (per-stage infer breakdown, per-rank time, dispatch) are
ITT tasks, see below.

### Behaviour switches

Present in every build. They change what the plugin does, so a measurement
taken with one of them set does not describe a stock run.

| Environment variable           | Default  | Effect                                                                                                                                                                 |
|--------------------------------|----------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `OV_GPU_MP_TP_ENABLE_HALVING`     | `true`   | Recursive halving/doubling instead of the ring for small payloads on power-of-two world sizes. Turn off to compare the two schedules on the same payload.              |
| `OV_GPU_MP_TP_HALVING_MAX_BYTES`  | `262144` | Payload ceiling above which halving falls back to the ring. The `schedule of N recordings` line in the report says whether the current ceiling is anywhere near right. |
| `OV_MP_INPUT_STAGE_MAX_BYTES`  | `4096`   | Size ceiling for copying a user input into a host tensor of every rank's context (`create_host_tensor`), which the rank then reads directly. `0` hands every input over as it is. |
| `OV_MP_TP_DISABLE_LM_HEAD_SHARDING` | `false` | Leave the vocabulary projection whole on every rank, dropping the gather. Results stay the same; saves the cut copy of a tied embedding table at the cost of a slower decode step. Part of the cache key. |

### Diagnostics

The MP plugin's debug tier needs `-DENABLE_MP_DEBUG_CAPS=ON` (implied by
`-DENABLE_DEBUG_CAPS=ON`), the collectives' (`OV_GPU_MP_*`) the GPU plugin's
`ENABLE_GPU_DEBUG_CAPS`. Without them those options have no getters at all,
so the guarded code folds away instead of costing a branch.

| Environment variable          | Effect                                                                                                                                                      | When to enable                                       |
|-------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------|------------------------------------------------------|
| `OV_MP_VERBOSE=LOG_INFO`      | One-line summaries per compile: the analysis (blocks, geometry, collectives), rank contexts, and per rank its op count, MiB of constants and how its weights were cut (views into the original, copies and MiB copied). | First thing to reach for when something looks wrong. |
| `OV_GPU_MP_VERBOSE=LOG_INFO`  | The collectives: group set-up, scratch growth, which queue the collective rides.                                                                            | Together with the above.                             |
| `OV_GPU_MP_PROFILING=HOST`    | Host-side measurement of the collectives: rendezvous phases, per-phase splits per rank, record breakdown, scratch arena, run-ahead depth.                    | The default choice when measuring.                   |
|                               | Leaves the execution schedule alone.                                                                                                                        |                                                      |
| `OV_GPU_MP_PROFILING=DEVICE`  | Device-side numbers: how long the collective owns the model queue, bytes moved, effective bandwidth, and what share of device time the collectives take.    | Only when the device-side numbers are the question.  |
|                               | Adds a kernel-timestamp query per collective, so host figures from such a run are not comparable with a HOST run -- which is why it does not print them.    |                                                      |
| `OV_GPU_MP_PROFILING=ALL`     | Both of the above.                                                                                                                                          |                                                      |
| `OV_GPU_MP_DUMP_PERIOD=N`     | Inferences per report of the collectives (an inference runs every collective of the model once). Each report covers only its own N inferences. Unset: one report per inference. | `1` to see a prefill and a decode step apart; larger to average a steady decode. |
| `OV_GPU_MP_DUMP_PROFILING_DATA_PATH=<dir>` | With `OV_GPU_MP_PROFILING` set: `mp_collectives_<N>ranks_<k>.csv`, a row per AllReduce call and rank -- `host` rows (HOST): schedule, bytes, how late the rank arrived, rendezvous and hand-over time; `device` rows (DEVICE): the queue time of the call's splice and the model's device time since the previous collective, read when the recording is reused (the last call of each collective has none). `collective` is the collective's id and `name` its primitive, `call` is the collective's call number, one per inference, so per-inference and per-rank sums are a group-by. | Stragglers, a step that is slower than the others, anything an average hides. HOST costs nothing measurable; ALL with the CSV adds a small per-token cost. |
| `OV_MP_TP_DUMP_SHARDING_STATES=<dir>` | `compile_model` writes `tp_sharding_states_<model>_<N>ranks.txt`: the blocks found, the linear layers left whole, then every node of the analyzed model that is split or annotated with its state (Split layout per rank, Partial, rank-dependent sizes), where the state comes from, and its `tp_role` / `tp_shard`. On a verification failure the states up to the failing node, then the error. | A model fails the verification, or a new block pass is being written. |

The analyzed model and the rank models before their device compilation are not an MP option: the pass
manager serializes them, `OV_ENABLE_SERIALIZE_TRACING="TPLayerAnalyzer,TPInsertCollectives"` writes
the analyzed model with its `tp_shard` / `tp_role` attributes, then rank 0..N-1 with their collectives,
named after the models' unique names (`Model<K>`) in that order, into the working directory. Each comes
with the full weights.

Verbosity and profiling are deliberately separate: raising the verbosity to see
what a run is doing should not start timing it, and asking for timings should
not require guessing which log level carries them.

ITT tasks (`OV_ITT_SCOPED_TASK_BASE`, on in every build with the default `ENABLE_PROFILING_ITT=BASE`;
nothing measurable without a collector attached) cover the rest for VTune or any ITT collector:

| Domain | Tasks |
|---|---|
| `ov::mp::plugin` | `MP::compile_model`, `MP::check_collective_support`, `MP::create_rank_contexts`, `MP::compile_rank` (one per rank, in rank order), `MP::import_model`, `MP::export_model` |
| `ov::mp::tp::transforms` | `TPLayerAnalyzer` > `TPBlockPasses`, `TPShardingVerifier`; `TPWeightShardingPass`, `TPInsertCollectives` (per rank) |
| `ov::mp::inference` | `MP::infer` > `MP::set_rank_inputs`, `MP::run_ranks` > `MP::rank_infer` (on each rank's worker thread), `MP::collect_outputs`; `MP::state_reset` / `state_set` / `state_get` |
| `ov::mp::collective` (GPU) | per call on the rank's thread: `tp_allreduce_rendezvous`, `tp_allreduce_wait_previous_splice`, `tp_allreduce_record` (only when it re-records), `tp_allreduce_append` or `tp_allreduce_execute_sync`; `tp_gather_rendezvous`, `tp_gather_append`; `mp_communicator_connect`, `mp_staging_grow` |

Without VTune, the ITT API's reference collector logs every task: build
`thirdparty/ittapi/ittapi/src/ittnotify_refcol/itt_refcol_impl.c` as a shared library and set
`INTEL_LIBITTNOTIFY64=<lib>` (`INTEL_LIBITTNOTIFY_LOG_DIR=<dir>` for the log).

Both sides write every message whole, so lines of concurrently logging ranks do not interleave.
`OV_MP_LOG_TO_FILE=<file>` sends the plugin's messages and reports there instead of the standard
output; the collectives follow the GPU plugin's own `OV_GPU_LOG_TO_FILE=<file>`. Give the two
different files.

### Diagnostics that break the results

Also debug-tier. Each one makes the model compute something other than what it
should; they exist to price a part of the pipeline by removing it.

| Environment variable                 | Effect                                                                                                                                                        |
|--------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `OV_GPU_MP_FORCE_SYNC_COLLECTIVE=1`  | Take collectives off the spliced model queue onto their own queue with a full drain.                                                                          |
|                                      | Results stay correct; this is the one switch here that does not break them. Use it to measure what splicing buys.                                             |
| `OV_MP_TP_SHARD_ONLY=1`                 | **Wrong by construction.** Compile one rank's shard with every collective stripped, to measure the upper bound a rank could reach if communication were free. |
| `OV_GPU_MP_SKIP_COLLECTIVE=1`        | **Wrong by construction.** Return from every AllReduce and Gather without doing anything. The difference against a normal run is the whole cost of the collective.       |

Profile output anatomy (one block per `GPU_MP_DUMP_PERIOD` inferences, covering those inferences only;
per-call figures are divided by the window's AllReduce calls):

```
[GPU][MP][REPORT] inferences A..B: N AllReduce calls on rank 0, payload mean …KiB
[GPU][MP][RANK|host] calls=…  arrival spread=…us/call
[GPU][MP][RANK|host]   rank N: late=…us arrived_last=…%  ph1=…us ph2=…us  segment mean=…us min=…us max=…us
[GPU][MP][RANK|host]     ph1 staging check=…us  ph2 split: record=…us(Nx) evt_wait=…us evt_reset=…us(Nx, blocked Nx) append=…us rest=…us
[GPU][MP][RANK|host]     run-ahead: mean=… splices max=…
[GPU][MP][TOTAL|host] r0 calls=…  rebuilds=… records=…  totals: … per-call: …
[GPU][MP][TOTAL|host]   schedule of N recordings: pair=… ring=… halving=…
[GPU][MP][TOTAL|host]   chunked: calls=… chunks/call=… max=…
[GPU][MP][TOTAL|host]   record breakdown: records=… per-record=…ms (drain=… reset=… append=… close=…)
[GPU][MP][TOTAL|host]   scratch: payload_capacity=…MB total=…MB grows=… allocations=… stall=…ms fixed=…MB
[GPU][MP][TOTAL|host]   gather rank N: calls=… spliced=… records=… barrier=…us append=…us close=…ms total
[GPU][MP][RANK|dev] of the calls handed over in inferences A..B schedule=… world=…
[GPU][MP][RANK|dev]   rank N: queue busy mean=…us max=…us(cid N)  sent=…MB/call effective=… GB/s (N samples)
[GPU][MP][RANK|dev]     queue busy under: p50=…us p90=…us p99=…us
[GPU][MP][RANK|dev]     between collectives: model=…us -> collectives own …% of device time (N gaps)
[GPU][MP][TOTAL|dev] across N ranks: sent=…MB/call aggregate=… GB/s
[GPU][MP][RANK|dev]   gather rank N: queue busy mean=…us max=…us  sent=…MB/call (N samples)
```

The tags say what the numbers are about and where they came from.
`RANK` is per rank and exists to expose imbalance between them; `TOTAL` is
rank 0's aggregate and exists to price the collective as a whole. `host` means
a host clock, `dev` means GPU kernel timestamps -- the `dev` lines appear only
under `GPU_MP_PROFILING=DEVICE` or `ALL`.

One prefill and one decode step apart: `OV_GPU_MP_PROFILING=ALL OV_GPU_MP_DUMP_PERIOD=1`. The
report of inference 1 is the prefill (payload in MiB), the following ones are decode steps (KiB);
the payload mean tells them apart again after a new prompt. A collective's device time is read when
its recording runs again, so the `dev` lines of a report are about an earlier inference, which they
name (`of the calls handed over in inferences 1..1` in the report of inference 2 is the prefill).
The CSV's `call` is the same inference numbered from 0.

Field semantics:

- **ph1** — the call rendezvous: waiting for the other ranks to arrive. Includes
  the staging check before it.
- **ph2** — everything from leaving the rendezvous to having handed the work over.
- **late / arrived_last / arrival spread** — how far behind the first arrival
  this rank was, and how often it was the last one in. The group moves at the
  speed of the last rank, on every collective of every token.
- **segment** — model work between leaving one collective and reaching the
  next. This is where the arrival skew is built, which is why its extremes are
  kept rather than just the mean.
- **staging check** — checking, and on growth reallocating, this rank's own
  staging before the rendezvous. Near zero once the largest payload was seen.
- **record** — laying down this rank's command lists, with the count in
  brackets. Rare, but every miss lands in time to first token.
- **evt_wait / blocked** — waiting for the previous splice of this same list to
  finish. `blocked` counts how often that wait actually had to block; anything
  but zero means the host has caught up with the device.
- **evt_reset** — clearing the completion event. Under `DEVICE` this also
  carries the kernel-timestamp query, which is the one measurable cost device
  profiling adds.
- **append** — the splice call itself.
- **rest** — ph2 minus everything above, i.e. what is not accounted for.
- **run-ahead** — how many splices this rank has handed over that the devices
  have not caught up with. This is what splicing buys; a mean near 1 means the
  host is not running ahead at all.
- **queue busy** — how long the collective occupied the rank's model
  queue, read off the completion event. This is the one part of the cost no
  host phase contains: the splice hands the work over and returns, so the
  copies, the reduce kernel and the waits on peers all happen after every host
  measurement has ended. `cid` names the collective responsible for the max.
- **between collectives** — device time spent on the model rather than on a
  collective, and the duty cycle that follows from it.
- **rebuilds / grows** — staging growths: `rebuilds` those of rank 0 in this report's window, `grows`
  those since the group was created (`grows` is the maximum over ranks, `allocations` the sum;
  `payload_capacity` the minimum).
  After the first prefill of a given max-shape this should stop moving. With
  `fixed` non-zero (`MP_COMMUNICATION_BUFFER_SIZE`) the staging never grows.
- **chunked** — allreduces split because the fixed staging could not hold
  them, on rank 0; only printed when there were any. Chunks run one after the
  other on the devices, so many chunks per call show up as prefill time.
- **schedule** — which of the three schedules the recordings chose. `halving`
  is default-on and bounded by payload, so the split says whether that bound is
  anywhere near right. Counted per rank, so N ranks re-recording one collective
  shows up as N.
- **record breakdown** — divided by the number of recordings, not calls:
  `drain` is the queue drain before a reset, `append` the command building,
  `close` the `zeCommandListClose`. Summed over all ranks.
- **gather** — the vocabulary gather, kept out of the averages above because it
  is sized by the vocabulary rather than the hidden dimension.

## Tests

Each layer ([ARCHITECTURE.md § Layers](ARCHITECTURE.md#layers)) is tested where it lives: the MP plugin's two binaries under `tests/`
test the transformations and the plugin and name no device; the collective contract is a shared
suite every device plugin runs for itself; the GPU's collectives have their
own suites in intel_gpu.

### `ov_mp_unit_tests`

| Suite                                     | What it covers                                                                                                                          | Needs GPUs |
|-------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------|------------|
| `TPAnnotationsTest`                       | `tp_shard` / `tp_role`: set twice, serialization, rank ranges (even, fused segments, refused when not whole or not even)              | no         |
| `TPAnalyzerTest`                          | The analysis of the synthetic blocks: roles, geometry, bias, LM head, KV-cache variables, refusals, tied embeddings                     | no         |
| `TPShardingVerifierTest`                  | The verifier's rules on hand-annotated graphs and its refusals, each with the error text                                               | no         |
| `TPRankPasses/*`                          | Rank models on 2/3/4 ranks: weights, collectives, KV-cache variables, PagedAttention head counts, fewer KV heads than ranks, fused projections | no |
| `TPRankWeightsTest`                       | The rank weights read off the analyzed model against the built rank models, the fewest devices that fit                                 | no         |
| `TPAnalyzerModels`                        | Real IRs listed in `OV_MP_TEST_MODELS` (paths separated by `:`): every rank model on 2 and 4 ranks; skipped without the variable      | no         |

### `ov_mp_func_tests`

The MP plugin end to end. The rank devices are of type `OV_MP_TEST_DEVICE`
(`GPU` when unset), the first ones `available_devices` lists; backend names and
support reasons come from the device plugin's own queries
(`tests/functional/rank_devices.hpp`).

| Suite                     | What it covers                                                                                                                           |
|---------------------------|------------------------------------------------------------------------------------------------------------------------------------------|
| `TP/TPAccuracyTest`       | Compiles the same synthetic block on one rank device and on MP, feeds both the same input and compares outputs.                          |
|                           | Parametrized over world size {2, 3, 4} and precision {f16, f32};                                                                         |
|                           | Precision is pinned on both sides, because left alone the GPU picks f16 and one ULP there is the same magnitude as a real sharding error |
| `TPPagedAttentionTest`    | PagedAttention path at world size 2 through `ov::plugin_managed_cache`: offered only for PA models, the model-level group,                |
|                           | allocate/reallocate/deallocate, available memory following the allocation, a failed reallocation keeping the cache, cache ports          |
|                           | refused, no inference without a cache; prefill and two-step accuracy against a single device (requests created before and after the    |
|                           | allocation, a reallocation in between), copy_blocks and zero_blocks checked through decode numerics                                    |
| `MPSerializationTest`     | export/import round-trip, cache entries per topology and per rank property, foreign and truncated blobs, an import asking for another parallelism, weightless caching |
| `MPDeviceNameTest`        | The device name and the config, refused before any device is touched: too few devices, mixed types, empty entries, several streams, linear attention, the parallelism missing, not supported or unknown |
| `MPDevicePropertiesTest`  | Properties reaching the ranks, the device plugin's refusals with its reasons and the backends it has, weights that do not fit a nearly full device, the named backend, host tensors of the MP context, two MP models over the same devices |
| `MPOptionsTest`, `MPOptionsOnDevicesTest` | The listed options, the parallelism as a caching property and set on the plugin, the timeout validation, a fixed staging and input staging end to end, `reset_state`; with MP debug caps the unsharded LM head and the sharding-state dump |

### The collective contract: `MPCollectiveContractTest` (shared)

`src/tests/functional/plugin/shared/{include,src}/behavior/mp/collective_contract.*`:
what a device plugin taking MP ranks guarantees and the op contract, driven through the
`ov::mp::internal` properties only -- MP contexts from `create_context()`,
hand-sharded rank models with `TPAllReduce` / `TPGather`, no MP plugin. A
device plugin that wants to take MP ranks instantiates it with its device type
and world sizes; intel_gpu does in
`tests/functional/shared_tests_instances/behavior/mp/collective_contract.cpp`
(`ov_gpu_func_tests`, `smoke_MP/MPCollectiveContractTest.*`, 2-4 ranks). What
a device may or may not support (MAX / MIN, other groups, the gather, several
ranks on one device) is checked as "computed exactly or refused".

What a device plugin taking MP ranks guarantees, in the order of the test file:

| Area                 | The device plugin                                                                                                       |
|----------------------|-------------------------------------------------------------------------------------------------------------------------|
| MP context creation  | creates an MP context from the contract parameters without waiting for the other ranks, and rejects a wrong device, an unknown backend, an unknown parameter or a missing group |
| Compile and import   | compiles and imports rank models with the context; a collective needs an MP context and the context's rank and world size |
| Binding              | binds collectives only through the context: the MP parameters are not a compile config                                 |
| Collective ops       | runs the ops as their contract says: AllReduce within tolerance and bitwise equal on all ranks, other reduce ops and groups exact or refused, ids unique, ranks at different collectives fail the call, the gather on the root or refused, graph order over many inferences |
| Queries              | answers `MP_COMMUNICATION_BACKENDS` / `MP_COMMUNICATION_SUPPORT` without throwing, consistently with what the contexts accept; a refusal names the backend asked for |
| Channels             | refuses a model whose streams do not fit the context's channels                                                        |
| Timeout              | times out the setup and a call the peers never join, and keeps the group failed afterwards                             |
| Host tensors         | reads host tensors of any rank's context on every rank                                                                 |
| Constants            | takes constants that are views of a host buffer as copies, never reading the buffer in place after compilation         |
| Device tensors       | reads and writes the rank's own device tensors in place                                                                |
| Memory accounting    | counts the collectives' memory in `MP_DEVICE_MEMORY` before the first inference, and bounds it: a message larger than a fixed staging is still reduced exactly |
| Caches               | reports through `MP_CACHE_GROUPS` of a compiled rank model the cache inputs it reads, the tokens per block and the bytes of a block; nothing for a model without caches |

### intel_gpu (built with `ENABLE_MP`)

| Binary / suite                            | What it covers                                                                                                                          | Needs GPUs |
|-------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------|------------|
| `ov_gpu_unit_tests` `TPCollectivesTest`   | AllReduce and gather correctness on f16/bf16/f32 with the model's `tp_allreduce.cl`; one f32 rounding per step; all ranks bitwise equal; recording reuse across shifting pointers, sizes and dtypes; scratch growth; chunking through a fixed staging; in-place operation; | yes, >=2   |
|                                           | allocation churn; wider worlds; ring and halving agreeing on the same payload and the ceiling where one flips to the other;             |            |
|                                           | the spliced path matching the blocking one; timeout, abort and watchdog behaviour                                                       |            |
| `ov_gpu_func_tests` `GPUMPContextTest`    | What the GPU adds to the contract: the `L0_P2P` backend, `GPU_MP_*` options as context parameters, its limits (one channel, one model per channel, SUM only, group 0 only), ranks disagreeing on the staging size, `memory_statistics`, and its messages (a refused context lists the backends the devices have) | yes, >=2 |

The unit suites need no device at all; the others skip when the machine has
fewer devices than the world size they ask for.

### Running them

The binaries are built into `bin/intel64/<CONFIG>`; the MP ones register with
CTest under the `MP` label:

```bash
cmake --build . --target ov_mp_unit_tests ov_mp_func_tests ov_gpu_unit_tests ov_gpu_func_tests -j$(nproc)
ctest -L MP
```

CTest runs each binary whole, which is needed for a sanity check and
useless for chasing one failure. For that, run the executables directly and
narrow with the usual gtest flags:

```bash
cd bin/intel64/Release

./ov_mp_unit_tests --gtest_list_tests
./ov_mp_unit_tests --gtest_filter='TPRankPasses*:-*Fused*'
OV_MP_TEST_MODELS=/path/a.xml:/path/b.xml ./ov_mp_unit_tests --gtest_filter='TPAnalyzerModels*'
./ov_gpu_unit_tests --gtest_filter='TPCollectivesTest.*'
./ov_gpu_unit_tests --gtest_filter='TPCollectivesTest.RingAndHalvingAgree'
./ov_gpu_func_tests --gtest_filter='*MPCollectiveContractTest*:*GPUMPContextTest*'

# Parametrized suites carry the parameter in the name: world2/3/4, f16/f32, ranks=2/3/4.
./ov_mp_func_tests --gtest_filter='*world4*'
./ov_mp_func_tests --gtest_filter='TP/TPAccuracyTest.*/world2_f16'

# Chasing something intermittent:
./ov_mp_func_tests --gtest_filter='*world4*' --gtest_repeat=20 --gtest_break_on_failure
```

Do not run the unit and the functional binaries in one command: a crashed
collective may leave the devices in a state the next binary inherits.

The binaries are set up differently, which matters when a run fails to
start at all:

- `ov_mp_unit_tests` links the transformations library `openvino_mp_transformations` --
  the plugin is a MODULE and exports nothing -- so it never loads
  `libopenvino_mp_plugin.so`.
- `ov_gpu_unit_tests` links the intel_gpu runtime statically and talks to
  Level Zero and OpenCL directly; `TPCollectivesTest` is in it only in a
  build with `ENABLE_MP` on the Level Zero runtime.
- `ov_mp_func_tests` goes through `ov::Core` and needs `openvino_mp_plugin`
  and the rank devices' plugin present and registered.
- `ov_gpu_func_tests` has the MP suites only in a build with `ENABLE_MP`.

## Level Zero Pitfalls

### Copies must be enqueued on the source device

`zeCommandListAppendMemoryCopy` has to go on the command list of the
device that **owns the source memory**. Enqueue it on the destination
device's list and the driver reports `ZE_RESULT_SUCCESS` while silently
transferring nothing. This is why every peer copy in
`tp_allreduce_recorder.cpp` is recorded onto the sending rank's list,
never the receiving one. A collective that returns stale data with no
error anywhere is almost always this rule being violated.

### One shared context spans every device

Cross-device copies and events only work when the USM allocations and
the event pool come from a single `ze_context` created over all
participating devices (`zeContextCreateEx`). intel_gpu creates it once per
device list (`acquire_shared_context` in `mp_l0_shared_context.cpp`) and
every rank context of the group sits on it.

### Topology cost

A gather/scatter through one coordinating rank costs `2*(N-1)*bytes`
over that rank's link, so that rank becomes the bottleneck from
N >= 3. The ring reduce-scatter + all-gather costs `2*(N-1)/N * bytes`
per rank -- the bandwidth optimum, approaching `2*bytes` as N grows and
never concentrating on one link. Recursive halving moves exactly the same
bytes in fewer steps, which is why it wins on small payloads and loses on
large ones, where both partners of a pair contend for the same link.

## Debugging Recipes

### "The recording is redone on every call"

Symptom: `record breakdown: records=N` climbs with the call count.

A rank's recording survives while its signature (`TPAllReduceRecorder::Signature`) holds: its
own input and output addresses, the driver's allocation ids for them, its
kernel, `n`, `dtype`, the chunk size, and the staging addresses and id of
every rank. Each rank checks and re-records only its own.

- **Addresses shift every call.** intel_gpu reallocates network buffers between
  inferences. Compare `sig` against `m_sig[parity]` in `TPAllReduceRecorder::run()` to see
  which field moved.
- **Allocation ids shift while addresses stay.** That is the case the ids exist
  for: a freed buffer reallocated at the same address. Re-recording is correct
  here, not waste -- it is what clears the stale residency.
- **A staging grew.** `grows` in the report counts that. It should stop
  moving after the first prefill of a given maximum shape.

### "Hang on the second inference"

Almost always `zeMemFree` or `zeCommandListReset` on resources still in flight.
These places guard it; if you add a path that frees or resets L0 resources,
put the same guard at the top of it:

- `TPRecording::~TPRecording` waits for its in-flight splices before
  destroying its lists and events, and leaks them if they never finish.
- `TPRecording::reset` drains the rank's fallback queue before
  `zeCommandListReset`.
- On the spliced path the model queue is not ours to drain, so a recorder
  resets a list only after the completion event of its previous splice has
  been consumed.
- `GroupState::ensure_staging` waits for the rank's last splice before it
  frees the old staging.

If the hang is on the device rather than the host, the watchdog turns it into
an abort after `MP_COMMUNICATION_TIMEOUT_MS` and names the rank and the stage.

### "A collective produces zeros or NaNs"

Find it first. `OV_GPU_VALIDATE_OUTPUT_BUFFER=1` (the GPU plugin's own option) checks the output of
every primitive of every rank, the `tp_allreduce` ones included, for inf / NaN and names the first
one; `OV_GPU_MP_TP_VALIDATE_ALLREDUCE_OUTPUT=1` compares a checksum of every AllReduce output across the
ranks -- they must be bit-identical -- and names the collective and the call where they differ
(`[GPU][MP][CHECK] AllReduce output differs across ranks: <name> (collective 24, call 0): r0=0x.. r1=0x..`,
the first 20, then a count at the end: `[GPU][MP][CHECK] AllReduce outputs compared across 4 ranks: 98304
calls, 0 differ`). Both drain the queue at every check, so the run is many times slower: use them
to find the collective, not to time anything.

The tensors themselves come from the GPU plugin's dump, which works on every rank: with
`OV_GPU_DUMP_TENSORS_PATH=<dir>/`, `OV_GPU_DUMP_LAYER_NAMES="tpallreduce:tp_allreduce/<projection name>"`
(`tpgather:tp_gather/<projection name>` for a gather)
and `OV_GPU_DUMP_ITERATIONS=<n>` every rank writes the collective's input (`src0`, its partial sum) and
output (`dst0`, the sum). The ranks' files differ by their network id, in rank order
(`program1_network1_*` is rank 0, `program3_network2_*` rank 1 on two ranks).

In order of frequency:

1. **Memcpy enqueued on the wrong rank's list.** L0 silently drops transfers
   when the source device is not the one issuing the copy. Every peer copy has
   to be recorded on the *sending* rank's list; check `record_pair`,
   `record_ring` and `record_halving` in `tp_allreduce_recorder.cpp`.
2. **Cross-device wait on a non-timestamp pool.** The Intel L0 driver has
   shipped versions where an event wait across devices only resolves reliably
   when the pool carries `ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP`. The N=2 pool
   sets it unconditionally; do not remove it as part of "cleanup".
3. **An event reused without a reset.** Every event has exactly one waiter, and
   the recordings clear the ones they consumed. Adding a waiter without adding
   the matching reset leaves the event signalled for the next instance.
4. **Unaligned chunk boundaries.** The reduce kernel loads and stores through
   `vload8` / `vstore8`, which need the base pointer aligned to the vector
   width; an offset that is not corrupts a handful of elements at the head of
   a chunk. `ring_chunk` and `halving_mid` snap to `kRingAlignElems` for this
   reason, `pair_stride` aligns the second pair staging set, and the tail past
   the last whole vector is handled by a scalar loop.
5. **A peer copy into another rank's model buffer.** Results differ between
   identical runs, rarely (a token flips near an argmax tie). Allreduce peers
   may write staging only; the owning rank copies into its output. The gather
   is the one exception: peers write the root's output, and only after
   waiting for the root's `ready`, signalled from the root's queue at the
   gather, one plain copy per row (a region copy left stale bytes on the root). Check with 10+
   processes x 5 iterations on four ranks and compare output hashes; a
   difference that disappears with `OV_GPU_MP_FORCE_SYNC_COLLECTIVE` points here.

### "The collective costs more than it should"

Read the report before changing anything:

- **`late` and `arrived_last` dominate.** The ranks are not arriving together,
  and the group moves at the speed of the last one. Look at `segment` -- the
  model work between collectives -- rather than at the collective itself.
- **`run-ahead` mean near 1.** The host is not running ahead, so splicing is
  buying nothing and every collective is paying its full latency. Check whether
  `GPU_MP_FORCE_SYNC_COLLECTIVE` is set or the splice extension is missing.
- **`blocked` non-zero in `evt_wait`.** The host has caught up with the devices;
  the collective is genuinely the bottleneck rather than the dispatch.
- **`queue busy` high with low `effective GB/s`.** The window includes the
  reduce kernel and the waits on peers, so a low figure usually means waiting,
  not slow links. Compare `between collectives` to see the duty cycle.
- **`schedule` shows ring where halving was expected.** Either the world size
  is not a power of two, or the payload is over `GPU_MP_TP_HALVING_MAX_BYTES`.

## Adding a New Sharding Pattern

The analysis is **structural**, not name-driven: each block pass is a MatcherPass (or anchors on
an attention op and walks from it) and annotates what it recognizes; names are read only for the
log. An architecture with unusual layer naming works as-is; one with an unusual pattern needs a
block pass, and usually nothing else, because it is built from op types that already have
verifier rules.

To support a new pattern:

1. Add a block pass next to the existing ones (`attention_blocks.cpp`, `mlp_blocks.cpp`) and
   register it in `TPLayerAnalyzer`. Annotate with the helpers of `block_utils.hpp`:
   `annotate_projection` (role, weight chain, column-parallel bias), `annotate_shape_input`
   (shape constants: a split size, the lengths or bounds of a fused split), `annotate_chain`.
   Choose the segments' units so that every rank gets whole heads / groups.
2. Run the verifier on the new block (it runs inside the analyzer). If it names an op type
   without a rule, add the rule to `verifier.cpp` with a unit test of both a proof and a refusal.
   `OV_MP_TP_DUMP_SHARDING_STATES` shows how the states travel up to the node it stops at.
3. Add the block to `BlockConfig` in `tests/common/tp_test_models.hpp`, a rank-model test in
   `tests/unit/rank_passes_test.cpp`, and a GPU accuracy test in
   `tests/functional/accuracy_test.cpp` -- the only test that shows the numbers are right.

## Adding a New Collective Op

The plugin defines exactly two ops, `TPAllReduce` and `TPGather`, and
both are inserted by `TPInsertCollectives`. To add a third:

1. Declare it in a file of its own, `src/common/transformations/include/ov_ops/tp_my_op.hpp`
   (source in `src/common/transformations/src/ov_ops/tp_my_op.cpp`), and list
   both in the `sources.cmake` next to them.
2. Inherit `ov::op::util::MPCollectiveBase`, declare with
   `OPENVINO_OP("TPMyOp", "ie_internal_opset", ov::op::util::MPCollectiveBase)`.
3. Implement constructors, `validate_and_infer_types`,
   `clone_with_new_inputs`, `visit_attributes`, each method under
   `INTERNAL_OP_SCOPE`. The two existing ops are good templates. Test it in
   `src/core/tests/type_prop/` and `src/core/tests/visitors/op/`.
4. Add a primitive in `src/plugins/intel_gpu/src/graph/` and its impl in
   `src/plugins/intel_gpu/src/graph/impls/ocl_v2/tp/`. Keep the primitive POD:
   carry the op's `collective_id`, `rank` and `world_size` as attributes and
   call the collective through
   `instance.get_network().get_mp_channel()`. Teach `Graph::bind_collectives`
   (intel_gpu `graph.cpp`) about the new primitive, so its rank is checked
   and it is counted when the model is bound.
5. Register it from `src/plugins/intel_gpu/src/graph/registry/tp_*_impls.cpp`,
   alongside the two existing ones. There is no CPU fallback to register:
   without a shared L0 context the collective cannot run at all.
6. Give both the primitive and the impl `save`/`load`. A blob-restored impl is
   not rebuilt from its node, so without them every rank comes back as rank 0.

## Layout Conventions

- Headers under `include/mp/` belong to this plugin alone; nothing in
  intel_gpu includes them, and this plugin includes nothing of intel_gpu.
  Its public properties are the exception: they live with the other plugins'
  in `openvino/runtime/mp/properties.hpp`.
- Internal headers (e.g. `compiled_model.hpp`, `plugin.hpp`) stay in `src/`; the transformations library
  exports its own under `src/transformations/include/mp_transformations/`.
- What the two plugins share is the private collective contract in
  `src/inference/dev_api/openvino/runtime/mp/collective_contract.hpp` and the
  ops in `ov_ops/tp_all_reduce.hpp` and `ov_ops/tp_gather.hpp`. The communicator, the group state and
  the shared L0 context are internal to intel_gpu; its impls reach them
  through the network's `Channel`.

## Where Performance Lives

The obvious wins are already taken: the collective is spliced into the model's
own queue rather than run on a private one, every rank records and submits
independently instead of serializing behind rank 0, recordings survive across
calls, and the reduce kernel is vectorized. What is left, in order of
remaining headroom:

1. **Arrival skew.** The group moves at the speed of the last rank to arrive,
   on every collective. `late`, `arrived_last` and `segment` in the host report
   measure it. The skew is built in the model work *between* collectives, so
   the lever is there rather than in the collective.
2. **Sequence Parallel.** Replace AllReduce with ReduceScatter+AllGather around
   the layer norms, which parallelizes the replicated norms as well.
   A new block pass in the transformations and verifier rules for the scatter and gather.
3. **Recording ahead of time.** Recordings are currently laid down on the
   calling thread when the signature moves, which lands in time to first token.
   `record breakdown` prices it.

Before optimizing anything here, take a `HOST` profile and check that the
collective is actually the cost: on small models the replicated norms and the
per-call dispatch dominate, and tensor parallelism can be slower than a single
GPU outright.
