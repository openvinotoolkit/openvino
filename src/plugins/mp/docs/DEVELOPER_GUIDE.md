# Model Parallel plugin — Developer Guide

The terms used here are defined in [ARCHITECTURE.md § Terminology](ARCHITECTURE.md#terminology).

## Build

The plugin is built by default (`ENABLE_MP=ON`) and does not depend on a GPU
runtime. Its collectives, though, exist only in intel_gpu built on the Level
Zero runtime rather than the default OpenCL one:

```bash
cd openvino/build
cmake -DGPU_RT_TYPE=L0 ..
make -j$(nproc) openvino_mp_plugin openvino_intel_gpu_plugin
```

`GPU_RT_TYPE` defaults to `OCL`: such a build has the `MP` device too, but the
GPU plugin reports no communication backend, and compiling for `MP` fails with
its reason (`communication backend L0_P2P needs the Level Zero runtime
(GPU_RT_TYPE=ZE), this GPU plugin runs on OpenCL; communication backends
available for GPU.0,GPU.1: none`). `L0` is an alias for `ZE`; both work and are
normalized to `ZE`. `COMBINED` works too: the collectives run in its Level
Zero twin only, and the OpenCL twin refuses the same way.

intel_gpu builds its collectives independently of `ENABLE_MP`: the ops, the primitives
and their options on every runtime; the impls, the group infrastructure under
`src/runtime/ze/mp/` and the MP context only on Level Zero (`OV_GPU_WITH_ZE_RT`). Without
`ENABLE_INTEL_GPU` the MP plugin still builds, but no device plugin runs its collectives.

The build produces `bin/intel64/Release/libopenvino_mp_plugin.so`, registered as the
device `MP` (the list of plugins is fixed when OpenVINO is built).

Debug options exist only with the debug caps, which `-DENABLE_DEBUG_CAPS=ON` turns on: the MP plugin's
(`ENABLE_MP_DEBUG_CAPS`) and the collectives' (the debug `GPU_MP_*` ones, `ENABLE_GPU_DEBUG_CAPS`) follow
it, and `-DENABLE_MP_DEBUG_CAPS=OFF` or `-DENABLE_GPU_DEBUG_CAPS=OFF` leaves one of them out.

After a change to the collective contract, rebuild both plugins:

```bash
cmake --build . --target openvino_mp_plugin openvino_intel_gpu_plugin -j$(nproc)
```

## Source Layout

```
src/inference/include/openvino/runtime/mp/properties.hpp    ← public properties (ov::mp; Python: openvino.properties.mp)
src/inference/dev_api/openvino/runtime/mp/collective_contract.hpp  ← the private collective contract
src/core/dev_api/openvino/op/util/mp_collective_base.hpp    ← MPCollectiveBase, the base of the collective ops
src/core/dev_api/openvino/op/collective_{all_reduce,gather}.hpp  ← CollectiveAllReduce, CollectiveGather
                                                                   (sources in src/core/src/op/, shape inference
                                                                   in src/core/shape_inference/include/)

src/plugins/mp/
├── include/mp/
│   ├── options.inl                    ← the option table: defaults, validators, tiers
│   ├── internal_properties.hpp        ← keys of the internal, tuning and debug options
│   ├── mp_config.hpp                  ← MPConfig: typed getters, validation
│   ├── mp_debug.hpp                   ← logging macros (MP_LOG_*, MP_WARN_ALWAYS, MP_REPORT)
│   └── itt.hpp                        ← ITT domains ov::mp::plugin / ov::mp::inference
├── src/
│   ├── plugin.{hpp,cpp}               ← compile_model (the checks, the analysis once, the rank passes and
│   │                                    compilation per rank), import_model, the rank contexts, properties
│   ├── compiled_model.{hpp,cpp}       ← export_model, state plumbing, model-level ports
│   ├── infer_request.{hpp,cpp}        ← rank fan-out, input replication, outputs from rank 0
│   ├── rank_workers.hpp               ← the persistent worker thread per rank
│   ├── device_locks.hpp               ← process-wide per-device locks
│   ├── remote_context.{hpp,cpp}       ← the MP context: host tensors only
│   ├── cache_controller.{hpp,cpp}     ← ov::IAttentionCache: the paged-attention cache on every rank
│   ├── hsm_common.hpp                 ← the sections of the compiled blob and their content
│   ├── hsm_section_io.{hpp,cpp}       ← streams over HSM sections and tensors read from them
│   ├── hsm_writer_handler.{hpp,cpp}   ← export: adds the sections to the HSM container
│   ├── hsm_reader_handler.{hpp,cpp}   ← import: finds and checks the sections, reads the metadata
│   ├── mp_config.cpp                  ← device-name resolution and validation
│   ├── version.cpp
│   └── transformations/               ← static library openvino_mp_transformations
│       ├── include/mp_transformations/  ← analyzer (TPLayerAnalyzer, the block passes), annotations,
│       │                                  verifier, rank passes, rank weights
│       └── src/
│           ├── attention_blocks.cpp, mlp_blocks.cpp  ← the block passes
│           ├── block_utils.{hpp,cpp}  ← projection, weight-chain and shape-constant helpers
│           ├── annotations.cpp        ← tp_shard / tp_role, rank ranges
│           ├── analyzer.cpp           ← TPLayerAnalyzer
│           ├── verifier.cpp           ← TPShardingVerifier
│           ├── rank_passes.cpp        ← TPWeightShardingPass, TPInsertCollectives
│           ├── rank_weights.cpp       ← per-rank weight bytes for the memory check
│           └── itt.hpp                ← ITT domain ov::mp::tp::transforms
└── tests/
    ├── common/tp_test_models.hpp      ← synthetic blocks (BlockConfig), shared by the suites
    ├── unit/                          ← ov_mp_unit_tests (no device)
    ├── mock_device/                   ← ov_mp_mock_device: the mock rank devices MOCK.0-3 on the host
    └── functional/                    ← ov_mp_func_tests, the ranks on the mock rank devices

src/tests/functional/plugin/shared/{include,src}/behavior/mp/collective_contract.*  ← the contract suite

src/plugins/intel_gpu/                 (the collectives run on Level Zero only: OV_GPU_WITH_ZE_RT)
├── include/intel_gpu/primitives/tp_{allreduce,gather}.hpp  ← primitive descriptors
├── src/plugin/
│   ├── plugin.cpp                     ← create_mp_context, the MP_* queries of the contract
│   ├── graph.cpp                      ← Graph::bind_collectives: binds a model to the context's communicator
│   └── ops/tp_{allreduce,gather}.cpp  ← op → primitive
├── src/graph/
│   ├── tp_{allreduce,gather}.cpp, include/tp_{allreduce,gather}_inst.h  ← primitive instances
│   ├── registry/tp_{allreduce,gather}_impls.cpp  ← impl registration
│   └── impls/ocl_v2/
│       ├── tp_allreduce.cl            ← the reduction kernel (codegen reads .cl from the ocl_v2 root only)
│       └── tp/
│           ├── tp_allreduce.{hpp,cpp}           ← the AllReduce impl; builds the kernel with the model
│           ├── tp_allreduce_recorder.{hpp,cpp}  ← the schedules, their staging layout, chunking
│           ├── tp_gather.{hpp,cpp}              ← the Gather impl (no kernel)
│           ├── tp_gather_recorder.{hpp,cpp}     ← band copies into the root's output, the ready handshake
│           ├── tp_recording.{hpp,cpp}           ← an instance's command lists, completion events, splice
│           └── tp_common.hpp                    ← overflow-checked sizes, timestamps, the abort guard,
│                                                  the MP channel and the model queue of a network
├── src/runtime/mp/                    ← what the plugin and the graph see of a backend (every runtime)
│   ├── communicator.hpp               ← Communicator, Channel, CollectiveUse
│   └── communication_backend.{hpp,cpp} ← DeviceGroup, Backend, the registry: support queries, resolving AUTO
├── src/runtime/ze/mp/
│   ├── rank_communicator.{hpp,cpp}    ← RankCommunicator, Channel (L0_P2P): publish, connect, bind, group registry
│   ├── group_state.{hpp,cpp}          ← GroupState: rendezvous, staging, peer events, the rank queues of the
│   │                                    synchronous fallback, watchdog, profiling report
│   ├── l0_p2p_backend.{hpp,cpp}       ← the L0_P2P backend: its support check, communicator and options
│   ├── mp_l0_shared_context.{hpp,cpp} ← the shared ze_context and its cache
│   ├── collective_options.hpp         ← CollectiveOptions (GPU_MP_*)
│   └── mp_profiling.hpp               ← timers of the profiling report
└── tests/
    ├── unit/module_tests/ze/tp_collectives_test.cpp
    └── functional/mp/, functional/shared_tests_instances/behavior/mp/
```

## Tunables

Every knob is an option: of `include/mp/options.inl` for the MP plugin, of the `GPU_MP_*`
block of intel_gpu's `options.inl` for the collectives, which read theirs when a rank
context is created. Its environment variable is `OV_` plus its key; the tiers are in
[ARCHITECTURE.md § Options](ARCHITECTURE.md#options). The public properties are in
[USER_GUIDE.md § Configuration Properties](USER_GUIDE.md#configuration-properties);
the ones below are set through the environment. The MP plugin's own timings
(per-stage infer breakdown, per-rank time, dispatch) are ITT tasks, see below.

### Behaviour switches

Present in every build. They change what the plugin does, so a measurement
taken with one of them set does not describe a stock run.

| Environment variable           | Default  | Effect                                                                                                                                                                 |
|--------------------------------|----------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `OV_GPU_MP_TP_ENABLE_HALVING`     | `true`   | Recursive halving/doubling instead of the ring for small payloads on power-of-two world sizes. Turn off to compare the two schedules on the same payload.              |
| `OV_GPU_MP_TP_HALVING_MAX_BYTES`  | `262144` | Payload ceiling above which halving falls back to the ring. The `schedule of N recordings` line in the report says whether the current ceiling is anywhere near right. |
| `OV_MP_INPUT_STAGE_MAX_BYTES`  | `4096`   | Size ceiling for input staging: copying a user input into a host tensor of every rank's context (`create_host_tensor`), which the rank then reads directly. `0` hands every input to the ranks as it is. |
| `OV_MP_TP_DISABLE_LM_HEAD_SHARDING` | `false` | Leave the vocabulary projection whole on every rank, without the Gather; see [USER_GUIDE.md § Configuration Properties](USER_GUIDE.md#configuration-properties). Part of the cache key. |

### Diagnostics

Debug tier: present only in a build with the debug caps (see [Build](#build)).

| Environment variable          | Effect                                                                                                                                                      | When to enable                                       |
|-------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------|------------------------------------------------------|
| `OV_MP_VERBOSE=LOG_INFO`      | One-line summaries per compile: the analysis (blocks, geometry, collectives), rank contexts, and per rank its op count, MiB of constants and how its weights were cut (views into the original, copies and MiB copied). | First thing to reach for when something looks wrong. |
| `OV_VERBOSE=1`                | intel_gpu's log, the collectives' `[GPU][MP]` lines included: group set-up and whether the collectives are spliced into the model queues. `2` adds every staging allocation. | Together with the above.                             |
| `OV_GPU_MP_PROFILING=HOST`    | Host-side measurement of the collectives: rendezvous phases, per-phase splits per rank, record breakdown, staging, run-ahead depth.                          | The default choice when measuring.                   |
|                               | Leaves the execution schedule alone.                                                                                                                        |                                                      |
| `OV_GPU_MP_PROFILING=DEVICE`  | Device-side numbers: how long the collective owns the model queue, bytes moved, effective bandwidth, and what share of device time the collectives take.    | Only when the device-side numbers are the question.  |
|                               | Adds a kernel-timestamp query per collective, so host figures from such a run are not comparable with a HOST run -- which is why it does not print them.    |                                                      |
| `OV_GPU_MP_PROFILING=ALL`     | Both of the above.                                                                                                                                          |                                                      |
| `OV_GPU_MP_DUMP_PERIOD=N`     | Inferences per report of the collectives (an inference runs every collective of the model once). Each report covers only its own N inferences. Unset: one report per inference. | `1` to see a prefill and a decode step apart; larger to average a steady decode. |
| `OV_GPU_MP_DUMP_PROFILING_DATA_PATH=<dir>` | With `OV_GPU_MP_PROFILING` set: `mp_collectives_<N>ranks_<k>.csv`, a row per AllReduce call and rank -- `host` rows (HOST): schedule, bytes, how late the rank arrived, rendezvous and hand-over time; `device` rows (DEVICE): the queue time of the call's splice and the model's device time since the previous collective, read when the recording is reused (the last call of each collective has none). `collective` is the collective's id and `name` its primitive, `call` is the collective's call number, one per inference, so per-inference and per-rank sums are a group-by. | Stragglers, a step that is slower than the others, anything an average hides. HOST costs nothing measurable; ALL with the CSV adds a small per-token cost. |
| `OV_MP_TP_DUMP_SHARDING_STATES=<dir>` | `compile_model` writes `tp_sharding_states_<model>_<N>ranks.txt`: the blocks found, the linear layers left whole, then every node of the analyzed model that is split or annotated with its state (Split layout per rank, Partial, rank-dependent sizes), where the state comes from, and its `tp_role` / `tp_shard`. On a verification failure the states up to the failing node, then the error. | A model fails the verification, or a new block pass is being written. |
| `OV_GPU_MP_TP_VALIDATE_ALLREDUCE_OUTPUT=1` | After every AllReduce compares a checksum of each rank's output across the ranks and reports the calls that differ; drains the queue at every check. | The ranks should agree and do not, see ["A collective produces zeros or NaNs"](#a-collective-produces-zeros-or-nans). |

The analyzed model and the rank models before their device compilation are not an MP option: the pass
manager serializes them in every build, `OV_ENABLE_SERIALIZE_TRACING="TPLayerAnalyzer,TPInsertCollectives"` writes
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
| `ov::mp::inference` | `MP::infer` > `MP::set_rank_inputs`, `MP::run_ranks` > `MP::rank_infer` (on each rank's worker thread); `MP::state_reset` / `state_set` / `state_get` |
| `ov::mp::collective` (GPU) | per call on the rank's thread: `tp_allreduce_rendezvous`, `tp_allreduce_wait_previous_splice`, `tp_allreduce_record` (only when it re-records), `tp_allreduce_append` or `tp_allreduce_execute_sync`; `tp_gather_rendezvous`, `tp_gather_append`; `mp_communicator_connect`, `mp_staging_grow` |

Without VTune, the ITT API's reference collector logs every task: build
`thirdparty/ittapi/ittapi/src/ittnotify_refcol/itt_refcol_impl.c` as a shared library and set
`INTEL_LIBITTNOTIFY64=<lib>` (`INTEL_LIBITTNOTIFY_LOG_DIR=<dir>` for the log).

Both sides write every message whole, so lines of concurrently logging ranks do not interleave.
`OV_MP_LOG_TO_FILE=<file>` sends the plugin's messages and reports there instead of the standard
output; the collectives follow the GPU plugin's own `OV_GPU_LOG_TO_FILE=<file>`. Give the two
different files.

### Diagnostics that change the execution

Also debug-tier. Each one removes or replaces a part of the pipeline to price it;
two of them make the output wrong by construction.

| Environment variable                 | Effect                                                                                                                                                        |
|--------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `OV_GPU_MP_FORCE_SYNC_COLLECTIVE=1`  | Run the collectives on the synchronous fallback, the rank's own queue after a full drain, instead of splicing them into the model queue.                       |
|                                      | Results stay correct. Use it to measure what splicing buys.                                                                                                   |
| `OV_MP_TP_SHARD_ONLY=1`                 | **Wrong by construction.** Compile one rank's shard with every collective stripped, to measure the upper bound a rank could reach if communication were free. |
| `OV_GPU_MP_SKIP_COLLECTIVE=1`        | **Wrong by construction.** Return from every AllReduce and Gather without doing anything. The difference against a normal run is the whole cost of the collective.       |

Profile output anatomy (one block per `GPU_MP_DUMP_PERIOD` inferences, covering those inferences only;
per-call figures are divided by the window's AllReduce calls; every line also starts with intel_gpu's
`GPU_Debug: <file>:<line>:<function>: `, left out here):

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
[GPU][MP][TOTAL|host]   staging: payload_capacity=…MB total=…MB grows=… allocations=… stall=…ms fixed=…MB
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
- **totals / per-call** (`TOTAL|host`) — rank 0's sums and per-call means. Its ph2 is `splice`
  (from leaving the rendezvous until the work is handed over: the wait for the previous splice,
  `record` and the append) plus `tail` (from there until the call returns).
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
- **chunked** — AllReduces split because the fixed staging could not hold
  them, on rank 0; only printed when there were any. Chunks run one after the
  other on the devices, so many chunks per call show up as prefill time.
- **schedule** — which of the three schedules the recordings chose. `halving`
  is default-on and bounded by payload, so the split says whether that bound is
  anywhere near right. Counted per rank, so N ranks re-recording one collective
  shows up as N.
- **record breakdown** — divided by the number of recordings, not calls:
  `drain` is the queue drain before a reset, `append` the command building,
  `close` the `zeCommandListClose`. Summed over all ranks.
- **gather** — the vocabulary Gather, kept out of the averages above because it
  is sized by the vocabulary rather than the hidden dimension.

## Tests

Each layer ([ARCHITECTURE.md § Layers](ARCHITECTURE.md#layers)) is tested where it lives: the MP plugin's two binaries under `tests/`
test the transformations and the plugin, the plugin on mock rank devices on the host; the collective contract is a shared
suite every device plugin runs for itself; the GPU's collectives have their
own suites in intel_gpu. Whatever MP relies on in a device plugin is a guarantee of the contract and
is checked by that suite, so no device plugin's tests depend on MP.

### `ov_mp_unit_tests`

| Suite                                     | What it covers                                                                                                                          | Needs GPUs |
|-------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------|------------|
| `TPAnnotationsTest`                       | `tp_shard` / `tp_role`: set twice, serialization, rank ranges (even, fused segments, refused when not whole or not even)              | no         |
| `TPAnalyzerTest`, `TPAnalyzer/*`         | The analysis of the synthetic blocks: roles, geometry, bias, LM head (cut only as MatMul [-> Convert] -> Result), KV-cache variables, refusals, tied embeddings | no |
| `TPBlockUtilsTest`, `TPBlockUtils/*`     | Weights that do not span their block's features or are not 2D, a lower-rank decompression scale cut along the weight's axis            | no         |
| `TPShardingVerifierTest`, `TPShardingVerifier/TPShardingVerifierHeadSizeTest` | The verifier's rules on hand-annotated graphs and its refusals, each with the error text  | no         |
| `TPShardingVerifier/TPShardingVerifierRefusalTest` | The verifier's refusals, one graph each, naming the refused node and the rule                                                          | no         |
| `TPRankPasses/*`                          | Rank models on 2/3/4 ranks: weights, collectives, KV-cache variables, PagedAttention head counts, fewer KV heads than ranks, fused projections | no |
| `TPRankPassesNibbleTest`                  | A packed 4-bit weight cut where a rank's range starts or ends inside a byte                                                              | no         |
| `TPRankPassesWeightlessTest`              | The weightless-cache attribute of a rank's weight: moved to the rank's bytes on a view, dropped on a copy or a converted weight          | no         |
| `TPRankWeightsTest`                       | The rank weights read off the analyzed model against the built rank models, the fewest devices that fit                                 | no         |
| `TPAnalyzerModels/*`                      | Real IRs listed in `OV_MP_TEST_MODELS` (paths separated by `:`): every rank model, one case per model on 2 and on 4 ranks; no cases without the variable | no |
| `HsmOstreamSectionEncoderTest`, `HsmSectionStreamBufTest`, `HsmSectionTensorTest` | The HSM section streams and tensors of `src/hsm_section_io.{hpp,cpp}`: patching what was written, reads bounded by the section, views and copies | no |
| `HsmReaderHandlerTest`, `HsmReaderHandler/*` | A blob read back as untrusted input: corrupted metadata, sections missing, duplicated or inline, not exactly one runtime requirements section | no |
| `RankWorkersTest`                         | The rank threads: one per rank, every rank finishes a failed call, the lowest failing rank's error is rethrown, the pool runs again     | no         |

### `ov_mp_func_tests`

The MP plugin end to end, its ranks on the mock rank devices `MOCK.0` .. `MOCK.3` of
`tests/mock_device` (`ov_mp_mock_device`, built with `ENABLE_TEMPLATE` and `ENABLE_OV_IR_FRONTEND`): a device plugin of
the collective contract that runs the rank models on the reference interpreter of the TEMPLATE
plugin, the ranks as threads of one process, and the collectives replaced with mock ops that meet the
other ranks and compute with the core reference. It is registered through `mock_engine`
(`tests/functional/rank_devices.hpp`), so the binary needs no device and loads no other device
plugin. What a test needs from a device is set on the mock (`mock_device.hpp`): its memory, a
reason to refuse every device group, a device type without collectives. Each device runs one
inference at a time, like an in-order queue, so two MP models over the same devices deadlock
without the MP plugin's device locks. The mock meets the contract itself: `ov_mp_func_tests`
runs the contract suites on it (`MPMockDevice/*`).

| Suite                     | What it covers                                                                                                                           |
|---------------------------|------------------------------------------------------------------------------------------------------------------------------------------|
| `TP/TPAccuracy*`          | Compiles the same synthetic block on one rank device and on MP, feeds both the same input and compares outputs.                          |
|                           | Parametrized over world size {2, 3, 4}, in f32                                                                                           |
| `TPPagedAttentionTest`    | PagedAttention path at world size 2 through `ov::AttentionCache`: offered only for PA models, the model-level group,                      |
|                           | allocate/reallocate/deallocate, available memory following the allocation, a failed reallocation keeping the cache, cache ports          |
|                           | refused, no inference without a cache; prefill and two-step accuracy against a single device (requests created before and after the    |
|                           | allocation, a reallocation in between), copy_blocks and zero_blocks (blocks apart, out of order, twice) checked through decode numerics |
| `MPSerializationTest`, `MP/MPSerialization*` | export/import round-trip, cache entries per topology and per rank property, a cache entry loaded mapped and as a stream, foreign and truncated blobs, an import asking for another parallelism, weightless caching, a name too long for the blob refused on export |
| `MPDeviceNameTest`, `MP/MPDeviceName*` | The device name and the config, refused before any device is touched: too few devices, virtual or mixed types, empty entries, several streams, linear attention, the parallelism missing (and not reported until set), not supported or unknown |
| `MPDevicePropertiesTest`, `MP/MPDeviceProperties*` | Properties reaching the ranks, the device plugin's refusals with its reasons and the backends it has, devices it does not know, weights that do not fit the devices' memory and counted in the rank precision, a device plugin without collectives, the named backend, host tensors of the MP context, two MP models over the same devices |
| `MPOptionsTest`, `MPOptionsOnDevicesTest` | The listed options, the parallelism as a caching property and set on the plugin, the timeout validation, a fixed staging and the timeout reaching the rank contexts, input staging end to end, an output tensor the caller sets, `reset_state`, the request asynchronously with a callback, from two threads and past its compiled model and Core; with MP debug caps the unsharded LM head and the sharding-state dump |
| `MPMockDevice/*`          | The contract suites below on the mock, 2-4 ranks                                                                                         |

### The collective contract: `MPCollectiveContractTest` (shared)

`src/tests/functional/plugin/shared/{include,src}/behavior/mp/collective_contract.*`:
what a device plugin taking MP ranks guarantees and the op contract, driven through the
`ov::mp::internal` properties only -- MP contexts from `create_context()`,
hand-sharded rank models with `CollectiveAllReduce` / `CollectiveGather`, no MP plugin. Its
suites share the fixture `MPCollectiveContractBase`: `MPCollectiveContractTest` takes the device
type and the world size, `MPCollectiveContractPrecisionTest` the AllReduce's inference precision
as well (one the device does not list in `ov::device::capabilities` is skipped),
`MPCollectiveContractShapeTest` the shape of the Gather's inputs, and
`MPCollectiveContractRejectionTest` one of the refusals of `MPCollectiveContractRejectionTest::cases()`. A
device plugin that wants to take MP ranks instantiates them with its device type
and world sizes; intel_gpu does in
`tests/functional/shared_tests_instances/behavior/mp/collective_contract.cpp`
(`ov_gpu_func_tests`, `smoke_MP/MPCollectiveContract*`, 2-4 ranks), and so does
the mock rank device (`ov_mp_func_tests`, `MPMockDevice/*`), which registers itself in
the suites' Core through `MPCollectiveContractBase::core_setup()`. What
a device may or may not support (MAX / MIN, other groups, the Gather, several
ranks on one device) is checked as "computed exactly or refused". A refusal's message is the
device's own, so each one is checked next to its twin that differs only in what is refused and is
accepted.

What a device plugin taking MP ranks guarantees, in the order of the test file:

| Area                 | The device plugin                                                                                                       |
|----------------------|-------------------------------------------------------------------------------------------------------------------------|
| MP context creation  | creates an MP context from the contract parameters without waiting for the other ranks, and rejects a wrong device, an unknown backend (naming it and the valid ones), an unknown parameter or a missing group |
| Compile and import   | compiles and imports rank models with the context, also with a Gather and from a view of a larger buffer (with `caching_with_mmap`); a collective needs an MP context and the context's rank and world size |
| Binding              | binds collectives only through the context: the MP parameters are not a compile config                                 |
| Collective ops       | runs the ops as their contract says: AllReduce within tolerance and bitwise equal on all ranks, other reduce ops and groups exact or refused, ids unique, ranks at different collectives fail the call, the Gather on the root or refused, graph order over many inferences, a payload switching between small and large or growing to 16 MiB, inputs that are parts of a Split, a Slice or a Concat's input, two groups over the same devices taking turns |
| Queries              | lists the MP queries in its internal supported properties; answers `MP_COMMUNICATION_BACKENDS` / `MP_COMMUNICATION_SUPPORT` without throwing, consistently with what the contexts accept; a refusal names the backend asked for; a device named without an id is its default device; `ov::device::uuid` is one for all the names of a device and differs between devices (MP locks devices by it) |
| Channels             | refuses a model whose streams do not fit the context's channels                                                        |
| Timeout              | times out the setup and a call the peers never join, fails the peers of a rank that fails before a collective at once, and keeps the group failed afterwards |
| Host tensors         | reads host tensors of any rank's context on every rank                                                                 |
| Constants            | takes constants that are views of a host buffer as copies, never reading the buffer in place after compilation         |
| Device tensors       | reads and writes the rank's own device tensors in place; copies tensors of the context in blocks at offsets: from host, within one tensor, into a prefix of a bigger one |
| Memory accounting    | counts the collectives' memory and the tensors of the context in `MP_DEVICE_MEMORY` before the first inference, and bounds it: a payload larger than a fixed staging buffer is still reduced exactly |
| Caches               | reports through `MP_CACHE_GROUPS` of a compiled rank model the cache inputs it reads, the tokens per block and the bytes of a block; nothing for a model without caches; runs a rank's paged attention on caches allocated on its context, prefill and decode |
| Rank models          | keeps the states of a rank model per rank (read, set from host, reset); runs a row-parallel int4 projection with a residual while the sequence length changes |

### intel_gpu

| Binary / suite                            | What it covers                                                                                                                          | Needs GPUs |
|-------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------|------------|
| `ov_gpu_unit_tests` `TPCollectivesTest`, `TP/*` | AllReduce and Gather correctness on f16/bf16/f32 with the model's `tp_allreduce.cl`; one f32 rounding per step; all ranks bitwise equal; recording reuse across shifting pointers, sizes and dtypes; staging growth; chunking through a fixed staging; in-place operation; | yes, >=2   |
|                                           | allocation churn; wider worlds; ring and halving agreeing on the same payload and the ceiling where one flips to the other;             |            |
|                                           | the spliced path matching the blocking one; timeout, abort and watchdog behaviour; `TP/TPPrimitivesTest` on one GPU: the primitives in a graph | |
| `ov_gpu_func_tests` `GPUMPContextTest`    | What the GPU adds to the contract: the `L0_P2P` backend, `GPU_MP_*` options as context parameters, its limits (one channel, one model per channel, SUM only, group 0 only), ranks disagreeing on the staging size, `memory_statistics`, and its messages (a refused context lists the backends the devices have) | yes, >=2 |

`ov_mp_unit_tests` and `ov_mp_func_tests` need no device at all; the intel_gpu suites skip
when the machine has fewer devices than the world size they ask for.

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
./ov_gpu_unit_tests --gtest_filter='TP*'
./ov_gpu_unit_tests --gtest_filter='TP/TPCollectivesScheduleTest.RingAndHalvingAgree/*'
./ov_gpu_func_tests --gtest_filter='*MPCollectiveContract*:*GPUMPContextTest*'

# Parametrized suites carry the parameter in the name: world2/3/4, ranks=2/3/4.
./ov_mp_func_tests --gtest_filter='*world4*'
./ov_mp_func_tests --gtest_filter='TP/TPAccuracy*world2'

# Chasing something intermittent:
./ov_mp_func_tests --gtest_filter='*world4*' --gtest_repeat=20 --gtest_break_on_failure
```

The binaries are set up differently, which matters when a run fails to
start at all:

- `ov_mp_unit_tests` links the transformations library `openvino_mp_transformations` --
  the plugin is a MODULE and exports nothing -- so it never loads
  `libopenvino_mp_plugin.so`.
- `ov_gpu_unit_tests` links the intel_gpu runtime statically and talks to
  Level Zero and OpenCL directly; `TPCollectivesTest` and the `TP/*` suites are in it only in a
  build on the Level Zero runtime.
- `ov_mp_func_tests` goes through `ov::Core` and needs `openvino_mp_plugin`, `mock_engine`
  and the IR frontend; the mock rank devices are compiled into it.
- `ov_gpu_func_tests` always has the MP suites; on the OpenCL runtime they
  skip, and one test checks the plugin's reason.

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

## Debugging Recipes

### "The recording is redone on every call"

Symptom: `record breakdown: records=N` climbs with the call count.

A rank's recording survives while its signature (`TPAllReduceRecorder::Signature`, the fields in
[GPU_PLUGIN_COLLECTIVE_IMPLEMENTATION.md § Recordings](GPU_PLUGIN_COLLECTIVE_IMPLEMENTATION.md#recordings)) holds. Each rank checks and
re-records only its own.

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

- `TPRecording::~TPRecording` waits for its in-flight splices, and for the
  rank's own queue after a synchronous collective that timed out, before
  destroying its lists and events; it leaks them if they never finish, and the
  group then keeps its events, staging and queues.
- `TPRecording::reset` drains the rank's own queue before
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
`OV_GPU_DUMP_TENSORS_PATH=<dir>/`, `OV_GPU_DUMP_LAYER_NAMES="collectiveallreduce:tp_allreduce/<projection name>"`
(`collectivegather:tp_gather/<projection name>` for a Gather)
and `OV_GPU_DUMP_ITERATIONS=<n>` every rank writes the collective's input (`src0`, its partial sum) and
output (`dst0`, the sum). The ranks' files differ by their network id, in rank order
(`program1_network1_*` is rank 0, `program3_network2_*` rank 1 on two ranks).

In order of frequency:

1. **Memcpy enqueued on the wrong rank's list**, see
   [Copies must be enqueued on the source device](#copies-must-be-enqueued-on-the-source-device);
   check `record_pair`, `record_ring` and `record_halving` in `tp_allreduce_recorder.cpp`.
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
   identical runs, rarely (a token flips near an argmax tie). Only the Gather writes
   into another rank's buffer, behind the root's `ready` (see
   [GPU_PLUGIN_COLLECTIVE_IMPLEMENTATION.md § Gather](GPU_PLUGIN_COLLECTIVE_IMPLEMENTATION.md#gather)); an AllReduce writes peers'
   staging only. Check with 10+ processes x 5 iterations on four ranks and compare
   output hashes; a difference that disappears with `OV_GPU_MP_FORCE_SYNC_COLLECTIVE`
   points here.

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

The analysis is **structural**, not name-driven: each block pass finds its blocks by a pattern
(or by the attention op, walking from it) and annotates what it recognizes; names are read only for the
log. An architecture with unusual layer naming works as-is; one with an unusual pattern needs a
block pass, and usually nothing else, because it is built from op types that already have
verifier rules.

To support a new pattern:

1. Add a block pass next to the existing ones (`attention_blocks.cpp`, `mlp_blocks.cpp`) and
   register it in `TPLayerAnalyzer`. A block pass derives from `TPBlockPass`, a `ModelPass`,
   because its annotations reach well past the node it finds the block by; it opens
   `run_on_model` with `RUN_ON_MODEL_SCOPE(<pass>)`, visits the top-level graph in graph order
   and returns true when it annotated a block. Document the matched block and what each part
   gets in the header, as the existing passes do. A new source file goes into the list in
   `src/transformations/CMakeLists.txt`. Annotate with the helpers of `block_utils.hpp`:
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

The plugin defines exactly two ops, `CollectiveAllReduce` and `CollectiveGather`, and
both are inserted by `TPInsertCollectives`. To add a third:

1. Declare it in a file of its own, `src/core/dev_api/openvino/op/collective_my_op.hpp`, with its source in
   `src/core/src/op/collective_my_op.cpp` and its `shape_infer` in
   `src/core/shape_inference/include/collective_my_op_shape_inference.hpp`; list them in
   `src/core/dev_api/dev_headers.cmake`, `src/core/src/sources.cmake` and
   `src/core/shape_inference/CMakeLists.txt`.
2. Inherit `ov::op::util::MPCollectiveBase`, declare with
   `OPENVINO_OP("CollectiveMyOp", "ie_internal_opset", ov::op::util::MPCollectiveBase)` and export with
   `OPENVINO_API`.
3. Implement constructors, `validate_and_infer_types` (the base's, then `shape_infer`),
   `clone_with_new_inputs`, `visit_attributes` (the base's, then the op's own), each method under
   `OV_OP_SCOPE`. The two existing ops are good templates. Test it in
   `src/core/tests/type_prop/` and `src/core/tests/visitors/op/`, listing the tests
   in `type_prop/sources.cmake` and `visitors/sources.cmake`.
   Give it a reference for the mock rank device: an `ov::reference` function, an existing one where it fits
   (`CollectiveGather` uses `concat`), a new one tested in `src/core/tests/reference/collective.cpp`. Then teach
   the mock's `CollectiveOp` (`src/plugins/mp/tests/mock_device/collectives.cpp`: `unsupported`,
   `bind_collectives`, `CollectiveOp::compute`) and its import (`read_blob` in `compiled_model.cpp`) the op.
4. In intel_gpu: a primitive descriptor in `include/intel_gpu/primitives/`, its instance in
   `src/graph/` (with `include/<name>_inst.h`), its impl in `src/graph/impls/ocl_v2/tp/`, and
   the op → primitive translation in `src/plugin/ops/` with its `REGISTER_FACTORY` in
   `primitives_list.hpp`; list the new sources in intel_gpu's `sources.cmake`,
   `src/graph/sources.cmake` and `src/graph/impls/ocl_v2/sources.cmake`.
   Keep the primitive POD: carry the op's `collective_id`, `group_rank` and `group_size` as
   attributes (`collective_id`, `rank` and `world_size`, which the binding checks against the context, as
   `tp_allreduce` does), compute the output layout with the op's `shape_infer` as `tp_gather` does, and
   call the collective through `instance.get_network().get_mp_channel()`.
   Teach `Graph::bind_collectives` (`src/plugin/graph.cpp`) about the new primitive, so
   its rank is checked and it is counted when the model is bound.
5. Register the impl from `src/graph/registry/tp_*_impls.cpp` under `#ifdef OV_GPU_WITH_ZE_RT`,
   as the two existing ones do (their impl sources are guarded the same way), and the
   primitive with `REGISTER_IMPLS` in `registry.hpp`. There is no CPU fallback to register:
   without a shared L0 context the collective cannot run at all.
6. Give both the primitive and the impl `save`/`load`. A blob-restored impl is
   not rebuilt from its node, so without them every rank comes back as rank 0.

## Layout Conventions

- Headers under `include/mp/` belong to this plugin alone; nothing in
  intel_gpu includes them, and this plugin includes nothing of intel_gpu.
  Its public properties are the exception: they live with the other plugins'
  in `openvino/runtime/mp/properties.hpp`.
- Internal headers (e.g. `compiled_model.hpp`, `plugin.hpp`) stay in `src/`; the transformations library
  exports its own under `src/transformations/include/mp_transformations/`. Of OpenVINO's libraries
  the plugin links `openvino::runtime::dev` and that library only.
- The two plugins meet only in OpenVINO's own libraries, so each can be rebuilt on its own: at the
  private collective contract in
  `src/inference/dev_api/openvino/runtime/mp/collective_contract.hpp` and the
  ops in `openvino/op/collective_all_reduce.hpp` and `openvino/op/collective_gather.hpp`. The communicator, the group state and
  the shared L0 context are internal to intel_gpu; its impls reach them
  through the network's `Channel`.

## Where Performance Lives

The obvious wins are already taken: the collective is spliced into the model
queue rather than run on the rank's own one, every rank records and submits
independently instead of serializing behind rank 0, recordings survive across
calls, and the reduce kernel is vectorized. What is left, in order of
remaining headroom:

1. **Arrival skew.** The group moves at the speed of the last rank to arrive,
   on every collective. `late`, `arrived_last` and `segment` in the host report
   measure it. The skew is built in the model work *between* collectives, so
   the lever is there rather than in the collective.
2. **Sequence Parallel.** Replace AllReduce with ReduceScatter+AllGather around
   the layer norms, which parallelizes the replicated norms as well.
   A new block pass in the transformations and verifier rules for the ReduceScatter and AllGather.
3. **Recording ahead of time.** Recordings are currently laid down on the
   calling thread when the signature moves, which lands in time to first token.
   `record breakdown` prices it.

Before optimizing anything here, take a `HOST` profile and check that the
collective is actually the cost.
