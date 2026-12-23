# intel_gpu: Collectives of the Model Parallel plugin

How the GPU plugin implements the private collective contract
(`openvino/runtime/mp/collective_contract.hpp`) the MP plugin relies on: the MP
context of a rank, the communication backend, the binding of rank models and
the device-side `CollectiveAllReduce` and `CollectiveGather`. The MP plugin
depends on none of it; its architecture is in [ARCHITECTURE.md](ARCHITECTURE.md),
the terms used here in [ARCHITECTURE.md § Terminology](ARCHITECTURE.md#terminology).

## Component Map

```
intel_gpu, per rank (src/plugins/intel_gpu/src/runtime/ze/mp/)
RemoteContextImpl (MP context)
  ├── RankCommunicator                 this rank's end; publishes its setup payload
  │     │                              at creation, connects at the first bind
  │     ├── MPL0SharedContext          one ze_context over all N devices, cached
  │     │                              per device list; the rank's device and
  │     │                              engine sit on it
  │     └── GroupState                 the collective group's resources, one per
  │           │                        collective group in the process, shared by every rank
  │           ├── Mailbox                    call rendezvous, slots[2][N]
  │           ├── EventSet[2], GatherEvents[2] peer events, one set per call parity
  │           ├── Staging[N]                 device-USM staging, owned per rank
  │           ├── queue per rank             the synchronous fallback
  │           └── watchdog thread            started on the first collective; polls the
  │                                          splices the recordings register, and
  │                                          after an abort keeps releasing the waits
  └── network (per compiled model)     holds a Channel: group state + rank
        └── tp_allreduce / tp_gather impl, per primitive instance
              └── recorder                 command lists[2], completion events[2],
                                         signature[2], the schedules
```

During `infer()`:

```
a rank's graph reaches a CollectiveAllReduce or CollectiveGather node
intel_gpu impl → its recorder, over that network's MP Channel
    ↓ GroupState::begin_allreduce / begin_gather (call rendezvous)
    ↓ record if stale, splice into the model queue
```

The files of every component: [DEVELOPER_GUIDE.md § Source Layout](DEVELOPER_GUIDE.md#source-layout).

## Device-side Collectives

The collectives run on USM-device memory across the devices of one shared L0
context. Every rank records and submits its own commands; no rank drives the
others. The work is split in two:

- `GroupState` holds the group's resources: the call rendezvous, every rank's
  staging, the events the ranks signal each other, a queue per rank for the
  synchronous fallback, failure handling and the watchdog. It knows nothing of
  schedules. The first rank model bound to an MP context creates it, the other
  ranks find it through the process registry.
- The recorders of the `tp_allreduce` and `tp_gather` impls own everything
  that runs over those resources: the schedules, the command lists, their
  completion events and the signatures they were recorded from, one set per
  primitive instance. A recorder registers its completion events with the
  group, which polls them (watchdog) and waits for the rank's last one before
  moving its staging.

The group makes every collective's lists and completion events when it is
created, and a recorder takes its set over on first use. Creating them takes time for every
collective and rank, which would otherwise land on the first inference.

### Per-rank state

For every rank, the group creates:
- A compute queue on the compute ordinal, used only by the synchronous
  fallback. There is no separate copy queue: the copies and the reduce kernel
  share one command list per collective.
- The GPU timer period and timestamp mask, read once, used to turn kernel
  timestamps into nanoseconds.

Nothing here builds kernels. The reduction kernel (`tp_allreduce.cl`,
f16/bf16/f32) belongs to the compiled model: the `ocl::tp_allreduce` impl
builds it through the GPU kernel pipeline with the rest of the model, so it is
stored in the cache blob and `import_model()` does not rebuild it. The kernel
widens both operands to f32, adds them and rounds once to the element type, so
every reduction step is one f32 addition; the recorder launches it in
`append_reduce()` (argument order and 8 elements per work item).

### Recordings

Every rank counts its AllReduce calls and its Gather calls separately; the
parity of that count picks one of a recorder's two command lists, one of two
staging halves and one of two event sets. Two, because a rank that has left a
collective may reach the next one while a neighbour is still executing the
previous instance, and peers write into each other's staging: the recording
being laid down and the one still running must not share a command list, an
event or a byte of staging. Gathers keep their own count because a Gather
does not order the peers against each other (each waits only for the root):
counted together with the AllReduces, an AllReduce on one side
of a Gather could share a parity with the AllReduce on the other side while the
first is still running.

Per parity a recorder keeps the signature its list was recorded from. A rank's
commands depend only on its own buffers and kernel, the call's shape, and where
the peers it writes to have their staging, so each rank checks and re-records
its own recording alone; nothing waits for rank 0.

| Part of the signature             | Why it is there                                 |
|-----------------------------------|-------------------------------------------------|
| `in`, `out`                       | this rank's addresses baked into the recording  |
| `in_id`, `out_id`                 | the driver's allocation ids for those addresses |
| `kernel`                          | this rank's reduction kernel                    |
| `n`, `dtype`                      | payload shape                                   |
| `chunk_elems`, `halving`          | how the payload is split and which schedule each chunk takes |
| `staging[2][N]`, `staging_ids[N]` | every rank's two staging halves, as published in the mailbox |
| Gather: `rows`, `slice_elems`, `root_out`, `root_out_id` | the slice shape and the root's output the bands go to |

The allocation ids are not redundant. intel_gpu frees and reallocates network
buffers between inferences, and a new allocation landing on an old address used
to make the signature check report a hit; the next submit then walked a
destroyed `GraphicsAllocation`. Comparing the driver's id alongside the address
catches that.

A recording is reused whenever its signature still holds, which is the
overwhelming majority of calls.

### Staging

One device-USM allocation per rank, owned by that rank, shared by every
collective and split into two equal halves, one per call parity. The recorder
says how large a half has to be for its schedule; the group only allocates. A
rank publishes the address, half size and allocation id of its staging with
every call.

By default the staging is sized for the largest payload the rank has seen, so
it grows on its own: before it frees the old allocation it
waits for its own last splice, which itself waited for every peer write into
that staging, and peers cannot write the new one before they have read its
address in the rendezvous. Recordings that still point at the old staging see
the id change in their signature. Prefill makes this large: hidden size x prompt length x
element size on every rank, allocated during the first long prompt, after the KV cache took its
share.

With `MP_COMMUNICATION_BUFFER_SIZE` the staging has that size, rounded down
to a multiple of 512 bytes, and is allocated once by `create_context()`, before any model is
compiled; the ranks check at the first bind that they agree on it. A payload
whose staging does not fit a half is split into chunks of equal size (the last
may be shorter), each a complete AllReduce with its own call number, so the
chunks alternate staging halves and event sets exactly like separate calls.
All chunks go into the one recording, separated by barriers, behind one call
rendezvous: the barrier gives a chunk the same ordering a call has after the
previous call in the in-order queue. Chunks never take halving, whose staging
is larger than the ring's, so the last, shorter chunk fits whenever the others
do. Chunking does not change a bit on two ranks; on more, the ring sums an
element in an order that depends on where the chunk boundaries fall, so the
result differs from the unchunked one in rounding, deterministically.

Three other ways to run the chunks were measured against this one: a call per chunk re-recording
the two lists (each chunk waits for the device to finish the chunk two before it, which lengthens
the time to first token), a call per chunk with a list per chunk created on first use (the
creation lands on the first prompt), and the same lists made with the group (a longer model
load, and the chunk count has to be known in advance). Mutable command lists cannot
retarget memory copies, which every transfer here is. The single recording
matched or beat all of them everywhere and costs nothing on the first prompt.

What chunking costs in itself is device time: the chunks run one after the
other, each with every step's cross-device round trip. The cost grows with the number of chunks
and of ranks; on two ranks it is negligible.

A rank's staging, grown or fixed, is counted as `usm_device` in the engine of
the rank's MP context from the first bind on, and `ov::intel_gpu::memory_statistics`
sums every live engine of a device -- default, user and MP contexts alike -- so
total device memory minus that figure is what the process has left on the
device (other processes are not seen), e.g. for sizing a KV cache.

- N=2: one payload-sized region per half, aligned to 256 bytes.
- Ring / halving (N>2): `N` chunk slots per half, so concurrent steps never
  share a slot. Halving lays one region per scatter step and one per gather
  step over the same space, sized from the collective's own payload.

No AllReduce schedule writes into a peer's model buffers: peers write staging
only, and each rank delivers into its own output. Remote writes into a buffer
the receiving rank's own kernels had just written were measured to lose against
them now and then (the halving gather used to do this, and an occasional decode run produced a
different token). The Gather does write into
the root's output, but only behind a handshake with the root's queue (see
"Gather").

### Executing a collective

```
every rank
  |
  | grow own staging if the payload does not fit (AllReduce, no fixed size)
  |
  | call rendezvous: publish {seq, kind, collective_id, n, dtype, rows or
  |   chunks, own staging (AllReduce) or the root's output (Gather)} into
  |   mailbox slots[seq & 1][rank]; the last arrival releases the others.
  |   A mismatch in seq, kind, id or shape aborts the group and throws.
  |
  | record own commands if this rank's signature moved
  |
  | splice: zeCommandListImmediateAppendCommandListsExp into the queue
  |         intel_gpu already runs the model on, then return
  |
  └── no exit barrier: the alternating slots, command lists, staging halves
      and event sets make one unnecessary
```

A mailbox slot set is rewritten only at call `k + 2`, which a rank reaches
after the rendezvous of `k + 1`, i.e. after every peer has published `k + 1`
and therefore read the slots of `k`.

The splice is what makes the collective asynchronous: the queue is in-order,
so the recording lands after whatever produced `in_dev` and before whatever
reads `out_dev`, and the host goes on dispatching the rest of the model while
the devices work through it. The only host wait is for the *previous* splice of
the same command list, which the extension forbids re-appending while in
flight; with two buffers alternating, that has normally long finished.

Without the splice extension, or under `GPU_MP_FORCE_SYNC_COLLECTIVE`, the
collective runs on the rank's own queue and the call blocks until the queue
drains: the synchronous fallback.

The impl returns no event of its own: the stream is in-order, so whatever
reads the output is queued behind the splice. Only a network output gets a
marker (`enqueue_marker`) that completes with the collective.

Because nothing on the host waits for the device any more, a rank that dies
would hang the group with no deadline to catch it. A watchdog thread, started
on the first collective, polls the completion events the recordings
registered and aborts the group if nothing advances within
`MP_COMMUNICATION_TIMEOUT_MS`. Every abort, whoever declares it, signals from
the host every event a device waits for -- peer events and Gather ready events
-- so the waiting queues drain, and the watchdog repeats that
every 10 ms until the group goes away: a peer may still hand over a collective
it entered before the abort, and every recording resets the events it has waited
on. With a timeout of 0 the watchdog only does the latter. Completion events
are left to the devices: a recording reuses or destroys its lists only once
they have finished, and a host waiting for one gives up when the group aborts.
Lists that do not finish within the timeout -- a splice, or a synchronous
collective whose queue is still running after it timed out -- are leaked, and
the group then keeps its events, staging, queues and the shared context until
the process ends.
What the queues produced is garbage, so the inference that ran into it throws
once its stream has drained (`Graph::throw_if_collectives_failed()` in
`SyncInferRequest::wait()`), every later collective throws at once, and binding
another model to the group fails.

A rank whose inference throws outside a collective -- out of device memory
before the next AllReduce, say -- aborts the group itself
(`SyncInferRequest::infer()` through `Graph::abort_collectives()`): a peer
waiting for it at the call rendezvous fails at once with its reason, instead of
after the timeout, or never with a timeout of 0.

### Schedules

The schedule is chosen per recording from the world size and the payload:

| Schedule          | When                                                    | Steps       | Per-rank traffic   |
|-------------------|---------------------------------------------------------|-------------|--------------------|
| pair              | `N == 2`                                                | 1 exchange  | one payload        |
| recursive halving | `N` a power of two and payload ≤ `GPU_MP_TP_HALVING_MAX_BYTES` | `2·log2(N)` | `2·(N-1)/N·S` |
| ring              | otherwise                                               | `2·(N-1)`   | `2·(N-1)/N·S`     |

Halving and the ring move the same bytes; what halving buys is fewer steps and
fewer round trips, which is what decode-sized payloads are made of. At prompt
sizes it loses, because both partners of a pair push across the same link at
once while the ring spreads the traffic one way around the loop — hence the
payload ceiling. There is no star schedule: a gather and scatter through one
coordinating rank moves `2·(N-1)·S` over that rank's link, which becomes the
bottleneck from `N = 3`, while the ring's `2·(N-1)/N·S` per rank is the
bandwidth optimum and never concentrates on one link.

Source-side enqueue is mandatory throughout: a peer-pull memcpy silently
transfers zeros on the validated driver.

### Gather

The Gather collects every rank's `rows x slice` matrix as a column band of
rank 0's output. The root publishes the output's address and allocation id in
the rendezvous, and every rank copies its band straight there: one plain copy
per row. A region copy did the same in one command, but left the first bytes
of a band row stale on the root about once in 500 calls (contract conformance stress,
0 in 9000 with a copy per row). The Gather has no staging.

A peer may write the root's output only once the root's queue has reached the
Gather. Before that, the memory pool may still have the same memory under an
earlier primitive the root is running: that primitive would overwrite the bands
or take them for its own data, and dirty cache lines the root holds over the
memory could be written back over them. So, per parity:

- the root copies its own band, puts a barrier behind it and signals `ready[r]`
  for every peer; the signal has device scope, so the root's writes are
  flushed by then;
- rank `r` waits for `ready[r]`, resets it, copies its band and signals
  `ev[r]` through a barrier, so the reset is complete as well;
- the root waits for every `ev[r]` and resets them; the rest of the root's
  model is queued behind that wait.

`ready` is created unsignalled. The root signals `ready[r]` of a parity again
only from its next recording of that parity, which its in-order queue runs
after the previous one has seen `ev[r]`, i.e. after rank `r` cleared `ready[r]`.

A test that holds the root's queue back with a long copy and then writes over
the output before each Gather corrupts the bands every time without `ready`.
In the LLM the Gather writes the logits, a network output the pool does not
hand to anything else, which is why no model run showed it. The handshake costs
one more cross-device signal per Gather; decode measured the same as with a
staging for the Gather and as without the handshake.

## intel_gpu Integration

The collectives live in intel_gpu and are built with it, with or without the
MP plugin: two OCL primitives, `tp_allreduce` and `tp_gather`, implementing
the in-graph `CollectiveAllReduce` and `CollectiveGather` ops, and the communicator under
`src/runtime/ze/mp/`. Their impls and the communicator exist only on the Level
Zero runtime (`OV_GPU_WITH_ZE_RT`), so only there can an MP context be created;
the plugin and the graph
reach the communicator through the backend-neutral interface in
`src/runtime/mp/communicator.hpp`, and choose and create it through the backend
registry in `src/runtime/mp/communication_backend.hpp`. The MP plugin reaches
them through the private collective contract only.

### MP context

`create_context()` with `ov::mp::internal::device_group` and
`ov::mp::internal::groups` (group 0, this rank's `IExchange` endpoint) builds
the context of one rank:
- the device-group L0 context over every device of the group, created once
  per device list and shared by every rank's context in the process;
- a remote context whose device and engine sit on that shared context;
- this rank's `RankCommunicator`, which allocates the rank's fixed staging if
  `MP_COMMUNICATION_BUFFER_SIZE` is set, publishes its setup payload
  (header, process id, a process-unique communicator id, the staging size)
  and returns without waiting.

Other accepted parameters: `MP_COMMUNICATION_BUFFER_SIZE`,
`MP_COMMUNICATION_TIMEOUT_MS`, `DEVICE_ID` and the `GPU_MP_*` options.
`L0_P2P` refuses `MP_CHANNELS` other than 1;
any other parameter is an error.

### Communication backends

A backend is a name the GPU plugin owns; today there is one, `L0_P2P` (peer
copies between the devices of one Level Zero context). The names each device
plugin offers, with what they need, are listed for users in section
"Communication Backends" of the [User Guide](USER_GUIDE.md#communication-backends).
`L0_P2P` serves a device
group if every device appears once, all share a Level Zero driver, and
`zeDeviceCanAccessPeer` holds for every ordered pair. Two queries answer for a
device group (argument `MP_DEVICE_GROUP`) without throwing:

- `MP_COMMUNICATION_BACKENDS`: the names that serve the group, in the
  order `AUTO` prefers them; empty if none does.
- `MP_COMMUNICATION_SUPPORT` (optional argument
  `MP_COMMUNICATION_BACKEND`, default `AUTO`): empty if the backend
  serves the group, otherwise why not -- a device pair without peer access, a
  device listed twice, an unknown device, or an unknown name
  (`Unknown communication backend "L0"`).

Whoever refuses a group adds the names that would serve it: the MP plugin
appends `MP_COMMUNICATION_BACKENDS` to the reason it got
(`; communication backends available for GPU.0,GPU.1: L0_P2P`, or `none`).
`create_context()` runs the same check to resolve the group's backend (`AUTO`
becomes the first supported name) and fails with that reason and the same list. The resolved
name goes into the setup payload, and every rank checks at the first bind that
all resolved the same. It is also put into the configuration of every model
compiled or imported with the context (`GPU_MP_COMMUNICATION_BACKEND`), where the
collective implementations accept only their own backend.

### Binding

`compile_model()` and `import_model()` with an MP context bind every stream
graph of the model to the context's communicator (`Graph::build`):
- every collective's rank and world size must match the context, and the ids
  must be unique within the model;
- the first binding collects the setup payloads, checks them, and finds or creates
  the group state (`GroupState`) in a process registry keyed by the rank-0
  communicator id; every rank model must have the same number of collectives;
- one model per channel at a time, and one channel per context, so a second
  stream fails the compilation;
- a model with collectives compiled for an ordinary context fails the
  compilation;
- the L0_P2P backend forces the in-order queue, since its collectives run in
  the model queue; an explicit out-of-order request fails.

The network then holds a `Channel` (group state + rank).

### Primitives

Both primitives:
- Have `is_cpu() == false`, which forces intel_gpu to allocate inputs and
  outputs in `usm_device`. This is required for cross-PCIe peer copies.
- During `execute()`, read the `collective_id` carried by the primitive
  (the op's id, set by whoever inserted the collectives and the same on
  every rank; the GPU plugin only compares it across the ranks and assumes
  no order or density) and run their recorder over the network's
  `Channel` with the model queue, so the recording is spliced
  there. The recorder's lists and events belong to the primitive instance; a
  cloned impl starts without them. Because the primitive stores only PODs, it
  serializes cleanly, and an imported model is bound the same way as a
  compiled one.

There is no CPU fallback: the collective needs a shared L0 context spanning
every rank's device, and without one the compilation fails rather than
silently degrading.

### Device memory

`MP_DEVICE_MEMORY` (RO, argument `DEVICE_ID`) answers
`ov::mp::internal::DeviceMemory{total, used, max_allocation}` for one device:
`max_global_mem_size`, the device's memory in use by every engine of the
process (`usm_device` + `cl_mem`, plus `usm_host` on an integrated GPU) and
`max_alloc_mem_size`. The MP plugin sizes the paged-attention cache from it
without reading GPU properties.

### Cache groups

`MP_CACHE_GROUPS` (RO, on a compiled model) answers the paged-attention cache
of the rank model as the GPU lays it out: the inputs its `paged_attention`
primitives read as key and value cache, in port order, with their names,
layers, precisions and shapes, the tokens per block its kernels use (16, or 256
with XAttention) and the bytes of one block. A model without paged attention
answers an empty list. The MP plugin builds the model-level cache from it
without knowing the GPU's layout.

## Lifetime and Threading

- Each rank's intel_gpu compiled model holds its MP context, the context owns
  the rank's `RankCommunicator`, and the communicators share the group's
  `GroupState` and the `MPL0SharedContext` through `std::shared_ptr`. Every
  recorder holds the group too, so the staging and events its lists name
  outlive it; a recorder waits for its last splice, and for its rank's own queue
  after a synchronous collective that timed out, before destroying its lists.
  The shared context outlives the group, and every rank's device and
  engine, because each of them holds it. The MP `CompiledModel` holds no Level
  Zero state of its own.
- Inside `GroupState::begin_allreduce` and `begin_gather`, ranks meet at
  a call rendezvous (a mailbox over a `std::condition_variable`, slots
  alternating by call parity). There is no record gate and no exit barrier.

## Options

The collectives are tuned in the GPU plugin, which runs them: `GPU_MP_*`
options in a separate block of intel_gpu's `options.inl` (debug ones need the
GPU debug caps). They are read when an MP
context is created, from the device configuration, the context parameters and
the environment (`OV_GPU_MP_*`). `GPU_MP_TP_HALVING_MAX_BYTES` and
`GPU_MP_TP_ENABLE_HALVING` are named under schedules, `GPU_MP_FORCE_SYNC_COLLECTIVE`
under execution. Every option with its default: [DEVELOPER_GUIDE.md § Tunables](DEVELOPER_GUIDE.md#tunables).
