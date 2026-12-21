# Megakernel model path of the NPU plugin

The megakernel path runs a language model on the NPU from a **package of prebuilt whole-model kernels** instead of an
`ov::Model` that the NPU compiler partitions and compiles. A package holds one decode kernel, one prefill kernel, the
weights and a `model.json` that describes them. One launch of a kernel is one step of the model.

It is an optional part of the NPU plugin: `ENABLE_INTEL_NPU_MEGAKERNEL` (default `OFF`). Status: draft, validated on
one platform (PTL, NPU5010) with a dozen models through GenAI (see [Validation](#validation)).

## Selecting the path

`Plugin::compile_model` takes this path when the compile properties contain `MEGAKERNEL_PACKAGE`, a package directory.
The check comes before NPUW: GenAI sets `NPU_USE_NPUW` and `NPUW_LLM` for every LLM on the NPU, so the property is the
only reliable switch. The `ov::Model` that is passed in only has to state the ports of a stateful LLM (below); its
graph is not compiled.

```cpp
ov::AnyMap props{{"MEGAKERNEL_PACKAGE", "path/to/package"}};
auto compiled = core.compile_model(model, "NPU", props);
```

`NPU_TURBO=YES` in the same properties compiles the kernel graphs with turbo. Without it a Nano v5 prefill of 1K
tokens takes about 25% longer, so set it for performance.

## Build

| | |
|---|---|
| `ENABLE_INTEL_NPU_MEGAKERNEL` | Builds `src/plugin/megakernel/` into the plugin. Default `OFF`. |
| NPU compiler | One that accepts the private property `NPU_MAX_COMPILER_BARRIERS` (see [Launch](#launch)). |

## Architecture

```mermaid
flowchart TB
    GenAI["GenAI StatefulLLMPipeline / ov::InferRequest"] --> CM
    subgraph plugin["NPU plugin (src/plugin/megakernel)"]
        CM["CompiledModel<br/>ports, GenAI properties"] --> PKG["Package<br/>manifest, kernels, weights, scratch,<br/>launch mutex, unsafe flag"]
        IR["InferRequest<br/>ports, rewind"] --> SES["Session<br/>position, KV pool, state"]
        SES --> TC["PerBufferContract<br/>tables, config words,<br/>status, logits"]
        SES --> KV["KvPool + PageDirectory<br/>paged KV cache"]
        SES --> GL["GraphLaunch"]
        PKG --> GD["GraphDevice / GraphKernel"]
    end
    CM -. creates .-> IR
    GL --> NPU["NPU: one launch per step"]
    GD --> NPU
```

| Part | File | Role |
|---|---|---|
| `CompiledModel` | `compiled_model.*` | Loads the package, checks the ports, answers the properties GenAI reads. |
| `InferRequest` | `infer_request.*` | Maps `input_ids` and `attention_mask` to a position and tokens, returns the last token's logits, exposes the KV cache as one resettable state. |
| `Package` | `package/package.*` | A package loaded on the device: manifest, compiled kernels, weights (one arena per weight file), shared scratch. Shared by the requests of a compiled model. The package's files (text files, the weight index and the weight files) are read in `package/package_files.*`. |
| `Session` | `session.*` | One conversation: its KV cache, the state the kernels address, its position. Launches one kernel at a time under the package's lock and takes itself out of use when a launch fails. |
| `StepPlanner` | `step_planner.*` | What the model's pipeline asks of the launches, with no knowledge of a kernel's memory: which kernel a launch takes (`decode_alt`) and what the long-rope switch (`long_rope`) keeps. Host-tested. |
| `PerBufferContract` | `contracts/per_buffer/` | The kernel contract of model.json version 2 (below). The only place that knows how such a kernel finds its memory and how a step is asked for and read back. |
| `ArenaContract` | `contracts/arena/` | The kernel contract of model.json version 3 (the arena launch): the step words, the session's State and Io, the input buffers. The package writes the tables and the Args once (`Package::writeArenas`). |
| `KvPool`, `PageDirectory` | `contracts/kv_pool.hpp`, `contracts/kv_directory.hpp` | The memory of a paged KV cache, and the directory the kernels find its pages through. |
| `GraphDevice`, `GraphKernel`, `GraphLaunch` | `device/graph_device.hpp` | The device as the path uses it. The NPU implementation is in `device/npu_device.*` (it launches kernels built for the launch ABI `compiler_list_v1`, `device/launch_abi.hpp`); everything above it runs on any implementation (the unit tests use one on the host). |
| `Manifest` | `manifest/manifest.*` | A strict `model.json` reader (nlohmann/json): whatever the plugin cannot run is refused by the field's name. `parseManifest` runs one parser per section of the file: `target.cpp` (target, status, limits), `resources.cpp` (resources, pools, tables), `pipeline.cpp`, `kernel.cpp` (kernels) and `package_section.cpp` (weights, package files); they share `parse.hpp` and the JSON readers of `json_reader.hpp`. |
| `PrebuiltKernel` | `device/kernel_op.hpp` | The one-op graph around a kernel that the NPU compiler compiles. |

One step of the model:

```mermaid
sequenceDiagram
    participant G as GenAI
    participant R as InferRequest
    participant S as Session
    participant C as PerBufferContract
    participant K as KvPool
    participant N as NPU
    G->>R: infer() (input_ids, attention_mask)
    R->>R: position = mask length - tokens
    alt position < session position
        R->>S: seek(position) (paged state only)
    end
    R->>S: process(tokens)
    S->>K: ensure(pages up to position + n)
    S->>C: prepare (tokens, config words)
    S->>N: launch decode (1 token) or prefill kernel
    S->>C: verifyStatus, readLogits
    R-->>G: logits [1, 1, vocab]
```

## Package

A package directory contains:

| File | |
|---|---|
| `model.json` | The manifest: format `npudsl-model`, version 2 or 3. A version-1 package is upgraded in place, kernels and weights untouched, by `python -m eng.models_e2e.common.bindings upgrade <package>` of the npu_dsl repository; version 3 is written by `arena_manifest` there (`plugin_package --layout arenas`) and needs kernels exported with `--set launch_layout=arenas` (the ELF's `npudsl-layout` tag). |
| `npu<device id>_<kernel>.elf` | The decode and the prefill kernel. |
| the index file and the weight files | One file of the weights no layer owns, and the files of `package.layers`; the index lists every tensor with its file, offset and size. Offsets are aligned as the manifest says; the files must end where the index ends. |

The manifest states, among others:

- `target`: device key, tiles, SHAVEs per tile, `cmx_budget_bytes` (the CMX the kernels were planned with) and
  `first_kernel_barrier` (**required**, see [Launch](#launch)).
- `status`: the layout of the per-SHAVE status area the kernels write, and optionally the code of a SHAVE that ran out
  of CMX (`cmx_error`).
- `limits`: vocabulary, longest context, logits rows.
- `resources`: what the kernels' tables point at. A `weight` is a tensor of a weight file (`file`, `tensor`); a `state`
  is memory of the session, zero at the start, that cannot be rewound (`rewind: none`) or is a ring of `length` positions
  read through a `window` (`rewind: ring`); a `page_directory` is the directory of a paged KV cache whose pages the
  session adds. A layer that shares the KV cache of an earlier one is two table words that point at one resource.
- `pools`: the pages of the paged KV cache (`kv`): positions per page, most pages, bytes of K and of V of a page.
- `tables`: per table parameter its words: zero, then `init` ([word, value]: kind ids, header words), then at each of
  `addresses` ([word, resource]) the 64-bit device address of the resource, low word first. The exporter writes them;
  the plugin knows no layer, kind or column.
- `pipeline`: `prefill_kv_only` (the prefill kernel only fills the state and returns no logits; a Gemma4 prefill stops
  after the last layer that writes a cache, a package without shared state can set it too), `decode_alt` (a decode step from position `from` on runs another kernel,
  `stage`) and `long_rope` (a sequence longer than `from` tokens reads the global `table` from the package file `file`:
  the keys are cached after RoPE, so the long table applies from the first position; a request knows its length up
  front and switches before its first token, a conversation that grows past it runs the tokens it holds again, in
  launches of at most the token buffer).
- `kernels`: the decode and the prefill kernel (and the `decode_alt` stage), each with its config block fields and its
  parameters. A kernel that takes `input:inputs_embeds` instead of `input:input_ids` makes the model take `inputs_embeds` (text only).
- `package`: the index, the globals file and the other weight files.

Scope today: a decode and a prefill kernel (and a decode stage), batch 1, state that is paged, flat or a ring. A model
whose manifest uses only what is listed here needs no change of the plugin; anything else (a positional state, other
kernels, a staged or one-shot pipeline, a drafter, a partial logits head, pipeline options the plugin does not know) is
refused with the name of the field.

## Kernel contract: tables and named buffers

The full protocol, with the layer table, the KV directory and the step protocol worked through for Qwen3-4B, is in
[PROTOCOL.md](PROTOCOL.md).

A model step is one launch. The weights and the state of every layer are addressed through **tables** the manifest gives
word for word (for the DSL kernels a layer table: a row per layer, its kind id and the device address of every weight
and state of the layer; or a table per kind of layer). Every other parameter is a named buffer; a `const` parameter is
a buffer of one 16-bit value (`fill_u16`, f16 1.0 for the kernels' `ones`).

- Parameters of a launch, in order: the config block, then the manifest's parameters (tables, globals, scratch, const,
  io), then the status area.
- The config block carries the step through binds: `position`, `token` (decode) or `n_tokens` (prefill),
  `want_logits`, plus constants of the build (the layer count among them).
- A step of one token goes to the decode kernel, a longer one to the prefill kernel; a request is one launch, however
  long (the prefill kernel's token buffer holds `max_seq` tokens; the manifest says so or is refused). A launch that
  runs 60 s hangs the device: the kernels are to split long prompts themselves, until then that is a known limit.
  When the prefill kernel only
  fills the state and returns no logits (`prefill_kv_only`), the last token of a step that has the logits goes through
  decode.
- After a launch every SHAVE's status must be the manifest's `ok`; the first `model_vocab` logits go to the output port as the
  kernel wrote them (`logits` is f32 and final, the DSL's `--set logits_f32=1`: a Gemma4 kernel applies its soft cap; a package that declares f16 logits or
  `pipeline.logit_softcap` is refused) after a check that each is finite. A package with a padded
  head says so (`limits.model_vocab` < `limits.vocab`); the rows past `model_vocab` are not read, and the model's logits
  port must be exactly `model_vocab` wide.
- A paged KV cache grows as the context does: the pages of every directory are added, zeroed when added, and the
  kernels find them through the directory. A state is allocated whole; two table words that point at one resource share
  it. A paged cache can be rewound to any position the session holds (chat history); a ring while no later
  position overwrote the window before it; any other state cannot. A new conversation zeroes the state and starts at
  position 0.

## Launch

Each kernel is compiled **once**, by the NPU compiler, into a one-op graph around the prebuilt ELF (an `ExternalKernel`:
`PREBUILT`, DMA, tiling `REPEATED`, a CMX scratch of `cmx_budget_bytes`). The kernel's launch ABI is `compiler_list_v1` (`device/launch_abi.hpp`; the DSL's `runtime/contract/launch_abi.hpp`): the graph has one input, the **launch list** (a count and the device address of every parameter: the config block, the layer table, the weights, the shared scratch, the token buffer, the logits, the status area), and one output, a fence the kernel does not touch; the kernel's entry builds its parameters from the list. A graph tensor of an `ExternalKernel` is reached by DMA only (measured on PTL 5010: a SHAVE that loads from or stores to the address the compiler gives for one faults), so the buffers the kernel reads and writes directly cannot be graph tensors. A launch writes the list and runs the infer request of that graph. An ELF carries the string `npudsl-launch-abi:compiler_list_v1`; one without it is refused.

- **Barriers.** The kernels program hardware barriers themselves, so the compiler has to leave them alone. The plugin
  passes the private property `NPU_MAX_COMPILER_BARRIERS=N` to the compiler, where `N` is `target.first_kernel_barrier`
  of the manifest: the compiler uses barriers `0..N-1`, the kernels the rest. Without it the barrier-programming DMA
  over-fills the barrier FIFO and the inference ends in `ZE_RESULT_ERROR_DEVICE_LOST` on NPU50XX. A package without the
  field is refused when it is loaded.
- **Memory.** Device memory is host memory the NPU can address (host tensors of the plugin's remote context); the plugin
  keeps each allocation's device address.
- **Concurrency.** The scratch is shared, so the launches of all requests of a compiled model take turns. If a launch
  ends with its completion unknown, the package is marked unsafe and no request may launch again.

## GenAI compatibility

| | |
|---|---|
| Ports of the `ov::Model` | Inputs `input_ids` (or `inputs_embeds`, `f32` or `f16`, for a package whose kernels take embeddings: text only, `position_ids` must be the consecutive positions, no visual inputs) and `attention_mask` (`i64`, batch 1), output `logits`. Other ports (`position_ids`, `beam_idx`) are allowed and ignored. A package whose kernels take more of the model's inputs per token (`input:<port>`, [PROTOCOL.md](PROTOCOL.md) section 5.4) needs those ports in the model too. |
| Compiled-model properties | `EXECUTION_DEVICES` is `NPU`; `NPUW_LLM_MAX_PROMPT_LEN` (longest context less 512) and `NPUW_LLM_MIN_RESPONSE_LEN` (512) bound the KV cache for `StatefulLLMPipeline`. GenAI takes the longest prompt from its own `MAX_PROMPT_LEN` property (default 1024): set it for long prompts. |
| VLMPipeline | The language model of a `VLMPipeline` takes `inputs_embeds` from the embedding models, which GenAI places on AUTO on the NPU: pass the package as `MODEL_PROPERTIES={"language_model": {"MEGAKERNEL_PACKAGE": ...}}` and build with the AUTO plugin. Pictures are not supported. |
| State | One state, `megakernel_kv`; `reset_state()` starts the next conversation. |
| Not implemented | `export_model`, `set_property` on a compiled model, batch above 1, profiling info. |

## Failure handling

A request that cannot be run is refused before anything is launched and does not change the session (wrong position,
token outside the vocabulary, a step that does not fit the token buffer or the context). After a launch that threw, a
SHAVE that did not report success, or a non-finite logit, the session is **poisoned**: it must be recreated, `reset()` is
refused. A launch whose completion is unknown also stops every other session of the package.

## Tests

`tests/unit/npu/megakernel/` is part of `ov_npu_unit_tests` when the option is on. The tests run the `Package`, the
`Session` and the contract on a device that keeps its memory on the host and records the launches, with a package
written to a temporary directory: manifest parsing and refusals, package loading and index errors, the KV pool and the
page directory, the layer table, the kernel and config words of each step, position, seek and reset, poisoning, and the
release of memory when a session cannot be created. No NPU is needed.

## Validation

Platform NPU5010 (PTL), `NPU_TURBO=YES`, GenAI `llm_bench` (`LLMPipeline`, text prompts of about 1K to 32K tokens as the
package's context allows, 64 new tokens, a few runs). The reference is the exporter repository's own measurement of the
same model (its "model case", made with its runner, a kernel generation that may be older or newer than the package's).
A negative prefill number is faster, a positive decode number is faster:

| Model | prefill per token | decode |
|---|---|---|
| Qwen3-30B-A3B (MoE) | -9 to -18 % | +12 to +17 % |
| Gemma4-26B-A4B CW (MoE) | -9 to -17 % | +11 to +16 % |
| Qwen3.6-35B-A3B INT2 (mixed quantization per layer) | -6 to -12 % | -1 to +1 % |
| Qwen4-4B (`decode_alt` at 8192) | -5 to -11 % | +1 to +10 % |
| Phi-4-mini (`long_rope` at 4096, up to 8K) | 0 to +2 % (1K: +5 %) | -1 to +2 % (1K: -8 %) |
| Gemma4-E2B (shared KV, SWA) | -9 to +2 % | -5 to +3 % |
| Gemma4-12B | -4 to +4 % | -3 to -1 % |
| Llama-3.1-8B g128 / g32 | -10 to -4 % (1K, 2K: up to +18 %) | -7 to +12 % |

Also run from 1K to 32K: Qwen3-4B (g128 and g32), Qwen3-8B and Llama-3.1-8B (channel-wise), Hy-MT2, MiniCPM5 and Qwen3.5-4B (on
`input_ids` and, through `VLMPipeline`, on `inputs_embeds`). Their decode is at or above the case and their prefill per
token mostly at or below it; the long-context prefill of the Qwen3 packages is 2 to 8 % slower and is not attributed.

Gemma4-E2B, 12B and 26B-A4B (channel-wise) also run through `llm_bench` on their original IR directories (`VLMPipeline`, text only,
the embedding models on AUTO; package with `inputs_embeds` and, for E2B, `per_layer_inputs`; 1037-token prompt, 32 new tokens):
first token 231 / 2213 / 1214 ms, 20.9 / 83.3 / 40.7 ms per token. E2B generates the same text as the CPU pipeline; 12B and
26B-A4B diverge after 85 and 115 characters (int4 near-ties of the logits, not proven). Qwen3.6-35B-A3B INT2 and Qwen4-4B were
measured with stub models only: the former's IR is not stateful and the latter has no OpenVINO IR.

Gemma4-26B g32 and g64 prefill slower than the cases (+45 to +67 %, decode +10 to +15 % faster). It is not the plugin:
the exporter's runner on the same package and kernels is as fast (4K prompt: 4.37 against 4.56 ms per token, decode
equal), and the package re-exported with the current kernels is as slow as the one exported earlier. The cases were
measured on 2026-12-03, before the exporter's tile system was refactored; the channel-wise Gemma4-26B is faster than its
case with the current kernels, so the open point is the prefill tiles of the group-wise PTL kernels, in the exporter's
repository.

Checks that are not speed: a sequence of 5200 tokens given in two steps (the second runs the first 3000 again with the
long table) has bit-identical logits to one step; Qwen3.5-4B on `input_ids` gives the token ids of the exporter's
runner; two sessions of one package give the same token ids as alone, and so do two threads with one request each
(Qwen3-4B). Final f32 logits and the soft cap in the kernel's head (one fused pass over each tile) against f16 logits converted and soft-capped by the host (paired A/B, 10 rounds of 100 steps, PTL, tuned kernels): Qwen3-4B 0.105 +- 0.041 ms a step faster, Gemma4-E2B no difference (-0.005 +- 0.062 ms); what is left on the host is the copy and finite check of the logits (73 + 29 us for E2B's 262144, 43 + 16 us for Qwen3's 151936).

Not measured yet: a comparison with NPUW, other platforms.

## Limits and open points

- Two contracts exist behind the `Contract` interface (`contracts/contract.hpp`): `PerBufferContract` (model.json version 2, one
  launch parameter per buffer) and `ArenaContract` (version 3, the arena launch: four launch addresses, the package's Args and
  Scratch, the session's State and Io, input buffers sized by the request; `docs/design/model_json_v3.md` of the npu_dsl
  repository). Version 2 stays until every model validated on it is validated on version 3; version 3 is validated on the
  device for Qwen3-4B, Phi-4-mini, Gemma4-E2B, Qwen3.5-4B and Nano v5 (greedy ids equal to version 2).
- The weights, the KV pages and the shared scratch are still reached by device addresses (the launch list and the layer
  table), not as graph tensors: the compiler does not know them, and a tensor above 2 GB is not tried yet.
- The format string `npudsl-model` is that of the package exporter, which lives in another repository.
- Needs an NPU compiler with `NPU_MAX_COMPILER_BARRIERS`; the compilers released so far do not have it.
