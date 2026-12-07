# Running converted GGUF models

`convert()` returns a stateless graph with llama.cpp-style inputs. `adapt_to_genai()` turns a
converted model into the stateful models with the OpenVINO GenAI interface. Multimodal projector
files use their own [encoder contract](mmproj.md#graph-boundary).

## Split GGUF files

The native frontend loads split models directly without writing a merged GGUF. Pass any shard
with the standard `model-00001-of-00003.gguf` filename; the loader reads `split.count` and
`split.no` and opens the other expected shards in the same directory. All shards of the
chosen quantization must be available locally.

```python
from openvino.frontend import FrontEndManager

frontend = FrontEndManager().load_by_framework("gguf")
model = frontend.convert(frontend.load(
    "Q4_K_M/Qwen3.5-122B-A10B-Q4_K_M-00001-of-00003.gguf"
))
```

For renamed shards or files in different directories, supply a complete list of string paths.
List order does not matter; the loader uses `split.no` to select shard zero's model metadata.

```python
model = frontend.convert(frontend.load([
    "/models/part-a.gguf", "/other-disk/part-b.gguf", "/models/part-c.gguf"
]))
```

C++ accepts a `std::vector<std::string>` or `std::vector<std::filesystem::path>`, and also
separate path arguments to `load()`:

```cpp
auto input = frontend->load(std::vector<std::string>{
    "/models/part-a.gguf", "/other-disk/part-b.gguf", "/models/part-c.gguf"});
auto model = frontend->convert(input);
```

An explicit list must contain every shard; the loader does not fill in omitted entries.
Inputs must belong to one split model. Missing shards,
duplicate shard indices or tensor names, conflicting metadata and inconsistent total tensor
counts produce load errors. Each shard keeps its own mapping; quantized weights use the same
repacking as single-file inputs. This avoids a merged disk copy but does not reduce conversion
or compilation memory requirements or extend architecture and quantization coverage.

## Stateless contract

The default decoder graph mirrors the llama.cpp backend interface:

| Input | Meaning |
|---|---|
| `inp_tokens [1,1,1,T]` i32 | Token IDs of this step |
| `inp_pos [1,1,1,T]` i32 | Positions; four sections per token for interleaved M-RoPE (`qwen35`, `qwen35moe`) |
| `inp_out_ids [1,1,1,N]` i32 | Rows whose logits are produced |
| `self_kq_mask [1,1,T,KV]` f32, `self_kq_mask_swa` | Additive causal mask; the second one for sliding-window layers |
| `inp_kv_idx`, `token_len_per_seq` | KV write slots and per-sequence length, when the graph consumes them |
| `cache_k_*`, `cache_v_*`, recurrent states | Previous cache/state, returned as matching outputs |

The output is `logits`. A classifier head (`cls.output` with LAST pooling) emits the class
scores of every token, `[.., T, labels]`, and has no `inp_out_ids`; after GenAI adaptation
`logits` is `[B,T,labels]`, and rt_info `gguf_classifier` holds `num_labels` and `id2label`.
[`run_gguf_model`](../../../../tests/model_hub_tests/gguf/utils.py) is a
working Python driver for two steps. This is the only route available from Python: the GGUF passes
below have no Python bindings, and `DecoderTransformationExtension` cannot be constructed from Python.

## Stateful and GenAI conversion

Convert without GenAI-specific extensions, then pass the result to
[`adapt_to_genai()`](../include/openvino/frontend/gguf/adapt_to_genai.hpp). It returns the named
models GenAI uses; callers do not register or order individual passes. The same call adapts a
[projector file](mmproj.md#using-the-encoders-and-a-language-model).

```cpp
#include <openvino/frontend/gguf/adapt_to_genai.hpp>
#include <openvino/frontend/manager.hpp>

using namespace ov::frontend::gguf;
ov::frontend::FrontEndManager manager;
auto frontend = manager.load_by_framework("gguf");
auto models = adapt_to_genai(frontend->convert(frontend->load("model.gguf")));
auto language = models.at("language");
```

`adapt_to_genai()` modifies and returns the converted decoder as `language`, and throws for a
model that is already adapted. `GenAIExtension` is deprecated: it calls `adapt_to_genai()` at
the end of `convert()` and returns `language`.

Internally, [`GGUFMakeStateful`](../include/openvino/frontend/gguf/make_stateful.hpp) replaces each KV cache
Parameter/Result pair with a Variable, adds `beam_idx` and reorders caches by it. It accepts both
the frontend's cache-write operation and its lowered stateless form, so it runs on a converted model. Sliding-window
caches can be left stateless with `skip_caches`. Recurrent states are declared through the
`gguf_recurrent_states` rt_info key.

[`AdaptToGenAI`](../include/openvino/frontend/gguf/adapt_to_genai.hpp) then exposes GenAI's
interface. Select the mode with `GenAIAdaptOptions::input`:

| Mode | Inputs | Output |
|---|---|---|
| `IDS_TO_LOGITS` (default) | `input_ids [B,T]`, `attention_mask [B,KV]`, `position_ids [B,T]`, `beam_idx [B]` | `logits [B,N,vocab]` |
| `EMBEDS_TO_LOGITS` | `inputs_embeds [B,T,D]` instead of `input_ids`; see [multimodal language models](mmproj.md#using-the-encoders-and-a-language-model) | `logits [B,N,vocab]` |
| `EMBEDS_TO_LOGITS_TEXT` | Text embeddings `[B,T,D]`, with text `position_ids [B,T]` even for M-RoPE models | `logits [B,N,vocab]` |

Both embedding modes also return the token lookup as `text_embeddings` and, for architectures with
per-layer token embeddings, `text_embeddings_per_layer`.

- The graph returns a row for each input token (`N = T`), as Optimum IRs do. GenAI selects the rows
  it samples right before the LM head.
- The leading dimensions are derived from the live inputs, so one graph serves both SDPA and
  `ov::pass::SDPAToPagedAttention`.
- The LM head is connected directly to the logits Result with a rank-3 input, so GenAI's
  slice-before-matmul optimization projects only the sampled rows during prefill.
  A scalar output scale is moved to the activation input when the head has no other consumers;
  softcap output chains remain recognizable without expanding compressed weights. Padded vocabulary
  rows, such as Inkling's, are trimmed from the head weight rather than from the logits.
- Decoder-marked attention with a logit soft cap (`gemma2`) becomes
  `ScaledDotProductAttention` without the cap, as in Optimum IRs, because neither SDPA nor
  PagedAttention applies one. Unmarked attention keeps its exact cap. This applies to stateful and
  PagedAttention adapted graphs; the unadapted graph keeps the llama.cpp soft cap.
  `GenAIAdaptOptions::keep_attention_soft_cap` keeps the exact cap in the adapted graph, which then
  runs only with the stateful SDPA backend.
- Sliding-window masks use the `gguf_swa_window_size` rt_info value when the file records a window length.
  Noncausal sliding-window attention is not supported by GenAI adaptation.
- Gated-DeltaNet states (`qwen35`, `qwen35moe`) and LFM2 short-convolution states
  (`lfm2`, `lfm2moe`) get a dynamic batch, follow `beam_idx` and mask
  left padding. Mamba 2 and `nemotron_h` states stay at one sequence: greedy, batch-1 decoding only.
  A consumer must reset, not trim, the states listed in `gguf_recurrent_states`.
- The pass does not create a tokenizer, sampler or pipeline, and it does not adapt encoder models.

### Multi-token prediction (MTP)

Some checkpoints store NextN draft blocks after the target layers
(`<arch>.nextn_predict_layers`). Ordinary conversion excludes these blocks and returns
logits only. Request MTP at load time to convert the target and its draft in one call:

```cpp
auto combined = frontend->convert(frontend->load("model-with-mtp.gguf", LoadOptions{true}));
auto models = adapt_to_genai(combined, {pass::AdaptToGenAI::InputMode::EMBEDS_TO_LOGITS_TEXT});
auto target = models.at("language");
auto text_embeddings = models.at("text_embeddings");
auto draft = models.find("mtp_draft");  // absent when the file has no NextN block
```

The conversion returns one model; `adapt_to_genai()` splits and adapts it. Registered
`DecoderTransformationExtension` passes run separately on the target and draft before the default
stateless cache lowering. Their sinks, variables, and model metadata are preserved when the
components are combined and split. Without such an extension the combined model is stateless.
Draft input/output and variable names use an `mtp.` prefix in the combined model, repeated if
needed to avoid collisions; their original names are restored when the components are split.
Both models return `last_hidden_state [B,T,D]` for every token, after final
normalization and before any output-head Hadamard transform. The draft also takes
`hidden_states [B,T,D]`; pair the target hidden state at token `t` with the embedding of token
`t+1`. In the embeddings modes the draft takes the same text embeddings as the target, so
`text_embeddings` serves both. A file without NextN blocks still converts as a target that
exports hidden states, for a draft supplied from another file.
MTP conversion requires a native GGUF file and cannot be combined with `GenAIExtension`;
use `adapt_to_genai()` for GenAI-compatible models. Registered transformations must comply
with the chosen adaptation's input/output contract. On CPU, distinct output names for multiple
Results sharing one tensor can be lost during compilation.

The draft owns the hidden-state normalization, EH projection, NextN block and output head.
Its head is the NextN head when present, otherwise the target `output.weight` or, for a tied
checkpoint, `token_embd.weight`. Target and draft caches are independent. The draft reuses
the target's weight nodes, so tensors read by both models, such as the token embedding or a
shared output head, are unpacked once and share host buffers. Per-layer KV-head, recurrent
and sliding-window metadata may describe the target layers or all stored layers; when the
draft KV-head count is omitted, it is inferred from the NextN key projection.

The frontend supplies graphs, not a sampler. A consumer must connect the target and draft
models to its MTP strategy (llama.cpp calls its equivalent option `--spec-type draft-mtp`).

Drafts are built only for the families accepted by `has_mtp_draft()` in
`decoder_builder.cpp`, currently `qwen35`; other families reject the MTP load option. To add
a family, check that its NextN block builds as a regular layer of that family and compare the
draft with the ggml MTP graph. A separate `nextn.embed_tokens.weight` table (GLM-4.5) and
chained multi-block drafts (`step35`) are not supported yet.

`GGUFMakeStateful` remains independently available through `DecoderTransformationExtension`
for consumers that keep GGUF IO. The llama.cpp backend uses its own stateful lowering for its
cache-slot and fixed-mask semantics, without GenAI adaptation.

## Tokenizer metadata

Conversion attaches the file's `tokenizer.ggml.*` and `tokenizer.chat_template` values to the
model's rt_info as [`GGUFTokenizerMetadata`](../include/openvino/frontend/gguf/tokenizer_metadata.hpp),
under `gguf_tokenizer_metadata_key()`, when the decoder provides them. Values are strings, string vectors or tensors. A consumer such
as GenAI can build the tokenizer from it without reopening the file. The attribute is intentionally
in-memory only: it is dropped on `clone()` and not written to IR, so read it from the converted model.

## Recommended sampling

When the file has `general.sampling.*` keys, conversion stores them in the model's rt_info under
`generation_config`, using Hugging Face `generation_config.json` names: `top_k`, `top_p`, `min_p`,
`temperature` (from `temp`) and `repetition_penalty` (from `penalty_repeat`). `do_sample` is `false`
only when `temp` is zero or negative, which matches llama.cpp. Values are strings and survive IR
serialization. GenAI uses them as the default generation config.

## Internal operations and serialization

[`SetRows`](../include/openvino/frontend/gguf/set_rows_op.hpp) is a conversion placeholder for
`GGML_OP_SET_ROWS`. `GGUFMakeStateful` consumes cache writes; `LowerSetRowsStateless` lowers the rest.
It never survives into the converted model.

These core `ov::op::internal` operations can remain in the converted model:

| Operation | Emitted for | Alternative |
|---|---|---|
| `SelectiveSSM` | `SSM_SCAN`, Mamba 2 scalar decay | None |
| `GatedDeltaNet` | `GATED_DELTA_NET`, scalar gate | `Loop` reference path for per-key gating or `force_ref`; not available with `split_outputs` |
| `GatherMatmul` | `MUL_MAT_ID`, eligible constant expert weights | Generic Gather/MatMul for other weights |
| `FullyConnectedCompressed` | Experimental raw GGUF matrix weights | Default decomposed weight path |
| `GatherCompressed` | Experimental raw GGUF embedding weights in the six supported formats | Default decomposed weight path |

See [`ssm_scan.cpp`](../src/op/ssm_scan.cpp), [`gated_delta_net.cpp`](../src/op/gated_delta_net.cpp)
and [`mul_mat_id.cpp`](../src/op/mul_mat_id.cpp) for exact selection conditions.

Internal operations are outside the public IR opsets. Public `ov::serialize`, `ov::save_model` and
`ov::pass::Serialize` permit raw GGUF Constants and internal compressed operations, including in
control-flow bodies. Use a matching runtime/frontend/plugin build; this extended representation
does not establish cross-version public opset compatibility. Saving other internal operations can
still produce a file the IR frontend cannot read back, so test the save/read round trip.
The IR reader explicitly restores
`FullyConnectedCompressed` and `GatherCompressed` from `ie_internal_opset`, including their raw GGUF
Constants, using block-aware byte counts. Without external-reference metadata, ordinary XML and BIN retain the raw payload; this does not
automatically create external GGUF references or preserve the original file mapping. File regressions
check payload identity, shared weights and GPU results after the original mapping is released.

The IR reader also restores `GatedDeltaNet` with its `extension` version directly. A caller
does not need `core.add_extension()` for this operation before `core.read_model()`. Explicitly
registered operation extensions still take precedence over the built-in restoration. Other
internal operations do not automatically gain IR support from this path.

Explicit external references are supported for unchanged raw Constants carrying all three internal
`gguf_ext_source`, `gguf_ext_offset` and `gguf_ext_size` metadata fields. The serializer writes the bare
source filename, byte offset and exact block-aware payload size into the Const data attributes instead
of copying that payload to BIN. New exports also write `checksum="fnv1a64:<unsigned decimal>"`,
computed over the referenced Constant bytes using FNV-1a-64. Load the paired XML/BIN through the model-file entrance: the reader
resolves the source relative to the weights-file directory and checks the filename,
type/shape/size and overflow-safe file range, without inspecting the source container's magic.
When a checksum is present, the reader verifies the
actual buffer passed to the Constant and rejects mismatched, malformed or unsupported checksums.
In-memory XML has no such directory and is rejected.
The current entrance also requires the accompanying BIN path; external-only XML without BIN is not
covered. The target FileWeightsProvider shares providers/regions within a read and returns owned,
copy-backed buffers with existing descriptors, not mx's zero-copy mmap. Its no-mmap guard is unchanged.
Loaded payloads remain snapshots if the source is subsequently replaced; a fresh read of a
checksummed reference rejects changed payloads. Legacy XML without a checksum remains readable
without content verification. FNV-1a-64 detects accidental replacement or corruption; it is not a
cryptographic integrity or authenticity guarantee and does not provide symlink confinement.

Reading an external reference restores its three metadata fields and an internal resolved
`gguf_ext_source_path`. Before another external export, the serializer checks that resolved file's
identity, range and complete payload against the loaded Constant snapshot. Missing, truncated
or changed sources raise an error instead of silently exporting a stale reference. Explicitly remove
all four fields to materialize the snapshot into an ordinary BIN. Manually supplied three-field
metadata without a resolved path remains caller-explicit and does not receive this snapshot check.
File regressions cover successive same-directory exports/read-backs, load-time checksum rejection,
legacy references without checksums, stale-source rejection and
explicit BIN materialization. This does not guarantee relocation to another directory or atomic
integrity if a source changes after validation; snapshot comparison also reads the complete payload.

The native file loader records source information for explicitly preserved raw GGUF tensors. The
shared weight converter automatically annotates a Constant only while its original Tensor pointer,
type, shape and complete byte size still match. Unchanged tied aliases retain the source; copied
or row-sliced allocations do not inherit it. Compatibility unpack/requantization and supplied
decoders without parser source records remain unchanged. SG repacking clears all four source
fields on its new Constant while leaving the original raw Constant intact. These checks are not a
general provenance guarantee for arbitrary transforms or mutable aliases.

Source paths use UTF-8 metadata and native filesystem paths, including external IR read-back.
Shards with the same bare filename disable automatic references for those sources, so they can
still be saved into ordinary BIN without ambiguous sibling references. Otherwise place the source
GGUF files beside the exported BIN before loading it; arbitrary destination relocation is not
automatically resolved. File regressions cover automatic sources in eleven raw formats, shared
aliases, copied/sliced payloads, and a Unicode Q4_K source through external IR read-back/re-export.

During one GPU graph build, descriptor-backed
raw GGUF Constants can reuse a previously uploaded primitive despite different CPU pointers. The
source index includes descriptor identity/offset, byte size, shape, type and batch interpretation;
candidate payloads must match byte-for-byte, so source-ID collisions or changed snapshots cannot
merge different data. Only full uploads enter this index; SG-marked Constants and builds using a
cross-device weight-sharing context bypass it. Existing pointer caching and shared-buffer ownership
remain in place. This is not a cache across compiled models or processes. Broader transformation
provenance and complete-model external IR remain separate acceptance work. Other internal
operations in the table do not gain IR support from this path. Compiled-model export, import and
caching are plugin-specific; test them on the target device. In-process conversion needs no IR.

The real-checkpoint architecture-accuracy test has a separate, explicit external-IR mode using
paired `OV_GGUF_ACCURACY_IR_DIR` and `OV_GGUF_ACCURACY_IR_MODE=save/load` values. It currently
accepts only a real Qwen3.5 GPU checkpoint, an existing caller-owned directory and no compiled
cache. Save mode checks source annotations and exports the uncompiled graph before saving the
direct-GGUF full-vocabulary logits; load mode reads XML/BIN instead of converting GGUF and requires
bitwise-identical logits on the same history. Both retain the original CPU-reference gates and
request one stream. Source GGUF files must accompany the exported BIN as described above.

The first local Qwen3.5-9B attempt was blocked before serialization: the converted graph contained
234 raw Constants, 233 raw FCs and one raw Gather, but none of its raw Constants has external-source
annotations. The native loader supplies the existing external-weight table to WeightStore, while
DecoderBuilder previously omitted GraphEmitter's optional external-weight argument. The minimal
fix passes that existing pointer through the decoder factory and constructor without changing
model calculations. The first failed attempt remains separate evidence, not a successful export.

A historical strict short-history replay exported the graph with 194 externally referenced raw
Constants; the other 40 unannotated raw Constants remained in ordinary BIN. Reading that hybrid
Qwen3.5 graph on the earlier build required explicitly registering the internal GatedDeltaNet operation
with `core.add_extension(std::make_shared<ov::OpExtension<ov::op::internal::GatedDeltaNet>>())`
before `read_model`. The current reader restores it directly, and the opt-in load test no longer
registers it. On the historical build with registration, all 13 full-vocabulary logits rows matched
the direct-GGUF baseline bitwise, retaining the original CPU-reference gates. That result covers
one GPU request/stream, F16 inference/KV and activation DQ disabled on the tested build, not
default-zero-point schedules,
other devices/versions, LLMPipeline or general internal-op IR support. The opt-in is inactive by
default and does not change the separate failing multi-request cache diagnostic below.

A strict-long replay on the same build also passes with a 60-token prefill and 12 single-token
decode steps. Fresh save/load processes match all 13 full-vocabulary logits rows bitwise and
retain the original CPU gates (13/13 top-1 matches, NMSE 0.000732 to 0.005171, not CPU bitwise
equality). Actual runtime records in each process show 229 CM FCs and four SG FCs in prefill;
all 233 FCs use SG in every decode step. This extends only the strict single-request IR scope
above, with explicit GatedDeltaNet registration, unchanged routing thresholds and no compiled cache.

GPU GGUF implementations serialize their execution-selection state with the compiled kernels:
OCL shuffle flags, prefill threshold and F16/DQ selection, and CM weight format and threshold.
Import restores these values rather than using the import process's environment defaults;
temporary transcode and activation scratch buffers remain lazily allocated. This fixes missing
derived state also missing in the fixed source, without changing kernels or default routing.
No compatibility with blobs exported before this state was serialized is asserted.

File regressions export and import eleven raw FC formats through a fresh Core after external IR
read-back, checking dynamic rows, new input buffers, original numerical limits and executed stages.
The six applicable formats also exercise actual CM after import. A Q4_0 regression separately
checks same-process, fresh-Core cache misses/hits for static and dynamic raw/SG graphs, payload-tail
invalidation, and two independent asynchronous requests. These are full compiled blobs, not
weightless or encrypted caches.

Separate Q4_0 process replays check generation, reuse, a changed payload tail, reuse of that variant,
and return to the original weights using a caller-owned test cache and stable graph/tensor names.
They cover F32 static M2 and dynamic M1/2 raw/SG graphs, assert actual cache-hit status and executed
stages, and keep the original numerical limits. Hit phases leave compiled blobs unchanged; changed
weights add distinct entries without replacing the original blobs. This acceptance is limited to
the tested device, build and configuration; these raw/SG replays alone do not establish CM support.

Additional Q4_0 replays share identical weights and one cache directory per raw, SG or CM-enabled
configuration across plain, nonzero bias, ReLU, Swish, Add+ReLU and Multiply+ReLU graphs. They check
first misses, repeated and fresh-process hits, changed payload tails and restoration of the original
weights. Dynamic M1/33 execution with new buffers and two independent asynchronous requests retains
the original numerical limits and checks actual fused operations and stages. Eligible CM graphs
execute CM at M33 and SG at M1; channel-broadcast bias uses the existing safe SG fallback, not CM.

These stateless graphs also exercise cancel calls followed by wait, restart of the same request
with different activation data in new buffers, dynamic shape changes, and request destruction and
recreation. Both requests' outputs retain independent analytical checks. Cold and fresh-process
warm cache replays record cancelled and normally completed outcomes separately: the tested GPU
completed every submitted task, so this validates recovery after a cancel call, not device-task
interruption or the Cancelled-exception branch.

A separate stateful Q4_0 variant adds a fixed-size feedback state to the FC input and updates it
with the mean activation over dynamic rows. Cold and fresh-process warm cache replays check two
independent request histories, resetting one request without resetting the other, resetting an
individual VariableState, and recreating a request with fresh initial state. Both FC outputs and
state tensors use independent analytical references, with actual raw/SG and eligible CM execution
checks. The stateful variant does not cancel requests; it does not establish cancellation rollback
or complete-model KV/recurrent-state semantics.

The seven Q4_0 graph variants also run with explicitly requested one- and two-stream compiled
models, querying the returned stream configuration after each cold compilation or cache import.
They retain both requests' independent output/state checks, reset/recreation and actual execution
checks, with distinct cache directories for each stream configuration. This establishes isolation
under the tested two-stream configuration, not physical hardware overlap, blob interchange between
stream configurations, other formats or complete-model multi-request support. Arbitrary fused
signatures, cross-device execution, cross-version compatibility,
weightless/encrypted caching and complete checkpoints remain separate acceptance work.

The existing raw-file FC/Gather test separately covers Q4_K, Q5_K, Q6_K, Q8_0, Q4_0 and Q4_1
with explicit one/two-stream configurations and F32/F16 inference settings. The two-stream
plain graphs submit two asynchronous requests with distinct activations and Gather indices,
checking both against the existing independent ggml references through dynamic row changes and
new buffers. Full compiled-model export/import also checks the returned stream configuration
and repeats the numerical checks. All requests finish before querying the shared runtime model;
its stage records are completed-batch snapshots, not per-stream execution timelines. This is
stateless file-level coverage, not six-format state isolation, cross-process warm-cache reuse,
physical overlap or full-checkpoint acceptance.

An opt-in extension of the six-format file test reuses caller-owned cache directories across
fresh processes: original payload miss/hit, changed payload miss/hit at the same source path,
then the original payload again. It retains the independent FC/Gather references and one/two-stream
checks, while verifying that changed payloads add blobs without replacing the original ones.
Only this test mode uses stable source filenames; callers must serialize access to its cache root.
The deterministic model-hash serializer includes external GGUF Constant contents through the existing
ConstantWriter. Ordinary external IR serialization still stores references rather than copying these
weights into BIN. This prevents stale compiled-cache reuse when the source path, offset, size and
shape stay unchanged but the payload changes. It does not establish full-checkpoint cache support,
cross-version or weightless/encrypted compatibility.

The same opt-in cache sequence also covers the five FC-only formats Q3_K, IQ2_XS,
IQ2_S, IQ3_XXS and IQ3_S with one stream and one request. It checks F32/F16 inference,
native raw/default transcode routes and independent FC references across payload changes.
It does not enable Gather, SG/CM kernels or additional streams for these formats, and
does not extend the full-checkpoint, source-transformation or cache-compatibility claims.

The existing real-checkpoint architecture-accuracy test can opt into a separate compiled-cache
check with paired `OV_GGUF_ACCURACY_CACHE_DIR` and `OV_GGUF_ACCURACY_CACHE_HIT=0/1` values.
The caller supplies an existing directory and serializes access, using separate directories for
different checkpoints, reference schedules or configurations. Cold runs save the full vocabulary
logits for each reference step; fresh-process cache hits require bitwise-identical logits and retain
the original CPU-reference gates. The test records actual cache-hit and stream properties.
Local Qwen3.5-9B coverage uses the stateful GenAIExtension graph, one GPU stream/request, F16 inference
and KV cache, activation DQ disabled, strict/default zero points and short/long prefill schedules.
This does not validate LLMPipeline/tokenizer integration, serialized IR reload, changed full-model
weights, repeated-request state isolation, other devices/versions, weightless/encrypted caches
or performance. The file-level cache checks above retain their separate scope.

The Qwen3.5 cache test also checks reset/replay and interleaved requests with distinct token
histories against isolated execution baselines. This extension currently exposes a failing GPU
request-isolation check and is not accepted support: isolated reset/replay matches bitwise, but
some interleaved logits differ even though the peer's 64 state arrays survive the other request's
reset unchanged. The original CPU and bitwise gates remain in force; no checkpoint fix is claimed.

This checkpoint isolation issue is deferred, not waived. It does not block unrelated GGUF GPU
migration work scoped to one InferRequest and one stream, with no interleaving between different
requests. It does block claiming complete-checkpoint multi-request isolation, including serial
interleaving; multi-request or concurrent deployment requires a separate fix and acceptance.
The failing check and evidence remain intact. Small-graph or stateless multi-stream results do
not override this restriction, and separate compiled models are not a validated workaround here.

A separate local public ReadValue/Assign control also reproduced GPU request-switching failures
without GGUF. State-object identity binding and per-execution Assign layout synchronization were
evaluated as diagnostic probes, but did not resolve the Qwen3.5 checkpoint failure. Both generic
GPU changes and their added memory regression have been withdrawn from this migration. Their
small-control passes and the checkpoint's 22 bitwise failures under those probes remain historical
evidence, not validation of the current code. No generic GPU state-management fix is retained;
the checkpoint isolation check remains unaccepted.

A new internal-op path should keep a public-op reference path where practical, test both against
the same oracle and update the table above. Frontend placeholders need a normalization lowering.
