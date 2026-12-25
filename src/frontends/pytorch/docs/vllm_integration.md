# vLLM integration architecture

The `torch.compile` OpenVINO backend can run the per-step forward of vLLM's model runner. vLLM keeps
scheduling, batching, the KV-cache pool (on CPU) and sampling; OpenVINO executes the model graph, including paged
attention. This page describes how the pieces fit together for developers of the frontend and the backend.
Installation, usage, environment variables and troubleshooting are in the
[user guide](../../../bindings/python/src/openvino/frontend/pytorch/torchdynamo/vllm/README.md).

The integration patches vLLM's CPU model runner and compiles for the OpenVINO CPU device; the CPU-specific details
below (the CPU PagedAttention kernel, the CPU compile config) describe that path. On the OpenVINO GPU device, OV
owns the KV cache in device memory and vLLM's pool is only a size placeholder, see the
[user guide's GPU section](../../../bindings/python/src/openvino/frontend/pytorch/torchdynamo/vllm/README.md#gpu).
NPU is not supported.

## Components

| Location | Role |
|---|---|
| [torchdynamo/vllm/](../../../bindings/python/src/openvino/frontend/pytorch/torchdynamo/vllm/) | vLLM plugin package: model-runner patches, FX rewrites, side-channel binding, runtime hooks |
| [torchdynamo/](../../../bindings/python/src/openvino/frontend/pytorch/torchdynamo/) | Generic `torch.compile` backend; calls the vLLM hooks at fixed points, see [torch.compile backend](torch_compile.md) |
| [src/op/paged_attention.cpp](../src/op/paged_attention.cpp), [src/op/gdn_attention.cpp](../src/op/gdn_attention.cpp) | Translators of the `ov_ext` operations the rewrites produce, see [custom operations](custom_operations.md) |
| [src/transforms/canonicalize_float_precision.cpp](../src/transforms/canonicalize_float_precision.cpp) | f32-activation form for bf16/f16 models, see [narrow default float type](default_float_type.md) |
| [NormalizeVLLMRoPE](../../../common/transformations/src/transformations/common_optimizations/normalize_vllm_rope.cpp) | Common optimization, run only for models with the `vllm_model` rt_info flag |
| [tests/vllm_tests](../../../../tests/vllm_tests/) | End-to-end and unit tests, see [testing](vllm_tests.md) |

The generic backend has no vLLM knowledge. Every vLLM-specific step lives in the `vllm` package and is reached
through a fixed set of hooks ([listed here](torch_compile.md#hooks-for-integrations)), each of which is a no-op
for graphs and options without the vLLM markers.

## Lifecycle of a model

```
vllm.general_plugins entry point -> plugin.register()
  patches the Model Runner V2 CPUModelRunner.load_model / reload_weights, CPUWorker.finish_weight_update,
  CpuPlatform.check_and_update_config and init_kv_cache; if a runner patch fails, OV runs raise at config time

CPUModelRunner.load_model (patched)
  1. load weights with the SGL kernel disabled; vLLM's own stock torch.compile is skipped for OV runs
  2. options = {"aot_autograd": True, "vllm": True, "model_id": N, "default_float_type": model dtype}
  3. on CPUs without AMX: allocate the KV pool in OV's precision; OV_SPILL_DIR: move the weights to a file mapping
  4. _own_kv_cache_update: attention layers report forward_includes_kv_cache_update=True
  5. widen the CPU affinity, let OV own the GDN state, raise the dynamo cache limit
  6. model.forward = torch.compile(model.forward, backend="openvino", options=options), token dim dynamic
  7. compressed embedding lookups; lm_head: fused into the graph (OV_FUSED_HEAD=1), else on OV when
     OV_LM_HEAD=1 (default on GPU) or tied to an int4 embedding, else torch
  8. without AMX: logits returned in f32

first forward (and every dynamo re-trace)
  aot_autograd -> fx_openvino -> Partitioner.make_partitions
     maybe_rewrite_paged_attention: attention / GDN / MoE rewrites
     CapabilityBasedPartitioner, then keep_paged_attention_partitioned
  per partition: openvino_compile
     TorchFXPythonDecoder(gm, default_float_type) -> fe.convert()
     compile_hooks.apply_post_convert / apply_input_shapes / apply_post_config
     core.compile_model

every step
  OpenVINOGraphModule -> openvino_execute -> runtime_hooks.run_pa_infer
     side_channel binds __pa__* inputs from vLLM's forward context, then req.infer()
```

`model_id` scopes the compiled-model caches to one model, so two models with the same architecture never share
compiled graphs. Weight reloads (`reload_weights`, `finish_weight_update`) drop those caches and recompile.

## The vLLM preset

`options["vllm"] = True` expands into per-flag defaults ([preset.py](../../../bindings/python/src/openvino/frontend/pytorch/torchdynamo/vllm/preset.py));
a flag set explicitly by the caller wins:

| Flag | Preset | Effect |
|---|---|---|
| `paged_attention` | on | Rewrite vLLM attention, GDN and MoE call sites into OV-translatable operations |
| `pa_translate` | on | Mark `ov_ext.paged_attention` / `ov_ext.gdn_attention` as supported, so they stay in OV partitions; with `paged_attention`, OV owns the KV-cache write |
| `no_fallback` | on | A failing conversion or OV execution raises instead of falling back to PyTorch |
| `canonical_precision` | on | Pass the model dtype to the decoder as `default_float_type` |
| `dynamic_shapes` | off | Tensor inputs are made fully dynamic only when every integer graph input could be tied to a tensor dimension (one compiled model then serves all token counts); otherwise they keep their traced shapes |
| `gdn_translate`, `moe_translate` | on (not preset flags) | Individual switches for the GDN and MoE rewrites |

The preset also fills the CPU compile config: `DYNAMIC_QUANTIZATION_GROUP_SIZE=32`, and an
`INFERENCE_PRECISION_HINT` / `KV_CACHE_PRECISION` pair derived from the model's float type
(`precision_config`). The two always name the same type, because the CPU PagedAttention kernel is only built for
matching pairs: bf16 on AMX-BF16 hardware (for f16 and f32 models too), f32 otherwise.
`OV_INFERENCE_PRECISION_HINT` and `OV_KV_CACHE_PRECISION` override the pair.

## Graph rewrites

vLLM's custom operations arrive in the FX graph as `auto_functionalized_v2` higher-order operations that OV
can't translate. `maybe_rewrite_paged_attention` replaces them before partitioning:

| vLLM operation | Replaced by | Lowered to |
|---|---|---|
| `vllm.unified_attention_with_output` | `ov_ext.paged_attention(q, k, v, layer_name, scale, kv_sharing_target)` | `PagedAttentionExtension` |
| `vllm.cpu_gdn_attention_core` (Gated DeltaNet) | `ov_ext.gdn_attention(...)` | `PagedCausalConv1D` + `PagedGatedDeltaNet` |
| `_C.cpu_fused_moe` | A tiled MoE block in aten ops | Three `GatherMatmul`s (CPU `ConvertTiledMoeBlockTo3GatherMatmuls`) |

`scale` and `kv_sharing_target` are read from the live layer (`layer.impl.scale`,
`layer.kv_sharing_target_layer_name`). A KV-sharing layer passes `key=value=None`, so the rewrite gives it the k/v
of its target. A failing GDN or MoE rewrite leaves those call sites on vLLM's operation;
the attention rewrite is mandatory when OV owns the KV-cache write (below).

## KV-cache ownership

OV's PagedAttention writes the new K/V into the paged cache itself. The plugin therefore moves that write from
vLLM to OV: `_own_kv_cache_update` gives each attention layer a backend subclass that reports
`forward_includes_kv_cache_update=True`, so vLLM drops its separate `unified_kv_cache_update` call. From then on
vLLM's own attention op would read a cache nobody writes, and several guards make sure it never runs:

* The model is refused at load if a layer uses an attention feature the translator can't express: ALiBi slopes,
  attention sinks, logits soft-capping or non-decoder attention (`_unsupported_attention_features`).
* An attention call site that can't be rewritten raises (`maybe_rewrite_paged_attention`).
* After partitioning, an attention call left outside every partition gets a partition of its own, and one OV
  doesn't support raises (`keep_paged_attention_partitioned`). Without this the partitioner would drop
  single-node partitions and run the call's eager fallback.
* A layer that shares another layer's KV cache must be in the same partition as its target, or compilation
  raises: the translator can only reuse the target's K/V inside one conversion.
* `no_fallback` turns conversion and execution failures into errors, and the dynamo cache limit is raised so a
  recompile storm does not silently drop to eager.
* vLLM's profile and warm-up runs (no attention metadata) run the eager graph on purpose; their output is never
  used. A real step without a forward context fails in the binder instead.

## Side channel

The KV cache, block tables and sequence metadata are not FX graph inputs. The translators create extra
Parameters for them, named `__pa__<layer>__<field>` (per layer) and `__pa__shared__<field>` (shared by all
layers), plus `__pa__gdn__...` for GDN state. `compile_hooks.register_pa_parameters` adds them to the model's
inputs, and at every step `side_channel.py` binds them from `vllm.forward_context.get_forward_context()`:

| Parameter | Source |
|---|---|
| `__pa__<layer>__key_cache`, `value_cache` | Aliased K/V halves of the layer's `kv_cache` tensor when compatible; otherwise separate persistent OV caches (see below) |
| `__pa__<layer>__block_indices`, `block_indices_begins` | `attn_metadata.block_table` and `seq_lens`, flattened per sequence |
| `__pa__<layer>__sliding_window` | `layer.impl.sliding_window` (0 for full attention) |
| `__pa__shared__seq_lens`, `query_start_loc` | `attn_metadata`; `past_lens` and `max_context_len` are derived in the graph |
| `__pa__gdn__<layer>__gdn_conv_state`, `gdn_recurrent_state` | Compact copies of the layer's conv and SSM state slots, scattered back after inference |

KV-cache tensors alias vLLM's buffers only when shape, dtype and contiguity permit and aliasing is enabled.
Otherwise, `side_channel.py` maintains separate persistent OV caches without copying updates back to vLLM's pool.
Cache Parameters are retyped to `KV_CACHE_PRECISION` before compilation (`retype_kv_cache_parameters`), so in-place
writes do not land in a Convert's temporary. With KV sharing, the sharing layer is bound to its target layer's cache.

## Execution fast path

`runtime_hooks.infer_with_pa` binds the positional inputs and the side-channel inputs in port order. With
`OV_FAST_INFER=1` (the plugin's default) it calls `set_tensor` only for ports whose value changed and reuses
output views of statically-shaped outputs. Binding failures fall back to the plain `req.infer()` call;
failures after inference started propagate, because inference has already updated the KV cache and GDN state.

## Invariants for changes

* Keep vLLM knowledge in the `vllm` package; generic backend files only call the existing hooks.
* Anything that can leave an attention call outside OV, or split a KV-sharing pair, must raise.
* Side-channel Parameter names are a contract between the translators and `side_channel.py`; change both
  together.
* New CPU-config defaults go through the preset so caller-supplied keys keep priority.
