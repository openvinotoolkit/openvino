# OpenVINO backend for vLLM

This subpackage wires the OpenVINO `torch.compile` backend into vLLM's model
runner. With it, vLLM's per-step `model.forward()` is dispatched to a
pre-compiled OpenVINO graph instead of PyTorch eager / `torch.compile +
inductor`, while vLLM keeps owning scheduling, paged attention, batching,
sampling, etc.

The backend runs on the OpenVINO CPU and GPU devices; NPU support will be
added in the future (see [Device support](#device-support)).

No source patches are required. `vllm-cpu` pins its own PyTorch exactly, so
the install is one `pip install` plus an OpenVINO wheel.

## Device support

| Device | Status |
|---|---|
| CPU | Supported: vLLM's CPU model runner (`vllm-cpu`) with the OpenVINO CPU device |
| GPU | Supported for attention models: vLLM's CPU model runner drives the OpenVINO GPU device, which owns the KV cache (see [GPU](#gpu)). Hybrid models with Gated DeltaNet / Mamba layers are not supported yet |
| NPU | Planned, not available yet |

Sections that depend on the device, such as the install steps, the
`block_size` constraint and Precision, describe the CPU path; [GPU](#gpu)
lists what differs there.

## Requirements

Exercised on the following stack:

| Component | Version | Notes |
|---|---|---|
| Device | x86-64 CPU | AMX-BF16 (Sapphire Rapids+) for the bf16 compute path; older/smaller CPUs fall back to f32, see Precision. GPU and NPU: see [Device support](#device-support) |
| OS | Linux 5.15+ / glibc 2.34+ | THP=madvise |
| Python | 3.11 | 3.10 also works |
| vLLM | `vllm-cpu` 0.34.0 | v1 engine, Model Runner V2; CPU wheel plus triton-cpu |
| PyTorch | 2.14.0+cpu | pulled in by `vllm-cpu`, do not pin separately |
| OpenVINO | 2026.5.0 | `vllm_dev` branch until this integration merges |

### Supported vLLM versions

`vllm-cpu` 0.34.0. The plugin hooks Model Runner V2, the only runner since 0.34; older releases ran this
configuration on Model Runner V1, which it no longer patches. `vllm-cpu` declares an exact `torch==` pin, so you never
choose a PyTorch version yourself.

## Install

### 1. Fresh venv

```bash
python3.11 -m venv ~/ov_vllm_env
source ~/ov_vllm_env/bin/activate
python -m pip install -U pip setuptools wheel
```

### 2. vLLM (CPU build)

One command. The PyTorch CPU index has to be reachable because `vllm-cpu`
pins the `+cpu` local-version build of torch; PyPI alone cannot satisfy it.

```bash
python -m pip install "vllm-cpu==0.34.0" \
    --extra-index-url https://download.pytorch.org/whl/cpu
# vLLM needs triton-cpu on x86 but its PyPI wheel can't depend on it (Python 3.11 wheel shown).
python -m pip install "triton @ https://github.com/triton-lang/triton-cpu/releases/download/v3.8.0/triton-3.8.0+cpu-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"
```

Do **not** install torch first and do not pass `--index-url` (which
*replaces* PyPI rather than adding to it) — `vllm-cpu` resolves its own exact
torch pin, and forcing a different one only creates a mismatch.

Optional (Linux): preload tcmalloc before Python starts for a cleaner CPU
allocator profile.

```bash
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4
```

### 3. OpenVINO

Option A — build from source (recommended until this integration merges to a
released wheel):

```bash
git clone --recursive https://github.com/ynimmaga/openvino.git
cd openvino
git checkout vllm_dev
git submodule update --init --recursive

# patchelf is required for the wheel build target
python -m pip install patchelf

mkdir build && cd build
cmake -DCMAKE_BUILD_TYPE=Release \
      -DENABLE_PYTHON=ON \
      -DENABLE_WHEEL=ON \
      -DENABLE_TESTS=OFF \
      -DENABLE_INTEL_GPU=OFF \
      -DENABLE_INTEL_NPU=OFF \
      -DENABLE_OV_PYTORCH_FRONTEND=ON ..
cmake --build . -j "$(nproc)"

# Build the wheel via the ie_wheel target, then install it
cmake --build . --target ie_wheel -j "$(nproc)"
python -m pip install --force-reinstall ./wheels/openvino-*.whl
```

Option B — install a published wheel that already contains this subpackage
(once `vllm_dev` merges upstream):

```bash
python -m pip install "openvino>=2026.5"
```

### 4. Verify the entry point is registered

```bash
python -c "
import importlib.metadata as md
for e in md.entry_points(group='vllm.general_plugins'):
    print(e.name, '->', e.value)
"
```

You should see
`openvino_vllm_cpu -> openvino.frontend.pytorch.torchdynamo.vllm.plugin:register`.
If it's missing, the OV install did not include this subpackage; rebuild the
OpenVINO Python wheel from the branch that contains this PR.

## Usage

The plugin auto-loads via the `vllm.general_plugins` entry point. To select
the OV backend, pass `compilation_config` to `LLM`:

```python
# Must precede `import vllm`: vLLM latches VLLM_USE_LAYERNAME at import
# time, and the OV backend has no working configuration at 1.
from openvino.frontend.pytorch.torchdynamo.vllm.preset import set_pre_import_env
set_pre_import_env()

from vllm import LLM, SamplingParams

llm = LLM(
    model="meta-llama/Llama-3.2-1B-Instruct",
    dtype="bfloat16",          # "float16" and "float32" also work
    enforce_eager=False,
    max_model_len=2048,
    block_size=32,             # OV CPU PagedAttention hard constraint
    compilation_config={
        "mode": "STOCK_TORCH_COMPILE",
        "backend": "openvino",
        "custom_ops": ["none"],
    },
)
out = llm.generate(["Hello!"], SamplingParams(max_tokens=32, temperature=0.0))
print(out[0].outputs[0].text)
```

All of these are required, not optional:

- **`set_pre_import_env()` before `import vllm`** — otherwise torch hoists
  `layer_name` as an opaque graph input and compilation dies with
  `AttributeError: 'LayerName' object has no attribute 'type'`. The plugin
  cannot do this for you: it loads from `vllm.general_plugins`, after vLLM
  has already frozen the value.
- **`"mode": "STOCK_TORCH_COMPILE"`** — the plugin activates on this mode
  only. `VLLM_COMPILE` is rejected (`Invalid backend for piecewise
  compilation`) because it would double-wrap `torch.compile`;
  `DYNAMO_TRACE_ONCE` fails on `SerializableCallable`.
- **`"custom_ops": ["none"]`** — otherwise vLLM expands the fused
  gated-MLP / RMSNorm custom ops, which the traced graph cannot consume, and
  model load fails with `ValueError: could not broadcast input array from
  shape (N, 4096) into shape (N, 2048)`.
- **`block_size=32`** — a hard constraint of the OV CPU PagedAttention
  kernel.

Without a matching `compilation_config` the plugin's gate
(`compilation_config.backend == "openvino"`) returns False, and vLLM runs its
normal CPU path; OV is not engaged.

### GPU

Select the device through `inductor_compile_config`, the only free-form dict
in `compilation_config` (vLLM forwards it nowhere else, so the plugin reads
it); everything else stays as above, including `block_size=32`. OpenVINO must
be built with `-DENABLE_INTEL_GPU=ON`.

```python
compilation_config={
    "mode": "STOCK_TORCH_COMPILE",
    "backend": "openvino",
    "custom_ops": ["none"],
    "inductor_compile_config": {"device": "GPU"},
}
```

What differs from the CPU path:

- OV owns the KV cache: each layer's key/value cache is a GPU `RemoteTensor`
  allocated from the compiling Core's context, in the layout and precision the
  GPU plugin picks (`ConvertPagedAttnInputs`; an i8 cache by default). vLLM
  keeps managing the blocks, but its own pool is a shape-only placeholder on
  the meta device. To let the plugin pick, the KV-cache Parameters are
  compiled dynamic-typed, as GenAI's `SDPAToPagedAttention` makes them.
- KV size: `kv_cache_memory_bytes` (or `VLLM_CPU_KVCACHE_SPACE`) if set, else
  the free device memory times `gpu_memory_utilization`, capped at 1 GiB
  (`_OV_DEFAULT_GPU_KVCACHE_GIB`), since an iGPU's memory is host memory.
- Blocks: the GPU kernel uses 16-token blocks and vLLM's CPU platform only
  takes multiples of 32, so each vLLM block maps to several GPU blocks; each
  sequence gets exactly `ceil(seq_len / 16)` of them, since the kernel derives
  the next write position from that list.
- `lm_head` runs on OV GPU (`OV_LM_HEAD=1` by default) and returns f32 logits.
- After vLLM's warmup, the host pages of the torch weights the GPU model baked
  in are released (`OV_RELEASE_TORCH_WEIGHTS`, below).

### NNCF int4 checkpoints

Export: compress the HF model with NNCF, save it, and add a
`quantization_config` to its `config.json`:

```python
import json, nncf
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
out_dir = "tinyllama_int4"

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id)
# One example input: NNCF traces the model with it.
example = dict(tokenizer("Hello", return_tensors="pt"))
model = nncf.compress_weights(model, mode=nncf.CompressWeightsMode.INT4_SYM,
                              group_size=128, ratio=1.0,
                              dataset=nncf.Dataset([example]))
model.save_pretrained(out_dir)
tokenizer.save_pretrained(out_dir)

with open(f"{out_dir}/config.json") as f:
    config = json.load(f)
config["quantization_config"] = {
    "quant_method": "nncf",
    "bits": 4,
    "sym": True,
    "group_size": 128,
    "scale_dtype": "float16",
}
with open(f"{out_dir}/config.json", "w") as f:
    json.dump(config, f, indent=2)
```

Load: pass `load_format="nncf_hooks"` to `LLM`, with the same
`compilation_config` as above:

```python
llm = LLM(model="tinyllama_int4", load_format="nncf_hooks", ...)
```

The weights can be a `torch.export` archive instead of safetensors. Export the
compressed model with `return_dict=False`, so the archive's output is a plain
tuple that any torch version can deserialize, and keep config.json and the
tokenizer beside it:

```python
ep = torch.export.export(model, args=(), strict=False,
                         kwargs={**example, "use_cache": False, "return_dict": False})
torch.export.save(ep, f"{out_dir}/model.pt2")
model.config.save_pretrained(out_dir)  # then add quantization_config as above
tokenizer.save_pretrained(out_dir)
```

The loader reads `*.pt2` only from a directory with no `*.safetensors`, and
takes its weights alone: vLLM builds its own model, not the exported graph.

### Precision

You do not configure precision. The backend reads the model's own float dtype
off the converted graph and derives `INFERENCE_PRECISION_HINT` and
`KV_CACHE_PRECISION` from it, then redeclares the PagedAttention KV-cache
Parameters to match. Both keys always name the same type, because the OV CPU
PagedAttention kernel is only instantiated for matching (compute, cache)
pairs.

`bfloat16`, `float16` and `float32` models all run. bf16 is the compute type
for bf16 and f16 models on AMX-BF16 hardware: it is exact for bf16 models,
and for f16 models it avoids an overflow in vLLM's unfused RMSNorm, whose
`x**2` reduction exceeds f16's 65504 ceiling and returns NaN (bf16 has f32's
exponent range, so it cannot). OV's CPU PagedAttention kernel only has a
bf16-KV-cache implementation for AMX-capable cores, though — on CPUs without
AMX-BF16 (`torch.cpu._is_amx_tile_supported()` false), both dtypes fall back
to f32 compute/KV-cache instead, since the bf16 kernel would otherwise assert
`expect kvcache type f32` inside `compile_model`.
When the KV-cache precision differs from the model dtype, the plugin also
allocates vLLM's KV-cache pool in that precision, so PagedAttention works in
place in vLLM's pool instead of in a private zero-filled copy of the whole
cache. When OV computes a half model in f32, `compute_logits` returns f32
logits: vLLM's triton-cpu sampler kernels compile for minutes and run out of
memory on half-precision logits on such CPUs, which vLLM eager hits too as
soon as logprobs are requested.
To override, set `OV_INFERENCE_PRECISION_HINT` and `OV_KV_CACHE_PRECISION` —
set **both**, to the same value, or `compile_model` will reject the pair.

## Environment variables

Set these before running your script. The plugin's `register()` fills in
`OV_FAST_INFER` when it is unset. For runs that use the OpenVINO backend it
also sizes the KV cache to 4 GiB unless `VLLM_CPU_KVCACHE_SPACE` or
`kv_cache_memory_bytes` is set; other vLLM runs keep vLLM's defaults.

The plugin sets `OMP_WAIT_POLICY=PASSIVE` only for the worker processes vLLM
spawns. With `VLLM_ENABLE_V1_MULTIPROCESSING=0` the engine runs in the calling
process, whose libgomp has read its environment by the time vLLM loads the
plugin, so set `OMP_WAIT_POLICY=PASSIVE` yourself before the first `torch` or
`openvino` import (the plugin warns when it is missing). Running in-process
saves the `EngineCore` and worker processes' own copies of torch and vLLM,
about 1.3 GiB on Llama-3.2-1B.

### OV plugin — fast paths

| Variable | Default | Effect |
|---|---|---|
| `OV_LAZY_KVCACHE` | `0` | When `1`, allocate the KV-cache pool with `torch.empty` instead of vLLM's default `torch.zeros`, so pages commit as blocks are actually written instead of all at once at startup. Saves ~`VLLM_CPU_KVCACHE_SPACE` GiB of RSS (the whole configured pool, since `torch.zeros` on CPU eagerly memsets every page). Safe because PagedAttention always writes a block before reading it. Verified byte-identical output (batching, prefix caching, block churn, long sequences, float32) plus the full test suite, both with this on and off. Opt-in since it wraps vLLM's own `init_kv_cache` (passing an `allocate=` callback), not something owned by this plugin. |
| `OV_LM_HEAD` | `0` on CPU, `1` on GPU | When `1`, compile `lm_head` on OV, on the same device as the main graph, instead of leaving it on torch/oneDNN. If the checkpoint stores `lm_head` (or the embedding it is tied to) as NNCF per-row int8 and is loaded with `load_format="nncf_hooks"`, it is compiled int8-compressed rather than from the dense copy. On CPU it is off by default: `lm_head` runs outside the compiled graph (vLLM calls `compute_logits()` separately), and the OV path adds a second compiled model whose InferRequest is invoked between main-graph infers; that interleaving roughly doubles the **main graph's** per-step time on CPU — a larger loss than the `OMP_NUM_THREADS` mistuning it avoids. Not caused by the lm_head kernel, and not fixable by capping the second model's threads, disabling its pinning, or sharing one `ov.Core`. On GPU it is on by default, since the alternative is a CPU GEMM between two GPU steps. Set `0` to keep it on torch/oneDNN. |
| `OV_SPILL_DIR` | (unset) | Directory on real storage (not tmpfs). When set, the model's weights are moved after loading into one file-backed `MAP_SHARED` mapping of an unlinked temp file there. Anonymous pages can only go to swap, so the torch weights otherwise stay resident next to OV's repacked copies; file-backed pages are written back and dropped under memory pressure, then re-read on demand. f32 models: OV repacks a copy at compile, so the torch copy goes cold and is reclaimable (TinyLlama-1.1B: peak anonymous memory 10.9 -> 6.7 GiB). Half models on CPUs without AMX: OV reads the weights in place, now from the page cache (TinyLlama-1.1B bf16: 7.0 -> 4.9 GiB). Same outputs and decode speed; loading writes the weights once. Does not cover OV's own copies made inside `compile_model`. |
| `OV_INT8_EMBEDDING` | `0` on CPU, `1` on GPU | When `1` and the checkpoint stores the input embedding as NNCF per-row int8 (loaded with `load_format="nncf_hooks"`), look it up from that u8 table: gather the u8 rows, scales and zero points, then dequantize just those rows with the loader's arithmetic, so the output is bit-identical to the dense lookup. OV keeps the table as a u8 constant, half the size of the dense f16 one (-0.25 GiB of GPU memory on Llama-3.2-1B). Used only while the table still decompresses to the live weight; after a weight update the dense lookup comes back. Not measured on CPU, hence off there. |
| `OV_INT4_EMBEDDING` | `1` | When the checkpoint stores an input embedding as NNCF grouped int4 (loaded with `load_format="nncf_hooks"`), keep it packed and look it up from that table instead of loading the dense weight (a quarter of the dense f16 size). A `lm_head` tied to it then always runs on OV, compiled int4, even with `OV_LM_HEAD=0`, and weight updates through `finish_weight_update` are refused, since the dense table never exists. Needs tensor parallel size 1. Set `0` to load the embedding dense. |
| `OV_RELEASE_TORCH_WEIGHTS` | `1` on GPU (no effect on CPU) | After vLLM's warmup has compiled the serving model on an OV GPU device, return the pages of every torch weight that model baked in to the OS (`madvise(MADV_DONTNEED)`): the OV model holds its own copy in device memory, so the host copy is dead weight (TinyLlama-1.1B bf16: host anonymous memory after warmup 2.74 -> 1.00 GiB). Each tensor keeps its object, shape and address, so dynamo's guards and the structural cache still match; weights torch still reads (`lm_head` with `OV_LM_HEAD=0`) and constants of up to `_KEY_CONTENT_NUMEL` elements are kept. Released weights read as zeros, so a later OV compile that would read them raises instead of serving wrong tokens, and so does `finish_weight_update`; `reload_weights` rewrites them and releases again. Set `0` to keep the torch weights. On CPU the OV model may read their memory in place, so it is never applied there. |
| `OV_DYNAMO_FULL_GUARDS` | `0` | When `0`, the plugin compiles the model's forward with a dynamo `guard_filter_fn` that drops every guard rooted at `self` (weights, submodules, config attributes) and keeps the guards on the forward's inputs and on globals. The weights are baked into the OV model as constants, so those guards can't change which graph runs, but dynamo re-checks them before every step: dropping them cut dynamo's per-step overhead from 2.0 to 0.4 ms on Gemma-4-E2B (14849 -> 1515 guards) and ~0.25 ms on Llama-3.2-1B (4007 -> 250). A change of input rank or dtype still recompiles. Set `1` to keep the full guard set. |
| `OV_PA_BIND_PLAN` | `1` | After a request's first full PagedAttention / GDN input bind, pass OV only the inputs that change per step (sequence lengths, positions, block tables when their content changes) instead of rebuilding all of them. Set `0` to rebind every input every step. |
| `OV_ENGINE_CORE_PLACEMENT` | `1` | Pin vLLM's EngineCore, which busy-polls for the whole step, to a core OV's threads don't use: a free core in the launch mask, else vLLM's reserved CPUs, else the last core of the worker's set (taken off the worker's bind list; only with 16+ cores). Single-worker runs only. Set `0` to leave its placement to the OS. |
| `OV_RESERVED_HOST_CORES` | `0` | When `N > 0`, keep `N` cores of the worker's set for vLLM's host threads (the worker's main thread and the EngineCore) and run OV on the rest. Off by default: measured never faster than the default placement. |
| `OV_HOST_SCOPED_THREADS` | `1` | Run vLLM's host-side Triton-CPU kernels (input preparation) on one OpenMP thread; each launch otherwise wakes the whole sleeping pool (~0.5 ms). Set `0` to keep vLLM's thread count. |
| `OV_GC_FREEZE` | `1` | `gc.freeze()` after warmup and early in serving, so Python's full collections skip the ~1M long-lived objects (~160 ms each). Set `0` to disable. |
| `OV_FUSED_HEAD` | `0` | When `1`, trace `lm_head` and vLLM's sampling into the main OV graph: one infer per step and no torch work between steps. Ignored when `lm_head` is tied to an int4 embedding. |
| `OV_FAST_INFER` | `1` (set by plugin) | Bypass the `_data_dispatch` dict walk in `req.infer()`; use `set_tensor(port, ...)` directly and cache the `ov.Tensor` wrappers and output views per `id(InferRequest)`. Falls back to the slow path on any error. Set `0` to disable. |
| `OV_INFERENCE_NUM_THREADS` | (auto) | Thread count for OV inference. Overrides OV's automatic detection. |
| `OV_INFERENCE_PRECISION_HINT` | (derived) | `INFERENCE_PRECISION_HINT` for the main model compile. Derived from the model dtype when unset (see Precision). Escape hatch only. |
| `OV_KV_CACHE_PRECISION` | (derived) | `KV_CACHE_PRECISION`. Must equal `OV_INFERENCE_PRECISION_HINT`; the OV CPU PagedAttention kernel only exists for matching pairs and `compile_model` throws otherwise. Set both or neither. |

### OV plugin — correctness / diagnostics

| Variable | Default | Effect |
|---|---|---|
| `OV_PERF_COUNT_OUT` | (unset) | Path to write per-node OV profiling info (one line per node per infer call): `node_type<TAB>node_name<TAB>real_time_us<TAB>cpu_time_us<TAB>exec_type`. Enables `PERF_COUNT=YES` on the compile config. |
| `OV_PA_FUSE_UPSTREAM_RESHAPE` | (enabled) | Set `0` to disable the PA translator's Q-input upstream Reshape fusion. Debug switch — normally leave alone. |
| `VLLM_USE_LAYERNAME` | `0` (**forced, not a knob**) | The OV backend has no working configuration at `1`: torch hoists `layer_name` as an opaque `LayerName` graph input instead of a constant, and `torchdynamo/compile.py` raises `'LayerName' object has no attribute 'type'`. `preset.set_pre_import_env()` pins it to `0`, overriding any value you export; call it before `import vllm`. The plugin cannot do this for you — it loads from `vllm.general_plugins`, after `vllm.utils.torch_utils` has latched the value — so it only warns. |

### vLLM environment (relevant subset)

Not owned by this plugin, but relevant to how vLLM+OV runs:

| Variable | Default | Effect |
|---|---|---|
| `VLLM_CPU_KVCACHE_SPACE` | `4` on the OV backend (set by plugin) | GiB of RAM reserved for the KV cache. On the OpenVINO backend the plugin uses `4` when neither this nor `kv_cache_memory_bytes` is set — enough for 1–2B models at 2k context on a shared node. Raise it for bigger models or longer context. Setting `0` on a shared machine can trigger `Available memory on node 0 ... is less than requested memory for kv`. |
| `OMP_NUM_THREADS` | (varies) | vLLM's thread count for its own numpy / torch ops. Under `OV_LM_HEAD=0` (the CPU default), `lm_head` runs on torch/oneDNN and this knob matters: leaving it unset is right for small models, while larger ones need it set explicitly (the exact value matters far less than setting it at all). Under `OV_LM_HEAD=1` it is close to irrelevant. Independent of `OV_INFERENCE_NUM_THREADS`. |
| `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS` | `300` | Timeout for the worker's `execute_model` RPC. Raise it if a first-infer compile is slow. |
| `VLLM_USE_AOT_COMPILE` | `0` | Keep `0` for the OV backend. |
| `MALLOC_ARENA_MAX` | (unset) | Set `4` to bound the glibc heap-arena count. Prevents the `glibc chunk_main_arena assertion failed` crash on some vLLM 0.25.x builds. |

## Tuning

Two settings dominate the rest:

- **Pinning.** Decode is memory-bandwidth-bound. Confine the process to one
  NUMA node's physical cores (`taskset` / `numactl`); spanning sockets or
  including SMT siblings costs more than most other tuning. Note that OV
  sizes its thread pool from the socket's core count and does not narrow it
  to the affinity mask, so a mask smaller than the socket oversubscribes.
- **`OMP_NUM_THREADS`.** Under `OV_LM_HEAD=0` (the CPU default), `lm_head` runs on
  torch/oneDNN and this governs it. Leaving it unset suits small models;
  larger ones need it set explicitly.

Relative standing against vLLM eager and `torch.compile + inductor` depends
on the model, dtype, core count and pinning, so measure your own workload
rather than relying on a quoted number.

## Benchmarking

`scripts/bench_run.py` runs the eager-vs-OV A/B: it loads the model on each
path, runs warmup + a short run + a full run, reports steady-state throughput
for both, and compares the two output strings byte-for-byte (greedy decode,
so they must match). Exit code is non-zero if the texts differ.

```bash
taskset -c 0-39 python -m openvino.frontend.pytorch.torchdynamo.vllm.scripts.bench_run \
    --model meta-llama/Llama-3.2-1B-Instruct \
    --max-new-tokens 128
```

`taskset` (or `numactl`) is required on multi-socket systems to keep threads
and memory on one NUMA node; the plugin warns at startup when the process is
not pinned. To also bind memory:

```bash
numactl --cpunodebind=0 --membind=0 -- \
  taskset -c 0-39 \
  python -m openvino.frontend.pytorch.torchdynamo.vllm.scripts.bench_run \
    --model meta-llama/Llama-3.2-1B-Instruct \
    --max-new-tokens 128 --mode openvino
```

| Flag | Default | Purpose |
|---|---|---|
| `--model` | TinyLlama-1.1B-Chat-v1.0 | HF id or local path. |
| `--prompt` | "The capital of France is " | Generation prompt. |
| `--max-new-tokens` | 64 | Tokens generated per measurement run. |
| `--skip-warmup-tokens` | 5 | First N tokens excluded from steady-state throughput. |
| `--dtype` | bfloat16 | One of `bfloat16` / `float16` / `float32`. |
| `--max-model-len` | 2048 | Sequence length for vLLM's KV-cache sizing. |
| `--mode` | both | `eager`, `openvino`, or `both`. |

Reading the output:

- **`full`** — total output tokens divided by the wall time of the timed
  `.generate()` call. Includes the first-token cold cost.
- **`steady`** (`skip N`) — subtracts the first N tokens of time and count.
  This is the amortized decode rate, and the number to quote.
- **`match: True`** — OV output matches eager byte-for-byte at
  temperature=0. If False, either a fusion produced semantically wrong code
  or the model has a bf16 numerical-drift point that flips a token at greedy;
  read the failing text before assuming a bug. bf16 is not a stable regime
  for byte-exact comparison — the regression test pins float32 for that
  reason.

## Tests

```bash
python -m pytest tests/vllm_tests -v
```

Covers eager-vs-OV output equality, dynamic shapes, lm_head weight reload,
and the advanced-feature surface (logprobs, continuous batching, grammar,
beam search, speculative decoding, prefix caching, custom logits processors).

## Troubleshooting

- **`KeyError: 'openvino'` from torch.compile**: the OV pytorch frontend was
  not installed, or `entry_points.txt` doesn't list
  `[torch_dynamo_backends] openvino = openvino.frontend.pytorch.torchdynamo.backend:openvino`.
  Reinstall the OV Python wheel.
- **`AttributeError: 'LayerName' object has no attribute 'type'`**: you did
  not call `set_pre_import_env()` before `import vllm`. See Usage.
- **`ValueError: could not broadcast input array from shape (N, 4096) into
  shape (N, 2048)`**: `custom_ops: ["none"]` is missing from
  `compilation_config`.
- **`ValueError: Field 'level' not found in CompilationConfig`**: you are on
  a newer vLLM that renamed `level` to `mode`. Use `{"mode":
  "STOCK_TORCH_COMPILE", ...}`. vLLM 0.25.x used `level=3`; 0.26+ uses
  `mode`.
- **`expect kvcache type bf16, current: f16`** (or any other pair) from
  `compile_model`: you set only one of `OV_INFERENCE_PRECISION_HINT` /
  `OV_KV_CACHE_PRECISION`, or set them to different types. Set both to the
  same value, or unset both.
- **First `generate()` hangs at `Processed prompts: 0%`**, with
  `shm_broadcast.py` warning "No available shared memory broadcast block
  found in 60 seconds": the worker is stuck inside `posix_memalign` / TBB /
  glibc heap-lock contention during the first OV infer. This was a rank-4
  KV-cache layout bug fixed in `side_channel.py` — rebuild OpenVINO from a
  current `vllm_dev`. To confirm before rebuilding, set
  `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800` and `py-spy dump --native` the
  worker; the stack pins in `libopenvino_intel_cpu_plugin.so`.
- **`free(): invalid size` under `LD_PRELOAD=libtcmalloc`**: seen on some
  vLLM 0.25.x releases. Unset `LD_PRELOAD` and use `MALLOC_ARENA_MAX=4`.
- **`libnvrtc.so.13: cannot open shared object file`**: a CUDA-flavored torch
  or torchvision was resolved. Reinstall with
  `--extra-index-url https://download.pytorch.org/whl/cpu` and check that
  `python -c "import torch; print(torch.__version__)"` ends in `+cpu`.
- **Bimodal fast/slow throughput across runs**: usually accumulated ghost
  workers or `/dev/shm/__KMP_REGISTERED_LIB_*` files from prior crashed runs:
  ```bash
  pkill -9 -f "VLLM::"
  rm -f /dev/shm/__KMP_REGISTERED_LIB_*
  ```
- **A fusion did not fire**: set `OV_PERF_COUNT_OUT=/tmp/ov.log` and inspect.
  `LLMMLP`, `FullyConnected`, `QKVProjection` and `PagedAttentionExtension`
  should each appear once per layer per decode step.

## Limitations

- Runs on CPU and GPU; NPU support will be added in the future (see
  [Device support](#device-support)). On GPU, hybrid Gated DeltaNet / Mamba
  models are not supported yet.
- `compilation_config["mode"]` must be `STOCK_TORCH_COMPILE`. `VLLM_COMPILE`
  invokes vLLM's own `torch.compile` wrapper and would double-wrap.
- f16 models execute with bf16 compute, not f16 (see Precision).
- Continuous batching, prefix caching, and paged attention are unaffected and
  continue to work.
- **Tensor parallelism is not supported.** `tensor_parallel_size > 1` fails
  during graph compilation.

## Layout

| File | Role |
|---|---|
| `plugin.py` | `vllm.general_plugins` entry point. Patches `CPUModelRunner.load_model` to wrap `model.forward` with `torch.compile(backend="openvino", options={"vllm": True})`. |
| `paged_attention.py` | Custom `torch.ops.ov_ext.paged_attention` op + FX rewrite that converts vLLM's `auto_functionalized_v2(unified_attention_with_output, ...)` HOP nodes into it, so the OV pytorch frontend translates the call to `PagedAttentionExtension`. |
| `side_channel.py` | At infer time, binds the `__pa__<layer>__<field>` Parameters (KV cache, block tables, past_lens, ...) from `vllm.forward_context.get_forward_context()`. |
| `lm_head.py` | Optional OV-compiled `lm_head`, gated on `OV_LM_HEAD`. |
| `embedding.py` | Input-embedding lookup from the checkpoint's NNCF int4/int8 table, gated on `OV_INT4_EMBEDDING` / `OV_INT8_EMBEDDING`. |
| `preset.py` | `options["vllm"] = True` mega-preset that expands into per-flag defaults plus OV CPU-config defaults. |
| `compile_hooks.py` / `runtime_hooks.py` | Helpers called from the generic `torchdynamo/compile.py` and `torchdynamo/execute.py` so the standalone `torch.compile(backend="openvino")` path stays free of vLLM-specific code. |
| `scripts/bench_run.py` | Manual A/B: runs the same prompt through vLLM eager and vLLM+OV, compares output text and reports steady-state throughput. |
