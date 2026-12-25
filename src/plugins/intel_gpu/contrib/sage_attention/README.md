# SageAttention (INT8 Q·Kᵀ) OpenCL kernel for Intel Xe2 / Xe3 GPUs

This folder documents and provides a standalone OpenCL benchmark for the Intel GPU plugin's SageAttention SDPA implementation: forward scaled dot-product attention with INT8 Q·Kᵀ on XMX (DPAS) and FP16/BF16 P·V with FP32 accumulation, with hardware- and shape-class-aware static dispatch across Intel Xe2 (Lunar Lake, Arc Pro B70) and Xe3 (Panther Lake) GPUs.

The kernel is **wired into the `intel_gpu` plugin** as `ocl::sdpa::sage` (`src/graph/impls/ocl_v2/sdpa/sdpa_sage.{hpp,cpp}`, `src/graph/impls/ocl_v2/sage_attention.cl`) and is **disabled by default**. Users can manually opt in or turn it off via `ov::intel_gpu::hint::enable_sage_attention` (`GPU_ENABLE_SAGE_ATTENTION`).

| File | Purpose |
|---|---|
| `../../src/graph/impls/ocl_v2/sage_attention.cl` | The dispatched kernel source: four kernels (`sage_k_centre`, `sage_quantize_q`, `sage_quantize_k`, `sage_attention`), hardware/shape-class dispatch table, and `[B, S, H, D]` / `[B, H, S, D]` layout support. |
| `../../src/graph/impls/ocl_v2/sdpa/sdpa_sage.{hpp,cpp}` | `ocl::sdpa::sage` SDPA `ImplementationManager` and `PrimitiveImplOCL` registered ahead of `SDPAOpt` in `registry/sdpa_impls.cpp`. |
| `bench_opencl.cpp` | A standalone host program (plain OpenCL, no OpenVINO or PyTorch). It builds `../../src/graph/impls/ocl_v2/sage_attention.cl` with queried device facts and shape class, runs the four stages, times them with OpenCL events and optionally checks the output against an FP64 CPU reference. |

## 1. What it computes

$$
O = \operatorname{softmax}\left(\frac{QK^{T}}{\sqrt D}\right)V
$$

with optional bottom-right-aligned causal masking (query `i` sees key `j` when `j <= i + Skv - Sq`).

| | Supported |
|---|---|
| Input / output types | FP16 or BF16 (compile time) |
| Head size D | 64 or 128 (compile time) |
| Layout | Contiguous `[B, S, H, D]` for Q, K, V and the output |
| Heads | MHA and GQA (`Hq % Hkv == 0`); Q and KV sequence lengths may differ (cross-attention) |
| Masking | None, or causal (runtime flag) |
| Not supported | Arbitrary attention masks or biases, dropout, a scale other than `1/sqrt(D)`, strided or `[B, H, S, D]` inputs |

## 2. Algorithm

1. **K centre (`sage_k_centre`).** Estimates one mean vector `k_m` per (batch, KV head). Sequences shorter than 2048 use every key; longer ones sample a 64-row tile every 512 rows. K is quantised as `K - k_m`. This is exact for attention: `q·k_m` is the same for every key in a score row, and softmax cancels a row constant.
2. **Q quantisation (`sage_quantize_q`).** Per token, symmetric INT8 (`absmax / 127`, round to nearest even). The factor `log2(e) / sqrt(D)` is folded into the Q scale so the attention loop can use `exp2`.
3. **K quantisation (`sage_quantize_k`).** Centres each key, quantises it per token to INT8 and writes it directly in the INT8 DPAS B-operand layout.
4. **Attention (`sage_attention`).** A FlashAttention-style streaming loop. One 16-lane subgroup owns 16 query rows; the work-group holds 256 rows at D=128 and 128 rows at D=64. For each KV tile (32 keys at D=128, 64 at D=64) it computes INT8 DPAS scores, dequantises them with the two per-token scales, applies the padding and causal masks, updates the online-softmax state and accumulates P·V with FP16/BF16 DPAS into FP32. V is read raw from `[B, S, H, D]` through 2D block reads with the VNNI transform, so V needs no packing pass. No score or probability matrix is written to memory.

Causal attention stops each subgroup at the last KV tile its rows can see, and launches the heaviest Q blocks first.

## 3. Host contract

### Buffers

`QTile` is 256 for D=128 and 128 for D=64. `SqPad` is `Sq` rounded up to `QTile`; `SkvPad` is `Skv` rounded up to 64.

| Buffer | Shape | Type | Written by | Read by |
|---|---|---|---|---|
| `q` | `[B, Sq, Hq, D]` | FP16/BF16 bits (`ushort`) | caller | `sage_quantize_q` |
| `k` | `[B, Skv, Hkv, D]` | FP16/BF16 bits (`ushort`) | caller | `sage_k_centre`, `sage_quantize_k` |
| `v` | `[B, Skv, Hkv, D]` | FP16/BF16 bits (`ushort`) | caller | `sage_attention` |
| `k_mean` | `[B, Hkv, D]` | `float` | `sage_k_centre` | `sage_quantize_k` |
| `q8` | `B·Hq·SqPad·D` bytes (INT8 DPAS A-operand layout) | `char` | `sage_quantize_q` | `sage_attention` |
| `q_scale` | `[B, Hq, SqPad]` | `float` | `sage_quantize_q` | `sage_attention` |
| `q_bound` | `[B, Hq, SqPad]` | `float` | `sage_quantize_q` | `sage_attention` |
| `k8_packed` | `[B, Hkv, SkvPad/16, D/32, 8, 16]` | `uint` | `sage_quantize_k` | `sage_attention` |
| `k_scale` | `[B, Hkv, SkvPad]` | `float` | `sage_quantize_k` | `sage_attention` |
| `k_bound` | `[B, Hkv, SkvPad/16]` | `float` | `sage_quantize_k` | `sage_attention` |
| `out` | `[B, Sq, Hq, D]` | FP16/BF16 bits (`ushort`) | `sage_attention` | caller |

All intermediate buffers are fully written by the quantisation kernels, including the padded rows, so they need no clearing. Their total size is about `Sq·Hq·D + Skv·Hkv·D` bytes plus small scale arrays; nothing grows as `Sq × Skv`.

### Launch sequence

Enqueue in this order on one in-order queue (or chain events): stage 1 must finish before stage 3, and stages 2 and 3 before stage 4.

| # | Kernel | Arguments | Global size | Local size |
|---|---|---|---|---|
| 1 | `sage_k_centre` | `k, k_mean, B, Skv, Hkv` | `(B·Hkv·256)` | `(256)` |
| 2 | `sage_quantize_q` | `q, q8, q_scale, B, Sq, Hq, SqPad, q_bound` | `(B·Hq·QTile, SqPad/QTile)` | `(QTile, 1)` |
| 3 | `sage_quantize_k` | `k, k_mean, k8_packed, k_scale, B, Skv, Hkv, SkvPad, k_bound` | `(B·Hkv·ceil(SkvPad/128)·128)` | `(128)` |
| 4 | `sage_attention` | `q8, q_scale, k8_packed, k_scale, v, out, B, Sq, Skv, Hq, Hkv, SqPad, SkvPad, causal, q_bound, k_bound` | `(ceil(Sq/QTile)·QTile, B·Hq)` | `(QTile, 1)` |

All integer arguments are `int`. For causal attention, `Skv >= Sq`.

### Build options

Build one program per `(D, dtype)` pair:

```text
-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread -DSAGE_HEAD_DIM=<64|128> -DSAGE_INPUT_BF16=<0|1>
```

`-cl-intel-256-GRF-per-thread` is required for performance: the kernel is tuned for 256 GRF and does not spill in any of the four configurations.

Optional macros:

| Macro | Default | Effect |
|---|---|---|
| `SAGE_WG_SYNC_MIN_KV` | 4096 | KV length at which the work-group's subgroups advance through the KV loop in lockstep (split barrier). **Use 8192 for LTX-2.3** (+2–3% at 6K tokens, neutral at 13K and 33K). |
| `SAGE_FMA_SCORE` | 1 | Folds the Q scale into the `exp2` argument (one FMA fewer per score). |
| `SAGE_MAX_SKIP` | 1 | Skips the block-max update when a Cauchy–Schwarz bound (`q_bound`, `k_bound`) proves the running maximum cannot change. Exact up to rounding. |
| `SAGE_SKIP_T` | 80 (BF16), 12 (FP16) | Headroom of the skip test; keeps P within the FP16/BF16 range. |

`SAGE_FMA_SCORE` and `SAGE_MAX_SKIP` only change rounding; accuracy against FP32 is the same with them on or off. The remaining macros (`SAGE_K8_PREFETCH`, `SAGE_V_PREFETCH`, `SAGE_V_ROWS`, `SAGE_WG_SYNC`, `SAGE_Q_RELOAD`, `SAGE_HOIST_ONES`) are tuning switches whose defaults were chosen on the B70.

### Device requirements

The device must expose these extensions; check `CL_DEVICE_EXTENSIONS` and fall back to the existing SDPA kernels otherwise:

- `cl_intel_subgroup_matrix_multiply_accumulate` (`intel_sub_group_i8_i8_matrix_mad_k32`, `..._f16_f16_...`, `..._bf16_bf16_..._k16`)
- `cl_intel_subgroup_2d_block_io` (V transform loads and prefetch)
- `cl_intel_split_work_group_barrier`
- `cl_intel_bfloat16_conversions`
- `cl_intel_subgroups`, `cl_intel_subgroups_short`, `cl_intel_subgroup_buffer_prefetch`, `cl_khr_fp16`, and a required subgroup size of 16

## 4. Results on LTX-2.3

Measured on an Arc Pro B70 with OpenVINO 2026.4, where the plugin selects `ocl::sdpa::opt` (89–99 TFLOPS) for these calls. Inputs are FP16 at the exact LTX-2.3 shapes (32 heads, no GQA). Times cover the whole SDPA call: all four Sage stages, and for OpenVINO the SDPA kernel alone (the separate permute kernel OpenVINO adds for `[B, S, H, D]` inputs is not counted, which favours OpenVINO).

| Resolution | Site | B | OpenVINO SDPA | Sage speedup |
|---|---|---|---|---|
| 768x512 | video self-attention (6144 × 6144, D=128) | 2 / 1 | 12.51 / 6.47 ms | 1.27× / 1.22× |
| 768x512 | text cross-attention (6144 × 1024, D=128) | 2 / 1 | 2.42 / 1.21 ms | 1.10× / 1.11× |
| 1216x704 | video self-attention (13376 × 13376) | 2 / 1 | 58.9 / 29.5 ms | 1.16× / 1.16× |
| 1216x704 | text cross-attention | 2 / 1 | 4.95 / 2.53 ms | 1.06× / 1.08× |
| 1920x1088 | video self-attention (32640 × 32640) | 2 / 1 | 373 / 178 ms | 1.28× / 1.21× |
| 1920x1088 | text cross-attention | 2 / 1 | 12.2 / 5.97 ms | 1.05× / 1.05× |
| all | audio sites (D=64, 126 audio tokens) | – | 0.005–1.4 ms | 0.10–0.73× (slower) |

Use Sage on the video self-attention and text cross-attention sites only, and keep the audio sites on the existing SDPA. LTX-2.3's text cross-attention mask is always all-visible (the connectors fill prompt padding with learned registers), so those calls are mask-free in practice.

Per denoising step, attention time drops from 1.50 to 1.24 s at 768x512, 6.22 to 5.40 s at 1216x704 and 36.3 to 29.4 s at 1920x1088. With the linear layers estimated from a FLOP model at 110 TFLOPS, that is an estimated end-to-end speedup of 1.03×, 1.04× and 1.11×. These are estimates; the kernel has not yet run inside an OpenVINO LTX-2.3 pipeline.

**Accuracy.** On real LTX-2.3 activations (blocks 8/24/40 at several denoising steps):

- Relative L2 distance of the Sage output from OpenVINO's own FP16 SDPA output: 0.0046–0.0051 on video self-attention and 0.0067–0.0089 on text cross-attention. OpenVINO's SDPA is itself 0.0002–0.0003 from exact FP32.
- Against exact FP32 on video self-attention: relative L2 0.0057 mean, 0.0103 max; worst per-head cosine 0.9996.
- A full LTX-2.3 768x512 generation with Sage on these sites produced a video that differs from the SDPA run by no more than two SDPA runs differ from each other, and is visually identical.

## 5. Standalone check and benchmark

`bench_opencl.cpp` needs only an OpenCL ICD and headers. It reads `sage_attention.cl` from the current directory, and appends extra build options from `$SAGE_OCL_OPTIONS`.

```bash
cd src/plugins/intel_gpu/contrib/sage_attention
g++ -O2 -std=c++17 bench_opencl.cpp -lOpenCL -o /tmp/sage_bench     # or link libOpenCL.so.1 directly

# correctness against an FP64 CPU reference (small shape)
/tmp/sage_bench --b 1 --sq 300 --sk 384 --hq 8 --hkv 4 --noncausal --large-grf --check

# LTX-2.3 768x512 video self-attention, FP16
SAGE_OCL_OPTIONS=-DSAGE_WG_SYNC_MIN_KV=8192 \
  /tmp/sage_bench --b 2 --sq 6144 --sk 6144 --hq 32 --hkv 32 --d 128 --noncausal --fp16 --large-grf --warmup 100 --iters 200
```

Options: `--b --sq --sk --hq --hkv --d` set the shape (defaults: causal, BF16, D=128); `--noncausal`, `--fp16`, `--large-grf` (adds `-cl-intel-256-GRF-per-thread`; always pass it), `--warmup`, `--iters`, `--check`. Sub-millisecond timings are clock-sensitive; use at least 100 warm-up iterations.

At `B=1, Sq=300, Skv=384, Hq=8, Hkv=4`, BF16, non-causal, `--check` reports a max absolute error of 2.6e-4 and an RMS error of 5.1e-5. Use absolute error: BF16 output rounding and INT8 scores inflate relative error near zero.

## 6. Further validation

Besides LTX-2.3, the kernel has been run in long-context LLM prefill: on Qwen3-Omni-30B-A3B at 63K tokens (causal, GQA 32/4), it scored 68.5 on RULER against 67.6 for torch SDPA over 42 paired prompts.

Standalone speed on the B70 (BF16, Hq=32, Hkv=4, all four stages):

| S | D | causal | ms |
|---:|---:|:---:|---:|
| 2048 | 128 | yes / no | 0.40 / 0.56 |
| 4096 | 128 | yes / no | 1.30 / 2.26 |
| 8192 | 128 | yes / no | 4.24 / 8.16 |
| 16384 | 128 | yes / no | 17.9 / 34.6 |
| 16384 | 64 | yes / no | 11.1 / 21.5 |

The attention loop is limited by vector-instruction issue (dequantisation, softmax, the P conversion), not by XMX throughput or memory bandwidth. At 6K tokens the attention stage is 92% of the call and Q+K quantisation 8%; for text cross-attention Q quantisation is 19%.

## 7. Plugin integration, dispatch, and configuration

- **Plugin wiring**: `ocl::sdpa::sage` (`src/graph/impls/ocl_v2/sdpa/sdpa_sage.{hpp,cpp}`) is registered in `src/graph/registry/sdpa_impls.cpp` ahead of `SDPAOpt`, and embeds `src/graph/impls/ocl_v2/sage_attention.cl` via `ocl_v2/sources.cmake`.
- **Turning SageAttention on and off**: controlled by the dedicated GPU plugin property `ov::intel_gpu::hint::enable_sage_attention` (`"GPU_ENABLE_SAGE_ATTENTION"`, default `false`).
  - C++: `core.compile_model(model, "GPU", ov::intel_gpu::hint::enable_sage_attention(true))`
  - Python: `core.compile_model(model, "GPU", {"GPU_ENABLE_SAGE_ATTENTION": True})` or `ov.properties.intel_gpu.hint.enable_sage_attention(True)`
  - When disabled (`false`), `SDPASage::validate_impl()` returns `false` and the plugin uses the standard SDPA implementations unchanged. When enabled (`true`), eligible SDPA ops (Intel Xe2/Xe3 with XMX, FP16/BF16, D=64/128, `[B, H, S, D]` or `[B, S, H, D]`, default scale, no arbitrary attention mask) run `ocl::sdpa::sage`, and all other SDPA ops fall back automatically to `SDPAOpt` / `SDPARef`.
- **Hardware and shape-class dispatch**: `sage_attention.cl` selects `(SAGE_Q_SUBGROUPS, SAGE_K8_PREFETCH, SAGE_WG_SYNC, SAGE_V_ROWS)` statically from queried device topology (`DEVICE_THREADS_PER_EU`, `DEVICE_XE_CORES`) and KV sequence length class (`0: Skv < 8192`, `1: 8192 <= Skv < 65536`, `2: Skv >= 65536`). For dynamic shapes, `SDPASageImpl` stages all three shape classes and dispatches per call based on the live `Skv`.
- **Dispatched vs original B70-tuned kernel (BF16, D=128, 14 Qwen3-Omni & Qwen3-VL shapes, all 19 correctness cases passing)**:
  - **Arc Pro B70** (`0xe223`, 2200 MHz): **1.082×** geomean speedup (1.071×–1.097×, 0 regressions).
  - **Panther Lake (PTL)** (`0xb082`, 2200 MHz): **1.050×** geomean speedup (0.994×–1.122×, 0 regressions).
  - **Lunar Lake (LNL)** (`0x64a0`, 1800 MHz): **1.092×** geomean speedup (1.076×–1.102×, 0 regressions).
