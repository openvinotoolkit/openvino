# sdpa_ocl: OpenCL SDPA and paged-attention kernels

`sdpa_ocl` is a plain OpenCL C implementation of scaled dot-product attention. It is built on the XMX DPAS builtins
(`cl_intel_subgroup_matrix_multiply_accumulate`) and, on SG16 devices, on 2D block IO (`cl_intel_subgroup_2d_block_io`).
It serves the `scaled_dot_product_attention` primitive and the PREFILL / MIXED stages of `paged_attention`. A second
kernel, `sdpa_ocl_decode`, serves the paged-attention GENERATE stage. Together they replace the oneDNN-microkernel based
`sdpa_micro`, which has been removed.

This document covers the structure of the kernels and their host code, and the known issues. Code comments keep the
short "why" at each site and point to the sections here.

## Where it runs

| Primitive / stage | Generator (stage) | Kernel | Gate |
|---|---|---|---|
| SDPA, several queries | `SDPAOclGenerator(prefill)` (`ocl_multi_tokens`) | `sdpa_ocl.cl` (`sdpa_ocl_prefill`) | `SDPAOpt::sdpa_ocl_serves_op()` in `sdpa_opt.cpp`: `dpas_lane_op_supported()` (lane, knob, `dpas_sdpa_op_supported()`), then `SDPAOclGenerator::supported()` |
| SDPA, one query | `SDPAOclGenerator(!prefill)` (`ocl_single_token`) | `sdpa_ocl.cl` (`sdpa_ocl_mixed`) | the same |
| PA PREFILL / MIXED | `SDPAOclGenerator(true)` / `(false)` | `sdpa_ocl.cl` | `paged_attention_opt.cpp`: `choose_sdpa_ocl()` at construction, `can_use_sdpa_ocl_for()` per dispatch |
| PA GENERATE | `SDPAOclDecodeGenerator` | `sdpa_ocl_decode.cl` | `SDPAOclDecodeGenerator::supported()` |

Which kernel serves each stage on each device. The device predicates are in
`include/intel_gpu/primitives/paged_attention.hpp`. Where `sdpa_ocl` refuses an op (head size, page kind, scores
output, alibi, adaptive R-KV, ...), the kernel in the last column runs.

| Stage | xe_hpc, Xe2+ XMX (SG16) | xe_hpg XMX: DG2, ARL-H (SG8) | non-XMX, unknown arch |
|---|---|---|---|
| SDPA, prefill | `sdpa_ocl` (3) | `sdpa_ocl` | `sdpa_opt` |
| SDPA, one query | `sdpa_ocl` (3) | `sdpa_opt` (1); other heads `sdpa_ocl` | `sdpa_opt` |
| SDPA, per-channel KV | `sdpa_ocl` | `sdpa_ocl`; one query `sdpa_opt` (4) | `sdpa_ref` |
| PA PREFILL | `sdpa_ocl` | `sdpa_ocl` (xe_hpg PA PREFILL kernel) | `sdpa_opt` |
| PA MIXED | `sdpa_ocl` | `sdpa_ocl` | `paged_attention_opt.cl` |
| PA GENERATE | `sdpa_ocl_decode` | `paged_attention_opt.cl` (2) | `paged_attention_opt.cl` |

- The lane is `paged_attention::sdpa_ocl_selected()`: XMX (`supports_immad`) and arch >= xe_hpg, in a build with
  oneDNN. The kernels do not use oneDNN, but the `ENABLE_ONEDNN_FOR_GPU` guards were kept, and without oneDNN the arch is
  unknown. The XMX check is needed because the xe_hpg arch also covers MTL, which has no XMX. xe_hp and unknown arches
  take the last column.
- xe_hpc takes the SG16 column exactly as Xe2 does, Xe2's tuned tilings included ("Tuning by arch"). It has never been
  measured on xe_hpc.
- `OV_GPU_ENABLE_SDPA_MICRO=0` moves every `sdpa_ocl` cell except PA GENERATE to the last column. The knob name
  (`enable_sdpa_micro`) dates from `sdpa_micro`.
- SDPA here means plain (non-paged) SDPA. Indirect SDPA (beam search) runs `sdpa_opt` with static shapes and in every
  step that reorders the beams (`need_indirect_load()`). A step without a reorder takes the table above. A plain int4
  KV cache (not the per-channel one) runs `sdpa_opt` everywhere.
- The per-channel row is the quantized cache that the GQA decomposition fuses into SDPA (`per_channel_kv_supported()`).
- A PA MIXED step with few new tokens per subsequence follows the small-GQA rule (below). PA GENERATE adds the
  finalization of `paged_attention_opt.cl` when it splits the keys into partitions.

Small GQA MIXED step on the token-major page: a GQA MIXED step with at most 16 new tokens per subsequence goes to
`select_gqa_multi_tokens_kernel()`. Where `sdpa_ocl` serves MIXED, it picks among three kernels (the
`token_major_gqa_*` helpers in `paged_attention_opt.cpp`):

- The GQA fallback of `paged_attention_opt.cl` while new tokens^2 x context is at most 320K (f16, u4) or 192K (i8).
- Above that, `pa_small_q_opt.cl` from a 1.5K context.
- Otherwise, and where `pa_small_q_opt.cl` cannot run, the fallback; for an f16 cache above 12 new tokens, `sdpa_ocl`.
- The thresholds scale with min(1, head size / 128).

An op that `sdpa_ocl` refuses keeps upstream's rule (`prefer_gqa_multi_tokens_fallback_kernel()`).
- (1) This applies at the heads `opt_stages_take_head()` accepts: 64 to 512 and even, and a head that is not a multiple of 16 only with
  an uncompressed K and V. Other heads take the SG8 single-token kernel. ARL-H with static shapes stays on `sdpa_opt`
  (`sdpa_ocl_plain_single_token_ok()`, gfx 12.74). That rule comes from upstream and was never measured against `sdpa_ocl`.
- (2) The SG8 reader of `sdpa_ocl_decode` exists but is not selected (`sdpa_ocl_decode_reader_available()`; see "xe_hpg
  reader (SG8)").
- (3) Rank-3 SDPA runs on SG16 only, at heads 64..256 that are multiples of 16 ("Rank-3 plain SDPA").
- (4) A step with more than one query reads the cache in the PREFILL kernels. A one-query step runs the opt single-token
  stage at the heads it takes that are multiples of 16, and the SG8 single-token kernel at other heads.

What every op needs:

- `SDPAOclGenerator::supported()` requires the lane and f16/bf16 Q and output.
- Plain SDPA also requires equal K and V head sizes (`dpas_sdpa_op_supported()`); paged attention does not.

How the impls are built:

- Paged attention adds the PREFILL and MIXED stages together, so both are compiled even when only one is dispatched. A
  MIXED stage that fails to compile therefore also takes down a PREFILL-only op.
- Each impl creates its generators in the default constructor, and the params constructor adds the stages. Every later
  decision reads `has_stage()`.
- A loaded or cloned impl is default-constructed and gets only `_order` back, so it must not re-derive the kernel choice
  from the device or the environment.

Defaults on Xe2 with no environment overrides:

| Kernel | Serves |
|---|---|
| `sdpa_ocl` | PA PREFILL and MIXED on f16, i8 BY_TOKEN, i8 and u4 BY_CHANNEL caches; plain SDPA f16 / bf16 prefill and single-token, plain i8 KV compression (asymmetric, planar), per-channel i8 / 4-bit KV, transposed V |
| `sdpa_ocl_decode` | PA GENERATE on f16, i8 BY_TOKEN, i8 and u4 BY_CHANNEL caches |

The plain int4 `sdpa_ocl` stage is compiled but never dispatched (see "Latent").

## Source layout

All paths are under `src/graph/impls/ocl_v2/`.

| File | Contents |
|---|---|
| `sdpa_ocl.cl` | The kernel: extension pragmas, batch-header and helper-header includes, the kernel body |
| `sdpa_ocl_config.cl` | Every compile-time macro: dtype and DPAS selection, derived tiling, DKS, mask / bidir predicates, PA page geometry, u4 labelling, 1D page mapping, and every host/kernel invariant as an `#error` |
| `sdpa_ocl_mask.cl` | Mask helpers: bidirectional image-group boundary scans and the full 2D mask tile |
| `sdpa_ocl_qk_load.cl` | Q staging, the per-k0 K hoists (plain comp, PA pages, PA comp, u4 1D page) and the K tiles (block reads, Kc, gathers) |
| `sdpa_ocl_v_load.cl` | V page base, Vc prefetch and the V tiles (block reads, comp fold and dequant, Vc, gathers, transposed V) |
| `sdpa_ocl_hpg_pa_prefill.cl` | The xe_hpg PA PREFILL kernel. `sdpa_ocl.cl` includes it in place of its own kernel when `HPG_PA_PREFILL` is set |
| `sdpa_ocl_decode.cl` | The decode kernel (self-contained) |
| `sdpa_ocl_hpg_decode.cl` | The SG8 decode reader. `sdpa_ocl_decode.cl` includes it when `SUBGROUP_SIZE` is 8; it is not compiled today |
| `sdpa/sdpa_gen_ocl.{hpp,cpp}` | `SDPAOclGenerator`: gate, tiling (`choose_config()`), jit constants (one function per concern), arguments, dispatch |
| `sdpa/sdpa_gen_ocl_decode.{hpp,cpp}` | `SDPAOclDecodeGenerator` |
| `sdpa/sdpa_ocl_utils.hpp` | Host helpers shared by both generators: `get_tuned_arch()`, environment switches, block2d rules, page geometry, sink and I/O layout jit |
| `sdpa/sdpa_ocl_hpg.hpp` | A host-side view of the tilings and the decode tuning, without `kernel_impl_params`, for the host-only tests |
| `sdpa/sdpa_opt.cpp`, `sdpa/paged_attention_opt.cpp` | The impls that stage `sdpa_ocl` / `sdpa_ocl_decode` next to the opt kernels and pick the stage per dispatch |

`common_utils/kernels_db_gen.py` embeds the kernels at build time, and a few of its rules shape the header split:

- A non-batch `#include "x.cl"` is inlined once per kernel. A second include of the same file is dropped, and an include
  that cannot be resolved is silently replaced by nothing. Each header therefore ends with a sentinel
  (`#define SDPA_OCL_<NAME>_INL 1`), and `sdpa_ocl.cl` checks it with an `#error`.
- An `#undef` is appended to every `#define`, except a bodyless `#ifndef X` / `#define X` pair. A classic include
  guard would make the second kernel of a batched program skip the header, so the headers have none.
- Batched kernels share one OpenCL program, so helper functions must be decorated with `FUNC(name)` /
  `FUNC_CALL(name)`. `OV_GPU_MAX_KERNELS_PER_BATCH=1` hides name collisions.
- The `.cl` list is globbed at configure time, so a new `.cl` file needs a CMake re-run.
- The minimizer strips comments, so a comment-only change provably leaves the embedded text unchanged.

### Kernel helpers

The K / V / Q load variants live in the headers as `FUNC()` helpers. The kernel body keeps the skeleton:

- setup, pointer bumps, surface fixups and SLM declarations;
- key-range arithmetic and the k0 loop control;
- the qB / pA SLM reads and both DPAS nests;
- masking, the running max, every barrier, the softmax, the alpha select chain and the epilogue.

Each call site picks its variant with a one-level `#if` chain, and each helper is guarded by the same condition. A
helper must compile to the same ISA as the inline code would. The rules that keep it that way:

- Mark helpers `SDPA_OCL_INLINE` (`__attribute__((always_inline))`). A plain `inline` helper is inlined too, but it
  moves the module to another optimization pipeline and changes the ISA of unrelated configurations.
- Pass `size_t lane` for size_t arithmetic and `int lane_i` (converted by the caller) for int arithmetic. A cast of a
  widened parameter inside a helper folds differently from the inline code.
- Keep branches on values that are compile-time constants in some configuration at the call site. The inliner prunes
  them at clone time.
- Pass coordinates as their leaves (`VcD_x0`, `sg_j0_sv`) and add them inside the helper, never as one pre-added
  argument.
- Do not declare arrays inside helpers: the caller declares scratch arrays and passes them as `__private` pointers.
  Loop-carried outputs (`q_pack`) are out-parameters.
- Make unrolled trip counts macros. Index private arrays only with unrolled constants: IGC keeps a runtime-indexed
  array in scratch even when the index is subgroup-uniform. Pointer parameters carry `__private` / `__global`. Use no
  structs and no globals.
- Helpers that use a prelude macro reading `shape_info` in dynamic builds (`MSK_*`, `KEY_COMP_OFF`, `VAL_COMP_OFF`) take
  `OPTIONAL_SHAPE_INFO_ARG` and are called with `OPTIONAL_SHAPE_INFO_TENSOR`.

## sdpa_ocl

### Kernel flow

1. Q is staged to SLM (`Q_slm`) cooperatively. The `q_blocks x DKS_ACTIVE` tiles (query block x depth tile) are dealt
   round-robin over all subgroups.
2. The key range is bounded: `causal_k` is the causal upper bound and `window_k0_begin` the sliding-window lower bound.
   Both are extended for bidirectional image groups ("Key-range bounds").
3. For every `kq_wg_tile_keys` key tile `k0`:
   - K is loaded per depth tile and multiplied with DPAS. A = K (`lane == head dim`, 8 keys per row block) and
     B = Q from SLM, so the score tile lands `lane == query`.
   - The masks are applied, and the running max is combined across subgroups with an SLM atomic max (`S_max_slm`).
   - The exponentials go to `S_slm` in the input's 16-bit type, and the previous output is rescaled by alpha. The alpha
     index is a runtime value, so the code uses a select chain instead of a runtime-indexed array, which would live in
     scratch.
   - S*V: A = the score tile from SLM (`lane == key`) and B = V in VNNI layout (`lane == value column`).
4. The output is divided by the summed denominators (`S_sum_slm`) and stored.

`MICRO_MATH=1` reproduces `sdpa_micro`'s rounding: the raw maxima are subtracted before scaling, keys are summed in
order, and each S*V key tile is accumulated from zero and added afterwards (`A_tile1`). It is on for PA PREFILL f16
without a sink, alibi, sliding window or token_type_ids, except the `d_max` 512 tile and xe_hpg. Plain SDPA never uses
it.

Scale sign: the running maxima and every mask (`-INFINITY` keys, `mask * iscale`) live in the raw score domain, which
orders the scores like the scaled ones only for a scale above 0.
- A plain-SDPA constant scale that is not above 0 stays off the kernel (`SDPAOpt::dpas_sdpa_op_supported()`,
  `is_fused_sdpa_ocl_3d_faster()`). Paged attention does not check its scale.
- A negative runtime scale runs as `(-q).k * |scale|`: the Q staging flips the sign bit of every 16-bit Q element
  (`q_sign_flip`), and the kernel uses `|scale|` and `|iscale|`. Builds with a constant scale do not contain it.
- A runtime scale of 0 (also -0) runs as `0.k * 1`: the Q staging clears Q (`q_keep`) and `scale` = `iscale` = 1, so the
  scores are the mask (and the sink) alone, as in the reference. A Q holding NaN or Inf then gives a finite output, where
  the reference gives NaN.

### Tiling

The host picks the tiling in `choose_config()`, through the per-head-size tables of `solve_tiling()`, the tuned tilings
("Tuning by arch") and the `SDPA_OCL_KQ_*` overrides. It then derives the S*V split with `solve_sv_split()`:

- KQ: each subgroup computes a `kq_sg_tile_keys x kq_sg_tile_queries` score tile, and a workgroup has
  `kq_sg_per_wg_keys x kq_sg_per_wg_queries` subgroups (`sg_per_wg`). `kq_sg_tile_keys` is 16 or 32.
- S*V: the same subgroups are re-split into `sv_sg_per_wg_scores x sv_sg_per_wg_values`. Each owns `sv_sg_tile_scores`
  queries and `sv_sg_tile_values` value columns.

The invariants are `#error` checks, because a violation does not fail; it silently leaves part of the output
uncomputed:

- the S*V split uses exactly `sg_per_wg` subgroups;
- its score tiles cover `kq_wg_tile_queries` and its value tiles cover `V_HEAD_SIZE`;
- the tiles are multiples of the subgroup size and of the 8 DPAS rows;
- every subgroup's score rows nest inside the KQ query tile it rescales (`alpha[]`).

`sdpa_ocl_tiling_test.cpp` checks them per subgroup on the host.

`solve_sv_split()` serves two cases:

- `k_head_size != v_head_size`: the split is re-derived for `vd_max`, and the KQ side (with it the PA query-block
  stride) stays. Tier 2 retries with a 64-key x 64-query KQ workgroup tile, where a narrow V head would otherwise leave
  score tiles below the DPAS minimum.
- The `SDPA_OCL_KQ_*` overrides: `sg_per_wg` comes from the KQ side and is what the dispatch launches, so S*V is
  re-derived for the same count.

`tiling_fits_device()` keeps local memory and the workgroup size within the device limits. Both `choose_config()` and
`supported()` use it, so overrides are judged too.

The depth axis is split into tiles:

- `DKS = D_MAX / DPAS_K`, where `D_MAX` is `K_HEAD_SIZE` rounded up to a power of two.
- `DKS_ACTIVE` bounds the KQ depth loop and the Q staging to the tiles that hold data (5 of 8 at head 72). For u4 it is
  rounded up to an even count.
- `D_MAX` itself stays, because the S*V split and the alpha nesting are derived from it.

256 GRF (`SDPA_OCL_256GRF`) halves the threads per EU, so a tiling takes it only where it removes spill.

### Tuning by arch

Each arch takes the settings of its tuned arch (`get_tuned_arch()`, `sdpa_ocl_utils.hpp`):

- xe_hpc and Xe2 take Xe2's.
- Xe3 takes Xe3's.
- xe3p and every later arch take Xe3p's.
- xe_hpg and older keep their own SG8 paths ("xe_hpg bring-up (DG2, SG8)").

Where the tuned arch has no setting of its own for a request, the previous tuned arch's applies, down to Xe2. With none,
the table tiling applies. Two dispatchers implement this with a fallthrough switch:

- `solve_tuned_tiling()` (`sdpa_ocl`) runs `solve_xe3p_tiling()`, then `solve_xe3_tiling()`, then
  `solve_xe2_tiling()`. Each picks among its `solve_<arch>_<stage>_tiling()` functions per stage: PA PREFILL, PA MIXED,
  plain PREFILL, plain decode. Those functions do not check the arch. `tiling_request` carries the stage and what the
  stage's tilings read.
- `get_decode_tuning()` (`sdpa_ocl_decode`) applies the overrides of `xe3_decode_tuning()` (`sg_per_wg`,
  `prefetch_dist`) to the Xe2 heuristic. A field that a tuned arch leaves unset keeps the older arch's value. Xe3p has
  no decode overrides of its own.

| setting | Xe2 | Xe3 | Xe3p |
|---|---|---|---|
| PA PREFILL | `solve_xe2_pa_prefill_tiling()` | Xe2's | `solve_xe3p_pa_prefill_tiling()` at `d_max` 128 / 256 / 512, else Xe2's |
| PA MIXED | `solve_xe2_pa_mixed_tiling()` | Xe2's | `solve_xe3p_pa_mixed_tiling()` at `d_max` 256 / 512, and at 64 / 128 with many heads; else Xe2's |
| plain PREFILL, `d_max` 128, f16 | the mirror tile on large static shapes (`solve_xe2_plain_mirror_tiling()`), else the table tile with the loop changes | `solve_xe3_plain_d128_tiling()`; Xe2's mirror tile where it applies | Xe3's |
| plain PREFILL, `d_max` 128, per-channel i8 | `solve_xe2_plain_prefill_i8_tiling()` | Xe2's | Xe2's |
| plain PREFILL, `d_max` 64 / 512 | `solve_xe2_plain_prefill_d64_tiling()` / `solve_xe2_plain_prefill_d512_tiling()` | Xe2's | Xe2's |
| plain decode | `solve_xe2_plain_decode_tiling()` | `solve_xe3_plain_d128_tiling()` at `d_max` 128 (f16, per-channel i8), else Xe2's | Xe3's |
| plain, `d_max` 512, per-channel i8 / u4 | `solve_xe2_plain_per_channel_d512_tiling()` | Xe2's | Xe2's |
| `sdpa_ocl_decode` | the heuristic | `xe3_decode_tuning()`: u4, head 128, kv group 3 / 4 take `SG_PER_WG` 4 and `PREFETCH_DIST` 0; else Xe2's | Xe3's |

Xe3p's PA PREFILL at `d_max` 128, 256 and 512 with `vd_max == d_max` (`solve_xe3p_pa_prefill_tiling()`): 32 x 32
subgroup tiles with the loop changes and the wide K reads (`WIDE_READS` 1), compiled with 512 GRF (`grf512`,
`-cl-intel-512-GRF-per-thread`; `SDPA_OCL_512GRF=0/1` overrides it).

- `d_max` 128 / 256: 4 x 4 subgroups (128 x 128) with `PREFETCH_V` and `MICRO_MATH`.
- `d_max` 512: 4 x 2 subgroups (128 x 64), no V prefetch and no `MICRO_MATH` (one S*V accumulator takes half of the 512
  GRF). A 128-query workgroup would need the whole 128 KiB of local memory for its Q tile alone.

512 GRF leaves 2 threads per EU on the Xe3p iGPU and 4 on the dGPU (IGC's VRT mode table), so `tiling_fits_device()`
caps a `grf512` workgroup at 16 subgroups on every Xe3p part. Sweeps on an Xe3p dGPU chose these tilings: Xe2's
32-subgroup workgroups at 256 GRF (16 x 64 tiles, 16 x 2 at `d_max` 128; 16 x 32, 8 x 4 at 256; 32 x 16, 8 x 4 at 512)
were slower there, and both the smaller workgroup and 512 GRF contributed. The Xe3p iGPU takes the same tilings; they
have not been measured there.

Xe3p's PA MIXED with `vd_max == d_max` (`solve_xe3p_pa_mixed_tiling()`) compiles with 512 GRF and takes the widest
workgroup query tile whose 256-token chunk gives more than `EUs * 2` threads. MIXED does not split the keys across
workgroups, so the chunk's queries and the heads alone set how many workgroups run, and a wider query tile dequantizes
each K / V cache tile for more queries. `EUs * 2` is where the sweeps on the dGPU found the wider tile to pay off: half a
512 GRF wave there (4 threads per EU), one wave on the iGPU (2 per EU).

- `d_max` 64 / 128 with many heads (`sdpa_ocl_pa_mixed_many_heads()`: `heads * (256 / 128) * 16 > EUs * 2`): 16 x 64
  subgroup tiles, 8 x 2 subgroups (128 x 128). With fewer heads, Xe2's tiling.
- `d_max` 256 / 512: 16 x 64, 16 x 1 (256 x 64). With few heads (`sdpa_ocl_pa_mixed_few_heads()`, the Xe2 rule: the same
  `EUs * 2` test for a 64-query workgroup): Xe2's 16 x 32, 16 x 1 (256 x 32) at 512 GRF.
- The u4 page prefetches follow the Xe2 rule: `PA_MIXED_PREFETCH_V` on every tiling, `PA_MIXED_PREFETCH_K` at 8 x 2.

Chunked-prefill sweeps (256- and 2048-token chunks, u4 / i8 / f16 caches) on an Xe3p dGPU chose these. A 128-query
workgroup at `d_max` 256, or a 128-query or 8-subgroup one at 512, is faster with long chunks but much slower once a
256-token chunk gives too few workgroups. `d_max` 128 below the many-heads threshold was not measured, so it keeps
Xe2's tiling. The rule scales with the EU count; the Xe3p iGPU has not been measured. No Xe3p tiling needs more local
memory than `max_slm_bytes_for()` allows.

To tune a new arch:

1. Append it to `tuned_arch` and map it in `get_tuned_arch()`.
2. Add its `case` above the newest one in both switches.
3. Write `solve_<arch>_tiling()` / `<arch>_decode_tuning()` with only the settings it changes.

`SdpaOclTiling.Xe3pTakesXe3TilingsExceptPaPrefillAndMixed`, `Xe3FallsBackToXe2Tilings` and `DecodeTuningByArch` pin the
rule. They are host-only tests in `sdpa_ocl_tiling_test.cpp`. On Xe3p hardware, the 64-head cases at the end of
`smoke_paged_attention_mixed_tm` run the wide MIXED workgroups against the CPU reference; PR CI has no Xe3p runner.

### Stage tilings

The Xe2 tilings are the defaults for every SG16 arch. "Loop changes" means `PREFETCH_V` (`PREFETCH_V_L3` at `d_max`
512), `SOFTMAX_BRANCHLESS` and `MAX_SPLIT_BARRIER` (`add_prefill_pipeline_jit()`). Tiles are written keys x queries.
Every stage and `d_max` not listed keeps the table tiling (`d_max` 32 among them).

| Stage | Tiling |
|---|---|
| Paged-attention PREFILL tiling | `d_max` 64: 16 x 64 subgroup tiles, 8 x 2 subgroups (128 x 128). 128: 16 x 64, 16 x 2 (256 x 128). 256: 16 x 32, 8 x 4 (128 x 128). 512: 32 x 16, 8 x 4 (256 x 64). All use 256 GRF and the loop changes, plus `CAUSAL_MASK_LAST_ONLY` and the wide reads below. They are `sdpa_micro`'s PA prefill workgroups. |
| Paged-attention PREFILL: short prompts | `CAUSAL_TILE_SKIP` skips the KQ of a subgroup whose keys all follow its queries, and the S*V blocks after its last score row. The skipped work adds exactly 0. On at `d_max` 128 / 256 / 512. |
| Paged-attention PREFILL: wide reads (IGC 2.41) | `WIDE_READS` bit mask: `1` K pair (two depth tiles per message), `2` V pair, `4` Q_slm as `ulong4`. Defaults: `d_max` 64 `5` (`0` with a sliding window), 128 / 256 `1`, 512 `7`. |
| Paged-attention MIXED tiling | `d_max` 128 and 256: 16 x 32, 8 x 2 (128 x 64), 256 GRF. 256 with few heads, and 512: 16 x 32, 16 x 1 (256 x 32), 256 GRF. "Few heads" means a 256-token chunk is one wave: `heads * 8 * 16 <= EUs * 4`. `d_max` 64 / 32 keep the table. Page prefetches: `PA_MIXED_PREFETCH_V` for u4 and i8 (i8 also on the `d_max` 64 table tiling), `PA_MIXED_PREFETCH_K` for u4 at 8 x 2 only. |
| Plain-SDPA PREFILL tiling (`d_max` 128) | f16. A static stage with >= 128 queries and >= 2K keys takes the PA PREFILL `d_max` 128 workgroup (256 x 128) with `WIDE_READS` 1 and the loop changes. Every other stage keeps the 128 x 32 table tile with the loop changes. |
| Plain-SDPA PREFILL tiling (`d_max` 64) | f16. Without a mask input: 32 x 32, 4 x 2 (128 x 64), 256 GRF, the loop changes, `WIDE_READS` 1. With a mask input: the table tile with the loop changes. The choice reads only the mask input, never a count. |
| Plain-SDPA PREFILL tiling (`d_max` 512) | f16, 256 GRF, the PA `d_max` 512 loop changes, no causal skip. Without a mask: the table tile (128 x 32). With a mask: the PA `d_max` 512 workgroup (256 x 64). A transposed V without a mask: one row of 16 subgroups of 16 x 32 tiles (256 x 32) with the causal tile skip, so each V tile is read once per workgroup. |
| Plain-SDPA causal tile skip | `CAUSAL_TILE_SKIP` for an `is_causal` f16 `d_max` 128 PREFILL (both tiles). A non-causal table-tile stage without a mask takes its KQ branch alone. |
| Plain-SDPA decode tiling | One query (`ocl_single_token`), f16 or per-channel i8: 32 x 16 tiles in one row of subgroups, 16 subgroups (512 keys) at `d_max` 128 / 256 / 512 and 8 at 64, 256 GRF, the loop changes, `WIDE_READS` 1. |
| Plain-SDPA GQA decode | `GQA_DECODE` on the decode tilings above, for 2-16 query heads per KV head: one workgroup per KV head and key partition, the query heads of the group as its rows, so the group reads its K / V once. A partition is whole key tiles; there are `ceil(Xe cores / (batch * KV heads))` of them, at most one per 256 keys and 128 in all (the `sdpa_opt` buffers), and only one up to 512 visible keys with an int8 cache or 1024 with f16. The `sdpa_opt` finalization stage (`ocl_finalization`) combines them. Not with a sink, an explicit mask, a 4-bit cache or a V head that is not a multiple of 16 (`decode_split_ok()`). |
| Per-channel KV | `solve_xe2_plain_prefill_i8_tiling()` (`d_max` 128) and `solve_xe2_plain_per_channel_d512_tiling()` (`d_max` 512) |

The per-stage overrides are `SDPA_OCL_PLAIN_MIRROR`, `_PLAIN_TABLE_FLAGS`, `_PLAIN_D64`, `_PLAIN_D512`,
`_PLAIN_DECODE`, `_WIDE_READS` and `_CAUSAL_SKIP` ("Debug and bisection switches").

### Key-range bounds

- Causal: the loop stops at `causal_k = min(k, wg_j0 + wg_tile_n)`, so tiles past the diagonal are never loaded.
  Inside the range, `causal_block_clear` skips the mask arithmetic of blocks that lie wholly inside the causal region.
  `CAUSAL_TILE_SKIP` ("Stage tilings") also skips work inside the diagonal tile.
- `CAUSAL_MASK_LOWER_RIGHT` (plain SDPA) shifts every query by `causal_offset = max(0, k - q)`. This is the shift the
  reference and `sdpa_opt` apply. The sliding-window lower bound (`window_k0_begin`) takes the same shift.
- Bidirectional image groups extend both bounds ("Bidirectional image groups").

### Rank-3 plain SDPA

A plain SDPA with Q/K/V `[B, L, E]` (heads folded into B; a mask `[B, Lq, Lk]`, `[1, Lq, Lk]` or `[Lq, Lk]`) takes
`sdpa_ocl` under these conditions:

- Where: `sdpa_ocl_plain_3d_ok()`, i.e. the lane and arch >= xe_hpc, discrete or integrated. Measured on B70 (Xe2),
  LNL (Xe2) and PTL-H (Xe3); xe_hpc and xe3p were not measured. The head must pass `sdpa_ocl_plain_3d_head_ok()`: 64..256
  and a multiple of 16.
- Static op: `transformations_pipeline.cpp` skips the Gemm + Softmax + Gemm decomposition rule
  (`should_decompose_sdpa_for_memory_size()`) when `is_fused_sdpa_ocl_3d_faster()`. That requires the DPAS kernel on,
  f16, non-causal, no mask or one f16 mask of rank >= 2, at most a constant scalar scale, and equal static heads. The mask
  must leave the output shape as Q / K / V give it: the GPU shape inference leaves the mask out, so a mask with more
  queries than Q or a larger batch keeps the decomposition.
- Dynamic op: `dpas_sdpa_op_supported()` accepts a rank-3 descriptor there. Only `ocl_multi_tokens` is staged: for one
  query, `sdpa_opt` is faster.
- How: `SDPACanonicalParams` gives the generator the canonical 4D params (`SDPABase::static_canonicalize_shapes()`) at
  every entry that reads layouts together with the descriptor orders.

Every other device and head runs `sdpa_opt`, and a static rank-3 op on xe_hpg is still decomposed.

### Compressed and transposed plain K / V

- Plain i8 KV compression (`kv_cache_compression.cpp`, asymmetric and planar): per-key scale / zp, dequantized with the
  bias trick ("Dequantisation").
- Per-channel compressed KV (`KV_COMP_PER_CHANNEL`): the GQA decomposition's fused cache. It holds i8 symmetric, or
  4-bit (u4 / i4 nibbles in i8 / u8 bytes, `PLAIN_KV_U4[_SIGNED]`) with `[B or 1, KV heads or 1, 1, head size]`
  scales / zps. f16 queries only (`per_channel_kv_supported()`).
  - K is folded instead of dequantized per element. Q is staged as q times the channel's K scale (`q_fold_k_scale()`),
    the DPAS reads the stored code widened to half plus a constant, and the zp term is subtracted per query
    (`k_comp_query_offset()`, in float).
  - V: the reads subtract only the channel's zp. The channel's scale multiplies the output in the epilogue, where the lane
    is the value column.
  - SG16 reads one channel per lane; the xe_hpg PREFILL kernel has its own reader (`HPG_PC`).
- Transposed V (`V_TRANSPOSED`, value order `{0,1,3,2}`, a `[B, KV heads, head size, S]` cache): this is the layout the
  GQA decomposition hands over. `SDPABase::transposed_v_reader_ok()` admits f16, per-channel i8 and packed 4-bit, on
  the lane.
  - Where the 2D block rules hold, it is read with a 32-bit transpose block read per value block.
  - Otherwise it is read per lane (`vload8`, with a funnel shift for rows 2 B off a dword).
  - xe_hpg reads it, 4-bit included, in the PREFILL kernel (`hpg_v_rows()`), in the generic SG8 kernel, and in the opt
    single-token stage (`V_TRANSPOSED_READ`).
  - Where no `sdpa_ocl` stage is staged, the opt kernels read any V order as a strided V (`V_HEAD_STRIDED`).

### Paged-attention MIXED: current tokens from Kc/Vc

With `PA_CUR_KV_F16`, the MIXED kernel reads the keys `[0, past_len)` from the cache and the new keys `[past_len, k)`
from the raw f16 K / V inputs (Kc / Vc). This is the default for compressed caches, because reading the new rows back
from the cache would be a lossy round trip. An f16 cache reads its new rows from the page.

A key tile that crosses `past_len` is shortened (`k_chunk`), so each iteration reads one source. For u4, whole S*V blocks
past `k_chunk` are skipped and Vc is prefetched before the softmax.

A u4 Kc is read as a dword surface in the permuted channel order ("u4 K: the permuted depth axis"). `kc_dword_ok`
checks the alignment at run time and falls back to a per-lane gather. On SG16, Kc / Vc are read with 2D block IO only
(`add_pa_current_token_jit()`), so the block2d rules apply to them ("Block2d rules").

### Paged-attention MIXED: i8 and f16 caches

- u4: `U4_TO_HALF` builds the half directly from a 16-bit word of the read. `pa_v_pages()` looks the V pages up once per
  key tile. `PA_MIXED_PREFETCH_V` / `_K` prefetch the tile's pages at the start of each key-tile iteration.
- i8: `I8_TO_HALF` widens the page bytes exactly. V pages are prefetched on every tiling; K pages are not.
- f16: the page holds the new rows bit for bit, so MIXED reads every key from the page and does not use Kc / Vc.
- Token-major f16 page: `pa_k_tile_b2d16` reads one 16-key x 16-channel block per depth tile. With `PA_K_WIDE_READS`,
  `pa_k_tile_b2d16_pair` reads two depth tiles per message, and the reads of `PA_K_WIDE_TILES` (4) depth tiles are
  issued together, so two messages are in flight per key group (`SDPA_OCL_PA_K_WIDE`, `SDPA_OCL_PA_K_WIDE_TILES`).

## Paged-attention cache layouts

A K cache page is token-major, `[block_size, head_size]` like V, on every device and for every cache kind.
`transformations_pipeline.cpp` gives the key cache the dim order `{0, 1, 2, 3}`. `graph/paged_attention.cpp` reads the
(adjusted) block size at dim 2, and `ops/paged_attention.cpp` reads the head size at dim 3. There is no layout switch: a
cache that an application allocates itself in the old d-major shape fails the block-size check ("Incorrect block size").

The page kinds are f16, f32 (f32 inference; the opt kernels only), i8 BY_TOKEN, i8 BY_CHANNEL and u4 BY_CHANNEL:

- The execution config maps a u8 cache to i8 and an i4 cache to u4.
- A 4-bit K is BY_CHANNEL only. The config, the writer, the readers (`#error`) and `PA_KV_reorder::validate_impl()` all
  refuse a 4-bit BY_TOKEN K.

A page is a data region followed by a comp region that holds the dequantization parameters. The host jits
`ADJUSTED_K_HEAD_SIZE` and `ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE`. In the table, `h` is the head size and the block size
is 16:

| Cache | Data row pitch (bytes) | Comp region | K page stride (bytes) |
|---|---|---|---|
| f16 | `2h` | none | `32h` |
| i8 BY_TOKEN | `h` | per-token f16 scale at `[t]`, zp at `[16 + t]` | `16 * (h + 4)` |
| i8 BY_CHANNEL | `h` | per-channel interleaved (scale, zp) f16 pair, one dword at `[c]` | `20h` |
| u4 BY_CHANNEL K | `h / 2`, channels `2b` and `2b + 1` in byte `b` | as i8 BY_CHANNEL | `12h` |
| u4 BY_TOKEN V | `Align(h / 2, 16)`, split nibbles (byte `b` = dims `b` and `b + PA_V_ROW_ELEMS`) | as i8 BY_TOKEN | `16 * (Align(h / 2, 16) + 4)` |

- The comp region starts right after the data region (`PA_K_COMP_OFF` / `PA_V_COMP_OFF`), at the offsets
  `pa_kv_cache_update_ref.cl` writes.
- The u4 K row is exactly `h / 2`, deliberately not aligned up: `12h` fits the allocation byte for byte.
- The u4 V row can be aligned for free, because the trailing comp slack absorbs it.

A token-major page has eight readers:

- the cache writer (`pa_kv_cache_update_ref.cl`), rotate, and `pa_kv_reorder`;
- `sdpa_ocl` (MIXED) and `pa_small_q_opt.cl` (small GQA MIXED, xe_hpc and newer);
- `sdpa_ocl_decode` (GENERATE);
- `paged_attention_opt.cl` (MIXED and GENERATE);
- the adaptive R-KV diversity kernel.

Each reader handles every page kind it accepts, so a gate that refuses an op changes only which kernel reads the page.
`paged_attention_opt.cl` serves what the DPAS kernels refuse: alibi, a scores output, adaptive R-KV, a head size either
kernel rejects, k != v without a tiling, non-f16 inference, every device off the lane, every GENERATE on xe_hpg, and
every MIXED under `OV_GPU_ENABLE_SDPA_MICRO=0`.

`pa_kv_reorder` (EAGLE3 / qq_bias models) moves rows on every page kind. Its BY_CHANNEL arms requantize the destination
channel: i8 on every move, and u4 on a move between pages.

The u4 token-major K writer (IGC 2.41) in `pa_kv_cache_update_ref.cl` indexes its private arrays only with unrolled
constants, because IGC 2.41 moves a runtime-indexed array to scratch. A value whose slot is known only at run time is
written or read through a select over every slot. At head 256 in GENERATE, each partition starts its stores at pair
`partition % 8` so that the partitions do not queue on the same lines. Writer changes need a byte comparison of the
dumped caches ("Test coverage gaps").

`classify_pa_cache()` (host) decides how MIXED reads the cache:

- `IS_PA_KV_COMPRESSED` follows the cache data type, not the quantization mode.
- u4 is recognised from the configured KV-cache precision, because the tensor is u8. u4 only: the int4 quantizer clamps
  to [0, 15].
- BY_CHANNEL scale / zp fold as a per-lane scalar, because the KQ A operand is K and its lane is the channel. BY_TOKEN
  values are per key and need a broadcast each. `sdpa_ocl_decode` is the mirror image: there Q is the A operand.
- The gather fallbacks address the page with `PA_K_TOKEN_STRIDE` / `PA_K_HIDDEN_STRIDE`.

### u4 K: the permuted depth axis

The u4 K page keeps the adjacent nibble order (byte `b` = channels `2b`, `2b + 1`), which the writer needs: its
partitions split the channel range. The 8-bit VNNI-transform read then hands lane `L` the channels `(2L, 2L + 1)`,
never the contiguous `base + L` a DPAS tile wants. Depth is a contraction axis, so A and B adopt the same permutation:

```
PA_K_U4_CHANNEL(db, L) = win + 2L + (db & 1)        win = (db >> 1) * 32, byte = win/2 + L, nibble = db & 1
```

Every consumer gets this order cheaply:

- the 2D read at byte column `win / 2` lands it with one read per tile pair;
- the per-lane fallback reads byte `win / 2 + L`;
- the per-channel comp is one `vload2` per window;
- the Q staging pays the whole cost once per workgroup;
- the u4 Kc dword read uses the same order.

V keeps the split convention instead. V is the S*V B operand, where `lane == head dim`, so a lane must own a single
dim.

### u4 1D page read

A u4 row is 32 bytes at head 64, below the 64-byte block2d minimum. Instead of a per-lane byte gather, the page's data
region (one contiguous run of `16 * ROW` bytes) is read with `intel_sub_group_block_read_uc16`. That read lands
component `i` of lane `L` on byte `SUBGROUP_SIZE * i + L`. `PA_PAGE_R` / `PA_PAGE_I` map any (token, 16-byte column
group) onto it without shuffles or per-lane addresses.

- The read covers bytes past the data region, but only into the page's own comp arrays, and only unused components read
  them.
- The host enables it only where block2d is off: u4 heads 32 and 64, and V alone at head 48.

### Block2d rules

The 2D block builtins need a surface width >= 64 B and a multiple of 4, a pitch >= 64 B and a multiple of 16, and a
64-byte aligned base. The host helpers are in `sdpa_ocl_utils.hpp`:

- Plain SDPA and the PA current-token inputs have two tiers:
  - `block2d_layout_ok()` (`row_bytes % 64 == 0`) needs no base repair.
  - `block2d_layout_fixup_ok()` (`row_bytes % 16 == 0`) relies on `BLOCK2D_KV_BASE_FIXUP` /
    `BLOCK2D_KV_CUR_BASE_FIXUP`. That repair rounds the base down to 64 B and shifts x / widens the surface by the same
    bytes, as `sdpa_micro`'s `block2d_load` did. It lets a crop view of a fused QKV tensor use block IO.
- A rank-4 tensor qualifies only while its innermost axis is unpadded.
- A PA Q/K/V is a rank-2 token matrix `[tokens, heads * head_size]`, so feature padding moves both the base and the token
  stride:
  - With static padding, the strict tier needs both to be multiples of 64 B and the fixup tier multiples of 16 B.
  - The strict tier refuses a dynamic padding. The fixup tier takes it on trust: the token stride must stay a multiple
    of 16 B and the first head must start at a multiple of 4 B. A dynamic padding that breaks this reads wrong values
    ("Known issues").
- Cache pages use `block2d_page_ok()` (`row_bytes % 16 == 0`). A page base is always a whole number of pages, and every
  layout's page stride is a multiple of 64.
- u4 stays on the strict `% 64` rule, because the 1D page read is gated on block2d being off.
- Q also needs a subgroup of 16. Head sizes that are not a multiple of `DPAS_K`, and the `D_MAX > d` tail, are guarded
  in the kernel.
- The fixup flags come from the strict test, evaluated after the `SDPA_OCL_*_2D` overrides. A forced block path
  therefore stays correct. `BLOCK2D_KV_CUR_BASE_FIXUP` is always on for u4.
- The 8-bit VNNI-transform read has a 32-row minimum on Xe2. Page reads clamp the surface height to the page and consume
  16 rows.
- `sdpa_ocl_decode` checks its pages with the strict `% 64` rule (`block2d_surface_ok()`).

## FP8 KV cache

`KV_CACHE_PRECISION` `f8e4m3` with the PA backend, on devices where `paged_attention::fp8_kv_cache_supported()` holds
(native e4m3 DPAS and conversions). The execution config forces BY_TOKEN for both caches and rejects `f8e5m2`.

Every stage is fp8-specific:

- `kv_cache_update` (`pa_kv_cache_update_ref.cl`, `IS_KV_FP8`) writes the pages.
- `sdpa_ocl_fp8.cl` runs PREFILL and MIXED. It reads every key, old or new, from the pages the writer has just filled.
- `sdpa_ocl_decode.cl` (`IS_KV_FP8`) runs GENERATE, followed by the usual single-token finalization.

Not supported: scores outputs, score aggregation, sinks, alibi, rotation, XAttention, adaptive RKV and qq_bias. Head sizes
are 64, 128, 256 and 512 with k == v. `add_fp8_kv_stages()` asserts all of this. Sliding windows, image groups
(`token_type_ids`) and layers that read another layer's cache (`write_kv_cache` false, gemma-4's KV-shared layers) are
supported:

- A KV-shared layer has the source layer's cache inputs, and `execute()` skips its `kv_cache_update`. Its PREFILL and
  MIXED read the pages the source layer has just written, as for any other key.

### Page format

| Cache | Data | Comp region |
|---|---|---|
| K | token-major e4m3 rows, `[16][h]` | f32 dequant scale per token at `[t]` (4 bytes per token) |
| V | VNNI-blocked e4m3 | unused; the 4 bytes per token keep the K page geometry |

- The page is the i8 BY_TOKEN page: `16 * (h + 4)` bytes.
- K is quantized per token:
  - multiplier `m = f16(min(448 / amax, 65504))`;
  - codes `e4m3(f16(x * m))`;
  - dequant `1 / m`, or 0 for an all-zero row.
- V has the static scale 1 and uses the saturating convert.
- VNNI-blocked V: head dim `j` of token `t` sits at `(j / 16) * 256 + (t / 4) * 64 + (j % 16) * 4 + t % 4`.
  - One 1D block read of a 16-column block then gives `lane = column`, dword `u` = tokens `4u .. 4u + 3`, which is the
    e4m3 DPAS B operand.
  - Why not the token-major V page: the only 8-bit VNNI transform read is 32 rows high, so on a 16-token page half of
    every message falls outside the surface. Out-of-bounds rows are not free; they cost more than in-bounds rows.

### Device metadata (`PA_DEVICE_META`)

- Why: the PA metadata inputs (block indices, past lens, subsequence begins, block index begins) can live in USM host
  memory. That is the case when the application fills them through the plugin's own input tensors. Every kernel load
  of them then crosses the bus.
- What: the fp8 impl copies them, once per execute, into one device buffer, and every fp8 kernel reads only that buffer.
  - The buffer also carries the `sdpa_ocl_fp8` query-block pairs, the `kv_cache_update` block distribution and the
    `token_type_ids` of the query tokens.
  - Layout: 9 offsets and the `token_type_ids` count (0 when there are none or the tensor is empty), then the arrays
    (`fp8_meta_ints()` in `paged_attention_opt.cpp`).
- Where: the fp8 impl has the same internal buffers in every stage, so every stage finds the metadata at the same index
  (`sdpa_ocl_utils::pa_fp8_meta_buffer`):

  | Buffers | Use |
  |---|---|
  | 0-2 | `kv_cache_update` block distribution |
  | 3-5 | decode `exp_sums` / `max_logits` / `tmp_out` (one element outside GENERATE) |
  | 6 | metadata, host staging |
  | 7 | metadata, device copy |

- How: `prepare_internal_buffers()` fills the host staging buffer (`fill_fp8_meta()`), and `copy_fp8_meta()` copies it
  ahead of the first kernel.

### sdpa_ocl_fp8

Workgroup and tiling (`fp8_tiling_for()` in `sdpa_gen_ocl.cpp`), compiled at 512 GRF:

| Head | Queries per workgroup | Score tile per subgroup | S*V split |
|---|---|---|---|
| 64-256 | 128 | 32 keys x 32 queries, 4 x 4 subgroups | 4 value-column x 4 query subgroups |
| 512 | 64 | 32 keys x 16 queries, 4 x 4 subgroups | 16 value-column subgroups, all 64 queries |

- The key step is 128 for every head size.
- Head 512 takes 64 queries, as the f16 kernel does: with 128 queries the output accumulator alone would take 256 GRF per
  subgroup.
  - The S*V step gives each subgroup 32 value columns of all 64 queries, so that no two subgroups read the same V.
  - Splitting 8 x 2 instead (64 columns of 32 queries, every V block read twice) was faster on one model and slower on
    another; 4 x 4 score tiles were faster than 8 x 2 (16 keys x 32 queries) on both.
- Head >= 256 (`LONGEST_FIRST`): in dispatch order, workgroups take the query blocks from the last one (most keys) to the
  first, all heads of a block together. The longest workgroups start first and the one-tile ones fill the end, instead of
  the last head's longest workgroup starting near the end. Head <= 128 keeps the plain order: there the reordered
  dispatch was not faster, and slower on 32-head models at head 64. At head 512 the order made no measurable difference;
  a head-256 model with more than 16 heads has not been measured on a real model.

Q:

- Q is quantized per query with the writer's K multiplier `m`: `hi = e4m3(f16(q * m))`, one DPAS per window.
- `SDPA_OCL_FP8_Q_LO=1` ("Debug and bisection switches", default `0`) adds a second part, `lo = e4m3(fma(q, m, -hi))`,
  the remainder of the unrounded product. S then takes one DPAS on each part, into the same accumulator.
  - The `fma` is explicit: written as `f16(q * m) - hi`, IGC contracts it into the same fused multiply-add, so the
    result would depend on the compiler. Keep `m` inline in the `fma`: a named `half8` copy of it changed the register
    assignment of the key loop and made it slower.
  - Why: with `hi` alone, the rounding of Q is the largest error source of the kernel. It moves all scores of a query
    the same way, so it does not average out over the keys, and it grows with the context. With `lo` the error of an
    element drops from about `2^-4` of it to about `2^-8`.
  - Cost: twice the KQ DPAS, and the `lo` operands take a second local-memory array of the size of `Q_slm`. The
    default is `hi` alone for that cost.
  - With `0` the kernel keeps the `hi`-only staging code and read-ahead depths from before `lo` was added: IGC
    scheduled the key loop differently with the `hi` + `lo` form, even with `lo` compiled out.
- All subgroups stage it: query block `sg % WG_QB`, head-dim part `sg / WG_QB` (halves up to head 256, quarters at head
  512, `Q_PARTS`). The parts' amax meet in local memory.
- Q is read with 2D transposed block reads when `Q_BLOCK2D` holds (`block2d_layout_ok()`), and per lane otherwise.
- Head <= 128 (`Q_IN_REGS`): the `hi` operands stay in registers for the whole kernel. With `lo`, its operands stay in
  registers for the clear pass, and the masked pass reads them from local memory at the top of each tile.
  - Why: with the `lo` operands kept through the masked pass too, they are live across both loops, and IGC fell back from
    its hybrid register allocation to the graph-coloring mode for the whole kernel, which cost more than the reads.
    Reading them in every tile of both passes was slower than keeping them for the clear pass.
  - Each accumulator gets its `hi` DPAS for all windows, then its `lo` DPAS. That was faster than `hi` and `lo` by
    window; the two orders differ only in the f32 rounding of the sums.
- Head 256 and 512: the operands do not fit next to the O accumulator and the V reads, so each tile reads them from local
  memory: the `hi` operands `Q_AHEAD` windows ahead of their DPAS (2, or 1 with `lo`), the `lo` operands `QLO_AHEAD` (1
  at head 256, 2 at head 512). Each window's `lo` DPAS follows its `hi` DPAS.
  - The depths with `lo` were the fastest with the `lo` reads. The response is not monotonic, and it depends on the
    source order: the `hi` reads before the `lo` reads, not interleaved per window.

Read-ahead of the local-memory operands (Q for head 256 and 512, P for all heads, `P_AHEAD` = 2 key blocks):

- Without it, IGC issued each read just before the DPAS that needs it, and the DPAS waited for the local-memory latency
  in every window.
- With the reads written ahead, IGC issues most of them before the first DPAS and runs the DPAS in long bursts.
- Deeper read-ahead raises the register pressure, and IGC then picks a slower order. For P the depth 2 was the fastest.
- The order is a scheduling effect, so check the `.asm` dump after a change (the loads before the DPAS bursts).

K:

- Two 32-dim windows per 2D message (`8b_16r32x2c`). The first `K_AHEAD` windows of a tile are read up front, the rest
  `K_AHEAD` windows ahead of their DPAS:
  - all of them up to head 256, except 2 with `lo` and Q in registers (head <= 128): all of them up front was slower
    once the `lo` DPAS were added;
  - 8 at head 512 (16 windows, 256 GRF), where other depths measured the same.
- The per-key scales are loaded uniformly, one `vload8` per 8 keys.

Softmax:

- `P = exp2(s - max + 8)` lies in `[0, 256]`. It is converted to e4m3 and stored to local memory as the S*V A operand.
  The row sum carries the same `2^8`, which `O / l` cancels.
- The P conversion (`p_e4m3_pack()`) is inline vISA: f32 -> f16 to a stride-2 destination, then f16 -> e4m3 at byte
  stride 4, so each conversion writes its key straight into the lane's dword of the store payload.
  - From OpenCL C (`as_uint2(convert e4m3(convert_half8(p)))`), IGC converts element-major, with each key's 16 lanes in
    contiguous bytes. It then needs two byte moves per conversion to interleave the keys per lane.
  - The rounding is the same as the OpenCL C form: f16 round-to-nearest-even, then the plain e4m3 convert.
  - The loop is limited by ALU issue rather than by the DPAS, which runs alongside, so moves removed here count.
- The running max is kept per tile parity (`S_max_slm[2]`): a subgroup may still read tile t's max while another one
  already updates tile t + 1's. So a tile needs only the two barriers around the P store.
- With a positive constant scale (`SCALE_POSITIVE`), the query's scale is applied after the max and inside the exp's FMA.
  An all-zero query takes `FLT_MIN`, so that a masked `-inf` stays `-inf`.

Masking and output:

- The causal mask splits the key loop in two unrolled passes. The first carries no mask code.
- Sliding window (`SLIDING_WINDOW_SIZE`): the loop starts at the tile holding the first key of the first query's window.
  Masked tiles then lie on both sides of the clear ones, and the tiles must still run in key order, because the running
  max and the e4m3 rounding of P depend on it (the test emulation relies on it too).
  - A rolled loop over three segments (masked, clear, masked) wraps the two unrolled copies, and each segment runs only
    its copy. Clear tiles also keep every key for the workgroup's last query.
  - Why not three unrolled passes: the three copies exceed the unroller's size limit, so IGC kept the pass loop rolled,
    with the mask code in every tile (check the loop sizes in the `.asm` dump: two loops, not one of their combined size).
- Image groups (`BIDIR_MASK`, see "Bidirectional image groups"): the key range ends at the end of the group holding the
  workgroup's last query, and the window starts at the start of the group its first key falls into. Each query keeps
  its group's keys in the masked pass. `token_type_ids` comes from the device metadata: read from the input, which can
  sit in host memory, it cost every workgroup the bus latency.
- A key at/past `k` was never written, so its V bytes are cleared before the S*V DPAS (an e4m3 NaN times a zero P is
  NaN).
  - The mask is applied to every tile of the masked pass, with no branch: it keeps all bytes of a real key.
  - `fp8_key_mask()` is branch-free (clamp, shift, select).
  - Why: uniform branches there (one per page and dword with the ternary form) made IGC fall back from its hybrid
    register allocation to the graph-coloring mode for the whole kernel. That mode also rescheduled the unmasked loop,
    which runs nearly all tiles, into a slower order.
  - Check after a change: the `//.RA type` line of the IGC `.asm` dump should read `HYBRID_BC_RA` for head 128. Head 256
    and the runtime-scale variant are still in the graph-coloring mode.
- The output uses 2D block writes when `A_BLOCK2D` holds; rows past the workgroup's queries fall outside the surface.

### sdpa_ocl_decode on e4m3 pages

GENERATE keeps the f16 DPAS with an f16 Q and P. K and V are widened to f16 in registers, the per-token K scale multiplies
the score (`lane == key`), and V has the static scale 1.

- The widen (`e4m3_widen16()`) is inline vISA. One strided convert per byte position (e4m3 source at byte stride 4, f16
  destination at stride 2) writes the f16 VNNI-2 B operand straight from the read's VNNI-4 dwords.
  - From OpenCL C (`__builtin_spirv_ConvertE4M3ToFP16EXT`), IGC first splits the bytes of each dword into separate
    registers, then interleaves the halves back into dwords: two extra moves per converted element.
  - Both forms convert exactly, so the output is the same.
  - The strided form also changes the register allocation: the head-128, M = 4 program moves from the graph-coloring mode
    to `HYBRID_BC_RA`. Check the `//.RA type` line after a change.
- The bytes of keys at/past `seq_len` are cleared before the S*V DPAS (an unwritten byte may be an e4m3 NaN, and 0 * NaN
  is NaN) with a branch-free mask (clamp, shift, select). The nested-ternary form compiled to a uniform branch per page and
  dword; the branch-free form removes those branches and their code.
  - Unlike `fp8_key_mask()` in sdpa_ocl_fp8, these branches do not set the register allocation mode: the head-128, M = 4
    program stays in the graph-coloring mode with the builtin widen and the branch-free mask, and is in `HYBRID_BC_RA`
    with the strided widen and the branches.
- e4m3 DPAS for GENERATE was tried (Q per head and P in e4m3, two pages per S*V DPAS). It was not faster than the f16 DPAS
  on the widened operands, because GENERATE is not limited by the DPAS, and it would add the Q rounding error that PREFILL
  has.

Tests: `smoke_paged_attention_fp8_kv` checks the written rows against the writer formula. It compares PREFILL / MIXED with
an exact emulation (Q `hi`, or `hi` + `lo` with the test's `q_lo`, 128-key tiles in key order, the e4m3 P, windows and
image groups), and GENERATE with an f32 reference on the dequantized cache. The `shared_kv_cache` cases hand the kernel a
cache that already holds the new tokens, with zero K / V inputs, so a cache write would show in the row check.

## Dequantisation

- Paged-attention caches use `(q - zp) * scale` in half. The writer stores `1 / scale`. The block-read and scalar paths
  use the same arithmetic, so the `*_PA_I8_2D` / `*_PA_1D` switches are clean bisection toggles.
- `U4_TO_HALF`: `as_half(0x6400 | n) - 1024`, which equals `(half)n` exactly.
- `I8_TO_HALF`: `as_half(0x6480 ^ b) - 1152`, which equals `(half)(char)b` exactly. The `- 1152` stays separate, because
  the PA zero point is not an integer.
- Plain-SDPA i8 (the bias trick) folds `zp + 1152` into the zero point:
  `(as_half(0x6480 ^ byte) - (zp + 1152)) * scale`, with no convert. This is exact only for an integer zp. KV compression
  stores one on XMX devices.
- The per-key scale / zp and the page lookups are hoisted out of the depth and key loops. Read in the innermost
  position, they are lane-uniform SIMD-1 loads.
- Plain-SDPA scales have the query's type. bf16 scales are jitted as `ushort` and widened by a 16-bit shift
  (`KEY_SCALES_IS_BF16` / `VAL_SCALES_IS_BF16`). The per-key scale lanes stay half: exact for
  6.1e-5 <= |scale| <= 65504.

## Masks

- `MASK_KIND` is the host's compile-time proof of the mask shape: 2 = full 2D, 1 = per key, 0 = scalar / broadcast,
  -1 = decided at run time from `MSK_D2` / `MSK_D3`. The full-2D path clamps the query row (key column) to 0 when
  `MSK_D2 == 1` (`MSK_D3 == 1`), because a dynamic per-key mask can be compiled as kind 2.
- `HAS_SCALAR_ATTN_MASK` / `STATIC_SCALAR_ATTN_MASK_VALUE` broadcast a single-element mask to every logit.
- A padded runtime mask is read from its layout offset (`INPUT3_OFFSET`), as Q / K / V; the `MSK_S*` pitches include
  the padding. The xe_hpg PREFILL kernel refuses a padded mask.
- A mask of rank < 4 (an in-place crop is padded) is taken at rank 4 by `SDPABase::static_canonicalize_shapes()`:
  extended from the begin, or given the num_heads axis when it is a rank-3 mask of a rank-3 Q. Its padding and
  dynamic-pad bits move with the axes. `SDPAImplBase::update()` hands `fill_shape_info_data()` the mask's own padding,
  because that function pairs the node layout's dynamic-pad bits with the pads at the same index; the kernel reads
  those shape_info slots on the canonical axes.
- Under `is_causal` the plain-SDPA mask is ignored, as in the spec, the CPU reference, `sdpa_opt.cl` and `sdpa_ref.cl`:
  `add_mask_jit()` emits no mask term and `get_arguments_desc()` binds no mask, whatever its type (a boolean mask
  arrives as u8).
- Every mask term enters the raw score as `SDPA_SAT_MASK(mask * iscale, mask_sat)`:
  - The bound is a power of two from the log2-domain scale (`SDPA_MASK_SAT_FOR`), capped at 2^126.
  - A fully masked row gets uniform weights (the mean of V) instead of 0, which matches the reference for a finite
    fill.
  - Masks below about 7e8 are unchanged. A NaN mask is clamped to the lower bound. PA has no mask terms.
- With a mask, the softmax exponent is saturated (`SDPA_SOFTMAX_EXP`, `clamp(exp2(x), 0, 1)`). Without it, a row whose
  keys are all masked so far turned to NaN at large |q.k|. The xe_hpg PREFILL kernel does the same.
- `HAS_QQ_BIAS` (MIXED only): the speculative-decoding tree mask over the new keys.

### Bidirectional image groups

For models with `token_type_ids` (gemma-3/4 and similar), a maximal run of `token_type_ids[t] == 1` is an image group.
Its members attend to each other in both directions, on top of the causal and sliding-window region
(`openvino/reference/paged_attention.hpp`).

- `token_type_ids` covers the new tokens only, so it is indexed in LOCAL coordinates (`[0, q)`). Keys, `causal_k` and
  `window_k_begin` are KEY coordinates (`key = query_position_offset + local`). PREFILL is the `past_len == 0` case.
- The causal bound and the window start are extended over the groups that straddle them. Reading a future key from the
  cache relies on `pa_kv_cache_update` running first.
- The mask loop needs only per-query group bounds `[begin, end)`, computed once per workgroup.
- An empty `token_type_ids` at run time is legal, so every read is gated on the runtime count. A non-empty buffer
  shorter than the token count is refused.
- `sdpa_ocl_fp8` does the same on an e4m3 cache ("FP8 KV cache"), with `token_type_ids` from the fp8 device metadata.
- GENERATE never needs any of this: one new token per subsequence makes every group the query itself.

### Attention sink

The sink is an extra per-head logit with a zero value vector, so it only joins the softmax max and denominator.
`sdpa_ocl` seeds the online-softmax state with it: running max = sink, running sum = 1 on one subgroup, output = 0.
`sdpa_ocl_decode` adds it in partition 0 only, because the finalization sums the per-partition denominators.

## sdpa_ocl_decode

Decode has one query per sequence, which flips the DPAS operands:

- A = Q, with M = `Q_PER_WG` heads of one KV group; B = K.
- The scores land one per lane with `lane == key`, and the softmax is a pair of subgroup reductions.

Almost nothing is shared with `sdpa_ocl.cl`. The kernel writes the intermediates of `pa_sdpa_finalization_stage`
unchanged, over partitions of `SEQ_LEN_PARTITION_SIZE` keys (the contract is at the top of the file).

- GQA: the `Q_PER_WG` q-heads of a KV group share every K/V tile load. M rounds the KV group up to a power of two; the
  surplus row is masked and never stored.
- `live_grf_estimate()` caps M by the arrays live across the KQ loop (budget 112). It is a coarse spill gate calibrated
  on gemma-4 and cannot resolve differences under about 15 GRF. `SDPA_OCL_DECODE_M` bypasses it, but not the
  local-memory clamp.
- When the cap holds M below the KV group, a low-register layout keeps the whole group (`low_reg_grf_estimate()`, budget
  160). It is bit-identical to the plain layout at any M. Its parts:
  - `Q_IN_SLM`: Q in local memory.
  - `K_COMP_PER_READ`: the BY_CHANNEL pairs are loaded with each K read.
  - `V_COMP_IN_SLM`: the V scale is folded into the probabilities and the zp is staged in SLM.
  - `V_TWIN_PAIR`: two u4 tiles share one V read.
- `SG_PER_WG` is 16 with at least 16 V head-dim tiles, for head 96 MHA, and for a u4 cache at head 64 / 128 when 16
  subgroups still get M >= 4. It is 8 otherwise. Changing `SG_PER_WG` changes M too, so read both from the dispatch
  (`LWS` / `GWS` dim 1) before attributing a timing.
- S*V splits the head dim, not the keys, so a subgroup that owns a head-dim tile produces a final result. The exception
  is `V_PAGE_1D`, below.
- The cache is f16, i8 or u4. A u8 cache would decode with the wrong sign, and i4 is rejected. qq_bias is accepted: with
  one new token it is the identity.
- Compressed caches factor the affine dequantization off the B operands:

  ```
  BY_TOKEN K:    S[key] = sc[key] * (sum_d Q[d] * q[key][d] - zp[key] * sum_d Q[d])
  BY_CHANNEL K:  S[key] = sum_d (Q[d] * sc[d]) * q[key][d] - sum_d (Q[d] * sc[d]) * zp[d]
  V:             O[d]   = sum_key (P[key] * sc[key]) * (q[key][d] - zp[key])
  ```

  - The int8 B operand is widened with `as_half(0x6480 ^ b) == b + 1152`, and the bias is removed together with the zp
    in the float correction. u4 uses `as_half(0x6400 | n)`.
  - The BY_CHANNEL correction `k_corr` must multiply by the f16-rounded `Q * sc` that the DPAS sees, not by the float
    product. Breaking this stays inside the test tolerance.
- V is prefetched `PREFETCH_DIST` chunks ahead with the 2D block prefetch; K is not prefetched. Xe3's u4 head-128
  tuning turns the V prefetch off.
- Compressed pages block2d does not take (u4 heads 64 / 96, i8 head 96, ...) are read per lane:
  - `V_PAGE_1D`: S*V splits the keys and reads each page's data region with `uc16` block reads.
  - `K_LANE_TILES`: one dword vector per lane covers 2 (i8) or 4 (u4) K tiles.
- `SDPA_OCL_DECODE_256GRF=1` is for the large M values. Read SPILL= from a runtime cliloader line, because ocloc
  mispredicts it.

## xe_hpg (SG8)

### xe_hpg bring-up (DG2, SG8)

xe_hpg (SG8, no 2D block IO) takes the `sdpa_ocl` lane for PREFILL, MIXED and plain SDPA. GENERATE runs the opt kernels.
The SG8 arm (`SG8` in `sdpa_ocl_config.cl`, i.e. `SUBGROUP_SIZE == 8`) feeds the DPAS an `int8` A operand with two
halves per lane (lane l = reduction elements 2l, 2l + 1):

- The K tile is read by `k_tile_dword`: a dword per key row, with a two-ushort fallback for an unaligned or tail tile,
  guarded at run time by `k_dword_ok`.
- The S*V A operand is one 8-row dword block read of `S_slm`.
- Q staging, softmax, the mask / causal / sink code, the V gather and the output are lane = query / value column code
  shared with SG16.

The SG8 arm reads these caches:

- Paged pages: `pa_k_tile_gather` / `pa_k_tile_q_gather` (lane = channel pair) and `pa_v_tile_gather` /
  `pa_v_tile_q_gather` (lane = value), for f16, i8 BY_TOKEN, i8 BY_CHANNEL and u4 BY_CHANNEL pages.
  - The V page index of each 16-key block comes from one uniform load per block (`pa_v_pages`). The SG16 form (a
    per-lane load plus `sub_group_broadcast`) gave wrong pages on DG2 under some code shapes.
  - A compressed MIXED reads its new tokens from Kc / Vc: `k_tile_dword`, `kc_tile_u4_gather`, `vc_tile_gather`.
- Plain i8 KV: `k_tile_dword_i8` dequantizes per element. A plain int4 cache, and i8 data without scale / zp tensors,
  are refused.

The SG8 host jit differs from SG16 as follows:

- `block2d_io_allowed()` forces the 2D block and 1D page flags to 0, whatever the overrides say.
- The tiling is 16 x 16 keys x queries with 4 x 2 subgroups up to head 128, and 8 x 2 / 16 x 2 at 256 / 512.
- `MICRO_MATH` is off.
- The KQ depth loop and the S*V key loop are not unrolled (`SG8_KQ_UNROLL` / `SG8_SV_UNROLL` = 1). Unrolled whole, IGC
  2.41 spilled at every head.
- 256 GRF is always requested.
- `sdpa_ocl_config.cl` `#error`s on SG8 at every spot that would be silently wrong there (2D block IO, the SG16
  compressed-page and Kc / Vc readers), because DG2 compiles a SG16 `short8` DPAS operand without emitting a DPAS.

To inspect the SG8 jit without a DG2:

1. Apply the local, out-of-tree patch that forges `device_info::arch` from `OV_GPU_ARCH_OVERRIDE`.
2. Run with `OV_GPU_DUMP_SOURCES_PATH` set.
3. Compile the dump offline with ocloc for DG2 and check that every kernel has a nonzero DPAS count.

The kernel choices of such a run mean nothing; only the dumped sources do.

### xe_hpg PA PREFILL kernel

`sdpa_ocl_hpg_pa_prefill.cl` replaces the generic SG8 body for these stages. `hpg_pa_prefill_ok()` /
`hpg_plain_prefill_ok()` pick it, `hpg_pa_prefill_tiling()` tiles it, and the `HPG_PA_PREFILL` jit constant includes it:

- PA PREFILL at heads 64 / 96 / 128 / 256 / 512: f16, k == v, no alibi or runtime scale. Sliding window, sink and
  token_type_ids are allowed.
- PA MIXED at the same heads:
  - On f16 caches, without token_type_ids or qq_bias. Every key is read from the pages.
  - On i8 BY_TOKEN and i8 / u4 BY_CHANNEL caches, with the new tokens from Kc / Vc. The key loop is cut at `past_len`.
- Plain SDPA PREFILL at every multiple of 8 from 32 to 256, and 512 (`hpg_plain_head_ok()`). Conditions:
  - Causal is allowed only without a mask. No runtime scalar mask, runtime scale, sink or sliding window.
  - The only compressed cache allowed is the per-channel one (`HPG_PC`).
  - Q, K, V and the output are rank-4 with the head dimension innermost and unpadded, or V is transposed.

What it changes against the generic SG8 kernel:

| | Generic SG8 kernel | xe_hpg PA PREFILL kernel |
|---|---|---|
| Tiling | 16 x 16 subgroup tiles, 4 x 2 / 8 x 2 / 16 x 2 subgroups | one key subgroup per 16 value columns. Up to head 128: 32 x 16 tiles in 2..8 x 2 subgroups. Above it: 16 x 16 in 9..16 x 2. Head 512: 16 x 16, 32 x 1. A compressed MIXED at heads 64 / 96 / 128 / 256: 16 x 32, one query row of subgroups (`SDPA_OCL_HPG_PA_COMP_Q32`) |
| KQ | DPAS(K, Q), K repacked into the `int8` A operand | DPAS(Q, K): Q as one `ulong4` SLM block read, K straight from the input (one 32 B read per key row); the scores are transposed to lane = query through SLM |
| S*V | DPAS(P, V), V gathered per value | DPAS(V, P): V rows read as dwords and interleaved per key pair |
| V latency | loads in the S*V loop | the first `HPG_PA_V_LEAD` key blocks of V are loaded before the P barrier wait: 6, 3 with 32 value columns per S*V subgroup, 1 at head 512 ("xe_hpg follow-ups") |
| Mask | per element | PA: skipped for a subgroup tile wholly below the diagonal and inside the window; causal, window and image group are one unsigned compare. Plain SDPA: a tensor mask is read 8 keys at a time (`hpg_mask8()`) and never skipped |

More details:

- Rows past the subsequence are clamped to its last key / query and masked to -INFINITY, so no read leaves it.
- Heads that are not a multiple of 16 (plain SDPA only, e.g. 40 / 72) read the last depth tile as 16 B (`HPG_TAIL`), and
  the last value subgroup stores only its own columns.
- A static feature padding must keep every head and token start a multiple of 4 B. A dynamic one is taken on trust,
  except Q's: `q_dword_ok` checks it, with a two-ushort fallback. Kc / Vc of the compressed MIXED are read with dword
  loads and no fallback.
- An indirect op is admitted: `SDPAOptImpl::execute()` dispatches the PREFILL stage only in a step without a beam
  reorder.

### xe_hpg reader (SG8)

`sdpa_ocl_hpg_decode.cl` is an SG8 port of `sdpa_ocl_decode`. It keeps the same contract, partitions, work split and
dequant identities, but every read is per lane and `SG_PER_WG` is 8 (`sg8_grf_estimate()` for M). It is not selected
(`sdpa_ocl_decode_reader_available()` refuses xe_hpg), so its code is kept but never compiled. On the A770 it took
2-7x the time of the opt single-token kernels, and the cause was not analysed: at 1K keys a call is a few hundred
threads. Running it again needs that device gate changed. Its suite (`smoke_paged_attention_decode_tm`, DEC_hpg) skips
on xe_hpg.

### u4 page reads of the opt kernels on xe_hpg

Every GENERATE step on xe_hpg runs `paged_attention_opt.cl`. With a u4 cache, `hpg_u4_generate_reads()` changes two
reads there. The layout, the dequantization and the summation order stay the same, and other devices compile upstream's
reads.

- `PA_U4_V_BYTE_PER_LANE` (both single-token kernels, with `USE_DUAL_NIBBLE_V_OPT`): a lane owns V byte `b`, i.e. head
  dims `b` and `b + PACKED_V_HEAD_SIZE`. A subgroup then reads its 16 bytes of a token with one block read, each byte
  once.
- `PA_U4_K_ROW_LOADS` (`pa_gqa_single_token` only, `K_HEAD_SIZE % 32 == 0`): the lane (= token) loads its whole K row up
  front with `vload4` of `uint`.

## Debug and bisection switches

The host reads these switches when it generates a kernel. The default build has `SDPA_OCL_NO_GETENV` ON (cmake
option in `ocl_v2/CMakeLists.txt`), which compiles every switch out: an unset value is assumed and `getenv` is never
called. Build with `-DSDPA_OCL_NO_GETENV=OFF` to use them.

| Variable | Effect |
|---|---|
| `SDPA_OCL_KQ_TILE_KEYS`, `_TILE_QUERIES`, `_PER_WG_KEYS`, `_PER_WG_QUERIES` | Override the KQ tiling (`kq_sg_tile_keys` 16 or 32). On xe_hpg they also drop the PA PREFILL kernel |
| `SDPA_OCL_TRACE_CONFIG`, `SDPA_OCL_TRACE_STAGE` | Print the chosen tiling / PA stage |
| `SDPA_OCL_256GRF`, `SDPA_OCL_DECODE_256GRF` | Large-GRF compile (always on for `SDPAOclGenerator` on xe_hpg) |
| `SDPA_OCL_512GRF` | 512 GRF compile on Xe3p and later (ignored before). Applied after the KQ overrides; a workgroup over 16 subgroups then fails `choose_config()` |
| `SDPA_OCL_V_PREFETCH`, `_V_PREFETCH_L3`, `_SM_BRANCHLESS`, `_MAX_SPLIT`, `_MASK_LAST` | PREFILL loop changes; `0` / `1` forces each off / on |
| `SDPA_OCL_V_I8_PREFETCH` | Plain per-channel i8 V tile prefetch |
| `SDPA_OCL_PLAIN_MIRROR`, `_PLAIN_TABLE_FLAGS`, `_PLAIN_D64`, `_PLAIN_D512`, `_PLAIN_DECODE` | Plain-SDPA stage tilings; `0` restores the bare table tile ("Stage tilings") |
| `SDPA_OCL_WIDE_READS` | Wide-read bit mask (`1` K pair, `2` V pair, `4` Q_slm `ulong4`, `0` narrow) |
| `SDPA_OCL_CAUSAL_SKIP` | `CAUSAL_TILE_SKIP` off / on |
| `SDPA_OCL_MICRO_MATH` | `sdpa_micro` rounding off / on for PA PREFILL |
| `SDPA_OCL_Q_2D`, `_KV_2D`, `_A_2D`, `_K_I8_2D`, `_V_I8_2D` | Plain-SDPA block IO paths |
| `SDPA_OCL_K_PA_2D`, `_V_PA_2D`, `_K_PA_I8_2D`, `_V_PA_I8_2D`, `_K_PA_1D`, `_V_PA_1D` | Cache page read paths (`0` = scalar gather, same dequant) |
| `SDPA_OCL_PA_K_WIDE`, `_PA_K_WIDE_TILES` | MIXED f16 page K read: depth tiles per message (default 2), tiles issued together (default 4) |
| `SDPA_OCL_PA_CUR_F16` | MIXED new tokens from Kc / Vc (`0` = from the cache, lossy) |
| `SDPA_OCL_FP8_Q_LO` | `1`: `sdpa_ocl_fp8` with Q `hi` + `lo` (default `0`: `hi` only, "FP8 KV cache"); the PREFILL / MIXED cases of `smoke_paged_attention_fp8_kv` then fail unless the test's `q_lo` is set too |
| `SDPA_OCL_MIXED_PREFETCH_V`, `_K` | MIXED page prefetches |
| `SDPA_OCL_HPG_PA_PREFILL`, `_HPG_PA_MIXED`, `_HPG_PLAIN_PREFILL` | `0`: the xe_hpg stage takes the generic SG8 kernel instead of `sdpa_ocl_hpg_pa_prefill.cl` |
| `SDPA_OCL_HPG_PA_V_LEAD`, `_HPG_PA_KQ_UNROLL`, `_HPG_PA_COMP_Q32`, `_HPG_PA_TILE_*`, `_HPG_PA_PER_WG_*` | xe_hpg PA PREFILL kernel: V lead, KQ unroll, compressed-MIXED tile shape, tiling |
| `SDPA_OCL_SG8_KQ_UNROLL`, `_SG8_SV_UNROLL` | Generic SG8 kernel loop unroll (default 1; `0` = whole, which spills) |
| `SDPA_OCL_DECODE_M`, `_SG_PER_WG`, `_PREFETCH`, `_K_2D`, `_V_2D`, `_LOW_REG`, `_V_PAGE_1D`, `_K_LANE_TILES` | Decode tuning, block IO and layouts (the layouts are bit-identical either way) |
| `SDPA_OCL_BIDIR`, `SDPA_OCL_BIDIR_GATE` | Negative controls of the image-group mask and its empty-buffer gate |
| `SDPA_OCL_NEG_X5` | Per-channel KV negative controls: `1` / `2` K / V scale and zp of the neighbouring channel, `3` / `4` swapped K / V nibbles |
| `SDPA_OCL_NEG_SG8` | SG8 negative controls; each value breaks one mapping on purpose (summary below) |

`SDPA_OCL_NEG_SG8` values, the mapping each one breaks, and the tests that must fail with it. The generic-kernel
values of the PA MIXED readers are checked with `SDPA_OCL_HPG_PA_MIXED=0`:

| Value | Breaks | Must fail |
|---|---|---|
| 1 / 2 / 3 | the K pair order / the S*V A operand (read transposed) / the `S_slm` pair order | the sharp-softmax cases |
| 4 | nothing: forces the unaligned-K fallback, the unaligned-Q staging of the xe_hpg PREFILL kernel and the checked per-key transposed-V path | must pass, except the IGC hazard cases ("xe_hpg follow-ups") |
| 5 / 6 | the full / per-key mask read (wrong lane width / one lane off) | the mask cases without causal (under causal the mask is not read) |
| 7 / 8 / 9 | the sink counted in every subgroup / qq_bias read transposed / the sliding window one 16-key block short | `smoke_paged_attention_feature_*`; 9 also the window cases of `smoke_paged_attention_prefill_h128` |
| 10 | xe_hpg PREFILL kernel: plain-SDPA K / V of batch 0, KV head 0 | `smoke_sdpa_hpg_rows` (cases with two batches or KV heads) |
| 11 / 12 / 13 | xe_hpg PREFILL kernel mask: the first query's row / batch 0, head 0 / the 8-key halves swapped | the mask cases of `smoke_sdpa_hpg_rows` |
| 14 / 15 / 16 | xe_hpg PREFILL kernel PA MIXED: the 8-key halves of each K page swapped / the past ignored by the causal bound / V of adjacent pages swapped | `smoke_paged_attention_mixed_tm`; 15 also every compressed MIXED case of `smoke_paged_attention_comp_tm` it serves |
| 18 | xe_hpg PREFILL kernel: head-72 output columns stored unshifted | the head-72 cases of `smoke_sdpa_hpg_rows` |
| 19 / 20 / 21 / 22 | i8 BY_TOKEN page: the K comp of tokens 0..7 for both 8-key groups / the V scales of a lane's two keys swapped / the V zps of the next key pair / the two K channels of a dword swapped | `smoke_paged_attention_comp_tm` |
| 23 / 24 | i8 BY_CHANNEL page: the (scale, zp) pairs of a lane's two channels swapped / scale and zp of a pair swapped | `smoke_paged_attention_comp_tm` |
| 25 / 26 | u4 page: the other nibble of K / V | `smoke_paged_attention_comp_tm` |
| 27 / 28 | compressed MIXED: the next new token's Kc / Vc row | `smoke_paged_attention_comp_tm` (cases outside the tolerance) |
| 29 | xe_hpg PREFILL kernel compressed MIXED: the key loop not cut at `past_len` | the u4 MIXED cases of `smoke_paged_attention_comp_tm` |
| 30 - 35 | the SG8 decode reader | `smoke_paged_attention_decode_tm` (not run while the reader is off) |
| 36 / 37 / 38 | generic token-major MIXED readers: the two keys of a K pair swapped / the V pages of adjacent blocks swapped / the odd V row of a pair read past k | `smoke_paged_attention_mixed_tm` (38: the NaN-poisoned cases) |
| 39 | xe_hpg PREFILL kernel plain SDPA: the lower-right shift of causal queries dropped | the causal cases with kv > q |
| 40 / 45 | xe_hpg PREFILL kernel: the two keys of each dword of a transposed V swapped / the same in the tiles read without per-block checks only | the transposed-V cases with more than one query / with an even pitch and a whole key tile |
| 48 / 49 / 50 / 51 | `HPG_PC` reader: the two channels of each K dword swapped / the V zp applied nowhere / the 1152 of the `HPG_PC_XOR` V widening left in / Q staged without the `HPG_PC_XOR` K channel order | the per-channel and GQA unit cases (49: the asymmetric multi-query ones; 51: the i8 multi-query `[key][value]` ones and the static multi-query `sdpa_gpu_transposed_v_i8` ones) |
| 52 | `HPG_PC` reader: the two keys of each dword of a transposed i8 V in the aligned-dword tiles | the multi-query `sdpa_gpu_transposed_v_i8` cases with a whole key tile of rows off a dword |

A negative control that passes its suite means the suite does not observe the feature.

## Known issues

### Correctness

- **Transposed V off the lane.** The GQA decomposition (#40146) hands every fused `[B, KV heads, head size, S]` V cache to
  SDPA as value order `{0,1,3,2}`, on every device.
  - Where `sdpa_ocl` does not serve the op (`OV_GPU_ENABLE_SDPA_MICRO=0`, a head above 512), the opt kernels read it.
    The 30 rows without a per-channel cache pass at heads 64-576 (B70, `MICRO=0`).
  - `SDPAOpt::validate_impl()` still sends a dynamic head, and a query precision outside
    `op::SDPA::get_supported_precisions()`, to `sdpa_ref`. Not measured here; a dynamic head is wrong on `sdpa_ref` on
    master even for a plain cache.
- **Per-channel caches that `sdpa_ocl` does not read.** The decomposition hands every per-channel quantized cache to
  SDPA as is: also u8 8-bit, a head above 512, or a dynamic head.
  - `per_channel_kv_supported()` refuses those, so they run `sdpa_ref`. Off the lane, every per-channel cache runs
    `sdpa_ref`.
  - Master fails the u8, head-576 and dynamic-head cases.
  - On this branch (B70, 2026-11-28), an i8 cache at head 576 faults with a transposed V and was once wrong with a plain
    V. An i8 cache at head 64 with a transposed V under `MICRO=0` is wrong and then faults.
  - A static head up to 512 on the lane passes.
- **BY_CHANNEL comp size under f32 / ACCURACY inference.** `transformations_pipeline.cpp` sizes the per-channel comp by
  the inference precision. `graph/paged_attention.cpp` and `ops/paged_attention.cpp` assume f16 comp, so the block-size
  check should fire. Master has the same code. Found by code reading only.
- **Cache writer misaligned input.** `pa_kv_cache_update_ref.cl` loads new K / V tokens with `BLOCK_READN`, which needs a
  4 B aligned address. A K / V input whose rows start 2 B off a dword is written to the cache wrong, on every arch and on
  master too. A compressed MIXED hides it for the current step, because it reads the new tokens from Kc / Vc; a later step
  reads them back wrong.
- **SG16 `smoke_paged_attention_comp_tm` cases 31, 32, 47, 49** fail on Xe2 (B70: 0.174 / 0.045 / 0.028 / 0.048 against
  0.025).
  - 31 / 32 / 47 have static paddings that fail both block2d tiers. Their new tokens come back from the cache, through
    the writer issue above. 47 also gets the u4 rounding.
  - 49 has a dynamic padding with a 260 B stride, which the fixup tier takes on trust ("Block2d rules").
  - Master (`sdpa_micro`) is wrong on the same four inputs, so this is not a regression.
  - Skipped off xe_hpg (`sg16_known_issue` in `paged_attention_gpu_test.cpp`); xe_hpg runs them.
- **xe_hpg PREFILL kernel, dynamic Kc / Vc padding.** The compressed MIXED of the xe_hpg PREFILL kernel reads Kc / Vc
  with dword loads and takes a dynamic padding on trust. A dynamic padding 2 B off a dword reads wrong values (the
  disabled `paged_attention_comp_tm_residual_test`). A static one takes the generic kernel.
- **PA test harness u4 V row.** `paged_attention_gpu_test.h` writes the past tokens' u4 V rows `v / 2` bytes apart, but
  the writer and the readers align the row to 16 B. They agree only for V heads that are multiples of 32. The cache-based
  u4 reference asserts that, and the u4 cases keep to it.
- **`sdpa_opt` PA runtime scale.** `sdpa_opt.cl` types a paged-attention runtime scale as `INPUT3_TYPE`, a 32-bit index
  input there, so `pa_sdpa_opt` PREFILL / MIXED read the 16-bit scale as an int32. Real models have a constant scale.
  `paged_attention_runtime_scale_test` is skipped below Xe2.

- **A mask that broadcasts the output.** `ov::intel_gpu::op::shape_infer()` passes only Q / K / V to the core shape
  inference, and the kernels take their queries from Q. A fused SDPA whose mask has more queries than Q, a larger batch or
  a higher rank gets the shape of Q / K / V instead. A static rank-3 op keeps the decomposition on XMX devices. A dynamic
  op, a rank-4 op, and a static rank-3 op without XMX stay fused, on master too (code reading). A rank-4 mask on a rank-3
  op stays fused as well (only a rank-3 output is decomposed) and fails to compile in `TransposeSDPAMatcher` ("Accessing
  out-of-range dimension"; measured on the branch, master has the same rules and pass).

### Latent

- `SDPAOclGenerator::supported()` admits bf16 for paged attention, but every compressed-cache path assumes f16 (e.g.
  `as_half8(pA)` in `pa_v_comp_fold()`). Only `PagedAttentionOpt::validate_impl()` keeps bf16 away.
- The plain-SDPA i8 bias trick is exact only for an integer zero point. That holds today, but dispatching plain int4
  (zp in the query type) would round the zp, and the 0.1 tolerance of the kv_cache_sdpa tests would not notice.
- Plain-SDPA int4 KV compiles an `sdpa_ocl` stage that `execute()` never dispatches.
- A plain-SDPA int4 decode with an unaligned head runs the opt single-token kernel, which does not support it.
  `execute()` skips `regular_multi_tokens` whenever the `sdpa_ocl` single-token stage is staged, then skips that stage
  for int4. `unaligned_head_size()` reads the packed layouts, so heads 80 / 112 are harmless; a logical head of 72 would
  be wrong.
- `unaligned_head_size()` applies the rank-3 descriptor orders to 4D-canonicalized layouts, so it reads the sequence
  length instead of the head size. It does not move an op that `sdpa_ocl` serves (heads that are multiples of 16 only).
- Rank-3 Q / K / V with a dynamic padding on an axis after the batch (a run-time in-place crop of a fused QKV, for
  example) are read with the wrong pitch. `static_canonicalize_shapes()` moves their pad values with the inserted
  num_heads axis but not the dynamic-pad bits, and `fill_shape_info_data()` takes the values at the old index. Its
  `if (data_padding)` also skips a dynamic padding when the kernel is built, because the sizes are 0 then. The mask
  handles all three (see "Masks"). Master has the same code. This comes from reading the code: not reproduced.
- `tiling_fits_device()` allows 1,024 work-items whatever the GRF mode, but a 256 GRF kernel cannot dispatch that many.
  Only an override reaches it (`SDPA_OCL_KQ_PER_WG_KEYS=16 SDPA_OCL_KQ_PER_WG_QUERIES=4`: `CL_INVALID_WORK_GROUP_SIZE`).

### xe_hpg follow-ups

- **IGC codegen hazard in the S*V loop of the xe_hpg PREFILL kernel.** One 8 x 8 accumulator tile of a random subgroup
  comes out as garbage (inf, NaN, values in the thousands), differently from run to run. The instruction stream is the
  same; only the SWSB tokens differ.
  - Triggers seen:
    - `SDPA_OCL_HPG_PA_V_LEAD=3` at head 128 with a dynamic K / V padding (`prefill_h128/16`, `/40`).
    - Head 512 with a V lead of 4-6, on Linux and Windows drivers.
    - `IGC_EnableBCR=1`.
    - The `SDPA_OCL_NEG_SG8=4` control build (`prefill_heads/116`, `/143`, `/196`, `smoke_sdpa_hpg_rows/*head512*`).
    - On Linux NEO 26.40 / IGC 2.42.6, the compressed PA MIXED of real models (llama-3.1-8b, gemma-2-9b).
    - Plain SDPA `smoke_ScaledAttnDynamic4D_GPU` f16 head 128 with only V transposed, on the Linux driver.
  - These give correct output on Linux: `IGC_EnableForceDebugSWSB=1`, `IGC_VISAOptions=-DPASTokenReduction`,
    `-globalTokenAllocation` or `-distPropTokenAllocation`.
    - IGC applies `-igc_opts` regkeys process-wide, from the first build only, so there is no per-kernel fix.
    - The only workaround on the Linux driver is the environment variable `IGC_VISAOptions=-globalTokenAllocation` (its
      speed is not measured).
  - On the Windows driver (32.0.101.9175), captures of calls that corrupt on Linux replay bit-exact, and the head-128
    cases pass. Head 512, however, failed there with every V lead except 1, so head 512 takes a V lead of 1 since
    2026-11-10. That is a measured workaround, not a fix. The Windows IGC ignores `IGC_*` variables, so the SWSB controls
    could not be tried there.
  - PA at the other multiples of 16 from 80 to 240 failed at every lead tried and stays on the generic kernel.
  - A change to the S*V loop must pass the dynamic-padding cases several times uncached (`NEO_CACHE_PERSISTENT=0`).
- **Performance against the 2026.5 RC (`sdpa_micro`)**, measured on the A770 before `sdpa_micro` was removed:
  - PA PREFILL at 4K-32K tokens: 1.08-1.14x at head 128, 1.17-1.22x at head 96, 1.12-1.22x at head 256. The first token
    is 1.02-1.17x.
  - The head-128 gap is bounded by the S*V V loads (removing them: -24%), the score transpose (-6.8%) and Q from SLM
    (-5.6%). No knob closes it. What is left is a softmax in the KQ output layout (lane = key), which drops the
    transpose.
  - Prompts up to about 2K tokens: 1.03-1.2x, with an unexplained fixed cost when there are gaps between calls.
  - Compressed MIXED of 256-token chunks: 0.80-0.90x at head 128, 1.14-1.18x at head 64.
  - Image generation (flux.1-schnell): 0.94x.
- **GQA fusion up to head 512**, against the explicit Transpose / dequantization it replaces: the transposed f16 V at
  head 512 is 1.19x, the 4-bit per-channel cache 1.04-1.43x, and the i8 transposed V 1.16-1.47x (multi-query steps,
  one layer). The decode on the opt
  stage is faster (0.65-0.88x). Head-100 decode is slow in either layout; not analysed.
- **The generic SG8 kernel** (heads the PREFILL kernel does not serve, alibi, a runtime scale) was 3.6-14x `sdpa_micro`
  per call.
- **DG2 tests:**
  - `SDPAWithKVCacheTest` bf16 `batch=2 causal=1 compressed=1` head 64 fails in a group run and passes alone.
  - f32 PA (`smoke_PagedAttentionTokenType` `Prc=f32`) ends in `CL_OUT_OF_RESOURCES` on every lane.
  - `paged_attention_test.basic/182` returned `inf` once in a group run.
  - `SDPAFusion.Inference/0` (static rank-3) cannot find its fused node on xe_hpg, because the op is decomposed there
    ("Rank-3 plain SDPA"). This follows from the code; it passes on the B70, LNL and PTL-H.

### Test failures on non-XMX devices

On the UHD 770 (2026-12-07), 2 of 152 `sdpa_gpu*` tests fail, both on `sdpa_opt` (master failed both on 2026-11-27).
They skip on devices without XMX (`SKIP_ON_NON_XMX_SDPA_OPT()` in `sdpa_gpu_test.cpp`) until a separate fix lands:

- `sdpa_gpu_noncausal_tail.static_2q_2kv_333q_777kv_d512` has an error of 5.3e-3 against the 4e-3 bound, the same on
  the B70 with `OV_GPU_ENABLE_SDPA_MICRO=0`. It passes with `OV_GPU_COULD_USE_FLASHATTN_V2=0`. The FlashAttention-2
  stage of `sdpa_opt` accumulates Q.K^T in f32 since #39812, but still accumulates the unnormalized P.V in f16.
- `sdpa_gpu_custom.static_mismatched_kv_head_size_multi_token_uses_sg_scale_factor_2` (K head 16, V head 32): 3831 of
  4096 outputs are wrong. The generated source is byte-identical to the B70's, where the result is right, so the cause
  depends on the device or its compiler. Only the value check skips.

### Test failures on the DG2 CI

The Linux DG2 unit-test CI (`cldnn_unit_tests_dg2`, A770) fails five tests that pass on the B70 and were not reproduced
locally. They skip on xe_hpg (`SKIP_ON_XE_HPG_CI_FAILURE()` in `sdpa_gpu_test.cpp`):

- `smoke_sdpa_hpg_rows/...plain_sdpa/head56_q1025_kv1025_h4_4_b1_bhsd_obhsd_static_mask2`: NaN in the output. Its data is
  a deterministic hash, so the difference is the device or the driver.
- `sdpa_gpu_transposed_v_i8.static_8q_2kv_17q_17kv_d64`, `static_8q_2kv_40q_58kv_d128`,
  `static_b2_8q_2kv_17q_41kv_d64_asym`, `static_8q_2kv_17q_41kv_d512_asym`: the transposed V differs from the plain V by
  2.2e-3 to 3.2e-3 against the 1/512 bound. `tests::random_generator` gives different data on libstdc++ and MSVC, so a
  Windows run does not see the CI's data.

### Test failures on the Xe3 CI

The Windows PTL CI fails `smoke_paged_attention_prefill_heads/...matches_reference/116` and `/143`: head 512, 8 / 2
heads, subsequences {70, 200}, a dynamic Q / K / V padding of 8 (the fixup tier). The kernel is 0.0024 off against the
0.002 bound.

- With the CI's data emulated on the B70, the CI's reference is right, and the B70 passes, also with Xe3's tiling forced.
  The failure needs Xe3 hardware or its driver.
- Not root-caused. Master was not measured on these inputs, so a regression is not ruled out.
- The head-512 dynamic-padding cases skip on Xe3 (`paged_attention_prefill_heads_test`).

### Test coverage gaps

- No test reaches paged-attention bf16, qq_bias with an f16 / u4 / BY_TOKEN cache, a compressed cache with
  token_type_ids, or the u4 scalar page arms (heads 48, 96, 112).
- The harness cannot build a u4 case with a V head of 48 / 80 / 112 (see the harness issue above).
- The low-register decode layout at `Q_PER_WG = 8` (basic/186-189) is caught only by the `sharp_softmax` rows.
- Lower-right causal masking is checked element-wise only by `sdpa_gpu_causal_mask`. Several suites check only
  finiteness, cache contents or cosine >= 0.95.
- `force_implementations` with a kernel name does not choose between the `ocl_v2` SDPA impls. A network forced to
  `"sdpa_ref"` runs `SDPAOpt` (`sdpa_ocl` on its lane), so such a test compares the kernel with itself. The SDPA unit
  tests now check against `sdpa_host_reference()` (`ov::reference`, f32).
- PA harness data (`generate_realistic_data`, N(0, 0.1)) makes a GENERATE output about 0.08 / sqrt(keys). The compressed
  tolerances (0.025 i8, 0.075 u4) then accept an all-zero output from about 150 keys (u4: about 20). Only the f16
  tolerance and `paged_attention_swa_one_partition_test` (NaN-poisoned output) see a missing write.
- The basic PA rows do not observe the bytes the cache writer stores. Broken writer variants changed the K cache of
  10-13 rows and all 186 rows still passed. A writer change needs a byte comparison of the dumped caches.
  `smoke_paged_attention_key_pad_cache` compares the stored K cache for padded key inputs only.
- The qq_bias negative control (`SDPA_OCL_NEG_SG8=8`) fails its 3 MIXED cases only just past the tolerance. A case with
  a short past would be sharper.
- At logits of several hundred the f16 TEMPLATE reference itself is up to 3.0 off an f32 reference. Judge such cases
  against an f32 reference: there, `sdpa_ocl` is within one f16 step.

### Performance opportunities

Each one needs its own measured change.

- Plain SDPA at a head whose row is not a multiple of 16 B (head % 8 == 4: 36, 44, ..., 100): K / V are read element by
  element and both stages spill. At head 100 an SDPA call takes 5.6-6.9x master's `sdpa_micro` (B70). No model with such
  a head is known.
- Plain-SDPA PREFILL with a 2D causal mask: an SDPA-backend LLM prompt is causal through the mask, so every key tile is
  computed. Llama-3.2-1b at 4K takes 7.9 ms per layer against 1.2 ms with `is_causal`. Recognising a causal mask would
  remove most of it.
- Plain-SDPA `d_max` 128 PREFILL: a second shape-agnostic stage with the 256 x 128 tile, chosen at dispatch, would give
  dynamic shapes the long-shape gain.
- Plain-SDPA decode at head 256 with few heads, and per-channel i8 decode at head 256, trail `sdpa_micro` (1.05-1.68x).
  Running plain decode on `sdpa_ocl_decode` was designed and not started.
- Xe3's masked plain PREFILL at `d_max` 64 takes Xe2's tile (llama-3.2-1b 1.03x the bare table tile, gemma-4-e2b 0.74x).
- `sdpa_ocl_decode`:
  - Xe3 from 8K keys: the 16-subgroup low-register layout would beat the 4 subgroups taken now.
  - It compiles one `SG_PER_WG`, but the winner depends on the partition count (i8 keeps 8).
  - The `% 16` page rule is unmeasured for f16 heads 48 / 80.
  - phi-3.5 (head 96 MHA) with an f16 cache at 2K keys is faster on the opt kernel (0.87x).
- Small GQA MIXED steps: `pa_small_q_opt.cl` leaves the GPU mostly idle with few tokens or a short context. `sdpa_ocl`
  has no split over keys, so its few-query MIXED time grows with the context.
- `sdpa_ocl_mixed` with a u4 cache at `d_max` 64 (table tiling) spills 448 B under IGC 2.41, and the `d_max` 512 MIXED
  tile spills 1,920 B.
- MIXED sliding-window layers with a short window (gpt-oss-20b 128 keys, gemma-4-e2b 512 keys) lose to `sdpa_micro` per
  call.
- PA PREFILL at 32 tokens is 1.12-1.42x `sdpa_micro` per call. From 1K it is level or faster.
- The u4 token-major K writer's head-256 GENERATE dispatch is 3-4% slower than master's d-major writer.
- `paged_attention_opt.cl`'s i8 BY_TOKEN K read on the token-major page is a per-lane `vload16`, 10% slower than the old
  d-major read. A 32-bit transpose read might recover it.
- Small items:
  - The MIXED K block reads use only the even entries of `k_page[]`.
  - The single-element runtime mask is re-read for every logit.
  - Plain SDPA takes `d` as a runtime argument although `K_HEAD_SIZE` is jitted.
  - The S*V trim past `k_chunk` and the Vc prefetch are u4 only.
  - `PREFETCH_V` at `d_max` <= 256 requests each L3 line up to four times.
