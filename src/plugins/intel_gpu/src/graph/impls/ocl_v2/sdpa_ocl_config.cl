// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Compile-time configuration of sdpa_ocl.cl: derived tiling, dtype and layout macros, and the
// host/kernel invariants as #errors. Included once, by sdpa_ocl.cl only.

// xe_hpg: 8-lane subgroups. The DPAS A operand is then an int8 of 2 halves per lane (lane l = reduction elements 2l,
// 2l+1 of a row), not the SG16 short8 of 1 half per lane, so every spot that builds or reads an A operand has an
// `#if SG8` arm. SG8 is defined here, so anything above the include of this file spells SUBGROUP_SIZE out.
#define SG8 (SUBGROUP_SIZE == 8)
#if SG8
#  define DPAS_A_T int8
#else
#  define DPAS_A_T short8
#endif

// 16-bit element type of Q/K/V/output (f16 or bf16). The DT_* bodies are not parenthesised: pass only simple operands.
#if INPUT0_IS_BF16
#  define DPAS_MAD_K16 intel_sub_group_bf16_bf16_matrix_mad_k16
#  define PACK_SOFTMAX8(x) _convert_bfloat168_as_ushort8(x)
#  define ACC_TO_OUT8(x)   _convert_bfloat168_as_ushort8(x)
#  define MASK_TO_FLOAT(x) _convert_as_bfloat16_float(as_ushort(x))
#  define MASK_TO_FLOAT2(x) _convert_as_bfloat162_float2(as_ushort2(x))
#  define MASK_TO_FLOAT4(x) _convert_as_bfloat164_float4(as_ushort4(x))
#  define MASK_TO_FLOAT16(x) _convert_as_bfloat1616_float16(as_ushort16(x))
#  define DT_OUT8_T            ushort8
#  define DT_ELEM2_T           ushort2
#  define DT_ELEM2_ZERO        (ushort2)0
#  define DT_FROM_F32(x)       _convert_bfloat16_as_ushort(x)
#  define DT_BITS_FROM_F32(x)  _convert_bfloat16_as_ushort(x)
#  define DT_FROM_RAW(x)       as_ushort(x)
#else
#  define DPAS_MAD_K16 intel_sub_group_f16_f16_matrix_mad_k16
#  define PACK_SOFTMAX8(x) convert_half8(x)
#  define ACC_TO_OUT8(x)   convert_half8(x)
#  define MASK_TO_FLOAT(x) convert_float(x)
#  define MASK_TO_FLOAT2(x) convert_float2(x)
#  define MASK_TO_FLOAT4(x) convert_float4(x)
#  define MASK_TO_FLOAT16(x) convert_float16(x)
#  define DT_OUT8_T            half8
#  define DT_ELEM2_T           half2
#  define DT_ELEM2_ZERO        (half2)0.0h
#  define DT_FROM_F32(x)       (half)(x)
#  define DT_BITS_FROM_F32(x)  as_ushort((half)x)
#  define DT_FROM_RAW(x)       x
#endif

// The additive mask enters the raw score as mask * iscale, where a fill near the float limit (e.g. finfo.min) or -inf
// overflows to -inf, and a fully masked row would come out 0 instead of the reference's uniform weights. Every folded
// mask term is therefore clamped to a bound picked from scale (the log2-domain factor, after *= LOG2E):
// - a power of two with bound * scale in [2^30, 2^31), capped at 2^126, so the products are exact, which the default
//   softmax form S * scale - m_log2 needs (an inexact bound puts m_log2's rounding into every exponent: NaN);
// - a fully masked row gets exponents of exactly 0, i.e. uniform weights (the -bound absorbs |q.k * scale| below 64);
// - next to an unmasked key exp2 of a clamped score is exactly 0, so such rows keep their bits;
// - masks below 2^30 in the log2 domain (|mask| below about 7e8) are unchanged; clamp() takes a NaN mask to the lower bound.
// See "Masks" in the docs.
#define SDPA_MASK_SAT_FOR(scale) ldexp(1.0f, min(126, 30 - max(ilogb(scale), -96)))
#define SDPA_SAT_MASK(x, sat) clamp((x), -(sat), (sat))

// A row whose keys are all saturated so far has m_log2 near -2^30, where floats are 64-128 apart. The default argument
// S * scale - m_log2 is contracted to a mad, so at the row maximum it is exactly 0 only while the saturated score absorbs
// S; with large logits it comes out positive, exp2 overflows and a row with a later visible key tile turns NaN.
// Saturating exp2 to [0, 1] equals capping the argument at 0. Only a mask can saturate a score, so builds without one keep
// plain exp2 (bit-identical). See "Masks" in the docs.
#if WITH_ATTN_MASK || defined(STATIC_SCALAR_ATTN_MASK_VALUE) || defined(HAS_SCALAR_ATTN_MASK)
#  define SDPA_SOFTMAX_EXP(x) clamp(native_exp2(x), 0.0f, 1.0f)
#else
#  define SDPA_SOFTMAX_EXP(x) native_exp2(x)
#endif

// Runtime scale input: SCALE_DATA_T is the input's own storage type (half, float, or ushort for bf16). A bf16 value
// widens to f32 with a shift (bf16_utils.cl is included only for a bf16 Q).
#if SCALE_IS_BF16
#  define SCALE_TO_FLOAT(x) as_float(((uint)(x)) << 16)
#else
#  define SCALE_TO_FLOAT(x) convert_float(x)
#endif

// Sink input: SINK_DATA_T is its storage type (half, float, or ushort for bf16, the upper half of the f32).
#if SINK_IS_BF16
#  define SINK_TO_FLOAT(x) as_float(((uint)(x)) << 16)
#else
#  define SINK_TO_FLOAT(x) convert_float(x)
#endif

// Plain-SDPA KV-compression scales: *_ATTR_SCALES_DATA_T is their storage type, ushort for bf16 (kv_cache_compression.cpp
// types them as the query).
#if KEY_SCALES_IS_BF16
#  define K_COMP_SCALE_TO_HALF(x) convert_half(as_float(((uint)(x)) << 16))
#else
#  define K_COMP_SCALE_TO_HALF(x) convert_half(x)
#endif
#if VAL_SCALES_IS_BF16
#  define V_COMP_SCALE_TO_HALF(x)  convert_half(as_float(((uint)(x)) << 16))
#  define V_COMP_SCALE_TO_FLOAT(x) as_float(((uint)(x)) << 16)
#else
#  define V_COMP_SCALE_TO_HALF(x)  x
#  define V_COMP_SCALE_TO_FLOAT(x) convert_float(x)
#endif

#define kq_wg_tile_keys      (kq_sg_tile_keys * kq_sg_per_wg_keys)
#define kq_wg_tile_queries   (kq_sg_tile_queries * kq_sg_per_wg_queries)
#define kq_key_blocks        (kq_sg_tile_keys / DPAS_ROWS)
#define kq_query_blocks      (kq_sg_tile_queries / SUBGROUP_SIZE)

#define sg_per_wg (kq_sg_per_wg_keys * kq_sg_per_wg_queries)

#define sv_score_blocks      (sv_sg_tile_scores / DPAS_ROWS)
#define sv_value_blocks      (sv_sg_tile_values / SUBGROUP_SIZE)
#define sv_key_blocks        (kq_wg_tile_keys / DPAS_K)
#define q_blocks             (kq_wg_tile_queries / SUBGROUP_SIZE)

// Depth tiles that hold data, for the KQ contraction only. DKS covers D_MAX (K_HEAD_SIZE rounded up
// to a power of two), so at head 72 only 5 of its 8 tiles are real; the rest would load nothing and
// add zero. Bounds the KQ depth loop and the Q staging. D_MAX itself must stay: the S*V split and
// the alpha[] nesting are derived from it (see choose_config()).
#define DKS_FULL ((K_HEAD_SIZE + DPAS_K - 1) / DPAS_K)
// The KQ depth axis is permuted (PA_K_U4_CHANNEL below) for the u4 K page.
// PA_K_WIDE_READS: the token-major f16 K page (USE_2D_BLOCK_IO_K_PA) read two depth tiles per message, PA_K_WIDE_TILES
// depth tiles (PA_K_WIDE_TILES / 2 messages per key group) issued together.
#ifndef PA_K_WIDE_READS
#  define PA_K_WIDE_READS 0
#endif
#ifndef PA_K_WIDE_TILES
#  define PA_K_WIDE_TILES 4
#endif
// Plain SDPA with per-channel compressed K/V (KV_COMP_PER_CHANNEL: the GQA decomposition's quantized cache), optionally
// packed 4-bit (PLAIN_KV_U4: two channels per byte, low nibble = even channel; PLAIN_KV_U4_SIGNED: i4 two's-complement
// nibbles, else u4). Set by the host (add_plain_compressed_jit()) only where they apply.
#ifndef KV_COMP_PER_CHANNEL
#  define KV_COMP_PER_CHANNEL 0
#endif
#ifndef PLAIN_KV_U4
#  define PLAIN_KV_U4 0
#endif
#ifndef PLAIN_KV_U4_SIGNED
#  define PLAIN_KV_U4_SIGNED 0
#endif
#ifndef USE_2D_BLOCK_IO_K_U4
#  define USE_2D_BLOCK_IO_K_U4 0
#endif
#ifndef USE_2D_BLOCK_IO_V_U4
#  define USE_2D_BLOCK_IO_V_U4 0
#endif
#ifndef NEG_X5
#  define NEG_X5 0
#endif
// The packed plain K takes the u4 page's permuted depth labelling (PA_K_U4_CHANNEL below): a byte-column read hands lane
// L the channel pair (2L, 2L + 1) of its 32-channel window, the same as the page's.
// (SG8 reads a byte per lane, the channel pair 2l, 2l + 1 in natural order: k_tile_dword_ch().)
#define PA_K_PERMUTED (IS_PA_K_U4 || (PLAIN_KV_U4 && !SG8))
#if PA_K_PERMUTED
// The u4 depth permutation pairs tiles (2g, 2g+1) over one 32-channel window, so an odd active
// count would leave the last pair half-formed. Round up; DKS is even (D_MAX is a power of two
// >= 32) and DKS_FULL <= DKS, so the rounded value still fits.
#  define DKS_ACTIVE (((DKS_FULL + 1) / 2) * 2)
#else
#  define DKS_ACTIVE DKS_FULL
#endif
#if DKS_ACTIVE > DKS
#  error "sdpa_ocl.cl: DKS_ACTIVE must not exceed DKS (D_MAX is K_HEAD_SIZE rounded up, so it cannot)"
#endif
#if DKS_ACTIVE < 1
#  error "sdpa_ocl.cl: DKS_ACTIVE must cover at least one depth tile"
#endif
#if defined(KV_COMPRESSED) && !KV_COMP_PER_CHANNEL && !(KEY_ZERO_POINTS && VAL_ZERO_POINTS)
// SDPAOclGenerator::supported() admits only asymmetric KV-cache compression with planar scale and
// zero-point tensors -- the only mode kv_cache_compression.cpp produces on the XMX parts this kernel
// runs on -- and every plain-SDPA dequant below assumes a zero point.
#  error "sdpa_ocl.cl: plain-SDPA KV compression must be asymmetric with planar scale/zp tensors"
#endif
#if KV_COMP_PER_CHANNEL
#  if !defined(KV_COMPRESSED) || IS_PAGED_ATTENTION
#    error "sdpa_ocl.cl: KV_COMP_PER_CHANNEL is a plain-SDPA compressed-KV mode"
#  endif
// The per-channel reads hold one channel per lane of a 16-wide subgroup and dequantize in half (f16 queries); SG8 dequantizes
// K per element (k_tile_dword_ch()). The host admits nothing else (per_channel_kv_supported()).
#  if !(SUBGROUP_SIZE == 16 || SG8) || INPUT0_IS_BF16
#    error "sdpa_ocl.cl: per-channel compressed KV is read on SG16 or SG8 with f16 queries only"
#  endif
// Symmetric (no zero-point tensors) or asymmetric for both K and V.
#  if (KEY_ZERO_POINTS + 0) != (VAL_ZERO_POINTS + 0)
#    error "sdpa_ocl.cl: per-channel compressed K and V must both have zero points or neither"
#  endif
#endif
#if PLAIN_KV_U4 && !KV_COMP_PER_CHANNEL
#  error "sdpa_ocl.cl: the plain 4-bit cache is read for per-channel compression only"
#endif
#if (USE_2D_BLOCK_IO_K_U4 || USE_2D_BLOCK_IO_V_U4) && !PLAIN_KV_U4
#  error "sdpa_ocl.cl: USE_2D_BLOCK_IO_K_U4 / _V_U4 read the packed 4-bit plain cache only"
#endif
#if PLAIN_KV_U4 && (USE_2D_BLOCK_IO_K_I8 || USE_2D_BLOCK_IO_V_I8)
#  error "sdpa_ocl.cl: the i8 block reads would read the packed 4-bit cache as bytes"
#endif

// Tiling invariants choose_config() / solve_sv_split() guarantee. A violation does not fail -- it
// silently leaves part of the output uncomputed -- so make any host/kernel drift loud here.
#if (sv_sg_per_wg_values * sv_sg_per_wg_scores) != sg_per_wg
#  error "sdpa_ocl.cl: the S*V split must use exactly the KQ stage's subgroups"
#endif
#if (sv_sg_tile_scores * sv_sg_per_wg_scores) != kq_wg_tile_queries
#  error "sdpa_ocl.cl: the S*V score tiles must cover the workgroup's query tile"
#endif
#if (sv_sg_tile_values * sv_sg_per_wg_values) < V_HEAD_SIZE
#  error "sdpa_ocl.cl: the S*V value tiles must cover the V head dim"
#endif
#if kq_sg_tile_keys != 16 && kq_sg_tile_keys != 32
// One i8 transform read covers 32 keys.
#  error "sdpa_ocl.cl: kq_sg_tile_keys must be 16 or 32"
#endif

// V tile prefetch: 16-row x 64 B blocks of the 2D surface the f16 V reads use, so the input stage only.
#if PREFETCH_V && (IS_PA_MIXED || !USE_2D_BLOCK_IO_KV || SG8)
#  error "sdpa_ocl.cl: PREFETCH_V needs the 2D block f16 V input"
#endif
// V tile L3 prefetch: the PREFILL V input rows, by address; it replaces the block prefetch.
#if PREFETCH_V_L3 && (IS_PA_MIXED || !IS_PREFILL || PREFETCH_V)
#  error "sdpa_ocl.cl: PREFETCH_V_L3 needs the PREFILL V input and excludes PREFETCH_V"
#endif
// Transposed V (value order {..,3,2}): a plain-SDPA input, f16 (v_tile_t()) or a per-channel i8 or packed 4-bit cache
// (v_t_i8_read(), one read per cp block pair); the V prefetches, wide V reads and other V block reads assume the
// [key][value] surface.
#if V_TRANSPOSED && (IS_PAGED_ATTENTION || (defined(KV_COMPRESSED) && !KV_COMP_PER_CHANNEL) || \
                     USE_2D_BLOCK_IO_V_I8 || USE_2D_BLOCK_IO_V_U4 || PREFETCH_V || PREFETCH_V_L3 || (WIDE_READS & 2) || \
                     (KV_COMP_PER_CHANNEL && (sv_key_blocks % 2) != 0))
#  error "sdpa_ocl.cl: V_TRANSPOSED is an f16 or per-channel i8 / 4-bit plain-SDPA input without V prefetch or other V reads"
#endif

// Keys are counted in two units that are equal only on Xe2:
//  DPAS_K (16)     keys per DPAS step: the S*V "cp" block (one 16-token cache page), the S_slm row length,
//                  the row coordinate of the V/Vc reads.
//  SUBGROUP_SIZE   lanes (16 on Xe2, 8 on xe_hpg): the DPAS N dimension (queries of the KQ B operand, value
//                  columns of the S*V B operand) and the width of the lane-per-key vectors (k_mask, mask_tile,
//                  the K comp hoists). Use it for those only.
#if IS_PAGED_ATTENTION && PAGED_ATTENTION_BLOCK_SIZE != DPAS_K
#  error "sdpa_ocl.cl: a cp block (DPAS_K keys) must be exactly one paged-attention page"
#endif

// Keys per half16/float16 vector of mask_tile_2d (a lane loads its own query row): the vector width, not the lane count.
#define MASK_VEC_KEYS 16

// Lane-per-key mask state: key = group * SUBGROUP_SIZE + lane, group < kq_sg_tile_keys / SUBGROUP_SIZE. Never narrower
// than 2: a 1-wide vector would be a scalar and change the Xe2 codegen.
#if (kq_sg_tile_keys / SUBGROUP_SIZE) <= 2
#  define KMASK_HALF_T      half2
#  define KMASK_FLOAT_T     float2
#  define KMASK_TO_FLOAT(x) MASK_TO_FLOAT2(x)
#else
#  define KMASK_HALF_T      half4
#  define KMASK_FLOAT_T     float4
#  define KMASK_TO_FLOAT(x) MASK_TO_FLOAT4(x)
#endif

// The lane a per-key mask broadcast reads (always mask_lane). SDPA_OCL_NEG_SG8=6 shifts it by one lane on purpose, a negative
// control for the key -> (group, lane) split; absent otherwise, so no jit or token stream changes.
#if SG8 && defined(NEG_SG8) && NEG_SG8 == 6
#  define SDPA_MASK_LANE ((mask_lane + 1) & (SUBGROUP_SIZE - 1))
#else
#  define SDPA_MASK_LANE mask_lane
#endif

// Paged attention's MIXED stage: K/V come from the paged cache (plus the raw current tokens).
#define IS_PA_MIXED (IS_PAGED_ATTENTION && !IS_PREFILL)

// Skip the KQ of a subgroup whose keys are all masked for its queries, and the S*V blocks whose scores are all 0 for
// a subgroup's rows (the causal triangle of the diagonal tile, and keys past k); set by add_prefill_pipeline_jit().
#ifndef CAUSAL_TILE_SKIP
#  define CAUSAL_TILE_SKIP 0
#endif

// MIXED u4 / i8 cache page prefetches, set by the host (add_pa_page_read_jit()): they warm up the 8-bit page reads.
#ifndef PA_MIXED_PREFETCH_V
#  define PA_MIXED_PREFETCH_V 0
#endif
#ifndef PA_MIXED_PREFETCH_K
#  define PA_MIXED_PREFETCH_K 0
#endif
#if PA_MIXED_PREFETCH_V && !(IS_PA_MIXED && IS_PA_KV_COMPRESSED && USE_2D_BLOCK_IO_V_PA_I8)
#  error "sdpa_ocl.cl: PA_MIXED_PREFETCH_V needs the MIXED 8-bit V page read"
#endif
#if PA_MIXED_PREFETCH_K && !(IS_PA_MIXED && USE_2D_BLOCK_IO_K_PA_I8)
#  error "sdpa_ocl.cl: PA_MIXED_PREFETCH_K needs the MIXED 8-bit K page read"
#endif

// Kc/Vc exist only in the MIXED signature, so PA_CUR_KV_F16 is forced off everywhere else: a stray
// host define is a no-op rather than a build failure.
#if !IS_PA_MIXED
#  undef PA_CUR_KV_F16
#  define PA_CUR_KV_F16 0
#endif

// Mask-kind predicates: MASK_KIND is the host's compile-time proof of the mask shape (2 = full 2D
// [q>1,k>1], 1 = per-key [q==1,k>1], 0 = scalar/broadcast) and folds the dead branches away; -1
// keeps the runtime MSK_D2/MSK_D3 checks.
#if MASK_KIND == -1
#  define MASK_IS_PER_KEY  (MSK_D2 == 1 && MSK_D3 > 1)
#  define MASK_IS_FULL_2D  (MSK_D2 > 1 && MSK_D3 > 1)
#else
#  define MASK_IS_PER_KEY  (MASK_KIND == 1)
#  define MASK_IS_FULL_2D  (MASK_KIND == 2)
#endif

// Bottom-right-aligned causal mask (plain SDPA only; paged attention shifts by past_len instead):
// every query position moves by causal_offset = max(0, k - q). Unparenthesised: only ever used as a
// comparison operand.
#if !IS_PAGED_ATTENTION && CAUSAL_MASK_LOWER_RIGHT
#  define LOWER_RIGHT_SHIFT(pos) pos + causal_offset
#else
#  define LOWER_RIGHT_SHIFT(pos) pos
#endif

// Bidirectional attention over image-token groups: a maximal run of
// token_type_ids[t] == 1 is a group whose members attend to each other in both directions, on top
// of the causal + sliding-window region. HAS_TOKEN_TYPE_IDS declares the parameter; USE_BIDIR_MASK
// (SDPA_OCL_BIDIR=0) removes only the logic, so the toggle cannot desync the signature from
// get_arguments_desc(). token_type_ids covers the NEW tokens only, so it is indexed in local
// coordinates (key = query_position_offset + local). GENERATE never reaches this kernel.
#define BIDIR_MASK (HAS_TOKEN_TYPE_IDS && USE_BIDIR_MASK && IS_PAGED_ATTENTION)

// Causal mask on the last key tile (and the sliding window's first tiles) only: needs every query of the
// workgroup inside the last tile and no other mask that reaches earlier tiles (bidirectional groups, attention
// masks, the MIXED query offset).
#if CAUSAL_MASK_LAST_ONLY && (!IS_CAUSAL || BIDIR_MASK || WITH_ATTN_MASK || IS_PA_MIXED || CAUSAL_MASK_LOWER_RIGHT || \
                              (kq_wg_tile_keys < kq_wg_tile_queries) || (kq_wg_tile_keys % kq_wg_tile_queries) != 0)
#  error "sdpa_ocl.cl: CAUSAL_MASK_LAST_ONLY needs a plain causal PREFILL with kq_wg_tile_queries dividing kq_wg_tile_keys"
#endif

// A runtime-empty token_type_ids ("[B_token | 0]", no image tokens) is legal and the impl is
// shape-agnostic, so every read is gated on the runtime count. USE_BIDIR_GATE=0
// (SDPA_OCL_BIDIR_GATE) drops the gate as a negative control. Needs a default because it is used in
// C expressions.
#ifndef USE_BIDIR_GATE
#  define USE_BIDIR_GATE 1
#endif

// Row pitch of a K / V page's DATA region, in cache-dtype elements: the head size for f16 and i8. A
// u4 page packs two values per byte in a u8 layout, so the host supplies it: exactly K_HEAD_SIZE/2
// for K (so the page is 12 * K_HEAD_SIZE bytes with its f16 comp) and Align(V_HEAD_SIZE/2,
// SUBGROUP_SIZE) for V. Matches sdpa_ocl_decode.cl's K/V_ROW_ELEMS and the writer.
#ifndef PA_K_ROW_ELEMS
#  define PA_K_ROW_ELEMS K_HEAD_SIZE
#endif
#ifndef PA_V_ROW_ELEMS
#  define PA_V_ROW_ELEMS V_HEAD_SIZE
#endif

// In-page addressing of a K cache page, in K elements: the token-major page, [token, head] like V (paged_attention.hpp).
// The scalar-gather fallbacks (used wherever the host's block2d page rule fails) address through this pair.
#define PA_K_TOKEN_STRIDE  PA_K_ROW_ELEMS
#define PA_K_HIDDEN_STRIDE 1

// Distance in K elements between consecutive (block, kv_head) pages. The comp region grows
// whichever factor it is indexed by, so every layout is the same product ("Paged-attention cache
// layouts" in the docs): BY_TOKEN widens the row (ADJUSTED_K_HEAD_SIZE), BY_CHANNEL adds rows
// (ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE). The data row pitch never includes the comp.
#if IS_PAGED_ATTENTION
#  define PA_K_PAGE_STRIDE (ADJUSTED_K_HEAD_SIZE * ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE)
// Uncompressed: both factors are the plain sizes. Asserted, because the f16 page read spells the
// product out literally.
#  if !IS_PA_KV_COMPRESSED
#    if (ADJUSTED_K_HEAD_SIZE != K_HEAD_SIZE) || (ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE != PAGED_ATTENTION_BLOCK_SIZE)
#      error "sdpa_ocl.cl: an uncompressed PA K page must have ADJUSTED_* equal to the plain sizes"
#    endif
#  endif
#endif

// Offset from a page base to its comp region, in cache-dtype elements (bytes when compressed).
// BY_TOKEN: per-token f16 scale at [token], zp at [PAGED_ATTENTION_BLOCK_SIZE + token]. BY_CHANNEL:
// one interleaved (scale, zp) f16 pair -- one DWORD -- per channel, at [c]. Matches
// pa_kv_cache_update_ref.cl (BC_COMP_OFF / quantize_and_save_per_token).
#if IS_PAGED_ATTENTION
#  define PA_K_COMP_OFF ((size_t)PA_K_ROW_ELEMS * PAGED_ATTENTION_BLOCK_SIZE)
#  define PA_V_COMP_OFF ((size_t)PA_V_ROW_ELEMS * PAGED_ATTENTION_BLOCK_SIZE)
#endif

#if IS_PAGED_ATTENTION
#  if HAS_CHUNK_TABLE
// Chunked KV cache (kv_chunk_table.hpp): the cache inputs are chunk 0 and the other chunks live in separate allocations.
// A "page" (PA_PAGE_T) is then the signed element offset of the (block, kv_head 0) page from the chunk-0 K / V pointer,
// so the consumers keep adding it to K / V: K + PA_K_PAGE_OFF(page, kvh). An out-of-range block takes page 0, which is
// offset 0 here too (block 0 of chunk 0, always allocated). Pointer arithmetic by the wrapped size_t is modular, so a
// negative offset (a chunk allocated below chunk 0) is exact.
#    undef PA_PAGE_T  // a macro, not a typedef: the PREFILL and MIXED stages are compiled into one program
#    define PA_PAGE_T long
#    define PA_K_PAGE_OFF(page, kvh) ((size_t)(page) + (size_t)(kvh) * PA_K_PAGE_STRIDE)
#    define PA_V_PAGE_OFF(page, kvh) ((size_t)(page) + (size_t)(kvh) * PAGED_ATTENTION_BLOCK_SIZE * ADJUSTED_V_HEAD_SIZE)
#    define PA_K_PAGE_OFF_SPELLED(page, kvh) PA_K_PAGE_OFF(page, kvh)
#    define PA_CHUNK_PARAMS , const __global ulong *kv_chunk_table, const uint4 pa_chunk_hdr, const uint kv_layer_idx, \
                              const __global KEY_DATA_T *K, const __global VAL_DATA_T *V, \
                              __private FUNC(pa_chunk_memo_t) *pa_k_memo, __private FUNC(pa_chunk_memo_t) *pa_v_memo
#    define PA_CHUNK_ARGS , kv_chunk_table, pa_chunk_hdr, kv_layer_idx, K, V, &pa_k_memo, &pa_v_memo
#    define PA_K_PAGE_OF(gbid) FUNC_CALL(pa_chunk_page)(kv_chunk_table, pa_chunk_hdr, kv_layer_idx, 0u, (uint)(gbid), (ulong)K, \
                                                        (long)sizeof(KEY_DATA_T), (long)KV_HEADS_NUM * PA_K_PAGE_STRIDE, pa_k_memo)
#    define PA_V_PAGE_OF(gbid) FUNC_CALL(pa_chunk_page)(kv_chunk_table, pa_chunk_hdr, kv_layer_idx, 1u, (uint)(gbid), (ulong)V, \
                                                        (long)sizeof(VAL_DATA_T), \
                                                        (long)KV_HEADS_NUM * PAGED_ATTENTION_BLOCK_SIZE * ADJUSTED_V_HEAD_SIZE, pa_v_memo)
#  else
#    undef PA_PAGE_T
#    define PA_PAGE_T uint
// Element offset of the (page, kv_head) K / V cache page. The V form keeps its call sites' distributed product.
#    define PA_K_PAGE_OFF(page, kvh) (((size_t)(page) * KV_HEADS_NUM + (kvh)) * PA_K_PAGE_STRIDE)
#    define PA_V_PAGE_OFF(page, kvh) ((size_t)(page) * KV_HEADS_NUM * PAGED_ATTENTION_BLOCK_SIZE * ADJUSTED_V_HEAD_SIZE + \
                                      (size_t)(kvh) * PAGED_ATTENTION_BLOCK_SIZE * ADJUSTED_V_HEAD_SIZE)
#    define PA_K_PAGE_OFF_SPELLED(page, kvh) (((size_t)(page) * KV_HEADS_NUM + (kvh)) * PAGED_ATTENTION_BLOCK_SIZE * K_HEAD_SIZE)
#    define PA_CHUNK_PARAMS
#    define PA_CHUNK_ARGS
#    define PA_K_PAGE_OF(gbid) ((PA_PAGE_T)(gbid))
#    define PA_V_PAGE_OF(gbid) ((PA_PAGE_T)(gbid))
#  endif
// Rows of the page starting at key0 that hold keys: slots at or past k were never written, and a NaN
// read from one would survive the masked-out score. A block read clamps its surface height to this.
#  define PA_PAGE_ROWS(k, key0) min((int)PAGED_ATTENTION_BLOCK_SIZE, (k) - (key0))
#endif
// Dequant of a PA cache element: the writer stores 1/scale, so the value read back IS the multiplier.
#define PA_DEQ(q, zp, sc) (((q) - (zp)) * (sc))
// High (hi != 0) or low nibble of a u4 byte.
#define U4_NIBBLE_SEL(b, hi) ((hi) ? ((b) >> 4) : ((b) & 0x0Fu))
// The u4 nibble at bit `sh` of a 16-bit word, as half: as_half(0x6400 | n) is 1024 + n exactly, so the
// subtraction gives (half)n bit for bit. Works on 16-bit words so each key stays in one packed 16-bit lane.
#define U4_TO_HALF(w16, sh) (as_half((ushort)((((w16) >> (sh)) & (ushort)0xF) | (ushort)0x6400)) - (half)1024.0h)
// The signed byte at bit `sh` of a 16-bit word, as half, the same way: 0x6480 ^ b is 0x6400 | (b ^ 0x80) and b ^ 0x80
// is (char)b + 128, so the subtraction gives (half)(char)b bit for bit (and +0 for 0).
#define I8_TO_HALF(w16, sh) (as_half((ushort)((((w16) >> (sh)) & (ushort)0xFF) ^ (ushort)0x6480)) - (half)1152.0h)
// A 4-bit plain-cache value at bit `sh` of a word, as half, exactly: as_half(0x6400 | n) is 1024 + n, so u4 gives n and
// i4 (n ^ 8 then 1032) gives the two's-complement nibble n - 16 * (n >> 3).
#if PLAIN_KV_U4_SIGNED
#  define PLAIN_U4_TO_HALF(w, sh) (as_half((ushort)(((((uint)(w) >> (sh)) & 0xFu) ^ 0x8u) | 0x6400u)) - (half)1032.0h)
#else
#  define PLAIN_U4_TO_HALF(w, sh) (as_half((ushort)((((uint)(w) >> (sh)) & 0xFu) | 0x6400u)) - (half)1024.0h)
#endif
// Per-channel K is folded, not dequantized per element: the KQ DPAS reads the stored code widened to half plus a constant
// KV_K_BIAS (as_half(0x6480 ^ byte) = (char)byte + 1152, as_half(0x6400 | nibble) = nibble + 1024, signed i4 1032 +
// value), Q carries the K scale (q_fold_k_scale()) and sum_d q'_d * (zp_d + KV_K_BIAS) is subtracted from every score of
// the query (k_comp_query_offset()). Exact algebra; it takes every K element's subtract and multiply out of the key loop.
#define I8_WIDE(w, sh) as_half((ushort)((((uint)(w) >> (sh)) & 0xFFu) ^ 0x6480u))
#if PLAIN_KV_U4_SIGNED
#  define PLAIN_K_U4_WIDE(w, sh) as_half((ushort)(((((uint)(w) >> (sh)) & 0xFu) ^ 0x8u) | 0x6400u))
#  define KV_K_BIAS 1032.0f
#elif PLAIN_KV_U4
#  define PLAIN_K_U4_WIDE(w, sh) as_half((ushort)((((uint)(w) >> (sh)) & 0xFu) | 0x6400u))
#  define KV_K_BIAS 1024.0f
#else
#  define KV_K_BIAS 1152.0f
#endif
// Packed 4-bit V read by block (USE_2D_BLOCK_IO_V_U4) or transposed (V_TRANSPOSED, v_t_i8_read()): the value columns of
// each 32-column window (16 on SG8) are permuted like the K depth, so the read needs no shuffle. A window is two value
// blocks, of one subgroup (an even sv_value_blocks) or of two neighbouring ones (one block per subgroup, an even
// sv_sg_per_wg_values); the block with parity h (((sg_j0_sv >> 4) + cd) & 1) takes nibble h of the window's bytes, so lane
// L holds column 2L + h of the window, and the epilogue stores every column where it belongs. The host enables the block
// read for such splits only (v_u4_window_split_ok()); others take v_tile_gather_ch(). A transposed V has no other reader.
#define PLAIN_V_U4_PERMUTED (USE_2D_BLOCK_IO_V_U4 || (V_TRANSPOSED && PLAIN_KV_U4))
#if PLAIN_V_U4_PERMUTED && !((sv_value_blocks % 2) == 0 || (sv_value_blocks == 1 && (sv_sg_per_wg_values % 2) == 0))
#  error "sdpa_ocl.cl: the permuted 4-bit V reads need value blocks that pair into 32-column windows"
#endif
// The 32-column window of value block cd (the read covers it) and the block's half of it.
#define V_U4_WINDOW(sg_j0, cd) ((((int)(sg_j0) + (cd) * SUBGROUP_SIZE) / (2 * SUBGROUP_SIZE)) * (2 * SUBGROUP_SIZE))
#define V_U4_PARITY(sg_j0, cd) ((((int)(sg_j0) / SUBGROUP_SIZE) + (cd)) & 1)
#if PLAIN_V_U4_PERMUTED
#  define V_COMP_COLUMN(sg_j0, cd, l) (V_U4_WINDOW(sg_j0, cd) + 2 * (int)(l) + V_U4_PARITY(sg_j0, cd))
#else
#  define V_COMP_COLUMN(sg_j0, cd, l) ((int)(sg_j0) + (cd) * SUBGROUP_SIZE + (int)(l))
#endif
// Head-dim channel of lane l in K depth tile db for the per-channel scale/zp: contiguous, or the permuted labelling of
// the packed 4-bit K (PA_K_U4_CHANNEL).
#if PLAIN_KV_U4 && PA_K_PERMUTED
#  define K_COMP_CHANNEL(db, l) PA_K_U4_CHANNEL(db, l)
#else
#  define K_COMP_CHANNEL(db, l) ((db) * DPAS_K + (int)(l))
#endif
// Offset of the (depth tile db, query block qb) Q tile in Q_slm.
#define Q_SLM_OFF(db, qb) (((db) * q_blocks + (qb)) * Q_DWORDS * SUBGROUP_SIZE)

// Linkage of every helper in the sdpa_ocl_*.cl headers: a plain `inline` helper changes how the whole kernel is
// optimized; always_inline gives the ISA of the code written in place. Helpers take the lane as `size_t lane` and
// `int lane_i` (converted by the caller): a `(int)lane` inside a helper moves register allocation.
// See "Kernel helpers" in the docs.
#define SDPA_OCL_INLINE __attribute__((always_inline)) inline

// u4 (INT4) token-major BY_CHANNEL K cache: the DPAS depth axis is PERMUTED. The KQ A operand is K
// with lane == head dim, but a K page byte holds channels (2b, 2b+1) -- the writer's adjacent
// nibble order, which keeps a byte inside one writer workgroup -- so a byte-column read hands lane
// L a channel PAIR, never the contiguous (base + L) a DPAS tile wants. Depth is a contraction axis,
// so K and Q both adopt this labelling instead; Q pays for it once, in the SLM staging:
//     PA_K_U4_CHANNEL(db, L) = win + 2L + (db & 1),  win = (db >> 1) * 32,  byte = win/2 + L
// Per-path consequences: "u4 K: the permuted depth axis" in the docs.
#if PA_K_PERMUTED
#  define PA_K_U4_WIN(db)        (((db) >> 1) * (2 * DPAS_K))
#  define PA_K_U4_PAR(db)        ((db) & 1)
#  define PA_K_U4_CHANNEL(db, l) (PA_K_U4_WIN(db) + 2 * (int)(l) + PA_K_U4_PAR(db))
#endif

// u4 V uses the SPLIT convention instead (byte b holds dims b and b + PA_V_ROW_ELEMS): V is the S*V
// B operand, where lane == head dim too, so a read at the folded byte column hands lane c dim base
// + c from either nibble. Both macros are the identity for i8/f16.
#if IS_PA_K_U4
#  define PA_V_U4_HI(base)  ((base) >= PA_V_ROW_ELEMS)
#  define PA_V_U4_COL(base) (PA_V_U4_HI(base) ? ((base) - PA_V_ROW_ELEMS) : (base))
#else
#  define PA_V_U4_HI(base)  0
#  define PA_V_U4_COL(base) (base)
#endif

// Host/kernel drift guards for the token-major BY_CHANNEL K page. Each of these would otherwise
// silently read the wrong bytes rather than fail to build.
#if IS_PA_K_BY_CHANNEL
#  if !IS_PA_KV_COMPRESSED
#    error "sdpa_ocl.cl: IS_PA_K_BY_CHANNEL requires a compressed (i8 or u4) K cache"
#  endif
#  if ADJUSTED_K_HEAD_SIZE != K_HEAD_SIZE
// BY_CHANNEL's comp is sized by CHANNEL, so it grows the page's row COUNT
// (ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE), not its row pitch. A host that added the BY_TOKEN +4 here
// would put every page base 4 * block_size bytes too far apart.
#    error "sdpa_ocl.cl: BY_CHANNEL must leave ADJUSTED_K_HEAD_SIZE == K_HEAD_SIZE"
#  endif
#endif

#if IS_PA_K_U4
#  if !IS_PA_K_BY_CHANNEL
// A u4 PA key cache is always BY_CHANNEL -- execution_config.cpp asserts against 4-bit BY_TOKEN keys
// -- so there is no u4 BY_TOKEN path to write and none is implemented.
#    error "sdpa_ocl.cl: IS_PA_K_U4 requires the token-major BY_CHANNEL page"
#  endif
#  if (K_HEAD_SIZE % 2) != 0
// PA_K_ROW_ELEMS is K_HEAD_SIZE/2 exactly, with no rounding anywhere.
#    error "sdpa_ocl.cl: u4 needs an even K_HEAD_SIZE"
#  endif
#  if (DKS % 2) != 0 || (DKS_ACTIVE % 2) != 0
// The permutation pairs tiles (2g, 2g+1). Always true (D_MAX is a power of two >= 32 and DKS_ACTIVE
// is rounded up to even); checked so a drift in either is loud.
#    error "sdpa_ocl.cl: u4 needs an even DKS/DKS_ACTIVE so the depth tiles pair up"
#  endif
#  if (PA_V_ROW_ELEMS % SUBGROUP_SIZE) != 0
// PA_V_U4_COL folds whole 16-wide byte-column groups, which assumes the split point is one.
#    error "sdpa_ocl.cl: u4 needs PA_V_ROW_ELEMS to be a multiple of SUBGROUP_SIZE"
#  endif
#  if PA_CUR_KV_F16 && !SG8
// The Kc read for u4 uses intel_sub_group_2d_block_read_32b_8r16x1c, whose 8r16x1c geometry is
// hard-coded to exactly one DPAS row-block of keys (8) and one 32-channel u4 window (16 dwords).
#    if DPAS_ROWS != 8
#      error "sdpa_ocl.cl: the u4 Kc dword read is 8r; DPAS_ROWS must be 8"
#    endif
#    if DPAS_K != 16 || SUBGROUP_SIZE != 16
#      error "sdpa_ocl.cl: the u4 Kc dword read is 16 dwords wide; DPAS_K and SUBGROUP_SIZE must be 16"
#    endif
#  endif
#endif

#if PA_K_WIDE_READS
#  if !IS_PA_MIXED || !USE_2D_BLOCK_IO_K_PA || PA_K_PERMUTED
#    error "sdpa_ocl.cl: PA_K_WIDE_READS reads the MIXED token-major f16 K page only"
#  endif
#  if DPAS_K != 16 || SUBGROUP_SIZE != 16 || DPAS_ROWS != 8
// One 16b_16r16x2c read per key group: 16 key rows (two DPAS row-blocks) of two 16-wide depth tiles.
#    error "sdpa_ocl.cl: PA_K_WIDE_READS needs SG16 and DPAS 8x16"
#  endif
#  if PA_K_WIDE_TILES < 2 || (PA_K_WIDE_TILES % 2) != 0
#    error "sdpa_ocl.cl: PA_K_WIDE_TILES must be a positive even number (two depth tiles per read)"
#  endif
#endif

// 1D subgroup block read of a whole u4 page, for rows block2d cannot take (head 32/64: 16/32-byte
// rows, under the 64 B minimum). intel_sub_group_block_read_uc16 lands component i of lane L on
// byte SUBGROUP_SIZE * i + L of the page's contiguous data region, so with COLS = ROW /
// SUBGROUP_SIZE
//     SUBGROUP_SIZE * (PA_PAGE_UC16 * r + i) + L == t * ROW + SUBGROUP_SIZE * c + L
//                                           <=>  PA_PAGE_UC16 * r + i == t * COLS + c
// places (token t, 16-byte column group c) with no shuffle. r and i must stay compile-time
// constants (a runtime i turns the uchar16 subscript into indirect addressing), so a caller with a
// runtime c biases the base by SUBGROUP_SIZE * c and passes c = 0. Reads may overhang into the
// page's own comp arrays, never past the allocation ("u4 1D page read" in the docs).
#define PA_PAGE_UC16          16                                     // components of a uchar16
#define PA_PAGE_RD_BYTES      (SUBGROUP_SIZE * PA_PAGE_UC16)
#define PA_PAGE_COLS(ROW)     ((ROW) / SUBGROUP_SIZE)                // 16-byte column groups per row
#define PA_PAGE_READS(ROW)    PA_PAGE_COLS(ROW)                      // reads to cover one column group
#define PA_PAGE_R(ROW, t, c)  (((t) * PA_PAGE_COLS(ROW) + (c)) / PA_PAGE_UC16)
#define PA_PAGE_I(ROW, t, c)  (((t) * PA_PAGE_COLS(ROW) + (c)) % PA_PAGE_UC16)

#if USE_1D_BLOCK_IO_K_PA_U4 || USE_1D_BLOCK_IO_V_PA_U4
#  if !IS_PA_K_U4
// The dequant reused below is the u4 nibble one; i8 pages take the block2d paths or the gather.
#    error "sdpa_ocl.cl: the 1D page read is implemented for the u4 BY_CHANNEL token-major page only"
#  endif
#  if PAGED_ATTENTION_BLOCK_SIZE != SUBGROUP_SIZE
// One key group == one page == one subgroup width is what makes the page's token index equal the
// key's subgroup-local index, which is what makes t a compile-time constant above.
#    error "sdpa_ocl.cl: the 1D page read assumes PAGED_ATTENTION_BLOCK_SIZE == SUBGROUP_SIZE"
#  endif
#endif

// Row geometry the mapping needs, asserted per tensor because the host gates K and V independently
// (at head 48 the u4 V row is 32 bytes and qualifies, the K row is 24 and does not). A drift would
// otherwise read the wrong bytes rather than fail to build.
#if USE_1D_BLOCK_IO_K_PA_U4
#  if (PA_K_ROW_ELEMS % SUBGROUP_SIZE) != 0 || PA_PAGE_COLS(PA_K_ROW_ELEMS) > PA_PAGE_UC16 || \
      (PA_PAGE_COLS(PA_K_ROW_ELEMS) & (PA_PAGE_COLS(PA_K_ROW_ELEMS) - 1)) != 0
#    error "sdpa_ocl.cl: the 1D K page read needs PA_K_ROW_ELEMS = SUBGROUP_SIZE * 2^n, n <= 4"
#  endif
#endif
#if USE_1D_BLOCK_IO_V_PA_U4
#  if (PA_V_ROW_ELEMS % SUBGROUP_SIZE) != 0 || PA_PAGE_COLS(PA_V_ROW_ELEMS) > PA_PAGE_UC16 || \
      (PA_PAGE_COLS(PA_V_ROW_ELEMS) & (PA_PAGE_COLS(PA_V_ROW_ELEMS) - 1)) != 0
#    error "sdpa_ocl.cl: the 1D V page read needs PA_V_ROW_ELEMS = SUBGROUP_SIZE * 2^n, n <= 4"
#  endif
#endif

// SG8 tripwires: each is a spot that compiles on SG8 but is silently wrong there.
#if SUBGROUP_SIZE != 16
#  if USE_2D_BLOCK_IO_Q || USE_2D_BLOCK_IO_KV || USE_2D_BLOCK_IO_A || USE_2D_BLOCK_IO_K_I8 || USE_2D_BLOCK_IO_V_I8 || \
      USE_2D_BLOCK_IO_K_PA || USE_2D_BLOCK_IO_V_PA || USE_2D_BLOCK_IO_K_PA_I8 || USE_2D_BLOCK_IO_V_PA_I8
#    error "sdpa_ocl.cl SG8: 2D block IO needs a 16-wide subgroup; the host must force every USE_2D_BLOCK_IO_* to 0 (plan S5)"
#  endif
// SG8 MIXED reads every compressed page with the SG8 gathers: pa_k_tile_q_gather (i8 BY_TOKEN / BY_CHANNEL and u4, with
// the per-channel comp read next to the bytes) and pa_v_tile_q_gather. The 1D page reads are 16-lane block reads
// (sdpa_gen_ocl.cpp keeps them off without block IO).
#  if USE_1D_BLOCK_IO_K_PA_U4 || USE_1D_BLOCK_IO_V_PA_U4
#    error "sdpa_ocl.cl SG8: the 1D u4 page reads are 16-lane block reads"
#  endif
// The contiguous K input reads (k_tile_dword, and k_tile_dword_i8 for the plain i8 cache), the f16 page gather
// (pa_k_tile_gather) and the compressed page gather (pa_k_tile_q_gather) have an int8 A form. PA_CUR_KV_F16 reads Kc with
// k_tile_dword (kc_tile_u4_gather in the permuted depth of a u4 cache) and Vc with vc_tile_gather on SG8; the Kc / Vc base
// fixup is block2d only.
#  if IS_PA_MIXED && PA_CUR_KV_F16 && BLOCK2D_KV_CUR_BASE_FIXUP
#    error "sdpa_ocl.cl SG8: the Kc / Vc base fixup is for 2D block reads"
#  endif
#endif

#define SDPA_OCL_CONFIG_INL 1
