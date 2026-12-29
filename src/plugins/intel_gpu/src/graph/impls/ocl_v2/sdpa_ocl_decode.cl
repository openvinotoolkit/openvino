// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// PagedAttention GENERATE (decode) stage on DPAS + 2D block IO ("sdpa_ocl_decode" in the docs). One query per sequence
// flips sdpa_ocl.cl's DPAS roles: here A = Q (M = Q_PER_WG heads) and B = K, so the scores land one per lane
// (lane == key) and the softmax is two subgroup reduces.
//
// Operand mapping (for every operand, lane == that matrix's COLUMN index):
//   KQ   S[key] = sum_d Q[d] * K[key][d]      N = key, depth = d
//        A = short: lane = d (Q)    B = int8: lane = key (a K row)    C = float: lane = key
//   SV   O[d] = sum_key P[key] * V[key][d]    N = d, depth = key
//        A = short: lane = key (the KQ result layout, no shuffle)    B = int8: lane = d, VNNI
// Both B operands come straight out of token-major [PAGED_ATTENTION_BLOCK_SIZE tokens, head] pages:
// K through transpose_32b_16r8x1c (lane = key; i8/u4 view the page as dwords, as block2d has no
// 8-bit transpose), V through the 16b / 8b VNNI transform.
//
// A compressed cache's dequant is affine, so it moves off the B operands:
//   BY_TOKEN K:    S[key] = sc[key] * (sum_d Q[d] * q[key][d] - zp[key] * sum_d Q[d])
//   BY_CHANNEL K:  S[key] = sum_d (Q[d] * sc[d]) * q[key][d] - sum_d (Q[d] * sc[d]) * zp[d]
//   V (BY_TOKEN):  O[d]   = sum_key (P[key] * sc[key]) * (q[key][d] - zp[key])
// Per-key factors are per-lane scalars (lane == key), per-channel ones ride in the A operand, and
// only the V zp needs a broadcast. The softmax denominator stays sum(P): the V scale belongs to the
// value.
//
// GQA: a workgroup takes Q_PER_WG q-heads of one kv group (1/2/4/8, the DPAS repeat count) and loads every K/V tile once
// for all of them.
//
// Work split: this kernel writes the intermediates of paged_attention_opt.cl's SDPA_STAGE_1 (pa_sdpa_finalization_stage)
// unchanged:
//   partition p covers keys swa_start_token + [p, p + 1) * SEQ_LEN_PARTITION_SIZE
//     (with a sliding window the host drops the fully-masked prefix, so p = 0 need not start at 0)
//   total_partitions_num == get_num_groups(2)
//   effective_seq_len > SEQ_LEN_PARTITION_SIZE && total_partitions_num > 1,
//   effective_seq_len = seq_len - swa_start_token (the length the finalization partitions)
//        -> exp_sums / max_logits against the partition's OWN max, tmp_out divided by the
//           partition's own sum
//   otherwise -> output directly: the finalization skips a sequence with one partition, while
//        the host sizes the dispatch for the worst-case window (ceil(SWA / 16) + 1 pages, so 2
//        partitions for a 241..256 window) and a sequence's own window may fit one.

#include "include/batch_headers/common.cl"
#include "include/batch_headers/sub_group_block_read.cl"

#if SUBGROUP_SIZE == 8
// The xe_hpg (SG8, no 2D block IO) reader takes the place of the kernel below (SDPAOclDecodeGenerator on xe_hpg).
#include "sdpa_ocl_hpg_decode.cl"
#  if !defined(SDPA_OCL_HPG_DECODE_INL)
#    error "sdpa_ocl_decode.cl: sdpa_ocl_hpg_decode.cl was not inlined"
#  endif
#else

#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable
#pragma OPENCL EXTENSION cl_intel_subgroup_2d_block_io                : enable
#pragma OPENCL EXTENSION cl_intel_subgroups                          : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short                     : enable

#define DPAS_K 16  // intel_sub_group_f16_f16_matrix_mad_k16 fixes the depth at 16

#define KEYS_PER_SG (SEQ_LEN_PARTITION_SIZE / SG_PER_WG)
#define KEY_GROUPS  (KEYS_PER_SG / SUBGROUP_SIZE)
#define K_TILES     (K_HEAD_SIZE / DPAS_K)
#define V_TILES     (V_HEAD_SIZE / SUBGROUP_SIZE)

// Row pitch of a page's DATA region, in cache-dtype elements: head_size for f16 and i8. For u4 the host supplies it:
// exactly K_HEAD_SIZE/2 for K and Align(V_HEAD_SIZE/2, 16) for V.
#ifndef K_ROW_ELEMS
#    define K_ROW_ELEMS K_HEAD_SIZE
#endif
#ifndef V_ROW_ELEMS
#    define V_ROW_ELEMS V_HEAD_SIZE
#endif
#define K_ROW_BYTES (K_ROW_ELEMS * (int)sizeof(INPUT1_TYPE))
#define V_ROW_BYTES (V_ROW_ELEMS * (int)sizeof(INPUT2_TYPE))

// Offset from a page base to its comp region, in cache-dtype elements (bytes when compressed). BY_TOKEN: per-token f16
// scale at [token], zp at [PAGED_ATTENTION_BLOCK_SIZE + token]. BY_CHANNEL: one interleaved (scale, zp) f16 pair -- one
// DWORD -- per channel.
#define K_COMP_OFF (K_ROW_ELEMS * PAGED_ATTENTION_BLOCK_SIZE)
#define V_COMP_OFF (V_ROW_ELEMS * PAGED_ATTENTION_BLOCK_SIZE)

// u4 V uses the "split" packing: head dim d sits in byte d % V_ROW_ELEMS, low nibble below V_ROW_ELEMS and high above,
// so a read at byte column V_TILE_COL(cd) hands lane c head dim cd*16 + c (lane == head dim, as the DPAS N axis
// requires). V_READS is how many tiles' low nibbles a row holds.
#if IS_KV_U4
#    define V_READS       (V_ROW_ELEMS / SUBGROUP_SIZE)
#    define V_TILE_COL(t) (((t) >= V_READS ? (t) - V_READS : (t)) * SUBGROUP_SIZE)
#else
#    define V_READS       V_TILES
#    define V_TILE_COL(t) ((t) * SUBGROUP_SIZE)
#endif

// How many DPAS tiles one transposed K read covers: 8 dwords of the lane's key row are one tile for f16, two for i8 and
// four for u4. The per-lane fallback loads one tile unless the host sets K_LANE_TILES (compressed caches only).
#ifndef K_LANE_TILES
#    define K_LANE_TILES 1
#endif
#if IS_KV_U4 && USE_2D_BLOCK_IO_K
#    define K_TILES_PER_READ 4
#elif IS_KV_COMPRESSED && USE_2D_BLOCK_IO_K
#    define K_TILES_PER_READ 2
#elif IS_KV_COMPRESSED && K_LANE_TILES > 1
// Per-lane fallback of a compressed cache, K_LANE_TILES tiles per load: one dword vector per lane (a tile
// is 2 dwords of u4, 4 of i8) instead of one byte vector per tile.
#    define K_TILES_PER_READ K_LANE_TILES
#else
#    define K_TILES_PER_READ 1
#endif
#define K_READS (K_TILES / K_TILES_PER_READ)

// int8 -> f16 widen for the KQ B operand, shared by both K load paths:
//     as_half(0x6480 ^ b) == b + K_WIDEN_BIAS   exactly, for every signed byte b  (0x6480: 1152.0h)
// The bias is undone once per (key group, head) by the score correction, in FLOAT, which leaves zp exact (folding 1152
// into an f16 zp would round the writer's non-integer zp). u4 is the same idea one size down:
//     as_half(0x6400 | n) == 1024.0 + n   exactly, for every nibble n
// and K's adjacent nibble order (channels 2b, 2b+1 in byte b) is the (2i, 2i+1) pairing a VNNI dword wants.
#if IS_KV_FP8
// e4m3 cache (docs/sdpa_ocl.md, "FP8 KV cache"): native e4m3 -> f16 converts, no bias, no zero point. K has a per-token
// f32 dequant scale; V has the static scale 1 and is read through the block-read paths only (the host refuses the rest).
#    if V_COMP_IN_SLM || V_PAGE_1D || V_TWIN_PAIR || !USE_2D_BLOCK_IO_V || IS_KEY_BY_CHANNEL
#        error "sdpa_ocl_decode.cl: an e4m3 cache is BY_TOKEN and read by the block-read V path only"
#    endif
// 4 dwords of e4m3 bytes (b0..b3 of dword j) -> the f16 VNNI-2 operand: dword 2j = (b0, b1), 2j + 1 = (b2, b3). One strided
// convert per byte position; from OpenCL C, IGC splits the bytes and re-interleaves the halves with two extra moves each
// (docs/sdpa_ocl.md, "FP8 KV cache").
__attribute__((always_inline)) inline int8 FUNC(e4m3_widen16)(const uint4 q) {
    int8 o;
    __asm__ volatile("{\n"
                     ".decl SB v_type=G type=hf8 num_elts=256 alias=<%1,0>\n"
                     ".decl DH v_type=G type=hf num_elts=256 alias=<%0,0>\n"
                     "mov (M1_NM, 16) DH(0,0)<2> SB(0,0)<4;1,0>\n"
                     "mov (M1_NM, 16) DH(0,1)<2> SB(0,1)<4;1,0>\n"
                     "mov (M1_NM, 16) DH(1,0)<2> SB(0,2)<4;1,0>\n"
                     "mov (M1_NM, 16) DH(1,1)<2> SB(0,3)<4;1,0>\n"
                     "mov (M1_NM, 16) DH(2,0)<2> SB(1,0)<4;1,0>\n"
                     "mov (M1_NM, 16) DH(2,1)<2> SB(1,1)<4;1,0>\n"
                     "mov (M1_NM, 16) DH(3,0)<2> SB(1,2)<4;1,0>\n"
                     "mov (M1_NM, 16) DH(3,1)<2> SB(1,3)<4;1,0>\n"
                     "mov (M1_NM, 16) DH(4,0)<2> SB(2,0)<4;1,0>\n"
                     "mov (M1_NM, 16) DH(4,1)<2> SB(2,1)<4;1,0>\n"
                     "mov (M1_NM, 16) DH(5,0)<2> SB(2,2)<4;1,0>\n"
                     "mov (M1_NM, 16) DH(5,1)<2> SB(2,3)<4;1,0>\n"
                     "mov (M1_NM, 16) DH(6,0)<2> SB(3,0)<4;1,0>\n"
                     "mov (M1_NM, 16) DH(6,1)<2> SB(3,1)<4;1,0>\n"
                     "mov (M1_NM, 16) DH(7,0)<2> SB(3,2)<4;1,0>\n"
                     "mov (M1_NM, 16) DH(7,1)<2> SB(3,3)<4;1,0>\n"
                     "}\n"
                     : "=rw"(o)
                     : "rw"(q));
    return o;
}
#    define K_WIDEN_BIAS 0.0f
#    define K_WIDEN_DWORDS(dst, src, tiles)                                                          \
    unroll_for(uint u = 0; u < (tiles); ++u) {                                                       \
        uint4 w4_;                                                                                   \
        unroll_for(uint j = 0; j < DPAS_K / 4; ++j) {                                                \
            w4_[j] = (src);                                                                          \
        }                                                                                            \
        (dst) = FUNC_CALL(e4m3_widen16)(w4_);                                                        \
    }
#elif IS_KV_U4
#    define K_WIDEN_BIAS 1024.0f
#else
#    define K_WIDEN_BIAS 1152.0f
#endif
#if !IS_KV_FP8
#define K_WIDEN_DWORDS(dst, src, tiles)                                                              \
    unroll_for(uint u = 0; u < (tiles); ++u) {                                                       \
        unroll_for(uint j = 0; j < DPAS_K / 4; ++j) {                                                \
            const uint w_ = (src);                                                                   \
            (dst)[j * 2 + 0] = as_int((( w_        & 0x000000FFu) | ((w_ & 0x0000FF00u) << 8)) ^ 0x64806480u); \
            (dst)[j * 2 + 1] = as_int((((w_ >> 16) & 0x000000FFu) | ((w_ >> 8) & 0x00FF0000u)) ^ 0x64806480u); \
        }                                                                                            \
    }
#endif  // !IS_KV_FP8
// DPAS_K / 8 source dwords per tile (8 head dims each), 4 output dwords per source dword.
#define K_WIDEN_U4_DWORDS(dst, src, tiles)                                                           \
    unroll_for(uint u = 0; u < (tiles); ++u) {                                                       \
        unroll_for(uint j = 0; j < DPAS_K / 8; ++j) {                                                \
            const uint w_ = (src);                                                                   \
            unroll_for(uint b_ = 0; b_ < 4; ++b_) {                                                  \
                const uint p_ = w_ >> (8 * b_);                                                      \
                (dst)[j * 4 + b_] =                                                                  \
                    as_int(((p_ & 0x0000000Fu) | ((p_ & 0x000000F0u) << 12)) | 0x64006400u);         \
            }                                                                                        \
        }                                                                                            \
    }

// How many workgroups cover one kv group, and hence the dim-1 head axis the host dispatches.
#define HEAD_GROUPS (KV_HEADS_NUM * HEAD_ITERS)

// Work split for S*V: KQ splits the key axis over all SG_PER_WG subgroups, S*V gives SV_DIM_SGS subgroups the head-dim
// axis; the SV_KEY_SGS subgroups behind each tile split its keys, and only their partials are reduced.
#define SV_KEY_SGS        (SG_PER_WG / SV_DIM_SGS)
#define CHUNKS            (SEQ_LEN_PARTITION_SIZE / SUBGROUP_SIZE)
#define CHUNKS_PER_KEY_SG (CHUNKS / SV_KEY_SGS)
#if SV_KEY_SGS > 1
#    define SV_NEEDS_OUTPUT_REDUCTION 1
#endif
#if (KV_HEADS_GROUP_SIZE % Q_PER_WG) != 0
// The last workgroup of a kv group has fewer than Q_PER_WG real heads (e.g. kv group 7 with M 4, or kv
// group 3 with M 4, where the only workgroup has a surplus row).
#    define HAS_HEAD_LEFTOVERS 1
// Row m's q-head, clamped the same way the Q load clamps it: a leftover slot must not index past the
// last head, and nothing it computes is ever stored.
#    define SINK_HEAD(m) (head_base + ((m) < heads_this_wg ? (m) : 0))
#else
#    define SINK_HEAD(m) (head_base + (m))
#endif

// M-wide operand/accumulator types. MAKE_VECTOR_TYPE(T, 1) is the scalar T, so element access goes
// through QV() -- the same indirection paged_attention_opt.cl uses for QUERIES_PER_WI.
#define A_VEC_TYPE MAKE_VECTOR_TYPE(short, Q_PER_WG)
#define H_VEC_TYPE MAKE_VECTOR_TYPE(INPUT0_TYPE, Q_PER_WG)
#define S_VEC_TYPE MAKE_VECTOR_TYPE(SOFTMAX_ACCUMULATOR_TYPE, Q_PER_WG)

#define _QV_1(vec, idx) vec
#define _QV_2(vec, idx) vec[idx]
#define _QV_4(vec, idx) vec[idx]
#define _QV_8(vec, idx) vec[idx]
#define QV(vec, idx) CAT(_QV_, Q_PER_WG)(vec, idx)

// Register savers for a large M at a large head size. Both are pure data movement -- every product, fma and reduce
// stays in the same order, so the output is bit-identical with or without them:
//   Q_IN_SLM         the scaled query lives in local memory, one Q_PER_WG-wide vector per (tile, lane), and each A
//                    operand is read back where the DPAS needs it.
//   K_COMP_PER_READ  BY_CHANNEL only: the scale/zp pairs of one K read's tiles are loaded with that read, and the zp
//                    correction accumulates inside the KQ loop (same t order as the up-front pass).
#ifndef Q_IN_SLM
#    define Q_IN_SLM 0
#endif
#ifndef K_COMP_PER_READ
#    define K_COMP_PER_READ 0
#endif
// V_TWIN_PAIR (u4 V, block reads): a u4 V byte column holds head dims cd*16 + c (low nibble) and (cd + V_READS)*16 + c
// (high nibble), so one V read, comp load and probability scale feed both "twin" tiles' DPAS chains. Each tile still
// accumulates the same values in the same chunk order.
#ifndef V_TWIN_PAIR
#    define V_TWIN_PAIR 0
#endif
// V_COMP_IN_SLM (compressed V): the subgroup that scored a page loads that page's V (scale, zp) during KQ, folds the
// scale into the probabilities it writes to slm_p (the same f16 multiply S*V would do) and stages the zp next to them.
#ifndef V_COMP_IN_SLM
#    define V_COMP_IN_SLM 0
#endif
// V_PAGE_1D (a compressed V page whose row block2d does not take, "Compressed pages block2d does not take (2026-11-06)" in
// the docs): S*V splits the keys only (SV_DIM_SGS == 1) and each subgroup reads the data region of its pages with 1D
// subgroup block reads. intel_sub_group_block_read_uc16 lands component i of lane L on byte 16 * i + L of 256
// contiguous bytes, so with V_PAGE_COLS = V_ROW_BYTES / 16 column groups per row, read r of the page holds
//     16 * (16 * r + i) + L == t * V_ROW_BYTES + 16 * c + L   <=>   16 * r + i == t * V_PAGE_COLS + c
// i.e. (token t, column group c, lane L); t and c must stay compile-time (no runtime subscript into the uchar16).
#ifndef V_PAGE_1D
#    define V_PAGE_1D 0
#endif
#if V_PAGE_1D
#    define V_PAGE_COLS        (V_ROW_BYTES / SUBGROUP_SIZE)
#    define V_PAGE_RD_BYTES    (SUBGROUP_SIZE * 16)
#    define V_PAGE_R(t, c)     (((t) * V_PAGE_COLS + (c)) / 16)
#    define V_PAGE_I(t, c)     (((t) * V_PAGE_COLS + (c)) % 16)
// One dequant input from a page byte: the tile's nibble (u4, split packing: low below V_READS) or the
// signed byte (i8). The shift is subgroup-uniform; the value is exactly what the gather path widens.
#    if IS_KV_U4
#        define V_PAGE_VAL(b, sh) ((INPUT0_TYPE)(((uint)(b) >> (sh)) & 0x0Fu))
#    else
#        define V_PAGE_VAL(b, sh) ((INPUT0_TYPE)as_char((uchar)(b)))
#    endif
#endif

// 2D block prefetch of V, PREFETCH_DIST chunks ahead (V only); 0 disables it.
#define USE_PREFETCH_V (PREFETCH_DIST > 0)

#if IS_KV_FP8
// The 256 bytes of the VNNI-blocked column block the read below takes: a 4-row x 64-byte surface.
#    define PREFETCH_V_TILE(page_off, value_tile)                                                                 \
        intel_sub_group_2d_block_prefetch_32b_4r16x1c(                                                            \
            (__global void*)(value_cache + (page_off) + (V_TILE_COL(value_tile) / SUBGROUP_SIZE) * 256), 64, 4, 64, (int2)(0, 0))
#elif IS_KV_COMPRESSED
// Matches the 8-bit VNNI-transform read below. x is in elements (bytes here), and a multiple of SUBGROUP_SIZE satisfies
// the "multiple of four for 8-bit data" rule on coord.x. For u4, tiles cd and cd + V_READS prefetch the same line.
#    define PREFETCH_V_TILE(page_off, value_tile)                                                  \
        intel_sub_group_2d_block_prefetch_8b_32r16x1c((__global void*)(value_cache + (page_off)),   \
                                                      V_ROW_BYTES,                                 \
                                                      PAGED_ATTENTION_BLOCK_SIZE,                  \
                                                      V_ROW_BYTES,                                 \
                                                      (int2)(V_TILE_COL(value_tile), 0))
#else
#    define PREFETCH_V_TILE(page_off, value_tile)                                                  \
        intel_sub_group_2d_block_prefetch_16b_16r16x1c((__global void*)(value_cache + (page_off)), \
                                                       V_ROW_BYTES,                                \
                                                       PAGED_ATTENTION_BLOCK_SIZE,                 \
                                                       V_ROW_BYTES,                                \
                                                       (int2)(V_TILE_COL(value_tile), 0))
#endif

#if Q_PER_WG == 1
#    define AS_A(x) as_short(x)
#elif Q_PER_WG == 2
#    define AS_A(x) as_short2(x)
#elif Q_PER_WG == 4
#    define AS_A(x) as_short4(x)
#elif Q_PER_WG == 8
#    define AS_A(x) as_short8(x)
#endif

#if SUBGROUP_SIZE != 16
#    error "sdpa_ocl_decode.cl: the DPAS N dimension is the subgroup size, which must be 16"
#endif
#if Q_PER_WG != 1 && Q_PER_WG != 2 && Q_PER_WG != 4 && Q_PER_WG != 8
// M is the DPAS repeat count, which the ISA encodes only as 1/2/4/8.
#    error "sdpa_ocl_decode.cl: Q_PER_WG must be 1, 2, 4 or 8"
#endif
#if Q_PER_WG >= 2 * KV_HEADS_GROUP_SIZE
// Heads beyond the kv group belong to a different K/V page. M may round the group up to the next power of two (kv
// group 3 -> M 4); the surplus rows are leftovers, never stored.
#    error "sdpa_ocl_decode.cl: Q_PER_WG must be below twice KV_HEADS_GROUP_SIZE"
#endif
#if HEAD_ITERS != ((KV_HEADS_GROUP_SIZE + Q_PER_WG - 1) / Q_PER_WG)
// Host and kernel must agree, or the dim-1 decode below lands on the wrong head.
#    error "sdpa_ocl_decode.cl: HEAD_ITERS must be ceil_div(KV_HEADS_GROUP_SIZE, Q_PER_WG)"
#endif
#if (SG_PER_WG % SV_DIM_SGS) != 0
// Every head-dim subgroup must have the same number of key subgroups behind it.
#    error "sdpa_ocl_decode.cl: SV_DIM_SGS must divide SG_PER_WG"
#endif
#if (CHUNKS % SV_KEY_SGS) != 0
#    error "sdpa_ocl_decode.cl: SV_KEY_SGS must divide the partition's chunk count"
#endif
#if PAGED_ATTENTION_BLOCK_SIZE != SUBGROUP_SIZE
// A key group and an S*V chunk are each exactly one cache page (the page index is hoisted out of the d loop, and a
// 16-row block read covers exactly the group).
#    error "sdpa_ocl_decode.cl: PAGED_ATTENTION_BLOCK_SIZE must equal SUBGROUP_SIZE"
#endif
#if CHUNKS > SUBGROUP_SIZE
// The partition's page table is held one chunk per lane so it can be read in a single message.
#    error "sdpa_ocl_decode.cl: the partition must not span more chunks than a subgroup has lanes"
#endif
#if SEQ_LEN_PARTITION_SIZE % (SG_PER_WG * SUBGROUP_SIZE) != 0
#    error "sdpa_ocl_decode.cl: the partition must split evenly into whole key groups per subgroup"
#endif
#if K_HEAD_SIZE % DPAS_K != 0
#    error "sdpa_ocl_decode.cl: K_HEAD_SIZE must be a multiple of the DPAS depth"
#endif
#if IS_KEY_BY_CHANNEL && !IS_KV_COMPRESSED
// The quant mode only means anything for a quantized cache, and the branches below assume both.
#    error "sdpa_ocl_decode.cl: IS_KEY_BY_CHANNEL requires IS_KV_COMPRESSED"
#endif
#if IS_KEY_BY_CHANNEL && (ADJUSTED_K_HEAD_SIZE != K_HEAD_SIZE)
// BY_CHANNEL's comp region is sized by CHANNEL, so it grows the page's row COUNT (ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE),
// not its row pitch; the BY_TOKEN +4 here would shift every page by 4 * PAGED_ATTENTION_BLOCK_SIZE bytes.
#    error "sdpa_ocl_decode.cl: BY_CHANNEL must leave ADJUSTED_K_HEAD_SIZE == K_HEAD_SIZE"
#endif
#if (K_TILES % K_TILES_PER_READ) != 0
// The head dim must divide into whole reads (the host's block2d pitch gate and its K_LANE_TILES choice imply it); a
// host/kernel drift would silently drop the last tiles.
#    error "sdpa_ocl_decode.cl: K_TILES must be a multiple of K_TILES_PER_READ"
#endif
#if IS_KV_U4 && !IS_KV_COMPRESSED
#    error "sdpa_ocl_decode.cl: IS_KV_U4 requires IS_KV_COMPRESSED"
#endif
#if IS_KV_U4 && !IS_KEY_BY_CHANNEL
// A u4 PA cache is BY_CHANNEL for K and BY_TOKEN for V (execution_config.cpp rejects 4-bit BY_TOKEN keys).
#    error "sdpa_ocl_decode.cl: a u4 key cache must be BY_CHANNEL"
#endif
#if IS_KV_U4 && ((K_HEAD_SIZE % 2) != 0 || (V_ROW_ELEMS % SUBGROUP_SIZE) != 0)
// K_ROW_ELEMS is K_HEAD_SIZE/2 exactly, and V_TILE_COL assumes whole byte-column groups.
#    error "sdpa_ocl_decode.cl: u4 needs an even K_HEAD_SIZE and V_ROW_ELEMS a multiple of SUBGROUP_SIZE"
#endif
#if V_HEAD_SIZE % SUBGROUP_SIZE != 0
#    error "sdpa_ocl_decode.cl: V_HEAD_SIZE must be a multiple of the DPAS N dimension"
#endif
#if SG_PER_WG > SUBGROUP_SIZE
// The cross-subgroup combine reduces one value per subgroup across the lanes of one subgroup.
#    error "sdpa_ocl_decode.cl: SG_PER_WG must not exceed SUBGROUP_SIZE"
#endif
#if K_COMP_PER_READ && !IS_KEY_BY_CHANNEL
#    error "sdpa_ocl_decode.cl: K_COMP_PER_READ streams the BY_CHANNEL comp region only"
#endif
#if V_TWIN_PAIR && defined(SV_NEEDS_OUTPUT_REDUCTION)
#    error "sdpa_ocl_decode.cl: V_TWIN_PAIR implies one key slot per tile"
#endif
#if V_TWIN_PAIR && !(IS_KV_U4 && USE_2D_BLOCK_IO_V && V_TILES == 2 * V_READS && (V_READS % SV_DIM_SGS) == 0)
// Every tile needs its twin (no padding tile without one), and both must belong to the same subgroup --
// which also means V_TILES >= 2 * SG_PER_WG, so no subgroup splits keys and nothing is reduced.
#    error "sdpa_ocl_decode.cl: V_TWIN_PAIR needs u4 V block reads, V_TILES == 2 * V_READS and SV_DIM_SGS dividing V_READS"
#endif
#if V_COMP_IN_SLM && !IS_KV_COMPRESSED
#    error "sdpa_ocl_decode.cl: V_COMP_IN_SLM needs a compressed V cache"
#endif
#if V_PAGE_1D && (!IS_KV_COMPRESSED || USE_2D_BLOCK_IO_V || (V_ROW_ELEMS % SUBGROUP_SIZE) != 0)
// The dequant above is the compressed one (a one-byte cache, so V_ROW_ELEMS is the row in bytes).
#    error "sdpa_ocl_decode.cl: V_PAGE_1D reads compressed V pages without V block reads, rows a multiple of 16 bytes"
#endif
#if V_PAGE_1D && SV_DIM_SGS != 1
// Every subgroup owns every tile, which is what keeps (t, c) compile-time.
#    error "sdpa_ocl_decode.cl: V_PAGE_1D needs SV_DIM_SGS == 1"
#endif
#if Q_IN_SLM && IS_KEY_BY_CHANNEL && !K_COMP_PER_READ
// The up-front BY_CHANNEL correction pass reads Q per head; with Q in local memory it is folded into
// the KQ loop instead.
#    error "sdpa_ocl_decode.cl: Q_IN_SLM with a BY_CHANNEL K needs K_COMP_PER_READ"
#endif

// Stores one normalised output element (head, value) of this partition: into tmp_out for the finalization when the
// sequence's window spans several partitions, straight into output otherwise. always_inline: see SDPA_OCL_INLINE in
// sdpa_ocl_config.cl.
__attribute__((always_inline)) inline void FUNC(store_out)(__global OUTPUT_TYPE* output, __global OUTPUT_TYPE* tmp_out,
                                                           const uint effective_seq_len, const uint total_partitions_num,
                                                           const uint seq_idx, const uint head,
                                                           const uint partition_idx, const uint value,
                                                           const SOFTMAX_ACCUMULATOR_TYPE o) {
    if (effective_seq_len > SEQ_LEN_PARTITION_SIZE && total_partitions_num > 1) {
        const size_t tmp_out_offset = (size_t)seq_idx * HEADS_NUM * V_HEAD_SIZE * total_partitions_num +
                                      (size_t)head * V_HEAD_SIZE * total_partitions_num +
                                      (size_t)partition_idx * V_HEAD_SIZE + value;
        tmp_out[tmp_out_offset] = TO_OUTPUT_TYPE(o);
    } else {
        const size_t output_offset =
            (size_t)seq_idx * HEADS_NUM * V_HEAD_SIZE + (size_t)head * V_HEAD_SIZE + value;
        output[output_offset] = TO_OUTPUT_TYPE(o);
    }
}

__attribute__((intel_reqd_sub_group_size(SUBGROUP_SIZE)))
__attribute__((reqd_work_group_size(SUBGROUP_SIZE, SG_PER_WG, 1)))
KERNEL(sdpa_ocl_decode)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* query,
    const __global INPUT1_TYPE* key_cache,
    const __global INPUT2_TYPE* value_cache,
#if PA_DEVICE_META
    const __global int* meta,
#else
    const __global INPUT3_TYPE* past_lens,
    const __global INPUT4_TYPE* block_indices,
    const __global INPUT5_TYPE* block_indices_begins,
#endif
#if HAS_SCALE_INPUT
    const __global SCALE_INPUT_TYPE* scale,
#endif
#ifdef HAS_SINK_INPUT
    const __global SINK_DATA_T* sink_ptr,
#endif
    __global OUTPUT_TYPE* output,
    __global SOFTMAX_ACCUMULATOR_TYPE* exp_sums,
    __global SOFTMAX_ACCUMULATOR_TYPE* max_logits,
    __global OUTPUT_TYPE* tmp_out) {
#if PA_DEVICE_META
    // Device copy of the subsequence metadata (paged_attention_opt.cpp, fp8_meta_ints()): the inputs it comes from may sit in
    // host memory.
    const __global int* past_lens = meta + meta[1];
    const __global int* block_indices_begins = meta + meta[2];
    const __global int* block_indices = meta + meta[3];
#endif
    // Inputs / outputs (same shapes pa_sdpa_opt documents):
    //   query:       [sequences_num, HEADS_NUM * K_HEAD_SIZE]  (+ optional feature padding)
    //   key_cache:   [num_blocks, KV_HEADS_NUM, PAGED_ATTENTION_BLOCK_SIZE, K_HEAD_SIZE]
    //   value_cache: [num_blocks, KV_HEADS_NUM, PAGED_ATTENTION_BLOCK_SIZE, V_HEAD_SIZE]
    //   output:      [sequences_num, HEADS_NUM * V_HEAD_SIZE]
    //   exp_sums / max_logits: [sequences_num, HEADS_NUM, total_partitions_num]
    //   tmp_out:     [sequences_num, HEADS_NUM, total_partitions_num, V_HEAD_SIZE]
    const uint lane = get_sub_group_local_id();
    const uint sgid = get_sub_group_id();

    // Dim 1 carries (sequence, head group): dim 0 is the lanes and dim 2 must be the partition, so
    // that get_num_groups(2) is stage 1's total_partitions_num. A head group is Q_PER_WG
    // consecutive q-heads of one kv head.
    const uint head_group_idx = get_group_id(1) % HEAD_GROUPS;
    const uint seq_idx = get_group_id(1) / HEAD_GROUPS;
    const uint partition_idx = get_group_id(2);
    const uint total_partitions_num = get_num_groups(2);

    const uint seq_len = past_lens[seq_idx] + 1;
    const uint total_blocks_num = CEIL_DIV(seq_len, PAGED_ATTENTION_BLOCK_SIZE);

    // ---- Sliding-window block skip: the host drops the fully-masked prefix before counting partitions
    // (paged_attention_opt.cpp, effective_context_len). Must match pa_sdpa_opt's swa_start_block / swa_start_token /
    // effective_blocks_num / effective_seq_len exactly; a mismatch is silent. swa_start_block rounds down, so the
    // per-key mask is still needed.
#if SLIDING_WINDOW_SIZE != 0
    const uint swa_start_block =
        (seq_len > SLIDING_WINDOW_SIZE) ? ((seq_len - SLIDING_WINDOW_SIZE) / PAGED_ATTENTION_BLOCK_SIZE) : 0;
    const uint effective_blocks_num = total_blocks_num - swa_start_block;
#else
    const uint swa_start_block = 0;
    const uint effective_blocks_num = total_blocks_num;
#endif
    const uint swa_start_token = swa_start_block * PAGED_ATTENTION_BLOCK_SIZE;
    // Picks tmp_out vs output and whether exp_sums / max_logits are written: the finalization partitions this length,
    // not seq_len.
    const uint effective_seq_len = seq_len - swa_start_token;

    // Workgroup-uniform, so the whole workgroup leaves together and the barrier below is safe.
    if (partition_idx * SEQ_LEN_PARTITION_SIZE >= effective_blocks_num * PAGED_ATTENTION_BLOCK_SIZE) {
        return;
    }

    const uint kv_head_idx = head_group_idx / HEAD_ITERS;
    const uint head_iter = head_group_idx % HEAD_ITERS;
    const uint head_base = kv_head_idx * KV_HEADS_GROUP_SIZE + head_iter * Q_PER_WG;
#ifdef HAS_HEAD_LEFTOVERS
    // head_iter * Q_PER_WG < KV_HEADS_GROUP_SIZE by construction, so this cannot underflow.
    const uint heads_this_wg = min((uint)(KV_HEADS_GROUP_SIZE - head_iter * Q_PER_WG), (uint)Q_PER_WG);
#endif

    const uint base_block_index = block_indices_begins[seq_idx];

    // ---- Q: Q_PER_WG heads x K_HEAD_SIZE values in registers, lane == head dim, with the scale folded in (as
    // pa_sdpa_opt does).
#if Q_IN_SLM
    // Q_IN_SLM: the same values, one Q_PER_WG-wide vector per (tile, lane) (the A operand's layout); the subgroups share
    // the fill tile by tile.
    __local H_VEC_TYPE slm_q[K_TILES * SUBGROUP_SIZE];
#else
    INPUT0_TYPE q_reg[Q_PER_WG][K_TILES];
#endif
    {
        const uint q_row = INPUT0_OFFSET +
                           seq_idx * (K_HEAD_SIZE * HEADS_NUM + INPUT0_PAD_BEFORE_FEATURE_NUM + INPUT0_PAD_AFTER_FEATURE_NUM);
#ifdef SCALE_VAL
        const INPUT0_TYPE scale_val = TO_INPUT0_TYPE(SCALE_VAL);
#else
        const INPUT0_TYPE scale_val = TO_INPUT0_TYPE(*scale);
#endif
#if Q_IN_SLM
        for (uint t = sgid; t < K_TILES; t += SG_PER_WG) {
            H_VEC_TYPE qv;
            unroll_for(uint m = 0; m < Q_PER_WG; ++m) {
#    ifdef HAS_HEAD_LEFTOVERS
                const uint head = head_base + (m < heads_this_wg ? m : 0);
#    else
                const uint head = head_base + m;
#    endif
                QV(qv, m) = BLOCK_READN(INPUT0_TYPE, 1, query, q_row + head * K_HEAD_SIZE + t * SUBGROUP_SIZE) * scale_val;
            }
            slm_q[t * SUBGROUP_SIZE + lane] = qv;
        }
#else
        unroll_for(uint m = 0; m < Q_PER_WG; ++m) {
#    ifdef HAS_HEAD_LEFTOVERS
            // A leftover slot would read the next kv group's query, or past the tensor at the last kv head: re-read
            // head_base instead (its result is never stored).
            const uint head = head_base + (m < heads_this_wg ? m : 0);
#    else
            const uint head = head_base + m;
#    endif
            const uint q_base = q_row + head * K_HEAD_SIZE;
            unroll_for(uint t = 0; t < K_TILES; ++t) {
                q_reg[m][t] = BLOCK_READN(INPUT0_TYPE, 1, query, q_base + t * SUBGROUP_SIZE) * scale_val;
            }
        }
#endif
    }
#if Q_IN_SLM
    barrier(CLK_LOCAL_MEM_FENCE);
#endif

#if IS_KV_COMPRESSED && !IS_KEY_BY_CHANNEL && !IS_KV_FP8
    // sum_d Q[d], in float: the BY_TOKEN K zero point's whole contribution to a score is zp[key] * sum_d Q[d] (identity
    // at the top). BY_CHANNEL's correction (k_corr below) subsumes it.
    SOFTMAX_ACCUMULATOR_TYPE q_sum[Q_PER_WG];
#    if Q_IN_SLM
    {
        S_VEC_TYPE acc = (S_VEC_TYPE)(SOFTMAX_ACCUMULATOR_VAL_ZERO);
        unroll_for(uint t = 0; t < K_TILES; ++t) {
            const H_VEC_TYPE qv = slm_q[t * SUBGROUP_SIZE + lane];
            unroll_for(uint m = 0; m < Q_PER_WG; ++m) {
                QV(acc, m) += TO_SOFTMAX_ACCUMULATOR_TYPE(QV(qv, m));
            }
        }
        unroll_for(uint m = 0; m < Q_PER_WG; ++m) {
            q_sum[m] = sub_group_reduce_add(QV(acc, m));
        }
    }
#    else
    unroll_for(uint m = 0; m < Q_PER_WG; ++m) {
        SOFTMAX_ACCUMULATOR_TYPE acc = SOFTMAX_ACCUMULATOR_VAL_ZERO;
        unroll_for(uint t = 0; t < K_TILES; ++t) {
            acc += TO_SOFTMAX_ACCUMULATOR_TYPE(q_reg[m][t]);
        }
        q_sum[m] = sub_group_reduce_add(acc);
    }
#    endif
#endif

    // ---- This subgroup's slice of the partition: KEY_GROUPS whole cache pages, in absolute token indices (from the
    // window's first block).
    const uint sg_key0 = swa_start_token + partition_idx * SEQ_LEN_PARTITION_SIZE + sgid * KEYS_PER_SG;

    // The partition's page table, one chunk (= page) per lane, read once and sub_group_broadcast where needed. A chunk
    // past the last block reads page 0 (always allocated) and its scores are masked below. Block index within the
    // SEQUENCE, so the window's skipped prefix is added back.
    const uint my_block = swa_start_block + partition_idx * CHUNKS + lane;
    const uint my_page =
        (lane < CHUNKS && my_block < total_blocks_num) ? (uint)block_indices[base_block_index + my_block] : 0u;

    // The page stride is ADJUSTED_K_HEAD_SIZE * ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE: the comp region widens the row for
    // BY_TOKEN and adds rows for BY_CHANNEL. The data row pitch is K_ROW_ELEMS in every case.
    size_t k_page_off[KEY_GROUPS];
    bool group_in_range[KEY_GROUPS];
    unroll_for(uint g = 0; g < KEY_GROUPS; ++g) {
        const uint chunk = sgid * KEY_GROUPS + g;  // == (sg_key0 + g*SUBGROUP_SIZE)/BLOCK_SIZE - partition*CHUNKS
        group_in_range[g] = (swa_start_block + partition_idx * CHUNKS + chunk) < total_blocks_num;
        const size_t page = (size_t)sub_group_broadcast(my_page, chunk);
        k_page_off[g] =
            (page * KV_HEADS_NUM + kv_head_idx) * ADJUSTED_K_HEAD_SIZE * ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE;
    }

#if V_COMP_IN_SLM
    // V scale and zp of this subgroup's own pages, lane == token, with the plain S*V loop's validity guard (a key at/past
    // seq_len reads 0 for both; see there). Consumed when slm_p is written.
    INPUT0_TYPE v_sc_g[KEY_GROUPS];
    INPUT0_TYPE v_zp_g[KEY_GROUPS];
    unroll_for(uint g = 0; g < KEY_GROUPS; ++g) {
        const size_t page = (size_t)sub_group_broadcast(my_page, sgid * KEY_GROUPS + g);
        const __global INPUT0_TYPE* v_comp = (const __global INPUT0_TYPE*)(value_cache +
            (page * KV_HEADS_NUM + kv_head_idx) * ADJUSTED_V_HEAD_SIZE * PAGED_ATTENTION_BLOCK_SIZE + V_COMP_OFF);
        const bool v_valid = sg_key0 + g * SUBGROUP_SIZE + lane < seq_len;
        v_sc_g[g] = v_valid ? v_comp[lane] : (INPUT0_TYPE)0;
        v_zp_g[g] = v_valid ? v_comp[PAGED_ATTENTION_BLOCK_SIZE + lane] : (INPUT0_TYPE)0;
    }
#endif

#if IS_KV_COMPRESSED
    // No validity guard here, unlike the V side: the comp bytes of a token at/past seq_len were never written and can
    // decode to NaN, but the mask below OVERWRITES s[g] with SOFTMAX_ACCUMULATOR_VAL_MIN on exactly those lanes. V needs
    // the guard because there the masking is a multiply by 0, and 0 * NaN is NaN.
    // The writer stores 1/scale, so what comes back is already the multiplier.
#    if IS_KEY_BY_CHANNEL && K_COMP_PER_READ
    // Per-CHANNEL scale and zero point, loaded per K read inside the KQ loop; only the zero-point correction's
    // accumulators live across it.
    S_VEC_TYPE k_corr_acc[KEY_GROUPS];
    unroll_for(uint g = 0; g < KEY_GROUPS; ++g) {
        k_corr_acc[g] = (S_VEC_TYPE)(SOFTMAX_ACCUMULATOR_VAL_ZERO);
    }
#    elif IS_KEY_BY_CHANNEL
    // Per-CHANNEL scale and zero point. A channel's pair is one DWORD, so a uint block read hands lane L the pair for
    // channel (t * SUBGROUP_SIZE + L) -- q_reg's lane == head dim layout, so both fold into the A operand.
    INPUT0_TYPE k_sc[KEY_GROUPS][K_TILES];
    INPUT0_TYPE k_zp[KEY_GROUPS][K_TILES];
    unroll_for(uint g = 0; g < KEY_GROUPS; ++g) {
        const __global uint* comp = (const __global uint*)(key_cache + k_page_off[g] + K_COMP_OFF);
        unroll_for(uint t = 0; t < K_TILES; ++t) {
            // The comp region is f16 by cache format, independent of INPUT0_TYPE (f16 wherever the gate admits).
            const half2 pair = as_half2(BLOCK_READN(uint, 1, comp, t * SUBGROUP_SIZE));
            k_sc[g][t] = pair.s0;
            k_zp[g][t] = pair.s1;
        }
    }

    // The entire zero-point contribution to a score, folded to ONE scalar per (page, head):
    //     k_corr[g][m] = sum_d (Q[d] * sc_g[d]) * (zp_g[d] + K_WIDEN_BIAS)
    // (key-independent: within a page zp depends only on the channel). The first factor must be the f16-ROUNDED product
    // the DPAS sees: the widen bias cancels exactly only against that same half (a float product leaves a residue).
    SOFTMAX_ACCUMULATOR_TYPE k_corr[KEY_GROUPS][Q_PER_WG];
    unroll_for(uint g = 0; g < KEY_GROUPS; ++g) {
        unroll_for(uint m = 0; m < Q_PER_WG; ++m) {
            SOFTMAX_ACCUMULATOR_TYPE acc = SOFTMAX_ACCUMULATOR_VAL_ZERO;
            unroll_for(uint t = 0; t < K_TILES; ++t) {
                const INPUT0_TYPE qs = q_reg[m][t] * k_sc[g][t];
                acc = fma(TO_SOFTMAX_ACCUMULATOR_TYPE(qs),
                          TO_SOFTMAX_ACCUMULATOR_TYPE(k_zp[g][t]) + K_WIDEN_BIAS,
                          acc);
            }
            k_corr[g][m] = sub_group_reduce_add(acc);
        }
    }
#    elif IS_KV_FP8
    // Per-key f32 dequant scale (lane == the key's token within its page); no zero point.
    float k_scf[KEY_GROUPS];
    unroll_for(uint g = 0; g < KEY_GROUPS; ++g) {
        k_scf[g] = ((const __global float*)(key_cache + k_page_off[g] + K_COMP_OFF))[lane];
    }
#    else
    // Per-key scale and zero point, one 16-lane f16 load each per page; lane == the key's token within its page (a key
    // group IS a page), the per-lane scalars the correction after the KQ loop wants.
    INPUT0_TYPE k_sc[KEY_GROUPS];
    INPUT0_TYPE k_zp[KEY_GROUPS];
    unroll_for(uint g = 0; g < KEY_GROUPS; ++g) {
        const __global INPUT0_TYPE* comp = (const __global INPUT0_TYPE*)(key_cache + k_page_off[g] + K_COMP_OFF);
        k_sc[g] = comp[lane];
        k_zp[g] = comp[PAGED_ATTENTION_BLOCK_SIZE + lane];
    }
#    endif
#endif

    // ---- KQ: the g loop is innermost, so KEY_GROUPS independent DPAS chains interleave. One DPAS per (tile, g); M rides
    // in the repeat count, and the K tile `kb` is the shared B operand for all Q_PER_WG heads.
    S_VEC_TYPE s[KEY_GROUPS];
    unroll_for(uint g = 0; g < KEY_GROUPS; ++g) {
        s[g] = (S_VEC_TYPE)(SOFTMAX_ACCUMULATOR_VAL_ZERO);
    }

    unroll_for(uint r = 0; r < K_READS; ++r) {
        // One A operand per tile the read covers.
        A_VEC_TYPE a[K_TILES_PER_READ];
#if !IS_KEY_BY_CHANNEL
        // Page-independent, so built outside the g loop (BY_CHANNEL rebuilds it per page inside the loop).
        unroll_for(uint u = 0; u < K_TILES_PER_READ; ++u) {
#    if Q_IN_SLM
            const H_VEC_TYPE qv = slm_q[(r * K_TILES_PER_READ + u) * SUBGROUP_SIZE + lane];
#    else
            H_VEC_TYPE qv;
            unroll_for(uint m = 0; m < Q_PER_WG; ++m) {
                QV(qv, m) = q_reg[m][r * K_TILES_PER_READ + u];
            }
#    endif
            a[u] = AS_A(qv);
        }
#endif
        unroll_for(uint g = 0; g < KEY_GROUPS; ++g) {
            int8 kb[K_TILES_PER_READ];
#if USE_2D_BLOCK_IO_K
            // Surface = the page: [PAGED_ATTENTION_BLOCK_SIZE keys, K_ROW_ELEMS] row-major, so the pitch is the ROW (NOT
            // the whole-cache stride) in BYTES. x is in dwords, 8 per read for every precision; only the unpack branches.
            uint8 kt;
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void*)(key_cache + k_page_off[g]),
                                                               K_ROW_BYTES,
                                                               PAGED_ATTENTION_BLOCK_SIZE,
                                                               K_ROW_BYTES,
                                                               (int2)(r * 8, 0),
                                                               (private uint*)&kt);
    #if IS_KV_U4
            // 32 bytes in ADDRESS order == channels (r*64 .. r*64+63) ascending (byte i holds channels 2i and 2i+1), so
            // tile u owns source dwords 2u and 2u+1.
            K_WIDEN_U4_DWORDS(kb[u], kt[u * (DPAS_K / 8) + j], K_TILES_PER_READ);
    #elif IS_KV_COMPRESSED
            // 32 signed bytes in ADDRESS order: byte i is head dim (r*32 + i), widened to halves in ascending depth.
            K_WIDEN_DWORDS(kb[u], kt[u * (DPAS_K / 4) + j], K_TILES_PER_READ);
    #else
            kb[0] = as_int8(kt);
    #endif
#else
            // Same operand, one per-lane load of key `lane`'s row; always inside the page (lane < block size).
    #if IS_KV_COMPRESSED && K_TILES_PER_READ > 1
            // K_LANE_TILES: the read's tiles in one dword vector per lane. The page, the row (K_ROW_ELEMS
            // bytes, a multiple of 8) and the read offset are all dword multiples.
            const __global uint* k_row = (const __global uint*)(key_cache + k_page_off[g] + lane * K_ROW_ELEMS +
                                                                r * K_TILES_PER_READ * (IS_KV_U4 ? DPAS_K / 2 : DPAS_K));
        #if IS_KV_U4 && K_TILES_PER_READ == 2
            const uint4 kw = vload4(0, k_row);
        #elif (IS_KV_U4 && K_TILES_PER_READ == 4) || (!IS_KV_U4 && K_TILES_PER_READ == 2)
            const uint8 kw = vload8(0, k_row);
        #elif !IS_KV_U4 && K_TILES_PER_READ == 4
            const uint16 kw = vload16(0, k_row);
        #else
        #    error "sdpa_ocl_decode.cl: K_LANE_TILES must be 2 or 4"
        #endif
        #if IS_KV_U4
            K_WIDEN_U4_DWORDS(kb[u], kw[u * (DPAS_K / 8) + j], K_TILES_PER_READ);
        #else
            K_WIDEN_DWORDS(kb[u], kw[u * (DPAS_K / 4) + j], K_TILES_PER_READ);
        #endif
    #elif IS_KV_U4
            // DPAS_K nibbles == DPAS_K/2 bytes == 2 dwords for one tile (K_TILES_PER_READ is 1 here).
            const uint2 kw = as_uint2(vload8(0, key_cache + k_page_off[g] + lane * K_ROW_ELEMS + r * (DPAS_K / 2)));
            K_WIDEN_U4_DWORDS(kb[u], kw[j], 1);
    #elif IS_KV_COMPRESSED
            // DPAS_K bytes == 4 dwords, so the same dword widen applies; only the source differs.
            const uint4 kw = as_uint4(vload16(0, key_cache + k_page_off[g] + lane * K_ROW_ELEMS + r * DPAS_K));
            K_WIDEN_DWORDS(kb[u], kw[j], 1);
    #else
            const ushort16 kv = vload16(0, (const __global ushort*)(key_cache + k_page_off[g] + lane * K_ROW_ELEMS + r * DPAS_K));
            kb[0] = as_int8(as_short16(kv));
    #endif
#endif
#if IS_KEY_BY_CHANNEL
            // BY_CHANNEL folds this page's per-channel K scale into Q, so the A operand belongs to THIS page and is built
            // inside the g loop.
#    if K_COMP_PER_READ
            // This read's K_TILES_PER_READ (scale, zp) pairs in one message: element u is the pair of channel
            // t * SUBGROUP_SIZE + L. The zero-point correction accumulates in the up-front path's t order, from the same
            // f16-rounded product the A operand gets, so k_corr comes out bit-identical.
            uint kc[K_TILES_PER_READ];
            {
                const __global uint* comp = (const __global uint*)(key_cache + k_page_off[g] + K_COMP_OFF);
#        if K_TILES_PER_READ == 1
                kc[0] = BLOCK_READN(uint, 1, comp, r * SUBGROUP_SIZE);
#        else
                const MAKE_VECTOR_TYPE(uint, K_TILES_PER_READ) kcv =
                    BLOCK_READN(uint, K_TILES_PER_READ, comp, r * K_TILES_PER_READ * SUBGROUP_SIZE);
                unroll_for(uint u = 0; u < K_TILES_PER_READ; ++u) {
                    kc[u] = kcv[u];
                }
#        endif
            }
#    endif
            unroll_for(uint u = 0; u < K_TILES_PER_READ; ++u) {
                const uint t = r * K_TILES_PER_READ + u;
#    if K_COMP_PER_READ
                const half2 pair = as_half2(kc[u]);
                const INPUT0_TYPE sc_t = pair.s0;
                const SOFTMAX_ACCUMULATOR_TYPE zp_t = TO_SOFTMAX_ACCUMULATOR_TYPE(pair.s1) + K_WIDEN_BIAS;
#    else
                const INPUT0_TYPE sc_t = k_sc[g][t];
#    endif
#    if Q_IN_SLM
                const H_VEC_TYPE qv = slm_q[t * SUBGROUP_SIZE + lane] * sc_t;
#    else
                H_VEC_TYPE qv;
                unroll_for(uint m = 0; m < Q_PER_WG; ++m) {
                    QV(qv, m) = q_reg[m][t] * sc_t;
                }
#    endif
#    if K_COMP_PER_READ
                unroll_for(uint m = 0; m < Q_PER_WG; ++m) {
                    QV(k_corr_acc[g], m) = fma(TO_SOFTMAX_ACCUMULATOR_TYPE(QV(qv, m)), zp_t, QV(k_corr_acc[g], m));
                }
#    endif
                a[u] = AS_A(qv);
            }
#endif
            unroll_for(uint u = 0; u < K_TILES_PER_READ; ++u) {
                s[g] = intel_sub_group_f16_f16_matrix_mad_k16(a[u], kb[u], s[g]);
            }
        }
    }

#if IS_KV_COMPRESSED && IS_KEY_BY_CHANNEL
    // The scale already rode into the A operand; what is left is the zero point with the widen bias, key-independent
    // within a page.
    unroll_for(uint g = 0; g < KEY_GROUPS; ++g) {
        unroll_for(uint m = 0; m < Q_PER_WG; ++m) {
#    if K_COMP_PER_READ
            QV(s[g], m) -= sub_group_reduce_add(QV(k_corr_acc[g], m));
#    else
            QV(s[g], m) -= k_corr[g][m];
#    endif
        }
    }
#elif IS_KV_FP8
    // The per-key scale factors out of the dot product (lane == key).
    unroll_for(uint g = 0; g < KEY_GROUPS; ++g) {
        unroll_for(uint m = 0; m < Q_PER_WG; ++m) {
            QV(s[g], m) = k_scf[g] * QV(s[g], m);
        }
    }
#elif IS_KV_COMPRESSED
    // Undo the quantization on the SCORE: sc[key] and zp[key] * sum_d Q[d] factor out of the dot product, both per-lane
    // (lane == key).
    unroll_for(uint g = 0; g < KEY_GROUPS; ++g) {
        const SOFTMAX_ACCUMULATOR_TYPE sc = TO_SOFTMAX_ACCUMULATOR_TYPE(k_sc[g]);
        // K_WIDEN_BIAS rides along in zp: the B operand held (q_int + bias). In float, so zp is not rounded.
        const SOFTMAX_ACCUMULATOR_TYPE zp = TO_SOFTMAX_ACCUMULATOR_TYPE(k_zp[g]) + K_WIDEN_BIAS;
        unroll_for(uint m = 0; m < Q_PER_WG; ++m) {
            QV(s[g], m) = sc * (QV(s[g], m) - zp * q_sum[m]);
        }
    }
#endif

    // ---- Mask. SOFTMAX_ACCUMULATOR_VAL_MIN rather than -INFINITY, as in pa_sdpa_opt: a partition can be masked out
    // entirely, and MIN - MIN == 0 keeps exp() finite there while exp(MIN - finite) still underflows to 0 elsewhere.
    // Stage 1 then zeroes such a partition through exp(max_logit - global_max). Same mask for all Q_PER_WG rows.
    unroll_for(uint g = 0; g < KEY_GROUPS; ++g) {
        const uint token_idx = sg_key0 + g * SUBGROUP_SIZE + lane;
        bool masked = !group_in_range[g] || token_idx >= seq_len;
#if SLIDING_WINDOW_SIZE != 0
        masked = masked || (seq_len > SLIDING_WINDOW_SIZE && token_idx < (seq_len - SLIDING_WINDOW_SIZE));
#endif
        if (masked) {
            s[g] = (S_VEC_TYPE)(SOFTMAX_ACCUMULATOR_VAL_MIN);
        }
    }

    // ---- Softmax over this subgroup's keys (lane == key, so plain subgroup reduces). Every reduction is per head: the M
    // rows are independent softmaxes over the same key set.
    S_VEC_TYPE m_sg = (S_VEC_TYPE)(SOFTMAX_ACCUMULATOR_VAL_MIN);
    unroll_for(uint g = 0; g < KEY_GROUPS; ++g) {
        unroll_for(uint m = 0; m < Q_PER_WG; ++m) {
            QV(m_sg, m) = SOFTMAX_ACCUMULATOR_MAX_FUNC(QV(m_sg, m), QV(s[g], m));
        }
    }
    unroll_for(uint m = 0; m < Q_PER_WG; ++m) {
        QV(m_sg, m) = sub_group_reduce_max(QV(m_sg, m));
    }

    // S*V reads keys this subgroup did not score, so the probabilities go through SLM, indexed by key with the heads as
    // the vector element (lane L reads slm_p[chunk*16 + L]); the vector type also gives the alignment.
    __local SOFTMAX_ACCUMULATOR_TYPE slm_max[SG_PER_WG * Q_PER_WG];
    __local SOFTMAX_ACCUMULATOR_TYPE slm_sum[SG_PER_WG * Q_PER_WG];
    __local H_VEC_TYPE slm_p[SEQ_LEN_PARTITION_SIZE];
#if V_COMP_IN_SLM
    __local INPUT0_TYPE slm_vzp[SEQ_LEN_PARTITION_SIZE];
#endif

    // Exchange the max FIRST, so every subgroup normalises against the same one and S*V needs no rescale.
    if (lane == 0) {
        unroll_for(uint m = 0; m < Q_PER_WG; ++m) {
            slm_max[sgid * Q_PER_WG + m] = QV(m_sg, m);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    S_VEC_TYPE m_wg;
    unroll_for(uint m = 0; m < Q_PER_WG; ++m) {
        SOFTMAX_ACCUMULATOR_TYPE my_max = SOFTMAX_ACCUMULATOR_VAL_MIN;
        if (lane < SG_PER_WG) {
            my_max = slm_max[lane * Q_PER_WG + m];
        }
        QV(m_wg, m) = sub_group_reduce_max(my_max);
#ifdef HAS_SINK_INPUT
        // Attention sink: an extra per-head logit with a ZERO value vector, so it only widens the max and the denominator.
        // Partition 0 only (the finalization would count it once per partition), as pa_sdpa_opt. Injected before slm_p
        // is filled, so the probabilities, l_sg and max_logits all see the sink-inclusive max; m_wg is reduced
        // identically by every subgroup, so no barrier is needed.
        if (partition_idx == 0) {
            QV(m_wg, m) = SOFTMAX_ACCUMULATOR_MAX_FUNC(QV(m_wg, m), TO_SOFTMAX_ACCUMULATOR_TYPE(sink_ptr[SINK_HEAD(m)]));
        }
#endif
    }

    // Probabilities against the partition max. A masked key gives exp(MIN - m_wg) = 0 unless the WHOLE partition is
    // masked, in which case exp(MIN - MIN) = 1 everywhere and stage 1 discards the partition through max_logits.
    S_VEC_TYPE l_sg = (S_VEC_TYPE)(SOFTMAX_ACCUMULATOR_VAL_ZERO);
    unroll_for(uint g = 0; g < KEY_GROUPS; ++g) {
        const S_VEC_TYPE e = native_exp(s[g] - m_wg);
        l_sg += e;
        // f16 probabilities, as the sdpa_ocl S*V operand
        H_VEC_TYPE pv;
        unroll_for(uint m = 0; m < Q_PER_WG; ++m) {
            QV(pv, m) = TO_INPUT0_TYPE(QV(e, m));
        }
#if V_COMP_IN_SLM
        unroll_for(uint m = 0; m < Q_PER_WG; ++m) {
            QV(pv, m) *= v_sc_g[g];
        }
        slm_vzp[sgid * KEYS_PER_SG + g * SUBGROUP_SIZE + lane] = v_zp_g[g];
#endif
        slm_p[sgid * KEYS_PER_SG + g * SUBGROUP_SIZE + lane] = pv;
    }
    unroll_for(uint m = 0; m < Q_PER_WG; ++m) {
        QV(l_sg, m) = sub_group_reduce_add(QV(l_sg, m));
    }
    if (lane == 0) {
        unroll_for(uint m = 0; m < Q_PER_WG; ++m) {
            slm_sum[sgid * Q_PER_WG + m] = QV(l_sg, m);
        }
    }

    // Which head-dim tiles and which chunks this subgroup takes in S*V; above the barrier so the split barrier's wait can
    // prefetch the first V tiles.
    const uint dim_slot = sgid % SV_DIM_SGS;
    const uint key_slot = sgid / SV_DIM_SGS;

#if USE_PREFETCH_V && USE_2D_BLOCK_IO_V
    intel_work_group_barrier_arrive(CLK_LOCAL_MEM_FENCE);
    unroll_for(uint i = 0; i < (PREFETCH_DIST < CHUNKS_PER_KEY_SG ? PREFETCH_DIST : CHUNKS_PER_KEY_SG); ++i) {
        const size_t pf_page = (size_t)sub_group_broadcast(my_page, key_slot * CHUNKS_PER_KEY_SG + i);
        PREFETCH_V_TILE((pf_page * KV_HEADS_NUM + kv_head_idx) * ADJUSTED_V_HEAD_SIZE * PAGED_ATTENTION_BLOCK_SIZE, dim_slot);
    }
    intel_work_group_barrier_wait(CLK_LOCAL_MEM_FENCE);
#else
    barrier(CLK_LOCAL_MEM_FENCE);
#endif

    S_VEC_TYPE l_wg;
    S_VEC_TYPE inv_l;
    unroll_for(uint m = 0; m < Q_PER_WG; ++m) {
        SOFTMAX_ACCUMULATOR_TYPE my_sum = SOFTMAX_ACCUMULATOR_VAL_ZERO;
        if (lane < SG_PER_WG) {
            my_sum = slm_sum[lane * Q_PER_WG + m];
        }
        SOFTMAX_ACCUMULATOR_TYPE lw = sub_group_reduce_add(my_sum);
#ifdef HAS_SINK_INPUT
        // The sink's own term against the partition max it widened, partition 0 only (see the max injection). It rides
        // into inv_l and exp_sums, the pair SDPA_STAGE_1 needs to reconstruct the global denominator.
        if (partition_idx == 0) {
            lw += native_exp(TO_SOFTMAX_ACCUMULATOR_TYPE(sink_ptr[SINK_HEAD(m)]) - QV(m_wg, m));
        }
#endif
        QV(l_wg, m) = lw;
        QV(inv_l, m) = SOFTMAX_ACCUMULATOR_VAL_ONE / lw;
    }

    // ---- S*V, split by head dim: this subgroup owns head-dim tiles {dim_slot, dim_slot + SV_DIM_SGS, ...} and reduces
    // them over CHUNKS_PER_KEY_SG chunks. With SV_KEY_SGS == 1 that is every chunk, so each tile is FINAL when the loop
    // ends and is written straight out (no reduction, no second barrier).
#ifdef SV_NEEDS_OUTPUT_REDUCTION
    __local SOFTMAX_ACCUMULATOR_TYPE slm_out[SV_KEY_SGS * Q_PER_WG * V_HEAD_SIZE];
#endif

#if V_TWIN_PAIR
    // The loop below for u4 + block reads, walking the low tiles only with each one's twin (cd + V_READS) on a second
    // accumulator.
    for (uint cd = dim_slot; cd < V_READS; cd += SV_DIM_SGS) {
        S_VEC_TYPE acc_lo = (S_VEC_TYPE)(SOFTMAX_ACCUMULATOR_VAL_ZERO);
        S_VEC_TYPE acc_hi = (S_VEC_TYPE)(SOFTMAX_ACCUMULATOR_VAL_ZERO);

        unroll_for(uint i = 0; i < CHUNKS_PER_KEY_SG; ++i) {
            const uint chunk = key_slot * CHUNKS_PER_KEY_SG + i;
#    if USE_PREFETCH_V
            if (i + PREFETCH_DIST < CHUNKS_PER_KEY_SG) {
                const size_t pf_page = (size_t)sub_group_broadcast(my_page, chunk + PREFETCH_DIST);
                PREFETCH_V_TILE((pf_page * KV_HEADS_NUM + kv_head_idx) * ADJUSTED_V_HEAD_SIZE * PAGED_ATTENTION_BLOCK_SIZE, cd);
            }
#    endif
            const size_t page = (size_t)sub_group_broadcast(my_page, chunk);
            const size_t v_page_off = (page * KV_HEADS_NUM + kv_head_idx) * ADJUSTED_V_HEAD_SIZE * PAGED_ATTENTION_BLOCK_SIZE;
            H_VEC_TYPE pv = slm_p[chunk * SUBGROUP_SIZE + lane];
#    if V_COMP_IN_SLM
            const MAKE_VECTOR_TYPE(INPUT0_TYPE, DPAS_K) vzp = vload16(0, slm_vzp + chunk * SUBGROUP_SIZE);
#    else
            // Scale folded into the probabilities and the zp broadcast, with the plain loop's validity guard (see there).
            const uint v_key = swa_start_token + partition_idx * SEQ_LEN_PARTITION_SIZE + chunk * SUBGROUP_SIZE + lane;
            const __global INPUT0_TYPE* v_comp = (const __global INPUT0_TYPE*)(value_cache + v_page_off + V_COMP_OFF);
            const bool v_valid = v_key < seq_len;
            const INPUT0_TYPE v_sc = v_valid ? v_comp[lane] : (INPUT0_TYPE)0;
            const INPUT0_TYPE v_zp = v_valid ? v_comp[PAGED_ATTENTION_BLOCK_SIZE + lane] : (INPUT0_TYPE)0;
            unroll_for(uint m = 0; m < Q_PER_WG; ++m) {
                QV(pv, m) *= v_sc;
            }
            MAKE_VECTOR_TYPE(INPUT0_TYPE, DPAS_K) vzp;
            unroll_for(uint kk = 0; kk < DPAS_K; ++kk) {
                vzp[kk] = sub_group_broadcast(v_zp, kk);
            }
#    endif
            uint8 vt;
            intel_sub_group_2d_block_read_transform_8b_32r16x1c((__global void*)(value_cache + v_page_off),
                                                               V_ROW_BYTES,
                                                               PAGED_ATTENTION_BLOCK_SIZE,
                                                               V_ROW_BYTES,
                                                               (int2)(V_TILE_COL(cd), 0),
                                                               (private uint*)&vt);
            const uchar16 vpk = as_uchar16(vt.lo);
            const int8 vb_lo = as_int8(convert_half16(vpk & (uchar16)0x0F) - vzp);
            const int8 vb_hi = as_int8(convert_half16(vpk >> (uchar16)4) - vzp);
            acc_lo = intel_sub_group_f16_f16_matrix_mad_k16(AS_A(pv), vb_lo, acc_lo);
            acc_hi = intel_sub_group_f16_f16_matrix_mad_k16(AS_A(pv), vb_hi, acc_hi);
        }

        unroll_for(uint twin = 0; twin < 2; ++twin) {
            const S_VEC_TYPE acc = twin ? acc_hi : acc_lo;
            const uint value = (cd + twin * V_READS) * SUBGROUP_SIZE + lane;
            unroll_for(uint m = 0; m < Q_PER_WG; ++m) {
#    ifdef HAS_HEAD_LEFTOVERS
                if (m >= heads_this_wg) {
                    continue;
                }
#    endif
                const uint head = head_base + m;
                const SOFTMAX_ACCUMULATOR_TYPE o = QV(acc, m) * QV(inv_l, m);
                FUNC_CALL(store_out)(output, tmp_out, effective_seq_len, total_partitions_num, seq_idx, head, partition_idx, value, o);
            }
        }
    }
#elif V_PAGE_1D
    // Key split over whole pages: every subgroup owns every head-dim tile of its CHUNKS_PER_KEY_SG chunks, and each
    // page's V_PAGE_COLS 1D reads feed all V_TILES accumulators. The SV_KEY_SGS (== SG_PER_WG) key slots' partials are
    // summed below.
    S_VEC_TYPE acc_v[V_TILES];
    unroll_for(uint cd = 0; cd < V_TILES; ++cd) {
        acc_v[cd] = (S_VEC_TYPE)(SOFTMAX_ACCUMULATOR_VAL_ZERO);
    }
    unroll_for(uint i = 0; i < CHUNKS_PER_KEY_SG; ++i) {
        const uint chunk = key_slot * CHUNKS_PER_KEY_SG + i;
        const size_t page = (size_t)sub_group_broadcast(my_page, chunk);
        const size_t v_page_off = (page * KV_HEADS_NUM + kv_head_idx) * ADJUSTED_V_HEAD_SIZE * PAGED_ATTENTION_BLOCK_SIZE;
        H_VEC_TYPE pv = slm_p[chunk * SUBGROUP_SIZE + lane];
#    if V_COMP_IN_SLM
        const MAKE_VECTOR_TYPE(INPUT0_TYPE, DPAS_K) vzp = vload16(0, slm_vzp + chunk * SUBGROUP_SIZE);
#    else
        // Scale folded into the probabilities and the zp broadcast, with the plain loop's validity guard (see there).
        const uint v_key = swa_start_token + partition_idx * SEQ_LEN_PARTITION_SIZE + chunk * SUBGROUP_SIZE + lane;
        const __global INPUT0_TYPE* v_comp = (const __global INPUT0_TYPE*)(value_cache + v_page_off + V_COMP_OFF);
        const bool v_valid = v_key < seq_len;
        const INPUT0_TYPE v_sc = v_valid ? v_comp[lane] : (INPUT0_TYPE)0;
        const INPUT0_TYPE v_zp = v_valid ? v_comp[PAGED_ATTENTION_BLOCK_SIZE + lane] : (INPUT0_TYPE)0;
        unroll_for(uint m = 0; m < Q_PER_WG; ++m) {
            QV(pv, m) *= v_sc;
        }
        MAKE_VECTOR_TYPE(INPUT0_TYPE, DPAS_K) vzp;
        unroll_for(uint kk = 0; kk < DPAS_K; ++kk) {
            vzp[kk] = sub_group_broadcast(v_zp, kk);
        }
#    endif
        uchar16 v_pg[V_PAGE_COLS];
        unroll_for(uint r = 0; r < V_PAGE_COLS; ++r) {
            v_pg[r] = intel_sub_group_block_read_uc16((const __global uchar*)(value_cache + v_page_off) + r * V_PAGE_RD_BYTES);
        }
        unroll_for(uint cd = 0; cd < V_TILES; ++cd) {
            const uint c = V_TILE_COL(cd) / SUBGROUP_SIZE;
#    if IS_KV_U4
            const uint sh = (cd < V_READS) ? 0u : 4u;
#    else
            const uint sh = 0u;
#    endif
            MAKE_VECTOR_TYPE(INPUT0_TYPE, DPAS_K) vh;
            unroll_for(uint t = 0; t < DPAS_K; ++t) {
                vh[t] = V_PAGE_VAL(v_pg[V_PAGE_R(t, c)][V_PAGE_I(t, c)], sh) - vzp[t];
            }
            acc_v[cd] = intel_sub_group_f16_f16_matrix_mad_k16(AS_A(pv), as_int8(vh), acc_v[cd]);
        }
    }
    unroll_for(uint cd = 0; cd < V_TILES; ++cd) {
        const uint value = cd * SUBGROUP_SIZE + lane;
#    ifdef SV_NEEDS_OUTPUT_REDUCTION
        unroll_for(uint m = 0; m < Q_PER_WG; ++m) {
            slm_out[(key_slot * Q_PER_WG + m) * V_HEAD_SIZE + value] = QV(acc_v[cd], m);
        }
#    else
        unroll_for(uint m = 0; m < Q_PER_WG; ++m) {
#        ifdef HAS_HEAD_LEFTOVERS
            if (m >= heads_this_wg) {
                continue;
            }
#        endif
            const uint head = head_base + m;
            const SOFTMAX_ACCUMULATOR_TYPE o = QV(acc_v[cd], m) * QV(inv_l, m);
            FUNC_CALL(store_out)(output, tmp_out, effective_seq_len, total_partitions_num, seq_idx, head, partition_idx, value, o);
        }
#    endif
    }
#else
    for (uint cd = dim_slot; cd < V_TILES; cd += SV_DIM_SGS) {
        S_VEC_TYPE acc = (S_VEC_TYPE)(SOFTMAX_ACCUMULATOR_VAL_ZERO);
        const uint value = cd * SUBGROUP_SIZE + lane;

        unroll_for(uint i = 0; i < CHUNKS_PER_KEY_SG; ++i) {
            const uint chunk = key_slot * CHUNKS_PER_KEY_SG + i;
#if USE_PREFETCH_V && USE_2D_BLOCK_IO_V
            if (i + PREFETCH_DIST < CHUNKS_PER_KEY_SG) {
                const size_t pf_page = (size_t)sub_group_broadcast(my_page, chunk + PREFETCH_DIST);
                PREFETCH_V_TILE((pf_page * KV_HEADS_NUM + kv_head_idx) * ADJUSTED_V_HEAD_SIZE * PAGED_ATTENTION_BLOCK_SIZE, cd);
            }
#endif
            // One chunk is one page, clamped to page 0 when out of range; such a chunk's probabilities are zero (or stage 1
            // drops the whole partition), so nothing it reads reaches the output.
            const size_t page = (size_t)sub_group_broadcast(my_page, chunk);
            const size_t v_page_off = (page * KV_HEADS_NUM + kv_head_idx) * ADJUSTED_V_HEAD_SIZE * PAGED_ATTENTION_BLOCK_SIZE;

            // A operand: lane == key within the chunk, which is how slm_p was written.
            H_VEC_TYPE pv = slm_p[chunk * SUBGROUP_SIZE + lane];
#if V_COMP_IN_SLM
            // Already scaled when slm_p was written; the zp comes from the same staging.
            const MAKE_VECTOR_TYPE(INPUT0_TYPE, DPAS_K) vzp = vload16(0, slm_vzp + chunk * SUBGROUP_SIZE);
#elif IS_KV_FP8
            // Static V scale 1, no zp. A key at/past seq_len was never written and its byte may be an e4m3 NaN (0 * NaN is NaN
            // in the DPAS), so those keys' bytes are zeroed after the read: v_keys is how many of the chunk's keys are real.
            const int v_keys = clamp((int)seq_len - (int)(swa_start_token + partition_idx * SEQ_LEN_PARTITION_SIZE + chunk * SUBGROUP_SIZE),
                                     0, SUBGROUP_SIZE);
#elif IS_KV_COMPRESSED
            // Per-key scale and zp of this chunk's page (lane == the key's token). The scale is folded into the
            // PROBABILITIES (lane == key), not into the softmax denominator: inv_l divides by sum(P). A key at/past
            // seq_len was never written, so its comp bytes could be NaN: force scale AND zp to 0 there (0 * NaN is NaN,
            // and unlike the K side no later overwrite hides it).
            const uint v_key = swa_start_token + partition_idx * SEQ_LEN_PARTITION_SIZE + chunk * SUBGROUP_SIZE + lane;
            const __global INPUT0_TYPE* v_comp =
                (const __global INPUT0_TYPE*)(value_cache + v_page_off + V_COMP_OFF);
            // v_key < seq_len also implies the chunk is in range, so one test covers both.
            const bool v_valid = v_key < seq_len;
            const INPUT0_TYPE v_sc = v_valid ? v_comp[lane] : (INPUT0_TYPE)0;
            const INPUT0_TYPE v_zp = v_valid ? v_comp[PAGED_ATTENTION_BLOCK_SIZE + lane] : (INPUT0_TYPE)0;
            unroll_for(uint m = 0; m < Q_PER_WG; ++m) {
                QV(pv, m) *= v_sc;
            }
            // zp varies along the DPAS depth (the key), so it is broadcast; the lane indices are full-unroll constants.
            MAKE_VECTOR_TYPE(INPUT0_TYPE, DPAS_K) vzp;
            unroll_for(uint kk = 0; kk < DPAS_K; ++kk) {
                vzp[kk] = sub_group_broadcast(v_zp, kk);
            }
#endif

            int8 vb;
#if IS_KV_FP8
            // VNNI-blocked e4m3 page (pa_kv_cache_update_ref.cl): column block V_TILE_COL(cd) / 16 is 256 contiguous bytes,
            // dword u of lane c = keys 4u .. 4u + 3 of that column; keep the bytes of real keys only.
            uint4 vq = intel_sub_group_block_read4((const __global uint*)(value_cache + v_page_off) + (V_TILE_COL(cd) / SUBGROUP_SIZE) * 64);
            // Branch-free: the nested-ternary form compiled to a uniform branch per page and dword (docs/sdpa_ocl.md, "FP8 KV cache").
            unroll_for(uint u = 0; u < 4; ++u) {
                const int real = clamp(v_keys - 4 * (int)u, 0, 4);
                vq[u] &= select(0u, 0xFFFFFFFFu >> ((32 - 8 * real) & 31), (uint)(real > 0));
            }
            vb = FUNC_CALL(e4m3_widen16)(vq);
#elif USE_2D_BLOCK_IO_V
    #if IS_KV_COMPRESSED
            // 8-bit VNNI transform: lane == head dim, each uint packing 4 consecutive keys as bytes. The builtin exists
            // only in 32-row form; the height stops it at the page and rows past it read as 0, leaving uints 0..3 as the
            // 16 real keys, already in VNNI order (dword i holds keys (2i, 2i+1) after the widen and zp subtract).
            uint8 vt;
            intel_sub_group_2d_block_read_transform_8b_32r16x1c((__global void*)(value_cache + v_page_off),
                                                               V_ROW_BYTES,
                                                               PAGED_ATTENTION_BLOCK_SIZE,
                                                               V_ROW_BYTES,
                                                               (int2)(V_TILE_COL(cd), 0),
                                                               (private uint*)&vt);
        #if IS_KV_U4
            // Same transform with lane == BYTE column: byte V_TILE_COL(cd) + lane holds head dim V_TILE_COL(cd) + lane in
            // its low nibble and that dim + V_ROW_ELEMS in its high one, so tiles cd < V_READS take the low nibble.
            const uchar16 vpk = as_uchar16(vt.lo);
            const uchar16 vnb = (cd < V_READS) ? (vpk & (uchar16)0x0F) : (vpk >> (uchar16)4);
            vb = as_int8(convert_half16(vnb) - vzp);
        #else
            vb = as_int8(convert_half16(as_char16(vt.lo)) - vzp);
        #endif
    #else
            intel_sub_group_2d_block_read_transform_16b_16r16x1c((__global void*)(value_cache + v_page_off),
                                                                V_ROW_BYTES,
                                                                PAGED_ATTENTION_BLOCK_SIZE,
                                                                V_ROW_BYTES,
                                                                (int2)(V_TILE_COL(cd), 0),
                                                                (private uint*)&vb);
    #endif
#else
            // Hand-built VNNI operand: dword `key_pair` packs keys (2*key_pair, 2*key_pair+1) of this lane's head dim. The
            // row pitch is V_ROW_ELEMS for every precision (the scale/zp arrays sit after the data).
    #if IS_KV_U4
            // One packed byte per lane holds this tile's dim and its twin V_ROW_ELEMS above; cd picks the nibble.
            const uint v_byte = V_TILE_COL(cd) + lane;
    #endif
            unroll_for(uint key_pair = 0; key_pair < DPAS_K / 2; ++key_pair) {
    #if IS_KV_U4
                const INPUT2_TYPE p0 = value_cache[v_page_off + (size_t)(2 * key_pair) * V_ROW_ELEMS + v_byte];
                const INPUT2_TYPE p1 = value_cache[v_page_off + (size_t)(2 * key_pair + 1) * V_ROW_ELEMS + v_byte];
                const INPUT0_TYPE v0 = (INPUT0_TYPE)((cd < V_READS) ? (p0 & 0x0F) : (p0 >> 4));
                const INPUT0_TYPE v1 = (INPUT0_TYPE)((cd < V_READS) ? (p1 & 0x0F) : (p1 >> 4));
                vb[key_pair] = as_int((MAKE_VECTOR_TYPE(INPUT0_TYPE, 2))(v0 - vzp[2 * key_pair],
                                                                        v1 - vzp[2 * key_pair + 1]));
    #else
                const INPUT2_TYPE v0 = value_cache[v_page_off + (size_t)(2 * key_pair) * V_ROW_ELEMS + value];
                const INPUT2_TYPE v1 = value_cache[v_page_off + (size_t)(2 * key_pair + 1) * V_ROW_ELEMS + value];
        #if IS_KV_COMPRESSED
                vb[key_pair] = as_int((MAKE_VECTOR_TYPE(INPUT0_TYPE, 2))((INPUT0_TYPE)v0 - vzp[2 * key_pair],
                                                                        (INPUT0_TYPE)v1 - vzp[2 * key_pair + 1]));
        #else
                vb[key_pair] = as_int((MAKE_VECTOR_TYPE(INPUT0_TYPE, 2))(v0, v1));
        #endif
    #endif
            }
#endif
            acc = intel_sub_group_f16_f16_matrix_mad_k16(AS_A(pv), vb, acc);
        }

#ifdef SV_NEEDS_OUTPUT_REDUCTION
        unroll_for(uint m = 0; m < Q_PER_WG; ++m) {
            slm_out[(key_slot * Q_PER_WG + m) * V_HEAD_SIZE + value] = QV(acc, m);
        }
#else
        unroll_for(uint m = 0; m < Q_PER_WG; ++m) {
#    ifdef HAS_HEAD_LEFTOVERS
            if (m >= heads_this_wg) {
                continue;
            }
#    endif
            const uint head = head_base + m;
            const SOFTMAX_ACCUMULATOR_TYPE o = QV(acc, m) * QV(inv_l, m);
            FUNC_CALL(store_out)(output, tmp_out, effective_seq_len, total_partitions_num, seq_idx, head, partition_idx, value, o);
        }
#endif
    }
#endif  // V_TWIN_PAIR

#ifdef SV_NEEDS_OUTPUT_REDUCTION
    // SV_KEY_SGS subgroups split the keys behind each tile: sum their partials. No rescale (every probability used m_wg).
    barrier(CLK_LOCAL_MEM_FENCE);
#    if V_PAGE_1D
    // One (tile, head row) per subgroup step, so all subgroups sum when V_TILES < SG_PER_WG; same ks order and multiply
    // as the per-tile loop below.
    for (uint w = sgid; w < V_TILES * Q_PER_WG; w += SG_PER_WG) {
        const uint cd = w / Q_PER_WG;
        const uint m = w % Q_PER_WG;
#        ifdef HAS_HEAD_LEFTOVERS
        if (m >= heads_this_wg) {
            continue;
        }
#        endif
        const uint value = cd * SUBGROUP_SIZE + lane;
        SOFTMAX_ACCUMULATOR_TYPE o = SOFTMAX_ACCUMULATOR_VAL_ZERO;
        unroll_for(uint ks = 0; ks < SV_KEY_SGS; ++ks) {
            o += slm_out[(ks * Q_PER_WG + m) * V_HEAD_SIZE + value];
        }
        SOFTMAX_ACCUMULATOR_TYPE il = QV(inv_l, 0);
        unroll_for(uint mm = 1; mm < Q_PER_WG; ++mm) {
            if (m == mm) {
                il = QV(inv_l, mm);
            }
        }
        o *= il;
        FUNC_CALL(store_out)(output, tmp_out, effective_seq_len, total_partitions_num, seq_idx, head_base + m, partition_idx, value, o);
    }
#    else
    for (uint cd = sgid; cd < V_TILES; cd += SG_PER_WG) {
        const uint value = cd * SUBGROUP_SIZE + lane;
        unroll_for(uint m = 0; m < Q_PER_WG; ++m) {
#    ifdef HAS_HEAD_LEFTOVERS
            if (m >= heads_this_wg) {
                continue;
            }
#    endif
            SOFTMAX_ACCUMULATOR_TYPE o = SOFTMAX_ACCUMULATOR_VAL_ZERO;
            unroll_for(uint ks = 0; ks < SV_KEY_SGS; ++ks) {
                o += slm_out[(ks * Q_PER_WG + m) * V_HEAD_SIZE + value];
            }
            o *= QV(inv_l, m);
            const uint head = head_base + m;
            FUNC_CALL(store_out)(output, tmp_out, effective_seq_len, total_partitions_num, seq_idx, head, partition_idx, value, o);
        }
    }
#    endif
#endif

    if (effective_seq_len > SEQ_LEN_PARTITION_SIZE && total_partitions_num > 1 && sgid == 0 && lane == 0) {
        unroll_for(uint m = 0; m < Q_PER_WG; ++m) {
#ifdef HAS_HEAD_LEFTOVERS
            if (m >= heads_this_wg) {
                continue;
            }
#endif
            const size_t offset = (size_t)seq_idx * HEADS_NUM * total_partitions_num +
                                  (size_t)(head_base + m) * total_partitions_num + partition_idx;
            exp_sums[offset] = QV(l_wg, m);
            max_logits[offset] = QV(m_wg, m);
        }
    }
}

#endif  // SUBGROUP_SIZE == 8
