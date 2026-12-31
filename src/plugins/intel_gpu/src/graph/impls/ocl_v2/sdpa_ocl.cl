#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable
#if SUBGROUP_SIZE == 16
#pragma OPENCL EXTENSION cl_intel_subgroup_2d_block_io               : enable
#endif
#pragma OPENCL EXTENSION cl_intel_subgroups                         : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short                   : enable

#include "include/batch_headers/sdpa_utils.cl"
#if INPUT0_IS_BF16
#include "include/batch_headers/bf16_utils.cl"
#endif

float __builtin_IB_atomic_max_local_f32(__local float *, float);
#if PREFETCH_V_L3 && !defined(GPU_OCL_TILE_OPS_H)
// tile_ops.cl's LSC prefetch builtin, cache control as uint: a batch can hold several sdpa_ocl kernels and the macros are
// #undef'd between them, so an enum here could not be guarded against redefinition; a repeated prototype is legal.
extern void __builtin_IB_lsc_prefetch_global_uchar(const __global uchar *base, int immElemOff, uint cacheOpt);
#endif

#include "sdpa_ocl_config.cl"
#include "sdpa_ocl_mask.cl"
#include "sdpa_ocl_qk_load.cl"
#include "sdpa_ocl_v_load.cl"
// kernels_db_gen replaces an include it cannot resolve with nothing, silently; each header ends
// with a sentinel so a missing one fails the build instead.
#if !defined(SDPA_OCL_CONFIG_INL) || !defined(SDPA_OCL_MASK_INL) || \
    !defined(SDPA_OCL_QK_LOAD_INL) || !defined(SDPA_OCL_V_LOAD_INL)
#  error "sdpa_ocl.cl: an sdpa_ocl_*.cl header was not inlined"
#endif

// WIDE_READS (set by the host), bits 1 / 2 / 4: K as one 16b 2D block read of a depth-tile pair, V as one VNNI read of a
// value-block pair, Q_slm as ulong4. Each keeps the registers and DPAS order of the narrow read, so the result is the same.
#if WIDE_READS && USE_2D_BLOCK_IO_KV && !IS_PA_MIXED && !SG8
#  define WIDE_K_READS ((WIDE_READS & 1) && (kq_sg_tile_keys == 32 || kq_sg_tile_keys == 16))
#  define WIDE_V_READS ((WIDE_READS & 2) && sv_value_blocks % 2 == 0)
#  define WIDE_Q_SLM ((WIDE_READS & 4) != 0)
#else
#  define WIDE_K_READS 0
#  define WIDE_V_READS 0
#  define WIDE_Q_SLM 0
#endif

#ifdef HPG_PA_PREFILL
// The xe_hpg PA PREFILL kernel takes the place of the one below (SDPAOclGenerator: hpg_pa_prefill_ok()).
#include "sdpa_ocl_hpg_pa_prefill.cl"
#  if !defined(SDPA_OCL_HPG_PA_PREFILL_INL)
#    error "sdpa_ocl.cl: sdpa_ocl_hpg_pa_prefill.cl was not inlined"
#  endif
#else
__attribute__((intel_reqd_sub_group_size(SUBGROUP_SIZE)))
__attribute__((reqd_work_group_size(SUBGROUP_SIZE, sg_per_wg, 1)))
KERNEL(sdpa_ocl)(OPTIONAL_SHAPE_INFO_ARG
        const global KEY_DATA_T *K,
        const global QRY_DATA_T *Q,
        const global VAL_DATA_T *V,
#if IS_PA_MIXED
        const global QRY_DATA_T *Kc,
        const global QRY_DATA_T *Vc,
#endif
    global OUTPUT_TYPE *A,
#if IS_PAGED_ATTENTION
        const __global INPUT3_TYPE* subsequence_begins,
    #if !IS_PREFILL
        const __global INPUT3_TYPE* past_lens,
        const __global INPUT3_TYPE* block_indices,
        const __global INPUT3_TYPE* block_indices_begins,
        #if HAS_CHUNK_TABLE
        const __global ulong* kv_chunk_table,
        const uint kv_layer_idx,
        #endif
    #endif
#endif
#if WITH_ATTN_MASK || defined(HAS_SCALAR_ATTN_MASK)
        const global half *msk,
#endif
#if WITH_SCALE
        global SCALE_DATA_T *scale_ptr,
#endif
#ifdef HAS_SINK_INPUT
        const global SINK_DATA_T *sink_ptr,
#endif
#if HAS_QQ_BIAS && IS_PA_MIXED
        const global QQ_BIAS_DATA_T *qq_bias,
        const global QQ_BIAS_BEGINS_DATA_T *qq_bias_begins,
#endif
#if HAS_TOKEN_TYPE_IDS
        const __global int* token_type_ids,
        const int token_type_ids_count,
#endif
#if IS_PAGED_ATTENTION
        const __global int* blocked_indexes_start_and_gws_mapping
#else
        const int d,
        const int k,
        const int q
#endif
    #ifdef KV_COMPRESSED
        // The zero points are absent for a symmetric (per-channel) cache, as in get_arguments_desc().
        , const global KEY_ATTR_SCALES_DATA_T *K_scales
      #if KEY_ZERO_POINTS
        , const global KEY_ATTR_ZP_DATA_T *K_zp
      #endif
        , const global VAL_ATTR_SCALES_DATA_T *V_scales
      #if VAL_ZERO_POINTS
        , const global VAL_ATTR_ZP_DATA_T *V_zp
      #endif
    #endif
    #if GQA_DECODE
        // Key partitions of part_keys keys over dim 0, combined by the sdpa_opt finalization stage. Their outputs stay f32
        // until then: rounded to the output type they would lose what the partitions cancel, or overflow it.
        , const int part_keys
        , global float *exp_sums
        , global float *max_logits
        , global float *tmp_out
    #endif
        )
{
#if IS_PAGED_ATTENTION
    const uint query_block_idx = get_group_id(0) << 1;
    const uint block_start_pos = blocked_indexes_start_and_gws_mapping[query_block_idx];
    const uint gws_mapping = blocked_indexes_start_and_gws_mapping[query_block_idx + 1];
    const uint subsequence_begin = subsequence_begins[gws_mapping];
    const uint subsequence_end = subsequence_begins[gws_mapping + 1];
    const uint subsequence_query_block_idx = block_start_pos - subsequence_begin;
    int q = subsequence_end - subsequence_begin;
    #if HAS_QQ_BIAS && IS_PA_MIXED
        // Speculative tree mask over this subsequence's NEW keys: qq_bias holds spec_num x spec_num
        // entries per subsequence, starting at qq_bias_begins[gws_mapping].
        const uint qq_bias_num = qq_bias_begins[gws_mapping + 1] - qq_bias_begins[gws_mapping];
        const uint cumulated_spec_num = qq_bias_begins[gws_mapping];
        const uint spec_num = (uint)native_sqrt((float)qq_bias_num);
    #endif
    #if IS_PREFILL
        const int past_len = 0;
        const int k = q;
    #else
        const int past_len = past_lens[gws_mapping];
        const int k = q + past_len;
    #endif
    const int d = K_HEAD_SIZE;
#endif

    // Head dim of the V / output side (S*V B operand to the output store); `d` bounds Q staging and the
    // KQ contraction. They differ only when k_head_size != v_head_size.
    const int dv = V_HEAD_SIZE;

    const size_t lane  = get_sub_group_local_id();
    const size_t sg_ij = get_local_id(1);
#if IS_PAGED_ATTENTION
    // The query block comes from blocked_indexes_start_and_gws_mapping, relative to this
    // workgroup's subsequence, not from get_group_id(0).
    const size_t wg_j0 = subsequence_query_block_idx;
#elif GQA_DECODE
    // One query; dim 0 is the key partition.
    const size_t wg_j0 = 0;
    const int kv_part = get_group_id(0);
#else
    const size_t wg_j0 = get_group_id(0) * kq_wg_tile_queries;
#endif
    const size_t b1 = get_group_id(2);     // batch
#if GQA_DECODE
    // One workgroup per KV head: the KV_GROUP_SIZE query heads of the group are the query rows, so the group
    // reads its K / V once. Every row is the same (last) query.
    const size_t b0_kv = get_group_id(1);
    const size_t b0 = b0_kv * KV_GROUP_SIZE;  // first query head
    const int rows = KV_GROUP_SIZE;
#else
    const size_t b0 = get_group_id(1);     // heads_num
    const size_t b0_kv = b0 / KV_GROUP_SIZE;
    const int rows = q;
#endif
#if !IS_PAGED_ATTENTION
    // The output batch is the numpy broadcast of the Q, K and V batches. Each input's batch is 1 or the output's
    // (get_broadcast_batch() and the output shape inference reject anything else), so a select replaces b1 % D0. The
    // flags are compile-time, 0 where that batch is statically the output's. b1 addresses the output and the mask
    // (wrapped by MSK_D0).
    #if BROADCAST_Q_BATCH
    const size_t b1_q = (QRY_D0 == 1) ? 0 : b1;
    #else
    const size_t b1_q = b1;
    #endif
    #if BROADCAST_K_BATCH
    const size_t b1_k = (KEY_D0 == 1) ? 0 : b1;
    #else
    const size_t b1_k = b1;
    #endif
    #if BROADCAST_V_BATCH
    const size_t b1_v = (VAL_D0 == 1) ? 0 : b1;
    #else
    const size_t b1_v = b1;
    #endif
#endif

    const size_t sg_i_kq  = sg_ij % kq_sg_per_wg_keys;
    const size_t sg_j_kq  = sg_ij / kq_sg_per_wg_keys;
    const size_t sg_i0_kq = sg_i_kq * kq_sg_tile_keys;
    const size_t sg_j0_kq = sg_j_kq * kq_sg_tile_queries;

#if PLAIN_V_U4_PERMUTED
#  define SV_HAS_OOB_SUBGROUPS ((((sv_sg_per_wg_values - 1) * sv_sg_tile_values) & ~31) >= V_HEAD_SIZE)
#else
#  define SV_HAS_OOB_SUBGROUPS (((sv_sg_per_wg_values - 1) * sv_sg_tile_values) >= V_HEAD_SIZE)
#endif

    const size_t sg_i_sv = sg_ij / sv_sg_per_wg_values;
    const size_t sg_j_sv = sg_ij % sv_sg_per_wg_values;
    const size_t sg_i0_sv = sg_i_sv * sv_sg_tile_scores;
    const size_t sg_j0_sv = sg_j_sv * sv_sg_tile_values;
#if SV_HAS_OOB_SUBGROUPS
#  if PLAIN_V_U4_PERMUTED
    const bool sv_active = ((int)(sg_j0_sv & ~31u) < V_HEAD_SIZE);
#  else
    const bool sv_active = ((int)sg_j0_sv < V_HEAD_SIZE);
#  endif
#endif

    const float LOG2E = 1.4426950408889634f;

    #if WITH_SCALE
        #if INVERT_SCALE
            float iscale = SCALE_TO_FLOAT(*scale_ptr);
            float scale = native_recip(iscale);
        #else
            float scale = SCALE_TO_FLOAT(*scale_ptr);
            float iscale = native_recip(scale);
        #endif
        // The kernel needs scale > 0 (raw-score maxima, -INFINITY masks), so a negative runtime scale runs as
        // (-q).k * |scale| (the Q staging flips the sign bit of every 16-bit Q element) and a scale of 0 as 0.k * 1
        // (the Q staging clears Q, so the scores are the mask and the sink alone). "Scale sign" in the docs.
        const bool scale_zero = (scale == 0.0f);
        const uint q_sign_flip = (scale < 0.0f) ? 0x80008000u : 0u;
        const uint q_keep = scale_zero ? 0u : 0xFFFFFFFFu;
        scale = scale_zero ? 1.0f : fabs(scale);
        iscale = scale_zero ? 1.0f : fabs(iscale);
    #else
        #ifdef STATIC_SCALE_VALUE
            #if INVERT_SCALE
                float iscale = convert_float(STATIC_SCALE_VALUE);
                float scale = convert_float(STATIC_SCALE_VALUE_INV);
            #else
                float scale = convert_float(STATIC_SCALE_VALUE);
                float iscale = convert_float(STATIC_SCALE_VALUE_INV);
            #endif
        #else
            float iscale = sqrt(convert_float(K_HEAD_SIZE));
            float scale = native_recip(iscale);
        #endif
    #endif

    scale *= LOG2E;
#if WITH_ATTN_MASK || defined(HAS_SCALAR_ATTN_MASK) || defined(STATIC_SCALAR_ATTN_MASK_VALUE)
    const float mask_sat = SDPA_MASK_SAT_FOR(scale);  // the clamp of every mask term (sdpa_ocl_config.cl)
#endif

#ifdef HAS_SINK_INPUT
    // Attention sink: an extra per-head logit with a ZERO value vector, i.e. the online softmax seeded with one
    // synthetic key (running max = sink, running sum = 1, A_tile = 0). Raw score domain (divided by the scale), as
    // the mask.
    const float sink_raw = SINK_TO_FLOAT(sink_ptr[b0]) * iscale;
#endif

    /* Row stride (in elements) of the Q/K/V/A matrices. */
#if IS_PAGED_ATTENTION
    // Paged attention tensors are 2D [total_tokens, heads * head_size] with no Y dimension, so the
    // token stride comes from the head layout (the generic *_S2 pitches do not apply).
    const uint ldq = K_HEAD_SIZE * HEADS_NUM + INPUT0_PAD_BEFORE_FEATURE_NUM + INPUT0_PAD_AFTER_FEATURE_NUM;
    const uint ldk = K_HEAD_SIZE * KV_HEADS_NUM + INPUT1_PAD_BEFORE_FEATURE_NUM + INPUT1_PAD_AFTER_FEATURE_NUM;
    const uint ldv = V_HEAD_SIZE * KV_HEADS_NUM + INPUT2_PAD_BEFORE_FEATURE_NUM + INPUT2_PAD_AFTER_FEATURE_NUM;
    const uint lda = V_HEAD_SIZE * HEADS_NUM;
#else
  #if GQA_DECODE
    // The rows are query heads: step by the head pitch.
    const uint ldq = QRY_S1;
    const uint lda = DST_S1;
  #else
    const uint ldq = QRY_S2;
    const uint lda = DST_S2;
  #endif
    const uint ldk = KEY_S2;
    const uint ldv = VAL_S2;
    #if V_TRANSPOSED
    // V order {..,3,2}: the head dim has the stride, a row is one value column over the keys.
    const uint ldvt = VAL_S3;
    #endif
#endif

#if IS_PAGED_ATTENTION
    // Tokens of all subsequences are packed into one matrix, so a batch index does not exist:
    // seek to the first token of this workgroup's subsequence and to this head's column slice.
    Q += (size_t)subsequence_begin * ldq + b0 * K_HEAD_SIZE + INPUT0_PAD_BEFORE_FEATURE_NUM;
    A += (size_t)subsequence_begin * lda + b0 * V_HEAD_SIZE;
    #if IS_PREFILL
        K += (size_t)subsequence_begin * ldk + b0_kv * K_HEAD_SIZE + INPUT1_PAD_BEFORE_FEATURE_NUM;
        V += (size_t)subsequence_begin * ldv + b0_kv * V_HEAD_SIZE + INPUT2_PAD_BEFORE_FEATURE_NUM;
    #else
        const uint base_block_index = block_indices_begins[gws_mapping];
        #if HAS_CHUNK_TABLE
        const uint4 pa_chunk_hdr = FUNC_CALL(pa_load_chunk_hdr)(kv_chunk_table);
        FUNC(pa_chunk_memo_t) pa_k_memo = {0u, 0u, 0l};
        FUNC(pa_chunk_memo_t) pa_v_memo = {0u, 0u, 0l};
        #endif
        #if PA_CUR_KV_F16
            // Kc/Vc are this iteration's raw f16 K/V, so they take the same bump. They hold only the q NEW
            // tokens, hence the (key - past_len) row index below.
            Kc += (size_t)subsequence_begin * ldk + b0_kv * K_HEAD_SIZE + INPUT1_PAD_BEFORE_FEATURE_NUM;
            Vc += (size_t)subsequence_begin * ldv + b0_kv * V_HEAD_SIZE + INPUT2_PAD_BEFORE_FEATURE_NUM;
        #endif
    #endif
    #if BIDIR_MASK
        // Workgroup-uniform, so the subgroup reductions stay reachable by every lane. False for an empty
        // token_type_ids, which must not be touched at all -- not even bumped.
        #if USE_BIDIR_GATE
            const bool bidir_active = (token_type_ids_count > 0);
        #else
            // Negative control (SDPA_OCL_BIDIR_GATE=0): read token_type_ids unconditionally.
            const bool bidir_active = true;
        #endif

        // token_type_ids is [B_token], one entry per NEW token like Q, so it takes the same bump. Indices into
        // it are LOCAL ([0, q)); `key` / `causal_k` / `window_k_begin` are KEY coordinates (query_position_offset + local).
        if (bidir_active)
            token_type_ids += subsequence_begin;
    #endif
#else
    Q += QRY_OFF(b1_q, b0, 0, 0) + INPUT0_OFFSET;
    K += KEY_OFF(b1_k, b0_kv, 0, 0) + INPUT1_OFFSET;
    V += VAL_OFF(b1_v, b0_kv, 0, 0) + INPUT2_OFFSET;
    A += DST_OFF(b1, b0, 0, 0, 0);
#endif
#if SG8 && !defined(KV_COMPRESSED)
    // k_tile_dword reads K one dword (2 head dims) per lane with a block read, which needs an even row pitch and a 4 B
    // aligned base (a view/slice can break either; an unaligned dword block read returns wrong data without an error).
    // Uniform across the workgroup; false selects the two-ushort fallback.
    #if defined(NEG_SG8) && NEG_SG8 == 4
    // Not a negative control: forces the fallback so the sharp test covers it (it must still PASS).
    const bool k_dword_ok = false;
    #else
    const bool k_dword_ok = ((ldk & 1u) == 0) && ((as_long(K) & 3) == 0);
    #endif
#endif
#if WITH_ATTN_MASK || defined(HAS_SCALAR_ATTN_MASK)
    // A padded mask starts at its layout offset, as Q / K / V (the MSK_S* pitches already include the padding).
    msk += INPUT3_OFFSET;
#endif
#if WITH_ATTN_MASK
    msk += MSK_OFF(b1 % MSK_D0, b0 % MSK_D1, 0, 0);
#  if !SG8
    // 2D block transpose read surface for full 2D masks: 32b (half2) elements, 64B-aligned base fixup. The spec bounds
    // the surface width to 64..2^24 B and the height to (0, 2^24]; wider or taller masks keep the per-lane reads.
    const uint msk_prem = (uint)(as_long(msk) & 63);
    const global void *msk_b2d = (const global void *)((const global char *)msk - msk_prem);
    const int msk_w = (int)MSK_D3 * (int)sizeof(half) + (int)msk_prem;
    const int msk_h = (int)MSK_D2;
    const int msk_p = (int)MSK_S2 * (int)sizeof(half);
    const int msk_x0 = (int)(msk_prem / sizeof(uint));
    const bool msk_2d = (MSK_S3 == 1) && (msk_h > 1) && (MSK_D3 > 1) &&
                        (msk_p >= 64) && ((msk_p & 15) == 0) &&
                        ((msk_prem & 3) == 0) && (msk_w >= 64) && ((msk_w & 3) == 0) &&
                        (msk_w <= msk_p) && (msk_w <= (1 << 24)) && (msk_h <= (1 << 24));
#  endif
#endif
#if KV_COMP_PER_CHANNEL
    // Per-channel scale / zp. The comp tensors are [B or 1, KV heads or 1, 1, head size] and are read at their own batch
    // and head, 0 where that dim is 1 (the GQA decomposition's are [1, KV heads, 1, head size]). K is folded into Q and a
    // per-query offset (KV_K_BIAS); the V zp / scale are hoisted for the whole workgroup (v_comp_per_channel()).
    const uint k_ch_base = KEY_COMP_OFF((KEY_SCALE_BATCH_NUM == 1) ? 0 : b1_k, (KEY_SCALE_FEATURE_NUM == 1) ? 0 : b0_kv, 0, 0);
    const uint v_ch_base = VAL_COMP_OFF((VAL_SCALE_BATCH_NUM == 1) ? 0 : b1_v, (VAL_SCALE_FEATURE_NUM == 1) ? 0 : b0_kv, 0, 0);
    half v_zp_ch[sv_value_blocks];
    float v_sc_ch[sv_value_blocks];
    FUNC_CALL(v_comp_per_channel)(OPTIONAL_SHAPE_INFO_TENSOR v_zp_ch, v_sc_ch, V_scales,
    #if VAL_ZERO_POINTS
                                  V_zp,
    #endif
                                  v_ch_base, dv, sg_j0_sv, (int)lane);
#elif defined(KV_COMPRESSED)
    // Hoist dynamic compression-layout batch/head pitches out of the hot loops.
    const uint k_comp_base = KEY_COMP_OFF(b1_k, b0_kv, 0, 0);
    #if USE_2D_BLOCK_IO_V_I8
    const uint v_comp_base = VAL_COMP_OFF(b1_v, b0_kv, 0, 0);
    #endif
#endif

    const int QD_w = d * (int)sizeof(QRY_DATA_T), QD_h = rows, QD_p = (int)ldq * (int)sizeof(QRY_DATA_T);
#if !IS_PA_MIXED
    // Input K/V surfaces. MIXED has none: its K/V are the cache pages (plus Kc/Vc). A packed 4-bit row is half a byte
    // per channel.
  #if PLAIN_KV_U4
    const int KD_w = d / 2, KD_h = k, KD_p = (int)ldk;
    const int VD_w = dv / 2, VD_h = k, VD_p = (int)ldv;
  #else
    const int KD_w = d * (int)sizeof(KEY_DATA_T), KD_h = k, KD_p = (int)ldk * (int)sizeof(KEY_DATA_T);
    const int VD_w = dv * (int)sizeof(VAL_DATA_T), VD_h = k, VD_p = (int)ldv * (int)sizeof(VAL_DATA_T);
  #endif
#endif
    const int AD_w = dv * (int)sizeof(OUTPUT_TYPE), AD_h = rows, AD_p = (int)lda * (int)sizeof(OUTPUT_TYPE);

#if PA_CUR_KV_F16 && SG8 && PA_K_PERMUTED
    // kc_tile_u4_gather() reads Kc by ushort, at any pitch or base.
#elif PA_CUR_KV_F16 && SG8
    // k_tile_dword reads Kc a dword (two head dims) per lane: a block read needs an even row pitch and a 4 B aligned base
    // (a crop view of a fused QKV input can break either), false selects its aligned-dword fallback. Uniform.
    const bool kc_dword_ok = ((ldk & 1u) == 0) && ((as_long(Kc) & 3) == 0);
#elif PA_CUR_KV_F16
    // Surfaces for the NEW-token part of the key range: Kc/Vc are f16 and q rows tall, and rows
    // past q read as zero (those keys are masked anyway).
    const int KcD_w = d * (int)sizeof(half), KcD_h = q, KcD_p = (int)ldk * (int)sizeof(half);
    const int VcD_w = dv * (int)sizeof(half), VcD_h = q, VcD_p = (int)ldv * (int)sizeof(half);
    const global half *Kc_b2d = (const global half *)Kc;
    const global half *Vc_b2d = (const global half *)Vc;
    int KcD_w_b2d = KcD_w, VcD_w_b2d = VcD_w;
    int KcD_x0 = 0, VcD_x0 = 0;
    #if BLOCK2D_KV_CUR_BASE_FIXUP
    // Same repair as BLOCK2D_KV_BASE_FIXUP below: the head offset plus a possibly dynamic feature
    // padding (a crop view of a fused QKV tensor) leave the base not provably 64B-aligned. Round
    // down, widen, shift x.
    {
        const uint kc_prem = (uint)(as_long(Kc_b2d) & 63);
        const uint vc_prem = (uint)(as_long(Vc_b2d) & 63);
        Kc_b2d = (const global half *)((const global char *)Kc_b2d - kc_prem);
        Vc_b2d = (const global half *)((const global char *)Vc_b2d - vc_prem);
        KcD_w_b2d = KcD_w + (int)kc_prem;
        VcD_w_b2d = VcD_w + (int)vc_prem;
        KcD_x0 = (int)(kc_prem / sizeof(half));
        VcD_x0 = (int)(vc_prem / sizeof(half));
    }
    #endif
    #if PA_K_PERMUTED
    // The u4 Kc read addresses Kc as a DWORD surface, so its x shift is in dwords: exact only if this head's
    // first channel is an even number of halves from the 64B-aligned origin, else a dword straddles a (2c, 2c+1)
    // channel pair. That depends on runtime padding; when it fails the Kc read falls back to a per-lane gather.
    const int KcD_x0_dw = KcD_x0 / 2;
    const bool kc_dword_ok = ((KcD_x0 & 1) == 0);
    #endif
#endif

#if USE_2D_BLOCK_IO_KV && !IS_PA_MIXED
    // 2D block IO surface origin for the f16 K/V loads. The builtins need a 64B-aligned base, but the
    // per-head offset is a multiple of the row width (e.g. 144 B at head 72). BLOCK2D_KV_BASE_FIXUP rounds
    // the base down to 64 B and shifts x / widens the surface by the same bytes. The surface still ends at
    // this head's last element, so columns past the head dim stay OOB (zero-fill) and the next head never leaks in.
    const global KEY_DATA_T *K_b2d = K;
    const global VAL_DATA_T *V_b2d = V;
    int KD_w_b2d = KD_w, VD_w_b2d = VD_w;
    int KD_x0 = 0, VD_x0 = 0;
    #if BLOCK2D_KV_BASE_FIXUP
    {
        const uint k_prem = (uint)(as_long(K) & 63);
        const uint v_prem = (uint)(as_long(V) & 63);
        K_b2d = (const global KEY_DATA_T *)((const global char *)K - k_prem);
        V_b2d = (const global VAL_DATA_T *)((const global char *)V - v_prem);
        KD_w_b2d = KD_w + (int)k_prem;
        VD_w_b2d = VD_w + (int)v_prem;
        KD_x0 = (int)(k_prem / sizeof(KEY_DATA_T));
        VD_x0 = (int)(v_prem / sizeof(VAL_DATA_T));
    }
    #endif
#endif

#if V_TRANSPOSED
    // 2D block surface of the transposed V, used where the block rules hold (B70: pitch % 16 B, a 4 B aligned start, width
    // and pitch >= 64 B; a key count of whole dwords so the last one is whole). Uniform; the readers go per lane otherwise.
    const uint vt_prem = (uint)(as_long(V) & 63);
    const global void *VT_b2d = (const global void *)((const global char *)V - vt_prem);
    const int VT_w = k * (int)sizeof(VAL_DATA_T) + (int)vt_prem;
    const int VT_p = (int)ldvt * (int)sizeof(VAL_DATA_T);
    const int VT_x0 = (int)(vt_prem / 4);
    const bool vt_2d = V_T_2D && (VT_p % 16) == 0 && (vt_prem % 4) == 0 && ((k * (int)sizeof(VAL_DATA_T)) % 4) == 0 && VT_w >= 64 &&
                       VT_p >= 64;
    // The per-lane reads: whether any V row starts off a dword (a row length or a start off one). Uniform.
#if KV_COMP_PER_CHANNEL
    const bool vt_shift = ((ldvt & 3u) != 0) || ((as_long(V) & 3) != 0);
#else
    const bool vt_shift = ((ldvt & 1u) != 0) || ((as_long(V) & 2) != 0);
#endif
#endif
#if WIDE_Q_SLM
    // Read as ulong4: 8 B alignment, which a uint array alone does not guarantee.
    local uint  Q_slm[DKS_ACTIVE * q_blocks * Q_DWORDS * SUBGROUP_SIZE] __attribute__((aligned(8)));
#else
    local uint  Q_slm[DKS_ACTIVE * q_blocks * Q_DWORDS * SUBGROUP_SIZE];
#endif
    local uint  S_slm[kq_wg_tile_keys * kq_wg_tile_queries / 2];
    local float S_sum_slm[kq_wg_tile_queries * kq_sg_per_wg_keys];
    local float S_max_slm[kq_wg_tile_queries];

    for (int qi = sg_ij * SUBGROUP_SIZE + lane; qi < kq_wg_tile_queries; qi += sg_per_wg * SUBGROUP_SIZE)
#ifdef HAS_SINK_INPUT
        // Seeded, not -INFINITY: this slot is written once here and thereafter only atomic-maxed in
        // the key loop, so it is the running max over every k0 tile AND every subgroup. Seeding it
        // is what counts the sink exactly once.
        S_max_slm[qi] = sink_raw;
#else
        S_max_slm[qi] = -INFINITY;
#endif

    // Cooperative Q->SLM staging: the q_blocks x DKS_ACTIVE (query block, depth tile) tiles are
    // dealt round-robin over all subgroups, so every tile is staged even when there are more tiles
    // than subgroups. The loop bound keeps q_block < q_blocks, so no guard is needed.
    for (int tile = sg_ij; tile < q_blocks * DKS_ACTIVE; tile += sg_per_wg) {
        const int q_block = tile / DKS_ACTIVE;   // 0..q_blocks-1
        const int db      = tile % DKS_ACTIVE;   // 0..DKS_ACTIVE-1
        const int query_base = wg_j0 + q_block * SUBGROUP_SIZE;
        uint8 q_pack;
#if PA_K_PERMUTED
        FUNC_CALL(q_chunk_u4)(&q_pack, Q, QD_w, QD_h, QD_p, ldq, rows, d, query_base, db, lane);
#else
        FUNC_CALL(q_chunk)(&q_pack, Q, QD_w, QD_h, QD_p, ldq, rows, d, query_base, db, lane);
#endif
#if KV_COMP_PER_CHANNEL && !SG8
        FUNC_CALL(q_fold_k_scale)(OPTIONAL_SHAPE_INFO_TENSOR &q_pack, K_scales, k_ch_base, d, db, (int)lane);
#endif
#if WITH_SCALE
        q_pack = (q_pack ^ q_sign_flip) & q_keep;  // a runtime scale below or at 0 (see the scale setup)
#endif
#if WIDE_Q_SLM
        {
            // The ulong4 block layout (lane l's ulong j at j * SUBGROUP_SIZE + l), stored per lane:
            // intel_sub_group_block_write_ul4 stores wrong Q on dynamically padded head-64 PA rows, even 64 B aligned.
            const ulong4 qp = as_ulong4(q_pack);
            local ulong *dst = (local ulong *)&Q_slm[Q_SLM_OFF(db, q_block)];
            dst[0 * SUBGROUP_SIZE + lane] = qp.s0;
            dst[1 * SUBGROUP_SIZE + lane] = qp.s1;
            dst[2 * SUBGROUP_SIZE + lane] = qp.s2;
            dst[3 * SUBGROUP_SIZE + lane] = qp.s3;
        }
#else
        intel_sub_group_block_write8(
            (local uint *)&Q_slm[Q_SLM_OFF(db, q_block)], q_pack);
#endif
    }

    float S_max_tile[kq_query_blocks];
    float S_sum_tile[kq_query_blocks];
    #pragma unroll
    for (int qb = 0; qb < kq_query_blocks; ++qb) {
#ifdef HAS_SINK_INPUT
        // The private half of the same seed: the scaled max, the same sink_raw * scale product the loop
        // computes, so the first alpha is exactly 1.0.
        S_max_tile[qb] = sink_raw * scale;
        // The sink's exp2(0) = 1 goes to ONE subgroup only: the epilogue sums every subgroup's S_sum_slm slot.
    #if SG8 && defined(NEG_SG8) && NEG_SG8 == 7
        S_sum_tile[qb] = 1.0f;  // Negative control: every subgroup counts the sink.
    #else
        S_sum_tile[qb] = (sg_i_kq == 0) ? 1.0f : 0.0f;
    #endif
#else
        S_max_tile[qb] = -INFINITY;
        S_sum_tile[qb] = 0.0f;
#endif
    }

    float8 A_tile[sv_score_blocks][sv_value_blocks];
    #pragma unroll
    for (int r = 0; r < sv_score_blocks; ++r)
        #pragma unroll
        for (int cd = 0; cd < sv_value_blocks; ++cd)
            A_tile[r][cd] = (float8)0.0f;

    barrier(CLK_LOCAL_MEM_FENCE);

#if KV_COMP_PER_CHANNEL && !SG8
    // Subtracted from every score of the query after the KQ DPAS (see KV_K_BIAS). SG8 dequantizes K (k_tile_dword_ch()).
    float k_off[kq_query_blocks];
    FUNC_CALL(k_comp_query_offset)(OPTIONAL_SHAPE_INFO_TENSOR k_off, Q_slm,
    #if KEY_ZERO_POINTS
                                   K_zp,
    #endif
                                   k_ch_base, d, sg_j0_kq, (int)lane);
#endif

#if IS_PA_MIXED
    const int query_position_offset = past_len;
#else
    const int query_position_offset = 0;
#endif

    // Causal upper bound on the key loop: a workgroup owning queries [wg_j0, wg_j0 + kq_wg_tile_queries)
    // never needs a key past its last query, so k0 tiles beyond the diagonal are skipped.
#if IS_CAUSAL
    #if !IS_PAGED_ATTENTION && CAUSAL_MASK_LOWER_RIGHT
    // Bottom-right-aligned causal mask: query row `query` may attend keys [0, query + (k - q)], as ref/opt.
    // Without it a single new token (q == 1) would see only the first kq_wg_tile_queries keys.
    const int causal_offset = max(0, k - q);
    int causal_k = min(k, causal_offset + (int)wg_j0 + kq_wg_tile_queries);
    #else
    int causal_k = min(k, query_position_offset + (int)wg_j0 + kq_wg_tile_queries);
    #endif
#else
    const int causal_k = k;
#endif

#if IS_CAUSAL && BIDIR_MASK
    // An image group is bidirectional, so a query inside one also needs its group's FUTURE keys: extend the
    // causal bound to the end of the group holding the workgroup's last query. The scan is LOCAL, bounded by
    // q (groups never leave the new-token region), and relies on pa_kv_cache_update having written the new tokens.
    {
        const int wg_q_end = min((int)wg_j0 + kq_wg_tile_queries, q) - 1;
        if (bidir_active && wg_q_end >= 0 && token_type_ids[wg_q_end] == 1) {
            const int group_end = FUNC_CALL(bidir_scan_end)(token_type_ids, wg_q_end, q, (int)lane);
            // group_end <= q, so the KEY-space result stays <= query_position_offset + q == k.
            causal_k = max(causal_k, query_position_offset + group_end);
        }
    }
#endif

#if CAUSAL_TILE_SKIP
    // Per-subgroup causal ends (KEY coordinates): a KQ subgroup's queries end at sg_j0_kq + kq_sg_tile_queries, an S*V
    // subgroup's score rows at sg_i0_sv + sv_sg_tile_scores, and a key past that is masked for all of them. An image
    // group can reach past its query, so with BIDIR_MASK only the workgroup's causal_k (which includes it) is used.
    #if IS_CAUSAL && !BIDIR_MASK
        #if !IS_PAGED_ATTENTION && CAUSAL_MASK_LOWER_RIGHT
    const int causal_base = causal_offset + (int)wg_j0;
        #else
    const int causal_base = query_position_offset + (int)wg_j0;
        #endif
    const int kq_sg_causal_k = min(causal_k, causal_base + (int)sg_j0_kq + kq_sg_tile_queries);
    const int sv_sg_causal_k = min(causal_k, causal_base + (int)sg_i0_sv + sv_sg_tile_scores);
    #else
    const int kq_sg_causal_k = causal_k;
    const int sv_sg_causal_k = causal_k;
    #endif
#endif

    // Sliding-window lower bound, the mirror of causal_k: the mask keeps (query - SLIDING_WINDOW_SIZE, query], so
    // the first key this workgroup needs is for its first query (shifted by causal_offset when bottom-right-aligned).
    // Rounded down to a k0 tile so key_base stays tile-aligned for the block reads and S_slm indexing.
#if IS_CAUSAL && SLIDING_WINDOW_SIZE
    int window_k_begin = max(0, LOWER_RIGHT_SHIFT(query_position_offset + (int)wg_j0) - SLIDING_WINDOW_SIZE + 1);
    #if BIDIR_MASK
    // Mirror of the causal_k extension: a query inside an image group also needs the group's PAST keys, so
    // move the window start back to the start of the group straddling it (KEY -> LOCAL shift; nothing to
    // extend once window_begin_local <= 0, which also keeps the index in range).
    const int window_begin_local = window_k_begin - query_position_offset;
    if (bidir_active && window_begin_local > 0 && token_type_ids[window_begin_local] == 1) {
        const int group_begin = FUNC_CALL(bidir_scan_begin)(token_type_ids, window_begin_local, (int)lane);
        window_k_begin = query_position_offset + group_begin;
    }
    #endif
    const int window_k0_begin = (window_k_begin / kq_wg_tile_keys) * kq_wg_tile_keys;
#else
    const int window_k0_begin = 0;
#endif

#if IS_CAUSAL && BIDIR_MASK
    // Per-query image-group bounds [begin, end), the only state the mask loop needs: a query's allowed keys
    // are (causal n window) u (its own group). The scans are clamped to the key loop's range, which is exact
    // (keys outside it are never visited or already -INFINITY); (0, 0) = "not an image token". Scanned in
    // LOCAL space, stored in KEY coordinates.
    const int bidir_scan_lo = max(0, window_k0_begin - query_position_offset);
    const int bidir_scan_hi = min(q, causal_k - query_position_offset);
    int bidir_group_begin[kq_query_blocks];
    int bidir_group_end[kq_query_blocks];
    #pragma unroll
    for (int qb = 0; qb < kq_query_blocks; ++qb) {
        // Same expression the mask loop below uses for `query`, so the per-lane mapping cannot drift.
        const int query = (int)(wg_j0 + sg_j0_kq) + qb * SUBGROUP_SIZE + (int)lane;
        int group_begin = 0;
        int group_end = 0;
        if (bidir_active && query < q && token_type_ids[query] == 1) {
            group_begin = query;
            while (group_begin > bidir_scan_lo && token_type_ids[group_begin - 1] == 1)
                --group_begin;
            group_end = query + 1;
            while (group_end < bidir_scan_hi && token_type_ids[group_end] == 1)
                ++group_end;
            group_begin += query_position_offset;
            group_end += query_position_offset;
        }
        bidir_group_begin[qb] = group_begin;
        bidir_group_end[qb] = group_end;
    }
#endif

#if PA_CUR_KV_F16
    // MIXED with PA_CUR_KV_F16: the cache serves the prefix [0, past_len) and Kc/Vc the exact, uncompressed
    // new rows [past_len, k). A WG key tile crossing past_len is shortened (k_chunk) so every iteration reads
    // one source; the DPAS tile shape stays and rows past k_chunk are masked.
    for (int k0 = window_k0_begin; k0 < causal_k;) {
        int k_chunk = min(causal_k - k0, kq_wg_tile_keys);
        if (k0 < past_len && k0 + k_chunk > past_len)
            k_chunk = past_len - k0;
#else
  #if GQA_DECODE
    // This partition's whole key tiles (part_keys is a multiple of kq_wg_tile_keys); the host makes none empty.
    const int loop_k0 = window_k0_begin + kv_part * part_keys;
    const int loop_k_end = min(causal_k, loop_k0 + part_keys);
  #else
    const int loop_k0 = window_k0_begin;
    const int loop_k_end = causal_k;
  #endif
    for (int k0 = loop_k0; k0 < loop_k_end; k0 += kq_wg_tile_keys) {
#endif
        const int key_base = k0 + sg_i0_kq;
#if PA_CUR_KV_F16
        const bool first = (k0 == window_k0_begin);
        const bool last = (k0 + k_chunk >= causal_k);
#else
        const bool first = (k0 == loop_k0);
        const bool last = (k0 + kq_wg_tile_keys >= loop_k_end);
#endif
#if CAUSAL_TILE_SKIP
        // Keys at/past k_tile_end are masked for every query of the workgroup.
    #if PA_CUR_KV_F16
        const int k_tile_end = k0 + k_chunk;
    #else
        const int k_tile_end = min(causal_k, k0 + kq_wg_tile_keys);
    #endif
#endif
#if IS_PA_MIXED
    #if PA_CUR_KV_F16
        // The loop splits at past_len, so this decision is workgroup-uniform.
        const bool from_cache = (k0 < past_len);
    #else
        // Constant: every `if (from_cache)` below folds away.
        const bool from_cache = true;
    #endif
#endif
        float8 S_tile[kq_key_blocks][kq_query_blocks];
        #pragma unroll
        for (int mb = 0; mb < kq_key_blocks; ++mb)
            #pragma unroll
            for (int qb = 0; qb < kq_query_blocks; ++qb)
                S_tile[mb][qb] = (float8)0.0f;

#if defined(KV_COMPRESSED) && !KV_COMP_PER_CHANNEL
        half k_scale_lane[kq_sg_tile_keys / SUBGROUP_SIZE];
        half k_zpb_lane[kq_sg_tile_keys / SUBGROUP_SIZE];   // zp + 1152.0h (bias-trick bias folded in)
        FUNC_CALL(k_comp_per_key)(OPTIONAL_SHAPE_INFO_TENSOR k_scale_lane, k_zpb_lane, K_scales, K_zp, k_comp_base,
                                  key_base, k, lane);
#endif

#if IS_PA_MIXED
        // Everything in this block feeds only the CACHE read, hence `if (from_cache)`: on a
        // PA_CUR_KV_F16 tile it is all dead work, and the branch is uniform.
        PA_PAGE_T k_page[kq_key_blocks];
        if (from_cache)
            FUNC_CALL(pa_k_pages)(k_page, block_indices, base_block_index, key_base, k PA_CHUNK_ARGS);
        // The S*V loop's V pages, loaded here so the index loads overlap the KQ loop.
        PA_PAGE_T v_blk[sv_key_blocks];
        if (from_cache)
            FUNC_CALL(pa_v_pages)(v_blk, block_indices, base_block_index, k0, k, (int)lane PA_CHUNK_ARGS);
    #if PA_MIXED_PREFETCH_V
        if (from_cache)
            FUNC_CALL(pa_v_tile_prefetch)(V, v_blk, k0, k, dv, sg_j0_sv, b0_kv);
    #endif
    #if PA_MIXED_PREFETCH_K
        if (from_cache)
            FUNC_CALL(pa_k_page_prefetch)(K, k_page, b0_kv, key_base, k);
    #endif
    #if IS_PA_K_BY_CHANNEL && SG8
        // The (scale, zp) pairs are read with the bytes (pa_k_tile_q_gather()).
    #elif IS_PA_K_BY_CHANNEL
        half k_pa_sc_ch[kq_sg_tile_keys / SUBGROUP_SIZE][DKS_ACTIVE];
        half k_pa_zp_ch[kq_sg_tile_keys / SUBGROUP_SIZE][DKS_ACTIVE];
        if (from_cache)
            FUNC_CALL(pa_k_comp_by_channel)(k_pa_sc_ch, k_pa_zp_ch, K, k_page, b0_kv, key_base, k, lane,
                                            (int)lane);
    #elif IS_PA_KV_COMPRESSED
        half k_pa_sc_lane[kq_sg_tile_keys / SUBGROUP_SIZE];
        half k_pa_zp_lane[kq_sg_tile_keys / SUBGROUP_SIZE];
        if (from_cache)
            FUNC_CALL(pa_k_comp_by_token)(k_pa_sc_lane, k_pa_zp_lane, K, k_page, b0_kv, key_base, k, lane,
                                          (int)lane);
    #endif
    #if USE_1D_BLOCK_IO_K_PA_U4
        uchar16 k_pg[kq_sg_tile_keys / SUBGROUP_SIZE][PA_PAGE_READS(PA_K_ROW_ELEMS)];
        if (from_cache)
            FUNC_CALL(pa_k_page_read_1d)(k_pg, K, k_page, b0_kv);
    #endif
#endif

#if WIDE_K_READS
        ushort8 k_wide[2 * kq_key_blocks];
#endif
#if USE_2D_BLOCK_IO_K_U4
        // k_tile_u4_b2d()'s read, shared by the depth tile pair (2g, 2g + 1).
        uint kt_u4[8];
#endif
#if IS_PA_MIXED && USE_2D_BLOCK_IO_K_PA && PA_K_WIDE_READS
        // pa_k_tile_b2d16_pair()'s reads, PA_K_WIDE_TILES / 2 per key group in flight.
        ushort8 k_wide_pa[PA_K_WIDE_TILES * kq_key_blocks];
#endif
#if CAUSAL_TILE_SKIP
        // All of this subgroup's keys are masked for all of its queries: S_tile stays 0 and the mask below makes it
        // -INFINITY (key >= causal_k by k_mask, a later key than the query by the causal predicate, which runs on the
        // last tile, where these keys are). Uniform per subgroup.
        if (key_base < min(k_tile_end, kq_sg_causal_k)) {
#endif
#if SG8 && defined(SG8_KQ_UNROLL)
        // Partial unroll (the host's SG8_KQ_UNROLL): unrolled whole, K of every depth tile is loaded ahead and spills.
        __attribute__((opencl_unroll_hint(SG8_KQ_UNROLL)))
#else
        #pragma unroll
#endif
        for (int db = 0; db < DKS_ACTIVE; ++db) {
            int8 qB[kq_query_blocks];
            #pragma unroll
            for (int qb = 0; qb < kq_query_blocks; ++qb) {
                const int q_block = sg_j0_kq / SUBGROUP_SIZE + qb;
#if WIDE_Q_SLM
                qB[qb] = as_int8(intel_sub_group_block_read_ul4((local ulong *)&Q_slm[Q_SLM_OFF(db, q_block)]));
#else
                qB[qb] = as_int8(intel_sub_group_block_read8(
                    (local void *)&Q_slm[Q_SLM_OFF(db, q_block)]));
#endif
            }

#if SG8
            // A operand of the KQ DPAS: component = key row, lane = dword (2 head dims). int8, not ushort8.
            int8 k_raw[kq_key_blocks];
#else
            ushort8 k_raw[kq_key_blocks];
#endif
#if IS_PA_MIXED
            if (from_cache) {
    #if USE_2D_BLOCK_IO_K_PA
        #if PA_K_WIDE_READS
            FUNC_CALL(pa_k_tile_b2d16_pair)(k_raw, k_wide_pa, K, k_page, b0_kv, key_base, k, d, db);
        #else
            FUNC_CALL(pa_k_tile_b2d16)(k_raw, K, k_page, b0_kv, key_base, k, d, db);
        #endif
    #elif USE_2D_BLOCK_IO_K_PA_I8
            uint kt[8];
        #if IS_PA_K_BY_CHANNEL
            FUNC_CALL(pa_k_tile_q_b2d)(k_raw, kt, K, k_page, k_pa_sc_ch, k_pa_zp_ch, b0_kv, key_base, k, d, db);
        #else
            FUNC_CALL(pa_k_tile_q_b2d)(k_raw, kt, K, k_page, k_pa_sc_lane, k_pa_zp_lane, b0_kv, key_base, k, d, db);
        #endif
    #elif USE_1D_BLOCK_IO_K_PA_U4
            FUNC_CALL(pa_k_tile_u4_1d)(k_raw, k_pg, k_pa_sc_ch, k_pa_zp_ch, d, db, (int)lane);
    #elif IS_PA_KV_COMPRESSED
        #if IS_PA_K_BY_CHANNEL && SG8
            FUNC_CALL(pa_k_tile_q_gather)(k_raw, K, k_page, b0_kv, key_base, k, d, db, lane, (int)lane);
        #elif IS_PA_K_BY_CHANNEL
            FUNC_CALL(pa_k_tile_q_gather)(k_raw, K, k_page, k_pa_sc_ch, k_pa_zp_ch, b0_kv, key_base, k, d, db, lane,
                                          (int)lane);
        #else
            FUNC_CALL(pa_k_tile_q_gather)(k_raw, K, k_page, k_pa_sc_lane, k_pa_zp_lane, b0_kv, key_base, k, d, db, lane,
                                          (int)lane);
        #endif
    #else
            FUNC_CALL(pa_k_tile_gather)(k_raw, K, k_page, b0_kv, key_base, k, d, db, lane);
    #endif
            }
    #if PA_CUR_KV_F16
            else {
        #if SG8 && PA_K_PERMUTED
                FUNC_CALL(kc_tile_u4_gather)(k_raw, (const __global ushort *)Kc, ldk, key_base, past_len, k, d, db, (int)lane);
        #elif SG8
                // Kc holds the q new tokens, key `key` in row key - past_len, so it ends at row k - past_len.
            #if defined(NEG_SG8) && NEG_SG8 == 27
                // Negative control: the next token's K row.
                FUNC_CALL(k_tile_dword)(k_raw, (const __global ushort *)Kc, ldk, key_base - past_len + 1, k - past_len, d, db,
                                        lane, kc_dword_ok);
            #else
                FUNC_CALL(k_tile_dword)(k_raw, (const __global ushort *)Kc, ldk, key_base - past_len, k - past_len, d, db, lane,
                                        kc_dword_ok);
            #endif
        #elif PA_K_PERMUTED
                if (kc_dword_ok) {
                    uint kw[DPAS_ROWS];
                    FUNC_CALL(kc_tile_u4_dword)(k_raw, kw, Kc_b2d, KcD_w_b2d, KcD_h, KcD_p, KcD_x0_dw, key_base,
                                                past_len, db);
                } else {
                    FUNC_CALL(kc_tile_u4_gather)(k_raw, Kc, ldk, key_base, past_len, k0, k_chunk, d, db, (int)lane);
                }
        #else
                // No depth permutation (f16 / i8 caches): the plain-SDPA [key, head] read pointed at Kc with a
                // (key - past_len) row origin. Rows past q read as zero, as the `key < k` masking assumes.
                FUNC_CALL(k_tile_b2d16)(k_raw, Kc_b2d, KcD_w_b2d, KcD_h, KcD_p, KcD_x0, db, key_base, past_len);
        #endif
            }
    #endif
#elif USE_2D_BLOCK_IO_K_U4
            FUNC_CALL(k_tile_u4_b2d)(k_raw, kt_u4, K, KD_w, KD_h, KD_p, key_base, db);
#elif USE_2D_BLOCK_IO_K_I8
            uint kt[8];
    #if KV_COMP_PER_CHANNEL
            FUNC_CALL(k_tile_i8_b2d_ch)(k_raw, kt, K, KD_w, KD_h, KD_p, key_base, db);
    #else
            FUNC_CALL(k_tile_i8_b2d)(k_raw, kt, K, KD_w, KD_h, KD_p, k_scale_lane, k_zpb_lane, key_base, db);
    #endif
#elif USE_2D_BLOCK_IO_KV
    #if WIDE_K_READS
            // Depth tiles db and db + 1 in one read, block-major: db's key rows, then db + 1's.
            // An odd final depth tile (e.g. db = 4 at head 72) takes a single-tile read instead of fetching a dead pair.
            if ((db & 1) == 0) {
        #if kq_sg_tile_keys == 32
                if (db + 1 < DKS_ACTIVE) {
                    intel_sub_group_2d_block_read_16b_32r16x2c((global void *)K_b2d, KD_w_b2d, KD_h, KD_p,
                                                              (int2)(KD_x0 + db * DPAS_K, key_base), (private ushort *)&k_wide[0]);
                } else {
                    FUNC_CALL(k_tile_b2d16)(&k_wide[0], K_b2d, KD_w_b2d, KD_h, KD_p, KD_x0, db, key_base, 0);
                }
        #else
                if (db + 1 < DKS_ACTIVE) {
                    intel_sub_group_2d_block_read_16b_16r16x2c((global void *)K_b2d, KD_w_b2d, KD_h, KD_p,
                                                              (int2)(KD_x0 + db * DPAS_K, key_base), (private ushort *)&k_wide[0]);
                } else {
                    intel_sub_group_2d_block_read_16b_16r16x1c((global void *)K_b2d, KD_w_b2d, KD_h, KD_p,
                                                              (int2)(KD_x0 + db * DPAS_K, key_base), (private ushort *)&k_wide[0]);
                }
        #endif
            }
            #pragma unroll
            for (int mb = 0; mb < kq_key_blocks; ++mb)
                k_raw[mb] = k_wide[(db & 1) * kq_key_blocks + mb];
    #else
            FUNC_CALL(k_tile_b2d16)(k_raw, K_b2d, KD_w_b2d, KD_h, KD_p, KD_x0, db, key_base, 0);
    #endif
#else
    #if SG8 && KV_COMP_PER_CHANNEL
            FUNC_CALL(k_tile_dword_ch)(OPTIONAL_SHAPE_INFO_TENSOR k_raw, K, ldk, K_scales,
        #if KEY_ZERO_POINTS
                                       K_zp,
        #endif
                                       k_ch_base, key_base, k, d, db, lane);
    #elif SG8 && defined(KV_COMPRESSED)
            FUNC_CALL(k_tile_dword_i8)(k_raw, K, ldk, k_scale_lane, k_zpb_lane, key_base, k, d, db, lane);
    #elif SG8
            FUNC_CALL(k_tile_dword)(k_raw, (const __global ushort *)K, ldk, key_base, k, d, db, lane, k_dword_ok);
    #else
    #if KV_COMP_PER_CHANNEL
            FUNC_CALL(k_tile_gather_ch)(k_raw, K, ldk, key_base, k, d, db, (int)lane);
    #elif defined(KV_COMPRESSED)
            FUNC_CALL(k_tile_gather)(k_raw, K, ldk, k_scale_lane, k_zpb_lane, key_base, k, d, db, lane);
    #else
            FUNC_CALL(k_tile_gather)(k_raw, K, ldk, key_base, k, d, db, lane);
    #endif
    #endif
#endif

            #pragma unroll
            for (int mb = 0; mb < kq_key_blocks; ++mb) {
                #pragma unroll
                for (int qb = 0; qb < kq_query_blocks; ++qb)
#if SG8
                    S_tile[mb][qb] = DPAS_MAD_K16(k_raw[mb], qB[qb], S_tile[mb][qb]);
#else
                    S_tile[mb][qb] = DPAS_MAD_K16(as_short8(k_raw[mb]), qB[qb], S_tile[mb][qb]);
#endif
            }
        }
#if CAUSAL_TILE_SKIP
        }
#endif
#if KV_COMP_PER_CHANNEL && !SG8
        // The folded K's per-query offset (S_tile lane = query of block qb, component = key).
        #pragma unroll
        for (int mb = 0; mb < kq_key_blocks; ++mb)
            #pragma unroll
            for (int qb = 0; qb < kq_query_blocks; ++qb)
                S_tile[mb][qb] -= k_off[qb];
#endif

        KMASK_HALF_T mask_tile;
        KMASK_FLOAT_T k_mask;
        #pragma unroll
        for (int ii = 0; ii < kq_sg_tile_keys / SUBGROUP_SIZE; ++ii) {
            const int key = key_base + ii * SUBGROUP_SIZE + lane;
            #if WITH_ATTN_MASK
                if (MASK_IS_PER_KEY)
                    mask_tile[ii] = (key < k) ? msk[MSK_OFF(0, 0, 0, key)] : (half)0.0f;
                else
                    mask_tile[ii] = (half)0.0f;
            #else
                mask_tile[ii] = (half)0.0f;
            #endif
            // Mask against the chunk end: a PA_CUR_KV_F16 tile can be shortened at past_len, and
            // this also masks the valid current rows loaded into the unused tail of a shortened
            // cache iteration.
#if PA_CUR_KV_F16
            k_mask[ii] = (key < k0 + k_chunk) ? 0.0f : -INFINITY;
#else
            k_mask[ii] = (key < causal_k) ? 0.0f : -INFINITY;
#endif
        }
        KMASK_FLOAT_T mask_tile_float = KMASK_TO_FLOAT(mask_tile);
        #pragma unroll
        for (int ii = 0; ii < kq_sg_tile_keys / SUBGROUP_SIZE; ++ii)
#if WITH_ATTN_MASK
            mask_tile_float[ii] = SDPA_SAT_MASK(mask_tile_float[ii] * iscale, mask_sat);
#else
            mask_tile_float[ii] = mask_tile_float[ii] * iscale;
#endif

        float alpha[kq_query_blocks];
#if CAUSAL_MASK_LAST_ONLY
        // The workgroup's queries all lie in its last key tile (kq_wg_tile_keys >= kq_wg_tile_queries, both
        // tile-aligned), so no key of an earlier tile is causally masked, and an earlier tile needs the mask loop
        // below only while it holds a key the sliding window drops for the workgroup's last query. The maxima
        // are taken in the same order either way.
    #if SLIDING_WINDOW_SIZE
        const bool tile_masked = last || (k0 + SLIDING_WINDOW_SIZE <= (int)wg_j0 + kq_wg_tile_queries - 1);
    #else
        const bool tile_masked = last;
    #endif
        if (!tile_masked) {
            #pragma unroll
            for (int qb = 0; qb < kq_query_blocks; ++qb) {
                float lmax = -INFINITY;
                #pragma unroll
                for (int mb = 0; mb < kq_key_blocks; ++mb)
                    #pragma unroll
                    for (int mm = 0; mm < 8; ++mm)
                        lmax = fmax(lmax, S_tile[mb][qb][mm]);
                const int query = sg_j0_kq + qb * SUBGROUP_SIZE + lane;
                __builtin_IB_atomic_max_local_f32(&S_max_slm[query], lmax);
            }
        } else
#endif
        #pragma unroll
        for (int qb = 0; qb < kq_query_blocks; ++qb) {
#if WITH_ATTN_MASK
            float16 mask_qb[kq_sg_tile_keys / MASK_VEC_KEYS];
            if (MASK_IS_FULL_2D)
                FUNC_CALL(mask_tile_2d_qb)(OPTIONAL_SHAPE_INFO_TENSOR mask_qb, msk,
    #if !SG8
                                           msk_b2d, msk_w, msk_h, msk_p, msk_x0, msk_2d,
    #endif
                                           iscale, mask_sat, wg_j0 + sg_j0_kq + qb * SUBGROUP_SIZE, lane, key_base);
#endif
            float lmax = -INFINITY;
            // Block-level causal skip: if the block's last key is <= its first query, every element is
            // inside the causal region and the per-element predicate is a no-op. Uniform across the subgroup.
#if IS_CAUSAL
            const int blk_key_last = key_base + kq_sg_tile_keys - 1;
            const int blk_query_first =
                LOWER_RIGHT_SHIFT(query_position_offset + (int)(wg_j0 + sg_j0_kq) + qb * SUBGROUP_SIZE);
    #if SLIDING_WINDOW_SIZE
            // With a window the block must also sit fully inside it: its FIRST key must be newer than
            // (blk_query_last - SLIDING_WINDOW_SIZE), the oldest key its LAST query may attend.
            const int blk_query_last = blk_query_first + SUBGROUP_SIZE - 1;
            const bool causal_block_clear =
                blk_key_last <= blk_query_first && key_base > blk_query_last - SLIDING_WINDOW_SIZE;
    #else
            const bool causal_block_clear = blk_key_last <= blk_query_first;
    #endif
#endif
            #pragma unroll
            for (int mb = 0; mb < kq_key_blocks; ++mb) {
                #pragma unroll
                for (int mm = 0; mm < 8; ++mm) {
                    const int key_rel = mb * 8 + mm;
                    const int mask_idx = key_rel / SUBGROUP_SIZE;
                    const int mask_lane = key_rel - mask_idx * SUBGROUP_SIZE;
                    const int query = wg_j0 + sg_j0_kq + qb * SUBGROUP_SIZE + lane;
#if GQA_DECODE
                    const int query_position = query_position_offset;  // every row is query 0 of another head
#else
                    const int query_position = query_position_offset + query;
#endif
                    const int key = key_base + key_rel;
                    float s = S_tile[mb][qb][mm] + sub_group_broadcast(k_mask[mask_idx], mask_lane);
#ifdef STATIC_SCALAR_ATTN_MASK_VALUE
                    s += SDPA_SAT_MASK(STATIC_SCALAR_ATTN_MASK_VALUE * iscale, mask_sat);
#endif
#ifdef HAS_SCALAR_ATTN_MASK
                    // Single-element runtime mask (rank-0 scalar / 1-element 1D): the value broadcasts
                    // to every logit, matching the const-scalar path above.
                    s += SDPA_SAT_MASK(MASK_TO_FLOAT(msk[0]) * iscale, mask_sat);
#endif
                    #if WITH_ATTN_MASK
                        if (MASK_IS_PER_KEY) {
                            s += sub_group_broadcast(mask_tile_float[mask_idx], SDPA_MASK_LANE);
                        } else if (MASK_IS_FULL_2D) {
#if MASK_VEC_KEYS == SUBGROUP_SIZE
                            s += mask_qb[mask_idx][mask_lane];
#elif SG8 && defined(NEG_SG8) && NEG_SG8 == 5
                            // Negative control: the SG16 formula's lane width (key_rel % SUBGROUP_SIZE) on a 16-key vector.
                            s += mask_qb[key_rel / MASK_VEC_KEYS][key_rel % SUBGROUP_SIZE];
#else
                            s += mask_qb[key_rel / MASK_VEC_KEYS][key_rel % MASK_VEC_KEYS];
#endif
                        } else if (query < q && key < k) {
                            const int mask_query = (MSK_D2 == 1) ? 0 : query;
                            const int mask_key = (MSK_D3 == 1) ? 0 : key;
                            s += SDPA_SAT_MASK(MASK_TO_FLOAT(msk[MSK_OFF(0, 0, mask_query, mask_key)]) * iscale, mask_sat);
                        }
                    #endif
#if HAS_QQ_BIAS && IS_PA_MIXED
                    // Speculative tree mask over the NEW keys: query and key_spec = key - past_len are new-token
                    // indices, ordered as openvino/reference/paged_attention.hpp builds it; qq_bias == 0 masks the pair.
                    if (qq_bias_num > 0 && key >= past_len && key < past_len + (int)spec_num) {
                        const int key_spec = key - past_len;
                        if (query >= 0 && query < (int)spec_num) {
    #if SG8 && defined(NEG_SG8) && NEG_SG8 == 8
                            // Negative control: the (query, key) pair read transposed.
                            const uint qq_off = cumulated_spec_num + (uint)key_spec * spec_num + (uint)query;
    #else
                            const uint qq_off = cumulated_spec_num + (uint)query * spec_num + (uint)key_spec;
    #endif
                            if (qq_bias[qq_off] == (QQ_BIAS_DATA_T)0)
                                s = -INFINITY;
                        }
                    }
#endif
#if IS_CAUSAL
                    if (!causal_block_clear) {
    #if SLIDING_WINDOW_SIZE
                        // Keys outside (query - SLIDING_WINDOW_SIZE, query] are dropped; a bottom-right-aligned
                        // mask shifts the whole window by (k - q).
        #if SG8 && defined(NEG_SG8) && NEG_SG8 == 9
                        // Negative control: the window starts one 16-key block late.
                        if (key > LOWER_RIGHT_SHIFT(query_position) ||
                            key <= LOWER_RIGHT_SHIFT(query_position - SLIDING_WINDOW_SIZE + DPAS_K)) {
        #else
                        if (key > LOWER_RIGHT_SHIFT(query_position) ||
                            key <= LOWER_RIGHT_SHIFT(query_position - SLIDING_WINDOW_SIZE)) {
        #endif
    #else
                        if (key > LOWER_RIGHT_SHIFT(query_position)) {
    #endif
    #if BIDIR_MASK
                            // ...unless the key is inside this query's own (bidirectional) image group. This can
                            // only un-mask, so the causal_block_clear skip stays sound: it proves the block is
                            // wholly INSIDE the causal+window region, where there is nothing to un-mask.
                            if (key < bidir_group_begin[qb] || key >= bidir_group_end[qb])
    #endif
                            s = -INFINITY;
                        }
                    }
#endif
                    S_tile[mb][qb][mm] = s;
                    lmax = fmax(lmax, s);
                }
            }

            const int query = sg_j0_kq + qb * SUBGROUP_SIZE + lane;
            __builtin_IB_atomic_max_local_f32(&S_max_slm[query], lmax);
        }

#if MAX_SPLIT_BARRIER
        // Split: the V prefetch is issued while the other subgroups reach the barrier.
        intel_work_group_barrier_arrive(CLK_LOCAL_MEM_FENCE);
#else
        barrier(CLK_LOCAL_MEM_FENCE);
#endif
#if PREFETCH_V
        // This tile's V, ahead of the softmax.
        FUNC_CALL(v_tile_prefetch)(V_b2d, VD_w_b2d, VD_h, VD_p, VD_x0, k0, (int)sg_ij);
#elif PREFETCH_V_L3
        FUNC_CALL(v_tile_prefetch_l3)(V, VD_p, k0, k, (int)sg_ij);
#elif PREFETCH_V_I8
        FUNC_CALL(v_i8_tile_prefetch)(V, VD_w, VD_h, VD_p, k0, (int)sg_ij);
#endif
#if MAX_SPLIT_BARRIER
        intel_work_group_barrier_wait(CLK_LOCAL_MEM_FENCE);
#endif
#if IS_PA_K_U4 && PA_CUR_KV_F16 && !SG8
        if (!from_cache && sg_i_sv == 0)
            FUNC_CALL(vc_prefetch)(Vc_b2d, VcD_w_b2d, VcD_h, VcD_p, VcD_x0, sg_j0_sv, dv, k0, k_chunk, past_len);
#endif

        #pragma unroll
        for (int qb = 0; qb < kq_query_blocks; ++qb) {
            const int query = sg_j0_kq + qb * SUBGROUP_SIZE + lane;
            const float m_new = S_max_slm[query];
            // A query with no valid key so far (causal/window/remainder masks, a fully masked row) has m_new
            // = -inf; unguarded rescaling would form -inf - -inf and poison S/A.
            const bool ok = isfinite(m_new);
#if MICRO_MATH
            // Raw QK maxima, subtracted before scaling; the default path stores scaled maxima, which
            // rounds both exp2 arguments differently ("Kernel flow" in the docs).
            const float a = ok ? native_exp2((S_max_tile[qb] - m_new) * scale) : 1.0f;
            float lsum = 0.0f;

            S_max_tile[qb] = ok ? m_new : S_max_tile[qb];
#else
            const float m_log2 = ok ? m_new * scale : 0.0f;
            const float a = ok ? native_exp2(S_max_tile[qb] - m_log2) : 1.0f;
            float lsum = 0.0f;

            S_max_tile[qb] = ok ? m_log2 : S_max_tile[qb];
#endif
            alpha[qb] = a;

            #pragma unroll
            for (int mb = 0; mb < kq_key_blocks; ++mb) {
#if MICRO_MATH
    #if SOFTMAX_BRANCHLESS
                // exp2 for every lane, then select (a ternary compiles to a branch per block). A !ok lane's
                // value (NaN or 0) is replaced by the select, so the result is the ternary's.
                float8 exp_tile = native_exp2((S_tile[mb][qb] - m_new) * scale);
                exp_tile = select((float8)0.0f, exp_tile, (int8)(ok ? -1 : 0));
    #else
                float8 exp_tile = ok ? native_exp2((S_tile[mb][qb] - m_new) * scale) : (float8)0.0f;
    #endif
                // Keys summed in order, across the two DPAS row blocks of each 16-key tile too.
                #pragma unroll
                for (int mm = 0; mm < DPAS_ROWS; ++mm)
                    lsum += exp_tile[mm];
#else
    #if SOFTMAX_BRANCHLESS
                float8 exp_tile = SDPA_SOFTMAX_EXP(S_tile[mb][qb] * scale - m_log2);
                exp_tile = select((float8)0.0f, exp_tile, (int8)(ok ? -1 : 0));
    #else
                float8 exp_tile = ok ? SDPA_SOFTMAX_EXP(S_tile[mb][qb] * scale - m_log2) : (float8)0.0f;
    #endif
                lsum += exp_tile[0] + exp_tile[1] + exp_tile[2] + exp_tile[3]
                      + exp_tile[4] + exp_tile[5] + exp_tile[6] + exp_tile[7];
#endif

                const int key = sg_i0_kq + mb * 8;
                const int key_block = key / DPAS_K;
                const int key_lane = key - key_block * DPAS_K;
                const int s_half_offset = (key_block * kq_wg_tile_queries + query) * DPAS_K + key_lane;
#if SG8 && defined(NEG_SG8) && NEG_SG8 == 3
                // Negative control: swap the two keys packed in every dword of the S_slm row.
                uint4 p_pack = as_uint4(PACK_SOFTMAX8(exp_tile));
                p_pack = (p_pack << 16) | (p_pack >> 16);
                vstore4(p_pack, 0, &S_slm[s_half_offset >> 1]);
#else
                vstore4(as_uint4(PACK_SOFTMAX8(exp_tile)), 0, &S_slm[s_half_offset >> 1]);
#endif
            }
#if MICRO_MATH
            if (!first)
                S_sum_tile[qb] *= a;
            S_sum_tile[qb] += lsum;
#else
            S_sum_tile[qb] = a * S_sum_tile[qb] + lsum;
#endif
        }

        if (last) {
            #pragma unroll
            for (int qb = 0; qb < kq_query_blocks; ++qb) {
                const int query = sg_j0_kq + qb * SUBGROUP_SIZE + lane;
                S_sum_slm[query * kq_sg_per_wg_keys + sg_i_kq] = S_sum_tile[qb];
            }
        }

        intel_work_group_barrier_arrive(CLK_LOCAL_MEM_FENCE);

#if SV_HAS_OOB_SUBGROUPS
        if (!first && sv_active) {
#else
        if (!first) {
#endif
            #pragma unroll
            for (int r = 0; r < sv_score_blocks; ++r) {
                float8 av;
                const int rel_query = sg_i0_sv + r * 8 - sg_j0_kq;
                const int alpha_qb = rel_query / SUBGROUP_SIZE;
                const int alpha_lane0 = rel_query - alpha_qb * SUBGROUP_SIZE;
                // alpha_qb is a RUNTIME value (from sg_ij), and a runtime-indexed private array moves to
                // scratch, so select the element with a constant-length chain ("Kernel flow" in the docs).
                float alpha_sel = alpha[0];
                #pragma unroll
                for (int t = 1; t < kq_query_blocks; ++t)
                    alpha_sel = (t == alpha_qb) ? alpha[t] : alpha_sel;
                #pragma unroll
                for (int rr = 0; rr < 8; ++rr)
                    av[rr] = sub_group_broadcast(alpha_sel, alpha_lane0 + rr);
                #pragma unroll
                for (int cd = 0; cd < sv_value_blocks; ++cd)
                    A_tile[r][cd] *= av;
            }
        }

        intel_work_group_barrier_wait(CLK_LOCAL_MEM_FENCE);

#if SV_HAS_OOB_SUBGROUPS
        // Subgroups whose value columns all lie past V_HEAD_SIZE own no output: skip V loads, SLM reads and DPAS.
        if (sv_active) {
#endif
#if MICRO_MATH
        // Each key tile's S*V starts at zero and is added after the DPAS loop, which rounds
        // differently from accumulating into A_tile.
        float8 A_tile1[sv_score_blocks][sv_value_blocks];
        #pragma unroll
        for (int r = 0; r < sv_score_blocks; ++r)
            #pragma unroll
            for (int cd = 0; cd < sv_value_blocks; ++cd)
                A_tile1[r][cd] = (float8)0.0f;
#endif

        #if USE_2D_BLOCK_IO_V_I8
            // Declared outside the cp loop because one read serves two consecutive cp blocks (see below).
            uint vt[8 * sv_value_blocks];
        #elif V_TRANSPOSED && KV_COMP_PER_CHANNEL
            // v_t_i8_read(): the same, one read per value block (i8) or 32-column window (4-bit).
            uint vt[8 * V_T_READS];
        #elif USE_2D_BLOCK_IO_V_U4
            // The same for v_u4_read(), one read per value-block pair.
            uint vt[8 * ((sv_value_blocks + 1) / 2)];
        #endif
        #if V_TRANSPOSED && !KV_COMP_PER_CHANNEL
            // v_tile_t(): per value block, the dword below a shifted row's next cp block.
            uint vt_carry[sv_value_blocks];
        #endif
#if SG8 && defined(SG8_SV_UNROLL)
        // Partial unroll (the host's SG8_SV_UNROLL), as the KQ depth loop.
        __attribute__((opencl_unroll_hint(SG8_SV_UNROLL)))
#else
        #pragma unroll
#endif
        for (int cp = 0; cp < sv_key_blocks; ++cp) {
#if IS_PA_K_U4 && PA_CUR_KV_F16 && !SG8
            // Exact chunks can end before the fixed S*V tile: skip whole blocks past k_chunk (zero scores) with
            // their SLM/V loads, dequant and DPAS. Uniform; the barriers stay outside. Not on SG8 (the skip makes the
            // loaded-ahead V of the unrolled loop spill): there blocks past k_chunk read in-bounds V and add 0.
            if (cp * DPAS_K >= k_chunk)
                continue;
#elif CAUSAL_TILE_SKIP && IS_CAUSAL
            // Every score of this block is exactly 0 (a masked key) for this subgroup's rows: skip its S_slm / V reads
            // and DPAS. Uniform; the barriers stay outside. Causal only: a non-causal stage takes CAUSAL_TILE_SKIP for
            // its KQ branch alone (add_prefill_pipeline_jit()).
            if (k0 + cp * DPAS_K >= min(k_tile_end, sv_sg_causal_k))
                continue;
#endif
            #if USE_2D_BLOCK_IO_V_I8
                // Issued ahead of the pA (S_slm) reads; one read serves two cp blocks (cp is an unroll
                // constant, so the selection folds).
                    const bool vt_do_read = ((cp & 1) == 0);
                    const int vt_half = (cp & 1) * 4;
                if (vt_do_read)
                    FUNC_CALL(v_i8_read)(vt, V, VD_w, VD_h, VD_p, sg_j0_sv, k0, cp);
            #elif USE_2D_BLOCK_IO_V_U4
                const int vt_half = (cp & 1) * 4;
                if ((cp & 1) == 0)
                    FUNC_CALL(v_u4_read)(vt, V, VD_w, VD_h, VD_p, sg_j0_sv, k0, cp);
            #elif V_TRANSPOSED && KV_COMP_PER_CHANNEL
                const int vt_half = (cp & 1) * 4;
                if ((cp & 1) == 0)
                    FUNC_CALL(v_t_i8_read)(vt, V, ldvt, k0, cp, k, dv, sg_j0_sv, lane, vt_2d, vt_shift, VT_b2d, VT_w, VT_p, VT_x0);
            #endif

            DPAS_A_T pA[sv_score_blocks];
            #pragma unroll
            for (int r = 0; r < sv_score_blocks; ++r) {
                const int query0 = sg_i0_sv + r * 8;
#if SG8
                // A operand of the S*V DPAS: component i = query query0 + i, lane l = the dword of keys (2l, 2l+1) of
                // this cp block. An S_slm row is DPAS_K halves = 8 dwords = one SG8 block-read row, so the 8 rows are
                // consecutive and one 8-row dword block read is the whole operand.
    #if defined(NEG_SG8) && NEG_SG8 == 2
                // Negative control: transposed (lane = query row, component = dword).
                pA[r] = as_int8(vload8(0, (local uint *)&S_slm[(((cp * kq_wg_tile_queries + query0) * DPAS_K) >> 1) + lane * 8]));
    #else
                pA[r] = as_int8(intel_sub_group_block_read8(
                    (local uint *)&S_slm[((cp * kq_wg_tile_queries + query0) * DPAS_K) >> 1]));
    #endif
#else
                pA[r] = as_short8(intel_sub_group_block_read_us8(
                    (local void *)&S_slm[((cp * kq_wg_tile_queries + query0) * DPAS_K) >> 1]));
#endif
            }

            #if USE_2D_BLOCK_IO_V_I8 && !KV_COMP_PER_CHANNEL
                const half vzb_c = FUNC_CALL(v_i8_comp_fold)(OPTIONAL_SHAPE_INFO_TENSOR pA, V_scales, V_zp, v_comp_base,
                                                             k0, cp, k, lane);
            #elif IS_PA_KV_COMPRESSED && IS_PA_MIXED
                // Cache tiles only: a PA_CUR_KV_F16 tile reads plain f16 Vc, so v_zp_c stays 0.
    #if SG8
                // The zps of keys (2 lane, 2 lane + 1).
                half2 v_zp_c = (half2)0.0h;
    #else
                half v_zp_c = (half)0.0f;
    #endif
                if (from_cache)
                    v_zp_c = FUNC_CALL(pa_v_comp_fold)(pA, V, v_blk[cp], k0, cp, k, b0_kv, lane);
            #endif

            int8 vb[sv_value_blocks];
            #if IS_PA_MIXED
            if (from_cache) {
                // A cp block is DPAS_K (== PAGED_ATTENTION_BLOCK_SIZE, asserted in sdpa_ocl_config.cl) keys
                // starting at a multiple of kq_wg_tile_keys, i.e. exactly one cache page.
                const int cp_key0 = k0 + cp * DPAS_K;
                const size_t v_page_base = PA_V_PAGE_OFF(v_blk[cp], b0_kv);
                #if IS_PA_KV_COMPRESSED
                    // Compressed V page: the scale is already folded into pA, so only the per-key zp
                    // subtraction happens here.
                    #if USE_2D_BLOCK_IO_V_PA_I8
                    uint vt_pa[8 * sv_value_blocks];
                    half4 vzp4[4];
                    FUNC_CALL(pa_v_tile_q_b2d)(vb, vt_pa, vzp4, V, v_page_base, cp_key0, k, dv, sg_j0_sv, v_zp_c);
                    #elif USE_1D_BLOCK_IO_V_PA_U4
                    uchar16 v_pg[PA_PAGE_READS(PA_V_ROW_ELEMS)];
                    FUNC_CALL(pa_v_tile_u4_1d)(vb, v_pg, V, v_page_base, dv, sg_j0_sv, lane, v_zp_c);
                    #else
                    FUNC_CALL(pa_v_tile_q_gather)(vb, V, v_page_base, cp_key0, k, dv, sg_j0_sv, lane, (int)lane, v_zp_c);
                    #endif
                #elif USE_2D_BLOCK_IO_V_PA
                    FUNC_CALL(pa_v_tile_b2d16)(vb, V, v_page_base, cp_key0, k, dv, sg_j0_sv);
                #else
                    FUNC_CALL(pa_v_tile_gather)(vb, V, v_page_base, cp_key0, k, dv, sg_j0_sv, lane);
                #endif
            }
            #if PA_CUR_KV_F16
            else {
                #if SG8
                FUNC_CALL(vc_tile_gather)(vb, (const __global ushort *)Vc, ldv, k0, cp, k, past_len, dv, sg_j0_sv, (int)lane);
                #else
                FUNC_CALL(v_tile_b2d16)(vb, Vc_b2d, VcD_w_b2d, VcD_h, VcD_p, VcD_x0, sg_j0_sv, k0, cp, past_len);
                #endif
            }
            #endif
            #elif V_TRANSPOSED
              #if PLAIN_KV_U4
                FUNC_CALL(v_u4_dequant)(vb, vt, vt_half, v_zp_ch, sg_j0_sv);
              #elif KV_COMP_PER_CHANNEL
                FUNC_CALL(v_i8_dequant_ch)(vb, vt, vt_half, v_zp_ch);
              #else
                FUNC_CALL(v_tile_t)(vb, vt_carry, V, ldvt, k0, cp, k, dv, sg_j0_sv, lane, vt_2d, vt_shift, VT_b2d, VT_w, VT_p, VT_x0);
              #endif
            #elif USE_2D_BLOCK_IO_V_I8
                // The paired read above gives a 32-key x 16-value tile (lane = value, 4 keys per
                // uint); this cp block uses the 4 uints at vt_half.
              #if KV_COMP_PER_CHANNEL
                FUNC_CALL(v_i8_dequant_ch)(vb, vt, vt_half, v_zp_ch);
              #else
                half4 zpb4[4];
                FUNC_CALL(v_i8_dequant)(vb, zpb4, vt, vt_half, vzb_c);
              #endif
            #elif USE_2D_BLOCK_IO_V_U4
                FUNC_CALL(v_u4_dequant)(vb, vt, vt_half, v_zp_ch, sg_j0_sv);
            #elif USE_2D_BLOCK_IO_KV
              #if WIDE_V_READS
                // Value blocks cd and cd + 1 in one read, block-major, i.e. vb[cd] then vb[cd + 1].
                #pragma unroll
                for (int cd = 0; cd < sv_value_blocks; cd += 2)
                    intel_sub_group_2d_block_read_transform_16b_16r16x2c(
                        (global void *)V_b2d, VD_w_b2d, VD_h, VD_p,
                        (int2)(VD_x0 + sg_j0_sv + cd * SUBGROUP_SIZE, k0 + cp * DPAS_K), (private uint *)&vb[cd]);
              #else
                FUNC_CALL(v_tile_b2d16)(vb, V_b2d, VD_w_b2d, VD_h, VD_p, VD_x0, sg_j0_sv, k0, cp, 0);
              #endif
            #else
        #if KV_COMP_PER_CHANNEL
                FUNC_CALL(v_tile_gather_ch)(vb, V, ldv, v_zp_ch, k0, cp, k, dv, sg_j0_sv, (int)lane);
        #elif defined(KV_COMPRESSED)
                FUNC_CALL(v_tile_gather)(OPTIONAL_SHAPE_INFO_TENSOR vb, V, ldv, V_scales, V_zp, b1_v, b0_kv, k0, cp, k, dv,
                                         sg_j0_sv, lane);
        #else
                FUNC_CALL(v_tile_gather)(OPTIONAL_SHAPE_INFO_TENSOR vb, V, ldv, k0, cp, k, dv, sg_j0_sv, lane);
        #endif
            #endif

            #pragma unroll
            for (int r = 0; r < sv_score_blocks; ++r)
                #pragma unroll
                for (int cd = 0; cd < sv_value_blocks; ++cd)
#if MICRO_MATH
                    A_tile1[r][cd] = DPAS_MAD_K16(pA[r], vb[cd], A_tile1[r][cd]);
#else
                    A_tile[r][cd] = DPAS_MAD_K16(pA[r], vb[cd], A_tile[r][cd]);
#endif
        }
#if MICRO_MATH
        #pragma unroll
        for (int r = 0; r < sv_score_blocks; ++r)
            #pragma unroll
            for (int cd = 0; cd < sv_value_blocks; ++cd)
                A_tile[r][cd] += A_tile1[r][cd];
#endif
#if SV_HAS_OOB_SUBGROUPS
        }
#endif
#if PA_CUR_KV_F16
        k0 += k_chunk;
#endif
    }

#if SV_HAS_OOB_SUBGROUPS
    if (!sv_active)
        return;
#endif

    #pragma unroll
    for (int r = 0; r < sv_score_blocks; ++r) {
        float8 inv_l;
        #pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            const int query = sg_i0_sv + r * 8 + rr;
            float l = S_sum_slm[query * kq_sg_per_wg_keys + 0];
            #pragma unroll
            for (int p = 1; p < kq_sg_per_wg_keys; ++p)
                l += S_sum_slm[query * kq_sg_per_wg_keys + p];
            inv_l[rr] = (l > 0.0f) ? native_recip(l) : 0.0f;
        }
        #pragma unroll
        for (int cd = 0; cd < sv_value_blocks; ++cd)
            A_tile[r][cd] *= inv_l;
#if KV_COMP_PER_CHANNEL
        // The per-channel V scale of this lane's column (the V reads subtracted only the zp).
        #pragma unroll
        for (int cd = 0; cd < sv_value_blocks; ++cd)
            A_tile[r][cd] *= v_sc_ch[cd];
#endif
    }

#if GQA_DECODE
    if (get_num_groups(0) > 1) {
        // Partition results in the layout of the sdpa_opt finalization stage, per output row (head) of the one query:
        // the output normalized within the partition [B, H, 1, P, V_HEAD_SIZE], its softmax sum and its maximum in
        // natural-log units [B, H, 1, P].
        const int parts = get_num_groups(0);
        const size_t head0 = b1 * get_num_groups(1) * KV_GROUP_SIZE + b0;
#if USE_2D_BLOCK_IO_A
        // This partition's rows: the heads of the group, a head's partitions apart.
        global float *T = tmp_out + (head0 * parts + kv_part) * V_HEAD_SIZE;
        const int TD_w = dv * (int)sizeof(float), TD_h = rows, TD_p = parts * V_HEAD_SIZE * (int)sizeof(float);
#endif
        #pragma unroll
        for (int r = 0; r < sv_score_blocks; ++r) {
            #pragma unroll
            for (int cd = 0; cd < sv_value_blocks; ++cd) {
                float8 out = A_tile[r][cd];
                const int col = sg_j0_sv + cd * SUBGROUP_SIZE + lane;
                const int row = sg_i0_sv + r * 8;
#if USE_2D_BLOCK_IO_A
                intel_sub_group_2d_block_write_32b_8r16x1c((global void *)T, TD_w, TD_h, TD_p, (int2)(sg_j0_sv + cd * SUBGROUP_SIZE, row),
                                                           (private uint *)&out);
#else
                #pragma unroll
                for (int rr = 0; rr < 8; ++rr) {
                    if (row + rr < rows && col < dv)
                        tmp_out[((head0 + row + rr) * parts + kv_part) * V_HEAD_SIZE + col] = out[rr];
                }
#endif
            }
        }
        if (sg_ij == 0) {
            for (int row = lane; row < rows; row += SUBGROUP_SIZE) {
                float l = 0.0f;
                for (int p = 0; p < kq_sg_per_wg_keys; ++p)
                    l += S_sum_slm[row * kq_sg_per_wg_keys + p];
                exp_sums[(head0 + row) * parts + kv_part] = l;
                max_logits[(head0 + row) * parts + kv_part] = S_max_slm[row] * scale * M_LN2_F;
            }
        }
        return;
    }
#endif

#if PLAIN_V_U4_PERMUTED
    // Lane L of value block cd holds column V_COMP_COLUMN(sg_j0_sv, cd, L), every other column of a 32-column window.
    #pragma unroll
    for (int r = 0; r < sv_score_blocks; ++r) {
        #pragma unroll
        for (int cd = 0; cd < sv_value_blocks; ++cd) {
            const DT_OUT8_T out = ACC_TO_OUT8(A_tile[r][cd]);
            const int out_col = V_COMP_COLUMN(sg_j0_sv, cd, lane);
            const int row = wg_j0 + sg_i0_sv + r * 8;
            #pragma unroll
            for (int rr = 0; rr < 8; ++rr) {
                if (row + rr < rows && out_col < dv)
                    A[(size_t)(row + rr) * lda + out_col] = out[rr];
            }
        }
    }
#else
    #pragma unroll
    for (int r = 0; r < sv_score_blocks; ++r) {
        #pragma unroll
        for (int cd = 0; cd < sv_value_blocks; ++cd) {
            DT_OUT8_T out = ACC_TO_OUT8(A_tile[r][cd]);
            const int col = sg_j0_sv + cd * SUBGROUP_SIZE;
            const int row = wg_j0 + sg_i0_sv + r * 8;
#if USE_2D_BLOCK_IO_A
            if (row + 7 < rows && col + SUBGROUP_SIZE <= dv) {
                intel_sub_group_2d_block_write_16b_8r16x1c(
                    (global void *)A, AD_w, AD_h, AD_p,
                    (int2)(col, row),
                    (private ushort *)&out);
            } else {
#endif
                #pragma unroll
                for (int rr = 0; rr < 8; ++rr) {
                    const int out_row = row + rr;
                    const int out_col = col + lane;
                    if (out_row < rows && out_col < dv)
                        A[(size_t)out_row * lda + out_col] = out[rr];
                }
#if USE_2D_BLOCK_IO_A
            }
#endif
        }
    }
#endif
}
#endif  // HPG_PA_PREFILL
