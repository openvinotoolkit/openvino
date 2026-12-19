// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#ifndef XATTN_META_STRIDE
#    define XATTN_META_SUBSEQ_Q_BEGIN  0
#    define XATTN_META_SUBSEQ_Q_LEN    1
#    define XATTN_META_M               2
#    define XATTN_META_N               3
#    define XATTN_META_Q_STRIDE_PAD    4
#    define XATTN_META_N_KQ_GROUPS     5
#    define XATTN_META_Q_BLOCK_PAD     6
#    define XATTN_META_K_BLOCK_PAD     7
#    define XATTN_META_CAUSAL_START    8
#    define XATTN_META_Q_START_STRIDED 9
#    define XATTN_META_BUF_OFF_KQ_MAX  10
#    define XATTN_META_BUF_OFF_EXP_SUM 11
#    define XATTN_META_BUF_OFF_MASK    12
#    define XATTN_META_BUF_OFF_MASK_WG 13
#    define XATTN_META_BLOCK_IDX_BEGIN 14
#    define XATTN_META_WG_OFFSET       15
#    define XATTN_META_THRESH          16  // xattention_threshold of this subsequence, stored as float bits
#    define XATTN_META_STRIDE          17
#endif
