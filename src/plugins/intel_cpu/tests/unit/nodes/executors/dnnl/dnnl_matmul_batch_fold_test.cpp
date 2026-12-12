// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "nodes/executors/dnnl/dnnl_matmul_batch_fold.hpp"

#include <gtest/gtest.h>

#include <common/memory_desc.hpp>
#include <cstddef>
#include <oneapi/dnnl/dnnl.hpp>
#include <string>
#include <vector>

using namespace ov::intel_cpu;
using dnnl::memory;

namespace {

memory::dims denseStrides(const memory::dims& dims) {
    memory::dims strides(dims.size(), 1);
    for (size_t i = dims.size() - 1; i > 0; --i) {
        strides[i - 1] = strides[i] * dims[i];
    }
    return strides;
}

memory::desc plain(const memory::dims& dims, const memory::dims& strides = {}) {
    return {dims, memory::data_type::f32, strides.empty() ? denseStrides(dims) : strides};
}

memory::desc withOffset(memory::desc md, const memory::dim offset) {
    md.get()->offset0 = offset;
    return md;
}

struct FoldCase {
    std::string name;
    memory::desc src, wei, dst;
    bool transposeA = false;
    // expected folded descriptors; no fold is expected when src3 is a default (zero) descriptor
    memory::desc src3, wei3, dst3;
};

// Same memory layout: dims, data type, offset, and the strides of the dims that address memory (a size-1 dim's
// stride is never used).
void expectSameLayout(const memory::desc& actual, const memory::desc& expected) {
    ASSERT_EQ(actual.get_dims(), expected.get_dims());
    EXPECT_EQ(actual.get_data_type(), expected.get_data_type());
    EXPECT_EQ(actual.get()->offset0, expected.get()->offset0);
    const auto dims = actual.get_dims();
    const auto actualStrides = actual.get_strides();
    const auto expectedStrides = expected.get_strides();
    for (size_t i = 0; i < dims.size(); ++i) {
        if (dims[i] != 1) {
            EXPECT_EQ(actualStrides[i], expectedStrides[i]) << "dim " << i;
        }
    }
}

class MatMulBatchFoldTest : public ::testing::TestWithParam<FoldCase> {};

TEST_P(MatMulBatchFoldTest, Fold) {
    const auto& c = GetParam();
    const auto fold = foldMatMulBatchDims(c.src, c.wei, c.dst, c.transposeA);
    if (c.src3.is_zero()) {
        EXPECT_FALSE(fold.has_value());
        return;
    }
    ASSERT_TRUE(fold.has_value());
    expectSameLayout(fold->src, c.src3);
    expectSameLayout(fold->wei, c.wei3);
    expectSameLayout(fold->dst, c.dst3);
}

// clang-format off
const std::vector<FoldCase> cases = {
    // grouped-query attention, P x V: [B, Hk, G, M, K] x [B, Hk, 1, K, N]
    {"gqa_rank5", plain({1, 2, 4, 24, 32}), plain({1, 2, 1, 32, 40}), plain({1, 2, 4, 24, 40}), false,
     plain({2, 96, 32}), plain({2, 32, 40}), plain({2, 96, 40})},
    // grouped-query attention, Q x K^T with the key stored [S, D]
    {"gqa_rank5_transposed_b", plain({1, 2, 4, 24, 32}), plain({1, 2, 1, 40, 32}), plain({1, 2, 4, 24, 40}), false,
     plain({2, 96, 32}), plain({2, 40, 32}), plain({2, 96, 40})},
    {"gqa_rank4", plain({2, 4, 24, 32}), plain({2, 1, 32, 40}), plain({2, 4, 24, 40}), false,
     plain({2, 96, 32}), plain({2, 32, 40}), plain({2, 96, 40})},
    {"gqa_rank6", plain({1, 1, 2, 4, 24, 32}), plain({1, 1, 2, 1, 32, 40}), plain({1, 1, 2, 4, 24, 40}), false,
     plain({2, 96, 32}), plain({2, 32, 40}), plain({2, 96, 40})},
    {"gqa_decode", plain({1, 2, 4, 1, 32}), plain({1, 2, 1, 32, 40}), plain({1, 2, 4, 1, 40}), false,
     plain({2, 4, 32}), plain({2, 32, 40}), plain({2, 4, 40})},
    {"gqa_size1_axes_between", plain({1, 2, 1, 4, 24, 32}), plain({1, 2, 1, 1, 32, 40}), plain({1, 2, 1, 4, 24, 40}), false, plain({2, 96, 32}), plain({2, 32, 40}), plain({2, 96, 40})},
    {"equal_rank5", plain({2, 3, 4, 24, 32}), plain({2, 3, 4, 32, 40}), plain({2, 3, 4, 24, 40}), false,
     plain({24, 24, 32}), plain({24, 32, 40}), plain({24, 24, 40})},
    {"weights_only_rank5", plain({1, 1, 1, 24, 32}), plain({2, 3, 4, 32, 40}), plain({2, 3, 4, 24, 40}), false,
     plain({1, 24, 32}), plain({24, 32, 40}), plain({24, 24, 40})},
    // src [1, G] x weights [B, 1]: G folds into M, B stays a batch that src broadcasts
    {"cross_broadcast", plain({1, 4, 24, 32}), plain({3, 1, 32, 40}), plain({3, 4, 24, 40}), false,
     plain({1, 96, 32}), plain({3, 32, 40}), plain({3, 96, 40})},
    // rows padded to 48 elements (K = 32): M keeps its stride, and the group still steps over exactly M rows
    {"padded_k_rows", plain({1, 2, 4, 24, 32}, {2 * 4 * 24 * 48, 4 * 24 * 48, 24 * 48, 48, 1}),
     plain({1, 2, 1, 32, 40}), plain({1, 2, 4, 24, 40}), false,
     plain({2, 96, 32}, {4 * 24 * 48, 48, 1}), plain({2, 32, 40}), plain({2, 96, 40})},
    // weights that broadcast over the whole src batch, when the batch cannot fold into M, merge it into one batch dim:
    // src stored transposed ([..., K, M]), or each matrix padded (stride 800 > 24 * 32, a gap before M; the batch dim
    // keeps stride 800)
    {"transposed_a_whole_batch", plain({2, 3, 4, 32, 24}), plain({1, 1, 1, 32, 40}), plain({2, 3, 4, 24, 40}), true,
     plain({24, 32, 24}), plain({1, 32, 40}), plain({24, 24, 40})},
    {"gap_whole_batch", plain({2, 3, 4, 24, 32}, {3 * 4 * 800, 4 * 800, 800, 32, 1}), plain({1, 1, 1, 32, 40}),
     plain({2, 3, 4, 24, 40}), false, plain({24, 24, 32}, {800, 32, 1}), plain({1, 32, 40}), plain({24, 24, 40})},

    // a view into a larger buffer keeps its offset
    {"offset_view", withOffset(plain({1, 2, 4, 24, 32}), 2 * 4 * 24 * 32), plain({1, 2, 1, 32, 40}),
     withOffset(plain({1, 2, 4, 24, 40}), 7), false,
     withOffset(plain({2, 96, 32}), 2 * 4 * 24 * 32), plain({2, 32, 40}), withOffset(plain({2, 96, 40}), 7)},

    // nothing to do: oneDNN takes these as they are
    {"no_churn_rank3", plain({8, 24, 32}), plain({8, 32, 40}), plain({8, 24, 40}), false, {}, {}, {}},
    {"no_churn_rank4_equal", plain({2, 4, 24, 32}), plain({2, 4, 32, 40}), plain({2, 4, 24, 40}), false,
     {}, {}, {}},
    {"no_churn_rank4_weights_broadcast", plain({1, 8, 24, 32}), plain({1, 1, 32, 40}), plain({1, 8, 24, 40}), false, {}, {}, {}},

    // not foldable without a copy
    {"transposed_a", plain({2, 4, 32, 24}), plain({2, 1, 32, 40}), plain({2, 4, 24, 40}), true, {}, {}, {}},
    {"leading_weights_broadcast", plain({2, 4, 24, 32}), plain({1, 4, 32, 40}), plain({2, 4, 24, 40}), false,
     {}, {}, {}},
    {"gap_between_group_and_m", plain({1, 2, 4, 24, 32}, {2 * 4 * 800, 4 * 800, 800, 32, 1}),
     plain({1, 2, 1, 32, 40}), plain({1, 2, 4, 24, 40}), false, {}, {}, {}},
    {"zero_dim", plain({1, 2, 4, 0, 32}), plain({1, 2, 1, 32, 40}), plain({1, 2, 4, 0, 40}), false, {}, {}, {}},
    {"rank_mismatch", plain({2, 4, 24, 32}), plain({4, 32, 40}), plain({2, 4, 24, 40}), false, {}, {}, {}},
};
// clang-format on

INSTANTIATE_TEST_SUITE_P(smoke_MatMulBatchFold,
                         MatMulBatchFoldTest,
                         ::testing::ValuesIn(cases),
                         [](const ::testing::TestParamInfo<FoldCase>& info) {
                             return info.param.name;
                         });

}  // namespace
