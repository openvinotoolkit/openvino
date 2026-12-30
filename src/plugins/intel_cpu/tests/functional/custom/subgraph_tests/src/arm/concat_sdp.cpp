// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#include "custom/subgraph_tests/src/classes/concat_sdp.hpp"

#include <algorithm>

namespace ov {
namespace test {
namespace {

const std::vector<std::vector<InputShape>> inputShapes = {
    // greedy search
    {
        {{1, 8, -1, 64}, {{1, 8, 10, 64}, {1, 8, 1, 64}, {1, 8, 1, 64}, {1, 8, 20, 64}, {1, 8, 1, 64}}},
        {{1, 8, -1, 64}, {{1, 8, 0, 64}, {1, 8, 10, 64}, {1, 8, 11, 64}, {1, 8, 12, 64}, {1, 8, 32, 64}}},
    },
    // beam search
    {
        {{-1, 8, -1, 64}, {{4, 8, 10, 64}, {4, 8, 1, 64}, {4, 8, 1, 64}, {4, 8, 1, 64}, {4, 8, 1, 64}}},
        {{-1, 8, -1, 64}, {{4, 8, 0, 64}, {4, 8, 10, 64}, {4, 8, 11, 64}, {4, 8, 12, 64}, {4, 8, 13, 64}}},
    },
    // big batch
    {
        {{-1, 8, -1, 64}, {{129, 8, 10, 64}, {129, 8, 1, 64}, {129, 8, 1, 64}, {129, 8, 1, 64}, {129, 8, 1, 64}}},
        {{-1, 8, -1, 64}, {{129, 8, 0, 64}, {129, 8, 10, 64}, {129, 8, 11, 64}, {129, 8, 12, 64}, {129, 8, 13, 64}}},
    },
};

const ov::AnyMap cfg_none{};
const ov::AnyMap cfg_u8_sym{
    {"KEY_CACHE_PRECISION", "u8"},
    {"VALUE_CACHE_PRECISION", "u8"},
};
// key and value caches with different precisions, checked against direct SDPA on the template plugin
const ov::AnyMap cfg_u8_key{
    {"KEY_CACHE_PRECISION", "u8"},
    {"VALUE_CACHE_PRECISION", "f16"},
    {TEMPLATE_SDPA_REFERENCE, true},
};
const ov::AnyMap cfg_u8_value{
    {"KEY_CACHE_PRECISION", "f16"},
    {"VALUE_CACHE_PRECISION", "u8"},
    {TEMPLATE_SDPA_REFERENCE, true},
};

INSTANTIATE_TEST_SUITE_P(smoke_ConcatSDPTest,
                         ConcatSDPTest,
                         ::testing::Combine(::testing::Values(ElementType::f16),
                                            ::testing::ValuesIn(inputShapes),
                                            ::testing::Values(cfg_none, cfg_u8_sym, cfg_u8_key, cfg_u8_value),
                                            ::testing::Values(true, false),
                                            ::testing::Values<int64_t>(8),
                                            ::testing::Values<int64_t>(8)),
                         ConcatSDPTest::getTestCaseName);

// Shifts q and k apart so that every attention score is far below zero. The f16 softmax must still pick the
// row max from the scores; seeding it with 0 made exp() underflow and the attention output NaN.
class ConcatSDPNegativeScoresTest : public ConcatSDPTest {
protected:
    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        ConcatSDPTest::generate_inputs(targetInputStaticShapes);
        const auto& params = function->get_parameters();
        shift(inputs.at(params[0]), 2.0F);   // q
        shift(inputs.at(params[1]), -2.0F);  // k
        shift(inputs.at(params[3]), -2.0F);  // past k
    }

private:
    static void shift(ov::Tensor& tensor, float delta) {
        auto* data = tensor.data<ov::float16>();
        for (size_t i = 0; i < tensor.get_size(); ++i) {
            data[i] = ov::float16(static_cast<float>(data[i]) + delta);
        }
    }
};

TEST_P(ConcatSDPNegativeScoresTest, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    run();
}

INSTANTIATE_TEST_SUITE_P(smoke_ConcatSDPNegativeScoresTest,
                         ConcatSDPNegativeScoresTest,
                         ::testing::Combine(::testing::Values(ElementType::f16),
                                            ::testing::Values(inputShapes[0]),
                                            ::testing::Values(cfg_none, cfg_u8_sym),
                                            ::testing::Values(false),
                                            ::testing::Values<int64_t>(8),
                                            ::testing::Values<int64_t>(8, 2)),
                         ConcatSDPTest::getTestCaseName);

#if defined(OPENVINO_ARCH_ARM64)
// Beam search on an f16 cache where every f16 score overflows to -inf, so the node recomputes the output in f32
// from the cache. The decode step swaps the beams: with q.k = 512 * k0, the cached row wins over the new one only
// when its first key coordinate is above -384. Batch 0 must read batch 1's row and return the new value 5; batch 1
// must read batch 0's row and return its cached value 1. Reading each batch's own rows returns 1 and 7.
class ConcatSDPBeamOverflowTest : public ConcatSDPTest {
protected:
    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        ConcatSDPTest::generate_inputs(targetInputStaticShapes);
        const bool prefill = m_iter == 1;
        const float q0 = prefill ? 0.0F : 512.0F;
        const float k0[2] = {prefill ? -256.0F : -384.0F, prefill ? -512.0F : -384.0F};
        const float v[2] = {prefill ? 1.0F : 5.0F, prefill ? 3.0F : 7.0F};
        const auto& params = function->get_parameters();
        auto& q = inputs.at(params[0]);
        const auto& shape = q.get_shape();  // [2, H, 1, S] for q, k and v
        const size_t row_len = shape[3];
        const size_t rows_per_batch = shape[1] * shape[2];
        auto* q_data = q.data<ov::float16>();
        auto* k_data = inputs.at(params[1]).data<ov::float16>();
        auto* v_data = inputs.at(params[2]).data<ov::float16>();
        for (size_t b = 0; b < 2; ++b) {
            for (size_t r = 0; r < rows_per_batch; ++r) {
                const size_t off = (b * rows_per_batch + r) * row_len;
                std::fill_n(q_data + off, row_len, ov::float16(0.0F));
                std::fill_n(k_data + off, row_len, ov::float16(0.0F));
                std::fill_n(v_data + off, row_len, ov::float16(v[b]));
                q_data[off] = ov::float16(q0);
                k_data[off] = ov::float16(k0[b]);
            }
        }
        auto* beam_idx = inputs.at(params[5]).data<int32_t>();
        beam_idx[0] = prefill ? 0 : 1;
        beam_idx[1] = prefill ? 1 : 0;
    }

    void run() override {
        auto ref_config = configuration;
        ref_config[ov::hint::inference_precision.name()] = ov::element::f32;
        const auto expected = run_test(functionRefs, ref_config);
        const auto actual = run_test(function, configuration);
        for (size_t i = 0; i < actual.size(); ++i) {
            compare(expected[i], actual[i]);
        }
        // The subgraph adds 1 to the attention output.
        const auto& out = actual.back()[0];
        const auto* out_data = out.data<ov::float16>();
        EXPECT_EQ(static_cast<float>(out_data[0]), 6.0F);
        EXPECT_EQ(static_cast<float>(out_data[out.get_size() / 2]), 2.0F);
    }
};

TEST_P(ConcatSDPBeamOverflowTest, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    run();
}

const std::vector<InputShape> beam_overflow_shapes = {
    {{-1, 8, -1, 64}, {{2, 8, 1, 64}, {2, 8, 1, 64}}},
    {{-1, 8, -1, 64}, {{2, 8, 0, 64}, {2, 8, 1, 64}}},
};

INSTANTIATE_TEST_SUITE_P(smoke_ConcatSDPBeamOverflowTest,
                         ConcatSDPBeamOverflowTest,
                         ::testing::Combine(::testing::Values(ElementType::f16),
                                            ::testing::Values(beam_overflow_shapes),
                                            ::testing::Values(ov::AnyMap{{"KEY_CACHE_PRECISION", "f16"},
                                                                         {"VALUE_CACHE_PRECISION", "f16"}}),
                                            ::testing::Values(false),
                                            ::testing::Values<int64_t>(8),
                                            ::testing::Values<int64_t>(8)),
                         ConcatSDPTest::getTestCaseName);
#endif  // OPENVINO_ARCH_ARM64

}  // namespace
}  // namespace test
}  // namespace ov
