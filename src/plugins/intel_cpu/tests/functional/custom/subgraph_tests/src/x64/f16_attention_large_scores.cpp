// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "common_test_utils/common_utils.hpp"
#include "common_test_utils/ov_tensor_utils.hpp"
#include "internal_properties.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/transpose.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"
#include "utils/cpu_test_utils.hpp"
#include "utils/precision_support.h"

namespace ov::test {

/* A ScaledDotProductAttention of a model without state is decomposed into MatMul(Q, K^T) -> Multiply(scale) ->
   Softmax -> MatMul(V). Here the scores Q x K^T x scale are about 1.3e5, above the f16 maximum 65504. With f16
   inference precision they became inf in f16 and Softmax returned NaN (DINOv3 ViT-S/16, whose scores reach 2.5e6).
   The scores have to stay in f32. Q and K hold whole numbers, so Q x K^T is exact in f32.
   Covered with Snippets (fused MHA, on CPUs where Snippets have an f16 MatMul) and without them, with static and
   dynamic shapes, and with Transposes around the SDPA: they stay in f16, so there are Converts between them and the
   SDPA, as in a real model.
*/
using F16AttentionLargeScoresParams = std::tuple<InputShape, bool, bool>;  // shape of Q, K and V; Snippets; Transposes

class F16AttentionLargeScores : public testing::WithParamInterface<F16AttentionLargeScoresParams>,
                                virtual public SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<F16AttentionLargeScoresParams>& obj) {
        const auto& [shape, snippets, transposes] = obj.param;
        std::ostringstream result;
        result << "IS=" << shape.first << "_TS=";
        for (const auto& item : shape.second) {
            result << utils::vec2str(item) << "_";
        }
        result << (snippets ? "Snippets=ON" : "Snippets=OFF");
        result << (transposes ? "_Transposes=ON" : "_Transposes=OFF");
        return result.str();
    }

protected:
    // [batch, tokens, heads, head size] <-> [batch, heads, tokens, head size]
    static Output<Node> swap_tokens_and_heads(const Output<Node>& input) {
        const auto order = op::v0::Constant::create(element::i64, Shape{4}, {0, 2, 1, 3});
        return std::make_shared<op::v1::Transpose>(input, order);
    }

    void SetUp() override {
        const auto& [shape, snippets, transposes] = GetParam();
        targetDevice = utils::DEVICE_CPU;
        configuration[ov::hint::inference_precision.name()] = ov::element::f16;
        configuration.insert(ov::intel_cpu::snippets_mode(snippets ? ov::intel_cpu::SnippetsMode::IGNORE_CALLBACK
                                                                   : ov::intel_cpu::SnippetsMode::DISABLE));
        abs_threshold = 0.01;

        init_input_shapes({shape, shape, shape});
        ParameterVector parameters;
        OutputVector qkv;
        for (const auto& input_shape : inputDynamicShapes) {
            parameters.push_back(std::make_shared<op::v0::Parameter>(element::f32, input_shape));
            qkv.push_back(transposes ? swap_tokens_and_heads(parameters.back()) : parameters.back()->output(0));
        }
        Output<Node> attention = std::make_shared<op::v13::ScaledDotProductAttention>(qkv[0], qkv[1], qkv[2], false);
        if (transposes) {
            attention = swap_tokens_and_heads(attention);
        }
        function = std::make_shared<Model>(OutputVector{attention}, parameters, "F16AttentionLargeScores");
    }

    void generate_inputs(const std::vector<ov::Shape>& target_shapes) override {
        inputs.clear();
        const auto& parameters = function->get_parameters();
        for (size_t i = 0; i < parameters.size(); ++i) {
            // Q and K: whole numbers 0..255. V: -1..1 in steps of 1/128
            const auto in_data = i < 2 ? utils::InputGenerateData(0, 256, 1, static_cast<int32_t>(i + 1))
                                       : utils::InputGenerateData(-1, 2, 128, 3);
            inputs.insert({parameters[i], utils::create_and_fill_tensor(element::f32, target_shapes[i], in_data)});
        }
    }
};

TEST_P(F16AttentionLargeScores, CompareWithRefs) {
    if (!ov::intel_cpu::hasHardwareSupport(ov::element::f16)) {
        GTEST_SKIP() << "The platform doesn't support f16 inference precision";
    }
    // Snippets have an f16 MatMul only with AMX-FP16 or AVX2-VNNI-2. Elsewhere (for example AVX512-FP16 alone) the
    // plugin keeps an f16 MHA out of Snippets, and forcing them fails to compile even without large scores.
    const bool snippets = std::get<1>(GetParam());
    if (snippets && !ov::with_cpu_x86_avx512_core_amx_fp16() && !CPUTestUtils::with_cpu_x86_avx2_vnni_2()) {
        GTEST_SKIP() << "Snippets don't support f16 MatMul on this platform";
    }
    run();
}

// [batch, heads, tokens, head size]
const std::vector<InputShape> input_shapes = {
    {{}, {{1, 2, 64, 64}}},
    {{-1, 2, -1, 64}, {{1, 2, 64, 64}, {1, 2, 40, 64}}},
};

INSTANTIATE_TEST_SUITE_P(smoke_F16AttentionLargeScores,
                         F16AttentionLargeScores,
                         ::testing::Combine(::testing::ValuesIn(input_shapes),
                                            ::testing::Values(true, false),
                                            ::testing::Values(false)),
                         F16AttentionLargeScores::getTestCaseName);

// [batch, tokens, heads, head size], swapped to the layout above before the SDPA and back after it
const std::vector<InputShape> input_shapes_tokens_first = {
    {{}, {{1, 64, 2, 64}}},
    {{-1, -1, 2, 64}, {{1, 64, 2, 64}, {1, 40, 2, 64}}},
};

INSTANTIATE_TEST_SUITE_P(smoke_F16AttentionLargeScores_Transposes,
                         F16AttentionLargeScores,
                         ::testing::Combine(::testing::ValuesIn(input_shapes_tokens_first),
                                            ::testing::Values(true, false),
                                            ::testing::Values(true)),
                         F16AttentionLargeScores::getTestCaseName);

}  // namespace ov::test
