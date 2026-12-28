// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "subgraph_tests/rotary_pos_emb.hpp"

#include <string>

#include "common_test_utils/ov_tensor_utils.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/runtime/properties.hpp"

namespace ov {
namespace test {

INSTANTIATE_TEST_SUITE_P(smoke_RoPETestFlux,
                         RoPETestFlux,
                         ::testing::Combine(::testing::Values(ov::element::f16, ov::element::f32), ::testing::Values(ov::test::utils::DEVICE_GPU)),
                         RoPETestFlux::getTestCaseName);

class GPURoPETestQwenVL : public RoPETestQwenVL {
protected:
    void SetUp() override {
        RoPETestQwenVL::SetUp();
        const auto& [element_type, _targetDevice, split_op_type] = this->GetParam();
        if (element_type == ov::element::f16) {
            abs_threshold = 0.015f;
        }
    }
};

TEST_P(GPURoPETestQwenVL, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    run();
    auto function = compiledModel.get_runtime_model();
    CheckNumberOfNodesWithType(function, {"RoPE"}, 1);
};

const std::vector<std::string> vit_param = {"VariadicSplit", "Slice", "StridedSlice"};
INSTANTIATE_TEST_SUITE_P(smoke_RoPEQwenVL,
                         GPURoPETestQwenVL,
                         ::testing::Combine(::testing::Values(ov::element::f16, ov::element::f32),
                                            ::testing::Values(ov::test::utils::DEVICE_GPU),
                                            ::testing::ValuesIn(vit_param)),
                         GPURoPETestQwenVL::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_RoPETestChatGLM,
                         RoPETestChatGLMStridedSlice,
                         ::testing::Combine(::testing::Values(ov::element::f16, ov::element::f32), ::testing::Values(ov::test::utils::DEVICE_GPU)),
                         RoPETestChatGLMStridedSlice::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_RoPETestQwen7b,
                         RoPETestQwen7bStridedSlice,
                         ::testing::Combine(::testing::Values(true, false),
                                            ::testing::Values(ov::element::f16, ov::element::f32),
                                            ::testing::Values(ov::test::utils::DEVICE_GPU)),
                         RoPETestQwen7bStridedSlice::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_RoPETestLlama2,
                         RoPETestLlama2StridedSlice,
                         ::testing::Combine(::testing::Values(ov::element::f32), ::testing::Values(ov::test::utils::DEVICE_GPU)),
                         RoPETestLlama2StridedSlice::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_RoPETestRotateHalfWithoutTranspose,
                         RoPETestRotateHalfWithoutTranspose,
                         ::testing::Combine(::testing::Values(ov::element::f32), ::testing::Values(ov::test::utils::DEVICE_GPU)),
                         RoPETestRotateHalfWithoutTranspose::getTestCaseName);

class GPURoPETestRotateHalfRMS : public RoPETestRotateHalfRMS {
protected:
    void validate() override {
        RoPETestRotateHalfRMS::validate();
        auto runtime_model = compiledModel.get_runtime_model();
        CheckNumberOfNodesWithType(runtime_model, {"RoPE"}, 1);
        CheckNumberOfNodesWithType(runtime_model, {"rms"}, 0);
    }
};

TEST_P(GPURoPETestRotateHalfRMS, CompareWithRefs) {
    run();
}

INSTANTIATE_TEST_SUITE_P(smoke_RoPETestRotateHalfRMS,
                         GPURoPETestRotateHalfRMS,
                         ::testing::Combine(::testing::Values(ov::element::f16), ::testing::Values(ov::test::utils::DEVICE_GPU)),
                         GPURoPETestRotateHalfRMS::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_RoPETestChatGLM,
                         RoPETestChatGLMSlice,
                         ::testing::Combine(::testing::Values(ov::element::f16, ov::element::f32), ::testing::Values(ov::test::utils::DEVICE_GPU)),
                         RoPETestChatGLMSlice::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_RoPETestQwen7b,
                         RoPETestQwen7bSlice,
                         ::testing::Combine(::testing::Values(true, false),
                                            ::testing::Values(ov::element::f16, ov::element::f32),
                                            ::testing::Values(ov::test::utils::DEVICE_GPU)),
                         RoPETestQwen7bSlice::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_RoPETestLlama2,
                         RoPETestLlama2Slice,
                         ::testing::Combine(::testing::Values(ov::element::f32), ::testing::Values(ov::test::utils::DEVICE_GPU)),
                         RoPETestLlama2Slice::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_RoPETestChatGLM,
                         RoPETestChatGLM2DRoPEStridedSlice,
                         ::testing::Combine(::testing::Values(ov::element::f16, ov::element::f32), ::testing::Values(ov::test::utils::DEVICE_GPU)),
                         RoPETestChatGLM2DRoPEStridedSlice::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_RoPETestChatGLM,
                         RoPETestChatGLMHF,
                         ::testing::Combine(::testing::Values(ov::element::f16, ov::element::f32),
                                            ::testing::Values(ov::test::utils::DEVICE_GPU),
                                            ::testing::Values(true, false)),
                         RoPETestChatGLMHF::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_RoPETestGPTOSS,
                         RoPETestGPTOSS,
                         ::testing::Combine(::testing::Values(ov::element::f16, ov::element::f32), ::testing::Values(ov::test::utils::DEVICE_GPU)),
                         RoPETestGPTOSS::getTestCaseName);

// The GPT-OSS / ov::decomposition::rope form on a head slice of a wider [B, L, H, W] tensor, transposed to [B, H, L, S]
// before the rotation. RoPEFusionPreprocess folds the slice and the transpose into the RoPE node (slice_start /
// slice_stop with input_trans0213), so the kernel has to apply the slice offset in the transposed layout too.
using rope_sliced_transposed_params = std::tuple<ov::element::Type, int64_t /*slice_start*/>;

class GPURoPETestSlicedTransposedInput : public SubgraphBaseTest, public testing::WithParamInterface<rope_sliced_transposed_params> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<rope_sliced_transposed_params>& obj) {
        const auto& [element_type, slice_start] = obj.param;
        return "type=" + element_type.get_type_name() + "_slice_start=" + std::to_string(slice_start);
    }

protected:
    static constexpr int64_t num_head = 8;
    static constexpr int64_t rotary_dims = 64;
    static constexpr int64_t width = 3 * rotary_dims;

    void SetUp() override {
        const auto& [element_type, slice_start] = GetParam();
        targetDevice = ov::test::utils::DEVICE_GPU;
        configuration[ov::hint::inference_precision.name()] = element_type;
        if (element_type == ov::element::f16) {
            abs_threshold = 0.01f;
        }
        const int64_t half = rotary_dims / 2;
        init_input_shapes({{{-1, -1, num_head, width}, {{2, 7, num_head, width}, {1, 1, num_head, width}}},
                           {{-1, 1, -1, half}, {{2, 1, 7, half}, {1, 1, 1, half}}},
                           {{-1, 1, -1, half}, {{2, 1, 7, half}, {1, 1, 1, half}}}});

        auto input = std::make_shared<ov::op::v0::Parameter>(element_type, inputDynamicShapes[0]);
        auto cos = std::make_shared<ov::op::v0::Parameter>(element_type, inputDynamicShapes[1]);
        auto sin = std::make_shared<ov::op::v0::Parameter>(element_type, inputDynamicShapes[2]);
        const auto i64 = [](std::vector<int64_t> values) {
            return ov::op::v0::Constant::create(ov::element::i64, {values.size()}, values);
        };
        auto sliced = std::make_shared<ov::op::v8::Slice>(input, i64({slice_start}), i64({slice_start + rotary_dims}), i64({1}), i64({3}));
        auto x = std::make_shared<ov::op::v1::Transpose>(sliced, i64({0, 2, 1, 3}));
        auto halves = std::make_shared<ov::op::v1::VariadicSplit>(x, ov::op::v0::Constant::create(ov::element::i64, {}, {-1}), i64({half, half}));
        auto neg_one = ov::op::v0::Constant::create(element_type, {}, {-1.0f});
        auto first =
            std::make_shared<ov::op::v1::Add>(std::make_shared<ov::op::v1::Multiply>(halves->output(0), cos),
                                              std::make_shared<ov::op::v1::Multiply>(std::make_shared<ov::op::v1::Multiply>(halves->output(1), sin), neg_one));
        auto second = std::make_shared<ov::op::v1::Add>(std::make_shared<ov::op::v1::Multiply>(halves->output(1), cos),
                                                        std::make_shared<ov::op::v1::Multiply>(halves->output(0), sin));
        auto rope = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{first, second}, -1);
        function = std::make_shared<ov::Model>(ov::OutputVector{rope}, ov::ParameterVector{input, cos, sin});
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto& params = function->get_parameters();
        for (size_t i = 0; i < params.size(); ++i) {
            ov::test::utils::InputGenerateData data(-1, 2, 32768, static_cast<int>(i + 1));
            inputs.insert({params[i], ov::test::utils::create_and_fill_tensor(params[i]->get_element_type(), targetInputStaticShapes[i], data)});
        }
    }
};

TEST_P(GPURoPETestSlicedTransposedInput, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    run();
    CheckNumberOfNodesWithType(compiledModel.get_runtime_model(), {"RoPE"}, 1);
}

// slice_start = 2 is not a multiple of the vector width, so the kernel must fall back to scalar loads.
INSTANTIATE_TEST_SUITE_P(smoke_RoPETestSlicedTransposedInput,
                         GPURoPETestSlicedTransposedInput,
                         ::testing::Combine(::testing::Values(ov::element::f16, ov::element::f32), ::testing::Values(int64_t{0}, int64_t{64}, int64_t{2})),
                         GPURoPETestSlicedTransposedInput::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_RoPETestLtxVideo,
                         RoPETestLtxVideo,
                         ::testing::Combine(::testing::Values(ov::element::f16, ov::element::f32), ::testing::Values(ov::test::utils::DEVICE_GPU)),
                         RoPETestLtxVideo::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_RoPETestCohere,
                         RoPETestCohere,
                         ::testing::Combine(::testing::Values(ov::element::f16, ov::element::f32),
                                            ::testing::Values(ov::test::utils::DEVICE_GPU),
                                            ::testing::Bool()),
                         RoPETestCohere::getTestCaseName);

}  // namespace test
}  // namespace ov
