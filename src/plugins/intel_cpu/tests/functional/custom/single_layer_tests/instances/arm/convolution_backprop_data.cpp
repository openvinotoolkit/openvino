// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "custom/single_layer_tests/classes/convolution_backprop_data.hpp"

#include "internal_properties.hpp"
#include "shared_test_classes/single_op/convolution_backprop_data.hpp"
#include "utils/cpu_test_utils.hpp"
#include "utils/filter_cpu_info.hpp"
#include "utils/fusing_test_utils.hpp"

using namespace CPUTestUtils;
using namespace ov::test;

namespace {

/* INSTANCES */
/* ============= Deconvolution (Planar 2D) ============= */
const auto convParams_ExplicitPadding_Planar_2D = ::testing::Combine(::testing::ValuesIn(kernels2d),
                                                                     ::testing::ValuesIn(strides2d),
                                                                     ::testing::ValuesIn(padBegins2d),
                                                                     ::testing::ValuesIn(padEnds2d),
                                                                     ::testing::ValuesIn(dilations2d),
                                                                     ::testing::ValuesIn(numOutChannels_Planar),
                                                                     ::testing::Values(ov::op::PadType::EXPLICIT),
                                                                     ::testing::ValuesIn(emptyOutputPadding));

const std::vector<DeconvInputData> Planar_2D_inputs_smoke = {
        DeconvInputData{InputShape{{}, {{2, 12, 7, 7}}}, ov::test::utils::InputLayerType::CONSTANT, {}},
        DeconvInputData{InputShape{{-1, 12, -1, -1}, {{1, 12, 7, 7}, {2, 12, 5, 7}, {1, 12, 7, 7}}},
                        ov::test::utils::InputLayerType::PARAMETER,
                        {}}};

const std::vector<DeconvInputData> Planar_2D_inputs_nightly = {
        DeconvInputData{InputShape{{-1, 12, -1, -1}, {{2, 12, 7, 7}, {2, 12, 5, 7}, {1, 12, 9, 4}}},
                        ov::test::utils::InputLayerType::CONSTANT,
                        {}},
        DeconvInputData{InputShape{{-1, 12, 7, 7}, {{1, 12, 7, 7}, {2, 12, 7, 7}, {1, 12, 7, 7}}},
                        ov::test::utils::InputLayerType::CONSTANT,
                        {}},
        DeconvInputData{InputShape{{{1, 10}, 12, 7, 7}, {{1, 12, 7, 7}, {2, 12, 7, 7}, {3, 12, 7, 7}}},
                        ov::test::utils::InputLayerType::CONSTANT,
                        {}},
};

INSTANTIATE_TEST_SUITE_P(smoke_arm_Deconv_2D_Planar_FP16,
                         DeconvolutionLayerCPUTest,
                         ::testing::Combine(convParams_ExplicitPadding_Planar_2D,
                                            ::testing::ValuesIn(Planar_2D_inputs_smoke),
                                            ::testing::Values(ElementType::f16),
                                            ::testing::ValuesIn(fusingParamsSet),
                                            ::testing::ValuesIn(filterCPUInfo({conv_gemm_2D, conv_gemm_acl_2D, conv_gemm_acl_2D_nspc})),
                                            ::testing::Values(cpu_f16_plugin_config)),
                         DeconvolutionLayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_arm_Deconv_2D_Planar_FP32,
                         DeconvolutionLayerCPUTest,
                         ::testing::Combine(convParams_ExplicitPadding_Planar_2D,
                                            ::testing::ValuesIn(Planar_2D_inputs_smoke),
                                            ::testing::Values(ElementType::f32),
                                            ::testing::ValuesIn(fusingParamsSet),
                                            ::testing::ValuesIn(filterCPUInfo({conv_gemm_2D, conv_gemm_acl_2D, conv_gemm_acl_2D_nspc})),
                                            ::testing::Values(empty_plugin_config)),
                         DeconvolutionLayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(nightly_arm_Deconv_2D_Planar_FP16,
                         DeconvolutionLayerCPUTest,
                         ::testing::Combine(convParams_ExplicitPadding_Planar_2D,
                                            ::testing::ValuesIn(Planar_2D_inputs_nightly),
                                            ::testing::Values(ElementType::f16),
                                            ::testing::ValuesIn(fusingParamsSet),
                                            ::testing::ValuesIn(filterCPUInfo({conv_gemm_2D, conv_gemm_acl_2D, conv_gemm_acl_2D_nspc})),
                                            ::testing::Values(cpu_f16_plugin_config)),
                         DeconvolutionLayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(nightly_arm_Deconv_2D_Planar_FP32,
                         DeconvolutionLayerCPUTest,
                         ::testing::Combine(convParams_ExplicitPadding_Planar_2D,
                                            ::testing::ValuesIn(Planar_2D_inputs_nightly),
                                            ::testing::Values(ElementType::f32),
                                            ::testing::ValuesIn(fusingParamsSet),
                                            ::testing::ValuesIn(filterCPUInfo({conv_gemm_2D, conv_gemm_acl_2D, conv_gemm_acl_2D_nspc})),
                                            ::testing::Values(empty_plugin_config)),
                         DeconvolutionLayerCPUTest::getTestCaseName);

/* ============= Deconvolution with output_shape different from the natural output size ============= */
class DeconvOutputShapeCPUTest : public DeconvolutionLayerCPUTest {
public:
    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        // gemm_acl_f16 accumulates in f16. Integer inputs and few input channels keep the sums exact, so the default
        // thresholds can be used
        const auto input = function->inputs().front();
        inputs = {{input.get_node_shared_ptr(),
                   ov::test::utils::create_and_fill_tensor(input.get_element_type(), targetInputStaticShapes.front())}};
    }
};

TEST_P(DeconvOutputShapeCPUTest, CompareWithRefs) {
    run();
    CheckPluginRelatedResults(compiledModel, "Deconvolution");
}

std::vector<DeconvLayerCPUTestParamsSet> makeOutputShapeParams(ElementType prec, const ov::AnyMap& config) {
    struct Case {
        size_t kernel;
        InputShape inputShape;
        int32_t outputSize;  // 0 for no output_shape
        ptrdiff_t padBeginW = 0;
        ptrdiff_t padEndW = 0;
    };
    const std::vector<Case> cases = {
        // output_shape - natural size is a multiple of input size - 1
        {3, InputShape{{}, {{1, 3, 4, 4}}}, 12},
        {3, InputShape{{}, {{1, 3, 3, 3}}}, 9},
        {1, InputShape{{}, {{1, 3, 2, 2}}}, 4},
        {2, InputShape{{}, {{1, 3, 2, 2}}}, 5},
        // not a multiple of input size - 1
        {3, InputShape{{}, {{1, 3, 4, 4}}}, 10},
        // the first shape has to be extended to output_shape, the second one cropped by more than kernel - 1
        {3, InputShape{{-1, 3, -1, -1}, {{1, 3, 5, 5}, {1, 3, 8, 8}}}, 12},
        // no horizontal overlap between the ACL output and the real output, on either side
        {3, InputShape{{}, {{1, 3, 2, 2}}}, 0, 6, -6},
        {3, InputShape{{}, {{1, 3, 2, 2}}}, 0, -6, 6},
    };

    // snippets would otherwise take the Add, and it has to be fused as a bias
    ov::AnyMap biasConfig = config;
    biasConfig.insert(ov::intel_cpu::snippets_mode(ov::intel_cpu::SnippetsMode::DISABLE));
    const std::vector<std::pair<fusingSpecificParams, ov::AnyMap>> variants = {{emptyFusingSpec, config},
                                                                               {fusingAddPerChannel, biasConfig}};

    std::vector<DeconvLayerCPUTestParamsSet> params;
    for (const auto& c : cases) {
        const DeconvSpecParams specParams{std::vector<size_t>{c.kernel, c.kernel},
                                          std::vector<size_t>{2, 2},
                                          std::vector<ptrdiff_t>{0, c.padBeginW},
                                          std::vector<ptrdiff_t>{0, c.padEndW},
                                          std::vector<size_t>{1, 1},
                                          6,
                                          ov::op::PadType::EXPLICIT,
                                          std::vector<ptrdiff_t>{}};
        std::vector<std::vector<int32_t>> outputShape;
        if (c.outputSize > 0) {
            outputShape = {{c.outputSize, c.outputSize}};
        }
        const DeconvInputData inputData{c.inputShape, ov::test::utils::InputLayerType::CONSTANT, outputShape};
        for (const auto& cpuParams : filterCPUInfo({conv_gemm_acl_2D, conv_gemm_acl_2D_nspc})) {
            for (const auto& [fusingParams, variantConfig] : variants) {
                // fusing with stride > kernel size is not supported
                if (c.kernel < 2 && variantConfig != config) {
                    continue;
                }
                params.emplace_back(specParams, inputData, prec, fusingParams, cpuParams, variantConfig);
            }
        }
    }
    return params;
}

INSTANTIATE_TEST_SUITE_P(smoke_arm_Deconv_2D_OutputShape_FP16,
                         DeconvOutputShapeCPUTest,
                         ::testing::ValuesIn(makeOutputShapeParams(ElementType::f16, cpu_f16_plugin_config)),
                         DeconvolutionLayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_arm_Deconv_2D_OutputShape_FP32,
                         DeconvOutputShapeCPUTest,
                         ::testing::ValuesIn(makeOutputShapeParams(ElementType::f32, empty_plugin_config)),
                         DeconvolutionLayerCPUTest::getTestCaseName);
} // namespace
