// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <vector>

#include "single_op_tests/group_convolution_backprop_data.hpp"
#include "common_test_utils/test_constants.hpp"

namespace ov {
namespace test {

class GroupConvBackpropDilationTest : public GroupConvBackpropLayerTest {
protected:
    void SetUp() override {
        GroupConvBackpropLayerTest::SetUp();
        // FP16 deconv with dilation has inherent quantization error (~0.25 for values >128)
        const auto& [convParams, model_type, shapes, output_shapes, dev] = this->GetParam();
        if (model_type == ov::element::f16) {
            abs_threshold = 0.5;
            rel_threshold = 0.01;
        }
    }
};

TEST_P(GroupConvBackpropDilationTest, Inference) {
    run();
}

}  // namespace test
}  // namespace ov

namespace {
using ov::test::GroupConvBackpropDilationTest;
using ov::test::GroupConvBackpropLayerTest;

const std::vector<ov::element::Type> netPrecisions = {
        ov::element::f32
};

const std::vector<ov::Shape> emptyOutputShape = {{}};
const std::vector<std::vector<ptrdiff_t>> emptyOutputPadding = {{}};

const std::vector<size_t> numOutChannels = {16, 32};
const std::vector<size_t> numGroups = {2, 8, 16};

/* ============= 1D GroupConvolution ============= */
// Weights of a 1D GroupConvolutionBackpropData have rank 4 ([G, I, O, X])
const std::vector<std::vector<ov::Shape>> inputShapes1D = {{{1, 16, 10}}, {{1, 32, 10}}};

const std::vector<std::vector<size_t>> kernels1D = {{1}, {3}};
const std::vector<std::vector<size_t>> strides1D = {{1}, {2}};
const std::vector<std::vector<ptrdiff_t>> padBegins1D = {{0}, {1}};
const std::vector<std::vector<ptrdiff_t>> padEnds1D = {{0}};
const std::vector<std::vector<size_t>> dilations1D = {{1}};

const auto groupConvBackpropData1DParams_ExplicitPadding = ::testing::Combine(::testing::ValuesIn(kernels1D),
                                                                              ::testing::ValuesIn(strides1D),
                                                                              ::testing::ValuesIn(padBegins1D),
                                                                              ::testing::ValuesIn(padEnds1D),
                                                                              ::testing::ValuesIn(dilations1D),
                                                                              ::testing::ValuesIn(numOutChannels),
                                                                              ::testing::ValuesIn(numGroups),
                                                                              ::testing::Values(ov::op::PadType::EXPLICIT),
                                                                              ::testing::ValuesIn(emptyOutputPadding));

// Depthwise and grouped upsampling by 2, e.g. the AdainResBlk1d pool of Kokoro TTS
const std::vector<ov::Shape> inputShape1DUpsampling = {{1, 16, 58}};
const std::vector<size_t> numOutChannels1DUpsampling = {16};
const std::vector<size_t> numGroups1DUpsampling = {2, 16};

const auto groupConvBackpropData1DParams_OutputPadding = ::testing::Combine(::testing::Values(std::vector<size_t>({3})),
                                                                            ::testing::Values(std::vector<size_t>({2})),
                                                                            ::testing::Values(std::vector<ptrdiff_t>({1})),
                                                                            ::testing::Values(std::vector<ptrdiff_t>({1})),
                                                                            ::testing::ValuesIn(dilations1D),
                                                                            ::testing::ValuesIn(numOutChannels1DUpsampling),
                                                                            ::testing::ValuesIn(numGroups1DUpsampling),
                                                                            ::testing::Values(ov::op::PadType::EXPLICIT),
                                                                            ::testing::Values(std::vector<ptrdiff_t>({1})));

INSTANTIATE_TEST_SUITE_P(smoke_GroupConvBackpropData1D_ExplicitPadding,
                         GroupConvBackpropLayerTest,
                         ::testing::Combine(groupConvBackpropData1DParams_ExplicitPadding,
                                            ::testing::ValuesIn(netPrecisions),
                                            ::testing::ValuesIn(ov::test::static_shapes_to_test_representation(inputShapes1D)),
                                            ::testing::ValuesIn(emptyOutputShape),
                                            ::testing::Values(ov::test::utils::DEVICE_GPU)),
                         GroupConvBackpropLayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_GroupConvBackpropData1D_OutputPadding,
                         GroupConvBackpropLayerTest,
                         ::testing::Combine(groupConvBackpropData1DParams_OutputPadding,
                                            ::testing::ValuesIn(netPrecisions),
                                            ::testing::Values(ov::test::static_shapes_to_test_representation(inputShape1DUpsampling)),
                                            ::testing::ValuesIn(emptyOutputShape),
                                            ::testing::Values(ov::test::utils::DEVICE_GPU)),
                         GroupConvBackpropLayerTest::getTestCaseName);

const std::vector<ov::test::InputShape> inputShapes1DDynamic = {{{1, 16, -1}, {{1, 16, 58}, {1, 16, 21}, {1, 16, 58}}}};

INSTANTIATE_TEST_SUITE_P(smoke_GroupConvBackpropData1D_OutputPadding_DynamicShape,
                         GroupConvBackpropLayerTest,
                         ::testing::Combine(groupConvBackpropData1DParams_OutputPadding,
                                            ::testing::ValuesIn(netPrecisions),
                                            ::testing::Values(inputShapes1DDynamic),
                                            ::testing::ValuesIn(emptyOutputShape),
                                            ::testing::Values(ov::test::utils::DEVICE_GPU)),
                         GroupConvBackpropLayerTest::getTestCaseName);

// A single group, in f32 and f16 (GroupConvBackpropDilationTest has thresholds for the f16 accumulation error)
const auto groupConvBackpropData1DParams_SingleGroup = ::testing::Combine(::testing::ValuesIn(kernels1D),
                                                                          ::testing::ValuesIn(strides1D),
                                                                          ::testing::ValuesIn(padBegins1D),
                                                                          ::testing::ValuesIn(padEnds1D),
                                                                          ::testing::ValuesIn(dilations1D),
                                                                          ::testing::ValuesIn(numOutChannels),
                                                                          ::testing::Values(1),
                                                                          ::testing::Values(ov::op::PadType::EXPLICIT),
                                                                          ::testing::ValuesIn(emptyOutputPadding));

INSTANTIATE_TEST_SUITE_P(smoke_GroupConvBackpropData1D_SingleGroup,
                         GroupConvBackpropDilationTest,
                         ::testing::Combine(groupConvBackpropData1DParams_SingleGroup,
                                            ::testing::Values(ov::element::f32, ov::element::f16),
                                            ::testing::ValuesIn(ov::test::static_shapes_to_test_representation(inputShapes1D)),
                                            ::testing::ValuesIn(emptyOutputShape),
                                            ::testing::Values(ov::test::utils::DEVICE_GPU)),
                         GroupConvBackpropLayerTest::getTestCaseName);

const std::vector<ov::test::InputShape> inputShapes1DSingleGroupDynamic = {{{1, 16, -1}, {{1, 16, 10}, {1, 16, 21}, {1, 16, 10}}}};

INSTANTIATE_TEST_SUITE_P(smoke_GroupConvBackpropData1D_SingleGroup_DynamicShape,
                         GroupConvBackpropDilationTest,
                         ::testing::Combine(groupConvBackpropData1DParams_SingleGroup,
                                            ::testing::Values(ov::element::f32, ov::element::f16),
                                            ::testing::Values(inputShapes1DSingleGroupDynamic),
                                            ::testing::ValuesIn(emptyOutputShape),
                                            ::testing::Values(ov::test::utils::DEVICE_GPU)),
                         GroupConvBackpropLayerTest::getTestCaseName);

// The grouped cases in f16, the default inference precision of GPU
INSTANTIATE_TEST_SUITE_P(smoke_GroupConvBackpropData1D_ExplicitPadding_f16,
                         GroupConvBackpropDilationTest,
                         ::testing::Combine(groupConvBackpropData1DParams_ExplicitPadding,
                                            ::testing::Values(ov::element::f16),
                                            ::testing::ValuesIn(ov::test::static_shapes_to_test_representation(inputShapes1D)),
                                            ::testing::ValuesIn(emptyOutputShape),
                                            ::testing::Values(ov::test::utils::DEVICE_GPU)),
                         GroupConvBackpropLayerTest::getTestCaseName);

// Grouped 1D weights [G, O, I, K] are rank 4 and were read as non-grouped oiyx (wrong results / wrong output size).
// Covers depthwise (groups == channels) with stride 2, as in the anti-aliased upsampler of the LTX-2 vocoder.
const std::vector<std::vector<ov::Shape>> inputShapes1DLtx2 = {{{1, 16, 30}}, {{1, 32, 17}}};
const std::vector<std::vector<size_t>> kernels1DLtx2 = {{3}, {12}};
const std::vector<std::vector<ptrdiff_t>> padEnds1DLtx2 = {{0}, {1}};

const auto groupConvBackpropData1DParams_Ltx2 = ::testing::Combine(::testing::ValuesIn(kernels1DLtx2),
                                                                   ::testing::ValuesIn(strides1D),
                                                                   ::testing::ValuesIn(padBegins1D),
                                                                   ::testing::ValuesIn(padEnds1DLtx2),
                                                                   ::testing::ValuesIn(dilations1D),
                                                                   ::testing::ValuesIn(numOutChannels),
                                                                   ::testing::ValuesIn(numGroups),
                                                                   ::testing::Values(ov::op::PadType::EXPLICIT),
                                                                   ::testing::ValuesIn(emptyOutputPadding));

INSTANTIATE_TEST_SUITE_P(smoke_GroupConvBackpropData1D_Ltx2Upsampler,
                         GroupConvBackpropLayerTest,
                         ::testing::Combine(groupConvBackpropData1DParams_Ltx2,
                                            ::testing::ValuesIn(netPrecisions),
                                            ::testing::ValuesIn(ov::test::static_shapes_to_test_representation(inputShapes1DLtx2)),
                                            ::testing::ValuesIn(emptyOutputShape),
                                            ::testing::Values(ov::test::utils::DEVICE_GPU)),
                         GroupConvBackpropLayerTest::getTestCaseName);

/* ============= 2D GroupConvolution ============= */
const std::vector<std::vector<ov::Shape>> inputShapes2D = {
        {{1, 16, 10, 10}},
        {{1, 32, 10, 10}}
};

const std::vector<std::vector<size_t >> kernels2D = {{1, 1}, {3, 3}};
const std::vector<std::vector<size_t >> strides2D = {{1, 1}};
const std::vector<std::vector<ptrdiff_t>> padBegins2D = {{0, 0}};
const std::vector<std::vector<ptrdiff_t>> padEnds2D = {{0, 0}};
const std::vector<std::vector<size_t >> dilations2D = {{1, 1}};

const auto groupConvBackpropData2DParams_ExplicitPadding = ::testing::Combine(
        ::testing::ValuesIn(kernels2D),
        ::testing::ValuesIn(strides2D),
        ::testing::ValuesIn(padBegins2D),
        ::testing::ValuesIn(padEnds2D),
        ::testing::ValuesIn(dilations2D),
        ::testing::ValuesIn(numOutChannels),
        ::testing::ValuesIn(numGroups),
        ::testing::Values(ov::op::PadType::EXPLICIT),
        ::testing::ValuesIn(emptyOutputPadding)
);
const auto groupConvBackpropData2DParams_AutoPadValid = ::testing::Combine(
        ::testing::ValuesIn(kernels2D),
        ::testing::ValuesIn(strides2D),
        ::testing::Values(std::vector<ptrdiff_t>({0, 0})),
        ::testing::Values(std::vector<ptrdiff_t>({0, 0})),
        ::testing::ValuesIn(dilations2D),
        ::testing::ValuesIn(numOutChannels),
        ::testing::ValuesIn(numGroups),
        ::testing::Values(ov::op::PadType::VALID),
        ::testing::ValuesIn(emptyOutputPadding)
);

INSTANTIATE_TEST_SUITE_P(smoke_GroupConvBackpropData2D_ExplicitPadding, GroupConvBackpropLayerTest,
                        ::testing::Combine(
                                groupConvBackpropData2DParams_ExplicitPadding,
                                ::testing::ValuesIn(netPrecisions),
                                ::testing::ValuesIn(ov::test::static_shapes_to_test_representation(inputShapes2D)),
                                ::testing::ValuesIn(emptyOutputShape),
                                ::testing::Values(ov::test::utils::DEVICE_GPU)),
                        GroupConvBackpropLayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_GroupConvBackpropData2D_AutoPadValid, GroupConvBackpropLayerTest,
                        ::testing::Combine(
                                groupConvBackpropData2DParams_AutoPadValid,
                                ::testing::ValuesIn(netPrecisions),
                                ::testing::ValuesIn(ov::test::static_shapes_to_test_representation(inputShapes2D)),
                                ::testing::ValuesIn(emptyOutputShape),
                                ::testing::Values(ov::test::utils::DEVICE_GPU)),
                        GroupConvBackpropLayerTest::getTestCaseName);

const std::vector<ov::Shape> inputShape2D = {{1, 16, 9, 12}};
const std::vector<ov::Shape> outputShapes2D = {{6, 6}, {4, 9}};

INSTANTIATE_TEST_SUITE_P(smoke_GroupConvBackpropData2D_OutputShapeDefined, GroupConvBackpropLayerTest,
                        ::testing::Combine(
                                groupConvBackpropData2DParams_AutoPadValid,
                                ::testing::ValuesIn(netPrecisions),
                                ::testing::Values(ov::test::static_shapes_to_test_representation(inputShape2D)),
                                ::testing::ValuesIn(outputShapes2D),
                                ::testing::Values(ov::test::utils::DEVICE_GPU)),
                        GroupConvBackpropLayerTest::getTestCaseName);

/* ============= 3D GroupConvolution ============= */
const std::vector<std::vector<ov::Shape>> inputShapes3D = {
        {{1, 16, 5, 5, 5}},
        {{1, 32, 5, 5, 5}}
};

const std::vector<std::vector<size_t >> kernels3D = {{1, 1, 1}, {3, 3, 3}};
const std::vector<std::vector<size_t >> strides3D = {{1, 1, 1}};
const std::vector<std::vector<ptrdiff_t>> padBegins3D = {{0, 0, 0}};
const std::vector<std::vector<ptrdiff_t>> padEnds3D = {{0, 0, 0}};
const std::vector<std::vector<size_t >> dilations3D = {{1, 1, 1}};

const auto groupConvBackpropData3DParams_ExplicitPadding = ::testing::Combine(
        ::testing::ValuesIn(kernels3D),
        ::testing::ValuesIn(strides3D),
        ::testing::ValuesIn(padBegins3D),
        ::testing::ValuesIn(padEnds3D),
        ::testing::ValuesIn(dilations3D),
        ::testing::ValuesIn(numOutChannels),
        ::testing::ValuesIn(numGroups),
        ::testing::Values(ov::op::PadType::EXPLICIT),
        ::testing::ValuesIn(emptyOutputPadding)
);
const auto groupConvBackpropData3DParams_AutoPadValid = ::testing::Combine(
        ::testing::ValuesIn(kernels3D),
        ::testing::ValuesIn(strides3D),
        ::testing::Values(std::vector<ptrdiff_t>({0, 0, 0})),
        ::testing::Values(std::vector<ptrdiff_t>({0, 0, 0})),
        ::testing::ValuesIn(dilations3D),
        ::testing::ValuesIn(numOutChannels),
        ::testing::ValuesIn(numGroups),
        ::testing::Values(ov::op::PadType::VALID),
        ::testing::ValuesIn(emptyOutputPadding)
);

INSTANTIATE_TEST_SUITE_P(smoke_GroupConvBackpropData3D_ExplicitPadding, GroupConvBackpropLayerTest,
                        ::testing::Combine(
                                groupConvBackpropData3DParams_ExplicitPadding,
                                ::testing::ValuesIn(netPrecisions),
                                ::testing::ValuesIn(ov::test::static_shapes_to_test_representation(inputShapes3D)),
                                ::testing::ValuesIn(emptyOutputShape),
                                ::testing::Values(ov::test::utils::DEVICE_GPU)),
                        GroupConvBackpropLayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_GroupConvBackpropData3D_AutoPadValid, GroupConvBackpropLayerTest,
                        ::testing::Combine(
                                groupConvBackpropData3DParams_AutoPadValid,
                                ::testing::ValuesIn(netPrecisions),
                                ::testing::ValuesIn(ov::test::static_shapes_to_test_representation(inputShapes3D)),
                                ::testing::ValuesIn(emptyOutputShape),
                                ::testing::Values(ov::test::utils::DEVICE_GPU)),
                        GroupConvBackpropLayerTest::getTestCaseName);

/* ============= 2D GroupConvolutionBackpropData with Dilation > 1 ============= */
const std::vector<ov::element::Type> netPrecisionsDilation = {ov::element::f32, ov::element::f16};

const std::vector<std::vector<ov::Shape>> inputShapesDilation2D = {{{1, 16, 5, 5}}, {{1, 32, 10, 10}}};
const std::vector<std::vector<size_t>> kernelsDilation2D = {{2, 2}, {3, 3}};
const std::vector<std::vector<size_t>> stridesDilation2D = {{1, 1}};
const std::vector<std::vector<ptrdiff_t>> padBeginsDilation2D = {{0, 0}};
const std::vector<std::vector<ptrdiff_t>> padEndsDilation2D = {{0, 0}};
const std::vector<std::vector<size_t>> dilationsDilation2D = {{2, 2}};
const std::vector<size_t> numOutChannelsDilation = {16, 32};
const std::vector<size_t> numGroupsDilation = {2, 8};

const auto groupConvBackpropData2DParams_Dilation = ::testing::Combine(::testing::ValuesIn(kernelsDilation2D),
                                                                       ::testing::ValuesIn(stridesDilation2D),
                                                                       ::testing::ValuesIn(padBeginsDilation2D),
                                                                       ::testing::ValuesIn(padEndsDilation2D),
                                                                       ::testing::ValuesIn(dilationsDilation2D),
                                                                       ::testing::ValuesIn(numOutChannelsDilation),
                                                                       ::testing::ValuesIn(numGroupsDilation),
                                                                       ::testing::Values(ov::op::PadType::EXPLICIT),
                                                                       ::testing::ValuesIn(emptyOutputPadding));

INSTANTIATE_TEST_SUITE_P(smoke_GroupConvBackpropData2D_Dilation,
                         GroupConvBackpropDilationTest,
                         ::testing::Combine(groupConvBackpropData2DParams_Dilation,
                                            ::testing::ValuesIn(netPrecisionsDilation),
                                            ::testing::ValuesIn(ov::test::static_shapes_to_test_representation(inputShapesDilation2D)),
                                            ::testing::ValuesIn(emptyOutputShape),
                                            ::testing::Values(ov::test::utils::DEVICE_GPU)),
                         GroupConvBackpropLayerTest::getTestCaseName);

const std::vector<ov::Shape> inputShape3D = {{1, 16, 10, 10, 10}};
const std::vector<ov::Shape> outputShapes3D = {{8, 8, 8}, {10, 10, 10}};

INSTANTIATE_TEST_SUITE_P(smoke_GroupConvBackpropData3D_OutputShapeDefined, GroupConvBackpropLayerTest,
                        ::testing::Combine(
                                groupConvBackpropData3DParams_AutoPadValid,
                                ::testing::ValuesIn(netPrecisions),
                                ::testing::Values(ov::test::static_shapes_to_test_representation(inputShape3D)),
                                ::testing::ValuesIn(outputShapes3D),
                                ::testing::Values(ov::test::utils::DEVICE_GPU)),
                        GroupConvBackpropLayerTest::getTestCaseName);
}  // namespace
