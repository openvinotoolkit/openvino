// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "custom/single_layer_tests/classes/reduce.hpp"

#include "common_test_utils/node_builders/fake_quantize.hpp"
#include "openvino/runtime/system_conf.hpp"
#include "ov_lpt_models/common/builders.hpp"
#include "utils/cpu_test_utils.hpp"
#include "utils/filter_cpu_info.hpp"
#include "utils/fusing_test_utils.hpp"

using namespace CPUTestUtils;

namespace ov {
namespace test {
namespace Reduce {
namespace {

using ReductionType = ov::test::utils::ReductionType;

ReduceLayerCPUTestParamSet reduceNaNParams(ReductionType type,
                                           const ov::Shape& shape,
                                           const std::vector<int>& axes,
                                           const std::vector<cpu_memory_format_t>& formats,
                                           bool jit) {
    const auto impl = jit ? (ov::with_cpu_x86_avx512_core() ? "jit_avx512" : "jit_avx2") : "ref";
    return {basicReduceParams{axes,
                              ov::test::utils::OpType::VECTOR,
                              true,
                              type,
                              ElementType::f32,
                              ElementType::dynamic,
                              ElementType::dynamic,
                              {{ov::PartialShape(shape), {shape}}}},
            CPUSpecificParams{formats, formats, {}, impl},
            emptyFusingSpec,
            {{ov::hint::inference_precision.name(), ov::element::f32}}};
}

const auto reduceNaNJitCases = [] {
    std::vector<ReduceLayerCPUTestParamSet> cases;
    const auto blocked = ov::with_cpu_x86_avx512_core() ? nChw16c : nChw8c;
    for (const auto type : {ReductionType::Min, ReductionType::Max}) {
        cases.push_back(reduceNaNParams(type, {5}, {0}, {x}, true));
        cases.push_back(reduceNaNParams(type, {33}, {0}, {x}, true));
        cases.push_back(reduceNaNParams(type, {1, 3, 2, 3}, {3}, {nchw}, true));
        cases.push_back(reduceNaNParams(type, {1, 3, 4, 4}, {1}, {nhwc}, true));
        cases.push_back(reduceNaNParams(type, {1, 19, 2, 17}, {1, 2, 3}, {blocked}, true));
    }
    return cases;
}();

bool isJitUnsupported(const std::string& selectedType) {
    return selectedType.find("jit_") == 0 && !ov::with_cpu_x86_avx2();
}

TEST_P(ReduceNaNLayerTest, IgnoreNaN) {
    if (isJitUnsupported(selectedType)) {
        GTEST_SKIP() << "Reduce JIT requires AVX2";
    }
    runAndCheck();
}

TEST_P(ReduceNonFiniteLayerTest, KeepsInitialValue) {
    if (isJitUnsupported(selectedType)) {
        GTEST_SKIP() << "Reduce JIT requires AVX2";
    }
    runAndCheck();
}

INSTANTIATE_TEST_SUITE_P(smoke_ReduceNaN,
                         ReduceNaNLayerTest,
                         testing::ValuesIn(reduceNaNJitCases),
                         ReduceNaNLayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_ReduceMaxNaN,
                         ReduceNaNLayerTest,
                         testing::Values(reduceNaNParams(ReductionType::Max, {2, 2, 2, 1, 1, 1}, {0, 2}, {}, false)),
                         ReduceNaNLayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_ReduceNonFinite,
                         ReduceNonFiniteLayerTest,
                         testing::Values(reduceNaNParams(ReductionType::Min, {2, 17}, {1}, {}, true),
                                         reduceNaNParams(ReductionType::Min, {2, 2, 2, 1, 1, 1}, {0, 2}, {}, false),
                                         reduceNaNParams(ReductionType::Max, {2, 17}, {1}, {}, true)),
                         ReduceNonFiniteLayerTest::getTestCaseName);

std::vector<std::vector<ov::test::InputShape>> inputShapes_dyn = {
    {{{{1, 5}, 19, {1, 5}, {1, 10}}, {{2, 19, 2, 2}, {2, 19, 2, 9}}}},
};

std::vector<std::vector<ov::test::InputShape>> inputShapes_3D_fuse_dyn = {
    {{{{1, 5}, 19, {1, 10}}, {{1, 19, 2}, {1, 19, 9}, {1, 19, 2}}}},
    {{{{1, 5}, 19, {1, 10}}, {{2, 19, 2}, {5, 19, 9}, {3, 19, 1}}}},
    {{{}, {{4, 1, 31}}}},
};

std::vector<std::vector<ov::test::InputShape>> inputShapes_5D = {
    {{{}, {{2, 19, 2, 2, 9}}}},
    {{{{1, 5}, 19, {1, 5}, {1, 5}, {1, 5}}, {{2, 19, 2, 2, 2}, {2, 19, 3, 2, 2}}}},
};

std::vector<std::vector<ov::test::InputShape>> inputShapes_6D_dyn = {
    {{{{1, 5}, 19, {1, 5}, {1, 5}, {1, 5}, {1, 5}}, {{2, 19, 2, 2, 2, 2}, {2, 19, 2, 2, 3, 2}}}},
};

std::vector<std::vector<ov::test::InputShape>> inputShapes_Int32_dyn = {
    {{{{1, 5}, 19, {1, 5}, {1, 10}}, {{2, 19, 2, 2}, {2, 19, 2, 3}}}},
};

std::vector<std::vector<ov::test::InputShape>> inputShapes_NativeInt32_dyn = {
    {{{{1, 5}, 2, {1, 5}, {1, 10}}, {{2, 2, 2, 2}, {2, 2, 2, 3}}}},
};

std::vector<std::vector<ov::test::InputShape>> inputShapes_NativeInt32Gather_dyn = {
    {{{{1, 5}, 6, {1, 5}, {1, 10}}, {{1, 6, 4, 3}, {1, 6, 4, 4}}}},
};

std::vector<std::vector<ov::test::InputShape>> inputShapes_SmallChannel_dyn = {
    {{{{1, 5}, 3, {1, 5}, {1, 10}}, {{2, 3, 2, 2}, {2, 3, 2, 9}}}},
};

std::vector<std::vector<ov::test::InputShape>> inputShapes_SingleBatch_dyn = {
    {{{{1, 5}, 19, {1, 5}, {1, 10}}, {{1, 19, 2, 2}, {1, 19, 2, 9}}}},
};

std::vector<std::vector<ov::test::InputShape>> inputShapes_Dynmic_ZeroDim = {{{{-1, -1, -1, -1}, {{2, 0, 3, 9}}}},
                                                                             {{{2, 0, -1, -1}, {{2, 0, 3, 9}}}},
                                                                             {{{2, 0, -1, -1}, {{2, 0, 3, 0}}}}};

std::vector<std::vector<ov::test::InputShape>> inputShapes_EmptyAxes = {
    {{{}, {{2, 19, 2, 9}}}},
};

std::vector<CPUSpecificParams> cpuParams_3D = {
    CPUSpecificParams({ncw}, {ncw}, {}, {}),
};

std::vector<CPUSpecificParams> cpuParams_3D_KeepNoDims = {
    CPUSpecificParams({ncw}, {}, {}, {}),
};

std::vector<CPUSpecificParams> cpuParams_4D = {
    CPUSpecificParams({nChw16c}, {nChw16c}, {}, {}),
};

const std::vector<std::vector<int>> axes5D = {
    {2, 4},
    {0, 2, 4},
    {1, 2, 4},
    {0, 1, 2, 3, 4},
};

const std::vector<std::vector<int>> axes6D =
    {{5}, {4, 5}, {3, 4, 5}, {2, 3, 4, 5}, {1, 2, 3, 4, 5}, {0, 1, 2, 3, 4, 5}};

const std::vector<std::vector<int>> axesNDFusing = {
    {0, 1},
    {0, 2},
    {0, 3},
    {1, 2},
    {1, 3},
    {2, 3},
};

const std::vector<std::vector<int>> axes5DFusing = {
    {2, 4},
    {0, 2, 4},
};

const std::vector<std::vector<int>> axesHW = {{2, 3}};

const std::vector<std::vector<int>> axesGather = {{3}};

const std::vector<std::vector<int>> axesZeroDimFusing = {
    {1, 3},
};

std::vector<CPUSpecificParams> cpuParams_5D = {
    CPUSpecificParams({nCdhw16c}, {nCdhw16c}, {}, {}),
    CPUSpecificParams({ndhwc}, {ndhwc}, {}, {}),
    CPUSpecificParams({ncdhw}, {ncdhw}, {}, {}),
};

std::vector<CPUSpecificParams> cpuParams_HybridLayout_4D = {CPUSpecificParams({nChw16c}, {}, {}, {}),
                                                            CPUSpecificParams({nhwc}, {}, {}, {})};

std::vector<CPUSpecificParams> cpuParams_HybridLayout_5D = {CPUSpecificParams({nCdhw16c}, {}, {}, {}),
                                                            CPUSpecificParams({ndhwc}, {}, {}, {})};

std::vector<CPUSpecificParams> cpuParams_NHWC_4D = {CPUSpecificParams({nhwc}, {nhwc}, {}, {})};

const std::vector<ov::test::utils::ReductionType> reductionLogicalTypes = {ov::test::utils::ReductionType::LogicalOr,
                                                                           ov::test::utils::ReductionType::LogicalAnd};

const std::vector<ov::test::utils::ReductionType> reductionTypesFusing = {
    ov::test::utils::ReductionType::Mean,
    ov::test::utils::ReductionType::Max,
    ov::test::utils::ReductionType::L2,
};

// This custom subgraph is used to test post-ops fusing case with U8/I8 precision on output,
// since Transpose prevents dequantization part to be fused back into Reduce
const auto fusingFakeQuantizeTranspose = fusingSpecificParams{
    std::make_shared<postNodesMgr>(std::vector<postNodeBuilder>{
        {[](postNodeConfig& cfg) {
             auto localPrc = cfg.input->get_element_type();
             ov::Shape newShape(cfg.input->get_output_partial_shape(0).size(), 1);
             const auto fakeQuantize =
                 ov::test::utils::make_fake_quantize(cfg.input, localPrc, 256, {}, {0}, {9}, {0}, {255});
             std::vector<size_t> order(newShape.size());
             std::iota(order.begin(), order.end(), 0);
             auto last = order[order.size() - 1];
             order.pop_back();
             order.insert(order.begin(), last);
             const auto transpose = ov::builder::subgraph::Transpose(order);
             return ov::builder::subgraph::makeTranspose(fakeQuantize, transpose);
         },
         "FakeQuantize(PerTensor)"}}),
    {"FakeQuantize"}};

const std::vector<fusingSpecificParams> fusingParamsFullSet{emptyFusingSpec,
                                                            /* activations */
                                                            fusingSwish,
                                                            /* FQ */
                                                            fusingFakeQuantizePerChannelRelu,
                                                            fusingFakeQuantizePerTensorRelu,
                                                            /* another patterns */
                                                            fusingScaleShift};

const std::vector<fusingSpecificParams> fusingParamsSet{/* activations */
                                                        fusingSwish,
                                                        /* FQ */
                                                        fusingFakeQuantizePerChannelRelu,
                                                        fusingFakeQuantizePerTensorRelu,
                                                        /* another patterns */
                                                        fusingScaleShift};

// Exclude cases of fusingFakeQuantizePerChannelRelu, where FQ for non-1 channel fallbacks
// to decomposed reference implementation, so such fusing tests are N/A
const std::vector<fusingSpecificParams> fusingParamsSet_KeepNoDims{/* activations */
                                                                   fusingSwish,

                                                                   /* FQ */
                                                                   fusingFakeQuantizePerTensorRelu,
                                                                   /* another patterns */
                                                                   fusingScaleShift};

const std::vector<fusingSpecificParams> fusingParamsSet_LowPrecision{fusingFakeQuantizeTranspose};

/* ================================ 1.1 No fusion - Arithmetic ================================ */
const auto params_OneAxis = testing::Combine(testing::Combine(testing::ValuesIn(axes()),
                                                              testing::ValuesIn(opTypes()),
                                                              testing::ValuesIn(keepDims()),
                                                              testing::ValuesIn(reductionTypes()),
                                                              testing::ValuesIn(inpOutPrc()),
                                                              testing::Values(ElementType::dynamic),
                                                              testing::Values(ElementType::dynamic),
                                                              testing::ValuesIn(inputShapes_dyn)),
                                             testing::Values(emptyCPUSpec),
                                             testing::Values(emptyFusingSpec),
                                             testing::ValuesIn(additionalConfig()));

// An empty axes list reduces nothing, so the output keeps the shape of the input.
const auto params_EmptyAxes = testing::Combine(testing::Combine(testing::Values(std::vector<int>{}),
                                                                testing::Values(ov::test::utils::OpType::VECTOR),
                                                                testing::Values(false),
                                                                testing::ValuesIn(reductionTypes()),
                                                                testing::ValuesIn(inpOutPrc()),
                                                                testing::Values(ElementType::dynamic),
                                                                testing::Values(ElementType::dynamic),
                                                                testing::ValuesIn(inputShapes_EmptyAxes)),
                                               testing::Values(emptyCPUSpec),
                                               testing::Values(emptyFusingSpec),
                                               testing::ValuesIn(additionalConfig()));

const auto params_MultiAxis_4D = testing::Combine(testing::Combine(testing::ValuesIn(axesND()),
                                                                   testing::Values(ov::test::utils::OpType::VECTOR),
                                                                   testing::Values(true),
                                                                   testing::ValuesIn(reductionTypes()),
                                                                   testing::ValuesIn(inpOutPrc()),
                                                                   testing::Values(ElementType::dynamic),
                                                                   testing::Values(ElementType::dynamic),
                                                                   testing::ValuesIn(inputShapes_dyn)),
                                                  testing::ValuesIn(filterCPUSpecificParams(cpuParams_4D)),
                                                  testing::Values(emptyFusingSpec),
                                                  testing::ValuesIn(additionalConfig()));

const auto params_MultiAxis_5D = testing::Combine(testing::Combine(testing::ValuesIn(axes5D),
                                                                   testing::Values(ov::test::utils::OpType::VECTOR),
                                                                   testing::Values(true),
                                                                   testing::ValuesIn(reductionTypes()),
                                                                   testing::ValuesIn(inpOutPrc()),
                                                                   testing::Values(ElementType::dynamic),
                                                                   testing::Values(ElementType::dynamic),
                                                                   testing::ValuesIn(inputShapes_5D)),
                                                  testing::ValuesIn(filterCPUSpecificParams(cpuParams_5D)),
                                                  testing::Values(emptyFusingSpec),
                                                  testing::ValuesIn(additionalConfig()));

const auto params_MultiAxis_4D_Hybrid =
    testing::Combine(testing::Combine(testing::ValuesIn(axesND()),
                                      testing::Values(ov::test::utils::OpType::VECTOR),
                                      testing::Values(false),
                                      testing::ValuesIn(reductionTypes()),
                                      testing::ValuesIn(inpOutPrc()),
                                      testing::Values(ElementType::dynamic),
                                      testing::Values(ElementType::dynamic),
                                      testing::ValuesIn(inputShapes_dyn)),
                     testing::ValuesIn(filterCPUSpecificParams(cpuParams_HybridLayout_4D)),
                     testing::Values(emptyFusingSpec),
                     testing::ValuesIn(additionalConfigFP32()));

const auto params_MultiAxis_5D_Hybrid =
    testing::Combine(testing::Combine(testing::ValuesIn(axes5D),
                                      testing::Values(ov::test::utils::OpType::VECTOR),
                                      testing::Values(false),
                                      testing::ValuesIn(reductionTypes()),
                                      testing::ValuesIn(inpOutPrc()),
                                      testing::Values(ElementType::dynamic),
                                      testing::Values(ElementType::dynamic),
                                      testing::ValuesIn(inputShapes_5D)),
                     testing::ValuesIn(filterCPUSpecificParams(cpuParams_HybridLayout_5D)),
                     testing::Values(emptyFusingSpec),
                     testing::ValuesIn(additionalConfigFP32()));

const auto params_MultiAxis_6D = testing::Combine(testing::Combine(testing::ValuesIn(axes6D),
                                                                   testing::Values(ov::test::utils::OpType::VECTOR),
                                                                   testing::ValuesIn(keepDims()),
                                                                   testing::ValuesIn(reductionTypes()),
                                                                   testing::ValuesIn(inpOutPrc()),
                                                                   testing::Values(ElementType::dynamic),
                                                                   testing::Values(ElementType::dynamic),
                                                                   testing::ValuesIn(inputShapes_6D_dyn)),
                                                  testing::Values(emptyCPUSpec),
                                                  testing::Values(emptyFusingSpec),
                                                  testing::ValuesIn(additionalConfigFP32()));

const auto params_Int32 = testing::Combine(testing::Combine(testing::ValuesIn(axes()),
                                                            testing::Values(ov::test::utils::OpType::VECTOR),
                                                            testing::ValuesIn(keepDims()),
                                                            testing::ValuesIn(reductionTypesInt32()),
                                                            testing::Values(ElementType::i32),
                                                            testing::Values(ElementType::dynamic),
                                                            testing::Values(ElementType::dynamic),
                                                            testing::ValuesIn(inputShapes_Int32_dyn)),
                                           testing::Values(emptyCPUSpec),
                                           testing::Values(emptyFusingSpec),
                                           testing::ValuesIn(additionalConfigFP32()));

const auto params_NativeInt32 = testing::Combine(testing::Combine(testing::ValuesIn(axes()),
                                                                  testing::Values(ov::test::utils::OpType::VECTOR),
                                                                  testing::ValuesIn(keepDims()),
                                                                  testing::ValuesIn(reductionTypesNativeInt32()),
                                                                  testing::Values(ElementType::i32),
                                                                  testing::Values(ElementType::dynamic),
                                                                  testing::Values(ElementType::dynamic),
                                                                  testing::ValuesIn(inputShapes_NativeInt32_dyn)),
                                                 testing::Values(emptyCPUSpec),
                                                 testing::Values(emptyFusingSpec),
                                                 testing::ValuesIn(additionalConfigFP32()));

const auto params_NativeInt32Gather =
    testing::Combine(testing::Combine(testing::ValuesIn(axesGather),
                                      testing::Values(ov::test::utils::OpType::VECTOR),
                                      testing::ValuesIn(keepDims()),
                                      testing::ValuesIn(reductionTypesNativeInt32()),
                                      testing::Values(ElementType::i32),
                                      testing::Values(ElementType::dynamic),
                                      testing::Values(ElementType::dynamic),
                                      testing::ValuesIn(inputShapes_NativeInt32Gather_dyn)),
                     testing::Values(emptyCPUSpec),
                     testing::Values(emptyFusingSpec),
                     testing::ValuesIn(additionalConfigFP32()));

const auto params_NHWC_SmallChannel =
    testing::Combine(testing::Combine(testing::ValuesIn(axesHW),
                                      testing::Values(ov::test::utils::OpType::VECTOR),
                                      testing::Values(true),
                                      testing::ValuesIn(reductionTypes()),
                                      testing::ValuesIn(inpOutPrc()),
                                      testing::Values(ElementType::dynamic),
                                      testing::Values(ElementType::dynamic),
                                      testing::ValuesIn(inputShapes_SmallChannel_dyn)),
                     testing::ValuesIn(filterCPUSpecificParams(cpuParams_NHWC_4D)),
                     testing::Values(emptyFusingSpec),
                     testing::ValuesIn(additionalConfig()));

const auto params_SingleBatch = testing::Combine(testing::Combine(testing::ValuesIn(axes()),
                                                                  testing::Values(ov::test::utils::OpType::VECTOR),
                                                                  testing::Values(true),
                                                                  testing::ValuesIn(reductionTypes()),
                                                                  testing::ValuesIn(inpOutPrc()),
                                                                  testing::Values(ElementType::dynamic),
                                                                  testing::Values(ElementType::dynamic),
                                                                  testing::ValuesIn(inputShapes_SingleBatch_dyn)),
                                                 testing::ValuesIn(filterCPUSpecificParams(cpuParams_NHWC_4D)),
                                                 testing::Values(emptyFusingSpec),
                                                 testing::ValuesIn(additionalConfig()));

INSTANTIATE_TEST_SUITE_P(smoke_Reduce_OneAxis_CPU,
                         ReduceCPULayerTest,
                         params_OneAxis,
                         ReduceCPULayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_Reduce_EmptyAxes_CPU,
                         ReduceCPULayerTest,
                         params_EmptyAxes,
                         ReduceCPULayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_Reduce_MultiAxis_4D_CPU,
                         ReduceCPULayerTest,
                         params_MultiAxis_4D,
                         ReduceCPULayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_Reduce_MultiAxis_5D_CPU,
                         ReduceCPULayerTest,
                         params_MultiAxis_5D,
                         ReduceCPULayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_Reduce_MultiAxis_4D_Hybrid_CPU,
                         ReduceCPULayerTest,
                         params_MultiAxis_4D_Hybrid,
                         ReduceCPULayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_Reduce_MultiAxis_5D_Hybrid_CPU,
                         ReduceCPULayerTest,
                         params_MultiAxis_5D_Hybrid,
                         ReduceCPULayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_Reduce_MultiAxis_6D_CPU,
                         ReduceCPULayerTest,
                         params_MultiAxis_6D,
                         ReduceCPULayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_Reduce_Int32_CPU, ReduceCPULayerTest, params_Int32, ReduceCPULayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_Reduce_NativeInt32_CPU,
                         ReduceCPULayerTest,
                         params_NativeInt32,
                         ReduceCPULayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_Reduce_NativeInt32Gather_CPU,
                         ReduceCPULayerTest,
                         params_NativeInt32Gather,
                         ReduceCPULayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_Reduce_NHWC_SmallChannel_CPU,
                         ReduceCPULayerTest,
                         params_NHWC_SmallChannel,
                         ReduceCPULayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_Reduce_SingleBatch_CPU,
                         ReduceCPULayerTest,
                         params_SingleBatch,
                         ReduceCPULayerTest::getTestCaseName);

/* ================================ 1.2 No fusion - Logical ================================ */
const auto params_OneAxis_Logical = testing::Combine(testing::Combine(testing::ValuesIn(axes()),
                                                                      testing::ValuesIn(opTypes()),
                                                                      testing::ValuesIn(keepDims()),
                                                                      testing::ValuesIn((reductionLogicalTypes)),
                                                                      testing::Values(ElementType::boolean),
                                                                      testing::Values(ElementType::dynamic),
                                                                      testing::Values(ElementType::dynamic),
                                                                      testing::ValuesIn(inputShapes_dyn)),
                                                     testing::Values(emptyCPUSpec),
                                                     testing::Values(emptyFusingSpec),
                                                     testing::ValuesIn(additionalConfigFP32()));

const auto params_MultiAxis_4D_Logical =
    testing::Combine(testing::Combine(testing::ValuesIn(axesND()),
                                      testing::Values(ov::test::utils::OpType::VECTOR),
                                      testing::Values(true),
                                      testing::ValuesIn((reductionLogicalTypes)),
                                      testing::Values(ElementType::boolean),
                                      testing::Values(ElementType::dynamic),
                                      testing::Values(ElementType::dynamic),
                                      testing::ValuesIn(inputShapes_dyn)),
                     testing::ValuesIn(filterCPUSpecificParams(cpuParams_4D)),
                     testing::Values(emptyFusingSpec),
                     testing::ValuesIn(additionalConfigFP32()));

const auto params_MultiAxis_5D_Logical =
    testing::Combine(testing::Combine(testing::ValuesIn(axes5D),
                                      testing::Values(ov::test::utils::OpType::VECTOR),
                                      testing::Values(true),
                                      testing::ValuesIn((reductionLogicalTypes)),
                                      testing::Values(ElementType::boolean),
                                      testing::Values(ElementType::dynamic),
                                      testing::Values(ElementType::dynamic),
                                      testing::ValuesIn(inputShapes_5D)),
                     testing::ValuesIn(filterCPUSpecificParams(cpuParams_5D)),
                     testing::Values(emptyFusingSpec),
                     testing::ValuesIn(additionalConfigFP32()));

const auto params_MultiAxis_4D_Hybrid_Logical =
    testing::Combine(testing::Combine(testing::ValuesIn(axesND()),
                                      testing::Values(ov::test::utils::OpType::VECTOR),
                                      testing::Values(false),
                                      testing::ValuesIn((reductionLogicalTypes)),
                                      testing::Values(ElementType::boolean),
                                      testing::Values(ElementType::dynamic),
                                      testing::Values(ElementType::dynamic),
                                      testing::ValuesIn(inputShapes_dyn)),
                     testing::ValuesIn(filterCPUSpecificParams(cpuParams_HybridLayout_4D)),
                     testing::Values(emptyFusingSpec),
                     testing::ValuesIn(additionalConfigFP32()));

const auto params_MultiAxis_5D_Hybrid_Logical =
    testing::Combine(testing::Combine(testing::ValuesIn(axes5D),
                                      testing::Values(ov::test::utils::OpType::VECTOR),
                                      testing::Values(false),
                                      testing::ValuesIn((reductionLogicalTypes)),
                                      testing::Values(ElementType::boolean),
                                      testing::Values(ElementType::dynamic),
                                      testing::Values(ElementType::dynamic),
                                      testing::ValuesIn(inputShapes_5D)),
                     testing::ValuesIn(filterCPUSpecificParams(cpuParams_HybridLayout_5D)),
                     testing::Values(emptyFusingSpec),
                     testing::ValuesIn(additionalConfigFP32()));

const auto params_MultiAxis_6D_Logical =
    testing::Combine(testing::Combine(testing::ValuesIn(axes6D),
                                      testing::Values(ov::test::utils::OpType::VECTOR),
                                      testing::ValuesIn(keepDims()),
                                      testing::ValuesIn((reductionLogicalTypes)),
                                      testing::Values(ElementType::boolean),
                                      testing::Values(ElementType::dynamic),
                                      testing::Values(ElementType::dynamic),
                                      testing::ValuesIn(inputShapes_6D_dyn)),
                     testing::Values(emptyCPUSpec),
                     testing::Values(emptyFusingSpec),
                     testing::ValuesIn(additionalConfigFP32()));

INSTANTIATE_TEST_SUITE_P(smoke_Reduce_OneAxis_Logical_CPU,
                         ReduceCPULayerTest,
                         params_OneAxis_Logical,
                         ReduceCPULayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_Reduce_MultiAxis_4D_Logical_CPU,
                         ReduceCPULayerTest,
                         params_MultiAxis_4D_Logical,
                         ReduceCPULayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_Reduce_MultiAxis_5D_Logical_CPU,
                         ReduceCPULayerTest,
                         params_MultiAxis_5D_Logical,
                         ReduceCPULayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_Reduce_MultiAxis_4D_Hybrid_Logical_CPU,
                         ReduceCPULayerTest,
                         params_MultiAxis_4D_Hybrid_Logical,
                         ReduceCPULayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_Reduce_MultiAxis_5D_Hybrid_Logical_CPU,
                         ReduceCPULayerTest,
                         params_MultiAxis_5D_Hybrid_Logical,
                         ReduceCPULayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_Reduce_MultiAxis_6D_Logical_CPU,
                         ReduceCPULayerTest,
                         params_MultiAxis_6D_Logical,
                         ReduceCPULayerTest::getTestCaseName);

/* ================================ 2.1 Fusion - KeepDims ================================ */
const auto params_OneAxis_fusing = testing::Combine(testing::Combine(testing::ValuesIn(axes()),
                                                                     testing::ValuesIn(opTypes()),
                                                                     testing::Values(true),
                                                                     testing::ValuesIn(reductionTypesFusing),
                                                                     testing::ValuesIn(inpOutPrc()),
                                                                     testing::Values(ElementType::dynamic),
                                                                     testing::Values(ElementType::dynamic),
                                                                     testing::ValuesIn(inputShapes_dyn)),
                                                    testing::Values(emptyCPUSpec),
                                                    testing::ValuesIn(fusingParamsSet),
                                                    testing::ValuesIn(additionalConfig()));

const auto params_MultiAxis_3D_fusing =
    testing::Combine(testing::Combine(testing::Values(axes()[2]),
                                      testing::Values(ov::test::utils::OpType::VECTOR),
                                      testing::Values(true),
                                      testing::Values(ov::test::utils::ReductionType::Sum),
                                      testing::ValuesIn(inpOutPrc()),
                                      testing::Values(ElementType::dynamic),
                                      testing::Values(ElementType::dynamic),
                                      testing::ValuesIn(inputShapes_3D_fuse_dyn)),
                     testing::ValuesIn(filterCPUSpecificParams(cpuParams_3D)),
                     testing::Values(fusingFakeQuantizePerChannelRelu, fusingScaleShift),
                     testing::ValuesIn(additionalConfig()));

const auto params_MultiAxis_4D_fusing =
    testing::Combine(testing::Combine(testing::ValuesIn(axesND()),
                                      testing::Values(ov::test::utils::OpType::VECTOR),
                                      testing::Values(true),
                                      testing::ValuesIn(reductionTypesFusing),
                                      testing::ValuesIn(inpOutPrc()),
                                      testing::Values(ElementType::dynamic),
                                      testing::Values(ElementType::dynamic),
                                      testing::ValuesIn(inputShapes_dyn)),
                     testing::ValuesIn(filterCPUSpecificParams(cpuParams_4D)),
                     testing::ValuesIn(fusingParamsSet),
                     testing::ValuesIn(additionalConfig()));

const auto params_MultiAxis_5D_fusing =
    testing::Combine(testing::Combine(testing::ValuesIn(axes5D),
                                      testing::Values(ov::test::utils::OpType::VECTOR),
                                      testing::Values(true),
                                      testing::ValuesIn(reductionTypesFusing),
                                      testing::ValuesIn(inpOutPrc()),
                                      testing::Values(ElementType::dynamic),
                                      testing::Values(ElementType::dynamic),
                                      testing::ValuesIn(inputShapes_5D)),
                     testing::ValuesIn(filterCPUSpecificParams(cpuParams_5D)),
                     testing::ValuesIn(fusingParamsSet),
                     testing::ValuesIn(additionalConfig()));

const auto params_LowPrecision_fusing =
    testing::Combine(testing::Combine(testing::ValuesIn(axesNDFusing),
                                      testing::Values(ov::test::utils::OpType::VECTOR),
                                      testing::Values(true),
                                      testing::ValuesIn(reductionTypesFusing),
                                      testing::ValuesIn(inpOutPrc()),
                                      testing::Values(ElementType::dynamic),
                                      testing::Values(ElementType::dynamic),
                                      testing::ValuesIn(inputShapes_dyn)),
                     testing::ValuesIn(filterCPUSpecificParams(cpuParams_4D)),
                     testing::ValuesIn(fusingParamsSet_LowPrecision),
                     testing::ValuesIn(additionalConfig()));

const auto params_DimZero_Arithmetic_fusing =
    testing::Combine(testing::Combine(testing::ValuesIn(axesZeroDimFusing),
                                      testing::Values(ov::test::utils::OpType::VECTOR),
                                      testing::Values(true),
                                      testing::ValuesIn(reductionTypesArithmetic()),
                                      testing::ValuesIn(inpOutPrc()),
                                      testing::Values(ElementType::dynamic),
                                      testing::Values(ElementType::dynamic),
                                      testing::ValuesIn(inputShapes_Dynmic_ZeroDim)),
                     testing::Values(emptyCPUSpec),
                     testing::ValuesIn(fusingParamsFullSet),
                     testing::ValuesIn(additionalConfig()));

const auto params_DimZero_Compare_fusing =
    testing::Combine(testing::Combine(testing::ValuesIn(axesZeroDimFusing),
                                      testing::Values(ov::test::utils::OpType::VECTOR),
                                      testing::Values(true),
                                      testing::ValuesIn(reductionTypesCompare()),
                                      testing::ValuesIn(inpOutPrc()),
                                      testing::Values(ElementType::dynamic),
                                      testing::Values(ElementType::dynamic),
                                      testing::ValuesIn(inputShapes_Dynmic_ZeroDim)),
                     testing::Values(emptyCPUSpec),
                     testing::ValuesIn(fusingParamsFullSet),
                     testing::ValuesIn(additionalConfigFP32()));

INSTANTIATE_TEST_SUITE_P(smoke_Reduce_OneAxis_fusing_CPU,
                         ReduceCPULayerTest,
                         params_OneAxis_fusing,
                         ReduceCPULayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_Reduce_MultiAxis_3D_fusing_CPU,
                         ReduceCPULayerTest,
                         params_MultiAxis_3D_fusing,
                         ReduceCPULayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_Reduce_MultiAxis_4D_fusing_CPU,
                         ReduceCPULayerTest,
                         params_MultiAxis_4D_fusing,
                         ReduceCPULayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_Reduce_MultiAxis_5D_fusing_CPU,
                         ReduceCPULayerTest,
                         params_MultiAxis_5D_fusing,
                         ReduceCPULayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_Reduce_LowPrecision_fusing_CPU,
                         ReduceCPULayerTest,
                         params_LowPrecision_fusing,
                         ReduceCPULayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_Reduce_DimZero_Arithmetic_fusing_CPU,
                         ReduceCPULayerTest,
                         params_DimZero_Arithmetic_fusing,
                         ReduceCPULayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_Reduce_DimZero_Compare_fusing_CPU,
                         ReduceCPULayerTest,
                         params_DimZero_Compare_fusing,
                         ReduceCPULayerTest::getTestCaseName);

/* ================================ 2.2 Fusion - KeepNoDims ================================ */
const auto params_MultiAxis_3D_fusing_KeepNoDims =
    testing::Combine(testing::Combine(testing::Values(axes()[2]),
                                      testing::Values(ov::test::utils::OpType::VECTOR),
                                      testing::Values(false),
                                      testing::Values(ov::test::utils::ReductionType::Sum),
                                      testing::ValuesIn(inpOutPrc()),
                                      testing::Values(ElementType::dynamic),
                                      testing::Values(ElementType::dynamic),
                                      testing::ValuesIn(inputShapes_3D_fuse_dyn)),
                     testing::ValuesIn(filterCPUSpecificParams(cpuParams_3D_KeepNoDims)),
                     testing::Values(fusingScaleShift),
                     testing::ValuesIn(additionalConfig()));

INSTANTIATE_TEST_SUITE_P(smoke_Reduce_MultiAxis_3D_fusing_KeepNoDims_CPU,
                         ReduceCPULayerTest,
                         params_MultiAxis_3D_fusing_KeepNoDims,
                         ReduceCPULayerTest::getTestCaseName);

const auto params_OneAxis_fusing_KeepNoDims = testing::Combine(testing::Combine(testing::ValuesIn(axes()),
                                                                                testing::ValuesIn(opTypes()),
                                                                                testing::Values(false),
                                                                                testing::ValuesIn(reductionTypesFusing),
                                                                                testing::ValuesIn(inpOutPrc()),
                                                                                testing::Values(ElementType::dynamic),
                                                                                testing::Values(ElementType::dynamic),
                                                                                testing::ValuesIn(inputShapes_dyn)),
                                                               testing::Values(emptyCPUSpec),
                                                               testing::ValuesIn(fusingParamsSet_KeepNoDims),
                                                               testing::ValuesIn(additionalConfigFP32()));

const auto params_MultiAxis_4D_Hybrid_fusing_KeepNoDims =
    testing::Combine(testing::Combine(testing::ValuesIn(axesNDFusing),
                                      testing::Values(ov::test::utils::OpType::VECTOR),
                                      testing::Values(false),
                                      testing::ValuesIn(reductionTypesFusing),
                                      testing::ValuesIn(inpOutPrc()),
                                      testing::Values(ElementType::dynamic),
                                      testing::Values(ElementType::dynamic),
                                      testing::ValuesIn(inputShapes_dyn)),
                     testing::ValuesIn(filterCPUSpecificParams(cpuParams_HybridLayout_4D)),
                     testing::ValuesIn(fusingParamsSet_KeepNoDims),
                     testing::ValuesIn(additionalConfigFP32()));

const auto params_MultiAxis_5D_Hybrid_fusing_KeepNoDims =
    testing::Combine(testing::Combine(testing::ValuesIn(axes5DFusing),
                                      testing::Values(ov::test::utils::OpType::VECTOR),
                                      testing::Values(false),
                                      testing::ValuesIn(reductionTypesFusing),
                                      testing::ValuesIn(inpOutPrc()),
                                      testing::Values(ElementType::dynamic),
                                      testing::Values(ElementType::dynamic),
                                      testing::ValuesIn(inputShapes_5D)),
                     testing::ValuesIn(filterCPUSpecificParams(cpuParams_HybridLayout_5D)),
                     testing::ValuesIn(fusingParamsSet_KeepNoDims),
                     testing::ValuesIn(additionalConfigFP32()));

INSTANTIATE_TEST_SUITE_P(smoke_Reduce_OneAxis_fusing_KeepNoDims_CPU,
                         ReduceCPULayerTest,
                         params_OneAxis_fusing_KeepNoDims,
                         ReduceCPULayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_Reduce_MultiAxis_4D_Hybrid_fusing_KeepNoDims_CPU,
                         ReduceCPULayerTest,
                         params_MultiAxis_4D_Hybrid_fusing_KeepNoDims,
                         ReduceCPULayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_Reduce_MultiAxis_5D_Hybrid_fusing_KeepNoDims_CPU,
                         ReduceCPULayerTest,
                         params_MultiAxis_5D_Hybrid_fusing_KeepNoDims,
                         ReduceCPULayerTest::getTestCaseName);

const auto fusingFakeQuantizePerLastAxis = fusingSpecificParams{
    std::make_shared<postNodesMgr>(std::vector<postNodeBuilder>{
        {[](postNodeConfig& cfg) {
             const auto shape = cfg.input->get_output_partial_shape(0);
             ov::Shape newShape(shape.size(), 1);
             newShape.back() = shape[shape.size() - 1].get_length();
             return ov::test::utils::make_fake_quantize(cfg.input, cfg.input->get_element_type(), 256, newShape);
         },
         "FakeQuantize(PerLastAxis)"}}),
    {"FakeQuantize"}};

const std::vector<std::vector<ov::test::InputShape>> inputShapes_3D_static = {{{{}, {{2, 19, 9}}}}};

INSTANTIATE_TEST_SUITE_P(smoke_Reduce_3D_fusing_FQLastAxis_CPU,
                         ReduceCPULayerTest,
                         testing::Combine(testing::Combine(testing::ValuesIn(std::vector<std::vector<int>>{{0}, {1}}),
                                                           testing::Values(ov::test::utils::OpType::VECTOR),
                                                           testing::Values(true),
                                                           testing::Values(ov::test::utils::ReductionType::Sum),
                                                           testing::ValuesIn(inpOutPrc()),
                                                           testing::Values(ElementType::dynamic),
                                                           testing::Values(ElementType::dynamic),
                                                           testing::ValuesIn(inputShapes_3D_static)),
                                          testing::ValuesIn(filterCPUSpecificParams(cpuParams_3D)),
                                          testing::Values(fusingFakeQuantizePerLastAxis),
                                          testing::ValuesIn(additionalConfig())),
                         ReduceCPULayerTest::getTestCaseName);

}  // namespace
}  // namespace Reduce
}  // namespace test
}  // namespace ov
