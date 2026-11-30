// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "custom/single_layer_tests/classes/reduce.hpp"
#include "utils/cpu_test_utils.hpp"
#include "utils/filter_cpu_info.hpp"
#include "utils/fusing_test_utils.hpp"
#include "ov_lpt_models/common/builders.hpp"
#include "common_test_utils/node_builders/fake_quantize.hpp"

using namespace CPUTestUtils;

namespace ov {
namespace test {
namespace Reduce {
namespace {

std::vector<std::vector<ov::test::InputShape>> inputShapes_5D = {
    {{{}, {{2, 19, 2, 2, 9}}}},
};

std::vector<std::vector<ov::test::InputShape>> inputShapes_5D_ZeroDim = {
    {{{}, {{2, 19, 0, 2, 9}}}},
    {{{}, {{2, 19, 0, 2, 0}}}},
};

std::vector<std::vector<ov::test::InputShape>> inputShapes_EmptyAxes = {
    {{{}, {{2, 19, 2, 9}}}},
};

const std::vector<std::vector<int>> axes5D = {
        {2, 4},
        {1, 2, 4},
};

std::vector<CPUSpecificParams> cpuParams_5D = {
        CPUSpecificParams({ndhwc}, {ndhwc}, {}, {}),
        CPUSpecificParams({ncdhw}, {ncdhw}, {}, {}),
};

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

const std::vector<std::vector<int>> axes5D_ref = {
        {0}
};

std::vector<CPUSpecificParams> cpuParams_5D_ref = {
        CPUSpecificParams({ncdhw}, {ncdhw}, {"ref"}, {"ref"}),
};

std::vector<std::map<std::string, ov::element::Type>> config_infer_prec_f32 = {
        {{ov::hint::inference_precision.name(), ov::element::f32}}
    };

const auto params_MultiAxis_5D_ref = testing::Combine(testing::Combine(testing::ValuesIn(axes5D_ref),
                                                                       testing::Values(ov::test::utils::OpType::VECTOR),
                                                                       testing::Values(true),
                                                                       testing::ValuesIn(reductionTypes()),
                                                                       testing::ValuesIn(inpOutPrc()),
                                                                       testing::Values(ElementType::dynamic),
                                                                       testing::Values(ElementType::dynamic),
                                                                       testing::ValuesIn(inputShapes_5D)),
                                                      testing::ValuesIn(filterCPUSpecificParams(cpuParams_5D_ref)),
                                                      testing::Values(emptyFusingSpec),
                                                      testing::ValuesIn(config_infer_prec_f32));

const auto params_MultiAxis_5D_ZeroDim_ref =
    testing::Combine(testing::Combine(testing::ValuesIn(axes5D),
                                      testing::Values(ov::test::utils::OpType::VECTOR),
                                      testing::Values(true),
                                      testing::ValuesIn(reductionTypes()),
                                      testing::ValuesIn(inpOutPrc()),
                                      testing::Values(ElementType::dynamic),
                                      testing::Values(ElementType::dynamic),
                                      testing::ValuesIn(inputShapes_5D_ZeroDim)),
                     testing::ValuesIn(filterCPUSpecificParams(cpuParams_5D_ref)),
                     testing::Values(emptyFusingSpec),
                     testing::ValuesIn(additionalConfigFP32()));

// An empty input under f16 runs on the reference implementation, registered in f32 only: the node must write its
// initial values (lowest value for ReduceMax, highest for ReduceMin, 1 for ReduceProd) in f32, not in f16.
std::vector<CPUSpecificParams> cpuParams_5D_ref_f32 = {
    // "$/" keeps "ref_f32" as the expected type whatever the inference precision
    CPUSpecificParams({ncdhw}, {ncdhw}, {"ref"}, {"ref_f32$/"}),
};

std::vector<std::map<std::string, ov::element::Type>> config_infer_prec_f16 = {
    {{ov::hint::inference_precision.name(), ov::element::f16}}};

const auto params_MultiAxis_5D_ZeroDim_f16_ref =
    testing::Combine(testing::Combine(testing::ValuesIn(axes5D),
                                      testing::Values(ov::test::utils::OpType::VECTOR),
                                      testing::Values(true),
                                      testing::ValuesIn(reductionTypes()),
                                      testing::Values(ElementType::f32),
                                      testing::Values(ElementType::dynamic),
                                      testing::Values(ElementType::dynamic),
                                      testing::ValuesIn(inputShapes_5D_ZeroDim)),
                     testing::ValuesIn(filterCPUSpecificParams(cpuParams_5D_ref_f32)),
                     testing::Values(emptyFusingSpec),
                     testing::ValuesIn(config_infer_prec_f16));

// The same for an empty i32 input: the initial values (lowest value for ReduceMax, highest for ReduceMin, 1 for
// ReduceProd) are written in f32 and converted to i32 by the output Reorder.
std::vector<ov::test::utils::ReductionType> reductionTypesInt32AndNative() {
    auto types = reductionTypesInt32();
    types.insert(types.end(), reductionTypesNativeInt32().begin(), reductionTypesNativeInt32().end());
    return types;
}

const auto params_MultiAxis_5D_ZeroDim_i32_ref =
    testing::Combine(testing::Combine(testing::ValuesIn(axes5D),
                                      testing::Values(ov::test::utils::OpType::VECTOR),
                                      testing::Values(true),
                                      testing::ValuesIn(reductionTypesInt32AndNative()),
                                      testing::Values(ElementType::i32),
                                      testing::Values(ElementType::dynamic),
                                      testing::Values(ElementType::dynamic),
                                      testing::ValuesIn(inputShapes_5D_ZeroDim)),
                     testing::ValuesIn(filterCPUSpecificParams(cpuParams_5D_ref_f32)),
                     testing::Values(emptyFusingSpec),
                     testing::ValuesIn(additionalConfigFP32()));

std::vector<CPUSpecificParams> cpuParams_4D_ref = {
        CPUSpecificParams({nchw}, {nchw}, {"ref"}, {"ref"}),
};

// An empty axes list reduces nothing, so the output keeps the shape of the input.
// ACL has no reduction primitive for such a list, so the reference implementation is
// used, and it is registered with the f32 precision only.
const auto params_EmptyAxes_ref =
    testing::Combine(testing::Combine(testing::Values(std::vector<int>{}),
                                      testing::Values(ov::test::utils::OpType::VECTOR),
                                      testing::Values(false),
                                      testing::ValuesIn(reductionTypes()),
                                      testing::ValuesIn(inpOutPrc()),
                                      testing::Values(ElementType::dynamic),
                                      testing::Values(ElementType::dynamic),
                                      testing::ValuesIn(inputShapes_EmptyAxes)),
                     testing::ValuesIn(filterCPUSpecificParams(cpuParams_4D_ref)),
                     testing::Values(emptyFusingSpec),
                     testing::ValuesIn(additionalConfigFP32()));

//There are dedicated instences of smoke_Reduce_MultiAxis_5D_CPU test in arm and x64 folders
//because ACL does not support 0 as reduction axis
INSTANTIATE_TEST_SUITE_P(
        smoke_Reduce_MultiAxis_5D_CPU,
        ReduceCPULayerTest,
        params_MultiAxis_5D,
        ReduceCPULayerTest::getTestCaseName
);

// Reference implementation testing of ACL unsupported case
INSTANTIATE_TEST_SUITE_P(
        smoke_Reduce_MultiAxis_5D_CPU_ref,
        ReduceCPULayerTest,
        params_MultiAxis_5D_ref,
        ReduceCPULayerTest::getTestCaseName
);

INSTANTIATE_TEST_SUITE_P(
        smoke_Reduce_MultiAxis_5D_ZeroDim_CPU_ref,
        ReduceCPULayerTest,
        params_MultiAxis_5D_ZeroDim_ref,
        ReduceCPULayerTest::getTestCaseName
);

INSTANTIATE_TEST_SUITE_P(smoke_Reduce_MultiAxis_5D_ZeroDim_f16_CPU_ref,
                         ReduceCPULayerTest,
                         params_MultiAxis_5D_ZeroDim_f16_ref,
                         ReduceCPULayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_Reduce_MultiAxis_5D_ZeroDim_i32_CPU_ref,
                         ReduceCPULayerTest,
                         params_MultiAxis_5D_ZeroDim_i32_ref,
                         ReduceCPULayerTest::getTestCaseName);

// Reference implementation testing of ACL unsupported case
INSTANTIATE_TEST_SUITE_P(
        smoke_Reduce_EmptyAxes_CPU_ref,
        ReduceCPULayerTest,
        params_EmptyAxes_ref,
        ReduceCPULayerTest::getTestCaseName
);

// A long reduction axis under f16. The inputs are integers in [0, 10), exact in f16, while the partial sums exceed
// 2048 where the f16 step is 2. ACL splits the work over the non-reduced axis, and slices narrower than 8 elements
// take a scalar loop that accumulates in f32: with a non-reduced axis of 4096 (axis 1) or 2048 (innermost axis), each
// thread gets at least 8 elements on machines with up to 585 or 292 threads, so the f16 vector loop is exercised. On
// the innermost axis ACL sums 8 lanes separately, so the axis has 8192 elements: each lane sum reaches about 4600.
// Prod is left out: its inputs are in [0.5, 1.5) and a product of 1024 of them underflows. Min and Max check that the
// exact f16 reductions still run.
const auto params_LongAxis_f16 = [](std::vector<int> axes, std::vector<std::vector<ov::test::InputShape>> shapes) {
    return testing::Combine(testing::Combine(testing::Values(axes),
                                             testing::Values(ov::test::utils::OpType::VECTOR),
                                             testing::ValuesIn(keepDims()),
                                             testing::Values(ov::test::utils::ReductionType::Mean,
                                                             ov::test::utils::ReductionType::Sum,
                                                             ov::test::utils::ReductionType::L1,
                                                             ov::test::utils::ReductionType::L2,
                                                             ov::test::utils::ReductionType::Min,
                                                             ov::test::utils::ReductionType::Max),
                                             testing::ValuesIn(inpOutPrc()),
                                             testing::Values(ElementType::dynamic),
                                             testing::Values(ElementType::dynamic),
                                             testing::ValuesIn(shapes)),
                            testing::Values(emptyCPUSpec),
                            testing::Values(emptyFusingSpec),
                            testing::ValuesIn(config_infer_prec_f16));
};

INSTANTIATE_TEST_SUITE_P(
    smoke_Reduce_LongAxis_f16_CPU,
    ReduceCPULayerTest,
    params_LongAxis_f16({1}, {{{{}, {{1, 1024, 4096}}}}, {{{1, -1, 4096}, {{1, 512, 4096}, {1, 1024, 4096}}}}}),
    ReduceCPULayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(
    smoke_Reduce_LongInnerAxis_f16_CPU,
    ReduceCPULayerTest,
    params_LongAxis_f16({2}, {{{{}, {{1, 2048, 8192}}}}, {{{1, 2048, -1}, {{1, 2048, 4096}, {1, 2048, 8192}}}}}),
    ReduceCPULayerTest::getTestCaseName);

}  // namespace
}  // namespace Reduce
}  // namespace test
}  // namespace ov
