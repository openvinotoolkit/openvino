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

// Reference implementation testing of ACL unsupported case
INSTANTIATE_TEST_SUITE_P(
        smoke_Reduce_EmptyAxes_CPU_ref,
        ReduceCPULayerTest,
        params_EmptyAxes_ref,
        ReduceCPULayerTest::getTestCaseName
);

using ReductionType = ov::test::utils::ReductionType;

// Single-axis f32 Min/Max (rank < 6) is executed by ACL.
// Multi-axis cases are split into single-axis reductions by ConvertReduceMultiAxis.
const auto reduceNaNAclCases = [] {
    std::vector<ReduceLayerCPUTestParamSet> cases;
    for (const auto type : {ReductionType::Min, ReductionType::Max}) {
        cases.push_back(reduceNaNParams(type, {5}, {0}, {}, "acl"));
        cases.push_back(reduceNaNParams(type, {33}, {0}, {}, "acl"));
        cases.push_back(reduceNaNParams(type, {1, 3, 2, 3}, {3}, {nchw}, "acl"));
        cases.push_back(reduceNaNParams(type, {1, 19, 2, 17}, {1, 2, 3}, {nchw}, "acl"));
    }
    return cases;
}();

INSTANTIATE_TEST_SUITE_P(smoke_ReduceNaN_ACL,
                         ReduceNaNLayerTest,
                         testing::ValuesIn(reduceNaNAclCases),
                         ReduceNaNLayerTest::getTestCaseName);

// 6D input is not supported by ACL, so the reference implementation is used.
INSTANTIATE_TEST_SUITE_P(smoke_ReduceMaxNaN_ref,
                         ReduceNaNLayerTest,
                         testing::Values(reduceNaNParams(ReductionType::Max, {2, 2, 2, 1, 1, 1}, {0, 2}, {}, "ref")),
                         ReduceNaNLayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_ReduceNonFinite,
                         ReduceNonFiniteLayerTest,
                         testing::Values(reduceNaNParams(ReductionType::Min, {2, 17}, {1}, {}, "acl"),
                                         reduceNaNParams(ReductionType::Max, {2, 17}, {1}, {}, "acl"),
                                         reduceNaNParams(ReductionType::Min, {2, 2, 2, 1, 1, 1}, {0, 2}, {}, "ref")),
                         ReduceNonFiniteLayerTest::getTestCaseName);

}  // namespace
}  // namespace Reduce
}  // namespace test
}  // namespace ov
