// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "custom/single_layer_tests/classes/reduce.hpp"

#include "utils/cpu_test_utils.hpp"
#include "utils/fusing_test_utils.hpp"

using namespace CPUTestUtils;

namespace ov {
namespace test {
namespace Reduce {
namespace {

using ReductionType = ov::test::utils::ReductionType;

// Reduce has no JIT implementation on RISC-V, so all cases use the reference implementation.
const auto reduceNaNRefCases = [] {
    std::vector<ReduceLayerCPUTestParamSet> cases;
    for (const auto type : {ReductionType::Min, ReductionType::Max}) {
        cases.push_back(reduceNaNParams(type, {5}, {0}, {}, "ref"));
        cases.push_back(reduceNaNParams(type, {33}, {0}, {}, "ref"));
        cases.push_back(reduceNaNParams(type, {1, 3, 2, 3}, {3}, {nchw}, "ref"));
        cases.push_back(reduceNaNParams(type, {1, 19, 2, 17}, {1, 2, 3}, {nchw}, "ref"));
    }
    cases.push_back(reduceNaNParams(ReductionType::Max, {2, 2, 2, 1, 1, 1}, {0, 2}, {}, "ref"));
    return cases;
}();

INSTANTIATE_TEST_SUITE_P(smoke_ReduceNaN_ref,
                         ReduceNaNLayerTest,
                         testing::ValuesIn(reduceNaNRefCases),
                         ReduceNaNLayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_ReduceNonFinite_ref,
                         ReduceNonFiniteLayerTest,
                         testing::Values(reduceNaNParams(ReductionType::Min, {2, 17}, {1}, {}, "ref"),
                                         reduceNaNParams(ReductionType::Max, {2, 17}, {1}, {}, "ref"),
                                         reduceNaNParams(ReductionType::Min, {2, 2, 2, 1, 1, 1}, {0, 2}, {}, "ref")),
                         ReduceNonFiniteLayerTest::getTestCaseName);

}  // namespace
}  // namespace Reduce
}  // namespace test
}  // namespace ov
