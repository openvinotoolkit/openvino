// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "snippets/group_normalization.hpp"
#include "common_test_utils/test_constants.hpp"
#include "openvino/runtime/system_conf.hpp"

namespace ov {
namespace test {
namespace snippets {

namespace {

const std::vector<ov::Shape> inputShape = {
    {3, 8},
    {3, 8, 1},
    {3, 8, 7},
    {3, 8, 16},
    {3, 8, 21},
    {1, 4, 8, 8},
    {1, 8, 1, 22},
    {1, 16, 1, 33},
    {1, 4, 1, 1, 34},
    {1, 8, 1, 8, 2, 2},
    {1, 8, 1, 8, 2, 2, 2}
};

const std::vector<size_t> numGroups = {
    2, 4,
};

std::vector<GroupNormalizationParams> groupNormalizationParams() {
    bool useSnippets = true;
#if defined(OPENVINO_ARCH_X86_64)
    useSnippets = ov::with_cpu_x86_avx2();
#endif
    std::vector<GroupNormalizationParams> params;
    for (const auto& shape : ov::test::static_shapes_to_test_representation(inputShape)) {
        for (const auto groups : numGroups) {
            const size_t nodes = useSnippets ? 1 : (shape.second.front().size() == 2 ? 8 : 7);
            params.emplace_back(shape, groups, 0.0001F, nodes, useSnippets ? 1 : 0, ov::test::utils::DEVICE_CPU);
        }
    }
    return params;
}

INSTANTIATE_TEST_SUITE_P(smoke_Snippets_GroupNormalization, GroupNormalization,
                     ::testing::ValuesIn(groupNormalizationParams()),
                     GroupNormalization::getTestCaseName);

} // namespace

} // namespace snippets
} // namespace test
} // namespace ov