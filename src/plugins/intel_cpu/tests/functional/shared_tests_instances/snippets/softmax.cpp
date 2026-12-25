// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "snippets/softmax.hpp"
#include "common_test_utils/test_constants.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "openvino/runtime/system_conf.hpp"

namespace ov {
namespace test {
namespace snippets {

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(SoftmaxSum);

namespace {

size_t expectedSubgraphs() {
#if defined(OPENVINO_ARCH_X86_64)
    return ov::with_cpu_x86_avx2() ? 1 : 0;
#else
    return 1;
#endif
}

class SoftmaxSumCPU : public SoftmaxSum {
protected:
    void validate() override {
        if (expectedSubgraphs() != 0) {
            SnippetsTestsCommon::validate();
            return;
        }

        ov::test::SubgraphBaseTest::validate();
        size_t softmaxCount = 0;
        size_t eltwiseCount = 0;
        size_t reorderCount = 0;
        for (const auto& node : compiledModel.get_runtime_model()->get_ops()) {
            const auto& info = node->get_rt_info();
            const auto type = info.at(ov::exec_model_info::LAYER_TYPE).as<std::string>();
            if (type == "Softmax") {
                ++softmaxCount;
                ASSERT_EQ(info.at(ov::exec_model_info::IMPL_TYPE).as<std::string>(), "ref_any_f32");
            } else if (type == "Eltwise") {
                ++eltwiseCount;
                ASSERT_EQ(info.at(ov::exec_model_info::IMPL_TYPE).as<std::string>(), "ref_f32");
            } else if (type == "Reorder") {
                ++reorderCount;
            }
        }
        ASSERT_EQ(softmaxCount, 2);
        ASSERT_EQ(eltwiseCount, 1);
        ASSERT_LE(reorderCount, 1);
        ref_num_nodes = 3 + reorderCount;
        ref_num_subgraphs = 0;
        validateNumSubgraphs();
    }
};

TEST_P(SoftmaxSumCPU, CompareWithRefImpl) {
    run();
}

const std::vector<std::vector<InputShape>> inputShape = {
    {{{}, {{1, 16}}}},
    {{{}, {{1, 32}}}},
    {{{}, {{1, 1}}}},
    {{{}, {{1, 9}}}},
    {{{}, {{1, 17}}}},
    {{{}, {{1, 19}}}},
    {{{}, {{1, 49}}}},
    {{{}, {{1, 50}}}},
    {{{}, {{5, 16}}}},
    {{{}, {{5, 32}}}},
    {{{}, {{5, 1}}}},
    {{{}, {{5, 9}}}},
    {{{}, {{5, 17}}}},
    {{{}, {{5, 19}}}},
    {{{}, {{5, 49}}}},
    {{{}, {{5, 50}}}},
    {{{}, {{1, 3, 128, 128}}}},
    {{{}, {{1, 3, 128, 129}}}},
    {{{}, {{1, 3, 128, 130}}}},
    {{{}, {{1, 3, 128, 1}}}},
    {{{}, {{1, 3, 128, 9}}}},
    {{{}, {{1, 3, 128, 16}}}},
    {{{}, {{1, 3, 128, 17}}}},
    {{{}, {{1, 3, 128, 20}}}},
    // DS
    {{{-1, -1}, {{1, 16}, {1, 32}, {1, 1}, {1, 9}, {1, 17}, {1, 19}, {1, 49}, {1, 50}, {5, 16}, {1, 16}, {1, 9}}}},
    {{{-1, -1, -1, -1}, {{1, 3, 128, 128}, {1, 3, 128, 129}, {1, 3, 128, 130}, {1, 3, 128, 1}, {1, 3, 128, 16}, {1, 3, 128, 1}}}},
    {{{-1, -1, -1, 128}, {{1, 3, 128, 128}, {1, 3, 128, 128}, {1, 3, 64, 128}, {1, 3, 32, 128}, {1, 3, 64, 128}, {1, 3, 32, 128}}}},
    {{{-1, -1, -1, 130}, {{1, 3, 8, 130}, {1, 3, 18, 130}, {1, 3, 8, 130}, {1, 3, 32, 130}, {1, 3, 18, 130}, {1, 3, 32, 130}}}},
    {{{-1, -1, 128, -1}, {{1, 3, 128, 128}, {1, 3, 128, 129}, {1, 3, 128, 130}, {1, 3, 128, 1}, {1, 3, 128, 16}, {1, 3, 128, 1}}}},
};

INSTANTIATE_TEST_SUITE_P(smoke_Snippets_Softmax, Softmax,
                     ::testing::Combine(
                             ::testing::ValuesIn(inputShape),
                             ::testing::Values(-1),
                             ::testing::Values(1),
                             ::testing::Values(expectedSubgraphs()),
                             ::testing::Values(ov::test::utils::DEVICE_CPU)),
                     Softmax::getTestCaseName);

const std::vector<std::vector<InputShape>> inputShapesPair = {
    {{{}, {{1, 5, 16, 35}}}, {{}, {{1, 5, 16, 35}}}},
    {{{}, {{1, 5, 16,  1}}}, {{}, {{1, 5, 16, 35}}}},
    {{{}, {{1, 5, 16, 35}}}, {{}, {{1, 5,  1,  1}}}},
    {{{}, {{1, 5, 16,  1}}}, {{}, {{1, 5, 16,  1}}}},
    {{{}, {{1, 5, 16, 35}}}, {{}, {{1, 5,  1, 35}}}},
    {{{}, {{1, 5,  1, 35}}}, {{}, {{1, 5,  1, 35}}}},
    // DS
    {{{-1, -1, -1, -1}, {{1, 5, 16, 35}, {1, 5, 16, 32}, {1, 5, 16, 35}}},
     {{-1, -1, -1, -1}, {{1, 5, 16, 35}, {1, 5, 16, 32}, {1, 5, 16, 35}}}},
    {{{-1, {1, 8}, {1, 16}, {1, 16}}, {{1, 3, 1, 8}, {1, 8, 16, 16}, {1, 3, 1, 8}}},
     {{-1, {1, 8}, -1, {1, 16}}, {{1, 3, 2, 8}, {2, 1, 1, 16}, {1, 3, 2, 8}}}},
    {{{-1, -1, -1, 128}, {{1, 5, 32, 128}, {1, 5, 16, 128}, {1, 5, 32, 128}}},
     {{-1, -1, -1, 128}, {{1, 5, 32, 128}, {1, 5, 16, 128}, {1, 5, 1, 128}}}},
    {{{-1, -1, -1, 130}, {{1, 5, 16, 130}, {1, 5, 32, 130}, {1, 5, 32, 130}}},
     {{-1, -1, -1, 130}, {{1, 1, 1, 130}, {1, 1, 1, 130}, {1, 5, 32, 130}}}},
    {{{-1, -1, 32, -1}, {{1, 5, 32, 35}, {1, 5, 32, 32}, {1, 5, 32, 35}, {1, 5, 32, 35}}},
     {{-1, -1, -1, -1}, {{1, 5, 32, 35}, {1, 5, 32, 32}, {1, 5, 32, 35}, {1, 5, 32, 35}}}},
    {{{-1, -1, 5, -1}, {{1, 1, 5, 35}, {1, 3, 5, 32}, {1, 5, 5, 18}, {1, 2, 5, 35}}},
     {{-1, -1, 5, -1}, {{1, 1, 5, 35}, {1, 1, 5, 32}, {1, 5, 5, 18}, {1, 2, 5, 35}}}},
};

INSTANTIATE_TEST_SUITE_P(smoke_Snippets_AddSoftmax, AddSoftmax,
                     ::testing::Combine(
                             ::testing::ValuesIn(inputShapesPair),
                             ::testing::Values(-1),
                             ::testing::Values(expectedSubgraphs() ? 1 : 2),
                             ::testing::Values(expectedSubgraphs()),
                             ::testing::Values(ov::test::utils::DEVICE_CPU)),
                     AddSoftmax::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_Snippets_SoftmaxSum, SoftmaxSumCPU,
                     ::testing::Combine(
                             ::testing::ValuesIn(inputShapesPair),
                             ::testing::Values(-1),
                             ::testing::Values(1),
                             ::testing::Values(1),
                             ::testing::Values(ov::test::utils::DEVICE_CPU)),
                     SoftmaxSum::getTestCaseName);
} // namespace
} // namespace snippets
} // namespace test
} // namespace ov