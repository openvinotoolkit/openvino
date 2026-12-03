
// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <vector>

#include "snippets/fake_quantize_decomposition_test.hpp"
#include "openvino/op/abs.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "openvino/runtime/system_conf.hpp"

using namespace ov::test::snippets;

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(FakeQuantizeDecompositionTest);

namespace {

class FakeQuantizeDecompositionCPU : public FakeQuantizeDecompositionTest {
protected:
    void validate() override {
#if defined(OPENVINO_ARCH_X86_64)
        if (!ov::with_cpu_x86_avx2()) {
            ov::test::SubgraphBaseTest::validate();
            const auto& operation = std::get<1>(GetParam()).first;
            const bool convolution = ov::is_type<ov::op::v1::Convolution>(operation);
            const std::string operationName = operation->get_type_info().name;
            ref_num_nodes = convolution ? 3 : 2;
            ref_num_subgraphs = 0;
            validateNumSubgraphs();

            size_t operationCount = 0;
            size_t fakeQuantizeCount = 0;
            for (const auto& node : compiledModel.get_runtime_model()->get_ops()) {
                const auto& info = node->get_rt_info();
                const auto type = info.at(ov::exec_model_info::LAYER_TYPE).as<std::string>();
                if (type == "FakeQuantize") {
                    ++fakeQuantizeCount;
                    ASSERT_EQ(info.at(ov::exec_model_info::ORIGINAL_NAMES).as<std::string>(), "fakeQuantize");
                    ASSERT_EQ(info.at(ov::exec_model_info::IMPL_TYPE).as<std::string>(), "ref_f32");
                } else if (type == (convolution ? "Convolution" : "Eltwise")) {
                    ++operationCount;
                    ASSERT_EQ(info.at(ov::exec_model_info::ORIGINAL_NAMES).as<std::string>(), operationName);
                    ASSERT_EQ(info.at(ov::exec_model_info::IMPL_TYPE).as<std::string>(),
                              convolution ? "ref_any_f32" : "ref_f32");
                }
            }
            ASSERT_EQ(operationCount, 1);
            ASSERT_EQ(fakeQuantizeCount, 1);
            return;
        }
#endif
        FakeQuantizeDecompositionTest::validate();
    }
};

TEST_P(FakeQuantizeDecompositionCPU, CompareWithRefImpl) {
    run();
}

namespace decompositionInSubgraph {
const std::vector<TestValues> testValuesDecompositionScalars = {
    {
        ov::element::f32,
        ov::Shape{1, 3, 16, 16},
        ov::element::f32,
        1.f,
        {{}, {}, {}, {}},
    },
    {
        ov::element::f16,
        ov::Shape{1, 3, 16, 16},
        ov::element::f16,
        1.f,
        {{}, {}, {}, {}},
    },
};
const std::vector<TestValues> testValuesDecompositionPerChannel = {
    {
        ov::element::f32,
        ov::Shape{1, 3, 16, 16},
        ov::element::f32,
        1.f,
        {{1, 3, 1, 1}, {1, 3, 1, 1}, {1, 3, 1, 1}, {1, 3, 1, 1}},
    },
    {
        ov::element::f16,
        ov::Shape{1, 3, 16, 16},
        ov::element::f16,
        1.f,
        {{1, 3, 1, 1}, {1, 3, 1, 1}, {1, 3, 1, 1}, {1, 3, 1, 1}},
    },
};

const std::vector<TestValues> testValuesDecompositionPerChannelInput = {
    {
        ov::element::f32,
        ov::Shape{1, 3, 16, 16},
        ov::element::f32,
        1.f,
        {{1, 3, 1, 1}, {1, 3, 1, 1}, {}, {}},
    },
        {
        ov::element::f16,
        ov::Shape{1, 3, 16, 16},
        ov::element::f16,
        1.f,
        {{1, 3, 1, 1}, {1, 3, 1, 1}, {}, {}},
    },
};

std::vector<std::pair<std::shared_ptr<ov::Node>, std::pair<std::string, std::string> >> operations = {
    {std::make_shared<ov::op::v0::Abs>(), {"Subgraph", "Abs,fakeQuantize"}},
    {std::make_shared<ov::op::v4::Swish>(), {"Subgraph", "Swish,fakeQuantize"}},
};

INSTANTIATE_TEST_SUITE_P(
    smoke_Snippets_FQDecomposition_Scalars,
    FakeQuantizeDecompositionCPU,
    ::testing::Combine(
        ::testing::ValuesIn(testValuesDecompositionScalars),
        ::testing::ValuesIn(operations),
        ::testing::Values(std::pair<size_t, size_t>{1, 1}),
        ::testing::Values(ov::test::utils::DEVICE_CPU)),
    FakeQuantizeDecompositionTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(
    smoke_Snippets_FQDecomposition_PerChannel,
    FakeQuantizeDecompositionCPU,
    ::testing::Combine(
        ::testing::ValuesIn(testValuesDecompositionPerChannel),
        ::testing::ValuesIn(operations),
        ::testing::Values(std::pair<size_t, size_t>{1, 1}),
        ::testing::Values(ov::test::utils::DEVICE_CPU)),
    FakeQuantizeDecompositionTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(
    smoke_Snippets_FQDecomposition_PerChannel_Input,
    FakeQuantizeDecompositionCPU,
    ::testing::Combine(
        ::testing::ValuesIn(testValuesDecompositionPerChannelInput),
        ::testing::ValuesIn(operations),
        ::testing::Values(std::pair<size_t, size_t>{1, 1}),
        ::testing::Values(ov::test::utils::DEVICE_CPU)),
    FakeQuantizeDecompositionTest::getTestCaseName);
}  // namespace decompositionInSubgraph

#ifdef OPENVINO_ARCH_X86_64
namespace legacyFuse {
const std::vector<TestValues> testValuesLegacyFuse = {
    {
        ov::element::f32,
        ov::Shape{1, 3, 16, 16},
        ov::element::f32,
        1.f,
        {{1, 3, 1, 1}, {1, 3, 1, 1}, {}, {}}
    },
    {
        ov::element::f32,
        ov::Shape{1, 3, 16, 16},
        ov::element::f32,
        1.f,
        {{}, {}, {1, 3, 1, 1}, {1, 3, 1, 1}}
    },
    {
        ov::element::f32,
        ov::Shape{1, 3, 16, 16},
        ov::element::f32,
        1.f,
        {{}, {}, {}, {}}
    },
    {
        ov::element::f32,
        ov::Shape{1, 3, 16, 16},
        ov::element::f32,
        1.f,
        {{1, 3, 1, 1}, {1, 3, 1, 1}, {1, 3, 1, 1}, {1, 3, 1, 1}}
    },
};

std::vector<std::pair<std::shared_ptr<ov::Node>, std::pair<std::string, std::string>>> operations = {
    {std::make_shared<ov::op::v1::Convolution>(), {"Convolution", "Convolution,fakeQuantize"}},
};

INSTANTIATE_TEST_SUITE_P(
    smoke_Snippets,
    FakeQuantizeDecompositionCPU,
    ::testing::Combine(
        ::testing::ValuesIn(testValuesLegacyFuse),
        ::testing::ValuesIn(operations),
        // reorder (nChw[16|8]c) + Convolution(with internal weight reordering) + reorder(nchw)
        ::testing::Values(std::pair<size_t, size_t>{3, 0}),
        ::testing::Values(ov::test::utils::DEVICE_CPU)),
    FakeQuantizeDecompositionTest::getTestCaseName);
}  // namespace legacyFuse
#endif

}  // namespace
