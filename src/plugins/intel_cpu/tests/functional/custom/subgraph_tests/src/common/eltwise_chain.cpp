// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "custom/subgraph_tests/src/classes/eltwise_chain.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

#include "common_test_utils/node_builders/constant.hpp"
#include "common_test_utils/node_builders/eltwise.hpp"
#include "common_test_utils/ov_tensor_utils.hpp"
#include "internal_properties.hpp"
#include "openvino/op/abs.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/negative.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "openvino/runtime/properties.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"

using namespace CPUTestUtils;

namespace ov {
namespace test {
using namespace ov::test::utils;
using namespace ov::test::eltwise_chain;

namespace {

ov::Tensor inferEltwise(ov::Core& core,
                        const std::shared_ptr<ov::op::v0::Parameter>& param,
                        const ov::Output<ov::Node>& result,
                        const ov::Tensor& input,
                        const ov::AnyMap& config) {
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{result}, ov::ParameterVector{param});
    auto request = core.compile_model(model, ov::test::utils::DEVICE_CPU, config).create_infer_request();
    request.set_input_tensor(input);
    request.infer();
    return request.get_output_tensor();
}

TEST(EltwiseChain, smoke_SignedUnaryWrapsAtMinimum) {
    ov::Core core;
    const ov::AnyMap config{ov::hint::inference_precision(ov::element::f32),
                            ov::intel_cpu::snippets_mode(ov::intel_cpu::SnippetsMode::DISABLE)};
    auto check = [&](auto min_value, const ov::element::Type type) {
        using T = decltype(min_value);
        // Exercise a full vector and the scalar tail with the same signed minimum.
        std::array<T, 17> values{min_value, -100, 0, 2, 127};
        values.back() = min_value;
        const ov::Shape shape{values.size()};
        const ov::Tensor input(type, shape, values.data());
        for (bool negate : {false, true}) {
            SCOPED_TRACE(::testing::Message() << type << ", negate=" << negate);
            const auto param = std::make_shared<ov::op::v0::Parameter>(type, shape);
            ov::Output<ov::Node> unary;
            if (negate) {
                unary = std::make_shared<ov::op::v0::Negative>(param);
            } else {
                unary = std::make_shared<ov::op::v0::Abs>(param);
            }
            std::array<T, 17> expected{min_value, 100, 0, 2, 127};
            expected.back() = min_value;
            if (negate) {
                expected[3] = -2;
                expected[4] = -127;
            }
            auto check_output = [&](const ov::Tensor& output) {
                const auto* actual = output.data<const T>();
                for (size_t i = 0; i < expected.size(); ++i) {
                    EXPECT_EQ(actual[i], expected[i]) << "index " << i;
                }
            };
            check_output(inferEltwise(core, param, unary, input, config));
#if defined(OPENVINO_ARCH_X86_64)
            check_output(inferEltwise(core,
                                      param,
                                      unary,
                                      input,
                                      {ov::intel_cpu::snippets_mode(ov::intel_cpu::SnippetsMode::IGNORE_CALLBACK)}));
#endif
            for (bool use_maximum : {false, true}) {
                SCOPED_TRACE(::testing::Message() << "maximum=" << use_maximum);
                auto value = unary;
                if (use_maximum) {
                    auto zero = ov::op::v0::Constant::create(type, {}, {0});
                    value = std::make_shared<ov::op::v1::Maximum>(unary, zero);
                }
                const auto result = std::make_shared<ov::op::v0::Convert>(value, ov::element::f32);
                const ov::Tensor output = inferEltwise(core, param, result, input, config);
                const auto* actual = output.data<const float>();
                for (size_t i = 0; i < expected.size(); ++i) {
                    const auto expected_float = static_cast<float>(expected[i]);
                    EXPECT_EQ(actual[i], use_maximum ? std::max(0.f, expected_float) : expected_float) << "index " << i;
                }
            }
        }
    };
    check(std::numeric_limits<int8_t>::min(), ov::element::i8);
    check(std::numeric_limits<int32_t>::min(), ov::element::i32);
}

template <typename Unary>
void checkExactI32Unary(int32_t expected, ov::intel_cpu::SnippetsMode mode) {
    const auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{17});
    const auto unary = std::make_shared<Unary>(input);
    const std::shared_ptr<ov::Model> model =
        std::make_shared<ov::Model>(ov::OutputVector{unary}, ov::ParameterVector{input});
    ov::Core core;
    auto compiled = core.compile_model(model,
                                       ov::test::utils::DEVICE_CPU,
                                       ov::hint::inference_precision(ov::element::f32),
                                       ov::intel_cpu::snippets_mode(mode));
    for (const auto& node : compiled.get_runtime_model()->get_ordered_ops()) {
        const auto& info = node->get_rt_info();
        if (info.at(ov::exec_model_info::LAYER_TYPE).as<std::string>() == "Eltwise") {
            const auto& impl = info.at(ov::exec_model_info::IMPL_TYPE).as<std::string>();
            if (impl == "ref_f32" || impl == "acl_f32") {
                GTEST_SKIP() << "Selected floating-point fallback: " << impl;
            }
        }
    }

    auto request = compiled.create_infer_request();
    auto tensor = request.get_input_tensor();
    std::fill_n(tensor.data<int32_t>(), tensor.get_size(), 16777217);
    request.infer();
    const auto output = request.get_output_tensor();
    const auto* values = output.data<const int32_t>();
    for (size_t i = 0; i < output.get_size(); ++i) {
        EXPECT_EQ(values[i], expected) << "index " << i;
    }
}

TEST(EltwiseChain, smoke_AbsPreservesExactI32) {
    checkExactI32Unary<ov::op::v0::Abs>(16777217, ov::intel_cpu::SnippetsMode::DISABLE);
#if defined(OPENVINO_ARCH_X86_64)
    checkExactI32Unary<ov::op::v0::Abs>(16777217, ov::intel_cpu::SnippetsMode::IGNORE_CALLBACK);
#endif
}

TEST(EltwiseChain, smoke_NegativePreservesExactI32) {
    checkExactI32Unary<ov::op::v0::Negative>(-16777217, ov::intel_cpu::SnippetsMode::DISABLE);
#if defined(OPENVINO_ARCH_X86_64)
    checkExactI32Unary<ov::op::v0::Negative>(-16777217, ov::intel_cpu::SnippetsMode::IGNORE_CALLBACK);
#endif
}

// Transformations::Snippets skips tokenization on Android even in IGNORE_CALLBACK mode.
#if defined(OPENVINO_ARCH_ARM64) && !defined(ANDROID) && !defined(__ANDROID__)
TEST(EltwiseChain, smoke_SnippetsClampSaturatesSignedByte) {
    std::array<int8_t, 17> values{};
    const ov::Shape shape{values.size()};
    const auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::i8, shape);
    const auto clamp = std::make_shared<ov::op::v0::Clamp>(param, 200, 300);
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{clamp}, ov::ParameterVector{param});
    ov::Core core;
    auto compiled = core.compile_model(model,
                                       ov::test::utils::DEVICE_CPU,
                                       ov::intel_cpu::snippets_mode(ov::intel_cpu::SnippetsMode::IGNORE_CALLBACK));
    CheckNumberOfNodesWithType(compiled, "Subgraph", 1);
    auto request = compiled.create_infer_request();
    request.set_input_tensor(ov::Tensor(ov::element::i8, shape, values.data()));
    request.infer();
    const auto output = request.get_output_tensor();
    const auto* actual = output.data<const int8_t>();
    for (size_t i = 0; i < values.size(); ++i) {
        EXPECT_EQ(actual[i], 127) << "index " << i;
    }
}
#endif

#if defined(OPENVINO_ARCH_ARM64)
TEST(EltwiseChain, smoke_ConvertBeforeAbs) {
    std::array<int32_t, 17> values{std::numeric_limits<int32_t>::min(), -2, 0, 2};
    values.back() = values.front();
    const ov::Shape shape{values.size()};
    const ov::Tensor input(ov::element::i32, shape, values.data());
    const auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, shape);
    const auto convert = std::make_shared<ov::op::v0::Convert>(param, ov::element::f16);
    const auto abs = std::make_shared<ov::op::v0::Abs>(convert);
    ov::Core core;
    const auto output =
        inferEltwise(core, param, abs, input, {ov::intel_cpu::snippets_mode(ov::intel_cpu::SnippetsMode::DISABLE)});
    const auto* actual = output.data<const ov::float16>();
    EXPECT_EQ(static_cast<float>(actual[0]), std::numeric_limits<float>::infinity());
    EXPECT_EQ(static_cast<float>(actual[1]), 2.f);
    EXPECT_EQ(static_cast<float>(actual[2]), 0.f);
    EXPECT_EQ(static_cast<float>(actual[3]), 2.f);
    EXPECT_EQ(static_cast<float>(actual[values.size() - 1]), std::numeric_limits<float>::infinity());
}
#endif

#if defined(OPENVINO_ARCH_X86_64)
TEST(EltwiseChain, smoke_SignedByteNarrowingDependsOnProducer) {
    std::array<int8_t, 17> values{};
    const ov::Shape shape{values.size()};
    const ov::Tensor input(ov::element::i8, shape, values.data());
    const auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::i8, shape);
    const auto clamp = std::make_shared<ov::op::v0::Clamp>(param, 200, 300);
    const auto two = ov::op::v0::Constant::create(ov::element::i8, {}, {2});
    const auto product = std::make_shared<ov::op::v1::Multiply>(param, two);
    ov::Core core;
    for (const auto mode : {ov::intel_cpu::SnippetsMode::DISABLE, ov::intel_cpu::SnippetsMode::IGNORE_CALLBACK}) {
        SCOPED_TRACE(::testing::Message() << mode);
        const ov::AnyMap config{ov::intel_cpu::snippets_mode(mode)};
        auto check = [&](const ov::Output<ov::Node>& node, int8_t value, int8_t expected) {
            values.fill(value);
            const auto output = inferEltwise(core, param, node, input, config);
            const auto* actual = output.data<const int8_t>();
            for (size_t i = 0; i < values.size(); ++i) {
                EXPECT_EQ(actual[i], expected) << "index " << i;
            }
        };
        // Both widened operations produce 200.
        check(clamp, 0, 127);
        check(product, 100, -56);
        check(std::make_shared<ov::op::v0::Abs>(clamp), 0, 127);
        const auto capped = std::make_shared<ov::op::v0::Clamp>(param, -128, 3);
        check(std::make_shared<ov::op::v0::Abs>(capped), -128, -128);
    }
}
#endif

INSTANTIATE_TEST_SUITE_P(smoke_EltwiseChain,
                         EltwiseChainTest,
                         ::testing::Combine(::testing::ValuesIn(static_shapes_to_test_representation(inputShapes())),
                                            ::testing::Values(InputLayerType::CONSTANT),
                                            ::testing::ValuesIn(inputPrecisions()),
                                            ::testing::ValuesIn(eltwiseOps()),
                                            ::testing::Values(PostNode::EMPTY),
                                            ::testing::Values(ov::element::dynamic),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU)),
                         EltwiseChainTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(
    smoke_EltwiseChain_MergeConvert,
    EltwiseChainTest,
    ::testing::Combine(::testing::ValuesIn(static_shapes_to_test_representation(inputShapesConvert())),
                       ::testing::Values(InputLayerType::CONSTANT),
                       ::testing::ValuesIn(inputPrecisionsConvert()),
                       ::testing::ValuesIn(eltwiseOpsConvert()),
                       ::testing::Values(PostNode::EMPTY),
                       ::testing::Values(ov::element::f32),
                       ::testing::Values(ov::test::utils::DEVICE_CPU)),
    EltwiseChainTest::getTestCaseName);

std::vector<std::vector<ov::Shape>> inputShapesFQ = {
    {{1, 2, 2, 3}, {1, 2, 2, 3}, {1, 2, 2, 3}, {1, 2, 2, 3}},
    {{2, 33, 5, 5}, {2, 33, 5, 5}, {2, 33, 1, 5}, {2, 33, 5, 5}},
    {{2, 33, 5, 17}, {2, 33, 5, 17}, {2, 33, 5, 17}, {2, 33, 5, 17}},
    {{2, 33, 5, 256}, {2, 33, 5, 256}, {2, 33, 5, 256}, {2, 33, 5, 256}},
    {{2, 5, 7, 5}, {2, 5, 1, 5}, {2, 5, 7, 5}, {2, 5, 7, 5}},
    {{2, 17, 7, 5}, {2, 17, 7, 5}, {2, 17, 7, 5}, {2, 17, 7, 5}},
    {{2, 256, 7, 5}, {2, 256, 7, 5}, {2, 256, 1, 5}, {2, 256, 7, 5}},
    {{1, 36, 34, 34}, {1, 36, 34, 34}, {1, 36, 34, 34}, {1, 36, 34, 34}},
    {{1, 12, 1, 1, 6}, {1, 12, 5, 1, 6}, {3, 12, 1, 5, 1}, {3, 12, 5, 1, 1}},
    {{1, 12, 1, 1, 6}, {1, 12, 5, 5, 6}, {3, 12, 1, 5, 1}, {3, 12, 5, 5, 1}},
    {{1, 12, 1, 1, 1}, {1, 12, 5, 1, 7}, {3, 12, 1, 5, 7}, {3, 12, 5, 1, 7}},
    {{1, 7, 1, 1, 12}, {1, 7, 5, 1, 12}, {3, 7, 1, 5, 12}, {3, 7, 5, 1, 12}},
    {{1, 7, 1, 1, 12, 3, 7}, {1, 7, 5, 1, 12, 3, 7}, {3, 7, 1, 5, 12, 3, 7}, {3, 7, 5, 1, 12, 3, 7}},
    {{1, 7, 1, 1, 12, 3, 1}, {1, 7, 5, 1, 12, 3, 7}, {3, 7, 1, 5, 12, 1, 7}, {3, 7, 5, 1, 12, 3, 1}}
};

std::vector<std::vector<ElementType>> inputPrecisionsFQ {
        { ElementType::f32, ElementType::f32, ElementType::f32, ElementType::f32 }
};

INSTANTIATE_TEST_SUITE_P(smoke_EltwiseChainWithFQ,
                         EltwiseChainTest,
                         ::testing::Combine(::testing::ValuesIn(static_shapes_to_test_representation(inputShapesFQ)),
                                            ::testing::Values(InputLayerType::CONSTANT),
                                            ::testing::ValuesIn(inputPrecisionsFQ),
                                            ::testing::ValuesIn(eltwiseOps()),
                                            ::testing::Values(PostNode::QUANTIZE),
                                            ::testing::Values(ov::element::dynamic),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU)),
                         EltwiseChainTest::getTestCaseName);

// =============================================== dynamic ==============================================
std::vector<std::vector<InputShape>> inputShapes_dyn = {
    {
        // inp1
        {
            // dynamic
            {-1, -1, -1},
            // target
            {
                {1, 2, 3},
                {5, 2, 7},
                {3, 1, 10},
            }
        },
        // inp2
        {
            // dynamic
            {-1},
            // target
            {
                {3}, {7}, {1},
            }
        },
        // inp3
        {
            // dynamic
            {-1},
            // target
            {
                {3}, {1}, {1}
            }
        },
        // inp4
        {
            // dynamic
            {-1},
            // target
            {
                {3}, {1}, {1}
            }
        }
    },
    {
        // inp1
        {
            // dynamic
            {-1, -1, -1, -1},
            // target
            {
                {1, 12, 5, 5},
                {5, 16, 1, 5},
                {2, 1, 1, 5},
            }
        },
        // inp2
        {
            // dynamic
            {-1, -1},
            // target
            {
                {5, 5}, {1, 5}, {5, 1},
            }
        },
        // inp3
        {
            // dynamic
            {-1, -1, -1},
            // target
            {
                {12, 5, 5},
                {1, 5, 1},
                {16, 5, 5},
            }
        },
        // inp4
        {
            // dynamic
            {-1},
            // target
            {
                {1}, {1}, {5}
            }
        }
    },
    {
        // inp1
        {
            // dynamic
            {-1, -1, -1, -1},
            // target
            {
                {1, 2, 2, 3},
                {2, 33, 5, 5},
                {2, 33, 5, 17},
                {2, 33, 5, 256},
                {2, 5, 7, 5},
                {2, 17, 7, 5},
                {2, 256, 7, 5},
                {1, 36, 34, 34},
            }
        },
        // inp2
        {
            // dynamic
            {-1, -1, -1, -1},
            // target
            {
                {1, 2, 2, 3},
                {2, 33, 5, 5},
                {2, 33, 5, 17},
                {2, 33, 5, 256},
                {2, 5, 1, 5},
                {2, 17, 7, 5},
                {2, 256, 7, 5},
                {1, 36, 34, 34},
            }
        },
        // inp3
        {
            // dynamic
            {-1, -1, -1, -1},
            // target
            {
                {1, 2, 2, 3},
                {2, 33, 1, 5},
                {2, 33, 5, 17},
                {2, 33, 5, 256},
                {2, 5, 7, 5},
                {2, 17, 7, 5},
                {2, 256, 1, 5},
                {1, 36, 34, 34}
            }
        },
        // inp4
        {
            // dynamic
            {-1, -1, -1, -1},
            // target
            {
                {1, 2, 2, 3},
                {2, 33, 5, 5},
                {2, 33, 5, 17},
                {2, 33, 5, 256},
                {2, 5, 7, 5},
                {2, 17, 7, 5},
                {2, 256, 7, 5},
                {1, 36, 34, 34}
            }
        }
    },
    {
        // inp1
        {
            // dynamic
            {-1, -1, -1, -1, -1},
            // target
            {
                {1, 12, 1, 1, 6},
                {1, 12, 1, 1, 6},
                {1, 12, 1, 1, 1},
                {1, 7, 1, 1, 12},
            }
        },
        // inp2
        {
            // dynamic
            {-1, -1, -1, -1, -1},
            // target
            {
                {1, 12, 5, 1, 6},
                {1, 12, 5, 5, 6},
                {1, 12, 5, 1, 7},
                {1, 7, 5, 1, 12},
            }
        },
        // inp3
        {
            // dynamic
            {-1, -1, -1, -1, -1},
            // target
            {
                {3, 12, 1, 5, 1},
                {3, 12, 1, 5, 1},
                {3, 12, 1, 5, 7},
                {3, 7, 1, 5, 12}
            }
        },
        // inp4
        {
            // dynamic
            {-1, -1, -1, -1, -1},
            // target
            {
                {3, 12, 5, 1, 1},
                {3, 12, 5, 5, 1},
                {3, 12, 5, 1, 7},
                {3, 7, 5, 1, 12}
            }
        }
    },
    {
        // inp1
        {
            // dynamic
            {-1, -1, -1, -1, -1, -1, -1},
            // target
            {
                {1, 7, 1, 1, 12, 3, 7},
                {1, 7, 1, 1, 12, 3, 1},
                {5, 7, 1, 2, 12, 1, 8},
            }
        },
        // inp2
        {
            // dynamic
            {-1, -1, -1, -1, -1, -1, -1},
            // target
            {
                {1, 7, 5, 1, 12, 3, 7},
                {1, 7, 5, 1, 12, 3, 7},
                {1, 7, 5, 1, 12, 3, 8},
            }
        },
        // inp3
        {
            // dynamic
            {-1, -1, -1, -1, -1, -1, -1},
            // target
            {
                {3, 7, 1, 5, 12, 3, 7},
                {3, 7, 1, 5, 12, 1, 7},
                {5, 1, 1, 2, 12, 1, 8},
            }
        },
        // inp4
        {
            // dynamic
            {-1, -1, -1, -1, -1, -1, -1},
            // target
            {
                {3, 7, 5, 1, 12, 3, 7},
                {3, 7, 5, 1, 12, 3, 1},
                {1, 7, 5, 1, 12, 3, 1}
            }
        }
    }
};

INSTANTIATE_TEST_SUITE_P(smoke_EltwiseChain_dyn,
                         EltwiseChainTest,
                         ::testing::Combine(::testing::ValuesIn(inputShapes_dyn),
                                            ::testing::Values(InputLayerType::PARAMETER),
                                            ::testing::ValuesIn(inputPrecisions()),
                                            ::testing::ValuesIn(eltwiseOps()),
                                            ::testing::Values(PostNode::EMPTY),
                                            ::testing::Values(ov::element::dynamic),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU)),
                         EltwiseChainTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_EltwiseChainWithSoftSign_dyn,
                         EltwiseChainTest,
                         ::testing::Combine(::testing::ValuesIn(inputShapes_dyn),
                                            ::testing::Values(InputLayerType::PARAMETER),
                                            ::testing::ValuesIn(inputPrecisions()),
                                            ::testing::ValuesIn(eltwiseOps()),
                                            ::testing::Values(PostNode::SOFTSIGN),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU)),
                         EltwiseChainTest::getTestCaseName);

}  // namespace
}  // namespace test
}  // namespace ov
