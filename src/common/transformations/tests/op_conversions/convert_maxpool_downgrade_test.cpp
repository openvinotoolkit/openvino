// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/op_conversions/convert_maxpool_downgrade.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <sstream>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/max_pool.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "transformations/common_optimizations/common_optimizations.hpp"

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v3 = ov::op::v3;
namespace v8 = ov::op::v8;
namespace v14 = ov::op::v14;

namespace {

template <typename T>
void expect_typed_tensor_eq(const ov::Tensor& actual, const ov::Tensor& expected) {
    ASSERT_EQ(actual.get_shape(), expected.get_shape());
    ASSERT_EQ(actual.get_element_type(), expected.get_element_type());
    const auto* actual_data = actual.data<const T>();
    const auto* expected_data = expected.data<const T>();
    for (size_t i = 0; i < expected.get_size(); ++i) {
        if constexpr (std::is_floating_point_v<T>) {
            ASSERT_NEAR(actual_data[i], expected_data[i], 1e-5f) << "at " << i;
        } else {
            ASSERT_EQ(actual_data[i], expected_data[i]) << "at " << i;
        }
    }
}

void expect_tensor_eq(const ov::Tensor& actual, const ov::Tensor& expected) {
    switch (expected.get_element_type()) {
    case ov::element::f32:
        expect_typed_tensor_eq<float>(actual, expected);
        break;
    case ov::element::i8:
        expect_typed_tensor_eq<int8_t>(actual, expected);
        break;
    case ov::element::u8:
        expect_typed_tensor_eq<uint8_t>(actual, expected);
        break;
    case ov::element::i32:
        expect_typed_tensor_eq<int32_t>(actual, expected);
        break;
    case ov::element::i64:
        expect_typed_tensor_eq<int64_t>(actual, expected);
        break;
    default:
        FAIL() << "Unsupported element type: " << expected.get_element_type();
    }
}

void expect_template_models_match(const std::shared_ptr<ov::Model>& expected_model,
                                  const std::shared_ptr<ov::Model>& actual_model,
                                  const ov::Tensor& input_data) {
    const auto expected = ov::test::utils::infer_on_template(expected_model, {input_data});
    const auto actual = ov::test::utils::infer_on_template(actual_model, {input_data});
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        expect_tensor_eq(actual[i], expected[i]);
    }
}

template <typename T>
ov::Tensor make_patterned_tensor(const ov::element::Type& et, const ov::Shape& shape) {
    ov::Tensor tensor(et, shape);
    auto* data = tensor.data<T>();
    for (size_t i = 0; i < tensor.get_size(); ++i) {
        if constexpr (std::is_unsigned_v<T>) {
            data[i] = static_cast<T>(((i * 37 + 11) % 200) + 1);
        } else {
            // Strictly negative non-monotonic values avoid argmax ties and catch broken -inf -> 0 int casts.
            data[i] = static_cast<T>(-static_cast<int64_t>(((i * 19 + 5) % 90) + 1));
        }
    }
    return tensor;
}

ov::Tensor make_input_tensor(const ov::element::Type& et, const ov::Shape& shape) {
    switch (et) {
    case ov::element::f32:
        return make_patterned_tensor<float>(et, shape);
    case ov::element::i8:
        return make_patterned_tensor<int8_t>(et, shape);
    case ov::element::u8:
        return make_patterned_tensor<uint8_t>(et, shape);
    case ov::element::i32:
        return make_patterned_tensor<int32_t>(et, shape);
    default:
        OPENVINO_THROW("Unsupported element type: ", et);
    }
}

ov::Output<ov::Node> make_dynamic_stop(const ov::Output<ov::Node>& input,
                                       const std::shared_ptr<v0::Constant>& axes,
                                       const std::vector<int64_t>& offsets_vals,
                                       const std::vector<int64_t>& steps_vals) {
    const auto shape_of = std::make_shared<v3::ShapeOf>(input, ov::element::i64);
    const auto zero = v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
    const auto lengths = std::make_shared<v8::Gather>(shape_of, axes, zero);
    const auto offsets = v0::Constant::create(ov::element::i64, ov::Shape{offsets_vals.size()}, offsets_vals);
    const auto shifted = std::make_shared<v1::Add>(lengths, offsets);
    const auto steps = v0::Constant::create(ov::element::i64, ov::Shape{steps_vals.size()}, steps_vals);
    return std::make_shared<v1::Divide>(shifted, steps);
}

ov::OutputVector slice_outputs(const ov::OutputVector& outputs,
                               const std::shared_ptr<v0::Constant>& axes,
                               const ov::Output<ov::Node>& stop) {
    const auto n = axes->get_shape()[0];
    const auto start = v0::Constant::create(ov::element::i64, ov::Shape{n}, std::vector<int64_t>(n, 0));
    const auto step = v0::Constant::create(ov::element::i64, ov::Shape{n}, std::vector<int64_t>(n, 1));
    ov::OutputVector sliced;
    sliced.reserve(outputs.size());
    for (const auto& out : outputs) {
        sliced.push_back(std::make_shared<v8::Slice>(out, start, stop, step, axes));
    }
    return sliced;
}

std::shared_ptr<ov::Model> create_v14_model(const ov::op::RoundingType rounding_type,
                                            const ov::PartialShape& input_shape) {
    const auto input = std::make_shared<v0::Parameter>(ov::element::f32, input_shape);
    const auto max_pool_v14 = std::make_shared<v14::MaxPool>(input,
                                                             ov::Strides{2, 2},
                                                             ov::Strides{1, 1},
                                                             ov::Shape{1, 1},
                                                             ov::Shape{1, 1},
                                                             ov::Shape{2, 2},
                                                             rounding_type,
                                                             ov::op::PadType::EXPLICIT,
                                                             ov::element::i64,
                                                             2);
    max_pool_v14->set_friendly_name("max_pool_v14");
    return std::make_shared<ov::Model>(max_pool_v14->outputs(), ov::ParameterVector{input});
}

std::shared_ptr<ov::Model> create_v8_model(const ov::op::RoundingType rounding_type) {
    const auto input = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{1, 3, 64, 64});
    const auto max_pool_v8 = std::make_shared<v8::MaxPool>(input,
                                                           ov::Strides{2, 2},
                                                           ov::Strides{1, 1},
                                                           ov::Shape{1, 1},
                                                           ov::Shape{1, 1},
                                                           ov::Shape{2, 2},
                                                           rounding_type,
                                                           ov::op::PadType::EXPLICIT,
                                                           ov::element::i64,
                                                           2);
    max_pool_v8->set_friendly_name("max_pool_v8");
    return std::make_shared<ov::Model>(max_pool_v8->outputs(), ov::ParameterVector{input});
}

std::shared_ptr<ov::Model> create_v8_sliced_model(const ov::PartialShape& input_shape,
                                                  const ov::Strides& strides,
                                                  const ov::Strides& dilations,
                                                  const ov::Shape& pads_begin,
                                                  const ov::Shape& pads_end,
                                                  const ov::Shape& kernel,
                                                  const std::vector<int64_t>& axes_vals,
                                                  const std::vector<int64_t>& static_stops_vals,
                                                  const std::vector<int64_t>& offsets_vals,
                                                  const std::vector<int64_t>& steps_vals,
                                                  bool use_static_stops,
                                                  int64_t axis = 0) {
    const auto input = std::make_shared<v0::Parameter>(ov::element::f32, input_shape);
    const auto max_pool_v8 = std::make_shared<v8::MaxPool>(input,
                                                           strides,
                                                           dilations,
                                                           pads_begin,
                                                           pads_end,
                                                           kernel,
                                                           ov::op::RoundingType::CEIL,
                                                           ov::op::PadType::EXPLICIT,
                                                           ov::element::i64,
                                                           axis);
    const auto axes = v0::Constant::create(ov::element::i64, ov::Shape{axes_vals.size()}, axes_vals);
    const ov::Output<ov::Node> stop =
        use_static_stops
            ? v0::Constant::create(ov::element::i64, ov::Shape{static_stops_vals.size()}, static_stops_vals)
            : make_dynamic_stop(input, axes, offsets_vals, steps_vals);
    return std::make_shared<ov::Model>(slice_outputs(max_pool_v8->outputs(), axes, stop), ov::ParameterVector{input});
}

std::shared_ptr<ov::Model> create_v14_window_in_padding_model(const ov::PartialShape& shape) {
    const auto input = std::make_shared<v0::Parameter>(ov::element::f32, shape);
    const auto max_pool = std::make_shared<v14::MaxPool>(input,
                                                         ov::Strides{4, 4},
                                                         ov::Strides{1, 1},
                                                         ov::Shape{0, 0},
                                                         ov::Shape{3, 3},
                                                         ov::Shape{4, 4},
                                                         ov::op::RoundingType::CEIL_TORCH);
    return std::make_shared<ov::Model>(max_pool->outputs(), ov::ParameterVector{input});
}

class ConvertMaxPool14ToMaxPool8Tests : public TransformationTestsF {
public:
    ConvertMaxPool14ToMaxPool8Tests() {
        comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
        comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<ov::pass::ConvertMaxPool14ToMaxPool8>();
    }

    void TearDown() override {
        if (!m_template_inputs.empty()) {
            m_original = model->clone();
        }
        TransformationTestsF::TearDown();
        if (m_post_check) {
            m_post_check(model);
        }
        for (const auto& data : m_template_inputs) {
            expect_template_models_match(m_original, model, data);
        }
    }

    void verify_on_template(ov::Tensor input_data) {
        m_template_inputs.push_back(std::move(input_data));
    }

    void set_post_check(std::function<void(const std::shared_ptr<ov::Model>&)> check) {
        m_post_check = std::move(check);
    }

private:
    std::shared_ptr<ov::Model> m_original;
    std::vector<ov::Tensor> m_template_inputs;
    std::function<void(const std::shared_ptr<ov::Model>&)> m_post_check;
};

}  // namespace

TEST_F(TransformationTestsF, ConvertMaxPool8ToMaxPool1) {
    {
        auto data = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{1, 2, 3});
        auto maxpool_8 = std::make_shared<v8::MaxPool>(data,
                                                       ov::Strides{1},
                                                       ov::Strides{1},
                                                       ov::Shape{0},
                                                       ov::Shape{0},
                                                       ov::Shape{1});
        auto result = std::make_shared<v0::Result>(maxpool_8->output(0));
        model = std::make_shared<ov::Model>(ov::OutputVector{result}, ov::ParameterVector{data});
        manager.register_pass<ov::pass::ConvertMaxPool8ToMaxPool1>();
    }
    {
        auto data = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{1, 2, 3});
        auto maxpool_1 = std::make_shared<v1::MaxPool>(data, ov::Strides{1}, ov::Shape{0}, ov::Shape{0}, ov::Shape{1});
        auto result = std::make_shared<v0::Result>(maxpool_1->output(0));
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{result}, ov::ParameterVector{data});
    }
}

TEST_F(ConvertMaxPool14ToMaxPool8Tests, ConvertMaxPool14ToMaxPool8_ceil_torch_to_ceil) {
    model = create_v14_model(ov::op::RoundingType::CEIL_TORCH, ov::PartialShape{1, 3, 64, 64});
    model_ref = create_v8_model(ov::op::RoundingType::CEIL);
    comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
}

TEST_F(ConvertMaxPool14ToMaxPool8Tests, ConvertMaxPool14ToMaxPool8_ceil_torch_to_ceil_dynamic) {
    const ov::PartialShape dyn_shape{ov::Dimension::dynamic(), 3, ov::Dimension::dynamic(), ov::Dimension::dynamic()};
    model = create_v14_model(ov::op::RoundingType::CEIL_TORCH, dyn_shape);
    model_ref = create_v8_sliced_model(dyn_shape,
                                       ov::Strides{2, 2},
                                       ov::Strides{1, 1},
                                       ov::Shape{1, 1},
                                       ov::Shape{1, 1},
                                       ov::Shape{2, 2},
                                       {2, 3},
                                       {},
                                       {2, 2},
                                       {2, 2},
                                       false,
                                       2);
}

TEST_F(ConvertMaxPool14ToMaxPool8Tests, ConvertMaxPool14ToMaxPool8_ceil_to_ceil) {
    model = create_v14_model(ov::op::RoundingType::CEIL, ov::PartialShape{1, 3, 64, 64});
    model_ref = create_v8_model(ov::op::RoundingType::CEIL);
}

TEST_F(ConvertMaxPool14ToMaxPool8Tests, ConvertMaxPool14ToMaxPool8_floor_to_floor) {
    model = create_v14_model(ov::op::RoundingType::FLOOR, ov::PartialShape{1, 3, 64, 64});
    model_ref = create_v8_model(ov::op::RoundingType::FLOOR);
}

TEST_F(ConvertMaxPool14ToMaxPool8Tests, ConvertMaxPool14ToMaxPool8_incorrect_version) {
    model = create_v8_model(ov::op::RoundingType::CEIL);
}

TEST_F(ConvertMaxPool14ToMaxPool8Tests, ConvertMaxPool14ToMaxPool8_ceil_torch_window_in_padding_static) {
    model = create_v14_window_in_padding_model(ov::PartialShape{1, 3, 7, 7});
    model_ref = create_v8_sliced_model(ov::PartialShape{1, 3, 7, 7},
                                       ov::Strides{4, 4},
                                       ov::Strides{1, 1},
                                       ov::Shape{0, 0},
                                       ov::Shape{3, 3},
                                       ov::Shape{4, 4},
                                       {2, 3},
                                       {2, 2},
                                       {},
                                       {},
                                       true);
    comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
}

TEST_F(ConvertMaxPool14ToMaxPool8Tests, ConvertMaxPool14ToMaxPool8_ceil_torch_window_in_padding_dynamic) {
    model = create_v14_window_in_padding_model(ov::PartialShape{1, 3, -1, -1});
    model_ref = create_v8_sliced_model(ov::PartialShape{1, 3, -1, -1},
                                       ov::Strides{4, 4},
                                       ov::Strides{1, 1},
                                       ov::Shape{0, 0},
                                       ov::Shape{3, 3},
                                       ov::Shape{4, 4},
                                       {2, 3},
                                       {},
                                       {3, 3},
                                       {4, 4},
                                       false);
}

TEST_F(ConvertMaxPool14ToMaxPool8Tests, ConvertMaxPool14ToMaxPool8_ceil_torch_window_in_padding_partially_dynamic) {
    model = create_v14_window_in_padding_model(ov::PartialShape{1, 3, 7, -1});
    model_ref = create_v8_sliced_model(ov::PartialShape{1, 3, 7, -1},
                                       ov::Strides{4, 4},
                                       ov::Strides{1, 1},
                                       ov::Shape{0, 0},
                                       ov::Shape{3, 3},
                                       ov::Shape{4, 4},
                                       {2, 3},
                                       {},
                                       {-5, 3},
                                       {1, 4},
                                       false);
}

TEST_F(ConvertMaxPool14ToMaxPool8Tests, ConvertMaxPool14ToMaxPool8_ceil_torch_window_in_padding_dynamic_rank) {
    model = create_v14_window_in_padding_model(ov::PartialShape::dynamic());
    model_ref = create_v8_sliced_model(ov::PartialShape::dynamic(),
                                       ov::Strides{4, 4},
                                       ov::Strides{1, 1},
                                       ov::Shape{0, 0},
                                       ov::Shape{3, 3},
                                       ov::Shape{4, 4},
                                       {2, 3},
                                       {},
                                       {3, 3},
                                       {4, 4},
                                       false);
    verify_on_template(make_input_tensor(ov::element::f32, ov::Shape{1, 3, 7, 7}));
}

TEST_F(ConvertMaxPool14ToMaxPool8Tests, ConvertMaxPool14ToMaxPool8_ceil_torch_mixed_pad_ge_kernel_and_div_dynamic) {
    const ov::PartialShape shape{1, 2, -1, -1};
    const ov::Strides strides{2, 2}, dilations{1, 1};
    const ov::Shape pads_begin{1, 0}, pads_end{1, 5}, kernel{2, 2};
    {
        const auto input = std::make_shared<v0::Parameter>(ov::element::f32, shape);
        const auto max_pool = std::make_shared<v14::MaxPool>(input,
                                                             strides,
                                                             dilations,
                                                             pads_begin,
                                                             pads_end,
                                                             kernel,
                                                             ov::op::RoundingType::CEIL_TORCH);
        model = std::make_shared<ov::Model>(max_pool->outputs(), ov::ParameterVector{input});
    }
    // Axis 2: pe=1 < K=2, pe+s=3 > 2 -> offset = pb+s-1 = 2, step = 2.
    // Axis 3: pe=5 >= K=2 -> mixed with DIV axis -> offset = pb+(pe-K)+s-1 = 4, step = 2.
    model_ref = create_v8_sliced_model(shape,
                                       strides,
                                       dilations,
                                       pads_begin,
                                       pads_end,
                                       kernel,
                                       {2, 3},
                                       {},
                                       {2, 4},
                                       {2, 2},
                                       false);
    verify_on_template(make_input_tensor(ov::element::f32, ov::Shape{1, 2, 5, 3}));
}

TEST_F(ConvertMaxPool14ToMaxPool8Tests, ConvertMaxPool14ToMaxPool8_ceil_torch_values_only_downgrades_to_v1) {
    const ov::Shape shape{1, 2, 5, 5};
    {
        const auto input = std::make_shared<v0::Parameter>(ov::element::f32, shape);
        const auto max_pool = std::make_shared<v14::MaxPool>(input,
                                                             ov::Strides{2, 2},
                                                             ov::Strides{1, 1},
                                                             ov::Shape{1, 1},
                                                             ov::Shape{1, 1},
                                                             ov::Shape{2, 2},
                                                             ov::op::RoundingType::CEIL_TORCH);
        model = std::make_shared<ov::Model>(ov::OutputVector{max_pool->output(0)}, ov::ParameterVector{input});
        manager.register_pass<ov::pass::ConvertMaxPool8ToMaxPool1>();
    }
    {
        const auto input = std::make_shared<v0::Parameter>(ov::element::f32, shape);
        const auto max_pool_v1 = std::make_shared<v1::MaxPool>(input,
                                                               ov::Strides{2, 2},
                                                               ov::Shape{1, 1},
                                                               ov::Shape{1, 1},
                                                               ov::Shape{2, 2},
                                                               ov::op::RoundingType::CEIL);
        const auto axes = v0::Constant::create(ov::element::i64, ov::Shape{2}, {2, 3});
        const auto stop = v0::Constant::create(ov::element::i64, ov::Shape{2}, {3, 3});
        model_ref = std::make_shared<ov::Model>(slice_outputs({max_pool_v1->output(0)}, axes, stop),
                                                ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
}

TEST_F(TransformationTestsF, ConvertMaxPool14ToMaxPool8_common_optimizations_values_only) {
    const ov::Shape shape{1, 2, 5, 5};
    {
        const auto input = std::make_shared<v0::Parameter>(ov::element::f32, shape);
        const auto max_pool = std::make_shared<v14::MaxPool>(input,
                                                             ov::Strides{2, 2},
                                                             ov::Strides{1, 1},
                                                             ov::Shape{1, 1},
                                                             ov::Shape{1, 1},
                                                             ov::Shape{2, 2},
                                                             ov::op::RoundingType::CEIL_TORCH);
        max_pool->set_friendly_name("max_pool_v14");
        model = std::make_shared<ov::Model>(ov::OutputVector{max_pool->output(0)}, ov::ParameterVector{input});
        manager.register_pass<ov::pass::CommonOptimizations>();
    }
    {
        const auto input = std::make_shared<v0::Parameter>(ov::element::f32, shape);
        const auto max_pool_v1 = std::make_shared<v1::MaxPool>(input,
                                                               ov::Strides{2, 2},
                                                               ov::Shape{1, 1},
                                                               ov::Shape{1, 1},
                                                               ov::Shape{2, 2},
                                                               ov::op::RoundingType::CEIL);
        const auto axes = v0::Constant::create(ov::element::i64, ov::Shape{2}, {2, 3});
        const auto stop = v0::Constant::create(ov::element::i64, ov::Shape{2}, {3, 3});
        const auto sliced = slice_outputs({max_pool_v1->output(0)}, axes, stop);
        sliced[0].get_node()->set_friendly_name("max_pool_v14");
        model_ref = std::make_shared<ov::Model>(sliced, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CmpValues::NAMES);
    comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
}

TEST_F(ConvertMaxPool14ToMaxPool8Tests, ConvertMaxPool14ToMaxPool8_ceil_torch_values_only_with_control_dep) {
    const ov::Shape shape{1, 2, 5, 5};
    {
        const auto input = std::make_shared<v0::Parameter>(ov::element::f32, shape);
        const auto max_pool = std::make_shared<v14::MaxPool>(input,
                                                             ov::Strides{2, 2},
                                                             ov::Strides{1, 1},
                                                             ov::Shape{1, 1},
                                                             ov::Shape{1, 1},
                                                             ov::Shape{2, 2},
                                                             ov::op::RoundingType::CEIL_TORCH);
        max_pool->set_friendly_name("max_pool_v14");
        const auto result = std::make_shared<v0::Result>(max_pool->output(0));
        result->add_control_dependency(max_pool);
        model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input});
    }
    {
        const auto input = std::make_shared<v0::Parameter>(ov::element::f32, shape);
        const auto max_pool_v8 = std::make_shared<v8::MaxPool>(input,
                                                               ov::Strides{2, 2},
                                                               ov::Strides{1, 1},
                                                               ov::Shape{1, 1},
                                                               ov::Shape{1, 1},
                                                               ov::Shape{2, 2},
                                                               ov::op::RoundingType::CEIL);
        const auto axes = v0::Constant::create(ov::element::i64, ov::Shape{2}, {2, 3});
        const auto stop = v0::Constant::create(ov::element::i64, ov::Shape{2}, {3, 3});
        const auto sliced = slice_outputs({max_pool_v8->output(0)}, axes, stop);
        sliced[0].get_node()->set_friendly_name("max_pool_v14");
        const auto result = std::make_shared<v0::Result>(sliced[0]);
        result->add_control_dependency(sliced[0].get_node_shared_ptr());
        result->add_control_dependency(max_pool_v8);
        model_ref = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::NAMES);
    comparator.enable(FunctionsComparator::CmpValues::CONSUMERS_COUNT);
    comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
    set_post_check([](const std::shared_ptr<ov::Model>& transformed) {
        const auto result = transformed->get_results()[0];
        const auto slice_node = result->input_value(0).get_node_shared_ptr();
        const auto max_pool_v8 = slice_node->input_value(0).get_node_shared_ptr();
        const auto& deps = result->get_control_dependencies();
        ASSERT_EQ(deps.size(), 2u);
        EXPECT_NE(std::find(deps.begin(), deps.end(), slice_node), deps.end());
        EXPECT_NE(std::find(deps.begin(), deps.end(), max_pool_v8), deps.end());
    });
}

TEST_F(ConvertMaxPool14ToMaxPool8Tests, ConvertMaxPool14ToMaxPool8_ceil_torch_bounded_dynamic) {
    const ov::PartialShape shape{1, 2, ov::Dimension(3, 9), ov::Dimension(2, 6)};
    const ov::Strides strides{4, 2}, dilations{1, 1};
    const ov::Shape pads_begin{0, 0}, pads_end{3, 5}, kernel{4, 2};
    {
        const auto input = std::make_shared<v0::Parameter>(ov::element::f32, shape);
        const auto max_pool = std::make_shared<v14::MaxPool>(input,
                                                             strides,
                                                             dilations,
                                                             pads_begin,
                                                             pads_end,
                                                             kernel,
                                                             ov::op::RoundingType::CEIL_TORCH);
        model = std::make_shared<ov::Model>(max_pool->outputs(), ov::ParameterVector{input});
    }
    model_ref = create_v8_sliced_model(shape,
                                       strides,
                                       dilations,
                                       pads_begin,
                                       pads_end,
                                       kernel,
                                       {2, 3},
                                       {},
                                       {3, 4},
                                       {4, 2},
                                       false);
    set_post_check([](const std::shared_ptr<ov::Model>& transformed) {
        const ov::PartialShape expected_shape{1, 2, ov::Dimension(1, 3), ov::Dimension(3, 5)};
        EXPECT_EQ(transformed->output(0).get_partial_shape(), expected_shape);
        EXPECT_EQ(transformed->output(1).get_partial_shape(), expected_shape);
    });
    verify_on_template(make_input_tensor(ov::element::f32, ov::Shape{1, 2, 7, 3}));
    verify_on_template(make_input_tensor(ov::element::f32, ov::Shape{1, 2, 4, 6}));
}

TEST_F(ConvertMaxPool14ToMaxPool8Tests, ConvertMaxPool14ToMaxPool8_ceil_torch_bounded_dynamic_pad_ge_kernel) {
    const ov::PartialShape shape{1, 2, ov::Dimension(3, 9)};
    const ov::Strides strides{2}, dilations{1};
    const ov::Shape pads_begin{0}, pads_end{5}, kernel{2};
    {
        const auto input = std::make_shared<v0::Parameter>(ov::element::f32, shape);
        const auto max_pool = std::make_shared<v14::MaxPool>(input,
                                                             strides,
                                                             dilations,
                                                             pads_begin,
                                                             pads_end,
                                                             kernel,
                                                             ov::op::RoundingType::CEIL_TORCH);
        model = std::make_shared<ov::Model>(max_pool->outputs(), ov::ParameterVector{input});
    }
    model_ref =
        create_v8_sliced_model(shape, strides, dilations, pads_begin, pads_end, kernel, {2}, {-1}, {}, {}, true);
    set_post_check([](const std::shared_ptr<ov::Model>& transformed) {
        const ov::PartialShape expected_shape{1, 2, ov::Dimension(3, 6)};
        EXPECT_EQ(transformed->output(0).get_partial_shape(), expected_shape);
        EXPECT_EQ(transformed->output(1).get_partial_shape(), expected_shape);
    });
    verify_on_template(make_input_tensor(ov::element::f32, ov::Shape{1, 2, 3}));
    verify_on_template(make_input_tensor(ov::element::f32, ov::Shape{1, 2, 9}));
}

TEST_F(ConvertMaxPool14ToMaxPool8Tests, ConvertMaxPool14ToMaxPool8_ceil_torch_indices_only) {
    const ov::Shape shape{1, 2, 5, 5};
    {
        const auto input = std::make_shared<v0::Parameter>(ov::element::f32, shape);
        const auto max_pool = std::make_shared<v14::MaxPool>(input,
                                                             ov::Strides{2, 2},
                                                             ov::Strides{1, 1},
                                                             ov::Shape{1, 1},
                                                             ov::Shape{1, 1},
                                                             ov::Shape{2, 2},
                                                             ov::op::RoundingType::CEIL_TORCH,
                                                             ov::op::PadType::EXPLICIT,
                                                             ov::element::i32,
                                                             2);
        model = std::make_shared<ov::Model>(ov::OutputVector{max_pool->output(1)}, ov::ParameterVector{input});
    }
    {
        const auto input = std::make_shared<v0::Parameter>(ov::element::f32, shape);
        const auto max_pool_v8 = std::make_shared<v8::MaxPool>(input,
                                                               ov::Strides{2, 2},
                                                               ov::Strides{1, 1},
                                                               ov::Shape{1, 1},
                                                               ov::Shape{1, 1},
                                                               ov::Shape{2, 2},
                                                               ov::op::RoundingType::CEIL,
                                                               ov::op::PadType::EXPLICIT,
                                                               ov::element::i32,
                                                               2);
        const auto axes = v0::Constant::create(ov::element::i64, ov::Shape{2}, {2, 3});
        const auto stop = v0::Constant::create(ov::element::i64, ov::Shape{2}, {3, 3});
        model_ref = std::make_shared<ov::Model>(slice_outputs({max_pool_v8->output(1)}, axes, stop),
                                                ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
}

TEST_F(ConvertMaxPool14ToMaxPool8Tests, ConvertMaxPool14ToMaxPool8_ceil_torch_empty_dilations) {
    const ov::PartialShape shape{1, 2, -1};
    {
        const auto input = std::make_shared<v0::Parameter>(ov::element::f32, shape);
        const auto max_pool = std::make_shared<v14::MaxPool>(input,
                                                             ov::Strides{2},
                                                             ov::Strides{},
                                                             ov::Shape{1},
                                                             ov::Shape{1},
                                                             ov::Shape{2},
                                                             ov::op::RoundingType::CEIL_TORCH);
        model = std::make_shared<ov::Model>(max_pool->outputs(), ov::ParameterVector{input});
    }
    model_ref = create_v8_sliced_model(shape,
                                       ov::Strides{2},
                                       ov::Strides{},
                                       ov::Shape{1},
                                       ov::Shape{1},
                                       ov::Shape{2},
                                       {2},
                                       {},
                                       {2},
                                       {2},
                                       false);
}

TEST_F(ConvertMaxPool14ToMaxPool8Tests, ConvertMaxPool14ToMaxPool8_ceil_torch_3d_spatial) {
    const ov::Shape shape{1, 2, 5, 7, 4};
    {
        const auto input = std::make_shared<v0::Parameter>(ov::element::f32, shape);
        const auto max_pool = std::make_shared<v14::MaxPool>(input,
                                                             ov::Strides{2, 4, 4},
                                                             ov::Strides{1, 1, 1},
                                                             ov::Shape{1, 0, 0},
                                                             ov::Shape{1, 3, 0},
                                                             ov::Shape{2, 4, 2},
                                                             ov::op::RoundingType::CEIL_TORCH,
                                                             ov::op::PadType::EXPLICIT,
                                                             ov::element::i64,
                                                             1);
        model = std::make_shared<ov::Model>(max_pool->outputs(), ov::ParameterVector{input});
    }
    model_ref = create_v8_sliced_model(shape,
                                       ov::Strides{2, 4, 4},
                                       ov::Strides{1, 1, 1},
                                       ov::Shape{1, 0, 0},
                                       ov::Shape{1, 3, 0},
                                       ov::Shape{2, 4, 2},
                                       {2, 3, 4},
                                       {3, 2, 1},
                                       {},
                                       {},
                                       true,
                                       1);
    comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
}

namespace {

enum class DynamicSliceKind { None, Div, NegOne };

struct CeilTorchCase {
    size_t length;
    size_t kernel;
    size_t dilation;
    size_t stride;
    size_t pad_begin;
    size_t pad_end;
    ov::op::PadType auto_pad;
    int64_t axis;
    ov::element::Type index_type;
    DynamicSliceKind dynamic_slice;
};

using CeilTorchParams = std::tuple<CeilTorchCase, bool>;

class ConvertMaxPool14ToMaxPool8CeilTorch : public ConvertMaxPool14ToMaxPool8Tests,
                                            public testing::WithParamInterface<CeilTorchParams> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<CeilTorchParams>& info) {
        const auto& [tc, dynamic] = info.param;
        std::ostringstream name;
        name << "L" << (dynamic ? "Dyn" : std::to_string(tc.length)) << "_k" << tc.kernel << "_d" << tc.dilation << "_s"
             << tc.stride << "_p" << tc.pad_begin << "x" << tc.pad_end << "_" << tc.auto_pad << "_ax" << tc.axis << "_"
             << tc.index_type.get_type_name();
        return name.str();
    }

protected:
    void SetUp() override {
        ConvertMaxPool14ToMaxPool8Tests::SetUp();
        const auto& [tc, dynamic] = GetParam();
        const auto data = make_input_tensor(ov::element::f32, ov::Shape{1, 2, tc.length});
        const auto shape = dynamic ? ov::PartialShape{1, 2, -1} : ov::PartialShape(data.get_shape());

        const auto input = std::make_shared<v0::Parameter>(ov::element::f32, shape);
        const auto max_pool = std::make_shared<v14::MaxPool>(input,
                                                             ov::Strides{tc.stride},
                                                             ov::Strides{tc.dilation},
                                                             ov::Shape{tc.pad_begin},
                                                             ov::Shape{tc.pad_end},
                                                             ov::Shape{tc.kernel},
                                                             ov::op::RoundingType::CEIL_TORCH,
                                                             tc.auto_pad,
                                                             tc.index_type,
                                                             tc.axis);
        model = std::make_shared<ov::Model>(max_pool->outputs(), ov::ParameterVector{input});
        model_ref = get_model_ref(tc, shape, max_pool->get_output_partial_shape(0));
        verify_on_template(data);
    }

    static std::shared_ptr<ov::Model> get_model_ref(const CeilTorchCase& tc,
                                                    const ov::PartialShape& shape,
                                                    const ov::PartialShape& output_shape_v14) {
        const auto input = std::make_shared<v0::Parameter>(ov::element::f32, shape);
        const auto max_pool_v8 = std::make_shared<v8::MaxPool>(input,
                                                               ov::Strides{tc.stride},
                                                               ov::Strides{tc.dilation},
                                                               ov::Shape{tc.pad_begin},
                                                               ov::Shape{tc.pad_end},
                                                               ov::Shape{tc.kernel},
                                                               ov::op::RoundingType::CEIL,
                                                               tc.auto_pad,
                                                               tc.index_type,
                                                               tc.axis);
        const auto& output_shape_v8 = max_pool_v8->get_output_partial_shape(0);
        const bool static_sliced =
            shape.is_static() && output_shape_v14[2].get_length() < output_shape_v8[2].get_length();
        const bool dynamic_sliced = !shape.is_static() && tc.dynamic_slice != DynamicSliceKind::None;
        if (!static_sliced && !dynamic_sliced) {
            return std::make_shared<ov::Model>(max_pool_v8->outputs(), ov::ParameterVector{input});
        }

        const auto axes = v0::Constant::create(ov::element::i64, ov::Shape{1}, {2});
        ov::Output<ov::Node> stop;
        if (static_sliced) {
            stop = v0::Constant::create(ov::element::i64, ov::Shape{1}, {output_shape_v14[2].get_length()});
        } else if (tc.dynamic_slice == DynamicSliceKind::NegOne) {
            stop = v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
        } else {
            const auto pad_begin_eff = tc.auto_pad == ov::op::PadType::EXPLICIT ? tc.pad_begin : size_t{0};
            stop = make_dynamic_stop(input,
                                     axes,
                                     {static_cast<int64_t>(pad_begin_eff + tc.stride - 1)},
                                     {static_cast<int64_t>(tc.stride)});
        }
        return std::make_shared<ov::Model>(slice_outputs(max_pool_v8->outputs(), axes, stop),
                                           ov::ParameterVector{input});
    }
};

TEST_P(ConvertMaxPool14ToMaxPool8CeilTorch, matches_v14_values_and_indices) {}

INSTANTIATE_TEST_SUITE_P(
    TransformationTests,
    ConvertMaxPool14ToMaxPool8CeilTorch,
    testing::Combine(
        testing::Values(
            CeilTorchCase{7, 4, 1, 4, 0, 3, ov::op::PadType::EXPLICIT, 0, ov::element::i64, DynamicSliceKind::Div},
            CeilTorchCase{5, 2, 1, 2, 1, 1, ov::op::PadType::EXPLICIT, 2, ov::element::i64, DynamicSliceKind::Div},
            CeilTorchCase{6, 3, 1, 2, 1, 1, ov::op::PadType::EXPLICIT, 1, ov::element::i32, DynamicSliceKind::None},
            CeilTorchCase{3, 9, 1, 9, 1, 8, ov::op::PadType::EXPLICIT, 0, ov::element::i64, DynamicSliceKind::Div},
            CeilTorchCase{2, 3, 1, 2, 0, 2, ov::op::PadType::EXPLICIT, 0, ov::element::i64, DynamicSliceKind::Div},
            CeilTorchCase{6, 4, 1, 2, 0, 3, ov::op::PadType::EXPLICIT, 0, ov::element::i64, DynamicSliceKind::Div},
            CeilTorchCase{3, 2, 1, 2, 0, 5, ov::op::PadType::EXPLICIT, 0, ov::element::i64, DynamicSliceKind::NegOne},
            CeilTorchCase{5, 3, 1, 2, 1, 3, ov::op::PadType::EXPLICIT, 0, ov::element::i32, DynamicSliceKind::NegOne},
            CeilTorchCase{7, 2, 3, 4, 0, 3, ov::op::PadType::EXPLICIT, 0, ov::element::i64, DynamicSliceKind::Div},
            CeilTorchCase{7, 2, 3, 2, 0, 2, ov::op::PadType::EXPLICIT, 0, ov::element::i64, DynamicSliceKind::None},
            CeilTorchCase{1, 1, 1, 2, 1, 0, ov::op::PadType::EXPLICIT, 0, ov::element::i64, DynamicSliceKind::Div},
            CeilTorchCase{4, 2, 1, 4, 0, 0, ov::op::PadType::VALID, 0, ov::element::i64, DynamicSliceKind::Div},
            CeilTorchCase{5, 2, 1, 2, 0, 0, ov::op::PadType::VALID, 0, ov::element::i64, DynamicSliceKind::None},
            CeilTorchCase{4, 2, 1, 4, 0, 0, ov::op::PadType::SAME_UPPER, 0, ov::element::i64, DynamicSliceKind::Div},
            CeilTorchCase{7, 2, 1, 4, 0, 0, ov::op::PadType::SAME_LOWER, 0, ov::element::i64, DynamicSliceKind::Div},
            CeilTorchCase{5, 3, 1, 2, 0, 0, ov::op::PadType::SAME_UPPER, 0, ov::element::i64, DynamicSliceKind::None}),
        testing::Bool()),
    ConvertMaxPool14ToMaxPool8CeilTorch::getTestCaseName);

class ConvertMaxPool14ToMaxPool8CeilTorchTypes : public ConvertMaxPool14ToMaxPool8Tests,
                                                 public testing::WithParamInterface<ov::element::Type> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<ov::element::Type>& info) {
        return info.param.get_type_name();
    }

protected:
    void SetUp() override {
        ConvertMaxPool14ToMaxPool8Tests::SetUp();
        const auto et = GetParam();
        const auto data = make_input_tensor(et, ov::Shape{1, 2, 5});

        const auto input = std::make_shared<v0::Parameter>(et, ov::Shape{1, 2, 5});
        const auto max_pool = std::make_shared<v14::MaxPool>(input,
                                                             ov::Strides{2},
                                                             ov::Strides{1},
                                                             ov::Shape{1},
                                                             ov::Shape{1},
                                                             ov::Shape{2},
                                                             ov::op::RoundingType::CEIL_TORCH,
                                                             ov::op::PadType::EXPLICIT,
                                                             ov::element::i64,
                                                             2);
        model = std::make_shared<ov::Model>(max_pool->outputs(), ov::ParameterVector{input});

        const auto ref_input = std::make_shared<v0::Parameter>(et, ov::Shape{1, 2, 5});
        const auto max_pool_v8 = std::make_shared<v8::MaxPool>(ref_input,
                                                               ov::Strides{2},
                                                               ov::Strides{1},
                                                               ov::Shape{1},
                                                               ov::Shape{1},
                                                               ov::Shape{2},
                                                               ov::op::RoundingType::CEIL,
                                                               ov::op::PadType::EXPLICIT,
                                                               ov::element::i64,
                                                               2);
        const auto axes = v0::Constant::create(ov::element::i64, ov::Shape{1}, {2});
        const auto stop = v0::Constant::create(ov::element::i64, ov::Shape{1}, {3});
        model_ref = std::make_shared<ov::Model>(slice_outputs(max_pool_v8->outputs(), axes, stop),
                                                ov::ParameterVector{ref_input});
        verify_on_template(data);
    }
};

TEST_P(ConvertMaxPool14ToMaxPool8CeilTorchTypes, matches_v14_values_and_indices) {}

INSTANTIATE_TEST_SUITE_P(TransformationTests,
                         ConvertMaxPool14ToMaxPool8CeilTorchTypes,
                         testing::Values(ov::element::f32, ov::element::i8, ov::element::u8, ov::element::i32),
                         ConvertMaxPool14ToMaxPool8CeilTorchTypes::getTestCaseName);

}  // namespace
