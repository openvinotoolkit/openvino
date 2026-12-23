// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/fq_concat_fusion.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

#include "itt.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/shape_util.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "openvino/runtime/tensor.hpp"
#include "transformations/utils/utils.hpp"

namespace v0 = ov::op::v0;
namespace op_util = ov::op::util;

namespace ov::pass {

namespace {

constexpr size_t input_low_idx = 1;
constexpr size_t input_high_idx = 2;
constexpr size_t output_low_idx = 3;
constexpr size_t output_high_idx = 4;
constexpr size_t max_checked_values = size_t{1} << 20;

std::shared_ptr<v0::Constant> get_range_constant(const std::shared_ptr<v0::FakeQuantize>& fq, size_t index) {
    return ov::as_type_ptr<v0::Constant>(fq->get_input_node_shared_ptr(index));
}

std::shared_ptr<v0::Constant> to_f32_constant(const std::shared_ptr<v0::Constant>& constant) {
    return std::make_shared<v0::Constant>(ov::element::f32, constant->get_shape(), constant->cast_vector<float>());
}

// Removing the input FakeQuantizes is only valid if applying the output FakeQuantize to its own
// outputs is a no-op. FakeQuantize can emit either a clamp endpoint or a quantization grid value,
// so evaluate it on all of those values instead of relying only on matching ranges (floating-point
// rounding can make even an in-range FakeQuantize non-idempotent).
bool has_idempotent_output(const std::shared_ptr<v0::FakeQuantize>& fq) {
    const auto& type = fq->get_input_element_type(0);
    if (!type.is_real() || !fq->has_evaluate() || fq->get_auto_broadcast().m_type != op::AutoBroadcastType::NUMPY) {
        return false;
    }

    const size_t levels = fq->get_levels();
    if (levels < 2 || levels > max_checked_values - 2) {
        return false;
    }

    ov::TensorVector ranges;
    ov::PartialShape range_shape{};
    for (size_t index = input_low_idx; index <= output_high_idx; ++index) {
        if (fq->get_input_element_type(index) != type) {
            return false;
        }
        const auto constant = get_range_constant(fq, index);
        if (!constant) {
            return false;
        }
        const auto values = constant->cast_vector<float>();
        if (!std::all_of(values.begin(), values.end(), [](float value) {
                return std::isfinite(value);
            })) {
            return false;
        }
        if (!ov::PartialShape::broadcast_merge_into(range_shape, constant->get_shape(), op::AutoBroadcastType::NUMPY)) {
            return false;
        }
        ranges.push_back(constant->get_tensor_view());
    }

    if (range_shape.is_dynamic()) {
        return false;
    }
    const auto range_size = ov::shape_size(range_shape.to_shape());
    const size_t rows = levels + 2;
    if (range_size == 0 || rows > max_checked_values / range_size) {
        return false;
    }

    auto values_shape = range_shape.to_shape();
    values_shape.insert(values_shape.begin(), rows);
    std::vector<float> grid(rows * range_size);
    for (size_t row = 0; row < rows; ++row) {
        // First and last rows are outside the artificial input range to produce the exact output endpoints.
        float value = static_cast<float>(row - 1);
        if (row == 0) {
            value = -1.0f;
        } else if (row == rows - 1) {
            value = static_cast<float>(levels);
        }
        std::fill_n(grid.begin() + row * range_size, range_size, value);
    }

    auto grid_input = v0::Constant::create(ov::element::f32, values_shape, grid);
    auto grid_low = v0::Constant::create(ov::element::f32, ov::Shape{}, {0.0f});
    auto grid_high = v0::Constant::create(ov::element::f32, ov::Shape{}, {static_cast<float>(levels - 1)});
    auto output_low = to_f32_constant(get_range_constant(fq, output_low_idx));
    auto output_high = to_f32_constant(get_range_constant(fq, output_high_idx));
    auto grid_fq = std::make_shared<v0::FakeQuantize>(grid_input, grid_low, grid_high, output_low, output_high, levels);

    ov::TensorVector grid_outputs{ov::Tensor(ov::element::f32, values_shape)};
    if (!grid_fq->evaluate(grid_outputs,
                           {grid_input->get_tensor_view(),
                            grid_low->get_tensor_view(),
                            grid_high->get_tensor_view(),
                            output_low->get_tensor_view(),
                            output_high->get_tensor_view()})) {
        return false;
    }

    ov::TensorVector possible_outputs{ov::Tensor(type, values_shape)};
    if (type == ov::element::f32) {
        possible_outputs = grid_outputs;
    } else {
        auto convert = std::make_shared<v0::Convert>(grid_input, type);
        if (!convert->evaluate(possible_outputs, grid_outputs)) {
            return false;
        }
    }

    ov::TensorVector inputs{possible_outputs[0]};
    inputs.insert(inputs.end(), ranges.begin(), ranges.end());
    ov::TensorVector repeated_outputs{ov::Tensor(type, values_shape)};
    if (!fq->evaluate(repeated_outputs, inputs)) {
        return false;
    }
    return std::memcmp(repeated_outputs[0].data(), possible_outputs[0].data(), possible_outputs[0].get_byte_size()) ==
           0;
}

}  // namespace

FakeQuantizeConcatFusion::FakeQuantizeConcatFusion() {
    MATCHER_SCOPE(FakeQuantizeConcatFusion);
    auto concat_pattern = pattern::wrap_type<v0::Concat>({}, pattern::consumers_count(1));
    auto fq_pattern = pattern::wrap_type<v0::FakeQuantize>(
        {concat_pattern, pattern::any_input(), pattern::any_input(), pattern::any_input(), pattern::any_input()});

    ov::matcher_pass_callback callback = [=, this](pattern::Matcher& m) {
        const auto output_fq = ov::as_type_ptr<v0::FakeQuantize>(m.get_match_root());
        if (!output_fq) {
            return false;
        }

        const auto concat = ov::as_type_ptr<v0::Concat>(output_fq->input_value(0).get_node_shared_ptr());
        if (!concat || concat->get_input_size() == 0 || !has_idempotent_output(output_fq)) {
            return false;
        }

        OutputVector new_concat_inputs;
        ov::NodeVector old_nodes{concat};

        for (const auto& concat_input : concat->input_values()) {
            const auto input_fq = ov::as_type_ptr<v0::FakeQuantize>(concat_input.get_node_shared_ptr());
            if (!op_util::have_same_fake_quantize_params(input_fq, output_fq)) {
                return false;
            }

            new_concat_inputs.push_back(input_fq->input_value(0));
            old_nodes.push_back(input_fq);
        }
        auto new_concat = std::make_shared<v0::Concat>(new_concat_inputs, concat->get_axis());
        new_concat->set_friendly_name(concat->get_friendly_name());

        register_new_node(new_concat);
        output_fq->input(0).replace_source_output(new_concat->output(0));
        ov::copy_runtime_info(old_nodes, new_concat);
        return true;
    };

    const auto matcher = std::make_shared<pattern::Matcher>(fq_pattern, matcher_name);
    register_matcher(matcher, callback);
}

}  // namespace ov::pass
