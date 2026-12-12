// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fuse_recurrent_gated_delta_net.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_set>

#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/exp.hpp"
#include "openvino/op/loop.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/paged_gated_delta_net.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reduce_prod.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scatter_nd_update.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/sigmoid.hpp"
#include "openvino/op/softplus.hpp"
#include "openvino/op/sqrt.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"
#include "transformations/utils/utils.hpp"

namespace ov::intel_gpu {
namespace {

using Value = ov::Output<ov::Node>;
namespace pattern = ov::pass::pattern;

template <class T>
std::shared_ptr<T> as(const Value& value) {
    return ov::as_type_ptr<T>(value.get_node_shared_ptr());
}

std::shared_ptr<ov::op::v0::Constant> constant(const Value& value) {
    if (auto folded = ov::util::get_constant_from_source(value))
        return folded;
    const auto node = value.get_node_shared_ptr();
    if (!ov::is_type_any_of<ov::op::v0::Convert, ov::op::v0::Exp, ov::op::v1::Multiply, ov::op::v1::Power>(node) ||
        !value.get_partial_shape().is_static() || ov::shape_size(value.get_shape()) > 4096)
        return nullptr;
    // Decompression Converts may have constant folding deliberately disabled.
    ov::TensorVector inputs;
    std::vector<std::shared_ptr<ov::op::v0::Constant>> sources;
    for (const auto& input : node->input_values()) {
        auto source = constant(input);
        if (!source)
            return nullptr;
        inputs.push_back(source->get_tensor_view());
        sources.push_back(std::move(source));
    }
    ov::TensorVector outputs{ov::Tensor(value.get_element_type(), value.get_shape())};
    if (!node->evaluate(outputs, inputs))
        return nullptr;
    return std::make_shared<ov::op::v0::Constant>(outputs[0]);
}

bool integers(const Value& value, const std::vector<int64_t>& expected) {
    auto data = ov::util::get_constant_from_source(value);
    return data && data->get_element_type().is_integral_number() && data->cast_vector<int64_t>() == expected;
}

bool scalar(const Value& value, float expected) {
    auto data = constant(value);
    return data && ov::shape_size(data->get_shape()) == 1 &&
           data->cast_vector<float>() == std::vector<float>{expected};
}

bool positive_scalar(const Value& value, float& result) {
    auto data = constant(value);
    if (!data || ov::shape_size(data->get_shape()) != 1)
        return false;
    result = data->cast_vector<float>()[0];
    return std::isfinite(result) && result > 0;
}

std::shared_ptr<ov::Node> integer_pattern(const std::vector<int64_t>& expected) {
    return pattern::any_input([expected](const Value& value) { return integers(value, expected); });
}

template <class T>
std::shared_ptr<ov::Node> binary_pattern(const Value& left, const Value& right) {
    return pattern::wrap_type_strict_index<T>({left, right}, [](const Value& value) {
        return as<T>(value)->get_autob() == ov::op::AutoBroadcastType::NUMPY;
    });
}

std::shared_ptr<ov::Node> normalized_pattern() {
    auto raw = pattern::any_input();
    auto exponent = pattern::any_input([](const Value& value) { return scalar(value, 2); });
    auto power = binary_pattern<ov::op::v1::Power>(raw, exponent);
    auto sum = pattern::wrap_type<ov::op::v1::ReduceSum>(
        {power, integer_pattern({-1})}, {{"keep_dims", true}});
    auto epsilon = pattern::any_input([](const Value& value) {
        float result;
        return positive_scalar(value, result);
    });
    auto sqrt = pattern::wrap_type<ov::op::v0::Sqrt>({binary_pattern<ov::op::v1::Add>(sum, epsilon)});
    auto one = pattern::any_input([](const Value& value) { return scalar(value, 1); });
    return binary_pattern<ov::op::v1::Multiply>(raw, binary_pattern<ov::op::v1::Divide>(one, sqrt));
}

struct RecurrentGDN {
    int64_t tokens = 0, heads = 0, key_width = 0, value_width = 0;

    static bool zero(const Value& value) {
        if (auto broadcast = as<ov::op::v3::Broadcast>(value))
            return scalar(broadcast->input_value(0), 0);
        auto data = as<ov::op::v0::Constant>(value);
        if (!data)
            return false;
        const auto values = data->cast_vector<float>();
        return std::all_of(values.begin(), values.end(), [](float v) { return v == 0; });
    }

    bool descriptors(const std::shared_ptr<ov::op::v5::Loop>& loop) const {
        using SubGraph = ov::op::util::SubGraphOp;
        const auto& inputs = loop->get_input_descriptions();
        const auto& outputs = loop->get_output_descriptions();
        if (inputs.size() != 7 || outputs.size() != 1)
            return false;
        std::unordered_set<uint64_t> seen;
        for (const auto& input : inputs) {
            const auto index = input->m_input_index;
            if (index < 2 || index > 8 || input->m_body_parameter_index != index - 1 ||
                !seen.insert(index).second)
                return false;
            if (index == 2 || index == 8) {
                auto merged = std::dynamic_pointer_cast<SubGraph::MergedInputDescription>(input);
                if (!merged || merged->m_body_value_index != (index == 2 ? 1 : 2))
                    return false;
            } else if (!std::dynamic_pointer_cast<SubGraph::InvariantInputDescription>(input)) {
                return false;
            }
        }
        auto output = std::dynamic_pointer_cast<SubGraph::BodyOutputDescription>(outputs[0]);
        const auto ports = loop->get_special_body_ports();
        return output && output->m_output_index == 0 && output->m_body_value_index == 2 &&
               output->m_iteration == -1 && ports.current_iteration_input_idx == 0 &&
               ports.body_condition_output_idx == 0;
    }

    bool body(const std::shared_ptr<ov::Model>& model) const {
        const auto& parameters = model->get_parameters();
        auto parameter = [&](size_t index) {
            return pattern::any_input([expected = parameters[index]->output(0)](const Value& value) {
                return value == expected;
            });
        };
        auto iteration = parameter(0), state = parameter(1), decay = parameter(2), k = parameter(3);
        auto v = parameter(4), b = parameter(5), q = parameter(6), buffer = parameter(7);
        auto at = [&](const Value& data) {
            return pattern::wrap_type<ov::op::v8::Gather>(
                {data, iteration, integer_pattern({1})}, {{"batch_dims", 0}});
        };
        auto unsqueeze = [](const Value& input, int64_t axis, int64_t rank) {
            auto axes = pattern::any_input([axis, rank](const Value& value) {
                return integers(value, {axis}) || integers(value, {axis - rank});
            });
            return pattern::wrap_type<ov::op::v0::Unsqueeze>({input, axes});
        };
        auto sum = [](const Value& input) {
            auto axes = pattern::any_input([](const Value& value) {
                return integers(value, {-2}) || integers(value, {2});
            });
            return pattern::wrap_type<ov::op::v1::ReduceSum>({input, axes}, {{"keep_dims", false}});
        };
        auto reshape = [](const Value& input, const std::vector<int64_t>& shape) {
            return pattern::wrap_type<ov::op::v1::Reshape>({input, integer_pattern(shape)});
        };
        auto decayed = binary_pattern<ov::op::v1::Multiply>(state, unsqueeze(unsqueeze(at(decay), 2, 3), 3, 4));
        auto key = unsqueeze(at(k), 3, 4);
        auto prediction = sum(binary_pattern<ov::op::v1::Multiply>(decayed, key));
        auto residual = binary_pattern<ov::op::v1::Subtract>(at(v), prediction);
        auto delta = binary_pattern<ov::op::v1::Multiply>(residual, unsqueeze(at(b), 2, 3));
        auto update = binary_pattern<ov::op::v1::Multiply>(key, unsqueeze(delta, 2, 4));
        auto updated = binary_pattern<ov::op::v1::Add>(decayed, update);
        auto output = sum(binary_pattern<ov::op::v1::Multiply>(updated, unsqueeze(at(q), 3, 4)));
        auto shape = pattern::wrap_type<ov::op::v3::ShapeOf>(
            {buffer}, [](const Value& value) { return value.get_element_type() == ov::element::i64; });
        auto size = pattern::wrap_type<ov::op::v1::ReduceProd>(
            {shape, integer_pattern({0})}, {{"keep_dims", false}});
        auto range = pattern::wrap_type<ov::op::v4::Range>(
            {integer_pattern({0}), size, integer_pattern({1})},
            [](const Value& value) { return value.get_element_type() == ov::element::i64; });
        const std::vector<int64_t> output_shape{1, tokens, heads, value_width};
        auto indices = reshape(at(reshape(range, output_shape)), {-1, 1});
        auto scatter = pattern::wrap_type<ov::op::v3::ScatterNDUpdate>(
            {reshape(buffer, {-1}), indices, reshape(output, {-1})});
        pattern::Matcher matcher(reshape(scatter, output_shape));
        return matcher.match(model->get_results()[2]->input_value(0)) &&
               matcher.get_pattern_value_map().at(updated) == model->get_results()[1]->input_value(0);
    }

    bool match(const std::shared_ptr<ov::op::v5::Loop>& loop) {
        if (loop->get_input_size() != 9 || loop->get_output_size() != 1)
            return false;
        const auto model = loop->get_function();
        if (!model || model->get_parameters().size() != 8 || model->get_results().size() != 3 ||
            !model->get_sinks().empty() || !descriptors(loop))
            return false;
        const auto type = loop->get_output_element_type(0);
        if (type != ov::element::f16 && type != ov::element::f32)
            return false;
        const auto& q_shape = loop->get_input_partial_shape(7);
        const auto& v_shape = loop->get_input_partial_shape(5);
        if (!q_shape.is_static() || q_shape.rank() != 4 || !v_shape.is_static() || v_shape.rank() != 4 ||
            q_shape[0] != 1 || v_shape[0] != 1)
            return false;
        tokens = q_shape[1].get_length();
        heads = q_shape[2].get_length();
        key_width = q_shape[3].get_length();
        value_width = v_shape[3].get_length();
        if (tokens <= 0 || tokens > std::numeric_limits<int32_t>::max() || heads <= 0 ||
            key_width <= 0 || key_width % 16 != 0 || value_width <= 0 || value_width % 16 != 0)
            return false;
        const ov::PartialShape scalar_shape{1, tokens, heads};
        const ov::PartialShape key_shape{1, tokens, heads, key_width};
        const ov::PartialShape value_shape{1, tokens, heads, value_width};
        const ov::PartialShape state_shape{1, heads, key_width, value_width};
        const std::vector<ov::PartialShape> shapes{state_shape, scalar_shape, key_shape, value_shape,
                                                  scalar_shape, key_shape, value_shape};
        const auto& parameters = model->get_parameters();
        for (size_t i = 0; i < shapes.size(); ++i) {
            if (loop->get_input_partial_shape(i + 2) != shapes[i] ||
                loop->get_input_element_type(i + 2) != type ||
                parameters[i + 1]->get_partial_shape() != shapes[i] ||
                parameters[i + 1]->get_element_type() != type)
                return false;
        }
        if (loop->get_output_partial_shape(0) != value_shape ||
            parameters[0]->get_element_type() != ov::element::i64 ||
            parameters[0]->get_partial_shape() != ov::PartialShape{} ||
            !loop->get_input_element_type(0).is_integral_number() ||
            loop->get_input_partial_shape(0) != ov::PartialShape{} ||
            !integers(loop->input_value(0), {tokens}) ||
            loop->get_input_element_type(1) != ov::element::boolean ||
            loop->get_input_partial_shape(1) != ov::PartialShape{} || !scalar(loop->input_value(1), 1) ||
            model->get_results()[0]->get_input_element_type(0) != ov::element::boolean ||
            model->get_results()[0]->get_input_partial_shape(0) != ov::PartialShape{} ||
            !scalar(model->get_results()[0]->input_value(0), 1) ||
            !zero(loop->input_value(2)) || !zero(loop->input_value(8)))
            return false;
        return body(model);
    }
};

Value reshape(const Value& input, const std::vector<int64_t>& shape) {
    return std::make_shared<ov::op::v1::Reshape>(
        input, ov::op::v0::Constant::create(ov::element::i64, {shape.size()}, shape), false);
}

std::shared_ptr<ov::op::internal::PagedGatedDeltaNet> replace_stateless_gdn(
    const std::shared_ptr<ov::Node>& root,
    const ov::NodeVector& nodes,
    const Value& query,
    const Value& key,
    const Value& value,
    const Value& gate,
    const Value& update_gate,
    int64_t tokens,
    int64_t heads,
    int64_t key_width,
    int64_t value_width,
    bool normalize,
    float query_epsilon = 1e-6f,
    float key_epsilon = 1e-6f) {
    auto q = reshape(query, {tokens, heads, key_width});
    auto k = reshape(key, {tokens, heads, key_width});
    auto v = reshape(value, {tokens, heads, value_width});
    auto g = reshape(gate, {tokens, heads});
    auto beta = reshape(update_gate, {tokens, heads});
    auto state = std::make_shared<ov::op::v3::Broadcast>(
        ov::op::v0::Constant::create(root->get_output_element_type(0), {}, {0}),
        ov::op::v0::Constant::create<int64_t>(ov::element::i64, {4}, {2, heads, value_width, key_width}));
    auto metadata = [](std::initializer_list<int32_t> values) {
        return ov::op::v0::Constant::create(ov::element::i32, {values.size()}, values);
    };
    auto fused = std::make_shared<ov::op::internal::PagedGatedDeltaNet>(
        q, k, v, state, g, beta, metadata({0, static_cast<int32_t>(tokens)}),
        metadata({0, 1}), metadata({0, 2}), metadata({0}), metadata({0}),
        normalize, query_epsilon, key_epsilon);
    auto output = reshape(fused, {1, tokens, heads, value_width});
    ov::copy_runtime_info(nodes, {q.get_node_shared_ptr(), k.get_node_shared_ptr(), v.get_node_shared_ptr(),
                                 g.get_node_shared_ptr(), beta.get_node_shared_ptr(), state,
                                 state->get_input_node_shared_ptr(0), state->get_input_node_shared_ptr(1),
                                 fused, output.get_node_shared_ptr()});
    fused->get_rt_info()[recurrent_gdn_stateless] = true;
    fused->set_friendly_name(root->get_friendly_name() + "/PagedGatedDeltaNet");
    output.get_node_shared_ptr()->set_friendly_name(root->get_friendly_name());
    ov::replace_node(root, output.get_node_shared_ptr());
    return fused;
}

}  // namespace

FuseRecurrentGatedDeltaNet::FuseRecurrentGatedDeltaNet() {
    auto query = normalized_pattern(), key = normalized_pattern(), value = pattern::any_input();
    auto scale = pattern::any_input();
    auto scaled_query = binary_pattern<ov::op::v1::Multiply>(query, scale);
    auto softplus = pattern::wrap_type<ov::op::v4::SoftPlus>({pattern::any_input()});
    auto nonpositive = pattern::any_input([](const Value& value) {
        auto data = constant(value);
        if (!data)
            return false;
        const auto values = data->cast_vector<float>();
        return std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v) && v <= 0; });
    });
    auto gate = binary_pattern<ov::op::v1::Multiply>(softplus, nonpositive);
    auto decay = pattern::wrap_type<ov::op::v0::Exp>({gate});
    auto beta = pattern::wrap_type<ov::op::v0::Sigmoid>({pattern::any_input()});
    auto loop_pattern = pattern::wrap_type<ov::op::v5::Loop>(
        {pattern::any_input(), pattern::any_input(), pattern::any_input(), decay, key, value, beta,
         scaled_query, pattern::any_input()});
    ov::matcher_pass_callback callback = [=, this](ov::pass::pattern::Matcher& matcher) {
        const auto loop = ov::as_type_ptr<ov::op::v5::Loop>(matcher.get_match_root());
        if (transformation_callback(loop))
            return false;
        RecurrentGDN match;
        if (!match.match(loop))
            return false;
        const auto& values = matcher.get_pattern_value_map();
        const auto& scale_value = values.at(scale);
        float expected = 1.f / std::sqrt(static_cast<float>(match.key_width));
        if (scale_value.get_element_type() == ov::element::f16)
            expected = static_cast<float>(ov::float16(expected));
        if (!scalar(scale_value, expected))
            return false;
        // Keep the original normalization; the paged kernel always supplies 1/sqrt(K).
        auto fused = replace_stateless_gdn(loop, {loop}, values.at(query), values.at(key), values.at(value),
                                           values.at(gate), values.at(beta),
                                           match.tokens, match.heads, match.key_width, match.value_width, false);
        if (fused->get_output_element_type(0) == ov::element::f32)
            ov::disable_conversion(fused, ov::element::f16);
        return true;
    };
    register_matcher(std::make_shared<ov::pass::pattern::Matcher>(loop_pattern, "FuseRecurrentGatedDeltaNet"), callback);
}

}  // namespace ov::intel_gpu
