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

bool nonpositive_gate(const Value& gate) {
    auto product = as<ov::op::v1::Multiply>(gate);
    if (!product || product->get_autob() != ov::op::AutoBroadcastType::NUMPY)
        return false;
    for (size_t i = 0; i < 2; ++i) {
        if (!as<ov::op::v4::SoftPlus>(product->input_value(i)))
            continue;
        auto factor = constant(product->input_value(1 - i));
        if (!factor)
            continue;
        const auto values = factor->cast_vector<float>();
        return std::all_of(values.begin(), values.end(), [](float value) {
            return std::isfinite(value) && value <= 0;
        });
    }
    return false;
}

template <class T>
bool binary(const Value& value, Value& left, Value& right) {
    auto node = as<T>(value);
    if (!node || node->get_autob() != ov::op::AutoBroadcastType::NUMPY)
        return false;
    left = node->input_value(0);
    right = node->input_value(1);
    return true;
}

bool unsqueeze(const Value& value, int64_t axis, Value& input) {
    auto node = as<ov::op::v0::Unsqueeze>(value);
    if (!node || value.get_partial_shape().rank().is_dynamic())
        return false;
    const auto rank = value.get_partial_shape().rank().get_length();
    if (!integers(node->input_value(1), {axis}) && !integers(node->input_value(1), {axis - rank}))
        return false;
    input = node->input_value(0);
    return true;
}

bool normalized(const Value& value, bool query, int64_t width, Value& raw, float& epsilon) {
    Value input = value;
    if (query) {
        Value scale;
        if (!binary<ov::op::v1::Multiply>(value, input, scale))
            return false;
        float expected = 1.f / std::sqrt(static_cast<float>(width));
        if (scale.get_element_type() == ov::element::f16)
            expected = static_cast<float>(ov::float16(expected));
        if (!scalar(scale, expected))
            return false;
    }
    Value inverse_norm;
    if (!binary<ov::op::v1::Multiply>(input, raw, inverse_norm))
        return false;
    auto divide = as<ov::op::v1::Divide>(inverse_norm);
    auto sqrt = divide ? as<ov::op::v0::Sqrt>(divide->input_value(1)) : nullptr;
    if (!divide || !scalar(divide->input_value(0), 1) || !sqrt)
        return false;
    Value reduction, eps;
    if (!binary<ov::op::v1::Add>(sqrt->input_value(0), reduction, eps) || !positive_scalar(eps, epsilon))
        return false;
    auto sum = as<ov::op::v1::ReduceSum>(reduction);
    auto power = sum ? as<ov::op::v1::Power>(sum->input_value(0)) : nullptr;
    return sum && sum->get_keep_dims() && integers(sum->input_value(1), {-1}) && power &&
           power->input_value(0) == raw && scalar(power->input_value(1), 2);
}

struct RecurrentGDN {
    int64_t tokens = 0, heads = 0, key_width = 0, value_width = 0;
    Value query, key, value, gate, beta;

    static bool zero(const Value& value) {
        if (auto broadcast = as<ov::op::v3::Broadcast>(value))
            return scalar(broadcast->input_value(0), 0);
        auto data = as<ov::op::v0::Constant>(value);
        if (!data)
            return false;
        const auto values = data->cast_vector<float>();
        return std::all_of(values.begin(), values.end(), [](float v) { return v == 0; });
    }

    static bool reshaped(const Value& value, const std::vector<int64_t>& shape, Value& input) {
        auto node = as<ov::op::v1::Reshape>(value);
        if (!node || !integers(node->input_value(1), shape))
            return false;
        input = node->input_value(0);
        return true;
    }

    static bool gathered(const Value& value, const Value& data, const Value& iteration) {
        auto node = as<ov::op::v8::Gather>(value);
        return node && node->get_batch_dims() == 0 && node->input_value(0) == data &&
               node->input_value(1) == iteration && integers(node->input_value(2), {1});
    }

    static bool summed(const Value& value, Value& input) {
        auto node = as<ov::op::v1::ReduceSum>(value);
        if (!node || node->get_keep_dims() ||
            (!integers(node->input_value(1), {-2}) && !integers(node->input_value(1), {2})))
            return false;
        input = node->input_value(0);
        return true;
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
        const Value iteration = parameters[0], state = parameters[1], decay = parameters[2], k = parameters[3];
        const Value v = parameters[4], b = parameters[5], q = parameters[6], buffer = parameters[7];
        const auto& results = model->get_results();
        Value scatter_value, buffer_flat, indices, values;
        if (!reshaped(results[2]->input_value(0), {1, tokens, heads, value_width}, scatter_value))
            return false;
        auto scatter = as<ov::op::v3::ScatterNDUpdate>(scatter_value);
        if (!scatter || !reshaped(scatter->input_value(0), {-1}, buffer_flat) || buffer_flat != buffer ||
            !reshaped(scatter->input_value(1), {-1, 1}, indices) ||
            !reshaped(scatter->input_value(2), {-1}, values))
            return false;

        auto index_gather = as<ov::op::v8::Gather>(indices);
        Value range_value;
        if (!index_gather || !gathered(indices, index_gather->input_value(0), iteration) ||
            !reshaped(index_gather->input_value(0), {1, tokens, heads, value_width}, range_value))
            return false;
        auto range = as<ov::op::v4::Range>(range_value);
        if (!range || range->get_output_type() != ov::element::i64 ||
            !integers(range->input_value(0), {0}) || !integers(range->input_value(2), {1}))
            return false;
        auto product = as<ov::op::v1::ReduceProd>(range->input_value(1));
        auto shape = product ? as<ov::op::v3::ShapeOf>(product->input_value(0)) : nullptr;
        if (!product || product->get_keep_dims() || !integers(product->input_value(1), {0}) ||
            !shape || shape->get_output_type() != ov::element::i64 || shape->input_value(0) != buffer)
            return false;

        const auto updated = results[1]->input_value(0);
        Value output_product, output_state, q_column, q_token;
        if (!summed(values, output_product) ||
            !binary<ov::op::v1::Multiply>(output_product, output_state, q_column) || output_state != updated ||
            !unsqueeze(q_column, 3, q_token) || !gathered(q_token, q, iteration))
            return false;
        Value decayed, update, carried_state, decay_columns, decay_column, decay_token;
        if (!binary<ov::op::v1::Add>(updated, decayed, update) ||
            !binary<ov::op::v1::Multiply>(decayed, carried_state, decay_columns) || carried_state != state ||
            !unsqueeze(decay_columns, 3, decay_column) || !unsqueeze(decay_column, 2, decay_token) ||
            !gathered(decay_token, decay, iteration))
            return false;
        Value k_column, delta_row, k_token, delta, residual, beta_column, beta_token;
        if (!binary<ov::op::v1::Multiply>(update, k_column, delta_row) ||
            !unsqueeze(k_column, 3, k_token) || !gathered(k_token, k, iteration) ||
            !unsqueeze(delta_row, 2, delta) ||
            !binary<ov::op::v1::Multiply>(delta, residual, beta_column) ||
            !unsqueeze(beta_column, 2, beta_token) || !gathered(beta_token, b, iteration))
            return false;
        Value v_token, prediction, prediction_product, prediction_state, prediction_key;
        return binary<ov::op::v1::Subtract>(residual, v_token, prediction) && gathered(v_token, v, iteration) &&
               summed(prediction, prediction_product) &&
               binary<ov::op::v1::Multiply>(prediction_product, prediction_state, prediction_key) &&
               prediction_state == decayed && prediction_key == k_column;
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
        Value raw_q, raw_k;
        float q_epsilon, k_epsilon;
        if (!normalized(loop->input_value(7), true, key_width, raw_q, q_epsilon) ||
            !normalized(loop->input_value(4), false, key_width, raw_k, k_epsilon))
            return false;
        auto scaled_query = as<ov::op::v1::Multiply>(loop->input_value(7));
        auto decay = as<ov::op::v0::Exp>(loop->input_value(3));
        if (!decay || !nonpositive_gate(decay->input_value(0)) ||
            !as<ov::op::v0::Sigmoid>(loop->input_value(6)) || !body(model))
            return false;
        // Keep the original normalization; the paged kernel always supplies 1/sqrt(K).
        query = scaled_query->input_value(0);
        key = loop->input_value(4);
        value = loop->input_value(5);
        gate = decay->input_value(0);
        beta = loop->input_value(6);
        return true;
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
                                 g.get_node_shared_ptr(), beta.get_node_shared_ptr(), fused, output.get_node_shared_ptr()});
    fused->get_rt_info()[recurrent_gdn_stateless] = true;
    fused->set_friendly_name(root->get_friendly_name() + "/PagedGatedDeltaNet");
    output.get_node_shared_ptr()->set_friendly_name(root->get_friendly_name());
    ov::replace_node(root, output.get_node_shared_ptr());
    return fused;
}

}  // namespace

FuseRecurrentGatedDeltaNet::FuseRecurrentGatedDeltaNet() {
    auto pattern = ov::pass::pattern::wrap_type<ov::op::v5::Loop>();
    ov::matcher_pass_callback callback = [this](ov::pass::pattern::Matcher& matcher) {
        const auto loop = ov::as_type_ptr<ov::op::v5::Loop>(matcher.get_match_root());
        if (transformation_callback(loop))
            return false;
        RecurrentGDN match;
        if (!match.match(loop))
            return false;
        auto fused = replace_stateless_gdn(loop, {loop}, match.query, match.key, match.value, match.gate, match.beta,
                                           match.tokens, match.heads, match.key_width, match.value_width, false);
        if (fused->get_output_element_type(0) == ov::element::f32)
            ov::disable_conversion(fused, ov::element::f16);
        return true;
    };
    register_matcher(std::make_shared<ov::pass::pattern::Matcher>(pattern, "FuseRecurrentGatedDeltaNet"), callback);
}

}  // namespace ov::intel_gpu
