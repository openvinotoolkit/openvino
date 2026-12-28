// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "paged_attention.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <set>

#include "openvino/core/except.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/type/bfloat16.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/paged_attention.hpp"
#include "openvino/op/parameter.hpp"

namespace ov::test::mp_mock {
namespace {

constexpr size_t key_cache_input = 3;
constexpr size_t value_cache_input = 4;
/// Query to ALiBi slopes; the maximum context length that follows is not needed.
constexpr size_t used_inputs = 12;
/// From the score aggregation window on, every input must be empty or zero.
constexpr size_t first_unsupported_input = 13;

HeadLayout head_layout(const ov::op::PagedAttentionExtension& attention) {
    const auto& rt_info = attention.get_rt_info();
    const auto read = [&](const char* name, size_t input, size_t axis) -> size_t {
        size_t value = 0;
        if (const auto it = rt_info.find(name); it != rt_info.end()) {
            value = it->second.as<size_t>();
        } else {
            // A settled cache input tells it too.
            const auto& shape = attention.get_input_partial_shape(input);
            OPENVINO_ASSERT(shape.rank().is_static() && shape.size() == 4 && shape[axis].is_static(),
                            "[MOCK] paged attention ",
                            attention.get_friendly_name(),
                            " has no ",
                            name,
                            " in its runtime info");
            value = static_cast<size_t>(shape[axis].get_length());
        }
        OPENVINO_ASSERT(value > 0, "[MOCK] paged attention ", attention.get_friendly_name(), " has ", name, " 0");
        return value;
    };
    return {read("num_k_heads", key_cache_input, 1),
            read("k_head_size", key_cache_input, 3),
            read("num_v_heads", value_cache_input, 1),
            read("v_head_size", value_cache_input, 3)};
}

std::shared_ptr<ov::op::v0::Parameter> cache_parameter(const ov::op::PagedAttentionExtension& attention, size_t input) {
    auto parameter = ov::as_type_ptr<ov::op::v0::Parameter>(attention.get_input_node_shared_ptr(input));
    OPENVINO_ASSERT(parameter,
                    "[MOCK] the cache input ",
                    input,
                    " of paged attention ",
                    attention.get_friendly_name(),
                    " is not an input of the model");
    return parameter;
}

bool is_unused(const ov::Output<ov::Node>& input) {
    const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(input.get_node_shared_ptr());
    if (!constant)
        return false;
    const auto values = constant->cast_vector<double>();
    return std::all_of(values.begin(), values.end(), [](double value) {
        return value == 0.0;
    });
}

float load(const ov::Tensor& tensor, size_t index) {
    const auto& type = tensor.get_element_type();
    if (type == ov::element::f32)
        return tensor.data<const float>()[index];
    if (type == ov::element::f16)
        return static_cast<float>(tensor.data<const ov::float16>()[index]);
    if (type == ov::element::bf16)
        return static_cast<float>(tensor.data<const ov::bfloat16>()[index]);
    OPENVINO_THROW("[MOCK] paged attention does not read ", type);
}

void store(ov::Tensor& tensor, size_t index, float value) {
    const auto& type = tensor.get_element_type();
    if (type == ov::element::f32) {
        tensor.data<float>()[index] = value;
    } else if (type == ov::element::f16) {
        tensor.data<ov::float16>()[index] = ov::float16(value);
    } else if (type == ov::element::bf16) {
        tensor.data<ov::bfloat16>()[index] = ov::bfloat16(value);
    } else {
        OPENVINO_THROW("[MOCK] paged attention does not write ", type);
    }
}

std::vector<float> to_floats(const ov::Tensor& tensor) {
    std::vector<float> values(tensor.get_size());
    for (size_t i = 0; i < values.size(); ++i)
        values[i] = load(tensor, i);
    return values;
}

}  // namespace

void settle_caches(ov::Model& model, const ov::element::Type& precision) {
    bool settled = false;
    for (const auto& op : model.get_ordered_ops()) {
        const auto attention = ov::as_type_ptr<ov::op::PagedAttentionExtension>(op);
        if (!attention)
            continue;
        const auto layout = head_layout(*attention);
        const auto settle = [&](size_t input, size_t heads, size_t head_size) {
            auto parameter = cache_parameter(*attention, input);
            parameter->set_element_type(precision);
            parameter->set_partial_shape({ov::Dimension::dynamic(),
                                          ov::Dimension(static_cast<int64_t>(heads)),
                                          ov::Dimension(static_cast<int64_t>(cache_block_size)),
                                          ov::Dimension(static_cast<int64_t>(head_size))});
        };
        settle(key_cache_input, layout.k_heads, layout.k_head_size);
        settle(value_cache_input, layout.v_heads, layout.v_head_size);
        settled = true;
    }
    if (settled)
        model.validate_nodes_and_infer_types();
}

std::vector<ov::AttentionCache::GroupInfo> cache_groups(const ov::Model& model) {
    std::set<size_t> ports;
    for (const auto& op : model.get_ordered_ops()) {
        const auto attention = ov::as_type_ptr<ov::op::PagedAttentionExtension>(op);
        if (!attention)
            continue;
        for (const auto input : {key_cache_input, value_cache_input})
            ports.insert(static_cast<size_t>(model.get_parameter_index(cache_parameter(*attention, input))));
    }
    if (ports.empty())
        return {};

    ov::AttentionCache::GroupInfo group;
    group.kind = ov::AttentionCache::GroupInfo::Kind::KEY_VALUE;
    group.block_size = cache_block_size;
    for (const auto port : ports) {
        const auto input = model.input(port);
        const auto& shape = input.get_partial_shape();
        size_t block_elements = 1;
        for (size_t axis = 1; axis < shape.size(); ++axis)
            block_elements *= static_cast<size_t>(shape[axis].get_length());
        group.block_size_in_bytes += block_elements * input.get_element_type().size();

        ov::AttentionCache::TensorInfo tensor;
        tensor.name = input.get_any_name();
        const auto dot = tensor.name.rfind('.');
        OPENVINO_ASSERT(dot != std::string::npos && dot + 1 < tensor.name.size() &&
                            std::all_of(tensor.name.begin() + dot + 1,
                                        tensor.name.end(),
                                        [](char c) {
                                            return std::isdigit(static_cast<unsigned char>(c)) != 0;
                                        }),
                        "[MOCK] cache input ",
                        tensor.name,
                        " does not end in its layer index");
        tensor.layer = static_cast<size_t>(std::stoull(tensor.name.substr(dot + 1)));
        tensor.element_type = input.get_element_type();
        tensor.shape = shape;
        group.tensors.push_back(std::move(tensor));
    }
    return {group};
}

void bind_paged_attention(ov::Model& model) {
    for (const auto& op : model.get_ordered_ops()) {
        const auto attention = ov::as_type_ptr<ov::op::PagedAttentionExtension>(op);
        if (!attention)
            continue;
        const auto& name = attention->get_friendly_name();
        for (size_t output = 1; output < attention->get_output_size(); ++output)
            OPENVINO_ASSERT(attention->get_output_target_inputs(output).empty(),
                            "[MOCK] output ",
                            output,
                            " of paged attention ",
                            name,
                            " is read, but the mock does not compute it");
        for (size_t input = first_unsupported_input; input < attention->get_input_size(); ++input)
            OPENVINO_ASSERT(is_unused(attention->input_value(input)),
                            "[MOCK] paged attention ",
                            name,
                            " uses its input ",
                            input,
                            ", which the mock does not implement");
        ov::OutputVector inputs;
        for (size_t input = 0; input < used_inputs; ++input)
            inputs.push_back(attention->input_value(input));
        auto bound =
            std::make_shared<PagedAttentionOp>(inputs, head_layout(*attention), attention->get_write_kv_cache());
        bound->set_friendly_name(name);
        ov::copy_runtime_info(attention, bound);
        attention->output(0).replace(bound->output(0));
    }
}

PagedAttentionOp::PagedAttentionOp(const ov::OutputVector& inputs, const HeadLayout& layout, bool write_cache)
    : ov::op::Op(inputs),
      m_layout(layout),
      m_write_cache(write_cache) {
    constructor_validate_and_infer_types();
}

void PagedAttentionOp::validate_and_infer_types() {
    const auto& query = get_input_partial_shape(0);
    ov::PartialShape output{ov::Dimension::dynamic(), ov::Dimension::dynamic()};
    if (query.rank().is_static() && query.size() == 2) {
        output[0] = query[0];
        if (query[1].is_static())
            output[1] = static_cast<int64_t>(static_cast<size_t>(query[1].get_length()) / m_layout.k_head_size *
                                             m_layout.v_head_size);
    }
    set_output_type(0, get_input_element_type(0), output);
}

std::shared_ptr<ov::Node> PagedAttentionOp::clone_with_new_inputs(const ov::OutputVector& inputs) const {
    check_new_args_count(this, inputs);
    return std::make_shared<PagedAttentionOp>(inputs, m_layout, m_write_cache);
}

bool PagedAttentionOp::evaluate(ov::TensorVector& outputs, const ov::TensorVector& inputs) const {
    const auto& name = get_friendly_name();
    const auto [k_heads, k_size, v_heads, v_size] = m_layout;
    const auto query = to_floats(inputs[0]);
    const auto key = to_floats(inputs[1]);
    const auto value = to_floats(inputs[2]);
    // Written in place: the tensors share the memory of the cache the caller allocated.
    ov::Tensor key_cache = inputs[3];
    ov::Tensor value_cache = inputs[4];
    const auto* past_lens = inputs[5].data<const int32_t>();
    const auto* begins = inputs[6].data<const int32_t>();
    const auto* table = inputs[7].data<const int32_t>();
    const auto* table_begins = inputs[8].data<const int32_t>();
    const float scale = load(inputs[9], 0);
    const auto window = static_cast<size_t>(std::max(inputs[10].data<const int32_t>()[0], 0));
    OPENVINO_ASSERT(inputs[11].get_size() == 0,
                    "[MOCK] paged attention ",
                    name,
                    " has ALiBi slopes, which the mock does not implement");

    const size_t tokens = inputs[0].get_shape()[0];
    const size_t q_heads = inputs[0].get_shape()[1] / k_size;
    const ov::Shape key_shape{tokens, k_heads * k_size};
    const ov::Shape value_shape{tokens, v_heads * v_size};
    OPENVINO_ASSERT(q_heads % k_heads == 0 && q_heads % v_heads == 0 && inputs[1].get_shape() == key_shape &&
                        inputs[2].get_shape() == value_shape,
                    "[MOCK] paged attention ",
                    name,
                    ": a query of ",
                    inputs[0].get_shape(),
                    ", a key of ",
                    inputs[1].get_shape(),
                    " and a value of ",
                    inputs[2].get_shape());
    const auto& k_shape = key_cache.get_shape();
    const auto& v_shape = value_cache.get_shape();
    OPENVINO_ASSERT(k_shape.size() == 4 && v_shape.size() == 4 && k_shape[0] == v_shape[0] && k_shape[1] == k_heads &&
                        k_shape[2] == cache_block_size && k_shape[3] == k_size && v_shape[1] == v_heads &&
                        v_shape[2] == cache_block_size && v_shape[3] == v_size,
                    "[MOCK] paged attention ",
                    name,
                    ": a key cache of ",
                    k_shape,
                    " and a value cache of ",
                    v_shape);
    const size_t blocks = k_shape[0];
    const size_t sequences = inputs[5].get_size();
    OPENVINO_ASSERT(inputs[6].get_size() == sequences + 1 && inputs[8].get_size() == sequences + 1 && begins[0] == 0 &&
                        static_cast<size_t>(begins[sequences]) == tokens,
                    "[MOCK] paged attention ",
                    name,
                    ": the subsequences do not cover the ",
                    tokens,
                    " tokens");

    // Where `position` of `sequence` starts in a cache of `heads` heads of `head_size`.
    const auto cache_offset = [&](size_t sequence, size_t position, size_t head, size_t heads, size_t head_size) {
        const auto slot = position / cache_block_size;
        const auto first = static_cast<size_t>(table_begins[sequence]);
        const auto count = static_cast<size_t>(table_begins[sequence + 1]) - first;
        OPENVINO_ASSERT(slot < count,
                        "[MOCK] position ",
                        position,
                        " of sequence ",
                        sequence,
                        " is past its ",
                        count,
                        " blocks");
        const auto block = table[first + slot];
        OPENVINO_ASSERT(block >= 0 && static_cast<size_t>(block) < blocks,
                        "[MOCK] block ",
                        block,
                        " is outside the cache of ",
                        blocks,
                        " blocks");
        return ((static_cast<size_t>(block) * heads + head) * cache_block_size + position % cache_block_size) *
               head_size;
    };

    std::vector<float> result(tokens * q_heads * v_size, 0.0f);
    std::vector<float> weights;
    for (size_t sequence = 0; sequence < sequences; ++sequence) {
        OPENVINO_ASSERT(past_lens[sequence] >= 0 && begins[sequence] <= begins[sequence + 1] &&
                            table_begins[sequence] >= 0 && table_begins[sequence] <= table_begins[sequence + 1] &&
                            static_cast<size_t>(table_begins[sequence + 1]) <= inputs[7].get_size(),
                        "[MOCK] paged attention ",
                        name,
                        ": invalid metadata of sequence ",
                        sequence);
        const auto past = static_cast<size_t>(past_lens[sequence]);
        const auto first = static_cast<size_t>(begins[sequence]);
        const auto end = static_cast<size_t>(begins[sequence + 1]);
        for (size_t token = first; token < end && m_write_cache; ++token) {
            const auto position = past + token - first;
            for (size_t head = 0; head < k_heads; ++head) {
                const auto offset = cache_offset(sequence, position, head, k_heads, k_size);
                for (size_t i = 0; i < k_size; ++i)
                    store(key_cache, offset + i, key[(token * k_heads + head) * k_size + i]);
            }
            for (size_t head = 0; head < v_heads; ++head) {
                const auto offset = cache_offset(sequence, position, head, v_heads, v_size);
                for (size_t i = 0; i < v_size; ++i)
                    store(value_cache, offset + i, value[(token * v_heads + head) * v_size + i]);
            }
        }
        for (size_t token = first; token < end; ++token) {
            const auto position = past + token - first;
            const auto oldest = window > 0 && position + 1 > window ? position + 1 - window : 0;
            for (size_t head = 0; head < q_heads; ++head) {
                const auto k_head = head / (q_heads / k_heads);
                const auto v_head = head / (q_heads / v_heads);
                const auto* q = &query[(token * q_heads + head) * k_size];
                weights.assign(position + 1 - oldest, 0.0f);
                float max_score = -std::numeric_limits<float>::infinity();
                for (size_t p = oldest; p <= position; ++p) {
                    const auto offset = cache_offset(sequence, p, k_head, k_heads, k_size);
                    float score = 0.0f;
                    for (size_t i = 0; i < k_size; ++i)
                        score += q[i] * load(key_cache, offset + i);
                    weights[p - oldest] = score * scale;
                    max_score = std::max(max_score, weights[p - oldest]);
                }
                float total = 0.0f;
                for (auto& weight : weights) {
                    weight = std::exp(weight - max_score);
                    total += weight;
                }
                auto* out = &result[(token * q_heads + head) * v_size];
                for (size_t p = oldest; p <= position; ++p) {
                    const auto offset = cache_offset(sequence, p, v_head, v_heads, v_size);
                    const auto weight = weights[p - oldest] / total;
                    for (size_t i = 0; i < v_size; ++i)
                        out[i] += weight * load(value_cache, offset + i);
                }
            }
        }
    }

    auto& output = outputs[0];
    output.set_shape({tokens, q_heads * v_size});
    for (size_t i = 0; i < result.size(); ++i)
        store(output, i, result[i]);
    return true;
}

bool PagedAttentionOp::has_evaluate() const {
    return true;
}

}  // namespace ov::test::mp_mock
