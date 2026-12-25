// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/core/type/element_type_info.hpp"
#include "prepare_gguf_weights.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <set>
#include <unordered_set>
#include <utility>
#include <vector>

#include "graph/impls/ocl_v2/gguf/fc_gguf_opt.hpp"
#include "intel_gpu/op/fully_connected_compressed.hpp"
#include "intel_gpu/op/placeholder.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/multi_subgraph_base.hpp"
#include "ov_ops/gather_compressed.hpp"
#include "transformations/utils/gguf_weight_graph.hpp"

namespace ov::intel_gpu {
namespace {

bool has_singleton_batch_prefix(const PartialShape& shape) {
    const auto rank = shape.rank();
    if (rank != 3 && rank != 4) {
        return false;
    }
    for (int64_t axis = 0; axis < rank.get_length() - 2; ++axis) {
        if (shape[axis] != Dimension(1)) {
            return false;
        }
    }
    return true;
}

namespace gguf = ov::frontend::gguf;
using ov::op::internal::GGUFFileWeight;
using ModelNodes = std::unordered_set<const Node*>;

ModelNodes index_nodes(const NodeVector& ops) {
    ModelNodes nodes;
    nodes.reserve(ops.size());
    for (const auto& node : ops) {
        nodes.insert(node.get());
    }
    return nodes;
}

bool supports_file_type(int64_t type) {
    return type == gguf::GGUF_TYPE_Q4_K || type == gguf::GGUF_TYPE_Q5_K || type == gguf::GGUF_TYPE_Q6_K ||
           type == gguf::GGUF_TYPE_Q8_0;
}

bool supports_consumer(const Input<Node>& weight, size_t width) {
    const auto* node = weight.get_node();
    if (const auto* matmul = as_type<const ov::op::v0::MatMul>(node)) {
        const auto activation = matmul->get_input_element_type(0);
        const auto& shape = matmul->get_input_partial_shape(0);
        const auto rank = shape.rank();
        if (weight.get_index() != 1 || matmul->get_transpose_a() || !matmul->get_transpose_b() ||
            (activation != element::f16 && activation != element::f32) || !rank.is_static() ||
            rank.get_length() < 2 || rank.get_length() > 4) {
            return false;
        }
        const auto& inner = shape[rank.get_length() - 1];
        return inner.is_static() && static_cast<size_t>(inner.get_length()) == width;
    }
    if (const auto* gather = as_type<const ov::op::v8::Gather>(node)) {
        const auto indices = gather->get_input_element_type(1);
        const auto rank = gather->get_input_partial_shape(1).rank();
        const auto* axis = as_type<const ov::op::v0::Constant>(gather->get_input_node_ptr(2));
         return weight.get_index() == 0 && gather->get_batch_dims() == 0 &&
             !gather->get_rt_info().count("dontReverseIndices") &&
               (indices == element::i32 || indices == element::i64) && rank.is_static() &&
               (rank.get_length() == 1 || rank.get_length() == 2) && axis && shape_size(axis->get_shape()) == 1 &&
               axis->cast_vector<int64_t>().front() == 0;
    }
    return false;
}

std::vector<int64_t> inverse_column_permutation(const GGUFFileWeight& weight) {
    const auto& columns = weight.get_columns();
    if (columns.empty() || columns.size() != weight.get_source_shape().back()) {
        return {};
    }
    std::vector<int64_t> inverse(columns.size(), -1);
    for (size_t logical = 0; logical < columns.size(); ++logical) {
        const auto source = static_cast<size_t>(columns[logical]);
        if (source >= inverse.size() || inverse[source] != -1) {
            return {};
        }
        inverse[source] = static_cast<int64_t>(logical);
    }
    return inverse;
}

bool supports_weight(const GGUFFileWeight& weight, const ModelNodes& nodes) {
    const auto type = weight.get_gguf_type();
    if (!supports_file_type(type) || weight.get_input_size() == 0 ||
        (weight.has_column_selection() && inverse_column_permutation(weight).empty())) {
        return false;
    }
    const auto shape = weight.get_output_shape(0);
    const auto packed_type = gguf::gguf_native_element_type(type);
    if (shape.size() != 2 || !ov::element::is_gguf_block(packed_type) ||
        shape.back() % ov::element::gguf_block_elem_count(packed_type) != 0) {
        return false;
    }
    auto remaining_rows = shape.front();
    for (const auto& fragment : weight.input_values()) {
        const auto* packed = as_type<const ov::op::v0::Constant>(fragment.get_node());
        if (!packed || packed->get_element_type() != packed_type) {
            return false;
        }
        const auto& fragment_shape = packed->get_shape();
        if (fragment_shape.size() != 2 || fragment_shape.back() != shape.back() || fragment_shape.front() == 0 ||
            fragment_shape.front() > remaining_rows ||
            packed->get_byte_size() != gguf::gguf_packed_byte_size(static_cast<gguf::GgufTensorType>(type), fragment_shape)) {
            return false;
        }
        remaining_rows -= fragment_shape.front();
    }
    if (remaining_rows != 0) {
        return false;
    }
    const auto consumers = weight.output(0).get_target_inputs();
    bool has_local_consumer = false;
    for (const auto& input : consumers) {
        const auto* consumer = input.get_node();
        if (!nodes.count(consumer)) {
            continue;
        }
        const auto downstream = consumer->output(0).get_target_inputs();
        const auto& controls = consumer->get_control_dependents();
        if ((weight.has_column_selection() && !is_type<ov::op::v0::MatMul>(consumer)) ||
            !supports_consumer(input, shape.back()) ||
            std::any_of(downstream.begin(), downstream.end(), [&](const auto& target) {
                return !nodes.count(target.get_node());
            }) ||
            std::any_of(controls.begin(), controls.end(), [&](const auto* target) { return !nodes.count(target); })) {
            return false;
        }
        has_local_consumer = true;
    }
    return has_local_consumer;
}

Output<Node> pack_native_weight(const GGUFFileWeight& weight) {
    if (weight.get_input_size() == 1) {
        return weight.input_value(0);
    }
    const auto shape = weight.get_output_shape(0);
    const auto type = static_cast<gguf::GgufTensorType>(weight.get_gguf_type());
    auto packed = std::make_shared<ov::op::v0::Constant>(gguf::gguf_native_element_type(type), shape);
    auto* destination = const_cast<char*>(packed->get_data_ptr<char>());
    for (const auto& fragment : weight.input_values()) {
        const auto* source = as_type<const ov::op::v0::Constant>(fragment.get_node());
        std::memcpy(destination, source->get_data_ptr(), source->get_byte_size());
        destination += source->get_byte_size();
    }
    packed->set_friendly_name(weight.get_friendly_name());
    return packed;
}

bool supports_file_metadata(const Model& model, const std::set<int64_t>& visible_types) {
    const auto& info = model.get_rt_info();
    const auto entry = info.find("quantized_types");
    if (entry == info.end()) {
        return true;
    }
    if (!entry->second.is<std::vector<int64_t>>()) {
        return false;
    }
    const auto& types = entry->second.as<std::vector<int64_t>>();
    return std::all_of(types.begin(), types.end(), supports_file_type) &&
           std::all_of(visible_types.begin(), visible_types.end(), [&](int64_t type) {
               return std::find(types.begin(), types.end(), type) != types.end();
           });
}

std::shared_ptr<Node> make_native_fc(const std::shared_ptr<Node>& matmul,
                                    const Output<Node>& packed,
                                    const std::shared_ptr<ov::op::v0::Constant>& inverse_columns,
                                    bool preserve_output_type,
                                    bool fp16_prefill = false) {
    auto activation = matmul->input_value(0);
    const auto output_type = matmul->get_output_element_type(0);
    if (inverse_columns) {
        const auto axis = ov::op::v0::Constant::create(element::i64, Shape{}, {-1});
        activation = std::make_shared<ov::op::v8::Gather>(activation, inverse_columns, axis);
    }
    if (fp16_prefill && activation.get_element_type() != element::f16) {
        activation = std::make_shared<ov::op::v0::Convert>(activation, element::f16);
    }
    std::shared_ptr<Node> restore_shape;
    std::shared_ptr<Node> batch_axes;
    const auto& activation_shape = activation.get_partial_shape();
    if (has_singleton_batch_prefix(activation_shape)) {
        const auto rank = activation_shape.rank().get_length();
        batch_axes = rank == 3 ? ov::op::v0::Constant::create(element::i64, Shape{1}, {0})
                               : ov::op::v0::Constant::create(element::i64, Shape{2}, {0, 1});
        activation = std::make_shared<ov::op::v0::Squeeze>(activation, batch_axes);
    } else if (activation_shape.rank().get_length() > 2) {
        const auto weights_shape = packed.get_shape();
        const auto shape = std::make_shared<ov::op::v3::ShapeOf>(activation);
        const auto index = [](int64_t value) {
            return ov::op::v0::Constant::create(element::i64, Shape{1}, {value});
        };
        const auto prefix = std::make_shared<ov::op::v8::Slice>(shape,
                                       index(0),
                                       index(activation_shape.rank().get_length() - 1),
                                       index(1));
        restore_shape = std::make_shared<ov::op::v0::Concat>(
            OutputVector{prefix, index(static_cast<int64_t>(weights_shape.front()))}, 0);
        auto flat_shape = ov::op::v0::Constant::create(element::i64,
                                                       Shape{2},
                                                       {int64_t{-1}, static_cast<int64_t>(weights_shape.back())});
        activation = std::make_shared<ov::op::v1::Reshape>(activation, flat_shape, false);
    }
    const auto bias = std::make_shared<op::Placeholder>();
    const auto scale = ov::op::v0::Constant::create(element::f16, Shape{1}, {1.f});
    const auto zero_point = std::make_shared<op::Placeholder>();
    const auto fc_output_type = fp16_prefill ? element::f16 : preserve_output_type ? output_type : element::dynamic;
    const auto fc = std::make_shared<op::FullyConnectedCompressed>(activation,
                                                                  packed,
                                                                  bias,
                                                                  scale,
                                                                  zero_point,
                                                                  fc_output_type);
    std::shared_ptr<Node> result = fc;
    if (batch_axes) {
        result = std::make_shared<ov::op::v0::Unsqueeze>(result, batch_axes);
    } else if (restore_shape) {
        result = std::make_shared<ov::op::v1::Reshape>(result, restore_shape, false);
    }
    if (fp16_prefill && output_type != element::f16) {
        result = std::make_shared<ov::op::v0::Convert>(result, output_type);
    }
    if (result != fc) {
        copy_runtime_info(matmul, fc);
        fc->set_friendly_name(matmul->get_friendly_name() + "/gguf_fc");
    }
    return result;
}

}  // namespace

GgufWeightEligibility get_gguf_weight_eligibility(const Model& model) {
    std::set<int64_t> visible_types;
    const auto ops = model.get_ordered_ops();
    ModelNodes nodes;
    for (const auto& node : ops) {
        if (const auto weight = as_type_ptr<GGUFFileWeight>(node)) {
            if (nodes.empty()) {
                nodes = index_nodes(ops);
            }
            if (!supports_weight(*weight, nodes)) {
                return GgufWeightEligibility::Compatibility;
            }
            visible_types.insert(weight->get_gguf_type());
        } else if (const auto subgraph = as_type_ptr<ov::op::util::MultiSubGraphOp>(node)) {
            for (const auto& body : subgraph->get_functions()) {
                if (body && get_gguf_weight_eligibility(*body) != GgufWeightEligibility::NoWeights) {
                    return GgufWeightEligibility::Compatibility;
                }
            }
        }
    }
    if (visible_types.empty()) {
        return GgufWeightEligibility::NoWeights;
    }
    return supports_file_metadata(model, visible_types) ? GgufWeightEligibility::NativeCandidate
                                                        : GgufWeightEligibility::Compatibility;
}

bool has_gguf_moe_candidate(const Model& model) {
    std::set<int64_t> visible_types;
    bool has_experts = false;
    for (const auto& node : model.get_ordered_ops()) {
        if (const auto weight = as_type_ptr<GGUFFileWeight>(node)) {
            const auto type = weight->get_gguf_type();
            if (!supports_file_type(type))
                return false;
            visible_types.insert(type);
            has_experts |= weight->get_output_partial_shape(0).rank() == 3;
        }
    }
    return has_experts && supports_file_metadata(model, visible_types);
}

bool can_execute_native_gguf_weights(const Model& model, bool opencl_fp16, bool required_subgroup_size) {
    if (!opencl_fp16 || get_gguf_weight_eligibility(model) != GgufWeightEligibility::NativeCandidate) {
        return false;
    }
    for (const auto& node : model.get_ordered_ops()) {
        if (const auto matmul = as_type_ptr<ov::op::v0::MatMul>(node)) {
            const auto weight = as_type_ptr<GGUFFileWeight>(matmul->get_input_node_shared_ptr(1));
            if (!weight) {
                continue;
            }
            const auto& activation = matmul->get_input_partial_shape(0);
            const auto weight_shape = weight->get_output_shape(0);
            if (!required_subgroup_size || weight_shape[0] == 0 || weight_shape[1] == 0 ||
                weight_shape[0] > std::numeric_limits<int>::max() / weight_shape[1]) {
                return false;
            }
            const auto max_rows = std::numeric_limits<int>::max() / std::max(weight_shape[0], weight_shape[1]);
            size_t min_rows = 1;
            for (size_t axis = 0; axis + 1 < activation.size(); ++axis) {
                const auto& dimension = activation[axis];
                const auto length = static_cast<size_t>(std::max<int64_t>(1, dimension.get_min_length()));
                if (dimension == Dimension(0) || length > max_rows / min_rows) {
                    return false;
                }
                min_rows *= length;
            }
        } else if (const auto gather = as_type_ptr<ov::op::v8::Gather>(node);
                   gather && is_type<GGUFFileWeight>(gather->get_input_node_shared_ptr(0))) {
            const auto& output = gather->get_output_partial_shape(0);
            if (output.is_static() && shape_size(output.to_shape()) > std::numeric_limits<uint32_t>::max()) {
                return false;
            }
        }
    }
    return true;
}

bool lower_native_gguf_weights(const std::shared_ptr<Model>& model,
                               bool shuffle_decode_weights,
                               const cldnn::engine* fp16_prefill_engine,
                               bool allow_flattened_prefill) {
    if (get_gguf_weight_eligibility(*model) != GgufWeightEligibility::NativeCandidate) {
        return false;
    }

    using ov::op::internal::GatherCompressed;
    using ov::op::v0::Constant;
    std::vector<std::pair<std::shared_ptr<Node>, std::shared_ptr<Node>>> replacements;
    const auto ops = model->get_ordered_ops();
    const auto nodes = index_nodes(ops);
    for (const auto& node : ops) {
        const auto weight = as_type_ptr<GGUFFileWeight>(node);
        if (!weight) {
            continue;
        }
        const auto packed = pack_native_weight(*weight);
        const auto inverse = inverse_column_permutation(*weight);
        const auto inverse_columns = inverse.empty() ? nullptr : Constant::create(element::i64, {inverse.size()}, inverse);
        std::shared_ptr<Constant> shuffled;
        for (const auto& input : weight->output(0).get_target_inputs()) {
            if (!nodes.count(input.get_node())) {
                continue;
            }
            const auto consumer = input.get_node()->shared_from_this();
            std::shared_ptr<Node> replacement;
            if (is_type<ov::op::v0::MatMul>(consumer)) {
                const auto& activation = consumer->get_input_partial_shape(0);
                const auto& shape = packed.get_shape();
                const auto weight_type = packed.get_element_type();
                const auto& rows = activation[activation.size() - 2];
                const bool unbounded = std::any_of(activation.begin(), activation.end() - 1, [](const auto& dimension) {
                    return dimension.get_max_length() == -1;
                });
                const bool flattened_prefill = allow_flattened_prefill && unbounded && activation.rank().get_length() > 2 &&
                                               !has_singleton_batch_prefix(activation);
                const bool static_batched_prefill = activation.is_static() && activation.rank().get_length() > 2 &&
                                                    !has_singleton_batch_prefix(activation);
                const bool shuffle_candidate = (weight_type == element::ggufq4k || weight_type == element::ggufq5k ||
                                                weight_type == element::ggufq6k || weight_type == element::ggufq80) &&
                                               (activation.rank() == 2 || flattened_prefill || static_batched_prefill ||
                                                (unbounded && has_singleton_batch_prefix(activation))) &&
                                               shape[1] % 256 == 0;
                auto max_rows = unbounded ? int64_t{2} : rows.get_max_length();
                if (static_batched_prefill) {
                    for (auto axis = activation.begin(); axis != activation.end() - 2; ++axis) {
                        const auto batch = axis->get_length();
                        if (batch == 0 || max_rows > std::numeric_limits<int>::max() / batch) {
                            max_rows = 0;
                            break;
                        }
                        max_rows *= batch;
                    }
                }
                const bool shuffle_decode = shuffle_candidate && shuffle_decode_weights && !unbounded && !static_batched_prefill &&
                                            rows == Dimension(1) &&
                                            shape[0] > 0 && shape[0] % 16 == 0 && shape[1] > 0 &&
                                            shape[0] <= std::numeric_limits<int>::max() / shape[1];
                const bool shuffle_prefill = shuffle_candidate && max_rows > 1 && fp16_prefill_engine &&
                                             ocl::can_execute_gguf_prefill(*fp16_prefill_engine,
                                                                          max_rows,
                                                                          shape[0],
                                                                          shape[1],
                                                                          weight_type);
                if (shuffle_decode || shuffle_prefill) {
                    if (!shuffled) {
                        shuffled = std::make_shared<Constant>(*as_type_ptr<Constant>(packed.get_node_shared_ptr()));
                        shuffled->set_friendly_name(weight->get_friendly_name() + "/gguf_shuffle");
                        for (const auto* key : {"gguf_ext_source", "gguf_ext_offset", "gguf_ext_size", "gguf_ext_source_path"}) {
                            shuffled->get_rt_info().erase(key);
                        }
                        shuffled->get_rt_info()[gguf_shuffle_pending] = true;
                    }
                    replacement = make_native_fc(consumer,
                                                 shuffled,
                                                 inverse_columns,
                                                 !flattened_prefill,
                                                 shuffle_prefill && !flattened_prefill);
                } else {
                    replacement = make_native_fc(consumer, packed, inverse_columns,
                                                 !unbounded && (shuffle_decode_weights || fp16_prefill_engine));
                }
            } else {
                const auto scale = Constant::create(element::f16, Shape{}, {1.f});
                auto gather = std::make_shared<GatherCompressed>(packed,
                                                                 consumer->input_value(1),
                                                                 consumer->input_value(2),
                                                                 0,
                                                                 scale);
                copy_runtime_info(consumer, gather);
                replacement = std::make_shared<ov::op::v0::Convert>(gather, consumer->get_output_element_type(0));
            }
            if (replacement->get_output_partial_shape(0) != consumer->get_output_partial_shape(0) ||
                replacement->get_output_element_type(0) != consumer->get_output_element_type(0)) {
                return false;
            }
            copy_runtime_info(consumer, replacement);
            replacement->set_friendly_name(consumer->get_friendly_name());
            replacement->output(0).set_names(consumer->output(0).get_names());
            replacements.emplace_back(consumer, std::move(replacement));
        }
    }
    for (const auto& [consumer, replacement] : replacements) {
        replace_node(consumer, replacement);
    }
    return true;
}

void prepare_gguf_weights(const std::shared_ptr<Model>& model) {
    if (get_gguf_weight_eligibility(*model) != GgufWeightEligibility::NoWeights) {
        pass::ConvertGGUFFileWeights().run_on_model(model);
    }
}

}  // namespace ov::intel_gpu