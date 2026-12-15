#include "prepare_gguf_weights.hpp"

#include <algorithm>
#include <set>
#include <vector>

#include "openvino/core/model.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/util/multi_subgraph_base.hpp"
#include "transformations/utils/gguf_weight_graph.hpp"

namespace ov::intel_gpu {
namespace {

namespace gguf = ov::frontend::gguf;
using ov::op::internal::GGUFFileWeight;

bool supports_file_type(int64_t type) {
    return type == gguf::GGUF_TYPE_Q4_K || type == gguf::GGUF_TYPE_Q5_K || type == gguf::GGUF_TYPE_Q6_K ||
           type == gguf::GGUF_TYPE_Q8_0;
}

bool supports_consumer(const Input<Node>& weight, size_t width) {
    const auto* node = weight.get_node();
    if (const auto* matmul = as_type<const op::v0::MatMul>(node)) {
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
    if (const auto* gather = as_type<const op::v8::Gather>(node)) {
        const auto indices = gather->get_input_element_type(1);
        const auto rank = gather->get_input_partial_shape(1).rank();
        const auto* axis = as_type<const op::v0::Constant>(gather->get_input_node_ptr(2));
        return weight.get_index() == 0 && gather->get_batch_dims() == 0 &&
               (indices == element::i32 || indices == element::i64) && rank.is_static() &&
               (rank.get_length() == 1 || rank.get_length() == 2) && axis && shape_size(axis->get_shape()) == 1 &&
               axis->cast_vector<int64_t>().front() == 0;
    }
    return false;
}

bool supports_weight(const GGUFFileWeight& weight) {
    const auto type = weight.get_gguf_type();
    if (!supports_file_type(type) || weight.get_input_size() != 1 || weight.has_column_selection()) {
        return false;
    }
    const auto* packed = as_type<const op::v0::Constant>(weight.get_input_node_ptr(0));
    const auto shape = weight.get_output_shape(0);
    const auto packed_type = gguf::gguf_native_element_type(type);
    if (!packed || shape.size() != 2 || !packed_type.is_gguf_block() || packed->get_element_type() != packed_type ||
        packed->get_shape() != shape || shape.back() % packed_type.block_elem_count() != 0 ||
        packed->get_byte_size() != gguf::gguf_packed_byte_size(static_cast<gguf::GgufTensorType>(type), shape)) {
        return false;
    }
    const auto consumers = weight.output(0).get_target_inputs();
    return !consumers.empty() && std::all_of(consumers.begin(), consumers.end(), [&](const auto& consumer) {
        return supports_consumer(consumer, shape.back());
    });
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

}  // namespace

GgufWeightEligibility get_gguf_weight_eligibility(const Model& model) {
    std::set<int64_t> visible_types;
    for (const auto& node : model.get_ordered_ops()) {
        if (const auto weight = as_type_ptr<GGUFFileWeight>(node)) {
            if (!supports_weight(*weight)) {
                return GgufWeightEligibility::Compatibility;
            }
            visible_types.insert(weight->get_gguf_type());
        } else if (const auto subgraph = as_type_ptr<op::util::MultiSubGraphOp>(node)) {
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

void prepare_gguf_weights(const std::shared_ptr<Model>& model) {
    if (get_gguf_weight_eligibility(*model) != GgufWeightEligibility::NoWeights) {
        pass::ConvertGGUFFileWeights().run_on_model(model);
    }
}

}  // namespace ov::intel_gpu