#include "prepare_gguf_weights.hpp"

#include <algorithm>
#include <vector>

#include "openvino/core/graph_util.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/util/multi_subgraph_base.hpp"
#include "ov_ops/fully_connected_compressed.hpp"
#include "ov_ops/gather_compressed.hpp"
#include "transformations/common_optimizations/convert_gguf_weights.hpp"
#include "transformations/utils/gguf_quants.hpp"

namespace ov::intel_gpu {
namespace {
using op::internal::FullyConnectedCompressed;
using op::internal::GatherCompressed;
using op::internal::GGUFFileWeight;
using op::v0::Constant;
using op::v0::MatMul;
using op::v8::Gather;

element::Type native_file_type(int64_t type) {
    using namespace ov::frontend::gguf;
    switch (type) {
    case GGUF_TYPE_Q4_K: return element::gguf_q4_k;
    case GGUF_TYPE_Q5_K: return element::gguf_q5_k;
    case GGUF_TYPE_Q6_K: return element::gguf_q6_k;
    case GGUF_TYPE_Q8_0: return element::gguf_q8_0;
    default: return element::dynamic;
    }
}

bool file_types_supported(const Model& model) {
    if (!model.has_rt_info("gguf_file", "source") || !model.has_rt_info("gguf_file", "quantized_types") ||
        model.get_rt_info<std::string>("gguf_file", "source") != "GGUF")
        return true;
    const auto& types = model.get_rt_info<std::vector<int64_t>>("gguf_file", "quantized_types");
    return std::all_of(types.begin(), types.end(), [](auto type) { return native_file_type(type) != element::dynamic; });
}

bool is_float_activation(element::Type type) {
    return type == element::f16 || type == element::f32;
}

bool supports_projection(const Input<Node>& weight, size_t width, bool require_static_width) {
    const auto& node = *weight.get_node();
    const auto& shape = node.get_input_partial_shape(0);
    if (weight.get_index() != 1 || !is_float_activation(node.get_input_element_type(0)) ||
        shape.rank().is_dynamic() || shape.size() < 2 || shape.size() > 4)
        return false;
    const auto& last = shape[shape.size() - 1];
    return (!require_static_width || last.is_static()) && last.compatible(static_cast<int64_t>(width));
}

template <typename T>
bool constant_equals(const Node& node, size_t port, T value) {
    const auto* constant = as_type<Constant>(node.get_input_node_ptr(port));
    return constant && shape_size(constant->get_shape()) == 1 && constant->cast_vector<T>().front() == value;
}

bool supports_row_gather(const Input<Node>& weight, int64_t batch_dims) {
    const auto& node = *weight.get_node();
    const auto rank = node.get_input_partial_shape(1).rank();
    const auto indices = node.get_input_element_type(1);
    return weight.get_index() == 0 && batch_dims == 0 && (indices == element::i32 || indices == element::i64) &&
           rank.is_static() && rank.get_length() >= 1 && rank.get_length() <= 2 && constant_equals<int64_t>(node, 2, 0);
}

bool supports_legacy(const Constant& raw) {
    const auto type = raw.get_element_type();
    const auto& shape = raw.get_shape();
    if ((type != element::gguf_q4_k && type != element::gguf_q5_k && type != element::gguf_q6_k && type != element::gguf_q8_0) ||
        shape.size() != 2 || !shape.front() || !shape.back() || shape.back() % type.block_elem_count() != 0)
        return false;
    for (const auto& input : raw.output(0).get_target_inputs()) {
        if (const auto* fc = as_type<FullyConnectedCompressed>(input.get_node())) {
            if (!supports_projection(input, shape.back(), false))
                return false;
            for (size_t port = 2; port < fc->get_input_size(); ++port) {
                const auto* constant = as_type<Constant>(fc->get_input_node_ptr(port));
                if (!constant || shape_size(constant->get_shape()) != 0)
                    return false;
            }
        } else if (const auto* gather = as_type<GatherCompressed>(input.get_node())) {
            if (gather->get_input_size() != 4 || !supports_row_gather(input, gather->get_batch_dims()) ||
                !is_float_activation(gather->get_output_element_type(0)) || !constant_equals(*gather, 3, 1.f))
                return false;
        } else {
            return false;
        }
    }
    return true;
}

struct WeightPlan {
    std::shared_ptr<GGUFFileWeight> weight;
    element::Type type;
    std::vector<int64_t> inverse;

    bool prepare() {
        const auto shape = weight->get_output_shape(0);
        if (type == element::dynamic || shape.size() != 2 || shape.back() % type.block_elem_count() != 0)
            return false;
        if (weight->has_column_selection()) {
            const auto& columns = weight->get_columns();
            if (columns.size() != weight->get_source_shape().back())
                return false;
            inverse.assign(columns.size(), -1);
            for (size_t logical = 0; logical < columns.size(); ++logical) {
                const auto source = static_cast<size_t>(columns[logical]);
                if (source >= inverse.size() || inverse[source] != -1)
                    return false;
                inverse[source] = static_cast<int64_t>(logical);
            }
        }
        for (const auto& input : weight->output(0).get_target_inputs()) {
            if (const auto* matmul = as_type<MatMul>(input.get_node())) {
                if (matmul->get_transpose_a() || !matmul->get_transpose_b() || !supports_projection(input, shape.back(), true))
                    return false;
            } else if (const auto* gather = as_type<Gather>(input.get_node())) {
                if (!inverse.empty() || !supports_row_gather(input, gather->get_batch_dims()))
                    return false;
            } else {
                return false;
            }
        }
        return true;
    }

    void apply() const {
        const auto bytes = weight->packed_bytes();
        auto raw = std::make_shared<Constant>(type, weight->get_output_shape(0), bytes->get_data_ptr(), bytes);
        raw->set_friendly_name(weight->get_friendly_name());
        const auto permutation = inverse.empty() ? nullptr : Constant::create(element::i64, {inverse.size()}, inverse);
        const auto consumers = weight->output(0).get_target_inputs();
        for (const auto& input : consumers) {
            auto user = input.get_node()->shared_from_this();
            std::shared_ptr<Node> replacement;
            if (is_type<MatMul>(user)) {
                auto empty = std::make_shared<Constant>(element::f32, Shape{0});
                auto activation = user->input_value(0);
                if (permutation)
                    activation = std::make_shared<Gather>(activation, permutation, Constant::create(element::i64, {}, {-1}));
                replacement = std::make_shared<FullyConnectedCompressed>(activation, raw, empty, empty, empty, element::dynamic);
            } else {
                auto scale = Constant::create(element::f16, {}, {1.f});
                auto gathered = std::make_shared<GatherCompressed>(raw, user->input_value(1), user->input_value(2), 0, scale);
                replacement = std::make_shared<op::v0::Convert>(gathered, user->get_output_element_type(0));
            }
            copy_runtime_info(user, replacement);
            replacement->set_friendly_name(user->get_friendly_name());
            replace_node(user, replacement);
        }
    }
};

bool try_native(Model& model) {
    std::vector<WeightPlan> plans;
    for (const auto& node : model.get_ordered_ops()) {
        if (is_type<op::util::MultiSubGraphOp>(node))
            return false;
        if (auto weight = as_type_ptr<GGUFFileWeight>(node)) {
            plans.push_back({weight, native_file_type(weight->get_gguf_type()), {}});
            if (!plans.back().prepare())
                return false;
        } else if (const auto* raw = as_type<Constant>(node.get()); raw && raw->get_element_type().is_gguf_block() && !supports_legacy(*raw)) {
            return false;
        }
    }
    for (const auto& plan : plans)
        plan.apply();
    return true;
}
}  // namespace

void prepare_gguf_weights(const std::shared_ptr<Model>& model, bool native_ocl) {
    if (!native_ocl || !file_types_supported(*model) || !try_native(*model))
        pass::ConvertGGUFFileWeights(true).run_on_model(model);
}
}  // namespace ov::intel_gpu