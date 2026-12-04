#include "transformations/utils/gguf_postprocessing.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <set>
#include <tuple>

#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/bitwise_and.hpp"
#include "openvino/op/bitwise_right_shift.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

namespace ov::frontend::gguf {

Output<Node> hadamard_butterfly(Output<Node> input,
                                int64_t block,
                                const GGUFConstantFactory& factory,
                                bool keep_fp32) {
    using namespace ov::op;
    const auto original_type = input.get_element_type();
    if (keep_fp32 && original_type != ov::element::f32)
        input = std::make_shared<v0::Convert>(input, ov::element::f32);
    const auto constant = [&](ov::element::Type type, const ov::Shape& shape, const std::vector<int64_t>& values) {
        return factory ? factory(type, shape, values) : v0::Constant::create(type, shape, values);
    };
    const auto axis = constant(ov::element::i64, {}, {1});
    for (int64_t stride = 1; stride < block; stride *= 2) {
        std::vector<int64_t> indices(block), stage_signs(block);
        for (int64_t i = 0; i < block; ++i) {
            indices[i] = i ^ stride;
            stage_signs[i] = (i & stride) == 0 ? 1 : -1;
        }
        const auto permuted =
            std::make_shared<v8::Gather>(input,
                                         constant(ov::element::i64, {static_cast<size_t>(block)}, indices),
                                         axis);
        const auto signed_input = std::make_shared<v1::Multiply>(
            input,
            constant(input.get_element_type(), {static_cast<size_t>(block)}, stage_signs));
        input = std::make_shared<v1::Add>(signed_input, permuted);
        if (keep_fp32) {
            for (const auto& node : ov::NodeVector{permuted, signed_input, input.get_node_shared_ptr()})
                ov::disable_conversion(node, ov::element::f16);
        }
    }
    const auto scale = v0::Constant::create(input.get_element_type(), {}, {1.f / std::sqrt(static_cast<float>(block))});
    input = std::make_shared<v1::Multiply>(input, scale);
    if (keep_fp32) {
        ov::disable_conversion(input.get_node_shared_ptr(), ov::element::f16);
        if (original_type != ov::element::f32)
            input = std::make_shared<v0::Convert>(input, original_type);
    }
    return input;
}

void decompose_hadamard(Output<Node> input) {
    while (ov::is_type<ov::op::v0::Convert>(input.get_node_shared_ptr()) ||
           ov::is_type<ov::op::v1::Reshape>(input.get_node_shared_ptr()) ||
           ov::is_type<ov::op::v0::Squeeze>(input.get_node_shared_ptr()) ||
           ov::is_type<ov::op::v0::Unsqueeze>(input.get_node_shared_ptr())) {
        input = input.get_node()->input_value(0);
    }
    const auto rotation = ov::as_type_ptr<ov::op::v0::MatMul>(input.get_node_shared_ptr());
    if (!rotation)
        return;
    const auto marker = rotation->get_rt_info().find("gguf_hadamard_block");
    if (marker == rotation->get_rt_info().end() || rotation->output(0).get_target_inputs().empty())
        return;
    input = rotation->input_value(0);
    const auto block = marker->second.as<int64_t>();
    const bool flatten = input.get_partial_shape().rank() != 2;
    std::shared_ptr<ov::Node> shape;
    if (flatten) {
        shape = std::make_shared<ov::op::v3::ShapeOf>(input, ov::element::i64);
        input = std::make_shared<ov::op::v1::Reshape>(
            input,
            ov::op::v0::Constant::create<int64_t>(ov::element::i64, {2}, {-1, block}),
            false);
    }
    ov::Output<ov::Node> replacement = hadamard_butterfly(input, block, {}, true);
    if (flatten)
        replacement = std::make_shared<ov::op::v1::Reshape>(replacement, shape, false);
    rotation->get_rt_info().erase(marker);
    ov::copy_runtime_info(rotation, replacement.get_node_shared_ptr());
    ov::copy_output_runtime_info({rotation->output(0)}, {replacement});
    replacement.get_node_shared_ptr()->set_friendly_name(rotation->get_friendly_name());
    ov::replace_node(rotation, replacement.get_node_shared_ptr());
}

namespace {
class ActivationGroups {
public:
    size_t get(const ov::Output<ov::Node>& output) {
        if (const auto found = m_ids.find(output); found != m_ids.end())
            return found->second;
        const auto node = output.get_node_shared_ptr();
        if (!node->get_control_dependencies().empty() || !node->get_control_dependents().empty())
            return m_ids[output] = m_next++;
        std::vector<int64_t> attributes;
        bool comparable = true;
        if (const auto reshape = ov::as_type_ptr<ov::op::v1::Reshape>(node)) {
            const auto& shape = reshape->get_input_partial_shape(0);
            const auto pattern = ov::as_type_ptr<ov::op::v0::Constant>(reshape->get_input_node_shared_ptr(1));
            if (pattern && shape.rank().is_static() && shape == output.get_partial_shape() &&
                (shape.is_static() ||
                 (shape.size() > 0 && std::all_of(shape.begin() + 1, shape.end(), [](const ov::Dimension& dim) {
                      return dim.is_static();
                  }))))
                return m_ids[output] = get(reshape->input_value(0));
            attributes.push_back(reshape->get_special_zero());
        } else if (const auto convert = ov::as_type_ptr<ov::op::v0::Convert>(node)) {
            if (convert->get_input_element_type(0) == convert->get_element_type())
                return m_ids[output] = get(convert->input_value(0));
            attributes.push_back(static_cast<int64_t>(static_cast<ov::element::Type_t>(convert->get_element_type())));
        } else if (const auto shape = ov::as_type_ptr<ov::op::v3::ShapeOf>(node))
            attributes.push_back(static_cast<int64_t>(static_cast<ov::element::Type_t>(shape->get_output_type())));
        else if (const auto split = ov::as_type_ptr<ov::op::v1::Split>(node))
            attributes.push_back(split->get_num_splits());
        else if (const auto gather = ov::as_type_ptr<ov::op::v8::Gather>(node))
            attributes.push_back(gather->get_batch_dims());
        else if (const auto concat = ov::as_type_ptr<ov::op::v0::Concat>(node))
            attributes.push_back(concat->get_axis());
        else if (ov::is_type<ov::op::v1::Add>(node) || ov::is_type<ov::op::v1::Subtract>(node) ||
                 ov::is_type<ov::op::v1::Multiply>(node) || ov::is_type<ov::op::v1::Divide>(node)) {
            const auto binary = ov::as_type_ptr<ov::op::util::BinaryElementwiseArithmetic>(node);
            attributes = {static_cast<int64_t>(binary->get_autob().m_type), binary->get_autob().m_axis};
        } else
            comparable = ov::is_type<ov::op::v1::Transpose>(node);
        if (const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(node)) {
            auto& constants = m_constants[{constant->get_element_type(), constant->get_shape()}];
            for (const auto& [value, id] : constants) {
                if (std::memcmp(value->get_data_ptr(), constant->get_data_ptr(), constant->get_byte_size()) == 0)
                    return m_ids[output] = id;
            }
            const auto id = m_next++;
            constants.emplace_back(constant, id);
            return m_ids[output] = id;
        }
        if (!comparable)
            return m_ids[output] = m_next++;
        std::vector<size_t> inputs;
        for (const auto& input : node->input_values())
            inputs.push_back(get(input));
        const auto key = std::make_tuple(node->get_type_info(), output.get_index(), inputs, attributes);
        auto [found, inserted] = m_operations.emplace(key, m_next);
        if (inserted)
            ++m_next;
        return m_ids[output] = found->second;
    }

private:
    size_t m_next = 0;
    std::map<ov::Output<ov::Node>, size_t> m_ids;
    std::map<std::pair<ov::element::Type, ov::Shape>,
             std::vector<std::pair<std::shared_ptr<ov::op::v0::Constant>, size_t>>>
        m_constants;
    std::map<std::tuple<ov::DiscreteTypeInfo, size_t, std::vector<size_t>, std::vector<int64_t>>, size_t> m_operations;
};

}  // namespace

std::shared_ptr<ov::Node> gather_packed_u2_rows(const ov::Output<ov::Node>& data, const ov::Output<ov::Node>& indices) {
    const auto axis = ov::op::v0::Constant::create(ov::element::i32, {}, {0});
    const auto output_convert = ov::as_type_ptr<ov::op::v0::Convert>(data.get_node_shared_ptr());
    if (!output_convert || data.get_element_type() != ov::element::f32 || !data.get_partial_shape().is_static() ||
        data.get_partial_shape().rank() != 2 || indices.get_partial_shape().rank() != 2)
        return nullptr;
    const auto reshape = ov::as_type_ptr<ov::op::v1::Reshape>(output_convert->get_input_node_shared_ptr(0));
    if (!reshape)
        return nullptr;
    const auto multiply = ov::as_type_ptr<ov::op::v1::Multiply>(reshape->get_input_node_shared_ptr(0));
    if (!multiply || multiply->get_element_type() != ov::element::f16)
        return nullptr;
    const auto scales = ov::as_type_ptr<ov::op::v0::Constant>(multiply->get_input_node_shared_ptr(1));
    const auto subtract = ov::as_type_ptr<ov::op::v1::Subtract>(multiply->get_input_node_shared_ptr(0));
    if (!scales || scales->get_element_type() != ov::element::f16 || !subtract)
        return nullptr;
    const auto convert = ov::as_type_ptr<ov::op::v0::Convert>(subtract->get_input_node_shared_ptr(0));
    const auto zp_convert = ov::as_type_ptr<ov::op::v0::Convert>(subtract->get_input_node_shared_ptr(1));
    if (!convert || convert->get_element_type() != ov::element::f16)
        return nullptr;
    const auto weights = ov::as_type_ptr<ov::op::v0::Constant>(convert->get_input_node_shared_ptr(0));
    const auto zp = ov::as_type_ptr<ov::op::v0::Constant>(zp_convert ? zp_convert->get_input_node_shared_ptr(0)
                                                                     : subtract->get_input_node_shared_ptr(1));
    if (!weights || weights->get_element_type() != ov::element::u2 || weights->get_shape().size() != 3 ||
        weights->get_shape().back() % 4 != 0 || !zp ||
        (zp->get_element_type() != ov::element::u8 && zp->get_element_type() != ov::element::f16) ||
        !zp->get_shape().empty() || zp->cast_vector<float>()[0] != 1.f)
        return nullptr;

    const auto shape = data.get_shape();
    const auto rows = shape[0];
    const auto cols = shape[1];
    if (weights->get_shape()[0] != rows || weights->get_shape()[1] * weights->get_shape()[2] != cols ||
        scales->get_shape() != ov::Shape{rows, weights->get_shape()[1], 1})
        return nullptr;
    const auto& compressed_shape = weights->get_shape();
    // Gather packed bytes before unpacking, sharing the original two-bit buffer.
    auto dictionary =
        std::make_shared<ov::op::v0::Constant>(ov::element::u8,
                                               ov::Shape{rows, compressed_shape[1], compressed_shape[2] / 4},
                                               weights->get_data_ptr(),
                                               weights);
    dictionary->set_friendly_name(weights->get_friendly_name() + "_gather_packed_u2");
    auto selected = std::make_shared<ov::op::v8::Gather>(dictionary, indices, axis);
    auto packed_values = std::make_shared<ov::op::v0::Convert>(selected, ov::element::i32);
    auto expanded = std::make_shared<ov::op::v1::Reshape>(
        packed_values,
        ov::op::v0::Constant::create(ov::element::i64,
                                     {5},
                                     std::vector<int64_t>{0,
                                                          0,
                                                          static_cast<int64_t>(compressed_shape[1]),
                                                          static_cast<int64_t>(compressed_shape[2] / 4),
                                                          1}),
        true);
    auto shifted = std::make_shared<ov::op::v15::BitwiseRightShift>(
        expanded,
        ov::op::v0::Constant::create(ov::element::i32, {4}, {0, 2, 4, 6}));
    auto codes =
        std::make_shared<ov::op::v13::BitwiseAnd>(shifted, ov::op::v0::Constant::create(ov::element::i32, {}, {3}));
    auto grouped = std::make_shared<ov::op::v1::Reshape>(
        codes,
        ov::op::v0::Constant::create(ov::element::i64,
                                     {4},
                                     std::vector<int64_t>{0,
                                                          0,
                                                          static_cast<int64_t>(weights->get_shape()[1]),
                                                          static_cast<int64_t>(weights->get_shape()[2])}),
        true);
    auto values = std::make_shared<ov::op::v0::Convert>(grouped, ov::element::f16);
    auto signs = std::make_shared<ov::op::v1::Subtract>(values, subtract->input_value(1));
    auto selected_scales = std::make_shared<ov::op::v8::Gather>(scales, indices, axis);
    auto dequantized = std::make_shared<ov::op::v1::Multiply>(signs, selected_scales);
    auto restored = std::make_shared<ov::op::v1::Reshape>(
        dequantized,
        ov::op::v0::Constant::create(ov::element::i64, {3}, std::vector<int64_t>{0, 0, static_cast<int64_t>(cols)}),
        true);
    return std::make_shared<ov::op::v0::Convert>(restored, ov::element::f32);
}

void gather_packed_rows(const std::shared_ptr<ov::Model>& model) {
    for (const auto& node : model->get_ordered_ops()) {
        const auto gather = ov::as_type_ptr<ov::op::v8::Gather>(node);
        if (!gather || gather->get_batch_dims() != 0 ||
            !ov::is_type<ov::op::v0::Constant>(gather->get_input_node_shared_ptr(2)) ||
            ov::as_type_ptr<ov::op::v0::Constant>(gather->get_input_node_shared_ptr(2))->cast_vector<int64_t>() != std::vector<int64_t>{0})
            continue;
        if (const auto packed = gather_packed_u2_rows(gather->input_value(0), gather->input_value(1)))
            ov::replace_node_update_name(gather, packed);
    }
}

void normalize_u2_zero_points(const std::shared_ptr<ov::Model>& model) {
    const auto nodes = model->get_ordered_ops();
    if (std::none_of(nodes.begin(), nodes.end(), [](const std::shared_ptr<ov::Node>& node) {
            return node->get_rt_info().count("gguf_u2_zero_point_shape") != 0 ||
                   node->get_rt_info().count("gguf_hadamard_block") != 0;
        })) {
        return;
    }
    ActivationGroups activations;
    struct Projection {
        std::shared_ptr<ov::op::v1::Subtract> subtract;
        ov::Shape shape;
        ov::element::Type zp_type;
        ov::Output<ov::Node> input;
    };
    std::map<size_t, std::vector<Projection>> projections;
    for (const auto& node : nodes) {
        const auto matmul = ov::as_type_ptr<ov::op::v0::MatMul>(node);
        if (!matmul)
            continue;
        auto weight = matmul->get_input_node_shared_ptr(1);
        while (ov::is_type<ov::op::v0::Convert>(weight) || ov::is_type<ov::op::v1::Reshape>(weight) ||
               ov::is_type<ov::op::v1::Transpose>(weight)) {
            weight = weight->get_input_node_shared_ptr(0);
        }
        const auto multiply = ov::as_type_ptr<ov::op::v1::Multiply>(weight);
        if (!multiply)
            continue;
        const auto subtract = ov::as_type_ptr<ov::op::v1::Subtract>(multiply->get_input_node_shared_ptr(0));
        if (!subtract)
            continue;
        const auto convert = ov::as_type_ptr<ov::op::v0::Convert>(subtract->get_input_node_shared_ptr(0));
        if (!convert || convert->get_input_element_type(0) != ov::element::u2)
            continue;
        const auto& rt_info = subtract->get_rt_info();
        const auto shape = rt_info.find("gguf_u2_zero_point_shape");
        auto input = matmul->input_value(0);
        while (ov::is_type<ov::op::v0::Convert>(input.get_node_shared_ptr()))
            input = input.get_node_shared_ptr()->input_value(0);
        const auto zp_convert = ov::as_type_ptr<ov::op::v0::Convert>(subtract->get_input_node_shared_ptr(1));
        const auto zp_type = zp_convert ? zp_convert->get_input_element_type(0) : subtract->get_input_element_type(1);
        projections[activations.get(input)].push_back(
            {subtract, shape == rt_info.end() ? ov::Shape{} : shape->second.as<ov::Shape>(), zp_type, input});
    }
    std::set<ov::Node*> grouped;
    for (const auto& [input, group] : projections) {
        for (const auto& projection : group) {
            if (projection.shape.empty())
                grouped.insert(projection.subtract.get());
        }
    }
    bool changed;
    do {
        changed = false;
        for (const auto& [input, group] : projections) {
            if (std::none_of(group.begin(), group.end(), [&](const Projection& projection) {
                    return grouped.count(projection.subtract.get()) != 0;
                })) {
                continue;
            }
            for (const auto& projection : group)
                changed |= grouped.insert(projection.subtract.get()).second;
        }
    } while (changed);
    // Keep shared-input projections uniformly grouped when one needs the code-3 fallback.
    for (const auto& [input, group] : projections) {
        for (const auto& projection : group) {
            if (!grouped.count(projection.subtract.get()))
                continue;
            if (!projection.shape.empty()) {
                auto zp = ov::op::v0::Constant::create(projection.zp_type, projection.shape, {1});
                projection.subtract->input(1).replace_source_output(
                    std::make_shared<ov::op::v0::Convert>(zp, projection.subtract->get_element_type()));
                projection.subtract->get_rt_info().erase("gguf_u2_zero_point_shape");
            }
            decompose_hadamard(projection.input);
        }
    }
}


}  // namespace ov::frontend::gguf
