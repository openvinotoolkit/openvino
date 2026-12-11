// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "weights.hpp"

#include <algorithm>
#include <cstring>
#include <functional>
#include <map>
#include <numeric>
#include <set>
#include <tuple>
#include <vector>

#include "openvino/core/except.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "utils.hpp"

namespace ov::frontend::gguf {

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

std::shared_ptr<ov::Node> make_weight_node(const GgufWeight& source) {
    if (source.native)
        return make_weight_node(unpack_gguf_weight(source), source.qtype, source.source_name);
    const auto& shape = source.shape;
    if (shape.size() > 2 && source.qtype == GGUF_TYPE_MXFP4) {
        const auto packed_shape = mxfp4_packed_shape(shape);
        OPENVINO_ASSERT(source.data.get_byte_size() == ov::shape_size(packed_shape), "MXFP4 packed byte size mismatch");
        return std::make_shared<ov::op::v0::Constant>(ov::element::u8, packed_shape, source.data.data());
    }
    if (shape.size() > 2) {
        const auto rows = std::accumulate(shape.begin(), shape.end() - 1, size_t{1}, std::multiplies<size_t>());
        auto node = make_weight_node(source.data, source.qtype, {rows, shape.back()}, source.source_name);
        auto target = ov::op::v0::Constant::create(ov::element::i64, {shape.size()}, shape);
        return std::make_shared<ov::op::v1::Reshape>(node, target, false);
    }
    return make_weight_node(source.data, source.qtype, shape, source.source_name);
}

}  // namespace ov::frontend::gguf
