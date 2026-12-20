// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <assert.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include "openvino/core/any.hpp"
#include "openvino/core/descriptor_tensor.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/node_input.hpp"
#include "openvino/core/node_output.hpp"
#include "openvino/core/node_vector.hpp"
#include "openvino/core/partial_shape.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/random_uniform.hpp"
#include "openvino/pass/graph_rewrite.hpp"
#include "openvino/pass/pattern/op/op.hpp"
#include "openvino/pass/pattern/op/predicate.hpp"
#include "openvino/util/pp.hpp"
#include "transformations/rt_info/attributes.hpp"
#include "transformations/rt_info/decompression.hpp"
#include "transformations_visibility.hpp"

namespace ov {
namespace pass {
class ModelPass;
}  // namespace pass

namespace op {
namespace v0 {
class FakeQuantize;
}  // namespace v0
namespace util {

template <class T>
bool normalize_single_value(std::vector<T> vec, float& value, bool check_value_range = true) {
    for (const auto& val : vec) {
        if (val != *vec.begin())
            return false;
    }

    float ref_val = static_cast<float>(*vec.begin());

    if (check_value_range &&
        (ref_val < std::numeric_limits<float>::lowest() || ref_val > std::numeric_limits<float>::max())) {
        return false;
    }

    value = ref_val;
    return true;
}

template <class... T>
bool has_op_with_type(const std::shared_ptr<const ov::Model>& function) {
    static_assert(sizeof...(T) > 0, "has_op_with_type requires at least one operation type");
    for (const auto& op : function->get_ops()) {
        if (ov::is_type_any_of<T...>(op)) {
            return true;
        }
    }
    return false;
}

inline bool has_decompression_converts(const std::shared_ptr<const ov::Model>& function) {
    for (const auto& op : function->get_ops()) {
        if (ov::as_type_ptr<ov::op::v0::Convert>(op)) {
            if (ov::is_decompression(op))
                return true;
        }
    }
    return false;
}

/**
 * \brief Convert epsilon value from double to float type.
 *
 * If the value is too large, the epsilon is converted to std::numeric_limits<float>::min() or
 * std::numeric_limits<float>::min(), otherwise static cast to float is called.
 * The adjustment is made for positive values only, for negative it works as static cast.
 *
 * \param eps  Original value of the epsilon (double).
 *
 * \return Epsilon value as float.
 */
float cast_eps_to_float(double eps_d);

inline bool is_scalar_or_single_elem_constant(const std::shared_ptr<ov::op::v0::Constant>& constant) {
    return constant && shape_size(constant->get_shape()) == 1;
}

template <typename T>
bool get_constant_value(const std::shared_ptr<ov::Node>& node, T& value) {
    auto constant = ov::as_type_ptr<ov::op::v0::Constant>(node);
    if (!constant)
        return false;
    if (shape_size(constant->get_shape()) != 1)
        return false;
    value = constant->cast_vector<T>()[0];
    return true;
}

template <typename T>
bool has_constant_value(const std::shared_ptr<Node>& node,
                        const T value,
                        T epsilon = std::numeric_limits<T>::epsilon()) {
    if (!node) {
        return false;
    }

    auto constant = ov::as_type_ptr<ov::op::v0::Constant>(node);
    if (!constant) {
        return false;
    }

    if (!is_scalar_or_single_elem_constant(constant)) {
        return false;
    }

    if (constant->get_element_type() == element::f16 || constant->get_element_type() == element::f32 ||
        constant->get_element_type() == element::f64 || constant->get_element_type() == element::bf16) {
        const auto data = constant->cast_vector<T>();
        if (std::fabs(data[0] - value) > epsilon) {
            return false;
        }
    } else {
        const auto data = constant->cast_vector<T>();
        if (data[0] != value) {
            return false;
        }
    }

    return true;
}

template <typename T>
bool has_constant_value(const std::shared_ptr<Node>& node,
                        const std::vector<T> values,
                        T epsilon = std::numeric_limits<T>::epsilon()) {
    if (!node) {
        return false;
    }

    auto constant = ov::as_type_ptr<ov::op::v0::Constant>(node);
    if (!constant) {
        return false;
    }

    const auto const_values = constant->cast_vector<T>();

    if (constant->get_element_type() == element::f16 || constant->get_element_type() == element::f32 ||
        constant->get_element_type() == element::f64 || constant->get_element_type() == element::bf16) {
        return std::equal(const_values.cbegin(), const_values.cend(), values.cbegin(), [&](T lhs, T rhs) {
            return std::fabs(lhs - rhs) < epsilon;
        });
    }

    return const_values == values;
}

TRANSFORMATIONS_API bool get_single_value(const std::shared_ptr<ov::op::v0::Constant>& const_node,
                                          float& value,
                                          bool check_value_range = true);

TRANSFORMATIONS_API bool fq_ranges_are_equal(const std::shared_ptr<const ov::Node>& fq);

TRANSFORMATIONS_API std::shared_ptr<Node> normalize_constant(const std::shared_ptr<ov::op::v0::Constant>& constant,
                                                             const PartialShape& shape);

TRANSFORMATIONS_API std::shared_ptr<Node> broadcastTo(const Output<Node>& input, const Shape& shape);

TRANSFORMATIONS_API std::shared_ptr<Node> reshapeTo(const Output<Node>& input, const Shape& shape);

TRANSFORMATIONS_API bool constantIsEqualTo(const std::shared_ptr<ov::op::v0::Constant>& const_node,
                                           float value,
                                           float eps = 1e-5);

TRANSFORMATIONS_API bool has_f16_constants(const std::shared_ptr<const ov::Model>& function);

TRANSFORMATIONS_API bool is_large_language_model(
    const ov::Model& model,
    std::function<bool(std::shared_ptr<ov::Node>)> func = [](std::shared_ptr<ov::Node>) {
        return false;
    });

/**
 * \brief Check if 'other_shape' can be broadcasted to 'ref_shape'
 *
 * \param ref_shape  The target shape we use as reference we are trying to broadcast to.
 * \param other_shape  The shape we use to check if it can be broadcasted to 'ref_shape'.
 */
TRANSFORMATIONS_API bool check_for_broadcast(const PartialShape& ref_shape, const PartialShape& other_shape);

TRANSFORMATIONS_API std::shared_ptr<Node> activation(const std::string& activation_name, const Output<Node>& apply_to);

TRANSFORMATIONS_API bool is_seq_len_provided(const std::shared_ptr<Node>& X,
                                             const std::shared_ptr<Node>& seq_len_input);

TRANSFORMATIONS_API std::shared_ptr<Node> try_fold_unary_output(const std::shared_ptr<Node>& node);

TRANSFORMATIONS_API std::shared_ptr<Node> clone_try_fold(const std::shared_ptr<Node>& node, const OutputVector& inputs);

TRANSFORMATIONS_API bool shapes_equal_except_dynamic_expected_batch(const PartialShape& expected,
                                                                    const PartialShape& actual);

/**
 * \brief Traverses path starting from `node`, and calls "func" for each ov::Node.
 *
 * \param node  The node from which path is started.
 * \param visited  Set of nodes which were visited.
 * \param func  The function which is called for each visited node.
 * \param skip_node_predicate  predicte to skip nodes.
 */
TRANSFORMATIONS_API void visit_path(ov::Node* node,
                                    std::unordered_set<ov::Node*>& visited,
                                    std::function<void(ov::Node*)> func,
                                    std::function<bool(ov::Node*)> skip_node_predicate);

/**
 * \brief Traverses path forward (following consumers) starting from `node`, and calls "func" for each ov::Node.
 *
 * \param start_node  The node from which forward path is started.
 * \param visited  Set of nodes which were visited.
 * \param func  The function which is called for each visited node.
 * \param skip_node_predicate  predicate to skip nodes.
 */
TRANSFORMATIONS_API void visit_path_forward(ov::Node* start_node,
                                            std::unordered_set<ov::Node*>& visited,
                                            std::function<void(ov::Node*)> func,
                                            std::function<bool(ov::Node*)> skip_node_predicate);

/**
 * \brief Checks whether two FakeQuantize ops share identical quantization parameters: the same number
 * of levels, the same auto-broadcast spec, and equal input_low/input_high/output_low/output_high
 * constants.
 *
 * \param lhs  The first FakeQuantize.
 * \param rhs  The second FakeQuantize.
 * \return true if both ops are valid and have identical parameters.
 */
TRANSFORMATIONS_API bool have_same_fake_quantize_params(const std::shared_ptr<ov::op::v0::FakeQuantize>& lhs,
                                                        const std::shared_ptr<ov::op::v0::FakeQuantize>& rhs);

/**
 * \brief Collects the attributes reported by node->visit_attributes() into a map that supports equality comparison.
 *
 * \param node  The node whose attributes are collected.
 * \return The map from the attribute name to its value.
 * \throws ov::NotImplemented for the attributes that can not be compared, e.g. sub-models or raw buffers.
 */
TRANSFORMATIONS_API ov::AnyMap get_comparable_attributes(const std::shared_ptr<ov::Node>& node);

/**
 * \brief Checks that two constants have the same element type, shape and data.
 *
 * \return false if any of the constants is nullptr or if they differ.
 */
TRANSFORMATIONS_API bool constants_are_equal(const std::shared_ptr<ov::op::v0::Constant>& lhs,
                                             const std::shared_ptr<ov::op::v0::Constant>& rhs);

/**
 * \brief Traverses a shapeOf subgraph starting from the node and not including the ShapeOf nodes,
 * and calls "func" for each ov::Node.
 *
 * \param node  The node from which constant path is started.
 * \param visited  Set of nodes which were visited.
 * \param func  The function which is called for each visited node.
 */
TRANSFORMATIONS_API void visit_shape_path(ov::Node* node,
                                          std::unordered_set<ov::Node*>& visited,
                                          std::function<void(ov::Node*)> func);

/**
 * \brief Traverses a constant path starting from "node", and calls "func" for each ov::Node.
 * If the function was called for non-constant subgraph, exception is thrown.
 *
 * \param node  The node from which constant path is started.
 * \param visited  Set of nodes which were visited.
 * \param func  The function which is called for each visited node.
 */
TRANSFORMATIONS_API void visit_constant_path(ov::Node* node,
                                             std::unordered_set<ov::Node*>& visited,
                                             std::function<void(ov::Node*)> func);

template <typename T, typename... Args>
std::shared_ptr<Node> make_try_fold(Args&&... args) {
    auto unary_output_node = std::make_shared<T>(std::forward<Args>(args)...);
    return try_fold_unary_output(unary_output_node);
}

TRANSFORMATIONS_API std::vector<Input<Node>> get_node_target_inputs(const std::shared_ptr<Node>& node);

TRANSFORMATIONS_API std::shared_ptr<Node> node_to_get_shape_value_of_indices_from_shape_node(
    const std::shared_ptr<Node>& shape_node,
    const std::vector<size_t>& indices,
    const std::vector<std::shared_ptr<Node>>& copy_rt_info_from = {},
    const ov::element::Type& shape_path_precision = ov::element::i64);

TRANSFORMATIONS_API std::shared_ptr<Node> node_to_get_shape_value_of_indices_from_shape_source(
    const Output<Node>& shape_source,
    const std::vector<size_t>& indices,
    const std::vector<std::shared_ptr<Node>>& copy_rt_info_from = {},
    const ov::element::Type& shape_path_precision = ov::element::i64);

TRANSFORMATIONS_API bool is_dequantization_subgraph(const Output<Node>& node);

TRANSFORMATIONS_API bool can_eliminate_eltwise_node(const std::shared_ptr<Node>& eltwise,
                                                    const Output<Node>& constant,
                                                    const Output<Node>& non_constant_input);

TRANSFORMATIONS_API bool is_constant_and_all_values_equal_int(const Output<Node>& output, const int64_t& v);

/// Returns axes of unit dimensions of `out_shape` which are not present in `data_shape`,
/// i.e. axes of dimensions inserted by Unsqueeze-like shape change
TRANSFORMATIONS_API std::vector<int64_t> get_unsqueeze_axes(const PartialShape& data_shape,
                                                            const PartialShape& out_shape);

/// Returns axes of unit dimensions of `data_shape` which are not present in `out_shape`,
/// i.e. axes of dimensions removed by Squeeze-like shape change
TRANSFORMATIONS_API std::vector<int64_t> get_squeeze_axes(const PartialShape& data_shape,
                                                          const PartialShape& out_shape);

template <typename... AllowedTypes>
bool is_on_path(const ov::Output<ov::Node>& output) {
    auto status = true;

    auto root_node = output.get_node();
    if (!root_node || root_node->get_output_size() == 0) {
        return false;
    }
    std::deque<ov::Node*> nodes_to_calculate = {root_node};

    std::unordered_set<ov::Node*> visited;
    while (status && !nodes_to_calculate.empty()) {
        auto current_node = nodes_to_calculate.front();
        nodes_to_calculate.pop_front();
        if (visited.count(current_node)) {
            continue;
        }
        visited.insert(current_node);
        // RandomUniform output changes during runtime, so we should not consider it as a constant
        if (current_node->get_type_info() == ov::op::v8::RandomUniform::get_type_info_static()) {
            return false;
        }

        if (current_node->get_input_size() == 0 && !(ov::is_type_any_of<AllowedTypes...>(current_node))) {
            status = false;
        } else {
            // not a leaf - continue to search
            for (const auto& input_value : current_node->input_values()) {
                const auto& input_node = input_value.get_node();
                if (!visited.count(input_node)) {
                    nodes_to_calculate.push_front(input_node);
                }
            }
        }
    }
    return status;
}

TRANSFORMATIONS_API bool process_subgraph(ov::pass::ModelPass& model_pass, const std::shared_ptr<Node>& node);

/// \brief Checks whether any node output of the model, including the bodies of MultiSubGraphOp, has the given type
TRANSFORMATIONS_API bool has_element_type(const std::shared_ptr<const ov::Model>& model, const element::Type& type);

/// \brief Disconnect output from consumer's target inputs (internal utility for transformations)
/// \param output_to_disconnect The output that should be disconnected
/// \param consumer_output The output whose targets should be cleaned
///
/// Removes connections from output_to_disconnect that appear in consumer_output's target inputs.
/// This is useful after replace() to clean up incorrect cyclic connections.
/// Should be at most one such connection in normal cases.
TRANSFORMATIONS_API void disconnect_output_from_consumers(const Output<Node>& output_to_disconnect,
                                                          const Output<Node>& consumer_output);

TRANSFORMATIONS_API std::tuple<std::shared_ptr<ov::Node>,  // result
                               std::shared_ptr<ov::Node>,  // reshape_kv
                               std::shared_ptr<ov::Node>,  // unsqueeze_kv
                               std::shared_ptr<ov::Node>,  // computed_bcst
                               std::shared_ptr<ov::Node>,  // multiply_kv
                               std::shared_ptr<ov::Node>>  // computed_bcst3
match_multi_query_bcst(const std::shared_ptr<ov::Node>& kv);

template <typename T>
ov::pass::pattern::op::Predicate constant_predicate(std::function<bool(const std::vector<T>&)> predicate) {
    return ov::pass::pattern::op::Predicate([=](std::shared_ptr<Node> n) -> bool {
        if (auto constant = as_type_ptr<v0::Constant>(n)) {
            auto values = constant->cast_vector<T>();
            return predicate(values);
        }
        return false;
    });
}

TRANSFORMATIONS_API std::shared_ptr<ov::Node> NewGenStridedSlice(const std::shared_ptr<ov::Node>& data,
                                                                 const ov::pass::pattern::PatternOp& start,
                                                                 const ov::pass::pattern::PatternOp& stop,
                                                                 const ov::pass::pattern::PatternOp& step,
                                                                 size_t axis);

using symbol_variant = std::variant<float, int32_t, int64_t, std::string>;

TRANSFORMATIONS_API std::shared_ptr<ov::Node> NewGenSlice(const std::shared_ptr<ov::Node>& data,
                                                          symbol_variant start,
                                                          symbol_variant stop,
                                                          symbol_variant step,
                                                          size_t axis);

}  // namespace util
}  // namespace op
}  // namespace ov

#define INT_CONSTANT_WITH_PREDICATE(expression)                                                   \
    pattern::wrap_type<op::v0::Constant>(                                                         \
        ov::op::util::constant_predicate<int64_t>([](const std::vector<int64_t>& value) -> bool { \
            return expression;                                                                    \
        }))

#define FLOAT_CONSTANT_WITH_PREDICATE(expression)                                             \
    pattern::wrap_type<op::v0::Constant>(                                                     \
        ov::op::util::constant_predicate<float>([](const std::vector<float>& value) -> bool { \
            return expression;                                                                \
        }))
