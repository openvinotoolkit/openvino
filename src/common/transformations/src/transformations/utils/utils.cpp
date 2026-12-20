// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/utils/utils.hpp"

#include <assert.h>

#include <cstdlib>
#include <cstring>
#include <functional>
#include <istream>
#include <iterator>
#include <locale>
#include <memory>
#include <set>
#include <tuple>
#include <vector>

#include "openvino/core/attribute_adapter.hpp"
#include "openvino/core/attribute_visitor.hpp"
#include "openvino/core/dimension.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/type/bfloat16.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/abs.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/assign.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/paged_attention.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/read_value.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/sigmoid.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/strided_slice.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/tanh.hpp"
#include "openvino/op/tile.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/attr_types.hpp"
#include "openvino/op/util/gather_base.hpp"
#include "openvino/op/util/multi_subgraph_base.hpp"
#include "openvino/op/util/shape_of_base.hpp"
#include "openvino/pass/pass.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/label.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "openvino/util/common_util.hpp"

namespace {
class NodeComparingVisitor;
}

using ov::pass::pattern::any_input;
using ov::pass::pattern::wrap_type;

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v3 = ov::op::v3;
namespace v6 = ov::op::v6;
namespace v8 = ov::op::v8;
namespace op_util = ov::op::util;

namespace {
#define ACCESSOR(type)                                                                    \
    void on_adapter(const std::string& name, ov::ValueAccessor<type>& adapter) override { \
        m_attributes_map[name] = adapter.get();                                           \
    };
#define ACCESSOR_V(type) ACCESSOR(type) ACCESSOR(std::vector<type>)

// Attributes without equality operators throw ov::NotImplemented
class NodeComparingVisitor : public ov::AttributeVisitor {
public:
    ACCESSOR(bool)
    ACCESSOR_V(std::string)
    ACCESSOR_V(int8_t)
    ACCESSOR_V(int16_t)
    ACCESSOR_V(int32_t)
    ACCESSOR_V(int64_t)
    ACCESSOR_V(uint8_t)
    ACCESSOR_V(uint16_t)
    ACCESSOR_V(uint32_t)
    ACCESSOR_V(uint64_t)
    ACCESSOR_V(float)
    ACCESSOR_V(double)

    void on_adapter(const std::string& name, ov::ValueAccessor<void>& adapter) override {
        if (auto a = ov::as_type<ov::AttributeAdapter<std::vector<ov::element::Type>>>(&adapter)) {
            m_attributes_map.insert({name, a->get()});
        } else {
            OPENVINO_THROW_NOT_IMPLEMENTED("Can not compare void");
        }
    };
    void on_adapter(const std::string& name, ov::ValueAccessor<void*>& adapter) override {
        OPENVINO_THROW_NOT_IMPLEMENTED("Can not compare void*");
    };
    void on_adapter(const std::string& name, ov::ValueAccessor<std::shared_ptr<ov::Model>>& adapter) override {
        OPENVINO_THROW_NOT_IMPLEMENTED("Can not compare models");
    };

    ov::AnyMap visit_attributes(const std::shared_ptr<ov::Node>& node) {
        m_attributes_map.clear();
        node->visit_attributes(*this);
        return m_attributes_map;
    }

private:
    ov::AnyMap m_attributes_map;
};
#undef ACCESSOR_V
#undef ACCESSOR
}  // namespace

namespace ov {
namespace op {
namespace util {

ov::AnyMap get_comparable_attributes(const std::shared_ptr<ov::Node>& node) {
    return NodeComparingVisitor().visit_attributes(node);
}

bool constants_are_equal(const std::shared_ptr<v0::Constant>& lhs, const std::shared_ptr<v0::Constant>& rhs) {
    return lhs && rhs && lhs->get_element_type() == rhs->get_element_type() && lhs->get_shape() == rhs->get_shape() &&
           std::memcmp(lhs->get_data_ptr(), rhs->get_data_ptr(), lhs->get_byte_size()) == 0;
}

void visit_path(ov::Node* node,
                std::unordered_set<ov::Node*>& visited,
                std::function<void(ov::Node*)> func,
                std::function<bool(ov::Node*)> skip_node_predicate) {
    if (!node)
        return;
    visited.insert(node);
    std::deque<ov::Node*> nodes{node};
    while (!nodes.empty()) {
        auto curr_node = nodes.front();
        nodes.pop_front();
        if (skip_node_predicate(curr_node))
            continue;

        func(curr_node);
        for (auto& input_value : curr_node->input_values()) {
            // continue searching
            const auto& input_node = input_value.get_node();
            if (visited.count(input_node))
                continue;
            nodes.push_front(input_node);
            visited.insert(input_node);
        }
    }
}

void visit_path_forward(ov::Node* start_node,
                        std::unordered_set<ov::Node*>& visited,
                        std::function<void(ov::Node*)> func,
                        std::function<bool(ov::Node*)> skip_node_predicate) {
    if (!start_node)
        return;
    visited.insert(start_node);
    std::deque<ov::Node*> nodes{start_node};
    while (!nodes.empty()) {
        auto curr_node = nodes.front();
        nodes.pop_front();
        if (skip_node_predicate(curr_node))
            continue;

        func(curr_node);
        for (auto& user : curr_node->get_users()) {
            auto consumer = user.get();
            if (visited.count(consumer))
                continue;
            nodes.push_back(consumer);
            visited.insert(consumer);
        }
    }
}

bool have_same_fake_quantize_params(const std::shared_ptr<v0::FakeQuantize>& lhs,
                                    const std::shared_ptr<v0::FakeQuantize>& rhs) {
    if (!lhs || !rhs || lhs->get_levels() != rhs->get_levels() ||
        lhs->get_auto_broadcast() != rhs->get_auto_broadcast()) {
        return false;
    }

    for (size_t index = 1; index < lhs->get_input_size(); ++index) {
        // compare_constants matches flattened values only, so the shapes are compared separately to
        // avoid treating constants that broadcast differently (e.g. {1, 3, 1, 1} vs {3, 1}) as equal.
        if (lhs->get_input_partial_shape(index) != rhs->get_input_partial_shape(index) ||
            !ov::compare_constants(lhs->input_value(index).get_node_shared_ptr(),
                                   rhs->input_value(index).get_node_shared_ptr())) {
            return false;
        }
    }

    return true;
}

bool get_single_value(const std::shared_ptr<op::v0::Constant>& const_node, float& value, bool check_value_range) {
    switch (const_node->get_element_type()) {
    case element::Type_t::f16:
        return util::normalize_single_value(const_node->get_vector<float16>(), value, check_value_range);
    case element::Type_t::f32:
        return util::normalize_single_value(const_node->get_vector<float>(), value, check_value_range);
    case element::Type_t::bf16:
        return util::normalize_single_value(const_node->get_vector<bfloat16>(), value, check_value_range);
    case element::Type_t::f64:
        return util::normalize_single_value(const_node->get_vector<double>(), value, check_value_range);
    case element::Type_t::i4:
        return util::normalize_single_value(const_node->cast_vector<int8_t>(), value, check_value_range);
    case element::Type_t::i8:
        return util::normalize_single_value(const_node->get_vector<int8_t>(), value, check_value_range);
    case element::Type_t::i16:
        return util::normalize_single_value(const_node->get_vector<int16_t>(), value, check_value_range);
    case element::Type_t::i32:
        return util::normalize_single_value(const_node->get_vector<int32_t>(), value, check_value_range);
    case element::Type_t::i64:
        return util::normalize_single_value(const_node->get_vector<int64_t>(), value, check_value_range);
    case element::Type_t::u4:
        return util::normalize_single_value(const_node->cast_vector<int8_t>(), value, check_value_range);
    case element::Type_t::u8:
        return util::normalize_single_value(const_node->get_vector<uint8_t>(), value, check_value_range);
    case element::Type_t::u16:
        return util::normalize_single_value(const_node->get_vector<uint16_t>(), value, check_value_range);
    case element::Type_t::u32:
        return util::normalize_single_value(const_node->get_vector<uint32_t>(), value, check_value_range);
    case element::Type_t::u64:
        return util::normalize_single_value(const_node->get_vector<uint64_t>(), value, check_value_range);
    default:
        OPENVINO_THROW("Unsupported precision for const operation: ", const_node->get_friendly_name());
    }
}

bool fq_ranges_are_equal(const std::shared_ptr<const ov::Node>& fq) {
    if (!ov::is_type<op::v0::FakeQuantize>(fq))
        return false;

    auto equal_with_threshold = [](const ov::Output<ov::Node>& val1, const ov::Output<ov::Node>& val2) {
        auto diff = std::make_shared<op::v1::Subtract>(val1, val2);
        auto abs_diff = std::make_shared<op::v0::Abs>(diff);
        auto eps = op::v0::Constant::create(val1.get_element_type(), {}, {1e-6f});
        auto is_less = ov::util::get_constant_from_source(std::make_shared<op::v1::Less>(abs_diff, eps));
        if (!is_less)
            return false;
        const auto v = is_less->get_vector<bool>();
        return std::all_of(v.begin(), v.end(), [](bool b) {
            return b;
        });
    };

    return equal_with_threshold(fq->input_value(1), fq->input_value(3)) &&
           equal_with_threshold(fq->input_value(2), fq->input_value(4));
}

std::shared_ptr<Node> normalize_constant(const std::shared_ptr<op::v0::Constant>& constant, const PartialShape& shape) {
    auto const_shape = constant->get_shape();
    if (static_cast<int64_t>(const_shape.size()) == shape.rank().get_length()) {
        return constant;
    }
    int64_t cnt = shape.rank().get_length() - const_shape.size();
    for (int i = 0; i < cnt; ++i) {
        const_shape.insert(const_shape.begin(), 1);
    }

    return reshapeTo(constant, const_shape);
}

std::shared_ptr<Node> broadcastTo(const Output<Node>& input, const ov::Shape& shape) {
    return std::make_shared<op::v1::Broadcast>(input,
                                               op::v0::Constant::create(ov::element::i64, Shape{shape.size()}, shape));
}

std::shared_ptr<ov::Node> reshapeTo(const Output<Node>& input, const Shape& shape) {
    return std::make_shared<op::v1::Reshape>(input,
                                             op::v0::Constant::create(element::i64, Shape{shape.size()}, shape),
                                             true);
}

bool constantIsEqualTo(const std::shared_ptr<op::v0::Constant>& const_node, float value, float eps) {
    float res(0);
    if (!get_single_value(const_node, res)) {
        return false;
    }

    return std::abs(res - value) < eps;
}

bool has_f16_constants(const std::shared_ptr<const ov::Model>& function) {
    for (auto& layer : function->get_ops()) {
        if (ov::as_type_ptr<op::v0::Constant>(layer) && layer->output(0).get_element_type() == ov::element::f16) {
            return true;
        }
    }
    return false;
}

bool is_large_language_model(const ov::Model& model, std::function<bool(std::shared_ptr<ov::Node>)> func) {
    const auto past = wrap_type<v6::ReadValue>();
    const auto convert_past = ov::pass::pattern::optional<v0::Convert>(past);
    const auto beam_idx = wrap_type<v0::Parameter>();
    const auto gather_past = wrap_type<v8::Gather>({convert_past, beam_idx, wrap_type<v0::Constant>()});
    const auto gather_convert = ov::pass::pattern::optional<v0::Convert>(gather_past);
    const auto concat_past_input =
        std::make_shared<ov::pass::pattern::op::Or>(OutputVector{convert_past, gather_convert});
    const auto concat = wrap_type<v0::Concat>({concat_past_input, any_input()});
    const auto convert_present = ov::pass::pattern::optional<v0::Convert>(concat);
    const auto present = wrap_type<v6::Assign>({convert_present});
    const auto kvcache_matcher = std::make_shared<ov::pass::pattern::Matcher>(present, "KVCacheMatcher");

    for (const auto& op : model.get_ops()) {
        if (func(op))
            return true;

        if (kvcache_matcher->match(op->output(0)) || ov::is_type<ov::op::PagedAttentionExtension>(op))
            return true;
    }
    return false;
}

bool check_for_broadcast(const ov::PartialShape& ref_shape, const ov::PartialShape& other_shape) {
    if (ref_shape.rank().is_dynamic() || other_shape.rank().is_dynamic()) {
        return false;
    }

    // Check that other_shape's rank is not bigger
    // than ref_shape's rank and the other way
    // broadcasting is needed.
    if (other_shape.size() > ref_shape.size()) {
        return false;
    }
    auto ref_it = ref_shape.rbegin();
    auto other_it = other_shape.rbegin();

    // Align shapes to the right and run iterator from
    // the right of a smaller shape.
    // Check if other_shape's dimension is equal to the
    // corresponding dimension of ref_shape or if
    // other_shape's dimension is equal to 1.
    // (standard broadcasting rules)
    while (other_it != other_shape.rend()) {
        if (other_it->is_dynamic() || ref_it->is_dynamic()) {
            return false;
        }

        if (*other_it != *ref_it && *other_it != 1) {
            return false;
        }
        ++other_it;
        ++ref_it;
    }
    return true;
}

std::shared_ptr<ov::Node> activation(const std::string& activation_name, const ov::Output<ov::Node>& apply_to) {
    if (activation_name == "relu") {
        return std::make_shared<v0::Relu>(apply_to);
    } else if (activation_name == "sigmoid") {
        return std::make_shared<v0::Sigmoid>(apply_to);
    } else if (activation_name == "tanh") {
        return std::make_shared<v0::Tanh>(apply_to);
    } else {
        OPENVINO_THROW("Unsupported activation function");
    }
}

// Checks if a node is a Gather that extracts dimension 1 from a ShapeOf output.
// Pattern: ShapeOf -> Gather(indices=[1], axis=[0])
// Returns the ShapeOf node if the pattern matches, nullptr otherwise.
static std::shared_ptr<op_util::ShapeOfBase> get_shape_of_from_gather(const std::shared_ptr<Node>& node) {
    auto gather = ov::as_type_ptr<op_util::GatherBase>(node);
    if (!gather)
        return nullptr;

    if (!has_constant_value(gather->input_value(1).get_node_shared_ptr(), static_cast<int64_t>(1)) ||
        !has_constant_value(gather->input_value(2).get_node_shared_ptr(), static_cast<int64_t>(0)))
        return nullptr;

    return ov::as_type_ptr<op_util::ShapeOfBase>(gather->input_value(0).get_node_shared_ptr());
}

// Checks if a node is a StridedSlice that extracts dimension 1 from a ShapeOf output.
// Pattern: ShapeOf -> StridedSlice(begin=[1], end=[2], stride=[1])
// Validates all masks to ensure begin/end values are used literally.
// Returns the ShapeOf node if the pattern matches, nullptr otherwise.
static std::shared_ptr<op_util::ShapeOfBase> get_shape_of_from_strided_slice(const std::shared_ptr<Node>& node) {
    auto ss = ov::as_type_ptr<v1::StridedSlice>(node);
    if (!ss)
        return nullptr;

    // Validate masks first: begin and end values must be used literally (mask bit = 0)
    const auto& begin_mask = ss->get_begin_mask();
    const auto& end_mask = ss->get_end_mask();
    if (!begin_mask.empty() && (begin_mask.size() != 1 || begin_mask[0] != 0))
        return nullptr;
    if (!end_mask.empty() && (end_mask.size() != 1 || end_mask[0] != 0))
        return nullptr;

    // new_axis_mask and ellipsis_mask must be all zeros or empty
    auto is_all_zeros = [](const std::vector<int64_t>& v) {
        return std::all_of(v.begin(), v.end(), [](int64_t x) {
            return x == 0;
        });
    };
    if (!is_all_zeros(ss->get_new_axis_mask()) || !is_all_zeros(ss->get_ellipsis_mask()))
        return nullptr;

    // shrink_axis_mask is acceptable in any state (scalar or 1-element output are both valid)

    // Validate begin=1, end=2 (extracts dimension 1 = seq_len)
    if (!has_constant_value(ss->input_value(1).get_node_shared_ptr(), static_cast<int64_t>(1)) ||
        !has_constant_value(ss->input_value(2).get_node_shared_ptr(), static_cast<int64_t>(2)))
        return nullptr;

    // Validate strides if present (StridedSlice may have 3 or 4 inputs)
    if (ss->get_input_size() > 3 &&
        !has_constant_value(ss->input_value(3).get_node_shared_ptr(), static_cast<int64_t>(1)))
        return nullptr;

    return ov::as_type_ptr<op_util::ShapeOfBase>(ss->input_value(0).get_node_shared_ptr());
}

bool is_seq_len_provided(const std::shared_ptr<Node>& X, const std::shared_ptr<Node>& seq_len_input) {
    auto max_seq_dim = X->get_output_partial_shape(0)[1];
    if (max_seq_dim.is_dynamic()) {
        // If values in seq_len input are equal to max_seq_len dim in X input
        // then we don't need to insert Select operations.
        // Supported seq_len_input patterns:
        // X -> ShapeOf -> Gather(index=1, axis=0)           -> Optional(Broadcast/Tile)
        // X -> ShapeOf -> StridedSlice(begin=1, end=2, s=1) -> Optional(Broadcast/Tile)
        std::shared_ptr<Node> input = seq_len_input;
        if (ov::as_type_ptr<v3::Broadcast>(input) || ov::as_type_ptr<v0::Tile>(input)) {
            input = seq_len_input->input_value(0).get_node_shared_ptr();
        }

        std::shared_ptr<op_util::ShapeOfBase> shape_of;
        if (ov::as_type_ptr<op_util::GatherBase>(input)) {
            shape_of = get_shape_of_from_gather(input);
        } else if (ov::as_type_ptr<v1::StridedSlice>(input)) {
            shape_of = get_shape_of_from_strided_slice(input);
        }
        if (!shape_of) {
            return true;
        }

        // Exact match: ShapeOf reads directly from X
        if (shape_of->input_value(0).get_node_shared_ptr() == X) {
            return false;
        }

        // Relaxed match: ShapeOf reads from a different node whose dimension 1
        // matches X's dimension 1. This covers cases where the graph was transformed
        // and ShapeOf now points to a node that represents the same tensor as X.
        auto other_pshape = shape_of->input_value(0).get_partial_shape();
        if (other_pshape.rank().is_static() && other_pshape.rank().get_length() > 1 && other_pshape[1] == max_seq_dim) {
            return false;
        }

        return true;
    }

    auto max_seq_len_val = max_seq_dim.get_length();
    if (const auto& seq_len_const = ov::as_type_ptr<op::v0::Constant>(seq_len_input)) {
        const auto& seq_len_values = seq_len_const->cast_vector<int64_t>();
        return std::any_of(seq_len_values.begin(), seq_len_values.end(), [max_seq_len_val](const int64_t val) {
            return val != max_seq_len_val;
        });
    }
    return true;
}

std::shared_ptr<Node> try_fold_unary_output(const std::shared_ptr<Node>& node) {
    const auto& num_outputs = node->get_output_size();
    OPENVINO_ASSERT(num_outputs == 1, "Unary has unexpected number of outputs:" + std::to_string(num_outputs));
    OutputVector output(num_outputs);
    return node->constant_fold(output, node->input_values()) ? output[0].get_node_shared_ptr() : node;
}

std::shared_ptr<Node> clone_try_fold(const std::shared_ptr<Node>& node, const OutputVector& inputs) {
    auto unary_output_node = node->clone_with_new_inputs(inputs);
    return try_fold_unary_output(unary_output_node);
}

std::vector<Input<Node>> get_node_target_inputs(const std::shared_ptr<Node>& node) {
    std::vector<Input<Node>> result;
    for (auto output : node->outputs()) {
        for (auto input : output.get_target_inputs()) {
            result.push_back(input);
        }
    }
    return result;
}

std::shared_ptr<ov::Node> node_to_get_shape_value_of_indices_from_shape_node(
    const std::shared_ptr<ov::Node>& shape_node,
    const std::vector<size_t>& indices,
    const std::vector<std::shared_ptr<ov::Node>>& copy_rt_info_from,
    const ov::element::Type& shape_path_precision) {
    const auto& indices_op = v0::Constant::create(shape_path_precision, {indices.size()}, indices);
    const auto& axis_op = v0::Constant::create(shape_path_precision, {}, {0});
    auto op = make_try_fold<v7::Gather>(shape_node, indices_op, axis_op);
    if (!copy_rt_info_from.empty())
        ov::copy_runtime_info(copy_rt_info_from, {op, indices_op, axis_op});
    return op;
}

std::shared_ptr<ov::Node> node_to_get_shape_value_of_indices_from_shape_source(
    const ov::Output<ov::Node>& shape_source,
    const std::vector<size_t>& indices,
    const std::vector<std::shared_ptr<ov::Node>>& copy_rt_info_from,
    const ov::element::Type& shape_path_precision) {
    const auto& shape_node = make_try_fold<v3::ShapeOf>(shape_source, shape_path_precision);
    if (!copy_rt_info_from.empty())
        ov::copy_runtime_info(copy_rt_info_from, shape_node);
    return node_to_get_shape_value_of_indices_from_shape_node(shape_node,
                                                              indices,
                                                              copy_rt_info_from,
                                                              shape_path_precision);
}

bool shapes_equal_except_dynamic_expected_batch(const ov::PartialShape& expected, const ov::PartialShape& actual) {
    if (expected[0].is_static()) {
        return actual == expected;
    } else {
        auto actual_with_dynamic_batch = actual;
        actual_with_dynamic_batch[0] = expected[0];
        return actual_with_dynamic_batch == expected;
    }
}

void visit_shape_path(Node* node, std::unordered_set<ov::Node*>& visited, std::function<void(ov::Node*)> func) {
    auto is_shapeof = [](ov::Node* node) {
        return ov::is_type<v0::ShapeOf>(node) || ov::is_type<v3::ShapeOf>(node);
    };
    visit_path(node, visited, func, is_shapeof);
}

void visit_constant_path(ov::Node* node, std::unordered_set<ov::Node*>& visited, std::function<void(ov::Node*)> func) {
    auto check_parameter = [](ov::Node* node) {
        OPENVINO_ASSERT(!ov::is_type<v0::Parameter>(node), "visit_constant_path is called for non-constant path.");
        return false;
    };
    visit_path(node, visited, func, check_parameter);
}

bool is_dequantization_subgraph(const Output<Node>& node) {
    if (!is_type<v1::Multiply>(node.get_node())) {
        return false;
    }

    auto mul_inputs = node.get_node()->input_values();
    Node* sub = nullptr;
    Node* convert = nullptr;

    if (is_type<v1::Subtract>(mul_inputs[0].get_node())) {
        sub = mul_inputs[0].get_node();
    } else if (is_type<v0::Convert>(mul_inputs[0].get_node())) {
        convert = mul_inputs[0].get_node();
    } else {
        return false;
    }

    if (sub) {
        auto sub_inputs = sub->input_values();
        if (is_type<v0::Convert>(sub_inputs[0].get_node())) {
            convert = sub_inputs[0].get_node();
        }
    }

    if (!convert) {
        return false;
    }

    auto input_type = convert->get_input_element_type(0);
    auto output_type = convert->get_output_element_type(0);
    return input_type.is_integral() && output_type.is_real();
}

bool can_eliminate_eltwise_node(const std::shared_ptr<Node>& eltwise,
                                const Output<Node>& constant,
                                const Output<Node>& non_constant_input) {
    if (!is_type<v1::Add>(eltwise) && !is_type<v1::Subtract>(eltwise) && !is_type<v1::Multiply>(eltwise) &&
        !is_type<v1::Divide>(eltwise)) {
        return false;
    }

    if (is_dequantization_subgraph(eltwise)) {
        return false;
    }

    // check if constant has a single value with either 0 (for Add, Subtract) or 1 (for Multiply, Divide)
    auto constant_ptr = ov::as_type_ptr<v0::Constant>(constant.get_node_shared_ptr());
    if (!constant_ptr) {
        return false;
    }
    if (!constant_ptr->get_all_data_elements_bitwise_identical()) {
        return false;
    }
    float actual_const = 0;
    const void* data_ptr = constant_ptr->get_data_ptr();
    switch (constant_ptr->get_element_type()) {
    case element::f32:
        actual_const = reinterpret_cast<const float*>(data_ptr)[0];
        break;
    case element::f16:
        actual_const = reinterpret_cast<const ov::float16*>(data_ptr)[0];
        break;
    case element::bf16:
        actual_const = reinterpret_cast<const ov::bfloat16*>(data_ptr)[0];
        break;
    case element::i32:
        actual_const = static_cast<float>(reinterpret_cast<const int32_t*>(data_ptr)[0]);
        break;
    case element::u32:
        actual_const = static_cast<float>(reinterpret_cast<const uint32_t*>(data_ptr)[0]);
        break;
    case element::i64:
        actual_const = static_cast<float>(reinterpret_cast<const int64_t*>(data_ptr)[0]);
        break;
    case element::u64:
        actual_const = static_cast<float>(reinterpret_cast<const uint64_t*>(data_ptr)[0]);
        break;
    case element::i8:
        actual_const = static_cast<float>(reinterpret_cast<const int8_t*>(data_ptr)[0]);
        break;
    case element::u8:
        actual_const = static_cast<float>(reinterpret_cast<const uint8_t*>(data_ptr)[0]);
        break;
    case element::i16:
        actual_const = static_cast<float>(reinterpret_cast<const int16_t*>(data_ptr)[0]);
        break;
    case element::u16:
        actual_const = static_cast<float>(reinterpret_cast<const uint16_t*>(data_ptr)[0]);
        break;
    case element::f64:
        actual_const = static_cast<float>(reinterpret_cast<const double*>(data_ptr)[0]);
        break;
    default:
        return false;
    }
    float expected_const = 0;
    if (is_type<v1::Multiply>(eltwise) || is_type<v1::Divide>(eltwise)) {
        expected_const = 1;
    }
    if (actual_const != expected_const) {
        return false;
    }

    // fuse uncoditionally if constant is a scalar
    const auto& constant_shape = constant.get_shape();
    if (ov::is_scalar(constant_shape)) {
        return true;
    }

    const auto& input_shape = non_constant_input.get_partial_shape();
    if (input_shape.rank().is_dynamic()) {
        return false;
    }

    // cannot fuse if constant extends input's rank
    auto input_rank = static_cast<size_t>(input_shape.rank().get_length());
    auto constant_rank = constant_shape.size();
    if (input_rank < constant_rank) {
        return false;
    }

    // cannot fuse if constant makes input to be broadcasted, e.g.
    // Multiply(input{2, 1, 5}, constant{1, 5, 1}) -> {2, 5, 5}
    for (size_t i = 0; i < constant_rank; i++) {
        auto constant_dim = constant_shape[constant_rank - i - 1];
        if (constant_dim != 1 && input_shape[input_rank - i - 1] != constant_dim) {
            return false;
        }
    }
    return true;
}

float cast_eps_to_float(double eps_d) {
    auto eps_f = static_cast<float>(eps_d);
    if (eps_d > 0.) {  // zero is fine; negative values have no sense
        if (std::nextafter(eps_d, 0) < static_cast<double>(std::numeric_limits<float>::min()))
            eps_f = std::numeric_limits<float>::min();
        else if (std::nextafter(eps_d, std::numeric_limits<double>::max()) >
                 static_cast<double>(std::numeric_limits<float>::max()))
            eps_f = std::numeric_limits<float>::max();
    }
    return eps_f;
}

bool is_constant_and_all_values_equal_int(const Output<Node>& output, const int64_t& v) {
    if (const auto& constant = ov::util::get_constant_from_source(output)) {
        const auto& values = constant->cast_vector<int64_t>();
        return std::all_of(values.begin(), values.end(), [&](const int64_t& i) {
            return i == v;
        });
    }
    return false;
}

std::vector<int64_t> get_unsqueeze_axes(const PartialShape& data_shape, const PartialShape& out_shape) {
    std::vector<int64_t> axes;
    int64_t i = 0;
    for (auto o = 0; o < out_shape.rank().get_length(); o++) {
        if (i < data_shape.rank().get_length() && data_shape[i].same_scheme(out_shape[o])) {
            i += 1;
            continue;
        }
        if (out_shape[o].is_static() && out_shape[o] == 1) {
            axes.push_back(o);
        }
    }
    return axes;
}

std::vector<int64_t> get_squeeze_axes(const PartialShape& data_shape, const PartialShape& out_shape) {
    std::vector<int64_t> axes;
    int64_t out_i = 0;
    for (auto i = 0; i < data_shape.rank().get_length(); i++) {
        if (out_i < out_shape.rank().get_length() && data_shape[i].same_scheme(out_shape[out_i])) {
            out_i += 1;
            continue;
        }
        if (data_shape[i].is_static() && data_shape[i] == 1) {
            axes.push_back(i);
        }
    }
    return axes;
}

bool process_subgraph(ov::pass::ModelPass& model_pass, const std::shared_ptr<Node>& node) {
    bool changed = false;

    if (const auto& multi_subgraph_op = ov::as_type_ptr<op::util::MultiSubGraphOp>(node)) {
        for (const auto& sub_graph : multi_subgraph_op->get_functions()) {
            if (sub_graph) {
                changed = model_pass.run_on_model(sub_graph) || changed;
            }
        }
    }

    return changed;
}

bool has_element_type(const std::shared_ptr<const ov::Model>& model, const element::Type& type) {
    for (const auto& node : model->get_ops()) {
        for (size_t i = 0; i < node->get_output_size(); ++i) {
            if (node->get_output_element_type(i) == type) {
                return true;
            }
        }
        if (const auto& multi_subgraph_op = ov::as_type_ptr<const op::util::MultiSubGraphOp>(node)) {
            for (const auto& sub_graph : multi_subgraph_op->get_functions()) {
                if (sub_graph && has_element_type(sub_graph, type)) {
                    return true;
                }
            }
        }
    }
    return false;
}

static std::string ParseSymbolVariant(std::vector<symbol_variant> values) {
    std::vector<std::string> symbol_strings;
    symbol_strings.reserve(values.size());
    for (auto& value : values) {
        if (std::holds_alternative<float>(value)) {
            symbol_strings.push_back(std::to_string(std::get<float>(value)));
        } else if (std::holds_alternative<int>(value)) {
            symbol_strings.push_back(std::to_string(std::get<int>(value)));
        } else if (std::holds_alternative<int32_t>(value)) {
            symbol_strings.push_back(std::to_string(std::get<int32_t>(value)));
        } else if (std::holds_alternative<int64_t>(value)) {
            symbol_strings.push_back(std::to_string(std::get<int64_t>(value)));
        } else {
            symbol_strings.push_back(std::get<std::string>(value));
        }
    }

    return ov::util::join(symbol_strings);
}

std::shared_ptr<ov::Node> NewGenStridedSlice(const std::shared_ptr<ov::Node>& data,
                                             const ov::pass::pattern::PatternOp& start,
                                             const ov::pass::pattern::PatternOp& stop,
                                             const ov::pass::pattern::PatternOp& step,
                                             size_t axis) {
    std::vector<int64_t> begin_mask(axis + 1, 1);
    std::vector<int64_t> end_mask(axis + 1, 1);
    std::vector<int64_t> new_axis_mask;
    std::vector<int64_t> shrink_axis_mask;
    std::vector<int64_t> ellipsis_mask;

    begin_mask[axis] = 0;
    end_mask[axis] = 0;

    return wrap_type<v1::StridedSlice>({data, start, stop, step},
                                       {{"begin_mask", begin_mask},
                                        {"end_mask", end_mask},
                                        {"new_axis_mask", new_axis_mask},
                                        {"shrink_axis_mask", shrink_axis_mask},
                                        {"ellipsis_mask", ellipsis_mask}});
}

std::shared_ptr<ov::Node> NewGenSlice(const std::shared_ptr<ov::Node>& data,
                                      symbol_variant start,
                                      symbol_variant stop,
                                      symbol_variant step,
                                      size_t axis) {
    using namespace ov::pass;
    auto slice_start = ParseSymbolVariant({start});
    auto slice_stop = ParseSymbolVariant({stop});
    auto slice_step = ParseSymbolVariant({step});
    auto slice_axis = ParseSymbolVariant({static_cast<int64_t>(axis)});

    auto opt1 = wrap_type<v8::Slice>({data, slice_start, slice_stop, slice_step, slice_axis});

    std::vector<symbol_variant> vbegin(axis + 1, 0);
    std::vector<symbol_variant> vend(axis + 1, 0);
    std::vector<symbol_variant> vstride(axis + 1, 1);

    vbegin[axis] = start;
    vend[axis] = stop;
    vstride[axis] = step;

    auto begin = ParseSymbolVariant(vbegin);
    auto end = ParseSymbolVariant(vend);
    auto stride = ParseSymbolVariant(vstride);

    std::vector<int64_t> begin_mask(axis + 1, 1);
    std::vector<int64_t> end_mask(axis + 1, 1);
    std::vector<int64_t> new_axis_mask;
    std::vector<int64_t> shrink_axis_mask;
    std::vector<int64_t> ellipsis_mask;

    begin_mask[axis] = 0;
    end_mask[axis] = 0;

    auto opt2 = wrap_type<v1::StridedSlice>({data, begin, end, stride},
                                            {{"begin_mask", begin_mask},
                                             {"end_mask", end_mask},
                                             {"new_axis_mask", new_axis_mask},
                                             {"shrink_axis_mask", shrink_axis_mask},
                                             {"ellipsis_mask", ellipsis_mask}});

    return opt1 | opt2;
}

std::tuple<std::shared_ptr<ov::Node>,
           std::shared_ptr<ov::Node>,
           std::shared_ptr<ov::Node>,
           std::shared_ptr<ov::Node>,
           std::shared_ptr<ov::Node>,
           std::shared_ptr<ov::Node>>
match_multi_query_bcst(const std::shared_ptr<ov::Node>& kv) {
    using namespace ov::pass;
    auto reshape_kv = wrap_type<v1::Reshape>({kv, any_input()});
    auto unsqueeze_kv = wrap_type<v0::Unsqueeze>({kv, any_input()});

    auto check_one = [](const Output<Node>& output) -> bool {
        auto node = ov::as_type_ptr<v0::Constant>(output.get_node_shared_ptr());
        if (!node) {
            return false;
        }
        const auto& bcst_arg = node->cast_vector<float>();
        return std::all_of(bcst_arg.begin(), bcst_arg.end(), [](float i) {
            return i == 1.0F;
        });
    };
    auto constant_bcst = wrap_type<v0::Constant>(check_one);

    auto computed_bcst = wrap_type<v1::Broadcast>({constant_bcst, any_input(), any_input()}, {{"mode", "numpy"}});

    auto multiply_kv = wrap_type<v1::Multiply>({reshape_kv | unsqueeze_kv, constant_bcst | computed_bcst});
    auto computed_bcst3 = wrap_type<v3::Broadcast>({unsqueeze_kv, any_input()}, {{"mode", "bidirectional"}});

    auto result = wrap_type<v1::Reshape>({multiply_kv | computed_bcst3, any_input()});
    return std::make_tuple(result, reshape_kv, unsqueeze_kv, computed_bcst, multiply_kv, computed_bcst3);
}

void disconnect_output_from_consumers(const Output<Node>& output_to_disconnect, const Output<Node>& consumer_output) {
    // Remove connections from output_to_disconnect that appear in consumer_output's targets
    // This handles cases where after replace() there are incorrect cyclic connections

    auto consumer_targets = consumer_output.get_target_inputs();
    auto node_to_disconnect = output_to_disconnect.get_node_shared_ptr();

    std::vector<Input<Node>> to_remove;
    for (auto& input : consumer_targets) {
        if (input.get_node() == node_to_disconnect.get()) {
            to_remove.push_back(input);
        }
    }

    // In normal cases there should be at most one such connection
    // This is internal programming error, so check only in debug mode
    OPENVINO_DEBUG_ASSERT(to_remove.size() <= 1,
                          "Internal error: found multiple cyclic connections (",
                          to_remove.size(),
                          ") when disconnecting outputs");

    for (auto& input : to_remove) {
        consumer_output.remove_target_input(input);
    }
}

}  // namespace util
}  // namespace op
}  // namespace ov
