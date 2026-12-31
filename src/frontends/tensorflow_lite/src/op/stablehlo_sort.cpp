// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "op_translation_utils.hpp"
#include "openvino/frontend/tensorflow_lite/node_context.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/cum_sum.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/gather_elements.hpp"
#include "openvino/op/is_nan.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/logical_and.hpp"
#include "openvino/op/logical_not.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scatter_elements_update.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/topk.hpp"
#include "utils.hpp"

using namespace ov::op;

namespace ov::frontend::tensorflow_lite::op {

namespace {

struct SortKey {
    size_t operand;
    bool descending;
    bool total_order;
    bool zero_canonicalized;
};

class SortLowering {
public:
    SortLowering(const Output<Node>& reference, int64_t axis) : m_axis(axis) {
        const auto& shape = reference.get_partial_shape();
        const auto rank = static_cast<size_t>(shape.rank().get_length());
        const auto axis_index = static_cast<size_t>(axis);
        m_axis_const = i32_const(axis);
        if (shape[axis_index].is_static()) {
            const auto length = shape[axis_index].get_length();
            FRONT_END_OP_CONVERSION_CHECK(length <= std::numeric_limits<int32_t>::max(),
                                          "STABLEHLO_SORT: a sort dimension larger than 2^31-1 is not supported");
            m_length = i32_const(length);
        } else {
            const auto shape_of = std::make_shared<v3::ShapeOf>(reference, element::i32);
            m_length = std::make_shared<v8::Gather>(shape_of, m_axis_const, i32_const(0));
        }
        std::vector<int64_t> column(rank, 1);
        column[axis_index] = -1;
        m_column_shape = v0::Constant::create(element::i64, Shape{rank}, column);
    }

    // Positions 0..n-1 along the sort axis with size 1 in the other dimensions (i32); consumers broadcast it.
    Output<Node> iota() {
        if (!m_iota.get_node()) {
            const auto range = std::make_shared<v4::Range>(i32_const(0), m_length, i32_const(1), element::i32);
            m_iota = std::make_shared<v1::Reshape>(range, m_column_shape, false);
        }
        return m_iota;
    }

    Output<Node> gather(const Output<Node>& data, const Output<Node>& indices) const {
        return std::make_shared<v6::GatherElements>(data, indices, m_axis);
    }

    // Sorts `key` along the axis and returns the permutation (i32 indices into `key`). `values` receives the
    // sorted key when it equals the TopK values output (no key conversion), otherwise it is left empty.
    Output<Node> sort(const Output<Node>& key, const SortKey& spec, bool stable, Output<Node>& values) {
        auto x = key;
        const auto type = key.get_element_type();
        // TopK-compatible types; the conversions preserve the order.
        if (type == element::boolean || type == element::i8 || type == element::u8 || type == element::i16 ||
            type == element::u16) {
            x = std::make_shared<v0::Convert>(key, element::i32);
        }
        const bool total_order = spec.total_order && x.get_element_type().is_real();
        auto topk_input = x;
        if (total_order) {
            // TopK must not see NaN. NaN is replaced by 1 (any value other than 0 keeps the zeros contiguous)
            // and moved to its totalOrder position by the partition below.
            topk_input = std::make_shared<v1::Select>(std::make_shared<v10::IsNaN>(x),
                                                      v0::Constant::create(x.get_element_type(), Shape{}, {1}),
                                                      x);
        }
        const auto topk = std::make_shared<v11::TopK>(topk_input,
                                                      m_length,
                                                      m_axis,
                                                      spec.descending ? TopKMode::MAX : TopKMode::MIN,
                                                      TopKSortType::SORT_VALUES,
                                                      element::i32,
                                                      stable);
        const Output<Node> permutation = topk->output(1);
        values = x == key && !total_order ? topk->output(0) : Output<Node>();
        if (!total_order)
            return permutation;

        // totalOrder: NaN is after +inf. Floating-point totalOrder keys canonicalize NaNs (the decoder rejects raw
        // totalOrder, whose NaN sign and payload are not observable without a bitcast), so every NaN is the
        // canonical +NaN. All NaNs go to the end (ascending) or the front
        // (descending) by a stable partition of the sorted row. Unless the comparator canonicalizes zeros,
        // -0 < +0: the zeros are contiguous in the sorted row and are partitioned by sign the same way. The
        // zeros are never NaN, so both partitions add up. dest[i] is the final position of sorted element i.
        const auto sorted_keys = topk->output(0);
        const auto sorted_nan = std::make_shared<v10::IsNaN>(gather(x, permutation));
        const Output<Node> nan_second =
            spec.descending ? Output<Node>(std::make_shared<v1::LogicalNot>(sorted_nan)) : Output<Node>(sorted_nan);
        Output<Node> dest = std::make_shared<v1::Add>(iota(), partition_shift(Output<Node>(), nan_second));
        if (!spec.zero_canonicalized) {
            const auto zero = v0::Constant::create(x.get_element_type(), Shape{}, {0});
            const auto one = v0::Constant::create(x.get_element_type(), Shape{}, {1});
            const auto zeros = std::make_shared<v1::Equal>(sorted_keys, zero);
            const auto negative = std::make_shared<v1::Less>(std::make_shared<v1::Divide>(one, sorted_keys), zero);
            const Output<Node> zero_second =
                spec.descending ? Output<Node>(negative) : Output<Node>(std::make_shared<v1::LogicalNot>(negative));
            dest = std::make_shared<v1::Add>(dest, partition_shift(zeros, zero_second));
        }
        // dest holds distinct positions (a permutation): sorted element i goes to position dest[i]
        return std::make_shared<v3::ScatterElementsUpdate>(permutation, dest, permutation, m_axis_const);
    }

private:
    static std::shared_ptr<v0::Constant> i32_const(int64_t value) {
        return v0::Constant::create(element::i32, Shape{}, {value});
    }

    // Position shift of a stable partition that moves the `second` elements of `group` (a contiguous range of
    // the row, or the whole row if `group` is empty) behind the other elements of the group.
    Output<Node> partition_shift(const Output<Node>& group, const Output<Node>& second) const {
        Output<Node> first = std::make_shared<v1::LogicalNot>(second);
        Output<Node> second_in_group = second;
        if (group.get_node()) {
            first = std::make_shared<v1::LogicalAnd>(group, first);
            second_in_group = std::make_shared<v1::LogicalAnd>(group, second);
        }
        const auto first_mask = std::make_shared<v0::Convert>(first, element::i32);
        const auto second_mask = std::make_shared<v0::Convert>(second_in_group, element::i32);
        const auto firsts_before = std::make_shared<v0::CumSum>(first_mask, m_axis_const, true);
        const auto seconds_before = std::make_shared<v0::CumSum>(second_mask, m_axis_const, true);
        const auto firsts = std::make_shared<v1::ReduceSum>(first_mask, m_axis_const, true);
        // a first element moves back by the seconds before it, a second element forward by the firsts after it
        const auto second_shift =
            std::make_shared<v1::Multiply>(second_mask, std::make_shared<v1::Subtract>(firsts, firsts_before));
        const auto first_shift = std::make_shared<v1::Multiply>(first_mask, seconds_before);
        return std::make_shared<v1::Subtract>(second_shift, first_shift);
    }

    int64_t m_axis;
    Output<Node> m_axis_const;
    Output<Node> m_length;
    Output<Node> m_column_shape;
    Output<Node> m_iota;
};

// True if the `count` values in `data` are the positions along an axis of size `length` with `inner` elements per
// position. Reads the constant data in place and stops at the first mismatch.
template <typename T>
bool is_iota_data(const T* data, size_t count, size_t length, size_t inner) {
    // Compared in a 64-bit type, so that positions beyond the range of T do not wrap.
    using Wide = std::conditional_t<std::is_signed_v<T>, int64_t, uint64_t>;
    for (size_t i = 0; i < count; ++i) {
        if (static_cast<Wide>(data[i]) != static_cast<Wide>((i / inner) % length))
            return false;
    }
    return true;
}

// True if `input` is a constant whose values are the positions along `axis` (an argsort payload).
bool is_iota_along(const Output<Node>& input, int64_t axis) {
    const auto constant = ov::as_type_ptr<v0::Constant>(input.get_node_shared_ptr());
    if (!constant || input.get_partial_shape().is_dynamic())
        return false;
    const auto& shape = constant->get_shape();
    const auto length = shape[static_cast<size_t>(axis)];
    if (length > static_cast<size_t>(std::numeric_limits<int32_t>::max()))
        return false;
    size_t inner = 1;
    for (size_t i = static_cast<size_t>(axis) + 1; i < shape.size(); ++i)
        inner *= shape[i];
    const auto count = shape_size(shape);
    switch (input.get_element_type()) {
    case element::i8:
        return is_iota_data(constant->get_data_ptr<int8_t>(), count, length, inner);
    case element::u8:
        return is_iota_data(constant->get_data_ptr<uint8_t>(), count, length, inner);
    case element::i16:
        return is_iota_data(constant->get_data_ptr<int16_t>(), count, length, inner);
    case element::u16:
        return is_iota_data(constant->get_data_ptr<uint16_t>(), count, length, inner);
    case element::i32:
        return is_iota_data(constant->get_data_ptr<int32_t>(), count, length, inner);
    case element::u32:
        return is_iota_data(constant->get_data_ptr<uint32_t>(), count, length, inner);
    case element::i64:
        return is_iota_data(constant->get_data_ptr<int64_t>(), count, length, inner);
    case element::u64:
        return is_iota_data(constant->get_data_ptr<uint64_t>(), count, length, inner);
    default:
        // Other types (e.g. floating point) are gathered like any payload.
        return false;
    }
}

}  // namespace

/// \brief Translate STABLEHLO_SORT (stablehlo.sort). The decoder classifies the comparator region into
/// lexicographic keys (ascending or descending, optionally totalOrder and JAX -0/NaN canonicalization).
/// Keys are sorted with full-length TopK-11, least significant first and stable after the first pass;
/// outputs are gathered with the permutation. Under totalOrder, NaN and -0 are moved into place by stable
/// partitions of the sorted row; NaN sign and payload are not observable, all NaNs sort as positive NaNs.
OutputVector stablehlo_sort(const ov::frontend::tensorflow_lite::NodeContext& node) {
    const auto num_operands = node.get_input_size();
    FRONT_END_OP_CONVERSION_CHECK(num_operands >= 1, "STABLEHLO_SORT: expected at least one operand");
    OutputVector inputs;
    for (size_t i = 0; i < num_operands; ++i)
        inputs.push_back(node.get_input(static_cast<int>(i)));

    const auto& shape = inputs[0].get_partial_shape();
    FRONT_END_OP_CONVERSION_CHECK(shape.rank().is_static() && shape.rank().get_length() > 0,
                                  "STABLEHLO_SORT: operands must have a static, non-zero rank");
    const int64_t rank = shape.rank().get_length();
    for (const auto& input : inputs) {
        FRONT_END_OP_CONVERSION_CHECK(input.get_partial_shape().compatible(shape),
                                      "STABLEHLO_SORT: all operands must have the same shape, got ",
                                      shape,
                                      " and ",
                                      input.get_partial_shape());
        FRONT_END_OP_CONVERSION_CHECK(input.get_element_type() != element::string,
                                      "STABLEHLO_SORT: string operands are not supported");
        FRONT_END_OP_CONVERSION_CHECK(input.get_element_type() != element::bf16,
                                      "STABLEHLO_SORT: bf16 operands are not supported");
    }
    int64_t axis = node.get_attribute<int64_t>("dimension", 0);
    FRONT_END_OP_CONVERSION_CHECK(axis >= -rank && axis < rank,
                                  "STABLEHLO_SORT: dimension ",
                                  axis,
                                  " is out of range for rank ",
                                  rank);
    if (axis < 0)
        axis += rank;
    const bool is_stable = node.get_attribute<bool>("is_stable", false);

    const auto comparator = node.get_attribute_as_any("comparator");
    FRONT_END_OP_CONVERSION_CHECK(!comparator.empty(), "STABLEHLO_SORT: comparator_subgraph_index is missing");
    FRONT_END_OP_CONVERSION_CHECK(!comparator.is<std::string>(),
                                  "STABLEHLO_SORT: unsupported comparator (",
                                  comparator.is<std::string>() ? comparator.as<std::string>() : std::string(),
                                  "). Supported comparators are LESS/GREATER (or STABLEHLO_COMPARE LT/GT) of "
                                  "(lhs, rhs) of one operand, optionally lexicographic over several operands");
    std::vector<SortKey> keys;
    for (const auto& key : comparator.as<std::vector<ov::AnyMap>>()) {
        const auto operand = key.at("operand").as<int64_t>();
        FRONT_END_OP_CONVERSION_CHECK(operand >= 0 && static_cast<size_t>(operand) < num_operands,
                                      "STABLEHLO_SORT: comparator key refers to operand ",
                                      operand);
        keys.push_back({static_cast<size_t>(operand),
                        key.at("descending").as<bool>(),
                        key.at("total_order").as<bool>(),
                        key.at("zero_canonicalized").as<bool>()});
        FRONT_END_OP_CONVERSION_CHECK(
            !inputs[operand].get_element_type().is_dynamic() && inputs[operand].get_element_type() != element::string,
            "STABLEHLO_SORT: unsupported key type ",
            inputs[operand].get_element_type());
    }
    FRONT_END_OP_CONVERSION_CHECK(!keys.empty(), "STABLEHLO_SORT: comparator without keys");

    // Sorting along a dimension of size 0 or 1 is the identity.
    if (shape[static_cast<size_t>(axis)].is_static() && shape[static_cast<size_t>(axis)].get_length() <= 1)
        return inputs;

    SortLowering lowering(inputs[0], axis);
    Output<Node> permutation;
    Output<Node> values;
    for (auto key = keys.rbegin(); key != keys.rend(); ++key) {
        const bool first_pass = !permutation.get_node();
        // The first pass has to keep the input order of equal elements only when that order is observable:
        // there are other operands, or the key is a float type (-0/+0 and NaN payloads compare equal).
        const bool stable =
            !first_pass || (is_stable && (num_operands > 1 || inputs[key->operand].get_element_type().is_real()));
        const auto key_input = first_pass ? inputs[key->operand] : lowering.gather(inputs[key->operand], permutation);
        const auto step = lowering.sort(key_input, *key, stable, values);
        permutation = first_pass ? step : lowering.gather(permutation, step);
    }

    OutputVector outputs;
    for (size_t i = 0; i < num_operands; ++i) {
        Output<Node> output;
        if (keys.size() == 1 && i == keys[0].operand && values.get_node()) {
            output = values;
        } else if (is_iota_along(inputs[i], axis)) {
            output = std::make_shared<v0::Convert>(permutation, inputs[i].get_element_type());
        } else {
            output = lowering.gather(inputs[i], permutation);
        }
        outputs.push_back(output);
    }
    for (size_t i = 0; i < outputs.size(); ++i) {
        const auto name = num_operands > 1 ? node.get_name() + ":" + std::to_string(i) : node.get_name();
        outputs[i].get_node()->set_friendly_name(name);
    }
    return outputs;
}

}  // namespace ov::frontend::tensorflow_lite::op
