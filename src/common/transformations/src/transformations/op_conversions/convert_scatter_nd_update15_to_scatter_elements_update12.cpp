// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/op_conversions/convert_scatter_nd_update15_to_scatter_elements_update12.hpp"

#include <limits>
#include <memory>

#include "itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/negative.hpp"
#include "openvino/op/reduce_prod.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scatter_elements_update.hpp"
#include "openvino/op/scatter_nd_update.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/utils/utils.hpp"

using namespace ov::op;
using ov::op::util::make_try_fold;
using ov::pass::pattern::Matcher;

namespace {
using NDReduction = v15::ScatterNDUpdate::Reduction;
using ElementsReduction = v12::ScatterElementsUpdate::Reduction;
}  // namespace

ov::pass::ConvertScatterNDUpdate15ToScatterElementsUpdate12::ConvertScatterNDUpdate15ToScatterElementsUpdate12() {
    MATCHER_SCOPE(ConvertScatterNDUpdate15ToScatterElementsUpdate12);
    using namespace ov::pass::pattern;

    const auto data_m = any_input(has_static_rank());
    const auto indices_m = any_input(op::Predicate(
        [](const Output<Node>& output) {
            const auto& shape = output.get_partial_shape();
            return shape.rank().is_static() && shape.size() > 0 && shape[shape.size() - 1].is_static() &&
                   shape[shape.size() - 1].get_length() > 0;
        },
        "static_positive_index_depth"));
    const auto reduction = attrs_match({{"reduction", "sum"}}) || attrs_match({{"reduction", "prod"}}) ||
                           attrs_match({{"reduction", "min"}}) || attrs_match({{"reduction", "max"}}) ||
                           (attrs_match({{"reduction", "sub"}}) && type_matches_any({element::f64,
                                                                                     element::f32,
                                                                                     element::f16,
                                                                                     element::bf16,
                                                                                     element::i64,
                                                                                     element::i32,
                                                                                     element::i16,
                                                                                     element::i8}));
    const auto scatter_m = wrap_type<v15::ScatterNDUpdate>({data_m, indices_m, any_input()}, reduction);

    const matcher_pass_callback callback = [=, this](Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        const auto scatter = ov::as_type_ptr<v15::ScatterNDUpdate>(pattern_map.at(scatter_m).get_node_shared_ptr());
        OPENVINO_ASSERT(scatter, "ConvertScatterNDUpdate15ToScatterElementsUpdate12: expected v15::ScatterNDUpdate");
        if (transformation_callback(scatter)) {
            return false;
        }
        const auto data = pattern_map.at(data_m);
        const auto& indices_shape = pattern_map.at(indices_m).get_partial_shape();
        const auto depth = indices_shape[indices_shape.size() - 1].get_length();
        NodeRegistry rg;
        const auto i64_const = [&](const std::vector<int64_t>& values) {
            return rg.make<v0::Constant>(element::i64, Shape{values.size()}, values);
        };
        const auto fold = [&](const std::shared_ptr<Node>& node) {
            return rg.add(node);
        };
        Output<Node> updates = scatter->input_value(2);
        const bool is_boolean = data.get_element_type() == element::boolean;
        ElementsReduction elements_reduction = ElementsReduction::NONE;
        switch (scatter->get_reduction()) {
        case NDReduction::SUM:
            elements_reduction = is_boolean ? ElementsReduction::MAX : ElementsReduction::SUM;
            break;
        case NDReduction::PROD:
            elements_reduction = is_boolean ? ElementsReduction::MIN : ElementsReduction::PROD;
            break;
        case NDReduction::MIN:
            elements_reduction = ElementsReduction::MIN;
            break;
        case NDReduction::MAX:
            elements_reduction = ElementsReduction::MAX;
            break;
        case NDReduction::SUB:
            updates = rg.make<v0::Negative>(updates);
            elements_reduction = ElementsReduction::SUM;
            break;
        default:
            OPENVINO_THROW("ConvertScatterNDUpdate15ToScatterElementsUpdate12: unexpected reduction");
        }

        // shape = [lead dims (k)..., trailing dims...]; for static shapes the shape arithmetic folds to constants.
        const auto shape = fold(make_try_fold<v3::ShapeOf>(data, element::i64));
        const auto slice = [&](int64_t begin, int64_t end) {
            return fold(make_try_fold<v8::Slice>(shape, i64_const({begin}), i64_const({end}), i64_const({1})));
        };
        const auto prod = [&](const Output<Node>& dims) {
            return fold(make_try_fold<v1::ReduceProd>(dims, i64_const({0}), true));
        };
        const auto lead_dims = slice(0, depth);
        const auto trailing_size = prod(slice(depth, std::numeric_limits<int64_t>::max()));
        const auto data_2d =
            rg.make<v1::Reshape>(data,
                                 fold(make_try_fold<v0::Concat>(OutputVector{prod(lead_dims), trailing_size}, 0)),
                                 false);
        const auto updates_2d =
            rg.make<v1::Reshape>(updates,
                                 fold(make_try_fold<v0::Concat>(OutputVector{i64_const({-1}), trailing_size}, 0)),
                                 false);

        // Row of an index tuple: sum(normalized index[i] * stride[i]) with stride[i] = prod(lead dims after i).
        OutputVector stride_parts;
        for (int64_t i = 0; i < depth; ++i) {
            stride_parts.push_back(prod(slice(i + 1, depth)));
        }
        const auto strides = fold(make_try_fold<v0::Concat>(stride_parts, 0));
        Output<Node> tuples = pattern_map.at(indices_m);
        if (tuples.get_element_type() != element::i64) {
            tuples = rg.make<v0::Convert>(tuples, element::i64);
        }
        tuples = rg.make<v1::Select>(rg.make<v1::Less>(tuples, rg.make<v0::Constant>(element::i64, Shape{}, 0)),
                                     rg.make<v1::Add>(tuples, lead_dims),
                                     tuples);
        const auto rows = rg.make<v1::ReduceSum>(rg.make<v1::Multiply>(tuples, strides), i64_const({-1}), false);
        const auto rows_2d = rg.make<v3::Broadcast>(rg.make<v1::Reshape>(rows, i64_const({-1, 1}), false),
                                                    fold(make_try_fold<v3::ShapeOf>(updates_2d, element::i64)));

        const auto scattered = rg.make<v12::ScatterElementsUpdate>(data_2d,
                                                                   rows_2d,
                                                                   updates_2d,
                                                                   rg.make<v0::Constant>(element::i64, Shape{}, 0),
                                                                   elements_reduction,
                                                                   true);
        const auto result = rg.make<v1::Reshape>(scattered, shape, false);

        result->set_friendly_name(scatter->get_friendly_name());
        copy_runtime_info(scatter, rg.get());
        replace_node(scatter, result);
        return true;
    };

    auto m = std::make_shared<Matcher>(scatter_m, matcher_name);
    register_matcher(m, callback);
}
