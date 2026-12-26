// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/fp16_compression/disable_fp16_comp_ltx_rope.hpp"

#include <unordered_set>
#include <vector>

#include "itt.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/cos.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/sin.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/strided_slice.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/tile.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/binary_elementwise_arithmetic.hpp"
#include "openvino/op/util/broadcast_base.hpp"
#include "openvino/op/util/gather_base.hpp"
#include "openvino/op/util/scatter_base.hpp"
#include "openvino/op/util/scatter_elements_update_base.hpp"
#include "openvino/op/util/scatter_nd_base.hpp"
#include "openvino/op/util/shape_of_base.hpp"
#include "openvino/op/util/squeeze_base.hpp"
#include "openvino/op/util/unary_elementwise_arithmetic.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v4 = ov::op::v4;
namespace v8 = ov::op::v8;
namespace op_util = ov::op::util;

namespace {

// Elementwise, data movement and indexing ops that derive positions and frequencies from coordinates, shapes and
// Constants. Any other op (MatMul, convolution, ...) means the value depends on activations.
bool is_position_op(const ov::Node* node) {
    return ov::is_type_any_of<op_util::UnaryElementwiseArithmetic,
                              op_util::BinaryElementwiseArithmetic,
                              op_util::BroadcastBase,
                              op_util::GatherBase,
                              op_util::ScatterBase,
                              op_util::ScatterElementsUpdateBase,
                              op_util::ScatterNDBase,
                              op_util::SqueezeBase,
                              v0::Concat,
                              v0::Convert,
                              v0::Range,
                              v0::Tile,
                              v0::Unsqueeze,
                              v1::Reshape,
                              v1::Select,
                              v1::Split,
                              v1::StridedSlice,
                              v1::Transpose,
                              v1::VariadicSplit,
                              v4::Range,
                              v8::Slice>(node);
}

// Adds the floating-point nodes computing `value` to `path`, Constants included. The walk stops at Parameters, shapes
// and integer values. Returns false if `value` depends on activations.
bool collect_position_path(const ov::Output<ov::Node>& value,
                           std::unordered_set<ov::Node*>& visited,
                           std::vector<ov::Node*>& path) {
    std::vector<ov::Node*> stack{value.get_node()};
    while (!stack.empty()) {
        const auto node = stack.back();
        stack.pop_back();
        if (!visited.insert(node).second || ov::is_type_any_of<v0::Parameter, op_util::ShapeOfBase>(node) ||
            !node->get_output_element_type(0).is_real()) {
            continue;
        }
        path.push_back(node);
        if (ov::is_type<v0::Constant>(node)) {
            continue;
        }
        if (!is_position_op(node)) {
            return false;
        }
        for (const auto& input : node->input_values()) {
            stack.push_back(input.get_node());
        }
    }
    return true;
}

}  // namespace

namespace ov::pass {

DisableFP16CompForLtxVideoRopePattern::DisableFP16CompForLtxVideoRopePattern() {
    MATCHER_SCOPE(DisableFP16CompForLtxVideoRopePattern);
    using namespace ov::pass::pattern;

    // grid * (2 * freqs) - freqs, i.e. (2 * grid - 1) * freqs folded; the layout ops differ between models
    auto mul = wrap_type<v1::Multiply>({any_input(), any_input()});
    auto shift = optional<v1::Add, v1::Subtract>({mul, wrap_const()});
    auto transpose = optional<v1::Transpose>({shift, any_input()});
    auto reshape = optional<v1::Reshape>({transpose, any_input()});
    auto sin_or_cos = wrap_type<v0::Sin, v0::Cos>({reshape});

    matcher_pass_callback callback = [=, this](Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        if (transformation_callback(m.get_match_root())) {
            return false;
        }
        std::vector<ov::Node*> path;
        std::unordered_set<ov::Node*> visited;
        for (const auto& label : {sin_or_cos, reshape, transpose, shift, mul}) {
            if (pattern_map.count(label)) {
                const auto node = pattern_map.at(label).get_node();
                visited.insert(node);
                path.push_back(node);
            }
        }
        // the chain itself is in `visited`, so only the values feeding it are walked
        for (size_t i = 0, chain_size = path.size(); i < chain_size; ++i) {
            for (const auto& input : path[i]->input_values()) {
                if (input.get_element_type().is_real() && !collect_position_path(input, visited, path)) {
                    return false;
                }
            }
        }
        for (const auto& node : path) {
            ov::disable_conversion(node->shared_from_this(), element::f16);
        }
        // markup only: the graph itself is not changed
        return false;
    };

    auto m = std::make_shared<Matcher>(sin_or_cos, matcher_name);
    register_matcher(m, callback);
}

}  // namespace ov::pass
