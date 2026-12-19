// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/split_sdpa_concat_fusion.hpp"

#include <algorithm>
#include <iterator>
#include <memory>
#include <numeric>
#include <vector>

#include "itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "openvino/util/pp.hpp"
#include "transformations/utils/utils.hpp"

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v13 = ov::op::v13;

namespace {

// v13::ScaledDotProductAttention inputs: q, k, v, then the optional attention mask, scale and sink.
constexpr size_t kQkvPorts = 3;
constexpr size_t kMaskPort = 3;
constexpr size_t kSinkPort = 5;
constexpr size_t kFusedRank = 4;  // [N, P, L, E]

// True if both are the same value: the same producer edge, or byte-identical constants.
bool same_source(const ov::Output<ov::Node>& lhs, const ov::Output<ov::Node>& rhs) {
    return lhs == rhs || ov::op::util::constants_are_equal(ov::as_type_ptr<v0::Constant>(lhs.get_node_shared_ptr()),
                                                           ov::as_type_ptr<v0::Constant>(rhs.get_node_shared_ptr()));
}

// Constant order of `transpose` with one value per axis; empty for a runtime or empty (reverse axes) order.
std::vector<int64_t> per_axis_order(const ov::Node& transpose) {
    const auto order = ov::as_type<v0::Constant>(transpose.get_input_node_ptr(v1::Transpose::ORDER));
    const auto& rank = transpose.get_output_partial_shape(0).rank();
    if (!order || rank.is_dynamic() || ov::shape_size(order->get_shape()) != static_cast<size_t>(rank.get_length())) {
        return {};
    }
    return order->cast_vector<int64_t>();
}

std::shared_ptr<v0::Constant> i64_const(const std::vector<int64_t>& values) {
    return v0::Constant::create(ov::element::i64, ov::Shape{values.size()}, values);
}

// Split/VariadicSplit with a static input, cut into `chunks` equal static parts along `axis`.
bool is_equal_split(const std::shared_ptr<ov::Node>& split, size_t chunks, int64_t axis) {
    constexpr size_t axis_port = 1;  // Split/VariadicSplit inputs: data, axis[, split_lengths]
    if (!ov::is_type_any_of<v1::Split, v1::VariadicSplit>(split) || split->get_output_size() != chunks ||
        !split->get_input_partial_shape(0).is_static() || !split->get_output_partial_shape(0).is_static()) {
        return false;
    }
    const auto axis_const = ov::as_type_ptr<v0::Constant>(split->get_input_node_shared_ptr(axis_port));
    if (!axis_const || ov::shape_size(axis_const->get_shape()) != 1) {
        return false;
    }
    const auto rank = static_cast<int64_t>(split->get_input_shape(0).size());
    if (ov::util::normalize(axis_const->cast_vector<int64_t>()[0], rank) != axis) {
        return false;
    }
    for (const auto& out : split->outputs()) {
        if (out.get_partial_shape() != split->get_output_partial_shape(0)) {
            return false;
        }
    }
    return true;
}

// Axes of the fused SDPA operands: [N chunks, P = flattened batch dims, L chunk length, E].
enum Axis : int64_t { kChunk = 0, kBatch = 1, kSeq = 2, kEmbed = 3, kUnit = -1 };

// True if a mask/sink shape broadcasts over the fused [N, P] axes: every dim before the last two is 1.
bool broadcasts_over_batch(const ov::PartialShape& shape) {
    if (shape.rank().is_dynamic() || shape.size() > kFusedRank) {
        return false;
    }
    for (size_t axis = 0; axis + 2 < shape.size(); ++axis) {
        if (shape[axis] != 1) {
            return false;
        }
    }
    return true;
}

ov::Shape non_unit_dims(const ov::Shape& shape) {
    ov::Shape dims;
    std::copy_if(shape.begin(), shape.end(), std::back_inserter(dims), [](size_t dim) {
        return dim != 1;
    });
    return dims;
}

// operand = [d0, .., d(r-3), N * L, E] -> [N, P, L, E] as Reshape + Transpose. The chunk-major layout keeps the
// Transpose adjacent to the SDPA, where the GPU plugin folds it into the attention kernel. If operand is
// only a head transpose of its source (up to unit dims), e.g. [S, H, E] -> [1, H, S, E], the Reshape is applied
// to the source and that transpose is absorbed into the new one.
std::shared_ptr<ov::Node> to_chunk_major(const std::shared_ptr<ov::Node>& split,
                                         size_t chunks,
                                         ov::pass::NodeRegistry& new_nodes) {
    const auto operand = split->input_value(0);
    const auto& shape = operand.get_shape();
    const size_t rank = shape.size();
    const auto chunk_count = static_cast<int64_t>(chunks);
    const auto chunk_len = static_cast<int64_t>(shape[rank - 2]) / chunk_count;
    const auto embed = static_cast<int64_t>(shape[rank - 1]);
    const auto batch = static_cast<int64_t>(ov::shape_size(shape.begin(), shape.end() - 2));
    ov::Output<ov::Node> base = operand;
    std::vector<int64_t> dims{batch, chunk_count, chunk_len, embed};
    std::vector<int64_t> order{1, 0, 2, 3};
    ov::NodeVector replaced{split};

    auto src = operand;
    ov::NodeVector walked;
    while (ov::is_type_any_of<v1::Reshape, v0::Unsqueeze, v0::Squeeze>(src.get_node_shared_ptr()) &&
           src.get_node()->get_input_partial_shape(0).is_static() &&
           non_unit_dims(src.get_node()->get_input_shape(0)) == non_unit_dims(src.get_shape())) {
        walked.push_back(src.get_node_shared_ptr());
        src = src.get_node()->input_value(0);
    }
    const auto transpose = ov::as_type_ptr<v1::Transpose>(src.get_node_shared_ptr());
    std::vector<int64_t> head_order;
    if (transpose) {
        head_order = per_axis_order(*transpose);
    }
    if (!head_order.empty() && embed != 1 && non_unit_dims(src.get_shape()) == non_unit_dims(shape)) {
        // Role (chunk/batch/seq/embed) of every non-unit axis of operand, in axis order.
        std::vector<int64_t> operand_roles;
        for (size_t axis = 0; axis < rank; ++axis) {
            if (shape[axis] == 1) {
                continue;
            }
            if (axis == rank - 2) {
                operand_roles.push_back(kSeq);
            } else if (axis == rank - 1) {
                operand_roles.push_back(kEmbed);
            } else {
                operand_roles.push_back(kBatch);
            }
        }
        const auto batch_axes = std::count(operand_roles.begin(), operand_roles.end(), kBatch);
        if (batch_axes <= 1) {
            const auto& src_shape = transpose->get_input_shape(v1::Transpose::ARG);
            const auto& transposed_shape = src.get_shape();
            std::vector<int64_t> src_roles(src_shape.size(), kUnit);
            for (size_t axis = 0, role_idx = 0; axis < transposed_shape.size(); ++axis) {
                if (transposed_shape[axis] != 1) {
                    src_roles[static_cast<size_t>(head_order[axis])] = operand_roles[role_idx++];
                }
            }
            // role_pos[role] = where that role lands in dims; the new Transpose maps dims -> [N, P, L, E].
            std::vector<int64_t> role_pos(kFusedRank);
            dims.clear();
            if (batch_axes == 0) {
                role_pos[kBatch] = 0;
                dims.push_back(1);
            }
            for (size_t axis = 0; axis < src_shape.size(); ++axis) {
                if (src_roles[axis] == kSeq) {
                    role_pos[kChunk] = static_cast<int64_t>(dims.size());
                    dims.push_back(chunk_count);
                    role_pos[kSeq] = static_cast<int64_t>(dims.size());
                    dims.push_back(chunk_len);
                } else if (src_roles[axis] != kUnit) {
                    role_pos[src_roles[axis]] = static_cast<int64_t>(dims.size());
                    dims.push_back(static_cast<int64_t>(src_shape[axis]));
                }
            }
            order = role_pos;
            base = transpose->input_value(v1::Transpose::ARG);
            replaced.insert(replaced.end(), walked.begin(), walked.end());
            replaced.push_back(transpose);
        }
    }
    const auto reshape = new_nodes.make<v1::Reshape>(base, i64_const(dims), false);
    const auto chunk_major = new_nodes.make<v1::Transpose>(reshape, i64_const(order));
    ov::copy_runtime_info(replaced, {reshape, chunk_major});
    return chunk_major;
}

// Transpose order that brings the fused output [N, P, L, E] into the axis order of the Concat output
// (Concat output = out_perm applied to [d0, .., d(r-3), N * L, E]); empty if the batch dims are permuted.
std::vector<int64_t> from_chunk_major_order(const ov::Shape& out_shape, const std::vector<int64_t>& out_perm) {
    const auto rank = static_cast<int64_t>(out_shape.size());
    std::vector<int64_t> order;
    int64_t last_batch_axis = -1;
    for (int64_t out_axis = 0; out_axis < rank; ++out_axis) {
        const auto src_axis = out_perm[out_axis];
        if (src_axis == rank - 2) {
            order.insert(order.end(), {kChunk, kSeq});
        } else if (src_axis == rank - 1) {
            order.push_back(kEmbed);
        } else if (out_shape[out_axis] != 1) {  // batch axes must stay contiguous and in order to form one P axis
            if (src_axis < last_batch_axis || (last_batch_axis >= 0 && order.back() != kBatch)) {
                return {};
            }
            last_batch_axis = src_axis;
            if (order.empty() || order.back() != kBatch) {
                order.push_back(kBatch);
            }
        }
    }
    if (last_batch_axis < 0) {
        order.insert(order.begin(), kBatch);
    }
    return order;
}
}  // namespace

namespace ov::pass {

SplitSDPAConcatFusion::SplitSDPAConcatFusion() {
    MATCHER_SCOPE(SplitSDPAConcatFusion);
    auto concat_m = pattern::wrap_type<v0::Concat>(pattern::has_static_shape() && pattern::rank_more_than(2));

    matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](pattern::Matcher& matcher) {
        const auto concat =
            ov::as_type_ptr<v0::Concat>(matcher.get_pattern_value_map().at(concat_m).get_node_shared_ptr());
        OPENVINO_ASSERT(concat, "SplitSDPAConcatFusion: matched root must be v0::Concat");
        if (transformation_callback(concat)) {
            return false;
        }
        const size_t chunks = concat->get_input_size();
        if (chunks < 2) {
            return false;
        }
        const auto& out_shape = concat->get_output_shape(0);
        const auto rank = static_cast<int64_t>(out_shape.size());

        NodeVector sdpas;
        NodeVector out_replaced;
        std::shared_ptr<v1::Transpose> transpose0;
        std::shared_ptr<v13::ScaledDotProductAttention> sdpa0;
        std::shared_ptr<Node> splits[kQkvPorts];
        for (size_t chunk_idx = 0; chunk_idx < chunks; ++chunk_idx) {
            auto producer = concat->input_value(chunk_idx);
            if (producer.get_target_inputs().size() != 1) {
                return false;
            }
            const auto transpose = ov::as_type_ptr<v1::Transpose>(producer.get_node_shared_ptr());
            if (transpose) {
                if (chunk_idx == 0) {
                    transpose0 = transpose;
                }
                if (!transpose0 || !same_source(transpose->input_value(v1::Transpose::ORDER),
                                                transpose0->input_value(v1::Transpose::ORDER))) {
                    return false;
                }
                producer = transpose->input_value(v1::Transpose::ARG);
                if (producer.get_target_inputs().size() != 1) {
                    return false;
                }
                out_replaced.push_back(transpose);
            } else if (transpose0) {
                return false;
            }

            const auto sdpa = ov::as_type_ptr<v13::ScaledDotProductAttention>(producer.get_node_shared_ptr());
            // exact type: derived plugin SDPA ops carry extra inputs and attributes
            if (!sdpa || sdpa->get_type_info() != v13::ScaledDotProductAttention::get_type_info_static()) {
                return false;
            }
            if (chunk_idx == 0) {
                sdpa0 = sdpa;
            }
            if (sdpa->get_causal() != sdpa0->get_causal() || sdpa->get_input_size() != sdpa0->get_input_size()) {
                return false;
            }
            for (size_t port = kMaskPort; port < sdpa->get_input_size(); ++port) {
                if (!same_source(sdpa->input_value(port), sdpa0->input_value(port))) {
                    return false;
                }
            }
            for (size_t port = 0; port < kQkvPorts; ++port) {  // output chunk_idx of one split each
                const auto chunk = sdpa->input_value(port);
                if (chunk.get_index() != chunk_idx || (chunk_idx > 0 && chunk.get_node_shared_ptr() != splits[port])) {
                    return false;
                }
                splits[port] = chunk.get_node_shared_ptr();
            }
            sdpas.push_back(sdpa);
        }

        const auto seq_axis = rank - 2;
        Shape batch_dims;
        for (size_t port = 0; port < kQkvPorts; ++port) {
            if (!is_equal_split(splits[port], chunks, seq_axis)) {
                return false;
            }
            const auto& shape = splits[port]->get_input_shape(0);
            if (shape.size() != out_shape.size()) {  // a higher-rank mask raises the SDPA output rank
                return false;
            }
            const Shape dims(shape.begin(), shape.end() - 2);
            if (port == 0) {
                batch_dims = dims;
            } else if (dims != batch_dims) {  // flattening into one batch needs identical (non-broadcast) batch dims
                return false;
            }
        }
        const auto input_count = sdpa0->get_input_size();
        if (input_count > kMaskPort && !sdpa0->get_causal() &&  // a causal SDPA ignores its mask
            !broadcasts_over_batch(sdpa0->get_input_partial_shape(kMaskPort))) {
            return false;
        }
        if (input_count > kSinkPort) {  // the sink rank must equal the fused query rank
            const auto& sink_shape = sdpa0->get_input_partial_shape(kSinkPort);
            if (!broadcasts_over_batch(sink_shape) || sink_shape.size() != kFusedRank) {
                return false;
            }
        }
        const auto concat_axis = ov::util::normalize(concat->get_axis(), rank);
        std::vector<int64_t> out_perm(out_shape.size());
        std::iota(out_perm.begin(), out_perm.end(), 0);
        if (transpose0) {
            out_perm = per_axis_order(*transpose0);
            if (out_perm.empty()) {
                return false;
            }
        }
        if (out_perm[concat_axis] != seq_axis) {
            return false;
        }
        const auto out_order = from_chunk_major_order(out_shape, out_perm);
        if (out_order.empty()) {
            return false;
        }

        OutputVector inputs = sdpa0->input_values();
        NodeRegistry new_nodes;
        for (size_t port = 0; port < kQkvPorts; ++port) {
            inputs[port] = to_chunk_major(splits[port], chunks, new_nodes);
        }
        for (const auto& node : new_nodes.get()) {
            register_new_node(node);
        }
        const auto fused_sdpa = register_new_node(sdpa0->clone_with_new_inputs(inputs));
        copy_runtime_info(sdpas, fused_sdpa);
        const auto ordered = register_new_node<v1::Transpose>(fused_sdpa, i64_const(out_order));
        const auto result =
            register_new_node<v1::Reshape>(ordered,
                                           i64_const(std::vector<int64_t>(out_shape.begin(), out_shape.end())),
                                           false);
        out_replaced.push_back(concat);
        copy_runtime_info(out_replaced, {ordered, result});
        result->set_friendly_name(concat->get_friendly_name());
        replace_node(concat, result);
        return true;
    };

    auto matcher = std::make_shared<pattern::Matcher>(concat_m, matcher_name);
    register_matcher(matcher, callback);
}

}  // namespace ov::pass
