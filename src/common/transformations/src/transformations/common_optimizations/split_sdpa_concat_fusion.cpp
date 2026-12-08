// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/split_sdpa_concat_fusion.hpp"

#include <algorithm>
#include <cstring>
#include <iterator>
#include <memory>
#include <numeric>
#include <vector>

#include "itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v13 = ov::op::v13;

namespace {

// True if both are the same value: the same producer edge, or byte-identical constants.
bool same_source(const ov::Output<ov::Node>& a, const ov::Output<ov::Node>& b) {
    if (a == b) {
        return true;
    }
    const auto ca = ov::as_type<v0::Constant>(a.get_node());
    const auto cb = ov::as_type<v0::Constant>(b.get_node());
    return ca && cb && ca->get_element_type() == cb->get_element_type() && ca->get_shape() == cb->get_shape() &&
           std::memcmp(ca->get_data_ptr(), cb->get_data_ptr(), ca->get_byte_size()) == 0;
}

std::shared_ptr<v0::Constant> i64_const(const std::vector<int64_t>& values) {
    return v0::Constant::create(ov::element::i64, ov::Shape{values.size()}, values);
}

// Split/VariadicSplit with a static input, cut into `chunks` equal parts along `axis`.
bool is_equal_split(const std::shared_ptr<ov::Node>& split, size_t chunks, int64_t axis) {
    if (!ov::is_type_any_of<v1::Split, v1::VariadicSplit>(split) || split->get_output_size() != chunks ||
        !split->get_input_partial_shape(0).is_static()) {
        return false;
    }
    const auto axis_const = ov::as_type_ptr<v0::Constant>(split->get_input_node_shared_ptr(1));
    if (!axis_const || ov::shape_size(axis_const->get_shape()) != 1) {
        return false;
    }
    const auto rank = static_cast<int64_t>(split->get_input_shape(0).size());
    auto split_axis = axis_const->cast_vector<int64_t>()[0];
    if (split_axis < 0) {
        split_axis += rank;
    }
    if (split_axis != axis) {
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

ov::Shape non_unit_dims(const ov::Shape& shape) {
    ov::Shape dims;
    std::copy_if(shape.begin(), shape.end(), std::back_inserter(dims), [](size_t d) {
        return d != 1;
    });
    return dims;
}

std::shared_ptr<ov::Node> make_transpose(const ov::Output<ov::Node>& x,
                                         const std::vector<int64_t>& order,
                                         ov::NodeVector& new_nodes) {
    std::vector<int64_t> identity(order.size());
    std::iota(identity.begin(), identity.end(), 0);
    if (order == identity) {
        return x.get_node_shared_ptr();
    }
    new_nodes.push_back(std::make_shared<v1::Transpose>(x, i64_const(order)));
    return new_nodes.back();
}

// operand = [d0, .., d(r-3), N * L, E] -> [N, P, L, E] as Reshape + Transpose. The chunk-major layout keeps the
// Transpose adjacent to the SDPA, where the GPU plugin folds it into the attention kernel. If operand is
// only a head transpose of its source (up to unit dims), e.g. [S, H, E] -> [1, H, S, E], the Reshape is applied
// to the source and that transpose is absorbed into the new one.
std::shared_ptr<ov::Node> to_chunk_major(const ov::Output<ov::Node>& operand,
                                         size_t chunks,
                                         ov::NodeVector& new_nodes) {
    const auto& shape = operand.get_shape();
    const size_t rank = shape.size();
    const auto n = static_cast<int64_t>(chunks);
    const auto len = static_cast<int64_t>(shape[rank - 2]) / n;
    const auto embed = static_cast<int64_t>(shape[rank - 1]);
    const auto batch = std::accumulate(shape.begin(), shape.end() - 2, int64_t{1}, std::multiplies<int64_t>());
    ov::Output<ov::Node> base = operand;
    std::vector<int64_t> dims{batch, n, len, embed};
    std::vector<int64_t> order{1, 0, 2, 3};

    auto src = operand;
    while (ov::is_type_any_of<v1::Reshape, v0::Unsqueeze, v0::Squeeze>(src.get_node_shared_ptr()) &&
           src.get_node()->get_input_partial_shape(0).is_static() &&
           non_unit_dims(src.get_node()->get_input_shape(0)) == non_unit_dims(src.get_shape())) {
        src = src.get_node()->input_value(0);
    }
    const auto transpose = ov::as_type<v1::Transpose>(src.get_node());
    const auto perm = transpose ? ov::as_type<v0::Constant>(transpose->get_input_node_ptr(1)) : nullptr;
    // An empty order (reverse axes) has no per-axis values to role-match.
    if (perm && ov::shape_size(perm->get_shape()) == src.get_shape().size() && embed != 1 &&
        non_unit_dims(src.get_shape()) == non_unit_dims(shape)) {
        // Role (chunk/batch/seq/embed) of every non-unit axis of operand, in axis order.
        std::vector<int64_t> operand_roles;
        for (size_t a = 0; a < rank; ++a) {
            if (shape[a] != 1) {
                operand_roles.push_back(a == rank - 2 ? kSeq : a == rank - 1 ? kEmbed : kBatch);
            }
        }
        if (std::count(operand_roles.begin(), operand_roles.end(), kBatch) <= 1) {
            const auto& src_shape = transpose->get_input_shape(0);
            const auto& t_shape = src.get_shape();
            const auto perm_values = perm->cast_vector<size_t>();
            std::vector<int64_t> src_roles(src_shape.size(), kUnit);
            for (size_t a = 0, i = 0; a < t_shape.size(); ++a) {
                if (t_shape[a] != 1) {
                    src_roles[perm_values[a]] = operand_roles[i++];
                }
            }
            // role_pos[role] = where that role lands in dims; the new Transpose maps dims -> [N, P, L, E].
            std::vector<int64_t> role_pos(4);
            dims.clear();
            if (std::find(operand_roles.begin(), operand_roles.end(), kBatch) == operand_roles.end()) {
                role_pos[kBatch] = 0;
                dims.push_back(1);
            }
            for (size_t a = 0; a < src_shape.size(); ++a) {
                if (src_roles[a] == kSeq) {
                    role_pos[kChunk] = static_cast<int64_t>(dims.size());
                    dims.push_back(n);
                    role_pos[kSeq] = static_cast<int64_t>(dims.size());
                    dims.push_back(len);
                } else if (src_roles[a] != kUnit) {
                    role_pos[src_roles[a]] = static_cast<int64_t>(dims.size());
                    dims.push_back(static_cast<int64_t>(src_shape[a]));
                }
            }
            order = role_pos;
            base = transpose->input_value(0);
        }
    }
    new_nodes.push_back(std::make_shared<v1::Reshape>(base, i64_const(dims), false));
    return make_transpose(new_nodes.back(), order, new_nodes);
}

// Transpose order that brings the fused output [N, P, L, E] into the axis order of the Concat output
// (Concat output = out_perm applied to [d0, .., d(r-3), N * L, E]); empty if the batch dims are permuted.
std::vector<int64_t> from_chunk_major_order(const ov::Shape& out_shape, const std::vector<int64_t>& out_perm) {
    const auto rank = static_cast<int64_t>(out_shape.size());
    std::vector<int64_t> order;
    int64_t last_batch_axis = -1;
    for (int64_t c = 0; c < rank; ++c) {
        const auto a = out_perm.empty() ? c : out_perm[c];
        if (a == rank - 2) {
            order.insert(order.end(), {kChunk, kSeq});
        } else if (a == rank - 1) {
            order.push_back(kEmbed);
        } else if (out_shape[c] != 1) {  // batch axes must stay contiguous and in order to form one P axis
            if (a < last_batch_axis || (last_batch_axis >= 0 && order.back() != kBatch)) {
                return {};
            }
            last_batch_axis = a;
            if (order.empty() || order.back() != kBatch) {
                order.push_back(kBatch);
            }
        }
    }
    if (std::find(order.begin(), order.end(), kBatch) == order.end()) {
        order.insert(order.begin(), kBatch);
    }
    return order;
}
}  // namespace

namespace ov::pass {

SplitSDPAConcatFusion::SplitSDPAConcatFusion() {
    MATCHER_SCOPE(SplitSDPAConcatFusion);
    auto concat_m = pattern::wrap_type<v0::Concat>();

    matcher_pass_callback callback = [=](pattern::Matcher& m) {
        const auto concat = ov::as_type_ptr<v0::Concat>(m.get_match_root());
        const size_t chunks = concat->get_input_size();
        if (chunks < 2 || !concat->get_output_partial_shape(0).is_static()) {
            return false;
        }

        NodeVector fused;
        std::shared_ptr<v1::Transpose> transpose0;
        std::shared_ptr<v13::ScaledDotProductAttention> sdpa0;
        std::shared_ptr<Node> splits[3];
        for (size_t i = 0; i < chunks; ++i) {
            auto producer = concat->input_value(i);
            if (producer.get_target_inputs().size() != 1) {
                return false;
            }
            const auto transpose = ov::as_type_ptr<v1::Transpose>(producer.get_node_shared_ptr());
            if (transpose) {
                if (i == 0) {
                    transpose0 = transpose;
                }
                if (!transpose0 || !same_source(transpose->input_value(1), transpose0->input_value(1))) {
                    return false;
                }
                producer = transpose->input_value(0);
                if (producer.get_target_inputs().size() != 1) {
                    return false;
                }
                fused.push_back(transpose);
            } else if (transpose0) {
                return false;
            }

            const auto sdpa = ov::as_type_ptr<v13::ScaledDotProductAttention>(producer.get_node_shared_ptr());
            if (!sdpa) {
                return false;
            }
            if (i == 0) {
                sdpa0 = sdpa;
            }
            if (sdpa->get_causal() != sdpa0->get_causal() || sdpa->get_input_size() != sdpa0->get_input_size()) {
                return false;
            }
            for (size_t in = 3; in < sdpa->get_input_size(); ++in) {  // attention mask, scale
                if (!same_source(sdpa->input_value(in), sdpa0->input_value(in))) {
                    return false;
                }
            }
            for (size_t t = 0; t < 3; ++t) {  // q, k, v: output i of one split each
                const auto chunk = sdpa->input_value(t);
                if (chunk.get_index() != i || (i > 0 && chunk.get_node_shared_ptr() != splits[t])) {
                    return false;
                }
                splits[t] = chunk.get_node_shared_ptr();
            }
            fused.push_back(sdpa);
        }

        const auto rank = static_cast<int64_t>(concat->get_output_shape(0).size());
        if (rank < 3) {
            return false;
        }
        const auto seq_axis = rank - 2;
        Shape batch_dims;
        for (size_t t = 0; t < 3; ++t) {
            if (!is_equal_split(splits[t], chunks, seq_axis)) {
                return false;
            }
            const auto& shape = splits[t]->get_input_shape(0);
            const Shape dims(shape.begin(), shape.end() - 2);
            if (t == 0) {
                batch_dims = dims;
            } else if (dims != batch_dims) {  // flattening into one batch needs identical (non-broadcast) batch dims
                return false;
            }
        }
        if (sdpa0->get_input_size() > 3) {  // a shared mask stays correct only if it broadcasts over the batch dims
            const auto& mask_rank = sdpa0->get_input_partial_shape(3).rank();
            if (mask_rank.is_dynamic() || mask_rank.get_length() > 2) {
                return false;
            }
        }
        const auto concat_axis = concat->get_axis() < 0 ? concat->get_axis() + rank : concat->get_axis();
        std::vector<int64_t> out_perm;
        if (transpose0) {
            const auto perm = ov::as_type_ptr<v0::Constant>(transpose0->get_input_node_shared_ptr(1));
            if (!perm || ov::shape_size(perm->get_shape()) != static_cast<size_t>(rank)) {
                return false;
            }
            out_perm = perm->cast_vector<int64_t>();
        }
        if ((out_perm.empty() ? concat_axis : out_perm[concat_axis]) != seq_axis) {
            return false;
        }
        const auto& out_shape = concat->get_output_shape(0);
        const auto out_order = from_chunk_major_order(out_shape, out_perm);
        if (out_order.empty()) {
            return false;
        }

        OutputVector inputs = sdpa0->input_values();
        NodeVector new_nodes;
        for (size_t t = 0; t < 3; ++t) {
            inputs[t] = to_chunk_major(splits[t]->input_value(0), chunks, new_nodes);
        }
        new_nodes.push_back(sdpa0->clone_with_new_inputs(inputs));
        const auto ordered = make_transpose(new_nodes.back(), out_order, new_nodes);
        const auto result =
            std::make_shared<v1::Reshape>(ordered,
                                          i64_const(std::vector<int64_t>(out_shape.begin(), out_shape.end())),
                                          false);
        new_nodes.push_back(result);
        fused.push_back(concat);
        copy_runtime_info(fused, new_nodes);
        result->set_friendly_name(concat->get_friendly_name());
        replace_node(concat, result);
        return true;
    };

    auto m = std::make_shared<pattern::Matcher>(concat_m, matcher_name);
    register_matcher(m, callback);
}

}  // namespace ov::pass
