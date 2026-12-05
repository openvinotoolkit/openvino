// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transpose_fusion.hpp"

#include <iostream>
#include <limits>
#include <ostream>
#include <vector>

#include "fuse_rms_rope.hpp"
#include "graph/include/gemm_inst.h"
#include "intel_gpu/op/gemm.hpp"
#include "intel_gpu/op/sdpa.hpp"
#include "intel_gpu/runtime/utils.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/node_vector.hpp"
#include "openvino/core/partial_shape.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/paged_attention.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/pass/pattern/op/any.hpp"
#include "openvino/pass/pattern/op/label.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "ov_ops/rotary_positional_embeddings.hpp"
#include "ov_ops/vl_sdpa.hpp"
#include "transformations/utils/utils.hpp"

using namespace ov::pass::pattern;
using ov::pass::pattern::op::Or;

namespace ov::intel_gpu {

namespace {

bool is_valid_order(const std::vector<size_t>& target_order, bool is_output_transpose) {
    // Check valid input/output transpose order for onednn gemm primitive
    cldnn::format fmt_dummy = cldnn::format::bfyx;
    if (is_output_transpose) {
        return cldnn::typed_primitive_inst<cldnn::gemm>::is_fusable_permute_output_order_onednn(target_order, fmt_dummy);
    }
    return cldnn::typed_primitive_inst<cldnn::gemm>::is_fusable_permute_input_order_onednn(target_order, fmt_dummy);
}

bool has_optimized_version(const ov::Output<ov::Node>& output, bool supports_immad, bool is_output_transpose = false) {
    if (!output.get_element_type().is_real()) {
        return false;
    }

    if (output.get_partial_shape().is_static() && !supports_immad) {
        return false;
    }

    auto order_node = output.get_node()->get_input_node_shared_ptr(1);
    if (!ov::is_type<ov::op::v0::Constant>(order_node)) {
        return false;
    }

    auto transpose_order = ov::as_type_ptr<ov::op::v0::Constant>(order_node)->cast_vector<int64_t>();
    const auto expected_dims_num = 4;

    std::vector<size_t> order(std::begin(transpose_order), std::end(transpose_order));
    if (expected_dims_num > order.size()) {
        size_t orders_to_add = expected_dims_num - order.size();
        for (size_t i = 0; i < orders_to_add; ++i) {
            order.insert(order.begin(), i);
        }
        for (size_t i = orders_to_add; i < order.size(); ++i) {
            order[i] = order[i] + orders_to_add;
        }
    }

    return is_valid_order(order, is_output_transpose);
}
}  // namespace

TransposeFusion::TransposeFusion(bool supports_immad) {
    add_matcher<TransposeMatMulTransposeMatcher>(supports_immad);
    add_matcher<TransposeMatMulMatcher>(supports_immad);
    add_matcher<TransposeSDPAMatcher>();
    add_matcher<TransposeVLSDPAMatcher>();
    add_matcher<TransposeSplitMatcher>();
    add_matcher<TransposeRoPEMatcher>();
    add_matcher<PagedAttentionValueReshapeMatcher>();
}

TransposeVLSDPAMatcher::TransposeVLSDPAMatcher() {
    auto is_supported_type = type_matches_any(op::SDPA::get_supported_precisions());
    auto not_transpose = [](const ov::Output<ov::Node>& output) -> bool {
        return ov::as_type_ptr<ov::op::v1::Transpose>(output.get_node_shared_ptr()) == nullptr;
    };

    auto input_q_m = any_input(not_transpose);
    auto input_k_m = any_input(not_transpose);
    auto input_v_m = any_input(not_transpose);
    auto input_cu_seqlens = any_input(not_transpose);

    auto transpose_q_order_m = wrap_type<ov::op::v0::Constant>(consumers_count(1));
    auto transpose_k_order_m = wrap_type<ov::op::v0::Constant>(consumers_count(1));
    auto transpose_v_order_m = wrap_type<ov::op::v0::Constant>(consumers_count(1));
    auto transpose_q_m = wrap_type<ov::op::v1::Transpose>({input_q_m, transpose_q_order_m}, is_supported_type);
    auto transpose_k_m = wrap_type<ov::op::v1::Transpose>({input_k_m, transpose_k_order_m}, is_supported_type);
    auto transpose_v_m = wrap_type<ov::op::v1::Transpose>({input_v_m, transpose_v_order_m}, is_supported_type);

    auto sdpa_m = wrap_type<ov::op::internal::VLSDPA>({transpose_q_m, transpose_k_m, transpose_v_m, input_cu_seqlens});

    // fuse output transpose into VLSDPA too
    auto transpose_o_order_m = wrap_type<ov::op::v0::Constant>(consumers_count(1));
    auto transpose_o_m = wrap_type<ov::op::v1::Transpose>({sdpa_m, transpose_o_order_m}, is_supported_type);

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        auto sdpa = ov::as_type_ptr<ov::op::internal::VLSDPA>(pattern_map.at(sdpa_m).get_node_shared_ptr());

        if (!sdpa || transformation_callback(sdpa)) {
            return false;
        }

        auto order_q = op::SDPA::default_order(sdpa->get_input_partial_shape(0).size());
        auto order_k = op::SDPA::default_order(sdpa->get_input_partial_shape(1).size());
        auto order_v = op::SDPA::default_order(sdpa->get_input_partial_shape(2).size());
        auto order_output = op::SDPA::default_order(sdpa->get_output_partial_shape(0).size());
        size_t input_q_output_idx = sdpa->get_input_source_output(0).get_index();
        size_t input_k_output_idx = sdpa->get_input_source_output(1).get_index();
        size_t input_v_output_idx = sdpa->get_input_source_output(2).get_index();
        size_t output_o_input_idx = sdpa->get_input_source_output(2).get_index();

        auto process_transpose = [](const std::shared_ptr<Node>& transpose_node,
                                    const std::shared_ptr<Node>& transpose_order_const_node,
                                    std::vector<int64_t>& order,
                                    size_t& output_idx) {
            auto transpose_order_const = ov::as_type_ptr<ov::op::v0::Constant>(transpose_order_const_node);
            std::vector<int64_t> _order = transpose_order_const->cast_vector<int64_t>();

            // Allow any transposes without head_size dim position change
            if (_order.back() != static_cast<int64_t>(_order.size() - 1)) {
                return false;
            }

            auto transpose = ov::as_type_ptr<ov::op::v1::Transpose>(transpose_node);
            output_idx = transpose->get_input_source_output(0).get_index();

            order = _order;

            return true;
        };

        bool can_fuse_transposes = true;
        if (pattern_map.count(transpose_q_m) > 0) {
            can_fuse_transposes &= process_transpose(pattern_map.at(transpose_q_m).get_node_shared_ptr(),
                                                     pattern_map.at(transpose_q_order_m).get_node_shared_ptr(),
                                                     order_q,
                                                     input_q_output_idx);
        }

        if (pattern_map.count(transpose_k_m) > 0) {
            can_fuse_transposes &= process_transpose(pattern_map.at(transpose_k_m).get_node_shared_ptr(),
                                                     pattern_map.at(transpose_k_order_m).get_node_shared_ptr(),
                                                     order_k,
                                                     input_k_output_idx);
        }

        if (pattern_map.count(transpose_v_m) > 0) {
            can_fuse_transposes &= process_transpose(pattern_map.at(transpose_v_m).get_node_shared_ptr(),
                                                     pattern_map.at(transpose_v_order_m).get_node_shared_ptr(),
                                                     order_v,
                                                     input_v_output_idx);
        }

        if (pattern_map.count(transpose_o_m) > 0) {
            can_fuse_transposes &= process_transpose(pattern_map.at(transpose_o_m).get_node_shared_ptr(),
                                                     pattern_map.at(transpose_o_order_m).get_node_shared_ptr(),
                                                     order_output,
                                                     output_o_input_idx);
        }
        if (!can_fuse_transposes) {
            return false;
        }

        auto input_q = ov::Output<Node>(pattern_map.at(input_q_m).get_node_shared_ptr(), input_q_output_idx);
        auto input_k = ov::Output<Node>(pattern_map.at(input_k_m).get_node_shared_ptr(), input_k_output_idx);
        auto input_v = ov::Output<Node>(pattern_map.at(input_v_m).get_node_shared_ptr(), input_v_output_idx);

        OutputVector inputs;
        inputs.push_back(ov::Output<Node>(pattern_map.at(input_q_m).get_node_shared_ptr(), input_q_output_idx));
        inputs.push_back(ov::Output<Node>(pattern_map.at(input_k_m).get_node_shared_ptr(), input_k_output_idx));
        inputs.push_back(ov::Output<Node>(pattern_map.at(input_v_m).get_node_shared_ptr(), input_v_output_idx));
        inputs.push_back(sdpa->get_input_source_output(3));
        auto sdpa_new = std::make_shared<ov::op::internal::VLSDPA>(inputs, order_q, order_k, order_v, order_output);

        auto transpose_o = ov::as_type_ptr<ov::op::v1::Transpose>(pattern_map.at(transpose_o_m).get_node_shared_ptr());
        ov::replace_node(transpose_o, sdpa_new);

        sdpa_new->set_friendly_name(transpose_o->get_friendly_name());
        ov::copy_runtime_info(m.get_matched_nodes(), sdpa_new);
        return true;
    };

    auto m = std::make_shared<ov::pass::pattern::Matcher>(transpose_o_m, "TransposeVLSDPAMatcher");
    this->register_matcher(m, callback);
}

TransposeSDPAMatcher::TransposeSDPAMatcher() {
    auto is_supported_type = type_matches_any(op::SDPA::get_supported_precisions());
    auto not_transpose = [is_supported_type](const ov::Output<ov::Node>& output) -> bool {
        return ov::as_type_ptr<ov::op::v1::Transpose>(output.get_node_shared_ptr()) == nullptr && is_supported_type(output);
    };

    auto input_q_m = any_input(not_transpose);
    auto input_k_m = any_input(not_transpose);
    auto input_v_m = any_input(not_transpose);
    auto input_attn_mask = any_input(not_transpose);
    auto input_scale = any_input(not_transpose);
    auto transpose_q_order_m = wrap_type<ov::op::v0::Constant>(consumers_count(1));
    auto transpose_k_order_m = wrap_type<ov::op::v0::Constant>(consumers_count(1));
    auto transpose_v_order_m = wrap_type<ov::op::v0::Constant>(consumers_count(1));
    auto transpose_q_m = wrap_type<ov::op::v1::Transpose>({input_q_m, transpose_q_order_m}, is_supported_type);
    auto transpose_k_m = wrap_type<ov::op::v1::Transpose>({input_k_m, transpose_k_order_m}, is_supported_type);
    auto transpose_v_m = wrap_type<ov::op::v1::Transpose>({input_v_m, transpose_v_order_m}, is_supported_type);

    auto sdpa_in_q = std::make_shared<Or>(OutputVector{input_q_m, transpose_q_m});
    auto sdpa_in_k = std::make_shared<Or>(OutputVector{input_k_m, transpose_k_m});
    auto sdpa_in_v = std::make_shared<Or>(OutputVector{input_v_m, transpose_v_m});

    auto sdpa_without_attn_mask_m = wrap_type<ov::op::v13::ScaledDotProductAttention>({sdpa_in_q, sdpa_in_k, sdpa_in_v});
    auto sdpa_with_attn_mask_m = wrap_type<ov::op::v13::ScaledDotProductAttention>({sdpa_in_q, sdpa_in_k, sdpa_in_v, input_attn_mask});
    auto sdpa_with_attn_mask_and_scale_m = wrap_type<ov::op::v13::ScaledDotProductAttention>({sdpa_in_q, sdpa_in_k, sdpa_in_v, input_attn_mask, input_scale});

    auto sdpa_m = std::make_shared<Or>(OutputVector{sdpa_without_attn_mask_m, sdpa_with_attn_mask_m, sdpa_with_attn_mask_and_scale_m});

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();

        auto sdpa = ov::as_type_ptr<ov::op::v13::ScaledDotProductAttention>(m.get_match_root());
        auto gpu_sdpa = ov::as_type_ptr<op::SDPA>(m.get_match_root());

        if (!sdpa || transformation_callback(sdpa)) {
            return false;
        }

        const auto causal_mask_alignment = gpu_sdpa ? gpu_sdpa->get_causal_mask_alignment()
                                                    : op::SDPA::CausalMaskAlignment::UPPER_LEFT;
        const auto output_type = gpu_sdpa ? gpu_sdpa->get_output_type() : ov::element::dynamic;

        auto order_q = op::SDPA::default_order(sdpa->get_input_partial_shape(0).size());
        auto order_k = op::SDPA::default_order(sdpa->get_input_partial_shape(1).size());
        auto order_v = op::SDPA::default_order(sdpa->get_input_partial_shape(2).size());
        auto order_output = op::SDPA::default_order(sdpa->get_output_partial_shape(0).size());
        if (gpu_sdpa) {
            if (!gpu_sdpa->get_input0_transpose_order().empty()) {
                order_q = gpu_sdpa->get_input0_transpose_order();
            }
            if (!gpu_sdpa->get_input1_transpose_order().empty()) {
                order_k = gpu_sdpa->get_input1_transpose_order();
            }
            if (!gpu_sdpa->get_input2_transpose_order().empty()) {
                order_v = gpu_sdpa->get_input2_transpose_order();
            }
            if (!gpu_sdpa->get_output_transpose_order().empty()) {
                order_output = gpu_sdpa->get_output_transpose_order();
            }
        }
        size_t input_q_output_idx = sdpa->get_input_source_output(0).get_index();
        size_t input_k_output_idx = sdpa->get_input_source_output(1).get_index();
        size_t input_v_output_idx = sdpa->get_input_source_output(2).get_index();

        auto process_transpose = [](const std::shared_ptr<Node>& transpose_node,
                                    const std::shared_ptr<Node>& transpose_order_const_node,
                                    std::vector<int64_t>& order,
                                    size_t& output_idx) {
            auto transpose_order_const = ov::as_type_ptr<ov::op::v0::Constant>(transpose_order_const_node);
            const auto transpose_order = transpose_order_const->cast_vector<int64_t>();

            // Allow any transposes without head_size dim position change
            if (transpose_order.back() != static_cast<int64_t>(transpose_order.size() - 1)) {
                return false;
            }

            if (order.size() != transpose_order.size()) {
                return false;
            }

            // composed[i] = transpose_order[order[i]]: keep the order already set on the SDPA
            std::vector<int64_t> composed(order.size());
            for (size_t i = 0; i < order.size(); ++i) {
                if (order[i] < 0 || static_cast<size_t>(order[i]) >= transpose_order.size()) {
                    return false;
                }
                composed[i] = transpose_order[static_cast<size_t>(order[i])];
            }
            order = composed;

            auto transpose = ov::as_type_ptr<ov::op::v1::Transpose>(transpose_node);
            output_idx = transpose->get_input_source_output(0).get_index();

            return true;
        };

        bool can_fuse_transposes = true;
        if (pattern_map.count(transpose_q_m) > 0) {
            can_fuse_transposes &= process_transpose(pattern_map.at(transpose_q_m).get_node_shared_ptr(),
                                                     pattern_map.at(transpose_q_order_m).get_node_shared_ptr(),
                                                     order_q,
                                                     input_q_output_idx);
        }

        if (pattern_map.count(transpose_k_m) > 0) {
            can_fuse_transposes &= process_transpose(pattern_map.at(transpose_k_m).get_node_shared_ptr(),
                                                     pattern_map.at(transpose_k_order_m).get_node_shared_ptr(),
                                                     order_k,
                                                     input_k_output_idx);
        }

        if (pattern_map.count(transpose_v_m) > 0) {
            can_fuse_transposes &= process_transpose(pattern_map.at(transpose_v_m).get_node_shared_ptr(),
                                                     pattern_map.at(transpose_v_order_m).get_node_shared_ptr(),
                                                     order_v,
                                                     input_v_output_idx);
        }

        if (!can_fuse_transposes) {
            return false;
        }

        auto input_q = ov::Output<Node>(pattern_map.at(input_q_m).get_node_shared_ptr(), input_q_output_idx);
        auto input_k = ov::Output<Node>(pattern_map.at(input_k_m).get_node_shared_ptr(), input_k_output_idx);
        auto input_v = ov::Output<Node>(pattern_map.at(input_v_m).get_node_shared_ptr(), input_v_output_idx);

        OutputVector inputs;
        inputs.push_back(ov::Output<Node>(pattern_map.at(input_q_m).get_node_shared_ptr(), input_q_output_idx));
        inputs.push_back(ov::Output<Node>(pattern_map.at(input_k_m).get_node_shared_ptr(), input_k_output_idx));
        inputs.push_back(ov::Output<Node>(pattern_map.at(input_v_m).get_node_shared_ptr(), input_v_output_idx));

        if (pattern_map.find(sdpa_with_attn_mask_m) != pattern_map.end()) {
            inputs.push_back(sdpa->get_input_source_output(3));
        } else if (pattern_map.find(sdpa_with_attn_mask_and_scale_m) != pattern_map.end()) {
            inputs.push_back(sdpa->get_input_source_output(3));
            inputs.push_back(sdpa->get_input_source_output(4));
        }

        auto sdpa_new =
            std::make_shared<op::SDPA>(inputs,
                                       sdpa->get_causal(),
                                       order_q,
                                       order_k,
                                       order_v,
                                       order_output,
                                       output_type,
                                       causal_mask_alignment,
                                       gpu_sdpa ? gpu_sdpa->get_sliding_window_size() : 0);

        sdpa_new->set_friendly_name(sdpa->get_friendly_name());
        ov::copy_runtime_info(m.get_matched_nodes(), sdpa_new);
        ov::replace_node(sdpa, sdpa_new);
        return true;
    };

    auto m = std::make_shared<ov::pass::pattern::Matcher>(sdpa_m, "TransposeSDPAMatcher");
    this->register_matcher(m, callback);
}

TransposeMatMulMatcher::TransposeMatMulMatcher(bool supports_immad) {
    auto not_transpose = [](const ov::Output<ov::Node>& output) -> bool {
        return ov::as_type_ptr<ov::op::v1::Transpose>(output.get_node_shared_ptr()) == nullptr && output.get_element_type().is_real();
    };

    auto transpose_predicate = [supports_immad](const ov::Output<ov::Node>& output) -> bool {
        return has_optimized_version(output, supports_immad);
    };

    // Don't convert MatMul -> Gemm if no transpose input found as
    // CreateMatMulOp factory can now insert extra transpose which improves the performance
    auto matmul_predicate = [](const ov::Output<ov::Node>& output) -> bool {
        auto* node = output.get_node();
        if (node->is_dynamic()) {
            return true;
        }

        for (size_t i = 0; i < node->get_input_size(); i++) {
            if (ov::is_type<ov::op::v1::Transpose>(node->get_input_node_ptr(i))) {
                return true;
            }
        }

        return false;
    };

    auto input_a_m = any_input(not_transpose);
    auto input_b_m = any_input(not_transpose);
    auto transpose_a_order_m = wrap_type<ov::op::v0::Constant>(consumers_count(1));
    auto transpose_b_order_m = wrap_type<ov::op::v0::Constant>(consumers_count(1));
    auto transpose_a_m = wrap_type<ov::op::v1::Transpose>({input_a_m, transpose_a_order_m}, transpose_predicate);
    auto transpose_b_m = wrap_type<ov::op::v1::Transpose>({input_b_m, transpose_b_order_m}, transpose_predicate);

    auto matmul_in_a = std::make_shared<Or>(OutputVector{input_a_m, transpose_a_m});
    auto matmul_in_b = std::make_shared<Or>(OutputVector{input_b_m, transpose_b_m});

    auto matmul_m = wrap_type<ov::op::v0::MatMul>({matmul_in_a, matmul_in_b}, matmul_predicate);

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();

        auto matmul = ov::as_type_ptr<ov::op::v0::MatMul>(pattern_map.at(matmul_m).get_node_shared_ptr());
        if (!matmul || transformation_callback(matmul)) {
            return false;
        }

        auto users = matmul->get_output_target_inputs(0);
        if (users.size() == 1 && ov::as_type<ov::op::v1::Transpose>(users.begin()->get_node()) != nullptr) {
            return false;
        }

        auto order_a = op::Gemm::default_order(matmul->get_input_partial_shape(0).size());
        auto order_b = op::Gemm::default_order(matmul->get_input_partial_shape(1).size());
        auto order_c = op::Gemm::default_order(matmul->get_output_partial_shape(0).size());
        size_t input_a_output_idx = matmul->get_input_source_output(0).get_index();
        size_t input_b_output_idx = matmul->get_input_source_output(1).get_index();

        if (pattern_map.count(transpose_a_m) > 0) {
            auto tranpose_a_order = ov::as_type_ptr<ov::op::v0::Constant>(pattern_map.at(transpose_a_order_m).get_node_shared_ptr());
            order_a = tranpose_a_order->cast_vector<int64_t>();
            auto tranpose_a = ov::as_type_ptr<ov::op::v1::Transpose>(pattern_map.at(transpose_a_m).get_node_shared_ptr());
            input_a_output_idx = tranpose_a->get_input_source_output(0).get_index();
        }
        if (matmul->get_transpose_a() && order_a.size() > 1) {
            std::swap(*(order_a.end() - 1), *(order_a.end() - 2));
        }
        if (pattern_map.count(transpose_b_m) > 0) {
            auto tranpose_b_order = ov::as_type_ptr<ov::op::v0::Constant>(pattern_map.at(transpose_b_order_m).get_node_shared_ptr());
            order_b = tranpose_b_order->cast_vector<int64_t>();
            auto tranpose_b = ov::as_type_ptr<ov::op::v1::Transpose>(pattern_map.at(transpose_b_m).get_node_shared_ptr());
            input_b_output_idx = tranpose_b->get_input_source_output(0).get_index();
        }
        if (matmul->get_transpose_b() && order_b.size() > 1) {
            std::swap(*(order_b.end() - 1), *(order_b.end() - 2));
        }

        auto input_a = ov::Output<Node>(pattern_map.at(input_a_m).get_node_shared_ptr(), input_a_output_idx);
        auto input_b = ov::Output<Node>(pattern_map.at(input_b_m).get_node_shared_ptr(), input_b_output_idx);

        auto gemm = std::make_shared<op::Gemm>(input_a, input_b, order_a, order_b, order_c);
        gemm->set_friendly_name(matmul->get_friendly_name());
        ov::copy_runtime_info(m.get_matched_nodes(), gemm);
        ov::replace_node(matmul, gemm);
        return true;
    };

    auto m = std::make_shared<ov::pass::pattern::Matcher>(matmul_m, "TransposeMatMulMatcher");
    this->register_matcher(m, callback);
}

TransposeMatMulTransposeMatcher::TransposeMatMulTransposeMatcher(bool supports_immad) {
    auto not_transpose = [](const ov::Output<ov::Node>& output) -> bool {
        return ov::as_type_ptr<ov::op::v1::Transpose>(output.get_node_shared_ptr()) == nullptr && output.get_element_type().is_real();
    };
    auto input_transpose_predicate = [supports_immad](const ov::Output<ov::Node>& output) -> bool {
        return has_optimized_version(output, supports_immad, false);
    };
    auto output_transpose_predicate = [supports_immad](const ov::Output<ov::Node>& output) -> bool {
        return has_optimized_version(output, supports_immad, true);
    };
    auto input_a_m = any_input(not_transpose);
    auto input_b_m = any_input(not_transpose);
    auto transpose_a_order_m = wrap_type<ov::op::v0::Constant>(consumers_count(1));
    auto transpose_b_order_m = wrap_type<ov::op::v0::Constant>(consumers_count(1));
    auto transpose_a_m = wrap_type<ov::op::v1::Transpose>({input_a_m, transpose_a_order_m}, input_transpose_predicate);
    auto transpose_b_m = wrap_type<ov::op::v1::Transpose>({input_b_m, transpose_b_order_m}, input_transpose_predicate);

    auto matmul_in_a = std::make_shared<Or>(OutputVector{input_a_m, transpose_a_m});
    auto matmul_in_b = std::make_shared<Or>(OutputVector{input_b_m, transpose_b_m});

    auto matmul_m = wrap_type<ov::op::v0::MatMul>({matmul_in_a, matmul_in_b}, consumers_count(1));
    auto transpose_c_order_m = wrap_type<ov::op::v0::Constant>(consumers_count(1));
    auto transpose_c_m = wrap_type<ov::op::v1::Transpose>({matmul_m, transpose_c_order_m}, output_transpose_predicate);

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();

        auto matmul = ov::as_type_ptr<ov::op::v0::MatMul>(pattern_map.at(matmul_m).get_node_shared_ptr());
        if (!matmul || transformation_callback(matmul)) {
            return false;
        }

        auto tranpose_c_order = ov::as_type_ptr<ov::op::v0::Constant>(pattern_map.at(transpose_c_order_m).get_node_shared_ptr());
        auto order_a = op::Gemm::default_order(matmul->get_input_partial_shape(0).size());
        auto order_b = op::Gemm::default_order(matmul->get_input_partial_shape(1).size());
        auto order_c = tranpose_c_order->cast_vector<int64_t>();
        size_t input_a_output_idx = matmul->get_input_source_output(0).get_index();
        size_t input_b_output_idx = matmul->get_input_source_output(1).get_index();

        if (pattern_map.count(transpose_a_m) > 0) {
            auto tranpose_a_order = ov::as_type_ptr<ov::op::v0::Constant>(pattern_map.at(transpose_a_order_m).get_node_shared_ptr());
            order_a = tranpose_a_order->cast_vector<int64_t>();
            auto tranpose_a = ov::as_type_ptr<ov::op::v1::Transpose>(pattern_map.at(transpose_a_m).get_node_shared_ptr());
            input_a_output_idx = tranpose_a->get_input_source_output(0).get_index();
        }
        if (matmul->get_transpose_a() && order_a.size() > 1) {
            std::swap(*(order_a.end() - 1), *(order_a.end() - 2));
        }
        if (pattern_map.count(transpose_b_m) > 0) {
            auto tranpose_b_order = ov::as_type_ptr<ov::op::v0::Constant>(pattern_map.at(transpose_b_order_m).get_node_shared_ptr());
            order_b = tranpose_b_order->cast_vector<int64_t>();
            auto tranpose_b = ov::as_type_ptr<ov::op::v1::Transpose>(pattern_map.at(transpose_b_m).get_node_shared_ptr());
            input_b_output_idx = tranpose_b->get_input_source_output(0).get_index();
        }
        if (matmul->get_transpose_b() && order_b.size() > 1) {
            std::swap(*(order_b.end() - 1), *(order_b.end() - 2));
        }

        auto input_a = ov::Output<Node>(pattern_map.at(input_a_m).get_node_shared_ptr(), input_a_output_idx);
        auto input_b = ov::Output<Node>(pattern_map.at(input_b_m).get_node_shared_ptr(), input_b_output_idx);

        auto gemm = std::make_shared<op::Gemm>(input_a, input_b, order_a, order_b, order_c);
        gemm->set_friendly_name(m.get_match_root()->get_friendly_name());
        ov::copy_runtime_info(m.get_matched_nodes(), gemm);
        ov::replace_node(m.get_match_root(), gemm);
        return true;
    };

    auto m = std::make_shared<ov::pass::pattern::Matcher>(transpose_c_m, "TransposeMatMulTransposeMatcher");
    this->register_matcher(m, callback);
}

// TransposeSplitMatcher: Optimize Transpose+Split pattern from Qwen-VL Vision Merger
//
// Background:
// This pattern appears in Qwen-VL Vision Merger models (Qwen2-VL, Qwen2.5-VL, Qwen3-VL, etc.)
// where a combined QKV tensor
// with shape [-1, 3, num_head, head_size] needs to be split into separate Q, K, V tensors.
// The original framework uses Transpose to move the channel dimension to the front,
// then splits along that dimension.
//
// Original Pattern (from Qwen-VL Vision Merger):
//   Parameter[-1, 3, H, S] → Transpose[1,0,2,3] → [3, -1, H, S]
//     → Split(axis=0, num_splits=3) → 3x [1, -1, H, S]
//     → Reshape[0] → [-1, H, S] → RoPE → VLSDPA
//     → Reshape[1] → [-1, H, S] → RoPE ↗
//     → Reshape[2] → [-1, H, S] -------↗
//
// Optimized Pattern:
//   Parameter[-1, 3, H, S] → Split(axis=1, num_splits=3) → 3x [-1, 1, H, S]
//     → Reshape[0] → [-1, H, S] → RoPE → VLSDPA
//     → Reshape[1] → [-1, H, S] → RoPE ↗
//     → Reshape[2] → [-1, H, S] -------↗
//
// Benefits:
// - Eliminates unnecessary Transpose operation (saves memory bandwidth and kernel launch)
// - Produces functionally equivalent results: both patterns extract the same 3 slices
//   from the channel dimension, just with different intermediate shapes
// - Reshape operations following the Split automatically adapt to the new input shape
//
// Applicability:
// - Input shape: [-1, C, H, S] where C is strictly 3 (not dynamic)
// - Transpose order: [1, 0, 2, 3] (swaps first two dimensions only)
// - Split axis: 0 (after transpose, which corresponds to dim 1 before transpose)
// - num_splits: 3 (matching the channel count)
//
TransposeSplitMatcher::TransposeSplitMatcher() {
    // Pattern: Parameter[-1, 3, H, S] -> Transpose[3, -1, H, S] -> Split(axis=0) -> 3x[1, -1, H, S]
    // Optimize to: Parameter[-1, 3, H, S] -> Split(axis=1) -> 3x[-1, 1, H, S]

    auto input_m = any_input();
    auto transpose_order_m = wrap_type<ov::op::v0::Constant>(consumers_count(1));
    auto transpose_m = wrap_type<ov::op::v1::Transpose>({input_m, transpose_order_m});
    auto split_axis_m = wrap_type<ov::op::v0::Constant>();
    auto split_m = wrap_type<ov::op::v1::Split>({transpose_m, split_axis_m});

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();

        auto split = ov::as_type_ptr<ov::op::v1::Split>(pattern_map.at(split_m).get_node_shared_ptr());
        auto transpose = ov::as_type_ptr<ov::op::v1::Transpose>(pattern_map.at(transpose_m).get_node_shared_ptr());
        auto input_node = pattern_map.at(input_m).get_node_shared_ptr();

        if (!split || !transpose || transformation_callback(split)) {
            return false;
        }

        // Get transpose order
        auto transpose_order_const = ov::as_type_ptr<ov::op::v0::Constant>(pattern_map.at(transpose_order_m).get_node_shared_ptr());
        if (!transpose_order_const) {
            return false;
        }
        auto transpose_order = transpose_order_const->cast_vector<int64_t>();

        // Get split axis
        auto split_axis_const = ov::as_type_ptr<ov::op::v0::Constant>(pattern_map.at(split_axis_m).get_node_shared_ptr());
        if (!split_axis_const) {
            return false;
        }
        auto split_axis_vec = split_axis_const->cast_vector<int64_t>();
        if (split_axis_vec.size() != 1) {
            return false;
        }
        int64_t split_axis = split_axis_vec[0];

        // Get input shape
        auto input_pshape = input_node->get_output_partial_shape(0);
        if (input_pshape.rank().is_dynamic() || input_pshape.rank().get_length() != 4) {
            return false;
        }

        // Check conditions for the optimization:
        // 1. Input shape: [-1, 3, H, S] where dim[1] is strictly 3
        // 2. Transpose order: [1, 0, 2, 3] (swaps first two dimensions)
        // 3. Split axis: 0 (after transpose, splitting the "3" dimension)
        // 4. num_splits: 3

        // Condition 1: Check dim[1] is strictly 3
        if (input_pshape[1].is_dynamic() || input_pshape[1].get_length() != 3) {
            return false;
        }

        // Condition 2: Check transpose order is [1, 0, 2, 3]
        std::vector<int64_t> expected_transpose_order = {1, 0, 2, 3};
        if (transpose_order != expected_transpose_order) {
            return false;
        }

        // Condition 3: Check split axis is 0 (after transpose)
        if (split_axis != 0) {
            return false;
        }

        // Condition 4: Check num_splits is 3
        if (split->get_num_splits() != 3) {
            return false;
        }

        // Create new Split that operates directly on axis=1 of the input (before transpose)
        // This produces 3 outputs of shape [-1, 1, H, S] instead of [1, -1, H, S]
        auto new_split_axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {1});
        auto new_split = std::make_shared<ov::op::v1::Split>(input_node, new_split_axis, split->get_num_splits());
        ov::copy_runtime_info(m.get_matched_nodes(), new_split);
        ov::replace_node(split, new_split);
        return true;
    };

    auto matcher = std::make_shared<ov::pass::pattern::Matcher>(split_m, "TransposeSplitMatcher");
    this->register_matcher(matcher, callback);
}

TransposeRoPEMatcher::TransposeRoPEMatcher() {
    auto rope_m = wrap_type<ov::op::internal::RoPE>();

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](Matcher& m) {
        auto rope = ov::as_type_ptr<ov::op::internal::RoPE>(m.get_match_root());
        if (!rope || transformation_callback(rope) || rope->get_input_size() < 3) {
            return false;
        }

        const auto& config = rope->get_config();
        if (config.input_trans0213 || config.output_trans0213 ||
            config.is_qwen || config.is_chatglm || config.is_ltx_video ||
            config.support_2d_rope || config.support_3d_rope ||
            config.slice_start != 0 || config.slice_stop != 0 ||
            (config.head_size != 0 && config.head_size != config.rotary_ndims) ||
            (config.is_interleaved && config.gather_position_arg_id != 0)) {
            return false;
        }

        auto transpose = ov::as_type_ptr<ov::op::v1::Transpose>(rope->get_input_node_shared_ptr(0));
        if (!transpose || transpose->output(0).get_target_inputs().size() != 1) {
            return false;
        }

        const auto& in_pshape = transpose->get_input_partial_shape(0);
        if (in_pshape.rank().is_dynamic() || in_pshape.rank().get_length() != 4) {
            return false;
        }

        auto order_const = ov::as_type_ptr<ov::op::v0::Constant>(transpose->get_input_node_shared_ptr(1));
        if (!order_const) {
            return false;
        }
        const auto order = order_const->cast_vector<int64_t>();
        static const std::vector<int64_t> expected_order = {0, 2, 1, 3};
        if (order != expected_order) {
            return false;
        }

        ov::OutputVector inputs;
        inputs.reserve(rope->get_input_size());
        inputs.push_back(transpose->input_value(0));
        for (size_t i = 1; i < rope->get_input_size(); ++i) {
            inputs.push_back(rope->input_value(i));
        }

        auto new_config = config;
        new_config.input_trans0213 = true;

        auto new_rope = std::make_shared<ov::op::internal::RoPE>(inputs, new_config);
        new_rope->set_friendly_name(rope->get_friendly_name());
        ov::copy_runtime_info({transpose, rope}, new_rope);

        // Preserve non-RuntimeAttribute fused RMSNorm epsilon metadata attached by FuseRMSRoPE.
        const auto& old_rt_info = rope->get_rt_info();
        if (auto it = old_rt_info.find(fuse_rms_rope_epsilon_key); it != old_rt_info.end()) {
            new_rope->get_rt_info()[fuse_rms_rope_epsilon_key] = it->second;
        }

        ov::replace_node(rope, new_rope);
        return true;
    };

    auto matcher = std::make_shared<ov::pass::pattern::Matcher>(rope_m, "TransposeRoPEMatcher");
    this->register_matcher(matcher, callback);
}

PagedAttentionValueReshapeMatcher::PagedAttentionValueReshapeMatcher() {
    auto pa_m = wrap_type<ov::op::PagedAttentionExtension>();

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](Matcher& m) {
        auto pa = ov::as_type_ptr<ov::op::PagedAttentionExtension>(m.get_match_root());
        if (!pa || transformation_callback(pa) || pa->get_input_size() < 5) {
            return false;
        }

        // Determine expected 2D value feature dimension: kv_heads_num * v_head_size.
        int64_t v_hidden_size = -1;
        const auto& rt_info = pa->get_rt_info();
        const auto num_k_heads_it = rt_info.find("num_k_heads");
        const auto v_head_size_it = rt_info.find("v_head_size");
        if (num_k_heads_it != rt_info.end() && v_head_size_it != rt_info.end()) {
            const auto kv_heads = num_k_heads_it->second.as<int64_t>();
            const auto v_head = v_head_size_it->second.as<int64_t>();
            if (kv_heads > 0 && v_head > 0) {
                v_hidden_size = kv_heads * v_head;
            }
        } else if (pa->get_input_element_type(4).is_real()) {
            const auto& value_cache_ps = pa->get_input_partial_shape(4);
            if (value_cache_ps.rank().is_static() && value_cache_ps.rank().get_length() == 4 &&
                value_cache_ps[1].is_static() && value_cache_ps[3].is_static()) {
                v_hidden_size = value_cache_ps[1].get_length() * value_cache_ps[3].get_length();
            }
        }
        if (v_hidden_size <= 0 || v_hidden_size > std::numeric_limits<int32_t>::max()) {
            return false;
        }

        // Match value input (port 2): src([..., v_hidden_size]) -> Reshape1 -> Reshape2([0, -1]) -> PA.
        auto reshape2 = ov::as_type_ptr<ov::op::v1::Reshape>(pa->get_input_node_shared_ptr(2));
        if (!reshape2 || reshape2->output(0).get_target_inputs().size() != 1) {
            return false;
        }

        auto reshape1 = ov::as_type_ptr<ov::op::v1::Reshape>(reshape2->get_input_node_shared_ptr(0));
        if (!reshape1 || reshape1->output(0).get_target_inputs().size() != 1) {
            return false;
        }

        auto pattern2_const = ov::as_type_ptr<ov::op::v0::Constant>(reshape2->get_input_node_shared_ptr(1));
        if (!pattern2_const) {
            return false;
        }
        const auto pattern2 = pattern2_const->cast_vector<int64_t>();
        const bool is_zero_neg1 = pattern2.size() == 2 && pattern2[0] == 0 && pattern2[1] == -1 && reshape2->get_special_zero();
        const bool is_neg1_vdim = pattern2.size() == 2 && pattern2[0] == -1 && pattern2[1] == v_hidden_size;
        if (!is_zero_neg1 && !is_neg1_vdim) {
            return false;
        }

        const auto& out_ps = reshape2->get_output_partial_shape(0);
        if (out_ps.rank().is_dynamic() || out_ps.rank().get_length() != 2) {
            return false;
        }
        if (out_ps[1].is_static() && out_ps[1].get_length() != v_hidden_size) {
            return false;
        }

        const auto src = reshape1->input_value(0);
        const auto& src_ps = src.get_partial_shape();
        if (src_ps.rank().is_dynamic() || src_ps.rank().get_length() < 3) {
            return false;
        }
        const auto& src_last_dim = src_ps[src_ps.rank().get_length() - 1];
        if (src_last_dim.is_dynamic() || src_last_dim.get_length() != v_hidden_size) {
            return false;
        }

        auto new_pattern = ov::op::v0::Constant::create(ov::element::i32,
                                                        ov::Shape{2},
                                                        std::vector<int32_t>{-1, static_cast<int32_t>(v_hidden_size)});
        auto new_reshape = std::make_shared<ov::op::v1::Reshape>(src, new_pattern, false);
        new_reshape->set_friendly_name(reshape2->get_friendly_name());
        ov::copy_runtime_info({reshape1, reshape2}, new_reshape);
        ov::replace_node(reshape2, new_reshape);
        return true;
    };

    auto matcher = std::make_shared<ov::pass::pattern::Matcher>(pa_m, "PagedAttentionValueReshapeMatcher");
    this->register_matcher(matcher, callback);
}

}  // namespace ov::intel_gpu