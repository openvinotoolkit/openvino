// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "llm_moe.hpp"

#include <algorithm>
#include <memory>
#include <unordered_map>
#include <vector>

#include "../logging.hpp"
#include "moe_topology.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/moe.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/pass/validate.hpp"
#include "ov_ops/gather_matmul.hpp"
#include "ov_ops/gather_matmul_compressed.hpp"
#include "ov_ops/moe_compressed.hpp"
#include "transformations/common_optimizations/convert_tiled_moe_block_to_gather_matmuls.hpp"
#include "transformations/common_optimizations/moe_op_fusion.hpp"
#include "transformations/op_conversions/convert_gather_matmul_to_compressed.hpp"
#include "transformations/op_conversions/convert_slice_to_strided_slice.hpp"

namespace {

// The fusion re-creates weight Constants as buffer-sharing reshapes without their weightless cache
// attribute, which makes NPUW deep-copy every one of them. Same buffer means same file offset, so
// put the attribute back on Constants which share a buffer with an original one.
struct OriginalWeightAttr {
    ov::WeightlessCacheAttribute attr;
    std::size_t byte_size;
};

std::unordered_map<const void*, OriginalWeightAttr> collect_weightless_attrs(const std::shared_ptr<ov::Model>& model) {
    std::unordered_map<const void*, OriginalWeightAttr> attrs;
    for (const auto& op : model->get_ops()) {
        auto c = ov::as_type_ptr<ov::op::v0::Constant>(op);
        if (!c) {
            continue;
        }
        const auto& rt_info = c->get_rt_info();
        auto it = rt_info.find(ov::WeightlessCacheAttribute::get_type_info_static());
        if (it != rt_info.end()) {
            attrs.emplace(c->get_data_ptr(),
                          OriginalWeightAttr{it->second.as<ov::WeightlessCacheAttribute>(), c->get_byte_size()});
        }
    }
    return attrs;
}

void restore_weightless_attrs(const std::shared_ptr<ov::Model>& model,
                              const std::unordered_map<const void*, OriginalWeightAttr>& attrs) {
    for (const auto& op : model->get_ops()) {
        auto c = ov::as_type_ptr<ov::op::v0::Constant>(op);
        if (!c) {
            continue;
        }
        auto& rt_info = c->get_rt_info();
        if (rt_info.count(ov::WeightlessCacheAttribute::get_type_info_static())) {
            continue;
        }
        auto it = attrs.find(c->get_data_ptr());
        if (it != attrs.end() && it->second.byte_size == c->get_byte_size()) {
            rt_info[ov::WeightlessCacheAttribute::get_type_info_static()] = it->second.attr;
        }
    }
}

bool is_single_axis(const ov::Output<ov::Node>& value, int64_t rank, int64_t expected) {
    const auto constant = ov::util::get_constant_from_source(value);
    if (constant == nullptr || !constant->get_element_type().is_integral_number()) {
        return false;
    }
    const auto axes = constant->cast_vector<int64_t>();
    return axes.size() == 1 && axes[0] >= -rank && axes[0] < rank &&
           ov::util::normalize_axis(axes[0], rank) == expected;
}

bool is_routing_unsqueeze(const ov::Output<ov::Node>& value) {
    const auto op = ov::as_type_ptr<ov::op::v0::Unsqueeze>(value.get_node_shared_ptr());
    return op != nullptr && op->get_input_partial_shape(0).rank() == ov::Rank(2) &&
           is_single_axis(op->input_value(1), 3, 2);
}

bool is_expert_reduction(const ov::Output<ov::Node>& value) {
    const auto op = ov::as_type_ptr<ov::op::v1::ReduceSum>(value.get_node_shared_ptr());
    return op != nullptr && op->get_input_partial_shape(0).rank() == ov::Rank(3) &&
           is_single_axis(op->input_value(1), 3, 0);
}

bool has_zero_bias(const ov::Output<ov::Node>& bias) {
    if (bias.get_element_type() == ov::element::dynamic) {
        return bias.get_partial_shape().is_static() && bias.get_shape() == ov::Shape{0};
    }
    const auto constant = ov::util::get_constant_from_source(bias);
    if (constant == nullptr) {
        return false;
    }
    const auto values = constant->cast_vector<double>();
    return !values.empty() && std::all_of(values.begin(), values.end(), [](double value) {
        return value == 0.0;
    });
}

void prepare_moe_fusion(const std::shared_ptr<ov::Model>& model) {
    ov::pass::SliceToStridedSlice convert_slice(false);
    for (const auto& node : model->get_ops()) {
        const auto gather = ov::as_type_ptr<ov::op::internal::GatherMatmul>(node);
        if (gather == nullptr) {
            continue;
        }
        OPENVINO_ASSERT(has_zero_bias(gather->input_value(3)),
                        "MoE hint FUSED supports only three-GEMM experts without bias.");

        for (const auto& target : gather->output(0).get_target_inputs()) {
            const auto multiply = ov::as_type_ptr<ov::op::v1::Multiply>(target.get_node()->shared_from_this());
            if (multiply == nullptr) {
                continue;
            }
            const auto unsqueeze = ov::as_type_ptr<ov::op::v0::Unsqueeze>(
                multiply->get_input_node_shared_ptr(target.get_index() == 0 ? 1 : 0));
            if (unsqueeze == nullptr) {
                continue;
            }
            const auto transpose = ov::as_type_ptr<ov::op::v1::Transpose>(unsqueeze->get_input_node_shared_ptr(0));
            const auto users = multiply->output(0).get_target_inputs();
            if (transpose == nullptr || users.size() != 1) {
                continue;
            }
            const auto reduce = ov::as_type_ptr<ov::op::v1::ReduceSum>(users.begin()->get_node()->shared_from_this());
            if (reduce == nullptr || reduce->get_keep_dims()) {
                continue;
            }
            const auto order = ov::util::get_constant_from_source(transpose->input_value(1));
            OPENVINO_ASSERT(transpose->get_input_partial_shape(0).rank() == ov::Rank(2) && order != nullptr &&
                                order->get_element_type().is_integral_number() &&
                                order->cast_vector<int64_t>() == std::vector<int64_t>({1, 0}) &&
                                is_routing_unsqueeze(unsqueeze->output(0)) && is_expert_reduction(reduce->output(0)),
                            "MoE hint FUSED: unsupported three-GEMM routing layout.");

            const auto slice = ov::as_type_ptr<ov::op::v8::Slice>(transpose->get_input_node_shared_ptr(0));
            if (slice != nullptr && slice->get_input_size() == 5) {
                // The shared matcher bypasses Slice; convert it to an equivalent StridedSlice first.
                OPENVINO_ASSERT(convert_slice.apply(slice),
                                "MoE hint FUSED: cannot preserve routing Slice '",
                                slice->get_friendly_name(),
                                "'.");
            }
        }
    }
}

void validate_moe_fused(const std::shared_ptr<ov::Model>& model) {
    const auto ops = model->get_ops();
    const ov::npuw::moe::BatchedMoEPattern pattern;
    bool has_fused_moe = false;
    for (const auto& op : ops) {
        if (const auto moe = ov::as_type_ptr<ov::op::internal::MOECompressed>(op)) {
            OPENVINO_ASSERT(moe->get_config().expert_type == ov::op::internal::MOE::Expert_type::GEMM3_SWIGLU,
                            "MoE hint FUSED supports only three-GEMM experts.");
            has_fused_moe = true;
            continue;
        }
        if (ov::is_type<ov::op::internal::GatherMatmul>(op) ||
            ov::is_type<ov::op::internal::GatherMatmulCompressed>(op) || ov::is_type<ov::op::internal::MOE>(op)) {
            OPENVINO_THROW("MoE hint FUSED: residual ",
                           op->get_type_name(),
                           " node '",
                           op->get_friendly_name(),
                           "' remains after fusion; only three-GEMM experts can be fused.");
        }
        if (pattern.match(op) || pattern.has_expert_candidate(op)) {
            OPENVINO_THROW("MoE hint FUSED: unfused expert block '",
                           op->get_friendly_name(),
                           "' remains; only supported three-GEMM experts can be fused.");
        }
    }
    if (!has_fused_moe) {
        OPENVINO_THROW("MoE hint FUSED: no three-GEMM expert block was fused into a MOECompressed op.");
    }
}

}  // namespace

namespace ov::npuw::moe {

void apply_moe_fusion(const std::shared_ptr<ov::Model>& model) {
    LOG_INFO("Fusing MoE expert subgraphs into MOECompressed ops (MoEHint::FUSED)");
    const std::vector<ov::element::Type> supported_weights_types{ov::element::u4,
                                                                 ov::element::i4,
                                                                 ov::element::nf4,
                                                                 ov::element::u8,
                                                                 ov::element::i8};
    const std::vector<ov::element::Type> supported_activation_types{ov::element::f32, ov::element::f16};

    const auto original_attrs = collect_weightless_attrs(model);

    ov::pass::Manager manager("NPUW:MoEFusion");
    manager.register_pass<ov::pass::ConvertTiledMoeBlockToGatherMatmuls>(supported_weights_types);
    manager.register_pass<ov::pass::Validate>();
    // MOECompressed is backend-agnostic; the selected backend validates its own
    // expert forms, precisions, dimensions, and group sizes during compilation.
    manager.register_pass<ov::pass::ConvertGatherMatmulToGatherMatmulCompressed>(supported_activation_types,
                                                                                 supported_weights_types);
    manager.run_passes(model);
    prepare_moe_fusion(model);
    ov::pass::Manager fusion_manager("NPUW:MoEOpFusion");
    auto moe_fusion = fusion_manager.register_pass<ov::pass::GraphRewrite>();
    moe_fusion->add_matcher<ov::pass::Convert3GatherMatmulMoeBlockToMoeOp>(1);
    fusion_manager.register_pass<ov::pass::Validate>();
    fusion_manager.run_passes(model);
    validate_moe_fused(model);
    restore_weightless_attrs(model, original_attrs);
}

}  // namespace ov::npuw::moe
