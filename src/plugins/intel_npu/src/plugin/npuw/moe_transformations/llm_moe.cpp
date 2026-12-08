// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "llm_moe.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "../logging.hpp"
#include "../partitioning/patterns/fold_const.hpp"
#include "../partitioning/patterns/moe.hpp"
#include "apply_moe_device_routed_transforms.hpp"
#include "moe_topology.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/moe.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/pass/validate.hpp"
#include "openvino/util/common_util.hpp"
#include "ov_ops/gather_matmul.hpp"
#include "ov_ops/gather_matmul_compressed.hpp"
#include "ov_ops/moe_compressed.hpp"
#include "transformations/common_optimizations/convert_tiled_moe_block_to_gather_matmuls.hpp"
#include "transformations/common_optimizations/moe_op_fusion.hpp"
#include "transformations/common_optimizations/reshape_sequence_fusion.hpp"
#include "transformations/op_conversions/convert_gather_matmul_to_compressed.hpp"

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

std::optional<double> uniform_finite_constant(const std::shared_ptr<ov::op::v0::Constant>& constant) {
    if (constant == nullptr) {
        return std::nullopt;
    }
    const auto values = constant->cast_vector<double>();
    if (values.empty() || !std::isfinite(values.front()) ||
        !std::all_of(values.begin(), values.end(), [&](double value) {
            return value == values.front();
        })) {
        return std::nullopt;
    }
    return values.front();
}

std::optional<size_t> interleaved_lane(const std::shared_ptr<ov::op::v8::Slice>& slice) {
    if (slice == nullptr) {
        return std::nullopt;
    }
    const auto starts_node = ov::as_type_ptr<ov::op::v0::Constant>(slice->get_input_node_shared_ptr(1));
    const auto stops_node = ov::as_type_ptr<ov::op::v0::Constant>(slice->get_input_node_shared_ptr(2));
    const auto steps_node = ov::as_type_ptr<ov::op::v0::Constant>(slice->get_input_node_shared_ptr(3));
    const auto axes_node = ov::as_type_ptr<ov::op::v0::Constant>(slice->get_input_node_shared_ptr(4));
    if (starts_node == nullptr || stops_node == nullptr || steps_node == nullptr || axes_node == nullptr) {
        return std::nullopt;
    }

    const auto starts = starts_node->cast_vector<int64_t>();
    const auto stops = stops_node->cast_vector<int64_t>();
    const auto steps = steps_node->cast_vector<int64_t>();
    const auto axes = axes_node->cast_vector<int64_t>();
    if (starts.size() != stops.size() || starts.size() != steps.size() || starts.size() != axes.size()) {
        return std::nullopt;
    }

    const auto& input_shape = slice->get_input_partial_shape(0);
    const auto rank = input_shape.rank();
    if (rank.is_dynamic() || rank.get_length() != 3 || input_shape[2].is_dynamic() ||
        input_shape[2].get_length() <= 0 || input_shape[2].get_length() % 2 != 0) {
        return std::nullopt;
    }

    std::vector<bool> seen_axes(3, false);
    std::optional<size_t> lane;
    for (size_t i = 0; i < axes.size(); ++i) {
        if (axes[i] < -rank.get_length() || axes[i] >= rank.get_length()) {
            return std::nullopt;
        }
        const auto axis = ov::util::normalize_axis(axes[i], rank.get_length());
        if (seen_axes[axis]) {
            return std::nullopt;
        }
        seen_axes[axis] = true;
        if (axis != 2) {
            const auto max_length = input_shape[axis].get_max_length();
            if (starts[i] != 0 || steps[i] != 1 || stops[i] < 0 ||
                (max_length < 0 ? stops[i] != std::numeric_limits<int64_t>::max() : stops[i] < max_length)) {
                return std::nullopt;
            }
            continue;
        }
        if (lane.has_value() || steps[i] != 2 || starts[i] < 0 || starts[i] > 1) {
            return std::nullopt;
        }
        // A half-open stop need only include the last element of this lane.
        if (stops[i] < input_shape[2].get_length() - 1 + starts[i]) {
            return std::nullopt;
        }
        lane = static_cast<size_t>(starts[i]);
    }
    return lane;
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

bool is_identity_routing_reshape(const ov::Output<ov::Node>& value) {
    const auto reshape = ov::as_type_ptr<ov::op::v1::Reshape>(value.get_node_shared_ptr());
    if (reshape == nullptr) {
        return false;
    }
    const auto& input_shape = reshape->get_input_partial_shape(0);
    const auto& output_shape = reshape->get_output_partial_shape(0);
    if (input_shape.is_static() && output_shape.is_static() && input_shape == output_shape) {
        return true;
    }
    const auto shape = reshape->get_input_node_shared_ptr(1);
    if (const auto shape_of = ov::as_type_ptr<ov::op::v3::ShapeOf>(shape)) {
        return shape_of->input_value(0) == reshape->input_value(0);
    }
    if (const auto shape_of = ov::as_type_ptr<ov::op::v0::ShapeOf>(shape)) {
        return shape_of->input_value(0) == reshape->input_value(0);
    }
    return false;
}

std::shared_ptr<const ov::pass::Moe2GemmFusionPredicates> npuw_moe2_predicates() {
    auto predicates = std::make_shared<ov::pass::Moe2GemmFusionPredicates>();
    predicates->slice = [](const ov::Output<ov::Node>& value) {
        return interleaved_lane(ov::as_type_ptr<ov::op::v8::Slice>(value.get_node_shared_ptr())).has_value();
    };
    predicates->clamp = [](const ov::Output<ov::Node>& value) {
        const auto clamp = ov::as_type_ptr<ov::op::v0::Clamp>(value.get_node_shared_ptr());
        const auto min = clamp->get_min();
        const auto max = clamp->get_max();
        const float alpha = static_cast<float>(max);
        return std::isfinite(min) && std::isfinite(max) && max >= 0.0 && min == -max && std::isfinite(alpha) &&
               static_cast<double>(alpha) == max;
    };
    predicates->offset = [](const ov::Output<ov::Node>& value) {
        const auto offset = uniform_finite_constant(ov::as_type_ptr<ov::op::v0::Constant>(value.get_node_shared_ptr()));
        return offset && *offset == 1.0;
    };
    predicates->minimum = [](const ov::Output<ov::Node>& value) {
        return uniform_finite_constant(ov::as_type_ptr<ov::op::v0::Constant>(value.get_node_shared_ptr())).has_value();
    };
    predicates->beta = [](const ov::Output<ov::Node>& value) {
        const auto beta = uniform_finite_constant(ov::as_type_ptr<ov::op::v0::Constant>(value.get_node_shared_ptr()));
        if (!beta) {
            return false;
        }
        const float converted = static_cast<float>(*beta);
        return std::isfinite(converted) && static_cast<double>(converted) == *beta;
    };
    predicates->routing_reshape = is_identity_routing_reshape;
    predicates->routing_unsqueeze = is_routing_unsqueeze;
    predicates->reduction = is_expert_reduction;
    predicates->matched = [](const ov::pass::Moe2GemmFusionMatch& match) {
        const auto clamped_lane =
            interleaved_lane(ov::as_type_ptr<ov::op::v8::Slice>(match.clamped_slice.get_node_shared_ptr()));
        const auto swish_lane =
            interleaved_lane(ov::as_type_ptr<ov::op::v8::Slice>(match.swish_slice.get_node_shared_ptr()));
        const auto clamp = ov::as_type_ptr<ov::op::v0::Clamp>(match.clamp.get_node_shared_ptr());
        const auto minimum =
            uniform_finite_constant(ov::as_type_ptr<ov::op::v0::Constant>(match.minimum.get_node_shared_ptr()));
        if (!clamped_lane || !swish_lane || *clamped_lane == *swish_lane || !minimum || *minimum != clamp->get_max()) {
            return false;
        }
        if (match.compressed) {
            const bool gate_has_zp = match.gate_up_zero_point.get_element_type() != ov::element::dynamic;
            const bool down_has_zp = match.down_zero_point.get_element_type() != ov::element::dynamic;
            if (gate_has_zp != down_has_zp) {
                LOG_DEBUG("Skipping two-GEMM MoE fusion: inconsistent zero-point presence");
                return false;
            }
        }
        return true;
    };
    return predicates;
}

std::shared_ptr<const ov::pass::Moe3GemmFusionPredicates> npuw_moe3_predicates() {
    auto predicates = std::make_shared<ov::pass::Moe3GemmFusionPredicates>();
    predicates->preserve_routing_slice = true;
    predicates->routing_transpose = [](const ov::Output<ov::Node>& value) {
        const auto transpose = ov::as_type_ptr<ov::op::v1::Transpose>(value.get_node_shared_ptr());
        if (transpose == nullptr || transpose->get_input_partial_shape(0).rank() != ov::Rank(2)) {
            return false;
        }
        const auto order = ov::util::get_constant_from_source(transpose->input_value(1));
        return order != nullptr && order->get_element_type().is_integral_number() &&
               order->cast_vector<int64_t>() == std::vector<int64_t>{1, 0};
    };
    predicates->routing_unsqueeze = is_routing_unsqueeze;
    predicates->reduction = is_expert_reduction;
    predicates->bias = [](const ov::Output<ov::Node>& value) {
        if (value.get_element_type() == ov::element::dynamic) {
            const auto& shape = value.get_partial_shape();
            return shape.is_static() && shape.to_shape() == ov::Shape{0};
        }
        const auto constant = ov::util::get_constant_from_source(value);
        if (constant == nullptr) {
            return false;
        }
        const auto values = constant->cast_vector<double>();
        return !values.empty() && std::all_of(values.begin(), values.end(), [](double value) {
            return value == 0.0;
        });
    };
    return predicates;
}

bool is_moe_output_reshape(const std::shared_ptr<const ov::Node>& root) {
    if (!ov::is_type<ov::op::v1::Reshape>(root)) {
        return false;
    }
    auto source = root->get_input_node_shared_ptr(0);
    while (ov::is_type<ov::op::v1::Reshape>(source) || ov::is_type<ov::op::v0::Convert>(source)) {
        source = source->get_input_node_shared_ptr(0);
    }
    return ov::is_type<ov::op::internal::MOECompressed>(source);
}

void validate_moe_fused(const std::shared_ptr<ov::Model>& model) {
    const auto ops = model->get_ops();
    bool has_fused_moe = false;
    for (const auto& op : ops) {
        if (ov::is_type<ov::op::internal::MOECompressed>(op)) {
            has_fused_moe = true;
            continue;
        }
        if (ov::is_type<ov::op::internal::GatherMatmul>(op) ||
            ov::is_type<ov::op::internal::GatherMatmulCompressed>(op) || ov::is_type<ov::op::internal::MOE>(op)) {
            OPENVINO_THROW("MoE hint FUSED: residual ",
                           op->get_type_name(),
                           " node '",
                           op->get_friendly_name(),
                           "' remains after fusion; every expert block must lower to MOECompressed.");
        }
    }
    if (!has_fused_moe) {
        OPENVINO_THROW("MoE hint FUSED: no expert block was fused into a MOECompressed op.");
    }
}

}  // namespace

namespace ov::npuw::moe {

using ::intel_npu::npuw::llm::MoEHint;

bool is_moe_model(const std::shared_ptr<ov::Model>& model, bool allow_legacy_names) {
    const BatchedMoEPattern pattern;
    for (const auto& op : model->get_ops()) {
        if (pattern.match(op)) {
            LOG_INFO("Detected MoE model: supported batched expert topology");
            return true;
        }
        if (!allow_legacy_names && pattern.has_expert_candidate(op)) {
            LOG_INFO("Detected MoE model: routed batched expert candidate");
            return true;
        }
        if (!allow_legacy_names &&
            (ov::is_type<ov::op::internal::MOE>(op) || ov::is_type<ov::op::internal::GatherMatmul>(op))) {
            LOG_INFO("Detected MoE model: explicit expert operation");
            return true;
        }
        if (!allow_legacy_names) {
            continue;
        }
        const std::string& node_name = op->get_friendly_name();
        // Check for MoE-specific patterns:
        // - layers.*.mlp.router (router network for expert selection)
        // - layers.*.mlp.experts (expert networks)
        // Note: "expert" also matches "experts" (plural)
        if (node_name.find(ov::npuw::patterns::moe::MLP_ROUTER_NAME) != std::string::npos ||
            node_name.find(ov::npuw::patterns::moe::MLP_EXPERT_NAME) != std::string::npos) {
            LOG_INFO("Detected MoE model: found node with MoE pattern - " << node_name);
            return true;
        }
    }
    LOG_DEBUG("Non-MoE model detected: no supported topology or legacy router/expert names");
    return false;
}

namespace {

const char* stage_name(Stage stage) {
    return stage == Stage::PREFILL ? "PREFILL" : "GENERATE";
}

void config_host_routed(ov::AnyMap& stage_config, Stage stage) {
    LOG_INFO("MoE config for " << stage_name(stage) << " stage: HOST_ROUTED (host-side expert routing)");
    const ov::AnyMap expert_opts = {
        {"NPUW_ONLINE_PIPELINE", "REP"},
        {"NPUW_ONLINE_KEEP_BLOCK_SIZE", "4"},
        {"NPUW_UNFOLD_IREQS", "NO"},
    };
    for (const auto& [key, value] : expert_opts) {
        stage_config[key] = value;
    }
    // Keep isolated experts even below the generic repeated-block threshold.
    const auto keep_key = "NPUW_ONLINE_KEEP_BLOCKS_TAGGED";
    auto keep = stage_config.find(keep_key);
    if (keep == stage_config.end() || keep->second.as<std::string>().empty()) {
        stage_config[keep_key] = "expert";
    } else {
        const auto& value = keep->second.as<std::string>();
        const auto tags = ov::util::split(value);
        if (std::find(tags.begin(), tags.end(), "expert") == tags.end()) {
            keep->second = value + ",expert";
        }
    }
    // Append "MOE" to any existing preset (e.g. "ATTN") instead of overwriting it.
    auto isol_it = stage_config.find("NPUW_ONLINE_ISOLATE");
    if (isol_it != stage_config.end() && !isol_it->second.as<std::string>().empty()) {
        isol_it->second = isol_it->second.as<std::string>() + ",MOE";
        LOG_INFO("MoE config: appended MOE to NPUW_ONLINE_ISOLATE -> " << isol_it->second.as<std::string>());
    } else {
        stage_config["NPUW_ONLINE_ISOLATE"] = "MOE";
    }
}

void config_device_routed(ov::AnyMap& stage_config, Stage stage) {
    if (stage == Stage::PREFILL) {
        OPENVINO_THROW("MoE DEVICE_ROUTED is not supported for PREFILL stage. "
                       "DEVICE_ROUTED mode uses in-graph gather-based expert selection which is only "
                       "optimized for GENERATE stage. Please use HOST_ROUTED or DENSE for PREFILL.");
    }
    stage_config["NPUW_UNFOLD_IREQS"] = "YES";
}

void config_dense(ov::AnyMap& stage_config, Stage stage) {
    LOG_INFO("MoE config for " << stage_name(stage) << " stage: DENSE (all experts active)");
    // DENSE mode requires CPU-only device due to extremely long NPU compilation time and high resource consumption
    auto npuw_devices = stage_config.count("NPUW_DEVICES") ? stage_config.at("NPUW_DEVICES").as<std::string>() : "NPU";
    OPENVINO_ASSERT(npuw_devices == "CPU",
                    "MoE DENSE mode requires CPU-only device (NPUW_DEVICES must be 'CPU'). "
                    "DENSE activates all experts simultaneously, causing extremely long NPU compilation time. "
                    "Please set NPUW_DEVICES to 'CPU'.");
}

void config_fused(ov::AnyMap& stage_config, Stage stage) {
    // The expert subgraph was already collapsed into a single MOECompressed op earlier
    // (see apply_moe_fusion), so no per-expert partitioning hints are needed here.
    LOG_INFO("MoE config for " << stage_name(stage)
                               << " stage: FUSED (single MOECompressed op, device dynamic-sparse kernel)");
    // The merged stage config includes root NPUW options and stage-specific overrides, unlike the LLM config.
    const auto acc_check = stage_config.find(std::string(::intel_npu::NPUW_ACC_CHECK::key()));
    if (acc_check != stage_config.end()) {
        auto options = std::make_shared<::intel_npu::OptionsDesc>();
        options->add<::intel_npu::NPUW_ACC_CHECK>();
        ::intel_npu::Config config(options);
        config.update(::intel_npu::NPUW_ACC_CHECK::key(), acc_check->second);
        OPENVINO_ASSERT(!config.get<::intel_npu::NPUW_ACC_CHECK>(),
                        "NPUW_ACC_CHECK is not supported with MoE hint FUSED (",
                        stage_name(stage),
                        " stage): the reference device cannot run the fused MOECompressed op. "
                        "Disable NPUW_ACC_CHECK or use HOST_ROUTED or DEVICE_ROUTED.");
    }
    if (stage == Stage::GENERATE) {
        stage_config["NPUW_UNFOLD_IREQS"] = "YES";
    }
}

}  // namespace

void apply_moe_config(ov::AnyMap& stage_config, MoEHint moe_hint, Stage stage) {
    switch (moe_hint) {
    case MoEHint::HOST_ROUTED:
        config_host_routed(stage_config, stage);
        return;
    case MoEHint::DEVICE_ROUTED:
        config_device_routed(stage_config, stage);
        return;
    case MoEHint::DENSE:
        config_dense(stage_config, stage);
        return;
    case MoEHint::FUSED:
        config_fused(stage_config, stage);
        return;
    }
    OPENVINO_THROW("Unknown MoE hint for ", stage_name(stage), " stage");
}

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
    manager.get_pass_config()->set_callback<ov::pass::ReshapeSequenceFusion>(
        [](const std::shared_ptr<const ov::Node>& root) {
            return !is_moe_output_reshape(root);
        });
    auto moe_fusion = manager.register_pass<ov::pass::GraphRewrite>();
    moe_fusion->set_name("NPUW::MoeOpFusion");
    moe_fusion->add_matcher<ov::pass::Convert2GatherMatmulMoeBlockToMoeOp>(npuw_moe2_predicates());
    // Let the selected backend decide which group sizes are supported.
    moe_fusion->add_matcher<ov::pass::Convert3GatherMatmulMoeBlockToMoeOp>(1, npuw_moe3_predicates());
    manager.register_pass<ov::pass::ReshapeSequenceFusion>(false, true);
    manager.register_pass<ov::pass::Validate>();
    manager.run_passes(model);
    validate_moe_fused(model);
    restore_weightless_attrs(model, original_attrs);
}

bool can_device_route_model(const std::shared_ptr<ov::Model>& model) {
    bool found = false;
    const BatchedMoEPattern pattern;
    for (const auto& node : model->get_ordered_ops()) {
        if (!ov::is_type<ov::op::v1::ReduceSum>(node)) {
            continue;
        }
        ov::pass::pattern::Matcher matcher(pattern.root(), "LLMMoEDeviceEligibility");
        if (matcher.match(node)) {
            const auto topology = pattern.extract(matcher);
            if (!topology || !can_device_route(*topology)) {
                return false;
            }
            found = true;
        }
    }
    return found;
}

void fuse_requested_stages(const ::intel_npu::Config& cfg,
                           const std::shared_ptr<ov::Model>& prefill_model,
                           const std::shared_ptr<ov::Model>& generate_model) {
    const auto prefill_hint = cfg.get<::intel_npu::NPUW_LLM_PREFILL_MOE_HINT>();
    const auto generate_hint = cfg.get<::intel_npu::NPUW_LLM_GENERATE_MOE_HINT>();
    // PREFILL and GENERATE hints are independent, so each stage is fused (or not) on its own.
    if (prefill_hint == MoEHint::FUSED) {
        apply_moe_fusion(prefill_model);
    }
    if (generate_hint == MoEHint::FUSED) {
        apply_moe_fusion(generate_model);
    }
}

void configure_static_stages(::intel_npu::Config& cfg,
                             bool allow_auto_device_routed,
                             const std::shared_ptr<ov::Model>& prefill_model,
                             const std::vector<std::shared_ptr<ov::Model>>& generate_variants,
                             ov::AnyMap& prefill_config,
                             ov::AnyMap& generate_config) {
    // 1. Fold shape-compute chains (ShapeOf->Gather->Concat etc.) before online partitioning runs
    // pattern matching (e.g. GPTOSSRouter). Needs static shapes so ShapeOf bounds are resolvable.
    ov::npuw::patterns::util::FoldShapeComputeChain().run_on_model(prefill_model);
    for (const auto& variant : generate_variants) {
        ov::npuw::patterns::util::FoldShapeComputeChain().run_on_model(variant);
    }

    // 2. Resolve the per-stage hints. DEVICE_ROUTED may be picked for GENERATE automatically.
    const auto prefill_hint = cfg.get<::intel_npu::NPUW_LLM_PREFILL_MOE_HINT>();
    auto generate_hint = cfg.get<::intel_npu::NPUW_LLM_GENERATE_MOE_HINT>();
    if (allow_auto_device_routed && !generate_variants.empty() &&
        std::all_of(generate_variants.begin(), generate_variants.end(), can_device_route_model)) {
        generate_hint = MoEHint::DEVICE_ROUTED;
        cfg.update({{"NPUW_LLM_GENERATE_MOE_HINT", "DEVICE_ROUTED"}});
    }

    // 3. Apply each stage's config.
    apply_moe_config(prefill_config, prefill_hint, Stage::PREFILL);
    apply_moe_config(generate_config, generate_hint, Stage::GENERATE);

    // 4. DEVICE_ROUTED also rewrites the generate models (PREFILL does not support it).
    if (generate_hint == MoEHint::DEVICE_ROUTED) {
        for (const auto& variant : generate_variants) {
            ov::npuw::ApplyMoEDeviceRoutedTransforms().run_on_model(variant);
        }
    }
}

}  // namespace ov::npuw::moe
