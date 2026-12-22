// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "llm_moe.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "../logging.hpp"
#include "../partitioning/patterns/fold_const.hpp"
#include "../partitioning/patterns/moe.hpp"
#include "apply_moe_device_routed_transforms.hpp"
#include "intel_npu/config/npuw.hpp"
#include "intel_npu/npu_private_properties.hpp"
#include "moe_topology.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/moe.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/validate.hpp"
#include "openvino/runtime/intel_npu/properties.hpp"
#include "openvino/util/common_util.hpp"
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

bool is_single_axis(const ov::Output<ov::Node>& value, int64_t rank, size_t expected) {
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

bool is_interleaved_slice(const std::shared_ptr<ov::op::v8::Slice>& slice, int64_t start) {
    if (!slice || slice->get_input_size() != 5 || slice->get_input_partial_shape(0).rank() != ov::Rank(3)) {
        return false;
    }
    const auto shape = slice->get_input_partial_shape(0);
    if (shape[2].is_dynamic() || shape[2].get_length() % 2 != 0) {
        return false;
    }
    const auto begin = ov::util::get_constant_from_source(slice->input_value(1));
    const auto end = ov::util::get_constant_from_source(slice->input_value(2));
    const auto step = ov::util::get_constant_from_source(slice->input_value(3));
    if (!begin || !end || !step || !begin->get_element_type().is_integral_number() ||
        !end->get_element_type().is_integral_number() || !step->get_element_type().is_integral_number()) {
        return false;
    }
    const auto begins = begin->cast_vector<int64_t>();
    const auto ends = end->cast_vector<int64_t>();
    const auto steps = step->cast_vector<int64_t>();
    return begins == std::vector<int64_t>{start} && ends.size() == 1 && ends[0] >= shape[2].get_length() &&
           steps == std::vector<int64_t>{2} && is_single_axis(slice->input_value(4), 3, 2);
}

bool is_supported_gemm2(const std::shared_ptr<const ov::Node>& root) {
    const auto reduce = ov::as_type_ptr<ov::op::v1::ReduceSum>(root->get_input_node_shared_ptr(0));
    if (!reduce || !is_expert_reduction(reduce->output(0))) {
        return false;
    }
    const auto weighted = ov::as_type_ptr<ov::op::v1::Multiply>(reduce->get_input_node_shared_ptr(0));
    if (!weighted || !is_routing_unsqueeze(weighted->input_value(1))) {
        return false;
    }
    const auto down = ov::as_type_ptr<ov::op::internal::GatherMatmulCompressed>(weighted->get_input_node_shared_ptr(0));
    const auto routing = ov::as_type_ptr<ov::op::v0::Unsqueeze>(weighted->get_input_node_shared_ptr(1));
    if (!down || !ov::is_type<ov::op::v1::Transpose>(routing->get_input_node_shared_ptr(0))) {
        return false;
    }
    const auto merge = ov::as_type_ptr<ov::op::v1::Multiply>(down->get_input_node_shared_ptr(0));
    if (!merge) {
        return false;
    }
    auto add = ov::as_type_ptr<ov::op::v1::Add>(merge->get_input_node_shared_ptr(0));
    auto swish = ov::as_type_ptr<ov::op::v4::Swish>(merge->get_input_node_shared_ptr(1));
    if (!add || !swish) {
        add = ov::as_type_ptr<ov::op::v1::Add>(merge->get_input_node_shared_ptr(1));
        swish = ov::as_type_ptr<ov::op::v4::Swish>(merge->get_input_node_shared_ptr(0));
    }
    if (!swish || swish->get_input_size() != 2 || !add) {
        return false;
    }
    const auto minimum = ov::as_type_ptr<ov::op::v1::Minimum>(swish->get_input_node_shared_ptr(0));
    const auto clamp = ov::as_type_ptr<ov::op::v0::Clamp>(add->get_input_node_shared_ptr(0));
    const auto beta = ov::util::get_constant_from_source(swish->input_value(1));
    const auto offset = ov::util::get_constant_from_source(add->input_value(1));
    if (!minimum || !clamp || !beta || !offset) {
        return false;
    }
    const auto upper = ov::util::get_constant_from_source(minimum->input_value(1));
    if (!upper) {
        return false;
    }
    const auto beta_values = beta->cast_vector<float>();
    const auto offset_values = offset->cast_vector<float>();
    const auto upper_values = upper->cast_vector<float>();
    const auto bound = clamp->get_max();
    if (beta_values.size() != 1 || !std::isfinite(beta_values[0]) || offset_values != std::vector<float>{1.0f} ||
        upper_values.size() != 1 || !std::isfinite(bound) || bound <= 0.0 || clamp->get_min() != -bound ||
        upper_values[0] != static_cast<float>(bound)) {
        return false;
    }
    const auto gate = ov::as_type_ptr<ov::op::v8::Slice>(minimum->get_input_node_shared_ptr(0));
    const auto up = ov::as_type_ptr<ov::op::v8::Slice>(clamp->get_input_node_shared_ptr(0));
    if (!gate || !up || gate->input_value(0) != up->input_value(0) ||
        !((is_interleaved_slice(gate, 0) && is_interleaved_slice(up, 1)) ||
          (is_interleaved_slice(gate, 1) && is_interleaved_slice(up, 0)))) {
        return false;
    }
    const auto gate_up = ov::as_type_ptr<ov::op::internal::GatherMatmulCompressed>(gate->get_input_node_shared_ptr(0));
    return gate_up && (gate_up->get_input_element_type(5) == ov::element::dynamic) ==
                          (down->get_input_element_type(5) == ov::element::dynamic);
}

void prepare_moe_fusion(const std::shared_ptr<ov::Model>& model) {
    ov::pass::SliceToStridedSlice convert_slice(false);
    for (const auto& node : model->get_ops()) {
        const auto gather = ov::as_type_ptr<ov::op::internal::GatherMatmul>(node);
        if (gather == nullptr) {
            continue;
        }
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
            if (transpose->get_input_partial_shape(0).rank() != ov::Rank(2) || order == nullptr ||
                !order->get_element_type().is_integral_number() ||
                order->cast_vector<int64_t>() != std::vector<int64_t>({1, 0}) ||
                !is_routing_unsqueeze(unsqueeze->output(0)) || !is_expert_reduction(reduce->output(0))) {
                OPENVINO_THROW("MoE hint FUSED: unsupported routing layout.");
            }

            const auto slice = ov::as_type_ptr<ov::op::v8::Slice>(transpose->get_input_node_shared_ptr(0));
            if (slice != nullptr && slice->get_input_size() == 5) {
                // The shared matcher bypasses Slice; convert it to an equivalent StridedSlice first.
                if (!convert_slice.apply(slice)) {
                    OPENVINO_THROW("MoE hint FUSED: cannot preserve routing Slice '", slice->get_friendly_name(), "'.");
                }
            }
        }
    }
}

void validate_moe_fused(const std::shared_ptr<ov::Model>& model) {
    const auto ops = model->get_ops();
    const ov::npuw::moe::BatchedMoEPattern pattern;
    const bool has_fused_moe = std::any_of(ops.begin(), ops.end(), [](const std::shared_ptr<ov::Node>& op) {
        return ov::is_type<ov::op::internal::MOECompressed>(op);
    });
    for (const auto& op : ops) {
        if (const auto moe = ov::as_type_ptr<ov::op::internal::MOECompressed>(op)) {
            const auto type = moe->get_config().expert_type;
            if (type != ov::op::internal::MOE::Expert_type::GEMM3_SWIGLU &&
                type != ov::op::internal::MOE::Expert_type::GEMM2_BIAS_SWIGLU_CLAMP) {
                OPENVINO_THROW("MoE hint FUSED: unsupported fused expert type.");
            }
            continue;
        }
        if (ov::is_type<ov::op::internal::GatherMatmul>(op) ||
            ov::is_type<ov::op::internal::GatherMatmulCompressed>(op) || ov::is_type<ov::op::internal::MOE>(op)) {
            OPENVINO_THROW("MoE hint FUSED: residual ", op->get_type_name(), " node '", op->get_friendly_name(),
                           "' remains after fusion.");
        }
        if (pattern.has_expert_candidate(op)) {
            OPENVINO_THROW("MoE hint FUSED: unfused expert block '", op->get_friendly_name(), "' remains.");
        }
    }
    if (!has_fused_moe) {
        OPENVINO_THROW("MoE hint FUSED: no expert block was fused into a MOECompressed op.");
    }
}

void apply_moe_config(ov::AnyMap& stage_config,
                      ::intel_npu::npuw::llm::MoEHint moe_hint,
                      const std::string& stage_name) {
    using MoEHint = ::intel_npu::npuw::llm::MoEHint;
    if (moe_hint == MoEHint::HOST_ROUTED) {
        LOG_INFO("MoE config for " << stage_name << " stage: HOST_ROUTED (host-side expert routing)");
        const ov::AnyMap expert_opts{{"NPUW_ONLINE_PIPELINE", "REP"},
                                     {"NPUW_ONLINE_KEEP_BLOCK_SIZE", "4"},
                                     {"NPUW_UNFOLD_IREQS", "NO"}};
        for (const auto& [key, value] : expert_opts) {
            stage_config[key] = value;
        }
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
        auto isol_it = stage_config.find("NPUW_ONLINE_ISOLATE");
        if (isol_it != stage_config.end() && !isol_it->second.as<std::string>().empty()) {
            isol_it->second = isol_it->second.as<std::string>() + ",MOE";
            LOG_INFO("MoE config: appended MOE to NPUW_ONLINE_ISOLATE -> " << isol_it->second.as<std::string>());
        } else {
            stage_config["NPUW_ONLINE_ISOLATE"] = "MOE";
        }
    } else if (moe_hint == MoEHint::DEVICE_ROUTED) {
        if (stage_name == "PREFILL") {
            NPUW_ASSERT(false && "MoE DEVICE_ROUTED is not supported for PREFILL stage. "
                                 "DEVICE_ROUTED mode uses in-graph gather-based expert selection which is only "
                                 "optimized for GENERATE stage. Please use HOST_ROUTED or DENSE for PREFILL.");
        }
        stage_config["NPUW_UNFOLD_IREQS"] = "YES";
    } else if (moe_hint == MoEHint::DENSE) {
        LOG_INFO("MoE config for " << stage_name << " stage: DENSE (all experts active)");
        auto npuw_devices =
            stage_config.count("NPUW_DEVICES") ? stage_config.at("NPUW_DEVICES").as<std::string>() : "NPU";
        NPUW_ASSERT(npuw_devices == "CPU" &&
                    "MoE DENSE mode requires CPU-only device (NPUW_DEVICES must be 'CPU'). "
                    "DENSE activates all experts simultaneously, causing extremely long NPU compilation time. "
                    "Please set NPUW_DEVICES to 'CPU'.");
    } else if (moe_hint == MoEHint::FUSED) {
        LOG_INFO("MoE config for " << stage_name << " stage: FUSED");
        const auto acc_check = stage_config.find(std::string(::intel_npu::NPUW_ACC_CHECK::key()));
        if (acc_check != stage_config.end()) {
            auto options = std::make_shared<::intel_npu::OptionsDesc>();
            options->add<::intel_npu::NPUW_ACC_CHECK>();
            ::intel_npu::Config config(options);
            config.update(::intel_npu::NPUW_ACC_CHECK::key(), acc_check->second);
            OPENVINO_ASSERT(!config.get<::intel_npu::NPUW_ACC_CHECK>(),
                            "NPUW_ACC_CHECK is not supported with MoE hint FUSED (",
                            stage_name,
                            " stage): the reference device cannot run the fused MOECompressed op. "
                            "Disable NPUW_ACC_CHECK or use HOST_ROUTED or DEVICE_ROUTED.");
        }
        if (stage_name == "GENERATE") {
            stage_config["NPUW_UNFOLD_IREQS"] = "YES";
        }
    }
}

bool can_device_route_model(const std::shared_ptr<ov::Model>& variant) {
    bool found = false;
    const ov::npuw::moe::BatchedMoEPattern pattern;
    for (const auto& node : variant->get_ordered_ops()) {
        if (!ov::is_type<ov::op::v1::ReduceSum>(node)) {
            continue;
        }
        ov::pass::pattern::Matcher matcher(pattern.root(), "LLMMoEDeviceEligibility");
        if (matcher.match(node)) {
            const auto topology = pattern.extract(matcher);
            if (!topology || !ov::npuw::moe::can_device_route(*topology)) {
                return false;
            }
            found = true;
        }
    }
    return found;
}

}  // namespace

namespace ov::npuw::moe {

bool is_moe_model(const std::shared_ptr<ov::Model>& model, const ::intel_npu::Config& cfg) {
    using MoEHint = ::intel_npu::npuw::llm::MoEHint;
    const bool allow_legacy_names = cfg.get<::intel_npu::NPUW_LLM_PREFILL_MOE_HINT>() != MoEHint::FUSED &&
                                    cfg.get<::intel_npu::NPUW_LLM_GENERATE_MOE_HINT>() != MoEHint::FUSED;
    const BatchedMoEPattern pattern;
    for (const auto& op : model->get_ops()) {
        const bool expert_graph = allow_legacy_names ? pattern.match(op).has_value() : pattern.has_expert_candidate(op);
        if (expert_graph || (!allow_legacy_names && (ov::is_type<ov::op::internal::MOE>(op) ||
                                                     ov::is_type<ov::op::internal::GatherMatmul>(op)))) {
            LOG_INFO("Detected MoE model: expert graph");
            return true;
        }
        if (allow_legacy_names) {
            const std::string& name = op->get_friendly_name();
            if (name.find(ov::npuw::patterns::moe::MLP_ROUTER_NAME) != std::string::npos ||
                name.find(ov::npuw::patterns::moe::MLP_EXPERT_NAME) != std::string::npos) {
                LOG_INFO("Detected MoE model: found node with MoE pattern - " << name);
                return true;
            }
        }
    }
    LOG_DEBUG("Non-MoE model detected: no supported topology or legacy router/expert names");
    return false;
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
    manager.run_passes(model);
    prepare_moe_fusion(model);
    ov::pass::Manager fusion_manager("NPUW:MoEOpFusion");
    auto moe_fusion = fusion_manager.register_pass<ov::pass::GraphRewrite>();
    auto fusion = moe_fusion->add_matcher<ov::pass::Convert3GatherMatmulMoeBlockToMoeOp>(1);
    const auto matcher = fusion->get_matcher();
    bool unsupported_bias = false;
    // The shared GEMM3 matcher ignores bias.
    fusion_manager.get_pass_config()->set_callback<ov::pass::Convert3GatherMatmulMoeBlockToMoeOp>(
        [&matcher, &unsupported_bias](const std::shared_ptr<const ov::Node>&) {
            for (const auto& node : matcher->get_matched_nodes()) {
                const auto gather = ov::as_type_ptr<ov::op::internal::GatherMatmul>(node);
                if (gather != nullptr && !has_zero_bias(gather->input_value(3))) {
                    unsupported_bias = true;
                    return true;
                }
            }
            return false;
        });
    moe_fusion->add_matcher<ov::pass::Convert2GatherMatmulMoeBlockToMoeOp>();
    fusion_manager.get_pass_config()->set_callback<ov::pass::Convert2GatherMatmulMoeBlockToMoeOp>(
        [](const std::shared_ptr<const ov::Node>& root) {
            return !is_supported_gemm2(root);
        });
    fusion_manager.register_pass<ov::pass::Validate>();
    fusion_manager.run_passes(model);
    if (unsupported_bias) {
        OPENVINO_THROW("MoE hint FUSED: three-GEMM experts with bias are unsupported.");
    }
    validate_moe_fused(model);
    restore_weightless_attrs(model, original_attrs);
    size_t gemm2_count = 0;
    size_t gemm3_count = 0;
    for (const auto& node : model->get_ops()) {
        const auto moe = ov::as_type_ptr<ov::op::internal::MOECompressed>(node);
        if (moe && moe->get_config().expert_type == ov::op::internal::MOE::Expert_type::GEMM2_BIAS_SWIGLU_CLAMP) {
            ++gemm2_count;
        } else if (moe && moe->get_config().expert_type == ov::op::internal::MOE::Expert_type::GEMM3_SWIGLU) {
            ++gemm3_count;
        }
    }
    LOG_INFO("Fused MoE experts: " << gemm2_count << " two-GEMM, " << gemm3_count << " three-GEMM");
}

void fuse_requested_stages(const ::intel_npu::Config& cfg,
                           const std::shared_ptr<ov::Model>& prefill_model,
                           const std::shared_ptr<ov::Model>& generate_model) {
    using MoEHint = ::intel_npu::npuw::llm::MoEHint;
    if (cfg.get<::intel_npu::NPUW_LLM_PREFILL_MOE_HINT>() == MoEHint::FUSED) {
        LOG_INFO("Applying FUSED MoE to PREFILL");
        apply_moe_fusion(prefill_model);
    }
    if (cfg.get<::intel_npu::NPUW_LLM_GENERATE_MOE_HINT>() == MoEHint::FUSED) {
        LOG_INFO("Applying FUSED MoE to GENERATE");
        apply_moe_fusion(generate_model);
    }
}

void configure_static_stages(::intel_npu::Config& cfg,
                             const std::optional<ov::npuw::util::NPUDesc>& npudesc,
                             const ov::AnyMap& llm_properties,
                             const std::shared_ptr<ov::Model>& prefill_model,
                             const std::vector<std::shared_ptr<ov::Model>>& generate_variants,
                             ov::AnyMap& prefill_config,
                             ov::AnyMap& generate_config) {
    ov::npuw::patterns::util::FoldShapeComputeChain().run_on_model(prefill_model);
    for (const auto& variant : generate_variants) {
        ov::npuw::patterns::util::FoldShapeComputeChain().run_on_model(variant);
    }
    const bool device_routed_platform =
        npudesc && (npudesc->arch == ov::intel_npu::Platform::NPU5010 ||
                    ov::intel_npu::Platform::standardize(npudesc->arch) == ov::intel_npu::Platform::NPU4000 ||
                    ov::intel_npu::Platform::standardize(npudesc->arch) == ov::intel_npu::Platform::NPU6010);
    const bool allow_auto_device_routed = llm_properties.count("NPUW_LLM_GENERATE_MOE_HINT") == 0 &&
                                          device_routed_platform &&
                                          npudesc->compiler_ver >= ONEAPI_MAKE_VERSION(7, 29) &&
                                          cfg.get<::intel_npu::NPUW_LLM_MAX_GENERATION_TOKEN_LEN>() == 1;
    if (allow_auto_device_routed && !generate_variants.empty() &&
        std::all_of(generate_variants.begin(), generate_variants.end(), can_device_route_model)) {
        cfg.update({{"NPUW_LLM_GENERATE_MOE_HINT", "DEVICE_ROUTED"}});
    }
    const auto prefill_hint = cfg.get<::intel_npu::NPUW_LLM_PREFILL_MOE_HINT>();
    apply_moe_config(prefill_config, prefill_hint, "PREFILL");
    const auto generate_hint = cfg.get<::intel_npu::NPUW_LLM_GENERATE_MOE_HINT>();
    apply_moe_config(generate_config, generate_hint, "GENERATE");
    if (generate_hint == ::intel_npu::npuw::llm::MoEHint::DEVICE_ROUTED) {
        for (const auto& variant : generate_variants) {
            ov::npuw::ApplyMoEDeviceRoutedTransforms().run_on_model(variant);
        }
    }
}

}  // namespace ov::npuw::moe
