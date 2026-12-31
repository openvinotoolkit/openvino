// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/runtime/execution_config.hpp"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <set>

#include "intel_gpu/op/gated_residual.hpp"
#include "intel_gpu/op/indirect_sdpa.hpp"
#include "intel_gpu/op/kv_cache.hpp"
#include "intel_gpu/op/sdpa.hpp"
#include "intel_gpu/plugin/remote_context.hpp"
#include "intel_gpu/primitives/paged_attention.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "intel_gpu/runtime/stream.hpp"
#include "mp/communicator.hpp"
#include "openvino/core/any.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/gated_delta_net.hpp"
#include "openvino/op/grouped_matmul.hpp"
#include "openvino/op/gru_sequence.hpp"
#include "openvino/op/istft.hpp"
#include "openvino/op/loop.hpp"
#include "openvino/op/lstm_sequence.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/paged_attention.hpp"
#include "openvino/op/paged_selective_ssm.hpp"
#include "openvino/op/paged_sparse_attention.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/search_sorted.hpp"
#include "openvino/op/selective_ssm.hpp"
#include "openvino/op/sparse_fill_empty_rows.hpp"
#include "openvino/op/stft.hpp"
#include "openvino/runtime/internal_properties.hpp"
#include "openvino/runtime/plugin_config.hpp"
#include "openvino/runtime/properties.hpp"
#include "openvino/runtime/weightless_properties_utils.hpp"
#include "ov_ops/dynamic_quantize.hpp"
#include "ov_ops/rms.hpp"
#include "transformations/utils/utils.hpp"

#ifdef ENABLE_ONEDNN_FOR_GPU
#include <oneapi/dnnl/dnnl.hpp>
#endif

namespace ov::intel_gpu {

namespace {

constexpr float optimum_intel_default_asf = 8.0F;

ov::RTMap get_rt_info(const ov::Model& model) {
    ov::RTMap rt_info;
    if (model.has_rt_info("runtime_options")) {
        rt_info = model.get_rt_info<ov::AnyMap>("runtime_options");
    }

    if (model.has_rt_info("__weights_path")) {
        rt_info[ov::weights_path.name()] = model.get_rt_info<ov::Any>("__weights_path");
    }
    return rt_info;
}


bool requires_new_shape_infer(const std::shared_ptr<ov::Node>& op) {
    if (op->is_dynamic()) {
        return true;
    }

    // HACK: SearchSorted has specific shape requirements.
    // E.g. static input shapes: sorted:[8], values:[2,3,4] are prefectly fine,
    // but sorted:[8,1,1,1], values:[2,3,4,1] is not valid.
    // Similar case for STFT and ISTFT
    if (ov::is_type<ov::op::v15::SearchSorted>(op)||
        ov::is_type<ov::op::v15::STFT>(op) ||
        ov::is_type<ov::op::v16::ISTFT>(op) ||
        ov::is_type<ov::op::v16::SparseFillEmptyRows>(op)) {
        return true;
    }

    if (ov::is_type<ov::op::internal::DynamicQuantize>(op) || ov::is_type<ov::op::internal::RMS>(op)) {
        return true;
    }

    // cldnn::grouped_matmul (2D x 3D) and the batched FC (3D x 3D), incl. GroupedMatMulCompressed, need the original
    // ranks; legacy shape infer pads them to 4D.
    if (ov::is_type<ov::op::v17::GroupedMatMul>(op)) {
        return true;
    }

    // A READ with a write gate has two outputs, which the legacy shape inference cannot address by port.
    if (ov::is_type<ov::intel_gpu::op::GatedResidual>(op)) {
        return true;
    }

    if (ov::is_type<ov::op::internal::GatedDeltaNet>(op) || ov::is_type<ov::op::internal::SelectiveSSM>(op) ||
        ov::is_type<ov::op::internal::PagedSelectiveSSM>(op)) {
        return true;
    }

    if (ov::is_type<ov::op::v5::Loop>(op)) {
        const auto body_function = std::static_pointer_cast<ov::op::v5::Loop>(op)->get_function();
        if (body_function->is_dynamic()) {
            return true;
        }
    }

    if (ov::is_type<ov::op::v5::GRUSequence>(op) || ov::is_type<ov::op::v5::LSTMSequence>(op) || ov::is_type<ov::op::v4::LSTMCell>(op)) {
        return true;
    }

    if (ov::is_type<ov::op::v13::ScaledDotProductAttention>(op) || ov::is_type<ov::intel_gpu::op::IndirectSDPA>(op) ||
        ov::is_type<ov::intel_gpu::op::SDPA>(op)) {
        if (op->get_input_size() > 3) {
            bool rank_ge_4 = false;
            bool rank_dynamic = false;
            for (size_t i = 0; i < op->get_input_size(); i++) {
                auto input_shape = op->get_input_partial_shape(i);
                if (input_shape.rank().is_dynamic()) {
                    rank_dynamic = true;
                    break;
                }

                if (input_shape.size() >= 4) {
                    rank_ge_4 = true;
                    break;
                }
            }

            if (!rank_ge_4 && !rank_dynamic) {
                return true;
            }
        }
    }

    // When input node has dynamic shape with 4 dimension, this function return false
    // because op.is_dynamic() which only checks input shapes return false.
    // So, in the case of input data, we need to check output shape.
    for (size_t i = 0; i < op->get_output_size(); i++) {
        if (op->get_output_partial_shape(i).is_dynamic()) {
            return true;
        }
    }

    for (size_t i = 0; i < op->get_output_size(); i++) {
        if (op->get_output_partial_shape(i).size() > 6) {
            return true;
        }
    }

    for (size_t i = 0; i < op->get_input_size(); i++) {
        if (op->get_input_partial_shape(i).size() > 6) {
            return true;
        }
    }

    return false;
}

} // namespace

ExecutionConfig::ExecutionConfig() = default;

ExecutionConfig::ExecutionConfig(const ExecutionConfig& other) : ExecutionConfig() {
    m_user_properties = other.m_user_properties;
    m_is_finalized = other.m_is_finalized;
    for (const auto& kv : other.m_options_map) {
        m_options_map.at(kv.first)->set_any(kv.second->get_any());
    }
}

ExecutionConfig& ExecutionConfig::operator=(const ExecutionConfig& other) {
    m_user_properties = other.m_user_properties;
    m_is_finalized = other.m_is_finalized;
    for (const auto& kv : other.m_options_map) {
        m_options_map.at(kv.first)->set_any(kv.second->get_any());
    }
    return *this;
}

ExecutionConfig ExecutionConfig::clone() const {
    ExecutionConfig new_config = *this;
    new_config.m_is_finalized = false;
    return new_config;
}

bool ExecutionConfig::visit_attributes(ov::AttributeVisitor& visitor) {
    // The envelope selector is not part of the existing positional graph codec, and where streamed weights are kept is a
    // property of the machine that imports the blob.
    static const std::set<std::string> not_serialized = {ov::intel_gpu::export_hsm_format.name(),
                                                         ov::intel_gpu::weights_streaming_ssd_dir.name(),
                                                         ov::intel_gpu::weights_streaming_host_budget.name(),
                                                         ov::intel_gpu::weights_streaming_ssd_direct.name()};
    auto properties = m_user_properties;
    ov::AnyMap kept;
    for (const auto& name : not_serialized) {
        if (const auto it = properties.find(name); it != properties.end()) {
            kept.insert(*it);
            properties.erase(it);
        }
    }
    visitor.on_attribute("m_user_properties", properties);
    properties.insert(kept.begin(), kept.end());
    m_user_properties = std::move(properties);
    for (auto& [name, option] : m_options_map) {
        if (not_serialized.count(name) == 0) {
            visitor.on_attribute(name + "__internal", option);
        }
    }
    return true;
}

void ExecutionConfig::finalize(cldnn::engine& engine) {
    auto ctx = std::make_shared<RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{engine.get_device()});
    PluginConfig::finalize(ctx.get(), nullptr);
}

void ExecutionConfig::apply_weightless_options() {
    const auto enable_weightless = ov::util::is_weightless_enabled(get_user_properties());
    if (get_offload_ratio() > 0) {
        OPENVINO_ASSERT(enable_weightless.value_or(true) &&
                            (!is_set_by_user(ov::cache_mode) || get_cache_mode() != ov::CacheMode::OPTIMIZE_SPEED),
                        "OFFLOAD_RATIO requires weightless cache. Do not set ENABLE_WEIGHTLESS=false or "
                        "CACHE_MODE=OPTIMIZE_SPEED when using OFFLOAD_RATIO.");
        set_property({ov::enable_weightless(true), ov::cache_mode(ov::CacheMode::OPTIMIZE_SIZE)});
    } else if (enable_weightless) {
        set_property(ov::enable_weightless(*enable_weightless));
    }
}

void ExecutionConfig::apply_rt_info(const IRemoteContext* context, const ov::RTMap& rt_info, bool is_llm, bool is_paged_attention_model, bool has_lora) {
    const auto* remote_context = dynamic_cast<const RemoteContextImpl*>(context);
    OPENVINO_ASSERT(remote_context != nullptr, "Expected GPU RemoteContextImpl in ExecutionConfig::apply_rt_info");
    const auto& info = remote_context->get_engine().get_device_info();
    if (is_paged_attention_model || !info.supports_immad) {
        apply_rt_info_property(ov::hint::kv_cache_precision, rt_info);
    }

    // WA: Optimum Intel writes the default ASF to every LLM IR, so only a non-default value is applied. Remove when old IRs are gone.
    const auto asf_it = rt_info.find(ov::hint::activations_scale_factor.name());
    const bool has_non_default_asf = asf_it != rt_info.end() && asf_it->second.as<float>() != optimum_intel_default_asf;
    if (!is_llm || (has_lora && !info.supports_immad) || has_non_default_asf) {
        apply_rt_info_property(ov::hint::activations_scale_factor, rt_info);
    }

    // ACCURACY mode keeps dynamic quantization off, so the model's runtime_options must not turn it back on.
    // An explicit user value still wins (apply_rt_info_property skips properties set by the user).
    if (get_execution_mode() != ov::hint::ExecutionMode::ACCURACY) {
        apply_rt_info_property(ov::hint::dynamic_quantization_group_size, rt_info);
    }
    apply_rt_info_property(ov::intel_gpu::hint::dynamic_quantization_group_size_max, rt_info);

    // WEIGHTS_PATH is used for the weightless cache mechanism which is used only as defined by
    // ov::util::is_weightless_enabled. Not setting WEIGHTS_PATH will result in not
    // using that mechanism. OTD (MoE offload) also requires the .bin path.
    apply_weightless_options();
    if (get_enable_weightless() || get_offload_ratio() > 0) {
        apply_rt_info_property(ov::weights_path, rt_info);
    }
}

void ExecutionConfig::apply_model_specific_options(const IRemoteContext* context, const ov::Model& model) {
    auto is_paged_attention_model = false;
    const auto is_LLM = ov::op::util::is_large_language_model(model, [&is_paged_attention_model](std::shared_ptr<ov::Node> node) {
        // PagedSparseAttention layers use the paged KV cache too, so they get the same KV cache defaults and checks.
        if (ov::is_type_any_of<ov::op::PagedAttentionExtension, ov::op::internal::PagedSparseAttention>(node)) {
            is_paged_attention_model = true;
            return true;
        }
        return ov::is_type<ov::intel_gpu::op::KVCache>(node);
    });
    const auto has_lora = std::any_of(model.get_variables().begin(), model.get_variables().end(),
        [](const std::shared_ptr<ov::op::util::Variable>& var) {
            return var->get_info().variable_id.find("lora_state_") == 0;
        });

    apply_rt_info(context, get_rt_info(model), is_LLM, is_paged_attention_model, has_lora);

    const auto& ops = model.get_ops();
    const auto& info = dynamic_cast<const RemoteContextImpl*>(context)->get_engine().get_device_info();

    std::function<void(std::shared_ptr<Node>)> process_op = [&, this](std::shared_ptr<Node> op) {
        if (requires_new_shape_infer(op)) {
            m_allow_new_shape_infer = true;
        }
        // In the case of dynamic models, because most of the layers are mapped to shape agnostic kernels,
        // smaller # of kernels are built compared to static models.
        // So having smaller batch size is even better for dynamic model as we can do more parallel build.
        if (op->is_dynamic()) {
            m_max_kernels_per_batch = 4;
        }

#ifdef ENABLE_ONEDNN_FOR_GPU
        // Allow using onednn for models with LSTMSequence op as it's much more performant than existing ocl impl
        // Onednn only support on Gen12 (XeLP) and later architectures
        if ((ov::is_type<ov::op::v5::LSTMSequence>(op) || ov::is_type<ov::op::v5::GRUSequence>(op)) &&
            info.arch >= cldnn::gpu_arch::xe_lp) {
            m_use_onednn = true;
        }
#endif

        if (auto multi_subgraph_op = ov::as_type_ptr<ov::op::util::MultiSubGraphOp>(op)) {
            for (const auto& sub_graph : multi_subgraph_op->get_functions()) {
                for (auto& sub_op : sub_graph->get_ops()) {
                    process_op(sub_op);
                }
            }
        }

        // w/a : key_by_channel quant mode does not support cache rotation yet
        // CVS-170994
        if (auto paged_attn_op = ov::as_type_ptr<ov::op::PagedAttentionExtension>(op)) {
            if (paged_attn_op->get_input_size() > cldnn::paged_attention::PagedAttentionInputIdx::ROTATED_BLOCK_INDICES) {
                const size_t rotated_block_indices_idx = cldnn::paged_attention::PagedAttentionInputIdx::ROTATED_BLOCK_INDICES;
                auto rotated_block_indices_input = ov::as_type_ptr<ov::op::v0::Parameter>(paged_attn_op->get_input_node_shared_ptr(rotated_block_indices_idx));
                bool has_rotated_blocks = rotated_block_indices_input && rotated_block_indices_input->get_output_partial_shape(0).is_dynamic();
                if (has_rotated_blocks && m_key_cache_quant_mode == ov::internal::CacheQuantMode::BY_CHANNEL) {
                    GPU_DEBUG_COUT << "[Warning] BY_CHANNEL quant mode is not supported for cache rotation yet. Switching to BY_TOKEN mode." << std::endl;
                    m_key_cache_quant_mode = ov::internal::CacheQuantMode::BY_TOKEN;
                }
            }
        }
    };

    // Trace MatMul weight input through the decompression subgraph
    // (Convert→Subtract→Multiply→Reshape→Convert→Constant) to check for 4-bit weights.
    auto has_4bit_matmul_weights = [](const std::shared_ptr<Node>& op) -> bool {
        if (!ov::is_type<ov::op::v0::MatMul>(op)) {
            return false;
        }
        auto weight = op->get_input_node_shared_ptr(1);
        for (int depth = 0; depth < 8 && weight->get_input_size() > 0; ++depth) {
            if (ov::is_type<ov::op::v0::Constant>(weight)) {
                break;
            }
            weight = weight->get_input_node_shared_ptr(0);
        }
        if (auto constant = ov::as_type_ptr<ov::op::v0::Constant>(weight)) {
            auto et = constant->get_element_type();
            return et == ov::element::i4 || et == ov::element::u4;
        }
        return false;
    };

    bool has_4bit_weights = false;
    for (const auto& op : ops) {
        process_op(op);

        if (!has_4bit_weights && has_4bit_matmul_weights(op)) {
            has_4bit_weights = true;
        }
    }

    // Auxiliary KV-update model (e.g. EAGLE3 reorder graph) has no PA op and no 4-bit MatMul,
    // so the auto-detection branches below can't see the main model's effective precision.
    // genai stamps it into rt_info["real_kv_cache_precision"] — honor it here so the auxiliary
    // graph compiles against the same cache layout as the main PA model.
    auto get_auxiliary_kv_cache_precision = [](const ov::Model& model) -> ov::element::Type {
        const auto& rt = model.get_rt_info();
        auto prec_it = rt.find("auxiliary_kv_cache_precision");
        return prec_it == rt.end() ? ov::element::dynamic : prec_it->second.as<ov::element::Type>();
    };
    if (!is_set_by_user(ov::hint::kv_cache_precision) || get_kv_cache_precision() == ov::element::dynamic) {
        const auto auxiliary_kv_prec = get_auxiliary_kv_cache_precision(model);
        if (auxiliary_kv_prec != ov::element::dynamic) {
            m_kv_cache_precision = auxiliary_kv_prec;
        } else if (is_paged_attention_model && has_4bit_weights && m_key_cache_quant_mode != ov::internal::CacheQuantMode::BY_TOKEN) {
            // Enable 4-bit KV-cache compression for PA models with 4-bit compressed weights
            m_kv_cache_precision = ov::element::u4;
            GPU_DEBUG_INFO << "[Info] 4-bit weights detected. Setting KV-cache precision to u4." << std::endl;
        } else if (is_paged_attention_model || !info.supports_immad) {
            // Enable KV-cache compression by default for:
            // 1) Non-systolic platforms in case of SDPA-based models
            // 2) For any platforms in case of PagedAttention-based model
            m_kv_cache_precision = ov::element::i8;
        } else {
            m_kv_cache_precision = get_inference_precision();
        }
    }

    if (!is_set_by_user(ov::internal::key_cache_quant_mode) || get_key_cache_quant_mode() == ov::internal::CacheQuantMode::AUTO) {
        m_key_cache_quant_mode = ov::internal::CacheQuantMode::BY_CHANNEL;
    }

    if (!is_set_by_user(ov::internal::value_cache_quant_mode) || get_value_cache_quant_mode() == ov::internal::CacheQuantMode::AUTO) {
        m_value_cache_quant_mode = ov::internal::CacheQuantMode::BY_TOKEN;
    } else if (get_value_cache_quant_mode() == ov::internal::CacheQuantMode::BY_CHANNEL) {
        GPU_DEBUG_INFO << "[Warning] Value cache quantization mode BY_CHANNEL is not supported for GPU plugin. "
            << "Switching to BY_TOKEN mode." << std::endl;
        m_value_cache_quant_mode = ov::internal::CacheQuantMode::BY_TOKEN;
    }
    // 4-bit KV cache with PA backend does not support BY_TOKEN quantization mode.
    if (is_paged_attention_model && ov::element::Type(get_kv_cache_precision()).bitwidth() == 4) {
        OPENVINO_ASSERT(get_key_cache_quant_mode() != ov::internal::CacheQuantMode::BY_TOKEN,
                        "[GPU] 4-bit KV cache (u4/i4) with PagedAttention backend does not support BY_TOKEN quantization mode. "
                        "Please use BY_CHANNEL mode or switch to 8-bit (i8) KV cache precision.");
    }

    // Disable FlashAttn V2 online softmax tricks by default for non-LLMs.
    if (!is_set_by_user(ov::intel_gpu::could_use_flashattn_v2) && !is_LLM) {
        m_could_use_flashattn_v2 = false;
    }

    m_optimize_data = true;
}

void ExecutionConfig::finalize_impl(const IRemoteContext* context) {
    apply_weightless_options();

    GPU_DEBUG_IF(get_help()) {
        print_help();
        exit(-1);
    }

    const auto& info = dynamic_cast<const RemoteContextImpl*>(context)->get_engine().get_device_info();
    apply_hints(info);
    if (!is_set_by_user(ov::internal::enable_lp_transformations)) {
        m_enable_lp_transformations = info.supports_imad || info.supports_immad;
    }
#ifdef ENABLE_ONEDNN_FOR_GPU
    if (!is_set_by_user(ov::intel_gpu::use_onednn)) {
#    if defined(OV_GPU_VENDOR_NVIDIA)
        // oneDNN is the main backend on NVIDIA GPUs
        m_use_onednn = true;
#    else
        if (info.supports_immad) {
            m_use_onednn = true;
        }
#    endif
    }
    if (auto* const external_queue = dynamic_cast<const RemoteContextImpl*>(context)->get_external_queue()) {
        m_queue_type = dynamic_cast<const RemoteContextImpl*>(context)->get_engine().create_stream(*this, external_queue)->get_queue_type();
        // oneDNN requires an in-order queue, including when the queue belongs to the user.
        if (m_use_onednn && m_queue_type == QueueTypes::out_of_order) {
            GPU_DEBUG_LOG << "oneDNN is disabled because the external OpenCL queue is out of order." << std::endl;
            m_use_onednn = false;
        }
    }
    if (m_use_onednn) {
        m_queue_type = QueueTypes::in_order;
    }
    if (m_use_onednn && dnnl::verbose_profiling_enabled()) {
        // Auto-enable profiling when OneDNN verbose profiling is enabled.
        m_enable_profiling = true;
    }
#endif
    const auto& communicator = dynamic_cast<const RemoteContextImpl*>(context)->get_mp_communicator();
    if (communicator && communicator->requires_in_order_queue()) {
        OPENVINO_ASSERT(!is_set_by_user(ov::intel_gpu::queue_type) || get_queue_type() == QueueTypes::in_order,
                        "[GPU][MP] communication backend ", communicator->backend(), " needs an in-order queue, ",
                        ov::intel_gpu::queue_type.name(), "=", get_queue_type(), " was requested");
        m_queue_type = QueueTypes::in_order;
    }

    // Weight streaming orders its copies with the in-order compute queue.
    bool weights_streaming = get_weights_streaming_budget() != 0 || get_weights_streaming_budget_percent() < 100;
    auto* const external_queue = dynamic_cast<const RemoteContextImpl*>(context)->get_external_queue();
    if (weights_streaming) {
        std::string reason;
        if (external_queue &&
            dynamic_cast<const RemoteContextImpl*>(context)->get_engine().create_stream(*this, external_queue)->get_queue_type() != QueueTypes::in_order) {
            reason = "the external queue is out of order";
        } else if (get_cache_mode() == ov::CacheMode::OPTIMIZE_SIZE) {
            // program::save serializes streamed constants only with OPTIMIZE_SPEED.
            reason = std::string(ov::cache_mode.name()) + " is OPTIMIZE_SIZE";
        }
        if (!reason.empty()) {
            std::cerr << "[GPU] Warning: weight streaming is disabled because " << reason << std::endl;
            m_weights_streaming_budget = 0;
            m_weights_streaming_budget_percent = 100;
            weights_streaming = false;
        }
    }
    if (weights_streaming && external_queue == nullptr) {
        m_queue_type = QueueTypes::in_order;
    }
    // The streaming slots are shared by all executions of the program and are refilled on every pass.
    if (weights_streaming && get_num_streams() != 1) {
        std::cerr << "[GPU] Warning: weight streaming supports a single stream, " << ov::num_streams.name() << " is reduced from " << get_num_streams()
                  << " to 1" << std::endl;
        m_num_streams = 1;
    }
    if (weights_streaming && get_record_replay()) {
        std::cerr << "[GPU] Warning: weight streaming changes the commands of every pass, " << ov::intel_gpu::record_replay.name() << " is disabled"
                  << std::endl;
        m_record_replay = false;
    }

    // Enable dynamic quantization by default, unless accuracy is prioritized.
    // The group size is the single switch for all DQ consumers (FC graph pass, bf_tiled FC kernel, MoE GEMMs).
    if (!is_set_by_user(ov::hint::dynamic_quantization_group_size) && get_dynamic_quantization_group_size() == 0 &&
        get_execution_mode() != ov::hint::ExecutionMode::ACCURACY) {
         if (info.supports_immad) {
            m_dynamic_quantization_group_size = std::numeric_limits<uint64_t>::max();
         } else {
            m_dynamic_quantization_group_size = 32;
         }
    }

    if (!get_force_implementations().empty()) {
        m_optimize_data = true;
    }

    // Replace UINT8 KV-cache compression data type with INT8, as plugin is supposed to work with INT8 internally
    if (get_kv_cache_precision() == ov::element::u8) {
        m_kv_cache_precision = ov::element::i8;
    }
    // Replace INT4 KV-cache compression data type with UINT4, as plugin is supposed to work with UINT4 internally
    if (get_kv_cache_precision() == ov::element::i4) {
        m_kv_cache_precision = ov::element::u4;
    }

#ifdef ENABLE_DEBUG_CAPS
    // For now we apply config file only for build with debug caps, but it can be updated in the future to allow
    // reading release options for any build type
    apply_config_options(context->get_device_name(), get_debug_config());

    // Auto-enable queue-level profiling when a per-primitive timing dump is requested.
    // Without this, OCL/ZE streams are created without CL_QUEUE_PROFILING_ENABLE and
    // event::get_profiling_info() yields no data, leaving average_counters with zero times.
    // Mirrors CPU plugin's Config::applyDebugCapsProperties().
    // PluginConfig::finalize() applies environment variables only after finalize_impl(), so check them as well.
    // Otherwise OV_GPU_DUMP_PROFILING_DATA_PATH / OV_GPU_AVERAGE_COUNTERS leave the queue without profiling,
    // and oneDNN primitives fail with "could not reset profiling".
    const auto env_options = read_env();
    const auto is_requested = [&env_options](const std::string& value, const std::string& name) {
        return !value.empty() || env_options.count(name) != 0;
    };
    if (is_requested(get_dump_profiling_data_path(), ov::intel_gpu::dump_profiling_data_path.name()) ||
        is_requested(get_average_counters(), ov::intel_gpu::average_counters.name())) {
        m_enable_profiling = true;
    }
#endif // ENABLE_DEBUG_CAPS
}

void ExecutionConfig::apply_hints(const cldnn::device_info& info) {
    apply_execution_hints(info);
    apply_performance_hints(info);
    apply_priority_hints(info);
}

void ExecutionConfig::apply_execution_hints(const cldnn::device_info& info) {
    if (is_set_by_user(ov::hint::execution_mode)) {
        const auto mode = get_execution_mode();
        if (!is_set_by_user(ov::hint::inference_precision)) {
            if (mode == ov::hint::ExecutionMode::ACCURACY) {
                m_inference_precision = ov::element::dynamic;
            } else if (mode == ov::hint::ExecutionMode::PERFORMANCE) {
                if (info.supports_fp16) {
                    m_inference_precision = ov::element::f16;
                } else {
                    m_inference_precision = ov::element::f32;
                }
            }
        }
    }
}

void ExecutionConfig::apply_performance_hints(const cldnn::device_info& info) {
    if (is_set_by_user(ov::hint::performance_mode)) {
        const auto mode = get_performance_mode();
        if (!is_set_by_user(ov::num_streams)) {
            if (mode == ov::hint::PerformanceMode::LATENCY) {
                m_num_streams = 1;
            } else if (mode == ov::hint::PerformanceMode::THROUGHPUT) {
                m_num_streams = ov::streams::AUTO;
            }
        }
    }

    if (get_num_streams() == ov::streams::AUTO) {
        int32_t n_streams = std::max<int32_t>(info.num_ccs, 2);
        m_num_streams = n_streams;
    }

    if (get_exclusive_async_requests()) {
        m_num_streams = 1;
    }

    // Allow kernels reuse only for single-stream scenarios
    if (get_enable_kernels_reuse()) {
        if (get_num_streams() != 1) {
            m_enable_kernels_reuse = false;
        }
    }
}

void ExecutionConfig::apply_priority_hints(const cldnn::device_info& info) {
    if (is_set_by_user(ov::hint::model_priority)) {
        const auto priority = get_model_priority();
        if (!is_set_by_user(ov::intel_gpu::hint::queue_priority)) {
            m_queue_priority = priority;
        }
    }
}

}  // namespace ov::intel_gpu
