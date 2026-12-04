// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "attn_subgraph.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

#include "../attention.hpp"
#include "../compiled_model.hpp"
#include "../host_flash_attention.hpp"
#include "../infer_request_utils.hpp"
#include "../just_sync_infer_request.hpp"
#include "../logging.hpp"
#include "../partitioning/partitioning.hpp"
#include "../partitioning/patterns/sdpa.hpp"
#include "../pyramid_attention.hpp"
#include "../serialization.hpp"

namespace ov {
namespace npuw {
namespace attn {
namespace {

constexpr uint32_t ATTN_KV_DIM = 3;

struct BehaviorIO {
    std::vector<ov::SoPtr<ov::ITensor>> inputs;
    std::vector<ov::SoPtr<ov::ITensor>> outputs;
};

struct PyramidRequestSet {
    std::vector<ov::SoPtr<ov::IAsyncInferRequest>> infer_requests;
    std::vector<ov::SoPtr<ov::IAsyncInferRequest>> pipeline_requests;
    std::vector<ov::SoPtr<ov::ITensor>> anchors;
};

struct HFARequestSet {
    enum TileIdx : std::size_t {
        REGULAR_TILE = 0,
        FINAL_TILE = 1,
        MASKED_TILE = 2,
        COUNT = 3,
    };

    std::array<ov::SoPtr<ov::IAsyncInferRequest>, COUNT> infer_requests{};
    std::array<ov::SoPtr<ov::IAsyncInferRequest>, COUNT> pipeline_requests{};
};

struct RuntimeState {
    std::unordered_map<std::size_t, BehaviorIO> call_io;
    runtime::attention::Selector::Ptr attention_selector;
    runtime::pyramid_attention::Selector::Ptr pyramid_selector;
    runtime::host_flash_attention::Selector::Ptr hfa_selector;
    ov::SoPtr<ov::ITensor> cached_attention_mask;
    std::optional<runtime::host_flash_attention::HFARuntimeContext> hfa_runtime_ctx;
    PyramidRequestSet pyramid_requests;
    HFARequestSet hfa_requests;
    ov::SoPtr<ov::IAsyncInferRequest> base_request;
    ov::SoPtr<ov::IAsyncInferRequest> base_pipeline_request;
};

ov::npuw::JustInferRequest& get_request(ov::npuw::v1::subgraphs::InferContext& ctx) {
    auto* request = dynamic_cast<ov::npuw::JustInferRequest*>(&ctx.infer_request);
    OPENVINO_ASSERT(request != nullptr, "Expected JustInferRequest for attention runtime behavior");
    return *request;
}

BehaviorKind get_behavior_kind(const ov::npuw::v1::subgraphs::Context& ctx) {
    if (const auto* kind = ctx.get_if<BehaviorKind>()) {
        return *kind;
    }
    OPENVINO_THROW("Attention behavior context is missing BehaviorKind");
}

template <typename T>
T* get_compiled_state(ov::npuw::v1::subgraphs::Context& context) {
    auto* state = context.get_if<std::shared_ptr<T>>();
    return state == nullptr ? nullptr : state->get();
}

template <typename T>
const T* get_compiled_state(const ov::npuw::v1::subgraphs::Context& context) {
    auto* state = context.get_if<std::shared_ptr<T>>();
    return state == nullptr ? nullptr : state->get();
}

const ov::npuw::v1::subgraphs::CompiledPipeline& get_subgraph_pipeline(ov::npuw::v1::subgraphs::InferContext& ctx,
                                                                       std::size_t real_idx) {
    return get_request(ctx).subgraph_pipeline(real_idx);
}

const ov::SoPtr<ov::ICompiledModel>& get_compiled_submodel(ov::npuw::v1::subgraphs::InferContext& ctx,
                                                           std::size_t real_idx) {
    return get_request(ctx).compiled_submodel(real_idx);
}

std::size_t get_param_base(ov::npuw::v1::subgraphs::InferContext& ctx, std::size_t real_idx) {
    return get_request(ctx).subgraph_param_base(real_idx);
}

RuntimeState& get_runtime_state(ov::npuw::v1::subgraphs::InferContext& ctx) {
    OPENVINO_ASSERT(ctx.runtime_state != nullptr, "Expected runtime state storage for attention behavior");
    auto* state = ctx.runtime_state->get_if<RuntimeState>();
    if (state == nullptr) {
        state = &ctx.runtime_state->emplace<RuntimeState>();
    }
    return *state;
}

BehaviorIO& get_behavior_io(RuntimeState& state,
                            std::size_t subgraph_idx,
                            std::size_t num_inputs,
                            std::size_t num_outputs) {
    auto& io = state.call_io[subgraph_idx];
    if (io.inputs.size() != num_inputs) {
        io.inputs.resize(num_inputs);
    }
    if (io.outputs.size() != num_outputs) {
        io.outputs.resize(num_outputs);
    }
    return io;
}

void ensure_base_requests(ov::npuw::v1::subgraphs::InferContext& ctx, RuntimeState& state) {
    auto& request = get_request(ctx);
    if (!state.base_request) {
        state.base_request = request.get_subrequest(ctx.real_subgraph_idx);
    }
    if (request.is_subrequest_pipelined(ctx.real_subgraph_idx) && !state.base_pipeline_request) {
        state.base_pipeline_request = request.get_pipeline_subrequest(ctx.real_subgraph_idx);
    }
}

void ensure_dynamic_selector(ov::npuw::v1::subgraphs::InferContext& ctx, RuntimeState& state) {
    if (state.attention_selector) {
        return;
    }
    const auto& pipeline = get_subgraph_pipeline(ctx, ctx.real_subgraph_idx);
    const auto* dynamic = ov::npuw::attn::get_compiled_dynamic(pipeline.context);
    OPENVINO_ASSERT(dynamic != nullptr, "Missing compiled dynamic attention state");

    auto& request = get_request(ctx);
    if (!ctx.compiled_model.attention_dynamic_enabled()) {
        state.attention_selector = std::make_shared<runtime::attention::All>();
        return;
    }

    state.attention_selector = runtime::attention::PositionIDs::find(*dynamic, request);
    if (!state.attention_selector) {
        LOG_WARN("Dynamic capability is enabled, but no run-time features were found.");
        state.attention_selector = std::make_shared<runtime::attention::All>();
    }
}

void ensure_pyramid_selector(ov::npuw::v1::subgraphs::InferContext& ctx, RuntimeState& state) {
    if (state.pyramid_selector) {
        return;
    }
    const auto& pipeline = get_subgraph_pipeline(ctx, ctx.real_subgraph_idx);
    const auto* pyramid = ov::npuw::attn::get_compiled_pyramid(pipeline.context);
    OPENVINO_ASSERT(pyramid != nullptr, "Missing compiled pyramid attention state");

    auto& request = get_request(ctx);
    const auto pyramid_count = pyramid->_compiled_models.size();
    if (!ctx.compiled_model.attention_dynamic_enabled()) {
        state.pyramid_selector.reset(new runtime::pyramid_attention::All(pyramid_count));
        return;
    }

    state.pyramid_selector = runtime::pyramid_attention::PositionIDs::find(*pyramid, request);
    if (!state.pyramid_selector) {
        LOG_WARN("Pyramid dynamic capability is enabled, but no run-time features were found.");
        state.pyramid_selector.reset(new runtime::pyramid_attention::All(pyramid_count));
    }
}

void ensure_hfa_selector(ov::npuw::v1::subgraphs::InferContext& ctx, RuntimeState& state) {
    if (state.hfa_selector) {
        return;
    }
    const auto& pipeline = get_subgraph_pipeline(ctx, ctx.real_subgraph_idx);
    const auto* hfa = ov::npuw::attn::get_compiled_hfa(pipeline.context);
    OPENVINO_ASSERT(hfa != nullptr, "Missing compiled HFA state");

    auto& request = get_request(ctx);
    const size_t original_query_length = hfa->_sdpa_attention_info._query_size;
    state.hfa_selector =
        runtime::host_flash_attention::PositionIDs::find(original_query_length,
                                                         request,
                                                         hfa->_host_mask && hfa->_host_mask_window > 0);
    if (!state.hfa_selector) {
        // No position_ids: the host must report the history through the npuw_history_size state
        // before every prefill chunk, starting with the first one.
        state.hfa_selector = runtime::host_flash_attention::HistorySize::find(original_query_length, request);
        if (state.hfa_selector) {
            LOG_VERB("HFA: no position_ids input, taking the past length from the npuw_history_size state");
        }
    }
    if (!state.hfa_selector) {
        OPENVINO_THROW("HFA dynamic capability is enabled, but no run-time features were found: the model has no "
                       "position_ids input and the npuw_history_size state was not set before the first infer().");
    }
}

void ensure_pyramid_requests(ov::npuw::v1::subgraphs::InferContext& ctx, RuntimeState& state) {
    if (!state.pyramid_requests.infer_requests.empty()) {
        return;
    }

    ensure_base_requests(ctx, state);

    const auto& compiled_model = get_compiled_submodel(ctx, ctx.real_subgraph_idx);
    const auto& pipeline = get_subgraph_pipeline(ctx, ctx.real_subgraph_idx);
    const auto* pyramid = ov::npuw::attn::get_compiled_pyramid(pipeline.context);
    OPENVINO_ASSERT(pyramid != nullptr, "Missing compiled pyramid attention state");

    auto& request = get_request(ctx);
    const auto& pyramid_models = pyramid->_compiled_models;
    const size_t num_pyramid_models = pyramid_models.size();
    const bool is_piped = request.is_subrequest_pipelined(ctx.real_subgraph_idx);

    state.pyramid_requests.infer_requests.resize(num_pyramid_models);
    if (is_piped) {
        state.pyramid_requests.pipeline_requests.resize(num_pyramid_models);
    }

    const auto& main_inputs = compiled_model->inputs();
    const bool block_mode = pyramid->is_block_mode();

    // Block KV: alias all block slots on the main request to the same buffer (block_0).
    // bind_block_ports() in prologue() will set the real per-block tensors at inference time.
    if (block_mode) {
        auto alias_block_slots = [&](ov::SoPtr<ov::IAsyncInferRequest>& req, size_t num_blocks, auto get_global_idx) {
            if (num_blocks == 0) {
                return;
            }
            auto block0 = req->get_tensor(main_inputs[get_global_idx(0)]);
            for (size_t i = 1; i < num_blocks; ++i) {
                req->set_tensor(main_inputs[get_global_idx(i)], block0);
            }
        };
        const size_t nk = pyramid->num_key_blocks_global();
        alias_block_slots(state.base_request, nk, [&](size_t i) {
            return pyramid->key_block_global_at(i);
        });
        alias_block_slots(state.base_request, nk, [&](size_t i) {
            return pyramid->val_block_global_at(i);
        });
        if (is_piped) {
            alias_block_slots(state.base_pipeline_request, nk, [&](size_t i) {
                return pyramid->key_block_global_at(i);
            });
            alias_block_slots(state.base_pipeline_request, nk, [&](size_t i) {
                return pyramid->val_block_global_at(i);
            });
        }
    }

    // Build a name→main-port map once for sharing non-block inputs into pyramid variants.
    std::unordered_map<std::string, ov::Output<const ov::Node>> main_name_to_port;
    main_name_to_port.reserve(main_inputs.size());
    for (const auto& inp : main_inputs) {
        if (!inp.get_names().empty()) {
            main_name_to_port[inp.get_any_name()] = inp;
        }
    }

    for (size_t model_idx = 0; model_idx + 1 < num_pyramid_models; ++model_idx) {
        state.pyramid_requests.infer_requests[model_idx] = pyramid_models[model_idx]->create_infer_request();
        if (is_piped) {
            state.pyramid_requests.pipeline_requests[model_idx] = pyramid_models[model_idx]->create_infer_request();
        }

        auto share_inputs_for_req = [&](ov::SoPtr<ov::IAsyncInferRequest>& req,
                                        ov::SoPtr<ov::IAsyncInferRequest>& main_req) {
            const auto& variant_inputs = pyramid_models[model_idx]->inputs();
            const auto& key_block_ports = pyramid->key_block_port_set_at(model_idx);
            const auto& val_block_ports = pyramid->val_block_port_set_at(model_idx);
            ov::SoPtr<ov::ITensor> key_block0, val_block0;
            if (block_mode) {
                key_block0 = main_req->get_tensor(main_inputs[pyramid->key_block_global_at(0)]);
                val_block0 = main_req->get_tensor(main_inputs[pyramid->val_block_global_at(0)]);
            }

            for (size_t j = 0; j < variant_inputs.size(); ++j) {
                if (block_mode && key_block_ports.count(j)) {
                    req->set_tensor(variant_inputs[j], key_block0);
                } else if (block_mode && val_block_ports.count(j)) {
                    req->set_tensor(variant_inputs[j], val_block0);
                } else {
                    if (variant_inputs[j].get_names().empty()) {
                        continue;
                    }
                    const auto it = main_name_to_port.find(variant_inputs[j].get_any_name());
                    if (it == main_name_to_port.end()) {
                        continue;
                    }
                    auto main_tensor = main_req->get_tensor(it->second);
                    auto pyr_tensor = req->get_tensor(variant_inputs[j]);
                    auto shared = ov::get_tensor_impl(
                        ov::Tensor(pyr_tensor->get_element_type(), pyr_tensor->get_shape(), main_tensor->data()));
                    req->set_tensor(variant_inputs[j], shared);
                }
            }
        };

        share_inputs_for_req(state.pyramid_requests.infer_requests[model_idx], state.base_request);
        if (is_piped) {
            share_inputs_for_req(state.pyramid_requests.pipeline_requests[model_idx], state.base_pipeline_request);
        }
    }

    if (num_pyramid_models > 0) {
        const size_t last_model_idx = num_pyramid_models - 1;
        state.pyramid_requests.infer_requests[last_model_idx] = state.base_request;
        if (is_piped) {
            state.pyramid_requests.pipeline_requests[last_model_idx] = state.base_pipeline_request;
        }

        const size_t num_inputs = compiled_model->inputs().size();
        for (size_t input_idx = 0; input_idx < num_inputs; ++input_idx) {
            const auto main_input = compiled_model->inputs()[input_idx];
            state.pyramid_requests.anchors.push_back(state.base_request->get_tensor(main_input));
            if (is_piped) {
                state.pyramid_requests.anchors.push_back(state.base_pipeline_request->get_tensor(main_input));
            }
        }
    }
}

void ensure_hfa_requests(ov::npuw::v1::subgraphs::InferContext& ctx, RuntimeState& state) {
    if (state.hfa_requests.infer_requests[HFARequestSet::REGULAR_TILE]) {
        return;
    }

    ensure_base_requests(ctx, state);

    const auto& pipeline = get_subgraph_pipeline(ctx, ctx.real_subgraph_idx);
    const auto* hfa = ov::npuw::attn::get_compiled_hfa(pipeline.context);
    OPENVINO_ASSERT(hfa != nullptr, "Missing compiled HFA state");
    OPENVINO_ASSERT(hfa->is_valid(), "HFA configuration must be valid");

    auto& request = get_request(ctx);
    const bool is_piped = request.is_subrequest_pipelined(ctx.real_subgraph_idx);

    state.hfa_requests.infer_requests[HFARequestSet::FINAL_TILE] = state.base_request;
    if (is_piped) {
        state.hfa_requests.pipeline_requests[HFARequestSet::FINAL_TILE] = state.base_pipeline_request;
    }

    auto create_tile_requests = [&](const auto& model, HFARequestSet::TileIdx idx) {
        if (!model) {
            return;
        }
        auto& tile_request = state.hfa_requests.infer_requests[idx];
        auto& pipeline_request = state.hfa_requests.pipeline_requests[idx];
        tile_request = model->create_infer_request();
        if (is_piped) {
            pipeline_request = model->create_infer_request();
        }
        // The regular and the final tile models share the same leading input layout by construction
        // (see build_tile_param_mapping) - the final tile model may only have extra trailing inputs.
        // The dequantization inputs of an int8-compressed KV cache are appended to the regular and the masked
        // tile models only. They are fed per tile in process_tile and have no counterpart in the final tile model.
        const size_t quant_input_count = hfa->_sdpa_attention_info.quant_input_count();
        OPENVINO_ASSERT(model->inputs().size() >= quant_input_count,
                        "HFA: tile model has fewer inputs than dequantization inputs");
        const size_t num_inputs = model->inputs().size() - quant_input_count;
        OPENVINO_ASSERT(hfa->_compiled_final_tile_model->inputs().size() >= num_inputs,
                        "HFA: final tile model must expose at least the regular tile model's inputs");
        for (size_t input_idx = 0; input_idx < num_inputs; ++input_idx) {
            const auto tile_input = model->inputs()[input_idx];
            const auto final_tile_input = hfa->_compiled_final_tile_model->inputs()[input_idx];

            // Regular tile KV inputs (f16) differ from final tile KV inputs (f32), and may also
            // differ in shape whenever past_tile_size < final_tile_size (SWA short-past case).
            // Skip sharing on mismatch; those ports are set per-tile in process_tile instead.
            if (tile_input.get_element_type() != final_tile_input.get_element_type() ||
                tile_input.get_partial_shape() != final_tile_input.get_partial_shape()) {
                continue;
            }

            auto main_tensor = state.base_request->get_tensor(final_tile_input);
            tile_request->set_tensor(tile_input, main_tensor);

            if (is_piped) {
                auto pipeline_tensor = state.base_pipeline_request->get_tensor(final_tile_input);
                pipeline_request->set_tensor(tile_input, pipeline_tensor);
            }
        }
    };
    create_tile_requests(hfa->_compiled_tile_model, HFARequestSet::REGULAR_TILE);
    create_tile_requests(hfa->_compiled_masked_tile_model, HFARequestSet::MASKED_TILE);

    if (!state.hfa_runtime_ctx.has_value()) {
        state.hfa_runtime_ctx.emplace();
    }

    state.hfa_runtime_ctx->initialize_mask_cache(
        *hfa,
        request.subgraph_device(ctx.real_subgraph_idx),
        [&request](const ov::element::Type& dtype, const ov::Shape& shape, const std::string& device) {
            return request.allocate_mem(dtype, shape, device);
        });

    const auto& tile_in = hfa->_sdpa_attention_info._tile_input_indices;
    const auto n_tile_in = hfa->_compiled_tile_model->inputs().size();
    OPENVINO_ASSERT(tile_in.acc < n_tile_in && tile_in.max < n_tile_in && tile_in.d < n_tile_in,
                    "HFA tile input index out of range");
    auto state_acc = state.hfa_requests.infer_requests[HFARequestSet::REGULAR_TILE]->get_tensor(
        hfa->_compiled_tile_model->inputs()[tile_in.acc]);
    auto state_max = state.hfa_requests.infer_requests[HFARequestSet::REGULAR_TILE]->get_tensor(
        hfa->_compiled_tile_model->inputs()[tile_in.max]);
    auto state_sum = state.hfa_requests.infer_requests[HFARequestSet::REGULAR_TILE]->get_tensor(
        hfa->_compiled_tile_model->inputs()[tile_in.d]);

    runtime::host_flash_attention::HFARuntimeContext::initialize_state_tensors(state_acc, state_max, state_sum);
    runtime::host_flash_attention::HFARuntimeContext::StateBuffers initial_buffers{state_acc, state_max, state_sum};
    state.hfa_runtime_ctx->initialize_state_buffers(
        initial_buffers,
        *hfa,
        request.subgraph_device(ctx.real_subgraph_idx),
        [&request](const ov::element::Type& dtype, const ov::Shape& shape, const std::string& device) {
            return request.allocate_mem(dtype, shape, device);
        });
}

void prepare_dynamic(ov::npuw::v1::subgraphs::InferContext& ctx) {
    auto& state = get_runtime_state(ctx);
    ensure_dynamic_selector(ctx, state);
    state.attention_selector->prepare(get_request(ctx).history_size());
    state.cached_attention_mask = {};
}

void prepare_pyramid(ov::npuw::v1::subgraphs::InferContext& ctx) {
    auto& request = get_request(ctx);
    auto& state = get_runtime_state(ctx);
    ensure_pyramid_selector(ctx, state);
    ensure_pyramid_requests(ctx, state);
    state.pyramid_selector->prepare(request.history_size());
    state.cached_attention_mask = {};

    const auto pyramid_id = state.pyramid_selector->pyramid_id();
    request.set_active_subrequest(ctx.real_subgraph_idx, state.pyramid_requests.infer_requests.at(pyramid_id));
    if (request.is_subrequest_pipelined(ctx.real_subgraph_idx)) {
        request.set_pipeline_subrequest(ctx.real_subgraph_idx, state.pyramid_requests.pipeline_requests.at(pyramid_id));
    }
}

void prepare_hfa(ov::npuw::v1::subgraphs::InferContext& ctx) {
    auto& request = get_request(ctx);
    auto& state = get_runtime_state(ctx);
    ensure_hfa_selector(ctx, state);
    ensure_hfa_requests(ctx, state);
    state.hfa_selector->prepare(request.history_size());
    state.cached_attention_mask = {};
    if (state.hfa_runtime_ctx) {
        state.hfa_runtime_ctx->clear_mask_cache();
    }
    request.set_active_subrequest(ctx.real_subgraph_idx, state.base_request);
    if (request.is_subrequest_pipelined(ctx.real_subgraph_idx)) {
        request.set_pipeline_subrequest(ctx.real_subgraph_idx, state.base_pipeline_request);
    }
}

void extract_and_copy_tile(const ov::SoPtr<ov::ITensor>& source_tensor,
                           const ov::SoPtr<ov::ITensor>& dest_tensor,
                           uint32_t sequence_dim,
                           int64_t sequence_offset,
                           int64_t sequence_length,
                           const std::string& tensor_name) {
    OPENVINO_ASSERT(sequence_offset >= 0 && sequence_length >= 0,
                    "HFA tile extraction error: negative window for '",
                    tensor_name,
                    "' (offset=",
                    sequence_offset,
                    ", length=",
                    sequence_length,
                    ")");
    if (!dest_tensor->is_continuous()) {
        OPENVINO_THROW("HFA tile extraction error: destination tensor for '",
                       tensor_name,
                       "' is not continuous - cannot perform direct copy");
    }

    auto source_view = ov::npuw::util::view(source_tensor, sequence_dim, sequence_offset, sequence_length);
    const auto dest_type = dest_tensor->get_element_type();
    const auto source_type = source_tensor->get_element_type();

    if (dest_type == source_type) {
        ov::npuw::util::copy_tensor_by_dim(source_view, dest_tensor, sequence_dim, sequence_dim);
        return;
    }

    LOG_WARN("Performing type conversion for " << tensor_name << " tile: " << source_type << " -> " << dest_type);
    auto intermediate_tensor = ov::Tensor(source_type, source_view->get_shape());
    ov::npuw::util::copy_tensor_by_dim(source_view,
                                       ov::get_tensor_impl(intermediate_tensor),
                                       sequence_dim,
                                       sequence_dim);

    const size_t total_elements = intermediate_tensor.get_size();
    if (dest_type == ov::element::f32 && source_type == ov::element::f16) {
        auto src_data = intermediate_tensor.data<ov::float16>();
        auto dst_data = dest_tensor->data<float>();
        for (size_t i = 0; i < total_elements; ++i) {
            dst_data[i] = static_cast<float>(src_data[i]);
        }
        return;
    }
    if (dest_type == ov::element::f16 && source_type == ov::element::f32) {
        auto src_data = intermediate_tensor.data<float>();
        auto dst_data = dest_tensor->data<ov::float16>();
        for (size_t i = 0; i < total_elements; ++i) {
            dst_data[i] = static_cast<ov::float16>(src_data[i]);
        }
        return;
    }
    OPENVINO_THROW("Unsupported type conversion for ", tensor_name, " tile: ", source_type, " -> ", dest_type);
}

bool can_reuse_tensor_zero_copy(const ov::SoPtr<ov::ITensor>& source_tensor,
                                const ov::SoPtr<ov::ITensor>& dest_tensor,
                                uint32_t sequence_dim,
                                int64_t sequence_offset,
                                int64_t tile_length) {
    const auto source_shape = source_tensor->get_shape();
    NPUW_ASSERT(sequence_dim < source_shape.size());
    const int64_t source_full_length = static_cast<int64_t>(source_shape[sequence_dim]);
    return (sequence_offset == 0 && tile_length == source_full_length &&
            dest_tensor->get_element_type() == source_tensor->get_element_type());
}

ov::npuw::v1::subgraphs::RuntimeBehaviorFactory make_runtime_factory() {
    return [](const ov::npuw::v1::subgraphs::Context& ctx) -> ov::npuw::v1::subgraphs::ISubgraphBehavior::Ptr {
        class AttnBehavior final : public ov::npuw::v1::subgraphs::ISubgraphBehavior {
        public:
            explicit AttnBehavior(BehaviorKind kind) : m_kind(kind) {}

            void prepare(ov::npuw::v1::subgraphs::InferContext& ctx) override {
                switch (m_kind) {
                case BehaviorKind::Dynamic:
                    prepare_dynamic(ctx);
                    return;
                case BehaviorKind::Pyramid:
                    prepare_pyramid(ctx);
                    return;
                case BehaviorKind::HFA:
                    prepare_hfa(ctx);
                    return;
                }
                OPENVINO_THROW("Unsupported attention behavior kind");
            }

            bool bind_function_input(ov::npuw::v1::subgraphs::InferContext& ctx,
                                     std::size_t input_idx,
                                     const ov::SoPtr<ov::ITensor>& tensor) override {
                auto& state = get_runtime_state(ctx);
                const auto& compiled_model = get_compiled_submodel(ctx, ctx.real_subgraph_idx);
                const auto& pipeline = get_subgraph_pipeline(ctx, ctx.real_subgraph_idx);
                switch (m_kind) {
                case BehaviorKind::Dynamic:
                    if (const auto* dynamic = ov::npuw::attn::get_compiled_dynamic(pipeline.context)) {
                        // Block-split KV cache (SplitKVCacheIntoBlocks) is incompatible with this path
                        // because it replaces the single past-KV parameter with N block parameters and
                        // leaves dynamic->params empty.  Block mode is only supported with Pyramid/HFA.
                        NPUW_ASSERT(!dynamic->params.empty() &&
                                    "Dynamic attention does not support block-based KV cache. "
                                    "Use Pyramid or HFA attention with NPUW_LLM_ENABLE_BLOCK_BASED_KV_CACHE.");
                        auto& io =
                            get_behavior_io(state, ctx.subgraph_idx, get_param_base(ctx, ctx.real_subgraph_idx), 0u);
                        ensure_dynamic_selector(ctx, state);
                        auto kv_param_it =
                            std::find_if(dynamic->params.begin(), dynamic->params.end(), [&](const auto& p) {
                                return p.idx == input_idx;
                            });
                        const bool is_kv_param = (kv_param_it != dynamic->params.end());
                        const bool is_mask = (input_idx == dynamic->mask_idx);
                        const auto& iport = compiled_model->inputs()[input_idx];
                        if (is_mask) {
                            // Mask requires context-dependent construction — defer to prologue()
                            io.inputs.at(input_idx) = tensor;
                        } else if (is_kv_param) {
                            const auto& param = *kv_param_it;
                            const auto pos_id = state.attention_selector->length();
                            if (pos_id == -1) {
                                // Fallback: dynamic range not identified — bind full tensor
                                ctx.target_request->set_tensor(iport, tensor);
                            } else {
                                const auto past_len = state.attention_selector->past_length();
                                const auto& view = ov::npuw::util::view(tensor, param.dim, 0, past_len);
                                const auto& shape = view->get_shape();
                                const bool do_copy = get_request(ctx).subgraph_needs_copy(ctx.subgraph_idx) &&
                                                     !get_request(ctx).attention_no_copy();
                                if (do_copy && ov::shape_size(shape) > 0) {
                                    const auto& dst = ctx.target_request->get_tensor(iport);
                                    NPUW_ASSERT(dst._ptr && "target request returned null tensor for KV param port — "
                                                            "request may be uninitialized");
                                    dst->set_shape(shape);
                                    view->copy_to(dst._ptr);
                                } else if (do_copy && ov::shape_size(shape) == 0) {
                                    ctx.target_request->get_tensor(iport)->set_shape(shape);
                                } else {
                                    ctx.target_request->set_tensor(iport, view);
                                }
                            }
                        } else {
                            // Non-KV, non-mask: bind directly
                            ctx.target_request->set_tensor(iport, tensor);
                        }
                        return true;
                    }
                    return false;
                case BehaviorKind::Pyramid:
                    if (const auto* pyramid = ov::npuw::attn::get_compiled_pyramid(pipeline.context)) {
                        auto& io =
                            get_behavior_io(state, ctx.subgraph_idx, get_param_base(ctx, ctx.real_subgraph_idx), 0u);
                        ensure_pyramid_selector(ctx, state);
                        const auto pyramid_id = state.pyramid_selector->pyramid_id();
                        // Compare against the *global* (original model) mask index, not the
                        // per-variant local one: block-mode variants may have dropped surplus
                        // KV block parameters, shifting local indices relative to input_idx
                        // (which is always a global/original-model index here).
                        const bool is_mask = (input_idx == pyramid->global_mask_idx);
                        if (pyramid->is_block_mode()) {
                            // Block KV mode: bind block tensors directly to variant ports;
                            // mask and other inputs fall through to the non-KV handling below.
                            using namespace ov::npuw::runtime;
                            NPUW_ASSERT(state.pyramid_selector->this_case() ==
                                            pyramid_attention::Selector::Case::PREFILL &&
                                        "Pyramid block KV cache is only supported in PREFILL. "
                                        "For GENERATE use NPUW_LLM_GENERATE_PYRAMID=YES.");
                            // Single global->variant parameter port map covers mask, retained KV
                            // blocks, and everything else (surplus KV block parameters may have
                            // been dropped for this variant, shifting indices). A dropped KV block
                            // simply has no entry here — distinguish that from "not a block input
                            // at all" via is_key/value_block_global_idx().
                            const auto& param_port_map = pyramid->param_port_map_at(pyramid_id);
                            auto it = param_port_map.find(input_idx);
                            if (it == param_port_map.end()) {
                                NPUW_ASSERT((pyramid->is_key_block_global_idx(input_idx) ||
                                             pyramid->is_value_block_global_idx(input_idx)) &&
                                            "Pyramid block-mode variant is missing a parameter port mapping "
                                            "for a non-block input; process_pyramid_model must populate "
                                            "global_to_local_param_idx for every retained parameter");
                                // Known KV block, but dropped for this variant — consume silently.
                            } else if (is_mask) {
                                io.inputs.at(input_idx) = tensor;
                            } else {
                                const auto& pyramid_iport = pyramid->_compiled_models[pyramid_id]->inputs()[it->second];
                                ctx.target_request->set_tensor(pyramid_iport, tensor);
                            }
                        } else {
                            // Contiguous KV mode: look up whether input_idx is a KV param
                            // and retrieve its sequence dimension via the virtual interface.
                            const auto dim_opt = pyramid->kv_param_dim(pyramid_id, input_idx);
                            const bool is_kv_param = dim_opt.has_value();
                            // ctx.target_request was created from _compiled_models[pyramid_id], so it must
                            // be addressed with that model's own ports. A port of the main compiled model is
                            // only resolved by a friendly/tensor name match, which is not guaranteed once the
                            // variants are imported from a cache as separate blobs. Contiguous variants keep
                            // the main model's parameter order, so input_idx is a valid local index. For the
                            // last pyramid model _compiled_models[pyramid_id] == the main compiled model.
                            const auto& pyramid_iport = pyramid->_compiled_models[pyramid_id]->inputs()[input_idx];
                            if (is_mask) {
                                // Mask requires context-dependent construction — defer to prologue()
                                io.inputs.at(input_idx) = tensor;
                            } else if (is_kv_param) {
                                const auto dim = dim_opt.value();
                                using namespace ov::npuw::runtime;
                                if (state.pyramid_selector->length() == -1) {
                                    // Fallback: dynamic range not identified — bind directly
                                    ctx.target_request->set_tensor(pyramid_iport, tensor);
                                } else {
                                    // Pyramid dynamic range identified
                                    const auto past_len = state.pyramid_selector->past_length();
                                    const auto this_case = state.pyramid_selector->this_case();

                                    // Strided I/O is available for non-last pyramid models compiled with
                                    // enable_strides_for. The last model reuses the main compiled subgraph (compiled
                                    // without enable_strides_for), so it always falls back to the copy path.
                                    const bool use_tensor_view =
                                        pyramid->_can_use_tensor_view && (pyramid_id < pyramid->num_models() - 1);

                                    const auto& input_shape = tensor->get_shape();
                                    // The shared pyramid_selector's past_len is sized for the global/non-SWA
                                    // context growth; an SWA function's physical KV buffer is capped at its
                                    // window size, which can be smaller. Clamp to the tensor's actual size so
                                    // we never request a view longer than what is physically allocated.
                                    const int64_t effective_past_len =
                                        std::min(past_len, static_cast<int64_t>(input_shape[dim]));
                                    if (this_case == pyramid_attention::Selector::Case::PREFILL) {
                                        if (static_cast<int64_t>(input_shape[dim]) == effective_past_len) {
                                            ctx.target_request->set_tensor(pyramid_iport, tensor);
                                        } else {
                                            const auto& view = ov::npuw::util::view(tensor, dim, 0, effective_past_len);
                                            const auto& shape = view->get_shape();
                                            if (ov::shape_size(shape) == 0) {
                                                ctx.target_request->get_tensor(pyramid_iport)->set_shape(shape);
                                            } else if (use_tensor_view) {
                                                LOG_DEBUG("Use tensor view: past_len=" << effective_past_len);
                                                ctx.target_request->set_tensor(pyramid_iport, view);
                                            } else {
                                                const auto& dst = ctx.target_request->get_tensor(pyramid_iport);
                                                ov::npuw::util::copy_tensor_by_dim(view,
                                                                                   dst,
                                                                                   static_cast<uint32_t>(dim),
                                                                                   static_cast<uint32_t>(dim));
                                            }
                                        }
                                    } else {
                                        NPUW_ASSERT(this_case == pyramid_attention::Selector::Case::GENERATE);
                                        NPUW_ASSERT(static_cast<int64_t>(input_shape[dim]) != past_len);
                                        const auto& dst = ctx.target_request->get_tensor(pyramid_iport);
                                        if (dst->get_shape() == input_shape) {
                                            ctx.target_request->set_tensor(pyramid_iport, tensor);
                                        } else if (use_tensor_view) {
                                            const auto model_past_len =
                                                static_cast<int64_t>(pyramid->get_context_length(pyramid_id)) -
                                                static_cast<int64_t>(pyramid->compiled_query_size_at(pyramid_id));
                                            LOG_DEBUG("Use tensor view: past_len=" << past_len << " model_past_len="
                                                                                   << model_past_len);
                                            ctx.target_request->set_tensor(
                                                pyramid_iport,
                                                ov::npuw::util::view(tensor, dim, 0, model_past_len));
                                        } else {
                                            // Same SWA-buffer-capping concern as the PREFILL branch above.
                                            const auto& view = ov::npuw::util::view(tensor, dim, 0, effective_past_len);
                                            const auto& dst_slice =
                                                ov::npuw::util::view(dst, dim, 0, effective_past_len);
                                            ov::npuw::util::copy_tensor_by_dim(view,
                                                                               dst_slice,
                                                                               static_cast<uint32_t>(dim),
                                                                               static_cast<uint32_t>(dim));
                                        }
                                    }
                                }
                            } else {
                                // Non-KV, non-mask: bind directly
                                ctx.target_request->set_tensor(pyramid_iport, tensor);
                            }
                        }
                        return true;
                    }
                    return false;
                case BehaviorKind::HFA:
                    if (const auto* hfa = ov::npuw::attn::get_compiled_hfa(pipeline.context)) {
                        auto& io = get_behavior_io(state,
                                                   ctx.subgraph_idx,
                                                   get_param_base(ctx, ctx.real_subgraph_idx),
                                                   hfa->_compiled_final_tile_model->outputs().size());
                        // HFA stores all inputs including block KV tensors
                        // (past_key_blocks / past_value_blocks vectors handled transparently
                        //  since every input_idx is stored and looked up by index in run())
                        io.inputs.at(input_idx) = tensor;
                        return true;
                    }
                    return false;
                }
                OPENVINO_THROW("Unsupported attention behavior kind");
            }

            bool bind_function_output(ov::npuw::v1::subgraphs::InferContext& ctx,
                                      std::size_t output_idx,
                                      const ov::SoPtr<ov::ITensor>& tensor) override {
                if (m_kind != BehaviorKind::Pyramid) {
                    return false;
                }
                const auto& pipeline = get_subgraph_pipeline(ctx, ctx.real_subgraph_idx);
                const auto* pyramid = ov::npuw::attn::get_compiled_pyramid(pipeline.context);
                if (pyramid == nullptr) {
                    return false;
                }
                // The active subrequest is a pyramid variant: bind its own output port rather than
                // the main compiled model's one (see bind_function_input for the rationale).
                // Pyramid variants differ only in the past KV length, so their outputs have the
                // same shape and element type as the main model's ones.
                auto& state = get_runtime_state(ctx);
                ensure_pyramid_selector(ctx, state);
                const auto pyramid_id = state.pyramid_selector->pyramid_id();
                const auto& pyramid_oport = pyramid->_compiled_models[pyramid_id]->outputs()[output_idx];
                NPUW_ASSERT(pyramid_oport.get_partial_shape() == ov::PartialShape(tensor->get_shape()) &&
                            pyramid_oport.get_element_type() == tensor->get_element_type() &&
                            "Pyramid attention variant output must match the function output");
                ctx.target_request->set_tensor(pyramid_oport, tensor);
                return true;
            }

            void prologue(ov::npuw::v1::subgraphs::InferContext& ctx) override {
                if (ctx.opaque_prologue) {
                    ctx.opaque_prologue();
                }
                auto& state = get_runtime_state(ctx);
                const auto& compiled_model = get_compiled_submodel(ctx, ctx.real_subgraph_idx);
                const auto& pipeline = get_subgraph_pipeline(ctx, ctx.real_subgraph_idx);
                auto& io = get_behavior_io(state, ctx.subgraph_idx, get_param_base(ctx, ctx.real_subgraph_idx), 0u);
                switch (m_kind) {
                case BehaviorKind::Dynamic:
                    if (const auto* dynamic = ov::npuw::attn::get_compiled_dynamic(pipeline.context)) {
                        NPUW_ASSERT(dynamic->mask_idx < io.inputs.size() &&
                                    "Attention mask_idx is out of range for the routed function parameters");
                        auto mask_iport = compiled_model->inputs().at(dynamic->mask_idx);
                        const auto& graph_mask = io.inputs.at(dynamic->mask_idx);
                        const auto this_case = state.attention_selector->this_case();
                        auto pos_id = state.attention_selector->length();

                        if (pos_id == -1) {
                            ctx.target_request->set_tensor(mask_iport, graph_mask);
                            return;
                        }

                        const auto past_len = state.attention_selector->past_length();
                        const auto present_len = dynamic->query_size;
                        auto set_or_copy = [&](const ov::SoPtr<ov::ITensor>& view) {
                            if (!get_request(ctx).subgraph_needs_copy(ctx.subgraph_idx)) {
                                ctx.target_request->set_tensor(mask_iport, view);
                            } else {
                                const auto& dst = ctx.target_request->get_tensor(mask_iport);
                                NPUW_ASSERT(
                                    dst._ptr &&
                                    "target request returned null tensor for mask port — request may be uninitialized");
                                dst->set_shape(view->get_shape());
                                view->copy_to(dst._ptr);
                            }
                        };

                        using namespace ov::npuw::runtime;
                        if (this_case == attention::Selector::Case::GENERATE) {
                            set_or_copy(ov::npuw::util::view(ov::get_tensor_impl(dynamic->attend_all),
                                                             ATTN_KV_DIM,
                                                             0,
                                                             past_len + 1));
                            return;
                        }
                        if (this_case == attention::Selector::Case::PREFILL) {
                            if (state.cached_attention_mask) {
                                ctx.target_request->set_tensor(mask_iport, state.cached_attention_mask);
                                return;
                            }

                            auto full_mask_shape = graph_mask->get_shape();
                            auto actual_mask_shape = full_mask_shape;
                            actual_mask_shape[ATTN_KV_DIM] = present_len + past_len;

                            const auto& dst = ctx.target_request->get_tensor(mask_iport);
                            dst->set_shape(actual_mask_shape);

                            const auto& present_dst_view =
                                ov::npuw::util::view(dst, ATTN_KV_DIM, past_len, present_len);
                            const auto& present_src_view =
                                ov::npuw::util::view(graph_mask,
                                                     ATTN_KV_DIM,
                                                     full_mask_shape[ATTN_KV_DIM] - present_len,
                                                     present_len);
                            NPUW_ASSERT(present_dst_view._ptr && "null tensor view for present mask segment — target "
                                                                 "request tensor may be uninitialized or zero-sized");
                            present_src_view->copy_to(present_dst_view._ptr);

                            if (past_len > 0) {
                                const auto& past_dst_view = ov::npuw::util::view(dst, ATTN_KV_DIM, 0, past_len);
                                const auto& past_src_view = ov::npuw::util::view(graph_mask, ATTN_KV_DIM, 0, past_len);
                                NPUW_ASSERT(past_dst_view._ptr && "null tensor view for past mask segment — target "
                                                                  "request tensor may be uninitialized or zero-sized");
                                past_src_view->copy_to(past_dst_view._ptr);
                            }
                            state.cached_attention_mask = dst;
                            return;
                        }
                    }
                    return;
                case BehaviorKind::Pyramid:
                    if (const auto* pyramid = ov::npuw::attn::get_compiled_pyramid(pipeline.context)) {
                        const auto pyramid_id = state.pyramid_selector->pyramid_id();
                        const std::size_t mask_idx_local = pyramid->mask_idx_local_at(pyramid_id);
                        auto mask_iport = pyramid->_compiled_models[pyramid_id]->inputs()[mask_idx_local];
                        // io.inputs is indexed by the *global* (original model) input_idx — the same
                        // index bind_function_input used when it deferred the mask tensor via
                        // io.inputs.at(input_idx) = tensor. mask_idx_local above is the variant-LOCAL
                        // port index and must NOT be used here (block-mode variants may have dropped
                        // surplus KV block parameters, so local != global in general).
                        const auto& graph_mask = io.inputs.at(pyramid->global_mask_idx);
                        const auto this_case = state.pyramid_selector->this_case();
                        // Original (pre-PropagateSliceUp) query/chunk size. Safe to use for GENERATE
                        // too: decode graphs are never touched by PropagateSliceUp, so the per-tier
                        // query axis and this top-level value are always equal there.
                        const auto present_len = pyramid->original_query_length;
                        const auto& dst = ctx.target_request->get_tensor(mask_iport);

                        auto copy_mask_segment = [&](std::size_t dst_offset,
                                                     std::size_t src_offset,
                                                     std::size_t length) {
                            if (length == 0) {
                                return;
                            }
                            const auto& dst_view = ov::npuw::util::view(dst, ATTN_KV_DIM, dst_offset, length);
                            const auto& src_view = ov::npuw::util::view(graph_mask, ATTN_KV_DIM, src_offset, length);
                            ov::npuw::util::copy_tensor_by_dim(src_view, dst_view, ATTN_KV_DIM, ATTN_KV_DIM);
                        };

                        if (state.pyramid_selector->length() == -1) {
                            ctx.target_request->set_tensor(mask_iport, graph_mask);
                            return;
                        }

                        const auto past_len = state.pyramid_selector->past_length();
                        if (state.cached_attention_mask) {
                            ctx.target_request->set_tensor(mask_iport, state.cached_attention_mask);
                            return;
                        }

                        const auto full_mask_shape = graph_mask->get_shape();
                        using namespace ov::npuw::runtime;
                        if (this_case == pyramid_attention::Selector::Case::GENERATE) {
                            const auto dst_shape = dst->get_shape();
                            if (dst_shape == full_mask_shape) {
                                ctx.target_request->set_tensor(mask_iport, graph_mask);
                                state.cached_attention_mask = graph_mask;
                                return;
                            }

                            const std::size_t dst_present_offset = dst_shape[ATTN_KV_DIM] - present_len;
                            copy_mask_segment(dst_present_offset,
                                              full_mask_shape[ATTN_KV_DIM] - present_len,
                                              present_len);
                            copy_mask_segment(0, 0, dst_present_offset);
                            state.cached_attention_mask = dst;
                            return;
                        }
                        if (this_case == pyramid_attention::Selector::Case::PREFILL) {
                            if (pyramid->_data_left_aligned) {
                                copy_mask_segment(0, 0, pyramid->get_context_length(pyramid_id));
                            } else {
                                // Clamp past_len to this SWA tier's window
                                const auto context_length = pyramid->get_context_length(pyramid_id);
                                const auto effective_past_len =
                                    std::min<std::size_t>(static_cast<std::size_t>(past_len),
                                                          context_length - present_len);
                                copy_mask_segment(effective_past_len,
                                                  full_mask_shape[ATTN_KV_DIM] - present_len,
                                                  present_len);
                                copy_mask_segment(0, 0, effective_past_len);
                            }
                            state.cached_attention_mask = dst;
                            return;
                        }
                        OPENVINO_ASSERT(false, "Unsupported pyramid attention case");
                    }
                    return;
                case BehaviorKind::HFA:
                    return;
                }
                OPENVINO_THROW("Unsupported attention behavior kind");
            }

            void run(ov::npuw::v1::subgraphs::InferContext& ctx) override {
                switch (m_kind) {
                case BehaviorKind::Dynamic:
                case BehaviorKind::Pyramid:
                    ctx.legacy_infer();
                    return;
                case BehaviorKind::HFA:
                    if (const auto* hfa_desc = ov::npuw::attn::get_compiled_hfa(
                            get_subgraph_pipeline(ctx, ctx.real_subgraph_idx).context)) {
                        auto& state = get_runtime_state(ctx);
                        auto& io = get_behavior_io(state,
                                                   ctx.subgraph_idx,
                                                   get_param_base(ctx, ctx.real_subgraph_idx),
                                                   hfa_desc->_compiled_final_tile_model->outputs().size());

                        OPENVINO_ASSERT(hfa_desc->is_valid(), "HFA configuration must be valid");
                        // GENERATE (decoding) is not supported yet: the past-tile math below
                        // assumes past_total_length always divides evenly by past_tile_size --
                        // true for PREFILL chunking, but not for GENERATE, where the actual past
                        // length grows one token at a time and can land in the middle of a block.
                        OPENVINO_ASSERT(
                            state.hfa_selector->this_case() == runtime::host_flash_attention::Selector::Case::PREFILL &&
                            "HFA does not support GENERATE (decoding) yet — use Pyramid or Dynamic attention "
                            "for the generate stage.");
                        // past_tile_size: chunk size for REGULAR tiles -- e.g. the SWA window
                        // capacity for a sliding-window layer, which may differ from the query
                        // chunk size shared by every layer (present_tile_size / final_tile_size).
                        const int64_t past_tile_size = hfa_desc->_past_tile_size;
                        const int64_t final_tile_size = hfa_desc->_final_tile_size;
                        const int64_t present_tile_size =
                            static_cast<int64_t>(hfa_desc->_sdpa_attention_info._query_size);
                        OPENVINO_ASSERT(final_tile_size == present_tile_size,
                                        "HFA: final tile size must equal the query size (PREFILL-only)");

                        const auto& hfa_inputs = io.inputs;
                        // The SDPA parameter indices refer to the parameters of the attention function, which is
                        // what io.inputs holds. Name the parameter when an index is out of range.
                        auto hfa_input = [&](std::size_t idx, const char* what) -> const ov::SoPtr<ov::ITensor>& {
                            OPENVINO_ASSERT(idx < hfa_inputs.size(),
                                            "HFA: the ",
                                            what,
                                            " parameter has index ",
                                            idx,
                                            ", but the attention function has only ",
                                            hfa_inputs.size(),
                                            " inputs");
                            return hfa_inputs[idx];
                        };
                        const auto& sdpa_info = hfa_desc->_sdpa_attention_info;
                        const auto& sdpa_in = sdpa_info._sdpa_indices;

                        // Collect all KV block tensors (works for single-block and multi-block cases)
                        NPUW_ASSERT(!sdpa_in.past_key_blocks.empty() && !sdpa_in.past_value_blocks.empty() &&
                                    "SDPA indices must have at least one past_key/value block");
                        NPUW_ASSERT(sdpa_in.past_key_blocks.size() == sdpa_in.past_value_blocks.size() &&
                                    "Number of past key blocks must match number of past value blocks");
                        std::vector<ov::SoPtr<ov::ITensor>> past_key_blocks;
                        std::vector<ov::SoPtr<ov::ITensor>> past_value_blocks;
                        for (size_t i = 0; i < sdpa_in.past_key_blocks.size(); ++i) {
                            past_key_blocks.push_back(hfa_input(sdpa_in.past_key_blocks[i], "past key"));
                            past_value_blocks.push_back(hfa_input(sdpa_in.past_value_blocks[i], "past value"));
                        }
                        // Dequantization parameters of an int8-compressed past KV cache, one tensor per past block
                        // (all empty for an uncompressed cache). They are tiled like the data they belong to.
                        auto collect_blocks = [&](const std::vector<std::size_t>& indices, const char* what) {
                            std::vector<ov::SoPtr<ov::ITensor>> blocks;
                            for (const auto idx : indices) {
                                blocks.push_back(hfa_input(idx, what));
                            }
                            return blocks;
                        };
                        const auto past_key_scale_blocks =
                            collect_blocks(sdpa_in.past_key_scale_blocks, "past key scale");
                        const auto past_key_zp_blocks =
                            collect_blocks(sdpa_in.past_key_zp_blocks, "past key zero-point");
                        const auto past_value_scale_blocks =
                            collect_blocks(sdpa_in.past_value_scale_blocks, "past value scale");
                        const auto past_value_zp_blocks =
                            collect_blocks(sdpa_in.past_value_zp_blocks, "past value zero-point");
                        auto query_tensor = hfa_input(sdpa_in.query, "query");
                        auto present_key_tensor = hfa_input(sdpa_in.present_key, "present key");
                        auto attention_mask_tensor = hfa_input(sdpa_in.attention_mask, "attention mask");
                        auto present_value_tensor = hfa_input(sdpa_in.present_value, "present value");
                        const uint32_t K_SEQ_DIM = static_cast<uint32_t>(sdpa_info._k_seq_dim);
                        OPENVINO_ASSERT(K_SEQ_DIM < present_key_tensor->get_shape().size(),
                                        "HFA: K sequence dimension is out of range for the present key tensor");
                        for (const auto& k_block : past_key_blocks) {
                            OPENVINO_ASSERT(K_SEQ_DIM < k_block->get_shape().size(),
                                            "HFA: K sequence dimension is out of range for a past key tensor");
                        }

                        // total_kv_length controls how many KV tiles HFA processes.
                        // Use min(global_context_length, layer_bound_kv_length) to satisfy both constraints:
                        // 1) Global layers: do not exceed real conversation length when block capacity is rounded up.
                        // 2) SWA layers: do not exceed KV that is actually bound in layer tensors (the sliding
                        //    window's past capacity may be smaller than the global/full-attention context).
                        int64_t layer_bound_kv_length =
                            static_cast<int64_t>(present_key_tensor->get_shape()[K_SEQ_DIM]);
                        for (const auto& k_block : past_key_blocks) {
                            layer_bound_kv_length += static_cast<int64_t>(k_block->get_shape()[K_SEQ_DIM]);
                        }
                        const int64_t global_context_length = state.hfa_selector->context_length();
                        const int64_t total_kv_length = std::min(global_context_length, layer_bound_kv_length);

                        const int64_t past_total_length = total_kv_length - present_tile_size;
                        OPENVINO_ASSERT(
                            past_tile_size > 0 ? (past_total_length % past_tile_size == 0) : (past_total_length == 0),
                            "HFA: past length must be a multiple of the past tile size");
                        const int64_t past_full_tiles = (past_tile_size > 0) ? (past_total_length / past_tile_size) : 0;

                        auto& regular_tile_request = state.hfa_requests.infer_requests[HFARequestSet::REGULAR_TILE];
                        auto& final_tile_request = state.hfa_requests.infer_requests[HFARequestSet::FINAL_TILE];
                        auto attention_output_tensor =
                            final_tile_request->get_tensor(hfa_desc->_compiled_final_tile_model->outputs()[0]);
                        const auto& tile_in = sdpa_info._tile_input_indices;
                        const auto& tile_out = sdpa_info._tile_output_indices;
                        const auto n_in = hfa_desc->_compiled_tile_model->inputs().size();
                        const auto n_out = hfa_desc->_compiled_tile_model->outputs().size();
                        OPENVINO_ASSERT(
                            tile_in.q < n_in && tile_in.acc < n_in && tile_in.max < n_in && tile_in.d < n_in,
                            "HFA tile input index out of range");
                        OPENVINO_ASSERT(tile_out.acc < n_out && tile_out.max < n_out && tile_out.d < n_out,
                                        "HFA tile output index out of range");

                        ov::SoPtr<ov::ITensor> state_acc, state_max, state_sum;
                        if (state.hfa_runtime_ctx && state.hfa_runtime_ctx->has_state_buffers()) {
                            const auto& current_buffer = state.hfa_runtime_ctx->get_current_state_buffers();
                            state_acc = current_buffer.acc;
                            state_max = current_buffer.max;
                            state_sum = current_buffer.sum;
                        } else {
                            state_acc =
                                regular_tile_request->get_tensor(hfa_desc->_compiled_tile_model->inputs()[tile_in.acc]);
                            state_max =
                                regular_tile_request->get_tensor(hfa_desc->_compiled_tile_model->inputs()[tile_in.max]);
                            state_sum =
                                regular_tile_request->get_tensor(hfa_desc->_compiled_tile_model->inputs()[tile_in.d]);
                            runtime::host_flash_attention::HFARuntimeContext::initialize_state_tensors(state_acc,
                                                                                                       state_max,
                                                                                                       state_sum);
                        }

                        auto bind_tile_state = [&](auto& request, const auto& model) {
                            if (!model) {
                                return;
                            }
                            request->set_tensor(model->inputs()[tile_in.q], query_tensor);
                            request->set_tensor(model->inputs()[tile_in.acc], state_acc);
                            request->set_tensor(model->inputs()[tile_in.max], state_max);
                            request->set_tensor(model->inputs()[tile_in.d], state_sum);
                            request->set_tensor(model->outputs()[tile_out.acc], state_acc);
                            request->set_tensor(model->outputs()[tile_out.max], state_max);
                            request->set_tensor(model->outputs()[tile_out.d], state_sum);
                        };
                        bind_tile_state(regular_tile_request, hfa_desc->_compiled_tile_model);
                        bind_tile_state(state.hfa_requests.infer_requests[HFARequestSet::MASKED_TILE],
                                        hfa_desc->_compiled_masked_tile_model);
                        final_tile_request->set_tensor(hfa_desc->_compiled_final_tile_model->inputs()[tile_in.q],
                                                       query_tensor);
                        final_tile_request->set_tensor(hfa_desc->_compiled_final_tile_model->inputs()[tile_in.acc],
                                                       state_acc);
                        final_tile_request->set_tensor(hfa_desc->_compiled_final_tile_model->inputs()[tile_in.max],
                                                       state_max);
                        final_tile_request->set_tensor(hfa_desc->_compiled_final_tile_model->inputs()[tile_in.d],
                                                       state_sum);
                        final_tile_request->set_tensor(hfa_desc->_compiled_final_tile_model->outputs()[0],
                                                       attention_output_tensor);

                        const uint32_t V_SEQ_DIM = static_cast<uint32_t>(sdpa_info._v_seq_dim);
                        constexpr uint32_t MASK_KV_SEQ_DIM = 3;
                        size_t next_available_mask_buffer_idx = 0;
                        const int64_t history = state.hfa_selector->history_length();
                        const int64_t tile_history =
                            hfa_desc->_host_mask ? std::min(history, past_total_length) : history;
                        // For the fused hfa, the regular tile model has no mask input (6 inputs)
                        // (the dequantization inputs of an int8 KV cache come after the mask and are not counted)
                        const bool uses_mask =
                            hfa_desc->_compiled_tile_model->inputs().size() - sdpa_info.quant_input_count() >
                            tile_in.mask;

                        // Scale / zero-point tensors of one past block (empty tensors where there are none)
                        struct QuantSources {
                            ov::SoPtr<ov::ITensor> k_scale, k_zp, v_scale, v_zp;
                        };
                        constexpr auto NO_INPUT = ov::npuw::compiled::HostFlashAttentionInfo::kNoInput;

                        // Feeds one scale / zero-point tile to a tile request (zero-copy, view or copy, like K and V)
                        auto feed_quant_tile = [&](auto& request,
                                                   auto& model,
                                                   const ov::SoPtr<ov::ITensor>& source,
                                                   std::size_t input_idx,
                                                   uint32_t seq_dim,
                                                   int64_t kv_offset,
                                                   int64_t tile_length,
                                                   const char* name) {
                            if (input_idx == NO_INPUT) {
                                return;
                            }
                            OPENVINO_ASSERT(source, "HFA: missing ", name, " tensor for an int8 past block");
                            auto buffer = request->get_tensor(model->inputs()[input_idx]);
                            OPENVINO_ASSERT(buffer->get_element_type() == source->get_element_type(),
                                            "HFA ",
                                            name,
                                            " tile dtype mismatch: source=",
                                            source->get_element_type(),
                                            " tile_buffer=",
                                            buffer->get_element_type());
                            // Only per-token quantization parameters can be cut like the data:
                            // HostFlashAttention::from() rejects any other layout, so a mismatch here
                            // means a broken tile model or a wrong tensor.
                            const auto& source_shape = source->get_shape();
                            const auto& buffer_shape = buffer->get_shape();
                            bool per_token_tile =
                                source_shape.size() == buffer_shape.size() && seq_dim < source_shape.size() &&
                                kv_offset >= 0 && static_cast<int64_t>(buffer_shape[seq_dim]) == tile_length &&
                                kv_offset + tile_length <= static_cast<int64_t>(source_shape[seq_dim]);
                            for (std::size_t d = 0; per_token_tile && d < source_shape.size(); ++d) {
                                per_token_tile = d == seq_dim || source_shape[d] == buffer_shape[d];
                            }
                            OPENVINO_ASSERT(per_token_tile,
                                            "HFA ",
                                            name,
                                            " tensor ",
                                            source_shape,
                                            " is not per-token along dim ",
                                            seq_dim,
                                            ": cannot cut a tile ",
                                            buffer_shape,
                                            " at offset ",
                                            kv_offset);
                            if (can_reuse_tensor_zero_copy(source, buffer, seq_dim, kv_offset, tile_length)) {
                                request->set_tensor(model->inputs()[input_idx], source);
                            } else if (hfa_desc->_can_use_tensor_view) {
                                request->set_tensor(model->inputs()[input_idx],
                                                    ov::npuw::util::view(source, seq_dim, kv_offset, tile_length));
                            } else {
                                extract_and_copy_tile(source, buffer, seq_dim, kv_offset, tile_length, name);
                            }
                        };

                        auto process_tile = [&](auto& request,
                                                auto& model,
                                                const ov::SoPtr<ov::ITensor>& k_source,
                                                const ov::SoPtr<ov::ITensor>& v_source,
                                                int64_t kv_offset,
                                                int64_t mask_offset,
                                                int64_t tile_length,
                                                bool async = false,
                                                bool process_with_mask = true,
                                                bool is_final_tile = false,
                                                const QuantSources* quant = nullptr) {
                            auto k_tile_buffer = request->get_tensor(model->inputs()[tile_in.k]);
                            auto v_tile_buffer = request->get_tensor(model->inputs()[tile_in.v]);
                            ov::SoPtr<ov::ITensor> mask_tile_buffer;
                            if (process_with_mask) {
                                mask_tile_buffer = request->get_tensor(model->inputs()[tile_in.mask]);
                            }

                            if (can_reuse_tensor_zero_copy(k_source,
                                                           k_tile_buffer,
                                                           K_SEQ_DIM,
                                                           kv_offset,
                                                           tile_length)) {
                                request->set_tensor(model->inputs()[tile_in.k], k_source);
                            } else if (hfa_desc->_can_use_tensor_view) {
                                OPENVINO_ASSERT(k_tile_buffer->get_element_type() == k_source->get_element_type(),
                                                "HFA K tile dtype mismatch: source=",
                                                k_source->get_element_type(),
                                                " tile_buffer=",
                                                k_tile_buffer->get_element_type(),
                                                ".  Tile model was not constructed with the correct KV dtype.");
                                request->set_tensor(model->inputs()[tile_in.k],
                                                    ov::npuw::util::view(k_source, K_SEQ_DIM, kv_offset, tile_length));
                            } else {
                                extract_and_copy_tile(k_source, k_tile_buffer, K_SEQ_DIM, kv_offset, tile_length, "K");
                            }

                            if (can_reuse_tensor_zero_copy(v_source,
                                                           v_tile_buffer,
                                                           V_SEQ_DIM,
                                                           kv_offset,
                                                           tile_length)) {
                                request->set_tensor(model->inputs()[tile_in.v], v_source);
                            } else if (hfa_desc->_can_use_tensor_view) {
                                OPENVINO_ASSERT(v_tile_buffer->get_element_type() == v_source->get_element_type(),
                                                "HFA V tile dtype mismatch: source=",
                                                v_source->get_element_type(),
                                                " tile_buffer=",
                                                v_tile_buffer->get_element_type(),
                                                ".  Tile model was not constructed with the correct KV dtype.");
                                request->set_tensor(model->inputs()[tile_in.v],
                                                    ov::npuw::util::view(v_source, V_SEQ_DIM, kv_offset, tile_length));
                            } else {
                                extract_and_copy_tile(v_source, v_tile_buffer, V_SEQ_DIM, kv_offset, tile_length, "V");
                            }

                            // Scale / zero-point tiles of an int8 past block, cut at the same positions as the data
                            // (their sequence dimension is the one of the data).
                            if (quant) {
                                // The masked tile model is the regular tile model with the mask input inserted in
                                // front of the dequantization inputs, so they are one index further there
                                // (checked in HostFlashAttention::is_valid()).
                                const bool is_masked_model = hfa_desc->_compiled_masked_tile_model &&
                                                             model._ptr == hfa_desc->_compiled_masked_tile_model._ptr;
                                auto quant_input = [&](std::size_t idx) {
                                    return idx == NO_INPUT || !is_masked_model ? idx : idx + 1;
                                };
                                feed_quant_tile(request,
                                                model,
                                                quant->k_scale,
                                                quant_input(tile_in.k_scale),
                                                K_SEQ_DIM,
                                                kv_offset,
                                                tile_length,
                                                "K scale");
                                feed_quant_tile(request,
                                                model,
                                                quant->k_zp,
                                                quant_input(tile_in.k_zp),
                                                K_SEQ_DIM,
                                                kv_offset,
                                                tile_length,
                                                "K zero-point");
                                feed_quant_tile(request,
                                                model,
                                                quant->v_scale,
                                                quant_input(tile_in.v_scale),
                                                V_SEQ_DIM,
                                                kv_offset,
                                                tile_length,
                                                "V scale");
                                feed_quant_tile(request,
                                                model,
                                                quant->v_zp,
                                                quant_input(tile_in.v_zp),
                                                V_SEQ_DIM,
                                                kv_offset,
                                                tile_length,
                                                "V zero-point");
                            }

                            if (process_with_mask && hfa_desc->_host_mask) {
                                OPENVINO_ASSERT(attention_mask_tensor && state.hfa_runtime_ctx,
                                                "NPUW_ATTN_HFA_HOST_MASK: missing row or runtime context");
                                const auto& port = model->inputs()[tile_in.mask];
                                auto key = is_final_tile ? runtime::host_flash_attention::make_host_mask_tile_key(
                                                               *attention_mask_tensor,
                                                               sdpa_info._query_size,
                                                               port.get_shape()[2],
                                                               port.get_element_type(),
                                                               tile_history > 0)
                                                         : runtime::host_flash_attention::make_host_mask_tile_key(
                                                               static_cast<size_t>(tile_history),
                                                               static_cast<size_t>(mask_offset),
                                                               static_cast<size_t>(tile_length),
                                                               sdpa_info._query_size,
                                                               port.get_shape()[2],
                                                               port.get_element_type());
                                request->set_tensor(port, state.hfa_runtime_ctx->get_host_mask_tile(key));
                            } else if (process_with_mask && attention_mask_tensor) {
                                if (can_reuse_tensor_zero_copy(attention_mask_tensor,
                                                               mask_tile_buffer,
                                                               MASK_KV_SEQ_DIM,
                                                               mask_offset,
                                                               tile_length)) {
                                    request->set_tensor(model->inputs()[tile_in.mask], attention_mask_tensor);
                                } else if (state.hfa_runtime_ctx.has_value()) {
                                    const bool use_mask_cache = is_final_tile || uses_mask;
                                    auto cached_tile = use_mask_cache ? state.hfa_runtime_ctx->find_cached_mask_tile(
                                                                            attention_mask_tensor,
                                                                            mask_offset,
                                                                            tile_length)
                                                                      : ov::SoPtr<ov::ITensor>{};
                                    if (cached_tile) {
                                        request->set_tensor(model->inputs()[tile_in.mask], cached_tile);
                                    } else {
                                        ov::SoPtr<ov::ITensor> cached_mask_tile =
                                            is_final_tile ? state.hfa_runtime_ctx->get_final_mask_tile_buffer()
                                            : !uses_mask  ? state.hfa_runtime_ctx->get_masked_mask_tile_buffer()
                                                          : state.hfa_runtime_ctx->get_mask_tile_buffer(
                                                               next_available_mask_buffer_idx);
                                        extract_and_copy_tile(attention_mask_tensor,
                                                              cached_mask_tile,
                                                              MASK_KV_SEQ_DIM,
                                                              mask_offset,
                                                              tile_length,
                                                              "Mask");
                                        if (use_mask_cache) {
                                            state.hfa_runtime_ctx->cache_mask_tile(attention_mask_tensor,
                                                                                   mask_offset,
                                                                                   tile_length,
                                                                                   cached_mask_tile);
                                        }
                                        request->set_tensor(model->inputs()[tile_in.mask], cached_mask_tile);
                                        if (!is_final_tile && uses_mask) {
                                            next_available_mask_buffer_idx++;
                                        }
                                    }
                                } else {
                                    extract_and_copy_tile(attention_mask_tensor,
                                                          mask_tile_buffer,
                                                          MASK_KV_SEQ_DIM,
                                                          mask_offset,
                                                          tile_length,
                                                          "Mask");
                                }
                            }

                            if (async) {
                                request->start_async();
                                if (state.hfa_runtime_ctx && state.hfa_runtime_ctx->has_state_buffers()) {
                                    state.hfa_runtime_ctx->prepare_next_state_buffers();
                                }
                                request->wait();
                            } else {
                                request->infer();
                            }
                        };

                        int64_t mask_tile_offset = 0;
                        int64_t remaining_full_tiles = past_full_tiles;  // tiles driven from past blocks

                        // Regular tiles read the leading mask region, while the final tile reads
                        // the trailing region. Validate both ranges before creating tensor views.
                        int64_t mask_total_length = 0;
                        if (attention_mask_tensor) {
                            OPENVINO_ASSERT(
                                hfa_desc->_host_mask || MASK_KV_SEQ_DIM < attention_mask_tensor->get_shape().size(),
                                "HFA: mask sequence dimension is out of range");
                            mask_total_length = static_cast<int64_t>(
                                hfa_desc->_host_mask ? attention_mask_tensor->get_size()
                                                     : attention_mask_tensor->get_shape()[MASK_KV_SEQ_DIM]);
                            OPENVINO_ASSERT(mask_total_length >= total_kv_length,
                                            "HFA: attention mask is too short - it covers ",
                                            mask_total_length,
                                            " positions but ",
                                            total_kv_length,
                                            " positions are required");
                        }

                        if (hfa_desc->_host_mask) {
                            OPENVINO_ASSERT(history >= 0, "NPUW_ATTN_HFA_HOST_MASK: invalid history size");
                            if (hfa_desc->_host_mask_window > 0) {
                                OPENVINO_ASSERT(history <= hfa_desc->_host_mask_window &&
                                                    present_tile_size <= hfa_desc->_host_mask_window - history,
                                                "NPUW_ATTN_HFA_HOST_MASK: F2 window W=",
                                                hfa_desc->_host_mask_window,
                                                " is smaller than history h=",
                                                history,
                                                " plus query Q=",
                                                present_tile_size,
                                                "; disable the option with NPUW_ATTN_HFA_HOST_MASK=NO");
                                const auto positions =
                                    std::dynamic_pointer_cast<runtime::host_flash_attention::PositionIDs>(
                                        state.hfa_selector);
                                OPENVINO_ASSERT(positions,
                                                "NPUW_ATTN_HFA_HOST_MASK: F2 requires a PositionIDs selector; "
                                                "disable the option with NPUW_ATTN_HFA_HOST_MASK=NO");
                                OPENVINO_ASSERT(positions->max_position() < hfa_desc->_host_mask_window,
                                                "NPUW_ATTN_HFA_HOST_MASK: F2 window W=",
                                                hfa_desc->_host_mask_window,
                                                " must exceed max(position_ids)=",
                                                positions->max_position(),
                                                "; disable the option with NPUW_ATTN_HFA_HOST_MASK=NO");
                            }
                        }
                        const bool classify_history = hfa_desc->_host_mask || total_kv_length == global_context_length;

                        // Iterate through KV blocks; each block contributes block_size/past_tile_size
                        // tiles (one-to-one per block in block-split mode, or several chunks out of a
                        // single continuous past tensor). PREFILL always fills the KV cache in exact
                        // past_tile_size increments, so this always divides evenly.
                        for (size_t block_idx = 0; block_idx < past_key_blocks.size() && remaining_full_tiles > 0;
                             ++block_idx) {
                            const auto& k_block = past_key_blocks[block_idx];
                            const auto& v_block = past_value_blocks[block_idx];
                            const int64_t block_len = static_cast<int64_t>(k_block->get_shape()[K_SEQ_DIM]);
                            NPUW_ASSERT(block_len % past_tile_size == 0 &&
                                        "HFA: KV block length must be a multiple of the past tile size");
                            const int64_t tiles_in_block = block_len / past_tile_size;

                            auto block_tensor = [&](const std::vector<ov::SoPtr<ov::ITensor>>& blocks) {
                                return blocks.empty() ? ov::SoPtr<ov::ITensor>{} : blocks.at(block_idx);
                            };
                            const QuantSources quant_sources{block_tensor(past_key_scale_blocks),
                                                             block_tensor(past_key_zp_blocks),
                                                             block_tensor(past_value_scale_blocks),
                                                             block_tensor(past_value_zp_blocks)};

                            for (int64_t t = 0; t < tiles_in_block && remaining_full_tiles > 0; ++t) {
                                if (!classify_history || mask_tile_offset < tile_history) {
                                    const bool masked = classify_history &&
                                                        mask_tile_offset + past_tile_size > tile_history &&
                                                        hfa_desc->_compiled_masked_tile_model;
                                    auto& tile_request =
                                        masked ? state.hfa_requests.infer_requests[HFARequestSet::MASKED_TILE]
                                               : regular_tile_request;
                                    const auto& tile_model =
                                        masked ? hfa_desc->_compiled_masked_tile_model : hfa_desc->_compiled_tile_model;
                                    process_tile(tile_request,
                                                 tile_model,
                                                 k_block,
                                                 v_block,
                                                 t * past_tile_size,
                                                 mask_tile_offset,
                                                 past_tile_size,
                                                 false,                // async
                                                 uses_mask || masked,  // process_with_mask
                                                 false,                // is_final_tile
                                                 &quant_sources);
                                }
                                mask_tile_offset += past_tile_size;
                                remaining_full_tiles--;
                            }
                        }
                        NPUW_ASSERT(remaining_full_tiles == 0 &&
                                    "HFA: All past KV blocks should together contain exactly past_full_tiles tiles");

                        if (final_tile_size > 0) {
                            const int64_t present_seq_length =
                                static_cast<int64_t>(present_key_tensor->get_shape()[K_SEQ_DIM]);
                            OPENVINO_ASSERT(present_seq_length == present_tile_size,
                                            "HFA: present KV length must equal the compiled query/present tile size");
                            const int64_t final_mask_offset =
                                attention_mask_tensor ? mask_total_length - final_tile_size : 0;
                            process_tile(final_tile_request,
                                         hfa_desc->_compiled_final_tile_model,
                                         present_key_tensor,
                                         present_value_tensor,
                                         0,
                                         final_mask_offset,
                                         final_tile_size,
                                         true,   // async
                                         true,   // process_with_mask
                                         true);  // is_final_tile: use the dedicated final mask buffer
                        }

                        if (state.hfa_runtime_ctx && state.hfa_runtime_ctx->has_state_buffers()) {
                            state.hfa_runtime_ctx->switch_buffers();
                        }
                        return;
                    }
                    return;
                }
                OPENVINO_THROW("Unsupported attention behavior kind");
            }

        private:
            BehaviorKind m_kind;
        };

        return std::make_unique<AttnBehavior>(get_behavior_kind(ctx));
    };
}

}  // namespace

void put_compiled_dynamic(v1::subgraphs::Context& context, CompiledDynamicState state) {
    context.put<CompiledDynamicState>(std::move(state));
}

void put_compiled_pyramid(v1::subgraphs::Context& context, CompiledPyramidState state) {
    context.put<CompiledPyramidState>(std::move(state));
}

void put_compiled_hfa(v1::subgraphs::Context& context, CompiledHFAState state) {
    context.put<CompiledHFAState>(std::move(state));
}

ov::npuw::compiled::Attention* get_compiled_dynamic(v1::subgraphs::Context& context) {
    return get_compiled_state<ov::npuw::compiled::Attention>(context);
}

const ov::npuw::compiled::Attention* get_compiled_dynamic(const v1::subgraphs::Context& context) {
    return get_compiled_state<ov::npuw::compiled::Attention>(context);
}

ov::npuw::compiled::PyramidAttention* get_compiled_pyramid(v1::subgraphs::Context& context) {
    return get_compiled_state<ov::npuw::compiled::PyramidAttention>(context);
}

const ov::npuw::compiled::PyramidAttention* get_compiled_pyramid(const v1::subgraphs::Context& context) {
    return get_compiled_state<ov::npuw::compiled::PyramidAttention>(context);
}

ov::npuw::compiled::HostFlashAttention* get_compiled_hfa(v1::subgraphs::Context& context) {
    return get_compiled_state<ov::npuw::compiled::HostFlashAttention>(context);
}

const ov::npuw::compiled::HostFlashAttention* get_compiled_hfa(const v1::subgraphs::Context& context) {
    return get_compiled_state<ov::npuw::compiled::HostFlashAttention>(context);
}

bool has_compiled_state(const v1::subgraphs::CompiledPipeline& pipeline) {
    return get_compiled_dynamic(pipeline.context) != nullptr || get_compiled_pyramid(pipeline.context) != nullptr ||
           get_compiled_hfa(pipeline.context) != nullptr;
}

bool hfa_owns_function_params(const v1::subgraphs::CompiledPipeline& pipeline) {
    if (!pipeline.runtime_behavior.has_value() || !pipeline.runtime_behavior->handles_function_prologue) {
        return false;
    }
    const auto* hfa = get_compiled_hfa(pipeline.context);
    return hfa != nullptr && (hfa->is_block_mode() || hfa->_sdpa_attention_info.quant_input_count() > 0u);
}

void serialize_compiled_state(v1::subgraphs::Context& context,
                              ov::npuw::s11n::Stream& stream,
                              const ov::npuw::s11n::SubmodelDeserializeCtx* submodel_ctx) {
    std::optional<ov::npuw::compiled::Attention> dynamic;
    if (const auto* state = get_compiled_dynamic(context)) {
        dynamic = *state;
    }
    stream & dynamic;
    if (stream.input() && dynamic.has_value()) {
        put_compiled_dynamic(context, std::make_shared<ov::npuw::compiled::Attention>(dynamic.value()));
    }

    bool has_pyramid = (get_compiled_pyramid(context) != nullptr);
    stream & has_pyramid;
    if (has_pyramid) {
        if (stream.output()) {
            uint8_t tag = get_compiled_pyramid(context)->is_block_mode() ? 1u : 0u;
            stream & tag;
            ov::npuw::orc::serialize(stream, *get_compiled_pyramid(context));
        } else {
            uint8_t tag;
            stream & tag;
            auto pyramid_ptr = ov::npuw::orc::make_pyramid_from_stream(stream, tag);
            put_compiled_pyramid(context, std::move(pyramid_ptr));
        }
    }

    auto* mutable_pyramid = get_compiled_pyramid(context);
    if (mutable_pyramid != nullptr) {
        size_t num_models = 0;
        if (stream.output()) {
            num_models = mutable_pyramid->_compiled_models.size();
        }
        stream & num_models;

        if (stream.output()) {
            for (size_t i = 0; i < num_models - 1; ++i) {
                std::stringstream ss;
                mutable_pyramid->_compiled_models[i]->export_model(ss);
                std::string model_str = ss.str();
                stream & model_str;
            }
        } else {
            mutable_pyramid->_compiled_models.resize(num_models);
            if (num_models > 0) {
                NPUW_ASSERT(submodel_ctx != nullptr);
                for (size_t i = 0; i < num_models - 1; ++i) {
                    std::string model_str;
                    stream & model_str;
                    std::stringstream ss(model_str);
                    mutable_pyramid->_compiled_models[i] =
                        submodel_ctx->plugin->get_core()->import_model(ss,
                                                                       submodel_ctx->device,
                                                                       submodel_ctx->import_config);
                }
                if (submodel_ctx->compiled_model) {
                    mutable_pyramid->_compiled_models[num_models - 1] = submodel_ctx->compiled_model;
                    LOG_DEBUG("Reused compiled_model for the last pyramid attention model");
                }
            }
            mutable_pyramid->validate_port_indices();
        }
    }

    std::optional<ov::npuw::compiled::HostFlashAttention> hfa;
    if (const auto* state = get_compiled_hfa(context)) {
        hfa = *state;
    }
    stream & hfa;
    if (stream.input() && hfa.has_value()) {
        put_compiled_hfa(context, std::make_shared<ov::npuw::compiled::HostFlashAttention>(hfa.value()));
    }

    auto* mutable_hfa = get_compiled_hfa(context);
    if (mutable_hfa != nullptr) {
        bool has_compiled_model = false;
        if (stream.output()) {
            has_compiled_model = mutable_hfa->_compiled_tile_model != nullptr;
        }
        stream & has_compiled_model;
        if (has_compiled_model) {
            if (stream.output()) {
                std::stringstream ss;
                mutable_hfa->_compiled_tile_model->export_model(ss);
                std::string model_str = ss.str();
                stream & model_str;
            } else {
                NPUW_ASSERT(submodel_ctx != nullptr);
                std::string model_str;
                stream & model_str;
                std::stringstream ss(model_str);
                mutable_hfa->_compiled_tile_model =
                    submodel_ctx->plugin->get_core()->import_model(ss,
                                                                   submodel_ctx->device,
                                                                   submodel_ctx->import_config);
                LOG_DEBUG("Imported compiled tile model for host flash attention");
            }
        }
        bool has_masked_tile = mutable_hfa->_compiled_masked_tile_model != nullptr;
        stream & has_masked_tile;
        if (has_masked_tile) {
            if (stream.output()) {
                std::stringstream ss;
                mutable_hfa->_compiled_masked_tile_model->export_model(ss);
                std::string model_str = ss.str();
                stream & model_str;
            } else {
                NPUW_ASSERT(submodel_ctx != nullptr);
                std::string model_str;
                stream & model_str;
                std::stringstream ss(model_str);
                mutable_hfa->_compiled_masked_tile_model =
                    submodel_ctx->plugin->get_core()->import_model(ss,
                                                                   submodel_ctx->device,
                                                                   submodel_ctx->import_config);
            }
        }
        if (stream.input()) {
            NPUW_ASSERT(submodel_ctx != nullptr);
            mutable_hfa->_compiled_final_tile_model = submodel_ctx->compiled_model;
            OPENVINO_ASSERT(!mutable_hfa->_host_mask || mutable_hfa->_compiled_masked_tile_model,
                            "NPUW_ATTN_HFA_HOST_MASK: missing compiled masked tile model in blob");
            LOG_DEBUG("Set compiled final tile model reference for host flash attention");
        }
    }
}

void attach_runtime_behavior(ov::npuw::v1::subgraphs::CompiledPipeline& compiled_pipeline,
                             ov::npuw::v1::subgraphs::Context& compiled_context,
                             BehaviorKind kind) {
    compiled_pipeline.registration.group = ov::npuw::patterns::attn::SDPA::group_name();
    compiled_pipeline.registration.name = ov::npuw::patterns::attn::SDPA::pattern_name();
    compiled_context.put<BehaviorKind>(kind);
    ov::npuw::v1::subgraphs::RuntimeBehaviorSpec spec;
    spec.registration = compiled_pipeline.registration;
    spec.context = compiled_context;
    spec.factory = make_runtime_factory();
    spec.handles_function_prologue = true;
    compiled_pipeline.runtime_behavior = std::move(spec);

    // Looked up when called: at compile time this runs before the extra models are compiled
    compiled_pipeline.for_each_extra_compiled_model = [kind](
                                                          const ov::npuw::v1::subgraphs::Context& context,
                                                          const ov::npuw::v1::subgraphs::CompiledModelVisitor& visit) {
        switch (kind) {
        case BehaviorKind::Pyramid:
            if (const auto* pyramid = get_compiled_pyramid(context)) {
                for (const auto& cm : pyramid->_compiled_models) {
                    visit(cm);
                }
            }
            break;
        case BehaviorKind::HFA:
            if (const auto* hfa = get_compiled_hfa(context)) {
                visit(hfa->_compiled_tile_model);
                if (hfa->_compiled_masked_tile_model) {
                    visit(hfa->_compiled_masked_tile_model);
                }
                visit(hfa->_compiled_final_tile_model);
            }
            break;
        case BehaviorKind::Dynamic:
            break;  // runs on the subgraph's own compiled model only
        }
    };
}

std::vector<ov::npuw::v1::subgraphs::ScopedPatternRegistration> register_patterns(
    ov::npuw::v1::subgraphs::PatternRegistry& registry) {
    std::vector<ov::npuw::v1::subgraphs::ScopedPatternRegistration> registrations;
    registrations.reserve(3);

    // Matcher-only registrations so the registry handles SDPA/SDPADecomposed isolation
    // (replaces the legacy HNDL_ATTN fallback in snapshot.cpp)
    registrations.emplace_back(registry.on<ov::npuw::patterns::attn::SDPA>().scoped());
    registrations.emplace_back(registry.on<ov::npuw::patterns::attn::SDPADecomposed>().scoped());

    // Behavior registration: fires for any function tagged "attn" (i.e. from any SDPA-family
    // isolation pattern). The at_partition callback checks whether dynamic
    // attention was detected (f._attention set by Partitioner::attention()) and, if so,
    // stashes the compile-time descriptor in the pipeline context for later stages.
    ov::npuw::v1::subgraphs::PatternRegistration attn_behavior;
    attn_behavior.tag = ov::npuw::patterns::attn::SDPA::isolation_tag();
    attn_behavior.partition_stage = [](ov::npuw::Function& f, ov::npuw::v1::subgraphs::Context& ctx) {
        if (f._attention.has_value()) {
            put_compiled_dynamic(ctx, std::make_shared<ov::npuw::compiled::Attention>(f._attention.value(), f._model));
            ctx.put<BehaviorKind>(BehaviorKind::Dynamic);
            return;
        }
        if (f._pyramid_attention.has_value()) {
            put_compiled_pyramid(ctx, ov::npuw::compiled::PyramidAttention::make(f._pyramid_attention.value()));
            ctx.put<BehaviorKind>(BehaviorKind::Pyramid);
            return;
        }
        if (f._host_flash_attention.has_value()) {
            put_compiled_hfa(ctx,
                             std::make_shared<ov::npuw::compiled::HostFlashAttention>(f._host_flash_attention.value()));
            ctx.put<BehaviorKind>(BehaviorKind::HFA);
        }
    };
    attn_behavior.compile_stage = [](ov::npuw::v1::subgraphs::CompiledPipeline& compiled_pipeline,
                                     ov::npuw::v1::subgraphs::Context& compiled_context) {
        const auto* kind = compiled_context.get_if<BehaviorKind>();
        if (kind == nullptr) {
            return;
        }
        attach_runtime_behavior(compiled_pipeline, compiled_context, *kind);
    };
    registrations.emplace_back(registry.add(std::move(attn_behavior)));

    return registrations;
}

}  // namespace attn
}  // namespace npuw
}  // namespace ov
