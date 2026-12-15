// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "moe_lookahead_registry.hpp"

#include <cstdlib>
#include <iostream>
#include <limits>
#include <sstream>
#include <string_view>

#include "../moe_otd_runtime.hpp"
#include "impls/ocl_v2/primitive_ocl_base.hpp"
#include "intel_gpu/primitives/reorder.hpp"
#include "openvino/runtime/threading/cpu_streams_executor.hpp"

namespace ov::intel_gpu::ocl::moe {

namespace {
std::mutex otd_weight_buffer_mutex;
std::unordered_map<const void*, const LookaheadContext*> otd_weight_buffer_owners;

bool log_les_stats() {
    const auto* value = std::getenv("OV_GPU_LES_LOG_STATS");
    return value != nullptr && std::string_view(value) == "1";
}
}  // namespace

LookaheadContext::LookaheadContext(cldnn::network& network) : m_network(network), m_compute_stream(network.get_stream_ptr()) {
    build_once(network);
    m_prefetcher = std::make_unique<ExpertPrefetcher>(network.get_engine(), network.get_stream());
}

LookaheadContext::~LookaheadContext() {
    if (log_les_stats()) {
        for (const auto& [layer, recall] : m_recall) {
            std::ostringstream message;
            message << "LES_PREDICTOR_RECALL layer=" << layer << " matched=" << recall.matched << " selections=" << recall.selections << '\n';
            std::cerr << message.str();
        }
    }
    shutdown();
    std::lock_guard<std::mutex> lock(otd_weight_buffer_mutex);
    for (const auto* handle : m_claimed_otd_weight_buffers) {
        const auto owner = otd_weight_buffer_owners.find(handle);
        if (owner != otd_weight_buffer_owners.end() && owner->second == this) {
            otd_weight_buffer_owners.erase(owner);
        }
    }
}

void LookaheadContext::shutdown() noexcept {
    if (!m_prefetcher) {
        return;
    }
    m_prefetcher.reset();
    if (m_cpu_executor && log_les_stats()) {
        std::cerr << "LES_CPU_PREDICTOR submitted=" << m_cpu_predictions << " fallback=" << m_cpu_fallbacks << '\n';
    }
    m_cpu_executor.reset();
    try {
        m_compute_stream->finish();
    } catch (const std::exception& exception) {
        GPU_DEBUG_INFO << "Lookahead compute teardown failed: " << exception.what() << std::endl;
    } catch (...) {
        GPU_DEBUG_INFO << "Lookahead compute teardown failed" << std::endl;
    }
}

void LookaheadContext::pause_for_prefill() {
    m_compute_stream->flush();
    m_prefetcher->advance(++m_epoch, std::numeric_limits<uint32_t>::max());
    m_prefetcher->drain();
    m_cursor.reset();
}

void LookaheadContext::claim_otd_weight_buffers(const RoutedWeightViews& weights) {
    std::lock_guard<std::mutex> lock(otd_weight_buffer_mutex);
    for (const auto& weight : weights.weight) {
        if (!weight) {
            continue;
        }
        const auto* handle = weight->get_internal_params().mem;
        if (!handle) {
            continue;
        }
        const auto owner = otd_weight_buffer_owners.find(handle);
        OPENVINO_ASSERT(owner == otd_weight_buffer_owners.end() || owner->second == this,
                        "LES does not support concurrent networks sharing OTD weight buffers");
    }
    for (const auto& weight : weights.weight) {
        if (!weight) {
            continue;
        }
        const auto* handle = weight->get_internal_params().mem;
        if (!handle) {
            continue;
        }
        if (otd_weight_buffer_owners.emplace(handle, this).second) {
            m_claimed_otd_weight_buffers.push_back(handle);
        }
    }
}

void LookaheadContext::build_once(cldnn::network& network) {
    std::call_once(m_init_flag, [&] {
        for (const auto& id : network.get_input_ids()) {
            if (id == "parameter:past_lens") {
                m_past_lens_input = id;
                break;
            }
        }
        const auto& predictor = network.get_config().get_les_predictor();
#ifdef ENABLE_ONEDNN_FOR_GPU
        const auto& device = network.get_engine().get_device_info();
        if (!predictor && network.get_config().get_use_onednn() && device.supports_immad && device.arch != cldnn::gpu_arch::unknown) {
            m_links = network.get_program()->get_les_router_links();
        }
#endif
        for (const auto& id : network.get_executed_primitive_ids()) {
            auto instance = network.get_primitive(id);
            if (instance->type() == cldnn::moe_3gemm_fused_compressed::type_id()) {
                m_layer_indices.emplace(id, static_cast<uint32_t>(m_layer_indices.size()));
                LookaheadLayerDesc descriptor;
                descriptor.moe_inst = instance.get();
                const auto moe = instance->get_typed_desc<cldnn::moe_3gemm_fused_compressed>();
                descriptor.num_experts = static_cast<uint32_t>(moe->_config.num_expert);
                m_layers.push_back(std::move(descriptor));
            }
        }
        GPU_DEBUG_INFO << "LES: " << m_layer_indices.size() << " MoE layers, " << m_links.size() << " router links" << std::endl;
        for (const auto& link : m_links) {
            GPU_DEBUG_INFO << "LES link " << link.chain.source_moe << " -> " << link.chain.target_moe << " chain=" << static_cast<int>(link.chain.status)
                           << " router=" << static_cast<int>(link.status) << " " << link.rejection_reason << std::endl;
        }
        std::optional<LesPredictorModel> predictor_model;
        if (predictor) {
            // The predictor replaces the next-layer router, so only the plain chain topology is required.
            predictor_model = load_les_predictor_model(predictor);
            for (const auto& id : network.get_input_ids()) {
                if (id == "parameter:les_prev_hidden" && network.get_program()->get_node(id).get_users().empty()) {
                    m_previous_input = id;
                    for (const auto& head : predictor_model->heads) {
                        m_previous_rows.emplace(head.first, m_previous_rows.size());
                    }
                    break;
                }
            }
            m_links.clear();
            for (const auto& chain : network.get_program()->get_les_moe_links()) {
                const auto target = m_layer_indices.find(chain.target_moe);
                if (chain.status != cldnn::program::les_link_status::candidate || target == m_layer_indices.end() ||
                    m_layer_indices.count(chain.source_moe) == 0) {
                    continue;
                }
                const auto layer = les_layer_of(chain.target_moe).value_or(predictor_model->heads.begin()->first + target->second);
                const auto head = predictor_model->heads.find(layer);
                if (head == predictor_model->heads.end()) {
                    continue;
                }
                cldnn::program::les_router_link link;
                link.chain = chain;
                link.status = cldnn::program::les_router_status::supported;
                link.experts = m_layers[target->second].num_experts;
                link.top_k = predictor_model->top_k;
                link.sigmoid_bias = true;
                m_links.push_back(std::move(link));
                m_predictor_layers.emplace(chain.target_moe, layer);
            }
        }
        for (const auto& link : m_links) {
            if (link.status != cldnn::program::les_router_status::supported || !m_layer_indices.count(link.chain.source_moe) ||
                !m_layer_indices.count(link.chain.target_moe)) {
                continue;
            }
            const auto target_index = m_layer_indices.at(link.chain.target_moe);
            auto& descriptor = m_layers[target_index];
#ifdef ENABLE_ONEDNN_FOR_GPU
            if (!predictor_model) {
                const auto* projection = network.get_primitive(link.projection).get();
                const auto* impl = projection->get_impl();
                if (!projection->is_dynamic() && (!impl || !impl->is_onednn())) {
                    GPU_DEBUG_INFO << "LES: skipping proxy for " << link.projection << " (FC does not use oneDNN)" << std::endl;
                    continue;
                }
                descriptor.router_fc_inst = projection;
                descriptor.weight_mem = network.get_primitive(link.weights)->output_memory_ptr();
                m_routers.emplace(link.chain.target_moe, std::make_unique<LookaheadRouter>(network, link.chain.target_hidden, link.router, link.projection));
            }
#endif
            const auto shape = network.get_program()->get_node(link.chain.target_hidden).get_output_layout().get_partial_shape();
            if (shape.rank().is_static() && shape.size() > 0 && shape[shape.size() - 1].is_static()) {
                descriptor.hidden_size = static_cast<uint32_t>(shape[shape.size() - 1].get_length());
            }
            descriptor.is_supported = true;
            m_moe_to_next_index.emplace(network.get_primitive(link.chain.source_moe).get(), target_index);
        }
        if (predictor_model) {
            for (const auto& [id, layer] : m_predictor_layers) {
                const auto& head = predictor_model->heads.at(layer);
                const auto& target = m_layers[m_layer_indices.at(id)];
                OPENVINO_ASSERT(head.experts == target.num_experts && head.hidden == target.hidden_size,
                                "LES predictor head of layer ",
                                layer,
                                " does not match the model: experts ",
                                head.experts,
                                " vs ",
                                target.num_experts,
                                ", hidden ",
                                head.hidden,
                                " vs ",
                                target.hidden_size);
            }
            const auto* cpu_env = std::getenv("OV_GPU_LES_CPU_PREDICTOR");
            const bool cpu = cpu_env != nullptr && std::string_view(cpu_env) == "1";
            if (cpu) {
                m_cpu_executor = std::make_shared<ov::threading::CPUStreamsExecutor>(ov::threading::IStreamsExecutor::Config{"LES predictor", 1, 1});
                for (const auto& layer : m_layers) {
                    const auto& producer = layer.moe_inst->dependencies().at(0).first;
                    network.get_primitive(producer->id())->require_completion_event();
                }
            }
            m_predictor = std::make_unique<LesPredictor>(network, *predictor_model, cpu);
            if (!m_previous_input.empty()) {
                const ov::PartialShape shape{static_cast<int64_t>(m_previous_rows.size()),
                                             1,
                                             static_cast<int64_t>(predictor_model->heads.begin()->second.hidden)};
                cldnn::topology topology;
                topology.add(cldnn::input_layout("state", {shape, cldnn::data_types::f32, cldnn::format::bfyx}));
                topology.add(cldnn::reorder("packed", cldnn::input_info("state"), {shape, cldnn::data_types::f16, cldnn::format::bfyx}));
                auto program = cldnn::program::build_program(network.get_engine(), topology, network.get_config(), true);
                m_previous_converter = cldnn::network::allocate_network(network.get_stream_ptr(), program, true, true);
            }
            GPU_DEBUG_INFO << "LES predictor: " << m_predictor->head_count() << " heads, " << m_predictor_layers.size() << " MoE layers mapped, top_k "
                           << m_predictor->top_k() << std::endl;
        }
    });
}

const LookaheadLayerDesc* LookaheadContext::get_next_layer(const cldnn::primitive_inst* current_moe) const {
    const auto found = m_moe_to_next_index.find(current_moe);
    if (found == m_moe_to_next_index.end()) {
        return nullptr;
    }
    const auto& descriptor = m_layers[found->second];
    if (descriptor.router_fc_inst) {
        const auto* impl = descriptor.router_fc_inst->get_impl();
        if (!impl || !impl->is_onednn()) {
            return nullptr;
        }
    }
    return descriptor.is_supported ? &descriptor : nullptr;
}

bool LookaheadContext::prediction_enabled(const cldnn::primitive_id& id, size_t tokens) {
    if (m_past_lens_input.empty()) {
        return tokens == 1 && !m_previous_converter;
    }
    const auto layer = m_layer_indices.at(id);
    if (!m_last_checked_layer || layer <= *m_last_checked_layer) {
        const auto past = m_network.get_primitive(m_past_lens_input)->output_memory_ptr();
        m_has_past = false;
        if (past && past->get_layout().count() == 1 && past->get_layout().data_type == cldnn::data_types::i32) {
            cldnn::mem_lock<int32_t, cldnn::mem_lock_type::read> lengths(past, *m_compute_stream);
            m_has_past = lengths[0] > 0;
        }
    }
    m_last_checked_layer = layer;
    if (!m_has_past || !m_previous_converter) {
        return m_has_past && (tokens == 1 || m_predictor != nullptr);
    }
    const auto input = m_network.get_primitive(m_previous_input)->output_memory_ptr();
    if (!input) {
        return false;
    }
    const auto shape = input->get_layout().get_shape();
    return shape.size() >= 2 && shape[1] == 1;
}

void LookaheadContext::recover() {
    if (!m_prefetcher->recover(*m_compute_stream)) {
        return;
    }
    m_cursor.reset();
    m_last_checked_layer.reset();
    m_has_past = false;
    m_predictions.clear();
    m_previous_epoch.reset();
    m_previous_values.reset();
    m_previous_ready.reset();
    m_prefetcher->advance(++m_epoch, 0);
}

void LookaheadContext::enter(const cldnn::primitive_id& id) {
    m_prefetcher->rethrow_if_failed();
    auto found = m_layer_indices.find(id);
    if (found == m_layer_indices.end()) {
        return;
    }
    if (!m_cursor || found->second <= *m_cursor) {
        ++m_epoch;
        m_prefetcher->advance(m_epoch, 0);
    }
    m_cursor = found->second;
}

void LookaheadContext::demand_partitioned(const cldnn::primitive_id& id) {
    auto found = m_layer_indices.find(id);
    if (found != m_layer_indices.end()) {
        m_prefetcher->advance(m_epoch, found->second);
    }
}

std::shared_ptr<IExpertWeightProvider> LookaheadContext::bind(const cldnn::primitive_id& id, std::shared_ptr<IExpertWeightProvider> provider) {
    const auto existing = m_providers.find(id);
    if (existing != m_providers.end()) {
        return existing->second;
    }
    auto offload = std::dynamic_pointer_cast<OffloadExpertWeightProvider>(provider);
    if (offload) {
        offload->set_metrics_name(id);
        m_prefetcher->bind(offload);
        m_providers[id] = std::move(offload);
    }
    return provider;
}

LookaheadReadback::Result LookaheadContext::predict_cpu(const LesPredictor::Head& head,
                                                        size_t layer,
                                                        const cldnn::memory::ptr& hidden,
                                                        const cldnn::event::ptr& ready) {
    const auto& queue = m_prefetcher->get_copy_queue();
    const bool native_feedback = !m_previous_input.empty();
    const auto previous = native_feedback ? m_network.get_primitive(m_previous_input)->output_memory_ptr() : head.previous;
    const size_t rows = hidden->get_layout().count() / head.hidden;
    const size_t top_k = m_predictor->top_k();
    auto current_data = std::make_shared<std::vector<ov::float16>>(rows * head.hidden);
    auto previous_data = std::make_shared<std::vector<float>>(native_feedback ? head.hidden : 0);
    auto previous_half = std::make_shared<std::vector<ov::float16>>(head.hidden);
    auto indices = std::make_shared<std::vector<uint32_t>>(rows * top_k);
    if (!hidden->buffer_ptr() || !previous || !previous->buffer_ptr()) {
        return {};
    }
    auto dependencies = moe_otd::copy_dependencies(*m_compute_stream, {ready});
    size_t previous_offset = 0;
    if (native_feedback) {
        const ov::Shape expected{m_previous_rows.size(), 1, head.hidden};
        OPENVINO_ASSERT(previous->get_layout().get_shape() == expected && previous->get_layout().data_type == cldnn::data_types::f32,
                        "Native LES feedback expects [exported layers, one sequence, hidden] FP32");
        previous_offset = m_previous_rows.at(layer) * head.hidden * sizeof(float);
    }
    cldnn::event::ptr previous_ready;
    if (!native_feedback) {
        previous_ready = head.previous_ready;
    } else if (m_network.has_event(m_previous_input)) {
        previous_ready = m_network.get_primitive_event(m_previous_input);
    }
    if (previous_ready) {
        auto previous_events = moe_otd::copy_dependencies(*m_compute_stream, {previous_ready});
        dependencies.insert(dependencies.end(), previous_events.begin(), previous_events.end());
    }
    cl::UserEvent completed(queue.getInfo<CL_QUEUE_CONTEXT>());
    auto prediction_ready = std::make_shared<cldnn::ocl::ocl_event>(completed);
    cl::Event current_read;
    cl::Event previous_read;
    try {
        const auto& usm = dynamic_cast<const cldnn::ocl::ocl_stream&>(*m_compute_stream).get_usm_helper();
        const auto read_input = [&](const cldnn::memory& source, size_t offset, void* destination, size_t bytes, cl::Event& completion) {
            OPENVINO_ASSERT(offset <= source.size() && bytes <= source.size() - offset, "LES CPU predictor read exceeds memory bounds");
            if (const auto* buffer = dynamic_cast<const cldnn::ocl::gpu_buffer*>(&source)) {
                queue.enqueueReadBuffer(buffer->get_buffer(), CL_FALSE, offset, bytes, destination, &dependencies, &completion);
            } else {
                const auto* data = static_cast<const uint8_t*>(source.buffer_ptr()) + offset;
                usm.enqueue_memcpy(queue, destination, data, bytes, false, &dependencies, &completion);
            }
        };
        read_input(*hidden, 0, current_data->data(), current_data->size() * sizeof(ov::float16), current_read);
        void* previous_destination = native_feedback ? static_cast<void*>(previous_data->data()) : previous_half->data();
        read_input(*previous, previous_offset, previous_destination, head.hidden * (native_feedback ? sizeof(float) : sizeof(ov::float16)), previous_read);
        queue.flush();
        current_read.wait();
        previous_read.wait();
        m_cpu_executor->run([&head, current_data, previous_data, previous_half, indices, completed, rows, top_k]() mutable {
            try {
                std::copy(previous_data->begin(), previous_data->end(), previous_half->begin());
                les_detail::predict_cpu(head.cpu_weights, head.cpu_bias, current_data->data(), previous_half->data(), rows, head.hidden, top_k, *indices);
                completed.setStatus(CL_COMPLETE);
            } catch (...) {
                completed.setStatus(CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST);
            }
        });
    } catch (...) {
        if (current_read()) {
            current_read.wait();
        }
        if (previous_read()) {
            previous_read.wait();
        }
        throw;
    }
    return {nullptr, nullptr, std::move(prediction_ready), std::move(indices)};
}

bool LookaheadContext::predict(const LookaheadLayerDesc& next_layer,
                               const cldnn::memory::ptr& hidden,
                               const cldnn::event::ptr& ready,
                               const cldnn::event::ptr& hidden_ready) {
    if (!next_layer.is_supported || !next_layer.moe_inst) {
        return false;
    }
    const auto& target = next_layer.moe_inst->id();
    if (has_no_speculative_slots(target)) {
        return false;
    }
    auto& state = m_predictions[target];
    if (state.consumed && !state.consumed->load(std::memory_order_acquire)) {
        return true;
    }
    auto result = [&]() -> LookaheadReadback::Result {
        if (auto* head = predictor_head(target)) {
            if (m_cpu_executor) {
                if (hidden_ready) {
                    auto cpu_result = predict_cpu(*head, m_predictor_layers.at(target), hidden, hidden_ready);
                    if (cpu_result.ready) {
                        ++m_cpu_predictions;
                        return cpu_result;
                    }
                }
                if (!ready) {
                    return {};
                }
                ++m_cpu_fallbacks;
            }
            auto& stream = m_network.get_stream();
            stream.enqueue_barrier({ready});
            const size_t bytes = size_t{head->hidden} * sizeof(ov::float16);
            const size_t tokens = hidden->get_layout().count() / head->hidden;
            if (m_previous_converter) {
                if (m_previous_epoch != m_epoch) {
                    const auto input = m_network.get_primitive(m_previous_input)->output_memory_ptr();
                    const ov::Shape expected{m_previous_rows.size(), 1, head->hidden};
                    OPENVINO_ASSERT(input && input->get_layout().get_shape() == expected && input->get_layout().data_type == cldnn::data_types::f32,
                                    "Native LES feedback expects [exported layers, one sequence, hidden] FP32");
                    m_previous_converter->set_input_data("state", input);
                    auto converted = m_previous_converter->execute({ready}).at("packed");
                    m_previous_values = converted.get_memory(false);
                    m_previous_ready = converted.get_event();
                    m_previous_epoch = m_epoch;
                }
                const auto waits = moe_otd::copy_dependencies(m_previous_converter->get_stream(), {m_previous_ready});
                const auto row = m_previous_rows.at(m_predictor_layers.at(target));
                head->store_previous(*m_previous_values, row * bytes, m_prefetcher->get_copy_queue(), waits);
            }
            return head->execute(hidden, stream.enqueue_marker({}, true), tokens * m_predictor->top_k(), m_prefetcher->get_copy_queue());
        }
#ifdef ENABLE_ONEDNN_FOR_GPU
        return m_routers.at(target)->enqueue(hidden, ready, m_prefetcher->get_copy_queue());
#else
        return {};
#endif
    }();
    if (!result.ready) {
        return false;
    }
    state = {hidden, ready, result.indices, result.weights, result.ready, std::make_shared<std::atomic<bool>>(true), false, result.cpu_indices, m_epoch};
    return true;
}

void LookaheadContext::record_recall(const cldnn::primitive_id& id, const std::vector<uint32_t>& actual) {
    const auto layer = m_predictor_layers.find(id);
    const auto prediction = m_predictions.find(id);
    if (layer == m_predictor_layers.end() || prediction == m_predictions.end() || prediction->second.epoch != m_epoch || !prediction->second.cpu_indices) {
        return;
    }
    if (!prediction->second.predicted_indices) {
        auto* completion = dynamic_cast<cldnn::ocl::ocl_base_event*>(prediction->second.prediction_ready.get());
        if (!completion || completion->get().getInfo<CL_EVENT_COMMAND_EXECUTION_STATUS>() != CL_COMPLETE) {
            return;
        }
    } else {
        prediction->second.prediction_ready->wait();
    }
    const auto& predicted = *prediction->second.cpu_indices;
    auto& recall = m_recall[layer->second];
    recall.selections += actual.size();
    const size_t predicted_k = m_predictor->top_k();
    const size_t tokens = predicted.size() / predicted_k;
    OPENVINO_ASSERT(tokens && actual.size() % tokens == 0, "Invalid LES recall row count");
    const size_t actual_k = actual.size() / tokens;
    for (size_t index = 0; index < actual.size(); ++index) {
        const auto first = predicted.begin() + index / actual_k * predicted_k;
        if (std::find(first, first + predicted_k, actual[index]) != first + predicted_k) {
            ++recall.matched;
        }
    }
}

LesPredictor::Head* LookaheadContext::predictor_head(const cldnn::primitive_id& id) {
    const auto layer = m_predictor_layers.find(id);
    return m_predictor && layer != m_predictor_layers.end() ? m_predictor->find(layer->second) : nullptr;
}

void LookaheadContext::update_previous(const cldnn::primitive_id& id, const cldnn::memory::ptr& hidden, const std::vector<cldnn::event::ptr>& ready) {
    auto* head = predictor_head(id);
    if (m_previous_converter || !head || !hidden || has_no_speculative_slots(id)) {
        return;
    }
    const auto& layout = hidden->get_layout();
    const size_t row_bytes = size_t{head->hidden} * sizeof(ov::float16);
    if (layout.data_type != cldnn::data_types::f16 || layout.format != cldnn::format::bfyx || layout.get_linear_size() != layout.count() ||
        layout.count() < head->hidden || layout.count() % head->hidden != 0) {
        GPU_DEBUG_INFO << "LES predictor: cannot keep the previous-token input of " << id << " for layout " << layout.to_short_string() << std::endl;
        return;
    }
    auto& stream = m_network.get_stream();
    auto waits = moe_otd::copy_dependencies(stream, ready);
    const auto prediction = m_predictions.find(id);
    if (prediction != m_predictions.end() && prediction->second.predicted_indices && prediction->second.prediction_ready) {
        auto prediction_waits = moe_otd::copy_dependencies(stream, {prediction->second.prediction_ready});
        waits.insert(waits.end(), prediction_waits.begin(), prediction_waits.end());
    }
    // The last row is the newest token of a prefill chunk.
    const auto& queue = m_prefetcher->get_copy_queue();
    head->store_previous(*hidden, layout.count() * sizeof(ov::float16) - row_bytes, queue, waits);
}

bool LookaheadContext::has_no_speculative_slots(const cldnn::primitive_id& id) const {
    const auto provider = m_providers.find(id);
    if (provider == m_providers.end()) {
        return false;
    }
    const auto& weights = *provider->second;
    return LRUCache::speculative_quota(weights.resident_capacity(), weights.demand_top_k()) == 0;
}

void LookaheadContext::prefetch(const cldnn::primitive_inst* current_moe) {
    static const bool prefetch_experts = [] {
        const auto* value = std::getenv("MOE_LES_PREFETCH_EXPERTS");
        return value == nullptr || std::string_view(value) != "0";
    }();
    if (!prefetch_experts) {
        return;
    }
    const auto* next_layer = get_next_layer(current_moe);
    if (!next_layer) {
        return;
    }
    const auto& target = next_layer->moe_inst->id();
    const auto provider = m_providers.find(target);
    const auto prediction = m_predictions.find(target);
    if (provider == m_providers.end() || prediction == m_predictions.end()) {
        return;
    }
    auto& state = prediction->second;
    const auto& weights = provider->second;
    if (state.submitted || !state.prediction_ready || !state.cpu_indices || state.cpu_indices->empty() ||
        LRUCache::speculative_quota(weights->resident_capacity(), weights->demand_top_k()) == 0) {
        return;
    }
    const auto predicted_count = state.cpu_indices->size();
    state.submitted = true;
    state.consumed->store(false, std::memory_order_release);
    m_network.get_stream().flush();
    m_prefetcher->submit_prefetch(
        {m_layer_indices.at(target), m_epoch, predicted_count, state.predicted_indices, state.prediction_ready, weights, state.consumed, state.cpu_indices});
}

std::shared_ptr<LookaheadContext> LookaheadRegistry::acquire(cldnn::network& network) {
    const auto& config = network.get_config();
    if (!config.get_moe_lookahead_prefetch() || config.get_offload_ratio() == 0 || network.get_id() == 0) {
        return {};
    }
    if (network.get_engine().type() != cldnn::engine_types::ocl) {
        OPENVINO_THROW("LES lookahead prefetch requires the OpenCL runtime");
    }
    OPENVINO_ASSERT(config.get_offload_ratio() < 100 && config.get_num_streams() == 1 && !config.get_record_replay(),
                    "LES requires offload ratio in [1,99], one stream and no record/replay");
    static std::mutex mutex;
    static std::unordered_map<uint32_t, std::weak_ptr<LookaheadContext>> registry;
    std::lock_guard<std::mutex> lock(mutex);
    for (auto entry = registry.begin(); entry != registry.end();) {
        entry = entry->second.expired() ? registry.erase(entry) : std::next(entry);
    }
    auto& entry = registry[network.get_id()];
    auto context = entry.lock();
    if (!context) {
        context = std::make_shared<LookaheadContext>(network);
        entry = context;
    }
    std::weak_ptr<LookaheadContext> weak_context = context;
    network.set_shutdown_callback([weak_context] {
        if (auto live_context = weak_context.lock()) {
            live_context->shutdown();
        }
    });
    return context;
}

}  // namespace ov::intel_gpu::ocl::moe