// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "../expert_weight_providers.hpp"
#include "intel_gpu/graph/les_context.hpp"
#include "les_predictor.hpp"
#include "lookahead_router.hpp"
#include "moe_lookahead_prefetcher.hpp"
#include "openvino/runtime/threading/itask_executor.hpp"

namespace ov::intel_gpu::ocl::moe {

struct LookaheadLayerDesc {
    const cldnn::primitive_inst* moe_inst = nullptr;
    const cldnn::primitive_inst* router_fc_inst = nullptr;
    cldnn::memory::ptr weight_mem;
    uint32_t num_experts = 0;
    uint32_t hidden_size = 0;
    bool is_supported = false;
};

class LookaheadContext {
public:
    struct Prediction {
        cldnn::memory::ptr hidden;
        cldnn::event::ptr hidden_ready;
        cldnn::memory::ptr predicted_indices;
        cldnn::memory::ptr predicted_weights;
        cldnn::event::ptr prediction_ready;
        std::shared_ptr<std::atomic<bool>> consumed;
        bool submitted = false;
        std::shared_ptr<std::vector<uint32_t>> cpu_indices;
        uint64_t epoch = 0;
    };

    explicit LookaheadContext(cldnn::network& network);
    ~LookaheadContext();
    void shutdown() noexcept;
    void build_once(cldnn::network& network);
    const LookaheadLayerDesc* get_next_layer(const cldnn::primitive_inst* current_moe) const;
    ExpertPrefetcher& prefetcher() {
        return *m_prefetcher;
    }
    uint64_t epoch() const {
        return m_epoch;
    }
    const std::vector<cldnn::program::les_router_link>& links() const {
        return m_links;
    }

    void enter(const cldnn::primitive_id& id);
    void recover();
    bool prediction_enabled(const cldnn::primitive_id& id, size_t tokens);
    bool has_no_speculative_slots(const cldnn::primitive_id& id) const;
    void record_recall(const cldnn::primitive_id& id, const std::vector<uint32_t>& actual);
    void demand_partitioned(const cldnn::primitive_id& id);
    void pause_for_prefill();
    // Program-owned partial OTD weight allocations can belong to only one active LES context.
    void claim_otd_weight_buffers(const RoutedWeightViews& weights);
    std::shared_ptr<IExpertWeightProvider> bind(const cldnn::primitive_id& id, std::shared_ptr<IExpertWeightProvider> provider);

    Prediction prediction(const cldnn::primitive_id& id) const {
        auto found = m_predictions.find(id);
        return found == m_predictions.end() ? Prediction{} : found->second;
    }

    bool predict(const LookaheadLayerDesc& next_layer,
                 const cldnn::memory::ptr& hidden,
                 const cldnn::event::ptr& ready,
                 const cldnn::event::ptr& hidden_ready = {});
    bool cpu_predictor_enabled() const {
        return static_cast<bool>(m_cpu_executor);
    }
    void prefetch(const cldnn::primitive_inst* current_moe);
    // Stores the layer input as the "previous token" half of its predictor head; a no-op without a predictor.
    void update_previous(const cldnn::primitive_id& id, const cldnn::memory::ptr& hidden, const std::vector<cldnn::event::ptr>& ready);

private:
    LesPredictor::Head* predictor_head(const cldnn::primitive_id& id);
    LookaheadReadback::Result predict_cpu(const LesPredictor::Head& head, size_t layer, const cldnn::memory::ptr& hidden, const cldnn::event::ptr& ready);

    cldnn::network& m_network;
    cldnn::stream::ptr m_compute_stream;
    std::vector<cldnn::program::les_router_link> m_links;
    std::once_flag m_init_flag;
    std::unordered_map<cldnn::primitive_id, uint32_t> m_layer_indices;
    std::vector<LookaheadLayerDesc> m_layers;
    std::unordered_map<const cldnn::primitive_inst*, size_t> m_moe_to_next_index;
    uint64_t m_epoch = 0;
    std::optional<uint32_t> m_cursor;
    std::unordered_map<cldnn::primitive_id, std::shared_ptr<OffloadExpertWeightProvider>> m_providers;
#ifdef ENABLE_ONEDNN_FOR_GPU
    std::unordered_map<cldnn::primitive_id, std::unique_ptr<LookaheadRouter>> m_routers;
#endif
    std::unique_ptr<LesPredictor> m_predictor;
    std::shared_ptr<ov::threading::ITaskExecutor> m_cpu_executor;
    size_t m_cpu_predictions = 0;
    size_t m_cpu_fallbacks = 0;
    cldnn::primitive_id m_previous_input;
    cldnn::primitive_id m_past_lens_input;
    std::optional<uint32_t> m_last_checked_layer;
    bool m_has_past = false;
    std::unordered_map<size_t, size_t> m_previous_rows;
    std::vector<const void*> m_claimed_otd_weight_buffers;
    cldnn::network::ptr m_previous_converter;
    cldnn::memory::ptr m_previous_values;
    cldnn::event::ptr m_previous_ready;
    std::optional<uint64_t> m_previous_epoch;
    std::unordered_map<cldnn::primitive_id, size_t> m_predictor_layers;
    std::unordered_map<cldnn::primitive_id, Prediction> m_predictions;
    struct Recall {
        uint64_t matched = 0;
        uint64_t selections = 0;
    };
    std::unordered_map<size_t, Recall> m_recall;
    std::unique_ptr<ExpertPrefetcher> m_prefetcher;
};

}  // namespace ov::intel_gpu::ocl::moe