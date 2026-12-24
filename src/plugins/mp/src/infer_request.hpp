// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "mp/mp_debug.hpp"
#include "openvino/runtime/isync_infer_request.hpp"
#include "openvino/runtime/ivariable_state.hpp"
#include "openvino/runtime/tensor.hpp"

namespace ov::mp {

class CompiledModel;

/// \brief Inference request for single-graph tensor parallel.
///
/// Every rank has a compiled model of its own, with the collectives already in
/// the graph. An inference sets the user's inputs on all of them and runs them in
/// parallel. The outputs are rank 0's: their tensors are got and set on rank 0's request.
class InferRequest : public ov::ISyncInferRequest {
public:
    explicit InferRequest(const std::shared_ptr<const CompiledModel>& compiled_model);
    ~InferRequest() override;

    void infer() override;

    /// Outputs go to rank 0's request; the paged-attention cache ports are bound by the plugin
    /// (ov::AttentionCache) and refused here.
    void set_tensor(const ov::Output<const ov::Node>& port, const ov::SoPtr<ov::ITensor>& tensor) override;
    ov::SoPtr<ov::ITensor> get_tensor(const ov::Output<const ov::Node>& port) const override;

    /// The caller is not expected to supply the paged-attention cache: that
    /// memory belongs to the plugin, which binds it per rank. Every other
    /// input still has to carry a tensor before an inference starts; so do the
    /// output tensors the caller set, which rank 0 alone would check otherwise.
    void check_tensors() const override;

    std::vector<ov::SoPtr<ov::IVariableState>> query_state() const override;

    std::vector<ov::ProfilingInfo> get_profiling_info() const override;

private:
    /// Throws unless the attention cache, if the model has one, is allocated.
    void bind_cache();

    bool is_cache_port(const ov::Output<const ov::Node>& port) const;

    /// Give every rank the caller's inputs, staging the small ones.
    void set_rank_inputs();

    /// Run all ranks and wait for them.
    void run_ranks();

    /// Returns the tensor to hand rank `rank` for user input `input_idx`, or a
    /// null pointer to hand the caller's tensor unchanged.
    ov::SoPtr<ov::ITensor> stage_input(size_t rank, size_t input_idx, const ov::SoPtr<ov::ITensor>& user_tensor);

    std::shared_ptr<const CompiledModel> m_compiled_model;

    /// One infer request per rank.
    std::vector<ov::SoPtr<ov::IAsyncInferRequest>> m_rank_requests;

    /// Cached fan-out wrappers, built on the first query_state().
    /// Returning the same vector every time keeps object identity stable for downstream
    /// consumers and avoids re-grouping the per-rank states.
    mutable std::mutex m_state_mutex;
    mutable std::vector<ov::SoPtr<ov::IVariableState>> m_fanout_states;

    /// Per user input: whether it names a paged-attention cache port.
    /// Those are filled from the cache controller, not from the caller's tensors.
    std::vector<uint8_t> m_cache_input;

    /// Per user output: the tensor the caller set, if any; rank 0 writes into it.
    std::vector<ov::SoPtr<ov::ITensor>> m_user_outputs;

    /// Registration with the cache controller, which binds the cache to the rank requests.
    uint64_t m_cache_registration = 0;

    /// Size ceiling for staging an input through plugin-owned host memory.
    size_t m_stage_limit = 0;

    /// Plugin-owned USM-host staging for small user inputs.
    /// Empty entries mean "not staged": either the input is too large,
    /// or the caller already supplies device-side memory,
    /// or the rank's context refused to allocate.
    std::vector<std::vector<ov::SoPtr<ov::ITensor>>> m_input_stage;
    /// Bytes actually allocated per staging tensor. Kept apart from the
    /// tensor's own size because set_shape() shrinks that, and a port that
    /// alternates between a long prompt and a single token would otherwise
    /// reallocate on every switch.
    std::vector<std::vector<size_t>> m_input_stage_capacity;
    /// Ports whose staging was tried and failed; never retried.
    std::vector<std::vector<uint8_t>> m_input_stage_refused;
};

}  // namespace ov::mp
