// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>

#include "bagel_compiled_model.hpp"
#include "openvino/runtime/iasync_infer_request.hpp"
#include "openvino/runtime/isync_infer_request.hpp"

namespace ov {
namespace npuw {

class BagelInferRequest : public ov::ISyncInferRequest {
public:
    explicit BagelInferRequest(std::shared_ptr<const BagelCompiledModel> compiled_model);

    void infer() override;
    ov::SoPtr<ov::ITensor> get_tensor(const ov::Output<const ov::Node>& port) const override;
    void set_tensor(const ov::Output<const ov::Node>& port, const ov::SoPtr<ov::ITensor>& tensor) override;
    void check_tensors() const override {}
    std::vector<ov::ProfilingInfo> get_profiling_info() const override {
        return {};
    }
    std::vector<ov::SoPtr<ov::IVariableState>> query_state() const override {
        return {};
    }

private:
    // Inner request of one static variant, with its ports in the order of the outer model ports;
    // an output the variant does not compute (logits outside decode) is empty
    struct Variant {
        std::shared_ptr<ov::IAsyncInferRequest> request;
        std::vector<ov::Output<const ov::Node>> inputs;
        std::vector<std::optional<ov::Output<const ov::Node>>> outputs;
        std::uint64_t last_use = 0;
    };

    // Real and padded sizes of the last language-model call, used to crop its outputs
    struct LMCall {
        std::size_t seq = 0, seq_padded = 0, kv = 0, kv_padded = 0, und = 0, gen = 0;
    };

    Variant& variant_for(const ov::SoPtr<ov::ICompiledModel>& compiled);
    Variant& create_variant(const ov::SoPtr<ov::ICompiledModel>& compiled);
    std::size_t max_live_requests() const noexcept;
    void evict_oldest_variant();
    ov::SoPtr<ov::ITensor> input(const std::string& name) const;
    ov::SoPtr<ov::ITensor> inner_input(const Variant& variant, const std::string& name) const;
    void infer_language_model();
    void infer_per_shape();
    void crop_output(std::size_t idx);
    bool keeps_tensor(std::size_t idx) const;

    std::shared_ptr<const BagelCompiledModel> m_compiled_model;
    std::unordered_map<std::string, std::size_t> m_input_idx;
    std::map<const ov::ICompiledModel*, Variant> m_variants;
    std::uint64_t m_use_count = 0;

    Variant* m_last = nullptr;
    LMCall m_call;
    // Ref-counted handles to past_key_values.* bound during the last infer(), so lazy present.* crops
    // remain valid even if the caller rebinds inputs before reading outputs (without forcing eager crops)
    std::unordered_map<std::string, ov::SoPtr<ov::ITensor>> m_last_past;
    // Language-model outputs are cropped on first read, so unread outputs (e.g. the KV cache
    // during diffusion steps) cost nothing
    std::vector<bool> m_pending;
    // Outputs the caller has bound with set_tensor(). They, and outputs whose tensor the caller still holds
    // from get_tensor(), are filled in place at the end of infer() so the caller's buffer or handle stays
    // valid (see keeps_tensor()); the other outputs are cropped lazily, even if they were read before
    std::vector<bool> m_bound;
};

}  // namespace npuw
}  // namespace ov
