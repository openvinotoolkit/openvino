// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <functional>
#include <memory>
#include <vector>

#include "megakernel/compiled_model.hpp"
#include "megakernel/session.hpp"
#include "openvino/runtime/isync_infer_request.hpp"
#include "openvino/runtime/ivariable_state.hpp"

namespace intel_npu::megakernel {

// The KV cache as one state: GenAI's reset_state() starts the next conversation from position 0.
class State final : public ov::IVariableState {
public:
    explicit State(std::function<void()> reset) : ov::IVariableState("megakernel_kv"), m_reset(std::move(reset)) {}
    void reset() override {
        m_reset();
    }

private:
    std::function<void()> m_reset;
};

// One request: the ports' tensors and the flow of a model run over its own session on the package (a rewind to the
// request's position, prefill chunks, the last token's logits). Requests of one compiled model run one launch at a
// time, each with its own KV cache.
class InferRequest final : public ov::ISyncInferRequest {
public:
    explicit InferRequest(const std::shared_ptr<const CompiledModel>& compiledModel);

    void infer() override;
    std::vector<ov::SoPtr<ov::IVariableState>> query_state() const override;
    std::vector<ov::ProfilingInfo> get_profiling_info() const override {
        return {};
    }

private:
    ov::SoPtr<ov::ITensor> tensorNamed(const std::vector<ov::Output<const ov::Node>>& ports, const char* name) const;
    // The tensor of the port named `name`; empty when the model has none.
    ov::SoPtr<ov::ITensor> findTensor(const std::vector<ov::Output<const ov::Node>>& ports, const char* name) const;
    // Throws unless the request is text from position `pos0`: no picture inputs, and position_ids (when the model has
    // them) the consecutive positions pos0 .. pos0 + n - 1 in every row.
    void checkTextPositions(std::size_t pos0, std::size_t n) const;
    // Evaluates the `n` tokens at `pos0`, whose input `input(first, count)` gives for the launch of tokens
    // [first, first + count), and writes the last token's logits (vocab floats) to `logits`.
    static void run(Session& session,
                    const std::function<StepInput(std::size_t first, std::size_t count)>& input,
                    std::size_t n,
                    std::size_t pos0,
                    float* logits);

    std::shared_ptr<const CompiledModel> m_compiledModel;
    std::shared_ptr<Session> m_session;
    std::vector<float> m_padded;  // the logits of a package with a padded vocabulary
    std::vector<std::shared_ptr<State>> m_states;
};

}  // namespace intel_npu::megakernel
