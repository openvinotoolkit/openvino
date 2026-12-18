// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "megakernel/infer_request.hpp"

#include <algorithm>

#include "openvino/runtime/make_tensor.hpp"

namespace intel_npu::megakernel {

InferRequest::InferRequest(const std::shared_ptr<const CompiledModel>& compiledModel)
    : ov::ISyncInferRequest(compiledModel),
      m_compiledModel(compiledModel) {
    // the base class leaves every port's tensor null; GenAI reads and reshapes them before the first set_tensor
    auto alloc = [this](const ov::Output<const ov::Node>& port) {
        allocate_tensor(port, [&port](ov::SoPtr<ov::ITensor>& t) {
            ov::Shape shape;
            for (const auto& d : port.get_partial_shape()) {
                shape.push_back(d.is_static() ? d.get_length() : 0);
            }
            t = ov::make_tensor(port.get_element_type(), shape);
        });
    };
    for (const auto& p : get_inputs()) {
        alloc(p);
    }
    for (const auto& p : get_outputs()) {
        alloc(p);
    }
    m_session = std::make_shared<Session>(compiledModel->package());
    auto session = m_session;
    m_states.push_back(std::make_shared<State>([session] {
        session->reset();
    }));
}

void InferRequest::run(Session& session, const std::int64_t* ids, std::size_t n, std::size_t pos0, float* logits) {
    std::vector<std::uint32_t> tokens(n);
    std::transform(ids, ids + n, tokens.begin(), [](std::int64_t id) {
        return static_cast<std::uint32_t>(id);
    });
    const std::size_t length = session.position();
    if (pos0 != length) {
        OPENVINO_ASSERT(pos0 < length && session.canRewindTo(pos0),
                        "Megakernel: the request continues at position ",
                        pos0,
                        " but the KV cache holds ",
                        length,
                        " and cannot be rewound to it");
        session.seek(pos0);
    }
    const auto chunk = session.maxStepTokens();
    std::size_t done = 0;
    while (n - done > chunk) {  // a prompt longer than one prefill launch: the earlier chunks only fill the caches
        session.fill(tokens.data() + done, chunk, pos0 + done);
        done += chunk;
    }
    session.eval(tokens.data() + done, n - done, pos0 + done, logits);
}

void InferRequest::infer() {
    auto& session = *m_session;
    const auto& manifest = session.manifest();
    const auto ids = tensorNamed(get_inputs(), "input_ids");
    const auto mask = tensorNamed(get_inputs(), "attention_mask");
    const auto& ish = ids->get_shape();
    const auto& msh = mask->get_shape();
    OPENVINO_ASSERT(ish.size() == 2 && ish[0] == 1, "Megakernel: input_ids must be [1, S] (batch 1)");
    OPENVINO_ASSERT(msh.size() == 2 && msh[0] == 1 && msh[1] >= ish[1],
                    "Megakernel: attention_mask must be [1, past + S]");
    OPENVINO_ASSERT(ids->get_element_type() == ov::element::i64, "Megakernel: input_ids must be i64");
    const std::size_t n = ish[1], pos0 = msh[1] - n;
    OPENVINO_ASSERT(n != 0, "Megakernel: input_ids is empty");

    if (pos0 == 0) {
        session.reset();
    }
    const auto out = tensorNamed(get_outputs(), "logits");
    out->set_shape(ov::Shape{1, 1, manifest.vocab});
    run(session, static_cast<const std::int64_t*>(ids->data()), n, pos0, static_cast<float*>(out->data()));
}

std::vector<ov::SoPtr<ov::IVariableState>> InferRequest::query_state() const {
    std::vector<ov::SoPtr<ov::IVariableState>> out;
    for (const auto& s : m_states) {
        out.emplace_back(s);
    }
    return out;
}

ov::SoPtr<ov::ITensor> InferRequest::tensorNamed(const std::vector<ov::Output<const ov::Node>>& ports,
                                                 const char* name) const {
    for (const auto& p : ports) {
        if (p.get_names().count(name)) {
            return get_tensor(p);
        }
    }
    OPENVINO_THROW("Megakernel: the model has no port named ", name);
}

}  // namespace intel_npu::megakernel
