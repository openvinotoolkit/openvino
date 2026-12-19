// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "megakernel/infer_request.hpp"

#include <algorithm>
#include <cstring>

#include "openvino/core/type/float16.hpp"
#include "openvino/runtime/make_tensor.hpp"

namespace intel_npu::megakernel {

namespace {

// The inputs of a language model that carries pictures (a VLM): the kernels take text, so a request that has them set
// is refused instead of run as if it had not.
constexpr const char* kPictureInputs[] = {"visual_pos_masks", "deepstack_visual_embeds"};

}  // namespace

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

void InferRequest::run(Session& session,
                       const std::function<StepInput(std::size_t first, std::size_t count)>& input,
                       std::size_t n,
                       std::size_t pos0,
                       float* logits) {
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
    session.expectLength(pos0 + n);
    const auto chunk = session.maxStepTokens();
    std::size_t done = 0;
    while (n - done > chunk) {  // a prompt longer than one prefill launch: the earlier chunks only fill the caches
        session.fill(input(done, chunk), chunk, pos0 + done);
        done += chunk;
    }
    session.eval(input(done, n - done), n - done, pos0 + done, logits);
}

void InferRequest::checkTextPositions(std::size_t pos0, std::size_t n) const {
    for (const char* name : kPictureInputs) {
        const auto tensor = findTensor(get_inputs(), name);
        OPENVINO_ASSERT(!tensor || tensor->get_size() == 0,
                        "Megakernel: ",
                        name,
                        " is set: a request with pictures is not supported, only text");
    }
    const auto positions = findTensor(get_inputs(), "position_ids");
    if (!positions || positions->get_size() == 0) {
        return;
    }
    // Text has one position per token in every row (a multimodal rotary embedding has several rows, equal for text),
    // counted from the first token of the request: anything else is a picture's layout, which the kernels do not have.
    OPENVINO_ASSERT(positions->get_element_type() == ov::element::i64, "Megakernel: position_ids must be i64");
    const std::size_t rows = positions->get_size() / n;
    OPENVINO_ASSERT(positions->get_size() == rows * n, "Megakernel: position_ids does not have one position per token");
    const auto* data = positions->data<const std::int64_t>();
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t i = 0; i < n; ++i) {
            OPENVINO_ASSERT(data[row * n + i] == static_cast<std::int64_t>(pos0 + i),
                            "Megakernel: position_ids are not the consecutive positions of text (a request with "
                            "pictures is not supported)");
        }
    }
}

void InferRequest::infer() {
    auto& session = *m_session;
    const auto& manifest = session.manifest();
    const bool embeds = manifest.embedWidth != 0;
    const auto input = tensorNamed(get_inputs(), embeds ? "inputs_embeds" : "input_ids");
    const auto mask = tensorNamed(get_inputs(), "attention_mask");
    const auto& ish = input->get_shape();
    const auto& msh = mask->get_shape();
    if (embeds) {
        OPENVINO_ASSERT(ish.size() == 3 && ish[0] == 1 && ish[2] == manifest.embedWidth,
                        "Megakernel: inputs_embeds must be [1, S, ",
                        manifest.embedWidth,
                        "] (batch 1)");
        OPENVINO_ASSERT(input->get_element_type() == ov::element::f32 || input->get_element_type() == ov::element::f16,
                        "Megakernel: inputs_embeds must be f32 or f16");
    } else {
        OPENVINO_ASSERT(ish.size() == 2 && ish[0] == 1, "Megakernel: input_ids must be [1, S] (batch 1)");
        OPENVINO_ASSERT(input->get_element_type() == ov::element::i64, "Megakernel: input_ids must be i64");
    }
    OPENVINO_ASSERT(msh.size() == 2 && msh[0] == 1 && msh[1] >= ish[1],
                    "Megakernel: attention_mask must be [1, past + S]");
    const std::size_t n = ish[1], pos0 = msh[1] - n;
    OPENVINO_ASSERT(n != 0, "Megakernel: the input is empty");
    if (embeds) {
        checkTextPositions(pos0, n);
    }

    if (pos0 == 0) {
        session.reset();
    }
    const auto out = tensorNamed(get_outputs(), "logits");
    const std::size_t modelVocab = m_compiledModel->modelVocab();
    const std::size_t vocab = modelVocab != 0 ? modelVocab : manifest.vocab;
    out->set_shape(ov::Shape{1, 1, vocab});
    // the package's padded rows past the model's vocabulary are computed into a buffer of their own and dropped
    if (vocab != manifest.vocab) {
        m_padded.resize(manifest.vocab);
    }
    auto* logits = vocab != manifest.vocab ? m_padded.data() : static_cast<float*>(out->data());
    const auto trim = [&] {
        if (vocab != manifest.vocab) {
            std::copy_n(m_padded.data(), vocab, static_cast<float*>(out->data()));
        }
    };

    if (!embeds) {
        const auto* ids = static_cast<const std::int64_t*>(input->data());
        std::vector<std::uint32_t> tokens(n);
        std::transform(ids, ids + n, tokens.begin(), [](std::int64_t id) {
            return static_cast<std::uint32_t>(id);
        });
        run(
            session,
            [&tokens](std::size_t first, std::size_t) {
                return StepInput(tokens.data() + first);
            },
            n,
            pos0,
            logits);
        trim();
        return;
    }
    const std::size_t width = manifest.embedWidth;
    const bool half = input->get_element_type() == ov::element::f16;
    std::vector<std::uint16_t> rows;  // the f16 bits of the rows of one launch
    run(
        session,
        [&](std::size_t first, std::size_t count) {
            rows.resize(count * width);
            if (half) {
                std::memcpy(rows.data(),
                            static_cast<const std::uint16_t*>(input->data()) + first * width,
                            rows.size() * sizeof(std::uint16_t));
            } else {
                const auto* src = static_cast<const float*>(input->data()) + first * width;
                std::transform(src, src + rows.size(), rows.begin(), [](float v) {
                    return ov::float16(v).to_bits();
                });
            }
            return StepInput::embeddings(rows.data());
        },
        n,
        pos0,
        logits);
    trim();
}

std::vector<ov::SoPtr<ov::IVariableState>> InferRequest::query_state() const {
    std::vector<ov::SoPtr<ov::IVariableState>> out;
    for (const auto& s : m_states) {
        out.emplace_back(s);
    }
    return out;
}

ov::SoPtr<ov::ITensor> InferRequest::findTensor(const std::vector<ov::Output<const ov::Node>>& ports,
                                                const char* name) const {
    for (const auto& p : ports) {
        if (p.get_names().count(name)) {
            return get_tensor(p);
        }
    }
    return {};
}

ov::SoPtr<ov::ITensor> InferRequest::tensorNamed(const std::vector<ov::Output<const ov::Node>>& ports,
                                                 const char* name) const {
    auto tensor = findTensor(ports, name);
    OPENVINO_ASSERT(tensor, "Megakernel: the model has no port named ", name);
    return tensor;
}

}  // namespace intel_npu::megakernel
