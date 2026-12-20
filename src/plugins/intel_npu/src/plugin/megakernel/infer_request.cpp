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

template <class Src>
void storeRows(const Src* src, std::size_t count, const std::string& dtype, std::vector<std::uint8_t>& out) {
    const std::size_t size = dtype == "f16" ? 2 : 4;
    out.resize(count * size);
    for (std::size_t i = 0; i < count; ++i) {
        std::uint8_t* at = out.data() + i * size;
        if (dtype == "f16") {
            const std::uint16_t bits = ov::float16(static_cast<float>(src[i])).to_bits();
            std::memcpy(at, &bits, size);
        } else if (dtype == "f32") {
            const float v = static_cast<float>(src[i]);
            std::memcpy(at, &v, size);
        } else if (dtype == "i32") {
            const auto v = static_cast<std::int32_t>(src[i]);
            std::memcpy(at, &v, size);
        } else {
            const auto v = static_cast<std::uint32_t>(src[i]);
            std::memcpy(at, &v, size);
        }
    }
}

// The values of a model input as the kernels' buffer holds them (dtype f16, f32, i32 or u32).
std::vector<std::uint8_t> toBuffer(const ov::ITensor& tensor, const std::string& dtype) {
    std::vector<std::uint8_t> out;
    const auto type = tensor.get_element_type();
    const std::size_t count = tensor.get_size();
    if (type == ov::element::f32) {
        storeRows(tensor.data<const float>(), count, dtype, out);
    } else if (type == ov::element::f16) {
        storeRows(tensor.data<const ov::float16>(), count, dtype, out);
    } else if (type == ov::element::i64) {
        storeRows(tensor.data<const std::int64_t>(), count, dtype, out);
    } else if (type == ov::element::i32) {
        storeRows(tensor.data<const std::int32_t>(), count, dtype, out);
    } else if (type == ov::element::u32) {
        storeRows(tensor.data<const std::uint32_t>(), count, dtype, out);
    } else {
        OPENVINO_THROW("Megakernel: a model input of type ", type, " is not supported");
    }
    return out;
}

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
    const bool ids = manifest.hasIds;
    // the tokens of the request are counted by input_ids, or by the first model input when the package has no ids
    const auto input = tensorNamed(get_inputs(), ids ? kIdsPort : manifest.inputs.front().port.c_str());
    const auto mask = tensorNamed(get_inputs(), "attention_mask");
    const auto& ish = input->get_shape();
    const auto& msh = mask->get_shape();
    if (ids) {
        OPENVINO_ASSERT(ish.size() == 2 && ish[0] == 1, "Megakernel: input_ids must be [1, S] (batch 1)");
        OPENVINO_ASSERT(input->get_element_type() == ov::element::i64, "Megakernel: input_ids must be i64");
    } else {
        OPENVINO_ASSERT(ish.size() >= 2 && ish[0] == 1,
                        "Megakernel: ",
                        manifest.inputs.front().port,
                        " must be [1, S, ...] (batch 1)");
    }
    OPENVINO_ASSERT(msh.size() == 2 && msh[0] == 1 && msh[1] >= ish[1],
                    "Megakernel: attention_mask must be [1, past + S]");
    const std::size_t n = ish[1], pos0 = msh[1] - n;
    OPENVINO_ASSERT(n != 0, "Megakernel: the input is empty");
    if (!ids) {
        checkTextPositions(pos0, n);  // a package without ids takes the model's embeddings: text only
    }
    // the model inputs the package takes per token: one block per declared input, in the manifest's order
    std::vector<std::vector<std::uint8_t>> blocks;
    for (const auto& in : manifest.inputs) {
        const auto tensor = tensorNamed(get_inputs(), in.port.c_str());
        OPENVINO_ASSERT(tensor->get_size() == n * in.width,
                        "Megakernel: input ",
                        in.port,
                        " has ",
                        tensor->get_size(),
                        " elements, a step of ",
                        n,
                        " tokens needs ",
                        n * in.width);
        blocks.push_back(toBuffer(*tensor, in.dtype));
    }
    const auto withBlocks = [&blocks](StepInput step) {
        for (const auto& block : blocks) {
            step.rows.push_back(block.data());
        }
        return step;
    };

    if (pos0 == 0) {
        session.reset();
    }
    const auto out = tensorNamed(get_outputs(), "logits");
    const std::size_t vocab = manifest.modelVocab;
    out->set_shape(ov::Shape{1, 1, vocab});
    auto* logits = static_cast<float*>(out->data());

    if (!ids) {
        session.process(withBlocks(StepInput(nullptr)), n, pos0, logits, vocab);
        return;
    }
    const auto* ids64 = static_cast<const std::int64_t*>(input->data());
    std::vector<std::uint32_t> tokens(n);
    std::transform(ids64, ids64 + n, tokens.begin(), [](std::int64_t id) {
        return static_cast<std::uint32_t>(id);
    });
    session.process(withBlocks(StepInput(tokens.data())), n, pos0, logits, vocab);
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
