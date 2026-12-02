// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "utils/graph_serializer/hsm_writer_handler.hpp"

#include <cstddef>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <utility>

#include "openvino/core/except.hpp"
#include "openvino/core/model.hpp"
#include "openvino/runtime/hsm_model_struct.hpp"
#include "openvino/runtime/hsm_weights.hpp"
#include "openvino/runtime/hsm_writer.hpp"
#include "openvino/util/memory.hpp"
#include "utils/graph_serializer/hsm_common.hpp"
#include "utils/graph_serializer/serializer.hpp"

namespace ov::intel_cpu {

namespace {
// Page-aligned start and slot size: each section covers whole pages
constexpr runtime::hsm::SectionAlignment section_alignment{ov::util::min_page_alignment, 0};

// One serialization pass feeds both sections: write_weights() streams the constants out as they are produced and
// keeps the (small) XML for model_xml(), so the encoders must run in that order.
class HsmModelSerialization {
public:
    HsmModelSerialization(std::shared_ptr<ov::Model> model,
                          ModelSerializer::CacheEncrypt encrypt_fn,
                          bool weightless_mode)
        : m_model(std::move(model)),
          m_encrypt_fn(std::move(encrypt_fn)),
          m_weightless_mode(weightless_mode) {}

    void write_weights(std::ostream& weights) {
        std::string xml_text;
        runtime::hsm::SinkStreamBuf xml_buf{[&xml_text](ov::util::MemoryView chunk) {
            xml_text.append(reinterpret_cast<const char*>(chunk.data()), chunk.size());
        }};
        std::ostream xml(&xml_buf);
        serialize_model(m_model, weights, xml, m_encrypt_fn, m_weightless_mode);
        OPENVINO_ASSERT(xml.good(), "[CPU] Cannot serialize the model into the HSM blob.");
        m_xml = std::move(xml_text);
    }

    [[nodiscard]] ov::util::MemoryView model_xml() const {
        OPENVINO_ASSERT(m_xml, "[CPU] The weights section must be encoded before the model section.");
        return ov::util::as_memory_view(*m_xml);
    }

private:
    std::shared_ptr<ov::Model> m_model;
    ModelSerializer::CacheEncrypt m_encrypt_fn;
    bool m_weightless_mode;
    std::optional<std::string> m_xml;
};
}  // namespace

HsmWriterHandler::HsmWriterHandler(std::shared_ptr<ov::Model> model,
                                   std::string runtime_requirements,
                                   ModelSerializer::CacheEncrypt encrypt_fn,
                                   bool weightless_mode)
    : m_runtime_requirements(std::move(runtime_requirements)) {
    const auto serialization =
        std::make_shared<HsmModelSerialization>(std::move(model), std::move(encrypt_fn), weightless_mode);
    m_weights_encoder = std::make_shared<runtime::hsm::WeightsEncoder>([serialization](std::ostream& weights) {
        serialization->write_weights(weights);
    });
    m_model_encoder = std::make_shared<runtime::hsm::ModelStructEncoder>([serialization] {
        return serialization->model_xml();
    });
}

void HsmWriterHandler::handle_section(runtime::hsm::IWriter& writer) const {
    const auto add = [&writer](const hsm::SectionId& id, auto&&... args) {
        OPENVINO_ASSERT(writer.add_section(id.device, id.tag, std::forward<decltype(args)>(args)...),
                        "[CPU] Cannot add HSM section ",
                        id.tag.id());
    };

    // Requirements come first so that an import can reject an incompatible blob before reading any payload.
    // CVS-196454: encode with the common Runtime Requirements codec.
    add(hsm::runtime_requirements,
        ov::util::MemoryView{reinterpret_cast<const std::byte*>(m_runtime_requirements.data()),
                             m_runtime_requirements.size()});
    if (m_model_id) {
        add(hsm::model_id, ov::util::as_memory_view(*m_model_id));
    }
    // The weights are encoded before the model, see HsmModelSerialization.
    add(hsm::weights, m_weights_encoder, section_alignment);
    add(hsm::model_struct, m_model_encoder, section_alignment);
}

}  // namespace ov::intel_cpu
