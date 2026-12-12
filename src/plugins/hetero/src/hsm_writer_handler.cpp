// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "hsm_writer_handler.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <sstream>
#include <utility>

#include "hsm_common.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/model.hpp"
#include "openvino/pass/serialize.hpp"
#include "openvino/runtime/hsm_section_io.hpp"
#include "openvino/util/memory.hpp"

namespace ov::hetero {

namespace {
// Page-aligned start and slot size: a section covers whole pages, so a mapped blob can hand it out as is.
constexpr runtime::hsm::SectionAlignment hsm_page_alignment{ov::util::min_page_alignment};

// One serialization pass feeds both IR sections: the weights go to the sink as they are produced, only the small
// XML is kept for the section that follows.
struct HsmIrSerialization {
    std::shared_ptr<ov::Model> model;
    std::string xml;
};

runtime::hsm::SectionEncoderPtr make_ir_weights_encoder(std::ostream& destination,
                                                        std::shared_ptr<HsmIrSerialization> state) {
    return std::make_shared<runtime::hsm::OstreamSectionEncoder>(
        destination,
        [state = std::move(state)](std::ostream& weights_stream) {
            OPENVINO_ASSERT(state->model, "OpenVINO Model is empty");
            std::ostringstream xml_stream;
            ov::pass::Serialize{xml_stream, weights_stream}.run_on_model(state->model);
            OPENVINO_ASSERT(weights_stream, "[HETERO] Failed to serialize the IR weights into the HSM blob");
            state->xml = xml_stream.str();
        });
}

class HsmIrXmlEncoder final : public runtime::hsm::ISectionEncoder {
public:
    explicit HsmIrXmlEncoder(std::shared_ptr<HsmIrSerialization> state) : m_state(std::move(state)) {}

    void encode(const runtime::hsm::SectionSink& sink) const override {
        sink(ov::util::as_memory_view(m_state->xml));
        std::string{}.swap(m_state->xml);
    }

private:
    std::shared_ptr<HsmIrSerialization> m_state;
};

runtime::hsm::SectionEncoderPtr make_blob_encoder(std::ostream& destination,
                                                  std::function<void(std::ostream&)> export_blob) {
    return std::make_shared<runtime::hsm::OstreamSectionEncoder>(
        destination,
        [export_blob = std::move(export_blob)](std::ostream& stream) {
            try {
                export_blob(stream);
            } catch (const ov::NotImplemented& ex) {
                // Only a producer that has not written anything can still be replaced by the IR sections.
                const auto written = stream.rdbuf()->pubseekoff(0, std::ios_base::end, std::ios_base::out);
                OPENVINO_ASSERT(written == 0, "[HETERO] Submodel export failed after partial output: ", ex.what());
                throw;
            }
            OPENVINO_ASSERT(stream, "[HETERO] Failed to export a compiled submodel into the HSM blob");
        });
}
}  // namespace

std::string build_hsm_runtime_requirements() {
    return "hetero=" + std::to_string(hsm::requirements_format_version);
}

HsmWriterHandler::HsmWriterHandler(std::ostream& destination,
                                   std::string metadata,
                                   std::vector<HsmSubmodelPayload> submodels)
    : m_destination(destination),
      m_runtime_requirements(build_hsm_runtime_requirements()),
      m_metadata(std::move(metadata)),
      m_submodels(std::move(submodels)) {
    OPENVINO_ASSERT(m_submodels.size() <= std::numeric_limits<uint32_t>::max(),
                    "[HETERO] Too many submodels for the HSM blob");
}

void HsmWriterHandler::handle_section(runtime::hsm::IWriter& writer) const {
    const auto add = [&writer](const hsm::SectionId& id,
                               uint32_t index,
                               ov::util::MemoryView payload,
                               runtime::hsm::SectionAlignment alignment = {}) {
        OPENVINO_ASSERT(writer.add_section(id.device,
                                           runtime::hsm::SectionTagReserved{id.tag, hsm::encode_section_index(index)},
                                           payload,
                                           alignment),
                        "[HETERO] Cannot add HSM section ",
                        id.tag.id());
    };

    // Requirements come first so that an import can reject an incompatible blob before reading any payload.
    add(hsm::runtime_requirements, 0, ov::util::as_memory_view(m_runtime_requirements));
    add(hsm::metadata, 0, ov::util::as_memory_view(m_metadata));

    for (size_t i = 0; i < m_submodels.size(); ++i) {
        const auto index = static_cast<uint32_t>(i);
        const auto& submodel = m_submodels[i];
        if (submodel.export_blob) {
            // Unsized: the size is whatever the sub-device writes.
            OPENVINO_ASSERT(writer.add_section(hsm::submodel_blob.device,
                                               runtime::hsm::SectionTagReserved{hsm::submodel_blob.tag,
                                                                                hsm::encode_section_index(index)},
                                               make_blob_encoder(m_destination, submodel.export_blob),
                                               hsm_page_alignment),
                            "[HETERO] Cannot add HSM section ",
                            hsm::submodel_blob.tag.id());
        } else {
            // The weights are encoded first: the same pass produces the XML kept for the next section.
            const auto state = std::make_shared<HsmIrSerialization>(HsmIrSerialization{submodel.ir_model, {}});
            const auto add_encoded = [&](const hsm::SectionId& id,
                                         std::shared_ptr<runtime::hsm::ISectionEncoder> encoder,
                                         runtime::hsm::SectionAlignment alignment) {
                OPENVINO_ASSERT(
                    writer.add_section(id.device,
                                       runtime::hsm::SectionTagReserved{id.tag, hsm::encode_section_index(index)},
                                       std::move(encoder),
                                       alignment),
                    "[HETERO] Cannot add HSM section ",
                    id.tag.id());
            };
            add_encoded(hsm::submodel_ir_weights, make_ir_weights_encoder(m_destination, state), hsm_page_alignment);
            add_encoded(hsm::submodel_ir_xml, std::make_shared<HsmIrXmlEncoder>(state), {});
        }
    }
}

}  // namespace ov::hetero
