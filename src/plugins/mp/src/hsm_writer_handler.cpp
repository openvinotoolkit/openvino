// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "hsm_writer_handler.hpp"

#include <memory>
#include <utility>

#include "hsm_common.hpp"
#include "openvino/core/except.hpp"
#include "openvino/runtime/hsm_section_io.hpp"
#include "openvino/util/memory.hpp"

namespace ov::mp {

namespace {
// Page-aligned start and slot size: a mapped blob can hand a rank its section as is.
constexpr runtime::hsm::SectionAlignment rank_section_alignment{ov::util::min_page_alignment};
}  // namespace

HsmWriterHandler::HsmWriterHandler(std::ostream& destination,
                                   std::string metadata,
                                   std::vector<ov::SoPtr<ov::ICompiledModel>> ranks)
    : m_destination(destination),
      m_runtime_requirements(hsm::build_runtime_requirements()),
      m_metadata(std::move(metadata)),
      m_ranks(std::move(ranks)) {}

void HsmWriterHandler::handle_section(runtime::hsm::IWriter& writer) const {
    // Requirements come first so that an import can reject an incompatible blob before reading any payload.
    OPENVINO_ASSERT(writer.add_section(hsm::runtime_requirements.device,
                                       hsm::runtime_requirements.tag,
                                       ov::util::as_memory_view(m_runtime_requirements)),
                    "[MP] Cannot add the runtime requirements section");
    OPENVINO_ASSERT(writer.add_section(hsm::metadata.device, hsm::metadata.tag, ov::util::as_memory_view(m_metadata)),
                    "[MP] Cannot add the metadata section");

    for (size_t rank = 0; rank < m_ranks.size(); ++rank) {
        const runtime::hsm::SectionTagReserved tag{hsm::rank_blob.tag,
                                                   hsm::encode_section_index(static_cast<uint32_t>(rank))};
        const auto export_rank = [compiled = m_ranks[rank]](std::ostream& stream) {
            compiled->export_model(stream);
        };
        // Unsized: the size is whatever the rank's device plugin writes.
        auto encoder = std::make_shared<runtime::hsm::OstreamSectionEncoder>(m_destination, export_rank);
        OPENVINO_ASSERT(writer.add_section(hsm::rank_blob.device, tag, std::move(encoder), rank_section_alignment),
                        "[MP] Cannot add the section of rank ",
                        rank);
    }
}

}  // namespace ov::mp
