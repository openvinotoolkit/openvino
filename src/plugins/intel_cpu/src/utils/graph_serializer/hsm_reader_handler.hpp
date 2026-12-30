// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>

#include "openvino/runtime/aligned_buffer.hpp"
#include "openvino/runtime/hsm_reader.hpp"

namespace ov::intel_cpu {

class HsmReaderHandler final : public runtime::hsm::ISectionReaderHandler {
public:
    /// @p source_blob keeps the memory behind the weights alive. Pass it when the Reader was opened over a buffer, so
    /// the weights are mapped from it instead of copied. The model section is mapped without owning that buffer.
    explicit HsmReaderHandler(std::shared_ptr<ov::AlignedBuffer> source_blob = {});

    bool handle_section(const runtime::hsm::ManifestEntry& entry, const runtime::hsm::Section& section) override;

    /// Validates the manifest of @p reader. Throws if it is not acceptable. Call before read_sections().
    static void check_manifest(const runtime::hsm::Reader& reader);

    /// Decodes the sections of @p reader into the members below.
    void read_sections(const runtime::hsm::Reader& reader);

    std::optional<std::string> runtime_requirements;
    std::optional<uint64_t> model_id;                 //!< See hsm::model_id;
    std::shared_ptr<ov::AlignedBuffer> model_struct;  //!< See hsm::model_struct.
    std::shared_ptr<ov::AlignedBuffer> weights;       //!< See hsm::weights; null if it is absent or empty.

private:
    using Decoder = void (*)(HsmReaderHandler&, const runtime::hsm::Section&);
    static const std::map<uint32_t, Decoder> s_decoders;

    std::shared_ptr<ov::AlignedBuffer> m_source_blob;
};

}  // namespace ov::intel_cpu
