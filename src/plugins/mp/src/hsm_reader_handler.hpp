// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>

#include "hsm_common.hpp"
#include "openvino/runtime/hsm_reader.hpp"

namespace ov::mp {

/// Collects the sections of an MP blob, see hsm_common.hpp, without reading them.
class HsmReaderHandler final : public runtime::hsm::ISectionReaderHandler {
public:
    bool handle_section(const runtime::hsm::ManifestEntry& entry, const runtime::hsm::Section& section) override;

    /// Validates the sections found, without reading any of them: the metadata is present and the ranks are
    /// numbered 0..n-1, one section each.
    void check_structure() const;

    const runtime::hsm::Section& metadata() const {
        return *m_metadata;
    }

    size_t rank_count() const {
        return m_ranks.size();
    }

    const runtime::hsm::Section& rank(uint32_t index) const {
        return m_ranks.at(index);
    }

private:
    std::optional<runtime::hsm::Section> m_metadata;
    std::map<uint32_t, runtime::hsm::Section> m_ranks;
};

/// Throws unless the container has exactly one runtime requirements section that this runtime satisfies.
/// Call it before reading any other section.
void check_hsm_runtime_requirements(const runtime::hsm::Reader& reader);

/// Reads the metadata section, bounds-checking every field.
hsm::Metadata read_hsm_metadata(const runtime::hsm::Section& section);

}  // namespace ov::mp
