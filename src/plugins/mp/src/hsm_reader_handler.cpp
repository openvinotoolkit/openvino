// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "hsm_reader_handler.hpp"

#include <istream>
#include <string>
#include <utility>
#include <vector>

#include "openvino/core/except.hpp"
#include "openvino/runtime/hsm_section_io.hpp"

namespace ov::mp {

namespace {

std::string read_hsm_section_string(const runtime::hsm::Section& section) {
    std::string value(section.size(), '\0');
    OPENVINO_ASSERT(section.read(value.data()), "[MP] Cannot import compiled blob: failed to read a section");
    return value;
}

std::vector<hsm::Port> read_hsm_ports(std::istream& metadata) {
    const auto count = hsm::read_trivial<uint32_t>(metadata);
    OPENVINO_ASSERT(count <= hsm::max_ports,
                    "[MP] compiled blob declares ",
                    count,
                    " ports, which is not plausible; the cache entry is corrupted");
    std::vector<hsm::Port> ports;
    ports.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        ports.push_back(hsm::read_port(metadata));
    }
    return ports;
}

}  // namespace

bool HsmReaderHandler::handle_section(const runtime::hsm::ManifestEntry& entry, const runtime::hsm::Section& section) {
    const auto is = [&entry](const hsm::SectionId& id) {
        return entry.device == id.device && entry.tag.id() == id.tag.id();
    };
    if (!is(hsm::metadata) && !is(hsm::rank_blob)) {
        return false;
    }
    OPENVINO_ASSERT(entry.tag.is_pointer(), "[MP] Cannot import compiled blob: unexpected inline section");

    if (is(hsm::metadata)) {
        OPENVINO_ASSERT(!m_metadata, "[MP] Cannot import compiled blob: duplicated metadata section");
        m_metadata = section;
    } else {
        const auto rank = hsm::decode_section_index(entry.tag_reserved);
        OPENVINO_ASSERT(m_ranks.emplace(rank, section).second,
                        "[MP] Cannot import compiled blob: duplicated section of rank ",
                        rank);
    }
    return true;
}

void HsmReaderHandler::check_structure() const {
    OPENVINO_ASSERT(m_metadata, "[MP] Cannot import compiled blob: missing metadata section");
    uint32_t expected = 0;
    for (const auto& [rank, section] : m_ranks) {
        // std::map is ordered: the ranks must be exactly 0..n-1.
        OPENVINO_ASSERT(rank == expected++, "[MP] Cannot import compiled blob: missing section of rank ", expected - 1);
    }
}

void check_hsm_runtime_requirements(const runtime::hsm::Reader& reader) {
    const auto& id = hsm::runtime_requirements;
    const auto count = reader.count(id.device, id.tag.id());
    OPENVINO_ASSERT(count == 1,
                    "[MP] Cannot import compiled blob: expected one runtime requirements section, found ",
                    count);
    const auto section = reader.section(id.device, id.tag.id());
    OPENVINO_ASSERT(section->tag().is_pointer(), "[MP] Cannot import compiled blob: unexpected inline section");
    const auto requirements = read_hsm_section_string(*section);
    OPENVINO_ASSERT(hsm::is_runtime_requirements_compatible(requirements),
                    "[MP] Cannot import compiled blob: incompatible runtime requirements, blob: ",
                    requirements,
                    ", current: ",
                    hsm::build_runtime_requirements());
}

hsm::Metadata read_hsm_metadata(const runtime::hsm::Section& section) {
    runtime::hsm::SectionStreamBuf buffer{section};
    std::istream metadata{&buffer};

    hsm::Metadata fields;
    fields.world_size = hsm::read_trivial<uint32_t>(metadata);
    OPENVINO_ASSERT(fields.world_size >= 2 && fields.world_size <= hsm::max_world_size,
                    "[MP] compiled blob declares ",
                    fields.world_size,
                    " ranks, which is outside the supported range [2, ",
                    hsm::max_world_size,
                    "]");

    const auto parallelism = hsm::read_trivial<uint32_t>(metadata);
    OPENVINO_ASSERT(parallelism == static_cast<uint32_t>(Parallelism::TENSOR),
                    "[MP] compiled blob declares parallelism ",
                    parallelism,
                    "; this runtime reads TENSOR blobs only");
    fields.parallelism = Parallelism::TENSOR;

    const auto num_sharded_states = hsm::read_trivial<uint32_t>(metadata);
    OPENVINO_ASSERT(num_sharded_states <= hsm::max_sharded_states,
                    "[MP] compiled blob declares ",
                    num_sharded_states,
                    " sharded states, which is not plausible; the cache entry is corrupted");

    fields.state_replicas = hsm::read_trivial<uint32_t>(metadata);
    OPENVINO_ASSERT(fields.state_replicas >= 1 && fields.world_size % fields.state_replicas == 0,
                    "[MP] compiled blob declares ",
                    fields.state_replicas,
                    " ranks per state slice for ",
                    fields.world_size,
                    " ranks; the cache entry is corrupted");

    fields.device_names.resize(fields.world_size);
    for (auto& name : fields.device_names) {
        name = hsm::read_string(metadata);
    }

    fields.sharded_state_ids.resize(num_sharded_states);
    for (auto& id : fields.sharded_state_ids) {
        id = hsm::read_string(metadata, hsm::max_variable_id_length);
    }

    fields.inputs = read_hsm_ports(metadata);
    fields.outputs = read_hsm_ports(metadata);
    return fields;
}

}  // namespace ov::mp
