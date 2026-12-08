// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Wire contract of the MP HSM blob, shared by HsmReaderHandler and HsmWriterHandler. `hsm` is this plugin's own
// namespace; the runtime API is spelled runtime::hsm.
//
// The container itself (header, manifest, section tags, device ids, compatibility rules) is defined by
// src/inference/dev_api/openvino/runtime/hsm_format.hpp. This file only defines what MP stores in the sections.
//
// The blob is an internal cache artifact, not a portable model format: it embeds one device-plugin blob per rank and
// only loads back onto a matching device topology. Layout of the container, in file order:
//
//   [ HSM header ]
//   [ runtime_requirements ]  common section, checked first so an incompatible blob is rejected before any payload
//   [ metadata ]              the MP fields below
//   [ rank_blob ] per rank    page-aligned; the blob exported by the rank's device plugin, opaque to MP
//   [ manifest ]
//
// Rank sections carry the rank in ManifestEntry::tag_reserved; every rank of the metadata has exactly one.
//
// Metadata, in native byte order (all supported targets are little-endian):
//
//     uint32    world_size
//     uint32    parallelism         (ov::mp::Parallelism)
//     uint32    num_sharded_states
//     uint32    state_replicas      (consecutive ranks holding the same slice of the sharded states)
//     [world_size]         device name       : string
//     [num_sharded_states] variable id       : string
//     uint32 num_inputs,  [num_inputs]  port
//     uint32 num_outputs, [num_outputs] port
//
// A string is a uint32 length + bytes. A port is the model-level port the compiled model reports: node name, element
// type, partial shape, and uint32 num_names + [num_names] tensor name.
//
// Everything read back is untrusted input -- a cache file can be stale, truncated or corrupted -- so every length is
// bounds-checked before it is used to size an allocation.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <istream>
#include <ostream>
#include <sstream>
#include <string>
#include <type_traits>
#include <unordered_set>
#include <vector>

#include "openvino/core/except.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/node_output.hpp"
#include "openvino/core/partial_shape.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/core/version.hpp"
#include "openvino/runtime/hsm_format.hpp"
#include "openvino/runtime/mp/properties.hpp"

namespace ov::mp::hsm {

inline constexpr runtime::hsm::DeviceId device_id = runtime::hsm::mp_device_id;

struct SectionId {
    runtime::hsm::DeviceId device{};
    runtime::hsm::SectionTag tag{};
};

/// Core-owned: the string checked by is_runtime_requirements_compatible() on import.
inline constexpr SectionId runtime_requirements{runtime::hsm::any_device_id, runtime::hsm::runtime_requirements_tag};
/// The MP fields.
inline constexpr SectionId metadata{device_id, runtime::hsm::model_tag};

/// Device-local ids of the MP sections - wire values: never change or reuse one once shipped.
/// They are turned into section tags by runtime::hsm::SectionTag::make_device_tag(), see hsm_format.hpp.
enum class Tags : uint32_t {
    rank_blob = 0,  //!< See #rank_blob.
};

/// The blob exported by the device plugin of the rank given by the section index.
inline constexpr SectionId rank_blob{
    device_id,
    runtime::hsm::SectionTag::make_device_tag(static_cast<uint32_t>(Tags::rank_blob), false)};

inline std::array<uint8_t, 4> encode_section_index(uint32_t index) noexcept {
    std::array<uint8_t, 4> bytes{};
    std::memcpy(bytes.data(), &index, sizeof(index));
    return bytes;
}

inline uint32_t decode_section_index(const std::array<uint8_t, 4>& bytes) noexcept {
    uint32_t index = 0;
    std::memcpy(&index, bytes.data(), sizeof(index));
    return index;
}

/// Bump on any change of the sections or of the metadata.
inline constexpr uint32_t format_version = 1;

/// The runtime requirements of a blob, in the format of the device plugins' own: the OpenVINO release and the MP
/// format. The rank blobs carry the requirements of their devices.
inline std::string build_runtime_requirements() {
    std::ostringstream requirements;
    requirements << "meta=1.0;ov=" << OPENVINO_VERSION_MAJOR << "." << OPENVINO_VERSION_MINOR << "."
                 << OPENVINO_VERSION_PATCH << ";mp=" << format_version;
    return requirements.str();
}

/// The one policy of both the import and ov::compatibility_check: an exact match.
inline bool is_runtime_requirements_compatible(const std::string& requirements) {
    return requirements == build_runtime_requirements();
}

/// Device names are short identifiers such as "GPU.0"; anything longer means
/// the metadata is not what we think it is.
inline constexpr uint32_t max_device_name_length = 256;

/// Variable ids and tensor names come from the IR and are longer than device
/// names, but still bounded -- a multi-kilobyte id means the metadata is not what
/// we think it is.
inline constexpr uint32_t max_variable_id_length = 4096;

/// Bounds on the metadata counts. Not hardware limits, just the point past
/// which the section is certainly not MP metadata any more.
inline constexpr uint32_t max_world_size = 64;
inline constexpr uint32_t max_sharded_states = 1u << 16;
inline constexpr uint32_t max_ports = 1u << 16;
inline constexpr uint32_t max_port_names = 1u << 10;

template <class T>
void write_trivial(std::ostream& s, const T& v) {
    static_assert(std::is_trivially_copyable<T>::value, "only trivially copyable types can be written byte-for-byte");
    s.write(reinterpret_cast<const char*>(&v), sizeof(T));
}

template <class T>
T read_trivial(std::istream& s) {
    static_assert(std::is_trivially_copyable<T>::value, "only trivially copyable types can be read byte-for-byte");
    T v{};
    s.read(reinterpret_cast<char*>(&v), sizeof(T));
    OPENVINO_ASSERT(s.gcount() == static_cast<std::streamsize>(sizeof(T)), "[MP] truncated compiled blob");
    return v;
}

inline void write_string(std::ostream& s, const std::string& v, uint32_t max_length = max_device_name_length) {
    // read_string() refuses a longer one, so the blob would never load.
    OPENVINO_ASSERT(v.size() <= max_length,
                    "[MP] cannot export '",
                    v.substr(0, 64),
                    "...' (",
                    v.size(),
                    " bytes): an MP compiled blob holds strings of at most ",
                    max_length,
                    " bytes");
    write_trivial<uint32_t>(s, static_cast<uint32_t>(v.size()));
    s.write(v.data(), static_cast<std::streamsize>(v.size()));
}

/// A count the reader bounds by `max`, refused here for the same reason as a long string.
inline void write_count(std::ostream& s, std::size_t count, uint32_t max, const char* what) {
    OPENVINO_ASSERT(count <= max, "[MP] cannot export ", count, " ", what, ": an MP compiled blob holds at most ", max);
    write_trivial<uint32_t>(s, static_cast<uint32_t>(count));
}

inline std::string read_string(std::istream& s, uint32_t max_length = max_device_name_length) {
    const auto length = read_trivial<uint32_t>(s);
    OPENVINO_ASSERT(length <= max_length,
                    "[MP] compiled blob declares a string of ",
                    length,
                    " bytes, which is not plausible; the cache entry is corrupted");
    std::string v(length, '\0');
    s.read(v.data(), static_cast<std::streamsize>(length));
    OPENVINO_ASSERT(s.gcount() == static_cast<std::streamsize>(length), "[MP] truncated compiled blob");
    return v;
}

/// A model-level port as read back from a blob.
struct Port {
    std::string node_name;
    ov::element::Type type;
    ov::PartialShape shape;
    std::unordered_set<std::string> names;
};

/// The metadata section as read back.
struct Metadata {
    uint32_t world_size = 0;
    Parallelism parallelism = Parallelism::TENSOR;
    uint32_t state_replicas = 1;
    std::vector<std::string> device_names;
    std::vector<std::string> sharded_state_ids;
    std::vector<Port> inputs;
    std::vector<Port> outputs;
};

inline void write_port(std::ostream& s, const ov::Output<const ov::Node>& port) {
    write_string(s, port.get_node()->get_friendly_name(), max_variable_id_length);
    write_string(s, port.get_element_type().to_string());
    write_string(s, port.get_partial_shape().to_string(), max_variable_id_length);
    const auto& names = port.get_names();
    write_count(s, names.size(), max_port_names, "names of one port");
    for (const auto& name : names) {
        write_string(s, name, max_variable_id_length);
    }
}

inline Port read_port(std::istream& s) {
    Port port;
    port.node_name = read_string(s, max_variable_id_length);
    port.type = ov::element::Type(read_string(s));
    port.shape = ov::PartialShape(read_string(s, max_variable_id_length));
    const auto num_names = read_trivial<uint32_t>(s);
    OPENVINO_ASSERT(num_names <= max_port_names,
                    "[MP] compiled blob declares a port with ",
                    num_names,
                    " names, which is not plausible; the cache entry is corrupted");
    // Inserted as an lvalue: an rvalue std::string into an unordered_set trips a GCC LTO false positive.
    std::string name;
    for (uint32_t i = 0; i < num_names; ++i) {
        name = read_string(s, max_variable_id_length);
        port.names.insert(name);
    }
    return port;
}

}  // namespace ov::mp::hsm
