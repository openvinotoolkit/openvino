// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "llm_rope_rows.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>

#include "logging.hpp"
#include "orc.hpp"
#include "partitioning/patterns/pre_compute.hpp"
#include "util_xarch.hpp"

namespace ov::npuw::rope {

size_t BlockDesc::row_width() const {
    OPENVINO_ASSERT(!inv_freq.empty() && inv_freq.size() <= std::numeric_limits<size_t>::max() / (duplicate ? 2 : 1),
                    "Malformed RoPE frequency count");
    return inv_freq.size() * (duplicate ? 2 : 1);
}

void BlockDesc::validate() const {
    row_width();
    OPENVINO_ASSERT(!cos_input.empty() && !sin_input.empty() && !position_ids_input.empty(),
                    "Malformed RoPE input names");
    OPENVINO_ASSERT(inv_freq_long.empty() || inv_freq_long.size() == inv_freq.size(),
                    "Malformed RoPE long frequency count");
}

bool BlockDesc::operator==(const BlockDesc& other) const {
    return cos_input == other.cos_input && sin_input == other.sin_input &&
           position_ids_input == other.position_ids_input && inv_freq == other.inv_freq &&
           inv_freq_long == other.inv_freq_long && duplicate == other.duplicate;
}

void BlockDesc::compute_rows(const int64_t* positions,
                             size_t n,
                             bool is_long,
                             ov::float16* cos,
                             ov::float16* sin) const {
    const auto& freq = is_long && !inv_freq_long.empty() ? inv_freq_long : inv_freq;
    util::XARCH::rope_cos_sin_f16_rows(positions,
                                       n,
                                       freq.data(),
                                       freq.size(),
                                       duplicate,
                                       reinterpret_cast<uint16_t*>(cos),
                                       reinterpret_cast<uint16_t*>(sin));
}

void BlockDesc::serialize(orc::Stream& stream) {
    stream & cos_input & sin_input & position_ids_input & inv_freq & inv_freq_long & duplicate;
    if (stream.input()) {
        validate();
    }
}

void HostRope::absorb(const std::vector<BlockDesc>& other) {
    if (other.empty()) {
        return;
    }
    if (blocks.empty()) {
        blocks = other;
    } else {
        NPUW_ASSERT(blocks == other);
    }
}

void HostRope::resolve_long() {
    has_long = false;
    for (auto& block : blocks) {
        // Keep distinct long factors also when the KV capacity is below the limit:
        // position_ids can start at any offset, so only the positions select the mode.
        if (!block.inv_freq_long.empty() && block.inv_freq_long != block.inv_freq) {
            has_long = true;
        } else {
            block.inv_freq_long.clear();
        }
    }
}

const BlockDesc& HostRope::long_block() const {
    const auto it = std::find_if(blocks.begin(), blocks.end(), [](const auto& block) {
        return !block.inv_freq_long.empty();
    });
    OPENVINO_ASSERT(has_long && it != blocks.end(), "Missing LongRoPE descriptor");
    return *it;
}

void HostRope::serialize(orc::Stream& stream) {
    stream & blocks & has_long;
    if (stream.input()) {
        size_t long_count = 0;
        std::vector<std::string> names;
        for (const auto& block : blocks) {
            block.validate();
            if (!block.inv_freq_long.empty()) {
                ++long_count;
            }
            for (const auto& name : {block.cos_input, block.sin_input}) {
                OPENVINO_ASSERT(std::find(names.begin(), names.end(), name) == names.end(),
                                "Duplicate RoPE input descriptor");
                names.push_back(name);
            }
        }
        OPENVINO_ASSERT(long_count == (has_long ? 1u : 0u), "Malformed RoPE long-mode metadata");
    }
}

namespace {
int64_t position_at(const ov::SoPtr<ov::ITensor>& tensor, size_t i) {
    if (tensor->get_element_type() == ov::element::i64) {
        return tensor->data<const int64_t>()[i];
    }
    OPENVINO_ASSERT(tensor->get_element_type() == ov::element::i32, "RoPE positions must be i64 or i32");
    return tensor->data<const int32_t>()[i];
}
}  // namespace

bool Feeder::long_mode(const ov::SoPtr<ov::ITensor>& positions, uint64_t context_limit) const {
    if (!m_host.has_long) {
        return false;
    }
    OPENVINO_ASSERT(positions, "Missing LongRoPE positions");
    for (size_t i = 0; i < positions->get_size(); ++i) {
        const auto p = position_at(positions, i);
        if (p >= 0 && static_cast<uint64_t>(p) >= context_limit) {
            return true;
        }
    }
    return false;
}

void Feeder::validate_ports(const PortsMap& ports) const {
    // A port can have alias names; it is valid when one of its names has a descriptor.
    auto has_descriptor = [&](const std::string& tensor_name) {
        return std::any_of(m_host.blocks.begin(), m_host.blocks.end(), [&](const auto& block) {
            return tensor_name == block.cos_input || tensor_name == block.sin_input;
        });
    };
    for (const auto& [name, port] : ports) {
        if (name.find(patterns::pre_compute::rope_input_prefix) != 0) {
            continue;
        }
        const auto& names = port.get_names();
        OPENVINO_ASSERT(std::any_of(names.begin(), names.end(), has_descriptor),
                        "RoPE input has no host descriptor: ",
                        name);
    }
}

void Feeder::fill(const TensorGetter& get, const PortsMap& ports, bool is_long, bool generate) {
    m_cache.resize(m_host.blocks.size());
    constexpr size_t block_rows = 16;
    for (size_t b = 0; b < m_host.blocks.size(); ++b) {
        const auto& desc = m_host.blocks[b];
        const auto c = ports.find(desc.cos_input);
        const auto s = ports.find(desc.sin_input);
        if (c == ports.end() && s == ports.end()) {
            continue;
        }
        OPENVINO_ASSERT(c != ports.end() && s != ports.end(), "Incomplete RoPE input pair");
        const auto p = ports.find(desc.position_ids_input);
        OPENVINO_ASSERT(p != ports.end(), "Missing RoPE position input: ", desc.position_ids_input);
        const auto positions = get(p->second);
        const auto cos = get(c->second);
        const auto sin = get(s->second);
        const auto& shape = cos->get_shape();
        const auto width = desc.row_width();
        OPENVINO_ASSERT(shape.size() == 3 && shape[0] == 1 && shape[1] > 0 && shape[2] == width &&
                            positions->get_size() == shape[1] && sin->get_shape() == shape &&
                            cos->get_element_type() == ov::element::f16 &&
                            sin->get_element_type() == ov::element::f16 && cos->is_continuous() &&
                            sin->is_continuous() && positions->is_continuous(),
                        "Unexpected RoPE input tensors; expected f16 [1,S,D] and S positions");
        auto* cos_data = cos->data<ov::float16>();
        auto* sin_data = sin->data<ov::float16>();
        const auto n = shape[1];
        if (!generate) {
            if (positions->get_element_type() == ov::element::i64) {
                desc.compute_rows(positions->data<const int64_t>(), n, is_long, cos_data, sin_data);
            } else {
                for (size_t i = 0; i < n; ++i) {
                    const auto pos = position_at(positions, i);
                    desc.compute_rows(&pos, 1, is_long, cos_data + i * width, sin_data + i * width);
                }
            }
            continue;
        }
        auto& cache = m_cache[b];
        const auto last = position_at(positions, n - 1);
        auto contains = [&](int64_t pos) {
            return cache.valid && pos >= cache.base &&
                   static_cast<uint64_t>(pos) - static_cast<uint64_t>(cache.base) < block_rows;
        };
        if (cache.is_long != is_long || !contains(last)) {
            const auto rem = last % static_cast<int64_t>(block_rows);
            cache.base = last - rem - (rem < 0 ? static_cast<int64_t>(block_rows) : 0);
            cache.is_long = is_long;
            cache.valid = false;
            OPENVINO_ASSERT(width <= std::numeric_limits<size_t>::max() / block_rows, "RoPE block size overflow");
            cache.cos.resize(block_rows * width);
            cache.sin.resize(block_rows * width);
            std::array<int64_t, block_rows> block_positions;
            for (size_t i = 0; i < block_rows; ++i) {
                block_positions[i] = cache.base + static_cast<int64_t>(i);
            }
            desc.compute_rows(block_positions.data(), block_rows, is_long, cache.cos.data(), cache.sin.data());
            cache.valid = true;
            ++m_refills;
        }
        for (size_t i = 0; i < n; ++i) {
            const auto pos = position_at(positions, i);
            if (contains(pos)) {
                const auto offset = (static_cast<uint64_t>(pos) - static_cast<uint64_t>(cache.base)) * width;
                std::memcpy(cos_data + i * width, cache.cos.data() + offset, width * sizeof(ov::float16));
                std::memcpy(sin_data + i * width, cache.sin.data() + offset, width * sizeof(ov::float16));
            } else {
                desc.compute_rows(&pos, 1, is_long, cos_data + i * width, sin_data + i * width);
            }
        }
    }
}

void Feeder::fill_prefill(const TensorGetter& get, const PortsMap& ports, bool is_long) {
    fill(get, ports, is_long, false);
}

void Feeder::fill_generate(const TensorGetter& get, const PortsMap& ports, bool is_long) {
    fill(get, ports, is_long, true);
}

void Feeder::fill_prefill(const std::shared_ptr<ov::IAsyncInferRequest>& request, const PortsMap& ports, bool is_long) {
    fill_prefill(
        [&](const auto& port) {
            return request->get_tensor(port);
        },
        ports,
        is_long);
}

void Feeder::fill_generate(const std::shared_ptr<ov::IAsyncInferRequest>& request,
                           const PortsMap& ports,
                           bool is_long) {
    fill_generate(
        [&](const auto& port) {
            return request->get_tensor(port);
        },
        ports,
        is_long);
}

}  // namespace ov::npuw::rope
