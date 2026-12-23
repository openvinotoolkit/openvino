// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "llm_rope_filler.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>

#include "orc.hpp"
#include "util_xarch.hpp"

namespace ov::npuw::rope {

size_t CosSinSpec::row_width() const {
    OPENVINO_ASSERT(!inv_freq.empty() && inv_freq.size() <= std::numeric_limits<size_t>::max() / (rotate_half ? 2 : 1),
                    "Malformed RoPE frequency count");
    return inv_freq.size() * (rotate_half ? 2 : 1);
}

void CosSinSpec::validate() const {
    row_width();
    OPENVINO_ASSERT(!cos_input.empty() && !sin_input.empty() && !position_ids_input.empty(),
                    "Malformed RoPE input names");
    OPENVINO_ASSERT(inv_freq_long.empty() || inv_freq_long.size() == inv_freq.size(),
                    "Malformed RoPE long frequency count");
}

bool CosSinSpec::operator==(const CosSinSpec& other) const {
    return cos_input == other.cos_input && sin_input == other.sin_input &&
           position_ids_input == other.position_ids_input && inv_freq == other.inv_freq &&
           inv_freq_long == other.inv_freq_long && rotate_half == other.rotate_half;
}

void CosSinSpec::compute_rows(const int64_t* positions,
                              size_t n,
                              RopeMode mode,
                              ov::float16* cos,
                              ov::float16* sin) const {
    const auto& freq = mode == RopeMode::Long && !inv_freq_long.empty() ? inv_freq_long : inv_freq;
    util::XARCH::rope_cos_sin_f16_rows(positions,
                                       n,
                                       freq.data(),
                                       freq.size(),
                                       rotate_half,
                                       reinterpret_cast<uint16_t*>(cos),
                                       reinterpret_cast<uint16_t*>(sin));
}

void CosSinSpec::serialize(orc::Stream& stream) {
    stream & cos_input & sin_input & position_ids_input & inv_freq & inv_freq_long & rotate_half;
    if (stream.input()) {
        validate();
    }
}

size_t ModelRope::find_or_add(CosSinSpec spec) {
    for (size_t i = 0; i < m_specs.size(); ++i) {
        const auto& other = m_specs[i];
        if (spec.position_ids_input == other.position_ids_input && spec.inv_freq == other.inv_freq &&
            spec.inv_freq_long == other.inv_freq_long && spec.rotate_half == other.rotate_half) {
            return i;
        }
    }
    const auto idx = m_specs.size();
    spec.cos_input = "npuw_rope_cos_" + std::to_string(idx);
    spec.sin_input = "npuw_rope_sin_" + std::to_string(idx);
    spec.validate();
    if (!spec.inv_freq_long.empty()) {
        OPENVINO_ASSERT(!has_longrope(), "ModelRope: more than one distinct LongRoPE spec");
        m_longrope_idx = idx;
    }
    m_specs.push_back(std::move(spec));
    return idx;
}

const CosSinSpec& ModelRope::longrope() const {
    OPENVINO_ASSERT(has_longrope(), "ModelRope: missing LongRoPE spec");
    return m_specs.at(*m_longrope_idx);
}

void ModelRope::serialize(orc::Stream& stream) {
    stream & m_specs;
    if (stream.input()) {
        m_longrope_idx.reset();
        std::vector<std::string> names;
        for (size_t i = 0; i < m_specs.size(); ++i) {
            const auto& spec = m_specs[i];
            spec.validate();
            if (!spec.inv_freq_long.empty()) {
                OPENVINO_ASSERT(!has_longrope(), "ModelRope: more than one LongRoPE spec in serialized data");
                m_longrope_idx = i;
            }
            for (const auto& name : {spec.cos_input, spec.sin_input}) {
                OPENVINO_ASSERT(std::find(names.begin(), names.end(), name) == names.end(),
                                "ModelRope: duplicate generated input name: ",
                                name);
                names.push_back(name);
            }
        }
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

RopeMode ModelRope::mode(int64_t max_position, uint64_t context_limit) const {
    return has_longrope() && max_position >= 0 && static_cast<uint64_t>(max_position) >= context_limit
               ? RopeMode::Long
               : RopeMode::Short;
}

RopeMode ModelRope::mode(const ov::SoPtr<ov::ITensor>& positions, uint64_t context_limit) const {
    if (!has_longrope()) {
        return RopeMode::Short;
    }
    OPENVINO_ASSERT(positions, "Missing LongRoPE positions");
    int64_t max_position = -1;
    for (size_t i = 0; i < positions->get_size(); ++i) {
        max_position = std::max(max_position, position_at(positions, i));
    }
    return mode(max_position, context_limit);
}

void RowFiller::validate_ports(const PortsMap& ports) const {
    for (const auto& spec : m_rope.specs()) {
        const auto c = ports.find(spec.cos_input);
        const auto s = ports.find(spec.sin_input);
        if (c == ports.end() && s == ports.end()) {
            continue;
        }
        OPENVINO_ASSERT(c != ports.end() && s != ports.end(), "Incomplete RoPE input pair: ", spec.cos_input);
        OPENVINO_ASSERT(ports.count(spec.position_ids_input), "Missing RoPE position input: ", spec.position_ids_input);
        const auto& shape = c->second.get_partial_shape();
        OPENVINO_ASSERT(shape.is_static() && shape.rank() == 3 && shape[0] == 1 && shape[1].get_length() > 0 &&
                            static_cast<size_t>(shape[2].get_length()) == spec.row_width() &&
                            s->second.get_partial_shape() == shape &&
                            c->second.get_element_type() == ov::element::f16 &&
                            s->second.get_element_type() == ov::element::f16,
                        "Unexpected RoPE ports; expected equal f16 [1,S,row_width] shapes: ",
                        spec.cos_input);
    }
}

void RowFiller::fill_rows(const TensorGetter& get, const PortsMap& ports, RopeMode mode, bool cached) {
    m_cache.resize(m_rope.specs().size());
    constexpr size_t window_rows = 16;
    for (size_t b = 0; b < m_rope.specs().size(); ++b) {
        const auto& spec = m_rope.specs()[b];
        const auto c = ports.find(spec.cos_input);
        const auto s = ports.find(spec.sin_input);
        if (c == ports.end() && s == ports.end()) {
            continue;
        }
        OPENVINO_ASSERT(c != ports.end() && s != ports.end(), "Incomplete RoPE input pair");
        const auto p = ports.find(spec.position_ids_input);
        OPENVINO_ASSERT(p != ports.end(), "Missing RoPE position input: ", spec.position_ids_input);
        const auto positions = get(p->second);
        const auto cos = get(c->second);
        const auto sin = get(s->second);
        const auto& shape = cos->get_shape();
        const auto width = spec.row_width();
        OPENVINO_ASSERT(shape.size() == 3 && shape[0] == 1 && shape[1] > 0 && shape[2] == width &&
                            positions->get_size() == shape[1] && sin->get_shape() == shape &&
                            cos->get_element_type() == ov::element::f16 &&
                            sin->get_element_type() == ov::element::f16 && cos->is_continuous() &&
                            sin->is_continuous() && positions->is_continuous(),
                        "Unexpected RoPE input tensors; expected f16 [1,S,D] and S positions");
        auto* cos_data = cos->data<ov::float16>();
        auto* sin_data = sin->data<ov::float16>();
        const auto n = shape[1];
        if (!cached) {
            // The padding of a prefill repeats one position. Compute each run of different
            // positions once and copy the previous row for a repeated position.
            const auto row_bytes = width * sizeof(ov::float16);
            for (size_t i = 0; i < n;) {
                if (i > 0 && position_at(positions, i) == position_at(positions, i - 1)) {
                    std::memcpy(cos_data + i * width, cos_data + (i - 1) * width, row_bytes);
                    std::memcpy(sin_data + i * width, sin_data + (i - 1) * width, row_bytes);
                    ++i;
                    continue;
                }
                size_t end = i + 1;
                while (end < n && position_at(positions, end) != position_at(positions, end - 1)) {
                    ++end;
                }
                if (positions->get_element_type() == ov::element::i64) {
                    spec.compute_rows(positions->data<const int64_t>() + i,
                                      end - i,
                                      mode,
                                      cos_data + i * width,
                                      sin_data + i * width);
                } else {
                    for (size_t j = i; j < end; ++j) {
                        const auto pos = position_at(positions, j);
                        spec.compute_rows(&pos, 1, mode, cos_data + j * width, sin_data + j * width);
                    }
                }
                i = end;
            }
            continue;
        }
        auto& cache = m_cache[b];
        const auto last = position_at(positions, n - 1);
        auto contains = [&](int64_t pos) {
            return cache.valid && pos >= cache.base &&
                   static_cast<uint64_t>(pos) - static_cast<uint64_t>(cache.base) < window_rows;
        };
        if (cache.mode != mode || !contains(last)) {
            const auto rem = last % static_cast<int64_t>(window_rows);
            cache.base = last - rem - (rem < 0 ? static_cast<int64_t>(window_rows) : 0);
            cache.mode = mode;
            cache.valid = false;
            OPENVINO_ASSERT(width <= std::numeric_limits<size_t>::max() / window_rows, "RoPE window size overflow");
            cache.cos.resize(window_rows * width);
            cache.sin.resize(window_rows * width);
            std::array<int64_t, window_rows> window_positions;
            for (size_t i = 0; i < window_rows; ++i) {
                window_positions[i] = cache.base + static_cast<int64_t>(i);
            }
            spec.compute_rows(window_positions.data(), window_rows, mode, cache.cos.data(), cache.sin.data());
            cache.valid = true;
        }
        for (size_t i = 0; i < n; ++i) {
            const auto pos = position_at(positions, i);
            if (contains(pos)) {
                const auto offset = (static_cast<uint64_t>(pos) - static_cast<uint64_t>(cache.base)) * width;
                std::memcpy(cos_data + i * width, cache.cos.data() + offset, width * sizeof(ov::float16));
                std::memcpy(sin_data + i * width, cache.sin.data() + offset, width * sizeof(ov::float16));
            } else {
                spec.compute_rows(&pos, 1, mode, cos_data + i * width, sin_data + i * width);
            }
        }
    }
}

void RowFiller::fill(const TensorGetter& get, const PortsMap& ports, RopeMode mode) {
    fill_rows(get, ports, mode, false);
}

void RowFiller::fill_cached(const TensorGetter& get, const PortsMap& ports, RopeMode mode) {
    fill_rows(get, ports, mode, true);
}

void RowFiller::fill(const std::shared_ptr<ov::IAsyncInferRequest>& request, const PortsMap& ports, RopeMode mode) {
    fill(
        [&](const auto& port) {
            return request->get_tensor(port);
        },
        ports,
        mode);
}

void RowFiller::fill_cached(const std::shared_ptr<ov::IAsyncInferRequest>& request,
                            const PortsMap& ports,
                            RopeMode mode) {
    fill_cached(
        [&](const auto& port) {
            return request->get_tensor(port);
        },
        ports,
        mode);
}

}  // namespace ov::npuw::rope
