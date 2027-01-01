// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Minimal GGUF writer for synthetic decoder and non-decoder fixtures.
// Tensor data is F32, optionally initialized with supplied values.

#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ov_gguf_test {

// GGUF metadata value types (gguf.h GGUF_VALUE_TYPE_*).
enum : uint32_t {
    GGUF_TYPE_UINT16 = 2,
    GGUF_TYPE_UINT32 = 4,
    GGUF_TYPE_INT32 = 5,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_BOOL = 7,
    GGUF_TYPE_STRING = 8,
    GGUF_TYPE_ARRAY = 9,
};

// ggml tensor type F32 (ggml.h GGML_TYPE_F32).
constexpr uint32_t GGML_TYPE_F32 = 0;

class GgufWriter {
public:
    void set_alignment(uint64_t alignment) {
        m_alignment = alignment;
    }

    void kv_u16(const std::string& key, uint16_t v) {
        kv_key(key, GGUF_TYPE_UINT16);
        put(v);
    }
    void kv_i32(const std::string& key, int32_t v) {
        kv_key(key, GGUF_TYPE_INT32);
        put(v);
    }
    void kv_u32(const std::string& key, uint32_t v) {
        kv_key(key, GGUF_TYPE_UINT32);
        put(v);
    }
    void kv_f32(const std::string& key, float v) {
        kv_key(key, GGUF_TYPE_FLOAT32);
        put(v);
    }
    void kv_bool(const std::string& key, bool v) {
        kv_key(key, GGUF_TYPE_BOOL);
        m_kv.push_back(static_cast<char>(v ? 1 : 0));
    }
    void kv_str(const std::string& key, const std::string& v) {
        kv_key(key, GGUF_TYPE_STRING);
        put(static_cast<uint64_t>(v.size()));
        m_kv.insert(m_kv.end(), v.begin(), v.end());
    }
    void kv_u32_array(const std::string& key, const std::vector<uint32_t>& values) {
        kv_key(key, GGUF_TYPE_ARRAY);
        put(uint32_t(GGUF_TYPE_UINT32));
        put(uint64_t(values.size()));
        for (auto value : values)
            put(value);
    }
    void kv_u16_array(const std::string& key, const std::vector<uint16_t>& values) {
        kv_key(key, GGUF_TYPE_ARRAY);
        put(uint32_t(GGUF_TYPE_UINT16));
        put(uint64_t(values.size()));
        for (auto value : values)
            put(value);
    }
    void kv_str_array(const std::string& key, const std::vector<std::string>& values) {
        kv_key(key, GGUF_TYPE_ARRAY);
        put(uint32_t(GGUF_TYPE_STRING));
        put(uint64_t(values.size()));
        for (const auto& value : values)
            put_str(m_kv, value);
    }

    // Fill with a deterministic nonzero pattern. `norm_ramp` slopes norm weights per element so a
    // norm tensor is not indistinguishable from an identity.
    void filled_tensor(const std::string& name,
                       const std::vector<uint64_t>& dims,
                       bool norm = false,
                       float norm_ramp = 0.f) {
        size_t count = 1;
        for (auto d : dims)
            count *= d;
        std::vector<float> values(count);
        for (size_t i = 0; i < count; ++i)
            values[i] = norm ? 1.f + norm_ramp * float(i) : 0.1f * std::sin(float(i + 1));
        tensor(name, dims, values);
    }

    // dims uses GGUF order (fastest axis first). Empty values produce zero-filled data.
    void tensor(const std::string& name, const std::vector<uint64_t>& dims, const std::vector<float>& values = {}) {
        put_str(m_ti, name);
        put(m_ti, static_cast<uint32_t>(dims.size()));
        for (auto d : dims) {
            put(m_ti, d);
        }
        put(m_ti, GGML_TYPE_F32);
        put(m_ti, m_data_size);

        uint64_t n = 1;
        for (auto d : dims) {
            n *= d;
        }
        uint64_t bytes = n * sizeof(float);
        // Every tensor starts at an aligned offset within the data section.
        if (const uint64_t rem = bytes % m_alignment) {
            bytes += m_alignment - rem;
        }
        if (!values.empty() && values.size() != n)
            throw std::invalid_argument("tensor payload size mismatch");
        const auto offset = m_data.size();
        m_data.resize(offset + bytes, 0);
        if (!values.empty())
            std::memcpy(m_data.data() + offset, values.data(), n * sizeof(float));
        m_data_size += bytes;
        ++m_n_tensors;
    }

    void tensor_at_offset(const std::string& name,
                          const std::vector<uint64_t>& dims,
                          const std::vector<float>& values,
                          uint64_t data_offset) {
        put_str(m_ti, name);
        put(m_ti, static_cast<uint32_t>(dims.size()));
        for (auto d : dims) {
            put(m_ti, d);
        }
        put(m_ti, GGML_TYPE_F32);
        put(m_ti, data_offset);

        uint64_t n = 1;
        for (auto d : dims) {
            n *= d;
        }
        const uint64_t bytes = n * sizeof(float);
        if (!values.empty() && values.size() != n)
            throw std::invalid_argument("tensor payload size mismatch");
        const uint64_t end = data_offset + bytes;
        if (m_data.size() < end) {
            m_data.resize(end, 0);
        }
        if (!values.empty())
            std::memcpy(m_data.data() + data_offset, values.data(), bytes);
        if (m_data_size < end) {
            m_data_size = end;
        }
        ++m_n_tensors;
    }

    void raw_tensor(const std::string& name,
                    const std::vector<uint64_t>& dims,
                    uint32_t type,
                    const std::vector<uint8_t>& data) {
        put_str(m_ti, name);
        put(m_ti, static_cast<uint32_t>(dims.size()));
        for (auto d : dims) {
            put(m_ti, d);
        }
        put(m_ti, type);
        put(m_ti, m_data_size);
        m_data.insert(m_data.end(), data.begin(), data.end());
        if (const auto padding = data.size() % m_alignment) {
            m_data.resize(m_data.size() + m_alignment - padding, 0);
        }
        m_data_size = m_data.size();
        ++m_n_tensors;
    }

    bool write(const std::string& path) const {
        std::ofstream out(path, std::ios::binary);
        if (!out) {
            return false;
        }
        std::vector<char> head;
        put(head, static_cast<uint32_t>(0x46554747));  // "GGUF"
        put(head, static_cast<uint32_t>(3));           // version
        put(head, m_n_tensors);
        put(head, m_n_kv);
        out.write(head.data(), static_cast<std::streamsize>(head.size()));
        out.write(m_kv.data(), static_cast<std::streamsize>(m_kv.size()));
        out.write(m_ti.data(), static_cast<std::streamsize>(m_ti.size()));

        // Tensor data starts at the next aligned offset after the info section.
        uint64_t off = head.size() + m_kv.size() + m_ti.size();
        if (const uint64_t rem = off % m_alignment) {
            const std::vector<char> pad(m_alignment - rem, 0);
            out.write(pad.data(), static_cast<std::streamsize>(pad.size()));
        }
        out.write(m_data.data(), static_cast<std::streamsize>(m_data.size()));
        return static_cast<bool>(out);
    }

private:
    template <typename T>
    static void put(std::vector<char>& buf, const T& v) {
        const auto* p = reinterpret_cast<const char*>(&v);
        buf.insert(buf.end(), p, p + sizeof(T));
    }
    static void put_str(std::vector<char>& buf, const std::string& s) {
        put(buf, static_cast<uint64_t>(s.size()));
        buf.insert(buf.end(), s.begin(), s.end());
    }
    template <typename T>
    void put(const T& v) {
        put(m_kv, v);
    }
    void kv_key(const std::string& key, uint32_t type) {
        put_str(m_kv, key);
        put(m_kv, type);
        ++m_n_kv;
    }

    std::vector<char> m_kv;
    std::vector<char> m_ti;
    std::vector<char> m_data;
    uint64_t m_n_kv = 0;
    uint64_t m_n_tensors = 0;
    uint64_t m_data_size = 0;
    uint64_t m_alignment = 32;
};

}  // namespace ov_gguf_test
