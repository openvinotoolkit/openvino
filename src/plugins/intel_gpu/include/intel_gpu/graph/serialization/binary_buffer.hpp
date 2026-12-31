// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <limits>
#include <optional>
#include <sstream>
#include <functional>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>
#include "buffer.hpp"
#include "helpers.hpp"
#include "bind.hpp"
#include "intel_gpu/runtime/extension_context.hpp"

namespace ov::intel_gpu {
struct ExecutionConfig;
}  // namespace ov::intel_gpu

namespace ov {
class Model;
}

namespace cldnn {

struct memory;

class BinaryOutputBuffer : public OutputBuffer<BinaryOutputBuffer> {
public:
    BinaryOutputBuffer(std::ostream& stream, bool encrypted = false)
        : OutputBuffer<BinaryOutputBuffer>(this),
          stream(stream),
          _impl_params(nullptr),
          _strm(nullptr),
          _is_encrypted(encrypted),
          _offset(0) {}

    virtual ~BinaryOutputBuffer() = default;

    virtual void write(const void* data, std::streamsize size) {
        const auto written_size = stream.rdbuf()->sputn(reinterpret_cast<const char*>(data), size);
        OPENVINO_ASSERT(written_size == size, "[GPU] Failed to write " + std::to_string(size) + " bytes to stream! Wrote " + std::to_string(written_size));
        _offset += written_size;
    }

    virtual void flush() {}

    void setKernelImplParams(void* impl_params) {
        _impl_params = impl_params;
    }
    void* getKernelImplParams() const {
        return _impl_params;
    }
    void set_stream(void* strm) {
        _strm = strm;
    }
    void* get_stream() const {
        return _strm;
    }
    bool is_encrypted() const {
        return _is_encrypted;
    }
    size_t get_offset() const {
        return _offset;
    }

private:
    std::ostream& stream;
    void* _impl_params;
    void* _strm;
    bool _is_encrypted;
    size_t _offset;
};

class BinaryInputBuffer : public InputBuffer<BinaryInputBuffer> {
public:
    BinaryInputBuffer(std::istream& stream,
                      engine& engine,
                      bool encrypted = false,
                      ov::intel_gpu::ExtensionContext ext_ctx = {},
                      std::shared_ptr<const ov::intel_gpu::ExecutionConfig> program_config = {})
        : InputBuffer<BinaryInputBuffer>(this, engine),
          _stream(stream),
          _impl_params(nullptr),
          _tensor_base_ptr(nullptr),
          _is_encrypted(encrypted),
          _offset(0),
          _ext_ctx(std::move(ext_ctx)),
          _program_config(std::move(program_config)) {}
    BinaryInputBuffer(std::istream& stream,
                      engine& engine,
                      const size_t* _tensor_bp,
                      bool encrypted = false,
                      ov::intel_gpu::ExtensionContext ext_ctx = {},
                      std::shared_ptr<const ov::intel_gpu::ExecutionConfig> program_config = {})
        : InputBuffer<BinaryInputBuffer>(this, engine),
          _stream(stream),
          _impl_params(nullptr),
          _tensor_base_ptr(_tensor_bp),
          _is_encrypted(encrypted),
          _offset(0),
          _ext_ctx(std::move(ext_ctx)),
          _program_config(std::move(program_config)) {}

    virtual ~BinaryInputBuffer() = default;

    virtual void read(void* const data, std::streamsize size) {
        const auto read_size = _stream.rdbuf()->sgetn(reinterpret_cast<char*>(data), size);
        OPENVINO_ASSERT(read_size == size, "[GPU] Failed to read " + std::to_string(size) + " bytes from stream! Read " + std::to_string(read_size));
        _offset += read_size;
    }

    /// Access the underlying streambuf. Callers that know their backing buffer
    /// implements an optimization hook (e.g. ov::util::ParallelReadStreamBuf's
    /// prefetch()) can dynamic_cast the result to trigger it without changing
    /// this generic reader API. Safe to call at any point during deserialize.
    std::streambuf* get_streambuf() const {
        return _stream.rdbuf();
    }
    bool is_valid_tensor() const {
        return _tensor_base_ptr != nullptr;
    }
    bool is_tensor_aligned(const size_t alignment) const {
        return is_valid_tensor() && reinterpret_cast<std::uintptr_t>(_tensor_base_ptr) % alignment == 0;
    }
    const size_t* get_tensor() const {
        return _tensor_base_ptr;
    }

    size_t get_stream_size() const {
        std::streampos current_pos = _stream.tellg();
        _stream.seekg(0, std::ios::end);
        std::streampos end_pos = _stream.tellg();
        _stream.seekg(0, std::ios::beg);
        std::streampos start_pos = _stream.tellg();
        _stream.seekg(current_pos);
        return static_cast<size_t>(end_pos) - static_cast<size_t>(start_pos);
    }

    size_t get_offset() const {
        return _offset;
    }
    void check_size(size_t count, size_t element_size = 1) const {
        if (_read_limit) {
            OPENVINO_ASSERT(element_size > 0 && _offset <= *_read_limit && count <= (*_read_limit - _offset) / element_size &&
                                count <= static_cast<size_t>(std::numeric_limits<std::streamsize>::max()) / element_size,
                            "[GPU] Serialized size exceeds the HSM model section");
        }
    }

    virtual void seek_current_ptr(std::streamsize size) {
        // Get current stream position
        std::streampos current_pos = _stream.tellg();
        // Advance stream position
        _stream.seekg(current_pos + static_cast<std::streampos>(size));
        _offset += size;
    }

    void setKernelImplParams(void* impl_params) {
        _impl_params = impl_params;
    }
    void* getKernelImplParams() const {
        return _impl_params;
    }
    /// Runtime extensions of the program being imported. Programs nested into it (If / Loop bodies) are created with
    /// the same context, otherwise they would not see the extensions.
    const ov::intel_gpu::ExtensionContext& get_extension_context() const {
        return _ext_ctx;
    }
    /// Configuration of the program being imported, fixed at construction. Programs nested into it (If / Loop bodies) are
    /// created with it, so that they are built under the same configuration as the outer program.
    const std::shared_ptr<const ov::intel_gpu::ExecutionConfig>& get_program_config() const {
        return _program_config;
    }
    bool is_encrypted() const {
        return _is_encrypted;
    }

    // Share the importing Core's IR reader with nested program deserialization.
    void set_model_reader(std::function<std::shared_ptr<ov::Model>(const std::string&)> reader) {
        _model_reader = std::move(reader);
    }

    std::shared_ptr<ov::Model> read_model(const std::string& xml) const {
        OPENVINO_ASSERT(_model_reader, "[GPU] Shape inference model reader is not set");
        return _model_reader(xml);
    }

protected:
    void set_read_limit(size_t limit) {
        _read_limit = limit;
    }

private:
    std::istream& _stream;
    std::optional<size_t> _read_limit;
    void* _impl_params;
    const size_t* _tensor_base_ptr;
    bool _is_encrypted;
    size_t _offset;
    const ov::intel_gpu::ExtensionContext _ext_ctx;
    const std::shared_ptr<const ov::intel_gpu::ExecutionConfig> _program_config;
    std::function<std::shared_ptr<ov::Model>(const std::string&)> _model_reader;
};

class EncryptedBinaryOutputBuffer : public BinaryOutputBuffer {
public:
    EncryptedBinaryOutputBuffer(std::ostream& stream, std::function<std::string(const std::string&)> encrypt)
        : BinaryOutputBuffer(stream, true),
          encrypt(encrypt) {
        OPENVINO_ASSERT(encrypt);
    }

    ~EncryptedBinaryOutputBuffer() override = default;

    void write(void const* data, std::streamsize size) override {
        plaintext_str.append(reinterpret_cast<const char*>(data), size);
    }

    void flush() override {
        auto encrypted_str = encrypt(plaintext_str);
        size_t bytes = encrypted_str.size();
        BinaryOutputBuffer::write(make_data(&bytes, sizeof(bytes)).data, sizeof(bytes));
        BinaryOutputBuffer::write(make_data(encrypted_str.c_str(), encrypted_str.size()).data, encrypted_str.size());
    }

private:
    std::string
        plaintext_str;  // Not using stringstream here because passing to encrypt() would produce an additional copy.
    std::function<std::string(const std::string&)> encrypt;
};

class EncryptedBinaryInputBuffer : public BinaryInputBuffer {
public:
    EncryptedBinaryInputBuffer(std::istream& stream,
                               engine& engine,
                               std::function<std::string(const std::string&)> decrypt,
                               ov::intel_gpu::ExtensionContext ext_ctx = {},
                               std::shared_ptr<const ov::intel_gpu::ExecutionConfig> program_config = {})
        : BinaryInputBuffer(stream, engine, true, std::move(ext_ctx), std::move(program_config)),
          decrypt(decrypt) {
        OPENVINO_ASSERT(decrypt);

        size_t bytes;
        BinaryInputBuffer::read(make_data(&bytes, sizeof(bytes)).data, sizeof(bytes));

        // Not reading directly to plaintext_stream because decrypt(plaintext_stream.str()) would create an additional
        // copy.
        std::string str(bytes, 0);
        BinaryInputBuffer::read(make_data(const_cast<void*>(reinterpret_cast<const void*>(str.c_str())), str.size()).data, str.size());
        plaintext_stream.str(decrypt(str));
    }

    ~EncryptedBinaryInputBuffer() override = default;

    void read(void* const data, std::streamsize size) override {
        const auto read_size = plaintext_stream.rdbuf()->sgetn(reinterpret_cast<char*>(data), size);
        OPENVINO_ASSERT(read_size == size, "[GPU] Failed to read " + std::to_string(size) + " bytes from stream! Read " + std::to_string(read_size));
    }

private:
    std::stringstream plaintext_stream;
    std::function<std::string(const std::string&)> decrypt;
};

template <typename T>
class Serializer<BinaryOutputBuffer, T, typename std::enable_if<std::is_arithmetic<T>::value>::type> {
public:
    static void save(BinaryOutputBuffer& buffer, const T& object) {
        buffer.write(std::addressof(object), sizeof(object));
    }
};

template <typename T>
class Serializer<BinaryInputBuffer, T, typename std::enable_if<std::is_arithmetic<T>::value>::type> {
public:
    static void load(BinaryInputBuffer& buffer, T& object) {
        buffer.read(std::addressof(object), sizeof(object));
    }
};

template <typename T>
class Serializer<BinaryOutputBuffer, Data<T>> {
public:
    static void save(BinaryOutputBuffer& buffer, const Data<T>& bin_data) {
        buffer.write(bin_data.data, static_cast<std::streamsize>(bin_data.number_of_bytes));
    }
};

template <typename T>
class Serializer<BinaryInputBuffer, Data<T>> {
public:
    static void load(BinaryInputBuffer& buffer, Data<T>& bin_data) {
        buffer.read(bin_data.data, static_cast<std::streamsize>(bin_data.number_of_bytes));
    }
};

}  // namespace cldnn

#define ASSIGN_TYPE_NAME(cls_name) \
            namespace cldnn {                            \
            }

#define BIND_BINARY_BUFFER_WITH_TYPE(cls_name) \
            namespace cldnn {                            \
            BIND_TO_BUFFER(BinaryOutputBuffer, cls_name) \
            BIND_TO_BUFFER(BinaryInputBuffer, cls_name)  \
            }
