// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <onnx/onnx_pb.h>

#include <algorithm>
#include <filesystem>
#include <utility>
#include <vector>

#include "exceptions.hpp"
#include "onnx_common/utils.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/core/type/element_iterator.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/frontend/exception.hpp"
#include "openvino/runtime/aligned_buffer.hpp"
#include "place.hpp"
#include "utils/common.hpp"
#include "utils/tensor_external_data.hpp"

using namespace ov::frontend::onnx::common;

namespace ov::frontend::onnx {

using ::ONNX_NAMESPACE::TensorProto;
using ::ONNX_NAMESPACE::TensorProto_DataLocation;
using ::ONNX_NAMESPACE::TensorProto_DataType;
using ::ONNX_NAMESPACE::TensorProto_DataType_Name;

#define ONNX_UNSUPPORTED_DATA_TYPE(data_type, expected) \
    OPENVINO_THROW("Unsupported data type ", TensorProto_DataType_Name(data_type), " expected: ", expected)

namespace detail {
namespace {
template <typename T, typename Container>
inline std::vector<T> __get_data(const Container& container) {
#if defined(_MSC_VER)
#    pragma warning(push)
#    pragma warning(disable : 4267)
#    pragma warning(disable : 4244)
#endif
    return std::vector<T>(std::begin(container), std::end(container));
#if defined(_MSC_VER)
#    pragma warning(pop)
#endif
}

template <typename T, typename SRC>
inline std::vector<T> __get_data(const void* data, const size_t data_size) {
#if defined(_MSC_VER)
#    pragma warning(push)
#    pragma warning(disable : 4267)
#    pragma warning(disable : 4244)
#endif
    return std::vector<T>(static_cast<const SRC*>(data), static_cast<const SRC*>(data) + data_size);
#if defined(_MSC_VER)
#    pragma warning(pop)
#endif
}
}  // namespace
}  // namespace detail

using MappedMemoryHandles = std::shared_ptr<std::map<std::filesystem::path, std::shared_ptr<ov::MappedMemory>>>;
using LocalStreamHandles = std::shared_ptr<std::map<std::filesystem::path, std::shared_ptr<std::ifstream>>>;

class TensorONNXPlace : public ov::frontend::onnx::TensorPlace {
public:
    TensorONNXPlace(const ov::frontend::InputModel& input_model,
                    const ov::PartialShape& pshape,
                    ov::element::Type type,
                    const std::vector<std::string>& names,
                    const void* data,
                    const size_t data_size,
                    const ov::Any& data_any,
                    std::shared_ptr<std::string> data_location,
                    const bool is_raw,
                    const bool reuse_const_data = false)
        : ov::frontend::onnx::TensorPlace(input_model, pshape, type, names),
          m_input_model(input_model),
          m_data(data),
          m_data_any(data_any),
          m_data_size(data_size),
          m_data_location(data_location),
          m_is_raw(is_raw),
          m_reuse_const_data(reuse_const_data) {};

    void translate(ov::Output<ov::Node>& output);

    bool is_input() const override {
        return m_input_idx >= 0;
    }
    size_t get_input_index() const {
        FRONT_END_GENERAL_CHECK(is_input(), "This is not input TensorPlace. Can not deliver input index");
        return static_cast<size_t>(m_input_idx);
    }
    bool is_output() const override {
        return m_output_idx >= 0;
    }
    size_t get_output_index() const {
        FRONT_END_GENERAL_CHECK(is_output(), "This is not output TensorPlace. Can not deliver output index");
        return static_cast<size_t>(m_output_idx);
    }
    void set_input_index(const int64_t& idx) {
        m_input_idx = idx;
    }
    void set_output_index(const int64_t& idx) {
        m_output_idx = idx;
    }

    const void* get_data() const {
        return m_data;
    }

    size_t get_data_size() const {
        return m_data_size;
    }

    const ov::Any get_data_any() const {
        return m_data_any;
    }

    std::shared_ptr<std::string> get_data_location() const {
        return m_data_location;
    }

    bool is_raw() const {
        return m_is_raw;
    }

    bool is_const_data_reusable() const {
        return m_reuse_const_data;
    }

    detail::MappedMemoryHandles get_mmap_cache();
    detail::LocalStreamHandles get_stream_cache();
    std::filesystem::path get_model_dir() const;

protected:
    int64_t m_input_idx = -1, m_output_idx = -1;
    const ov::frontend::InputModel& m_input_model;
    const void* m_data;
    ov::Any m_data_any;
    size_t m_data_size;
    std::shared_ptr<std::string> m_data_location;
    bool m_is_raw;
    bool m_reuse_const_data;
};

class Tensor {
public:
    Tensor() = delete;
    Tensor(const std::shared_ptr<TensorONNXPlace>& tensor_place);

    Tensor(const Tensor&) = default;
    Tensor(Tensor&&) = default;

    Tensor& operator=(const Tensor&) = delete;
    Tensor& operator=(Tensor&&) = delete;

    const ov::Shape& get_shape() const {
        return m_shape;
    }
    template <typename T>
    std::vector<T> get_data() const {
        OPENVINO_THROW("Unsupported data type ", get_ov_type(), " expected: [nothing expected]");
    }

    const std::string get_name() const {
        const auto& names = m_tensor_place->get_names();
        if (names.size() <= 0)
            FRONT_END_THROW("Tensor has no specified name");
        return names[0];
    }

    const ov::element::Type& get_ov_type() const {
        return m_tensor_place->get_element_type();
    }

    std::shared_ptr<ov::op::v0::Constant> get_ov_constant() const;

private:
    bool has_external_data() const {
        return m_tensor_place->get_data_location() != nullptr;
    }

    template <typename T>
    std::vector<T> get_external_data() const {
        const auto ext_data = detail::TensorExternalData(*m_tensor_place->get_data_location(),
                                                         reinterpret_cast<size_t>(m_tensor_place->get_data()),
                                                         m_tensor_place->get_data_size());
        std::shared_ptr<ov::AlignedBuffer> buffer = nullptr;
        if (ext_data.data_location() == detail::ORT_MEM_ADDR) {
            buffer = ext_data.load_external_mem_data();
        } else if (m_mmap_cache) {
            buffer = ext_data.load_external_mmap_data(m_model_dir, m_mmap_cache);
        } else {
            buffer = ext_data.load_external_data(m_model_dir);
        }
        return std::vector<T>(buffer->data_as<T>(), buffer->data_as<T>() + (buffer->size() / sizeof(T)));
    }

    const void* get_data_ptr() const {
        if (has_external_data()) {
            FRONT_END_THROW("Unexpected usage of method for externally stored data");
        }
        return m_tensor_place->get_data();
    }

    size_t get_data_size() const {
        if (m_tensor_place->is_raw() || m_tensor_place->get_data_location()) {
            return m_tensor_place->get_data_size() /
                   get_onnx_data_size(ov_to_onnx_data_type(m_tensor_place->get_element_type()));
        }
        return m_tensor_place->get_data_size();
    }

    std::shared_ptr<TensorONNXPlace> m_tensor_place;
    ov::Shape m_shape;
    std::filesystem::path m_model_dir;
    detail::MappedMemoryHandles m_mmap_cache;
};

inline std::ostream& operator<<(std::ostream& outs, const Tensor& tensor) {
    return (outs << "<Tensor: " << tensor.get_name() << ">");
}

template <>
std::vector<double> Tensor::get_data() const;

template <>
std::vector<float> Tensor::get_data() const;

template <>
std::vector<ov::float16> Tensor::get_data() const;

template <>
std::vector<ov::bfloat16> Tensor::get_data() const;

template <>
std::vector<int8_t> Tensor::get_data() const;

template <>
std::vector<int16_t> Tensor::get_data() const;

template <>
std::vector<int32_t> Tensor::get_data() const;

template <>
std::vector<int64_t> Tensor::get_data() const;

template <>
std::vector<uint8_t> Tensor::get_data() const;

template <>
std::vector<uint16_t> Tensor::get_data() const;

template <>
std::vector<uint32_t> Tensor::get_data() const;

template <>
std::vector<uint64_t> Tensor::get_data() const;

template <>
std::vector<ov::float8_e4m3> Tensor::get_data() const;

template <>
std::vector<ov::float8_e5m2> Tensor::get_data() const;

template <>
std::vector<char> Tensor::get_data() const;

template <>
std::vector<std::string> Tensor::get_data() const;

}  // namespace ov::frontend::onnx
