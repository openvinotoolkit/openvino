// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "core/tensor.hpp"

#include "input_model.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/util/file_util.hpp"

namespace ov::frontend::onnx {

namespace {
template <typename StorageT>
size_t raw_value_count(const std::shared_ptr<TensorONNXPlace>& place) {
    const size_t byte_size = place->get_data_size();
    FRONT_END_GENERAL_CHECK(byte_size % sizeof(StorageT) == 0, "Raw tensor data size is not aligned with element size");
    return byte_size / sizeof(StorageT);
}
}  // namespace

detail::MappedMemoryHandles TensorONNXPlace::get_mmap_cache() {
    const auto model_onnx = dynamic_cast<const unify::InputModel*>(&m_input_model);
    return model_onnx->get_mmap_cache();
}
detail::LocalStreamHandles TensorONNXPlace::get_stream_cache() {
    const auto model_onnx = dynamic_cast<const unify::InputModel*>(&m_input_model);
    return model_onnx->get_stream_cache();
}

std::filesystem::path TensorONNXPlace::get_model_dir() const {
    const auto model_onnx = dynamic_cast<const unify::InputModel*>(&m_input_model);
    if (!model_onnx) {
        return {};
    }
    return model_onnx->get_model_dir();
}

Tensor::Tensor(const std::shared_ptr<TensorONNXPlace>& tensor_place) {
    m_shape = tensor_place->get_partial_shape().get_shape();
    m_model_dir = tensor_place->get_model_dir();
    m_mmap_cache = tensor_place->get_mmap_cache();
    m_tensor_place = tensor_place;
}

template <>
std::vector<double> Tensor::get_data() const {
    if (has_external_data()) {
        return get_external_data<double>();
    }
    if (m_tensor_place->is_raw()) {
        return detail::__get_data<double, double>(m_tensor_place->get_data(), raw_value_count<double>(m_tensor_place));
    }
    return detail::__get_data<double, double>(m_tensor_place->get_data(), m_tensor_place->get_data_size());
}

template <>
std::vector<float> Tensor::get_data() const {
    if (has_external_data()) {
        return get_external_data<float>();
    }
    if (m_tensor_place->is_raw()) {
        return detail::__get_data<float, float>(m_tensor_place->get_data(), raw_value_count<float>(m_tensor_place));
    }
    return detail::__get_data<float, float>(m_tensor_place->get_data(), m_tensor_place->get_data_size());
}

template <>
std::vector<ov::float16> Tensor::get_data() const {
    if (has_external_data()) {
        return get_external_data<ov::float16>();
    }
    if (m_tensor_place->is_raw()) {
        return detail::__get_data<ov::float16, ov::float16>(m_tensor_place->get_data(),
                                                            raw_value_count<ov::float16>(m_tensor_place));
    }
    using std::begin;
    using std::end;

    const auto& int32_data = std::vector<int32_t>(
        static_cast<const int32_t*>(m_tensor_place->get_data()),
        static_cast<const int32_t*>(m_tensor_place->get_data()) + m_tensor_place->get_data_size());
    std::vector<ov::float16> float16_data;
    float16_data.reserve(int32_data.size());
    std::transform(begin(int32_data), end(int32_data), std::back_inserter(float16_data), [](int32_t elem) {
        return ov::float16::from_bits(static_cast<uint16_t>(elem));
    });

    return detail::__get_data<ov::float16>(float16_data);
}

template <>
std::vector<ov::bfloat16> Tensor::get_data() const {
    if (has_external_data()) {
        return get_external_data<ov::bfloat16>();
    }
    if (m_tensor_place->is_raw()) {
        return detail::__get_data<ov::bfloat16, ov::bfloat16>(m_tensor_place->get_data(),
                                                              raw_value_count<ov::bfloat16>(m_tensor_place));
    }
    return detail::__get_data<ov::bfloat16, int32_t>(m_tensor_place->get_data(), m_tensor_place->get_data_size());
}

template <>
std::vector<int8_t> Tensor::get_data() const {
    if (has_external_data()) {
        return get_external_data<int8_t>();
    }
    if (m_tensor_place->is_raw()) {
        return detail::__get_data<int8_t, int8_t>(m_tensor_place->get_data(), raw_value_count<int8_t>(m_tensor_place));
    }
    return detail::__get_data<int8_t, int32_t>(m_tensor_place->get_data(), m_tensor_place->get_data_size());
}

template <>
std::vector<int16_t> Tensor::get_data() const {
    if (has_external_data()) {
        return get_external_data<int16_t>();
    }
    if (m_tensor_place->is_raw()) {
        return detail::__get_data<int16_t, int16_t>(m_tensor_place->get_data(),
                                                    raw_value_count<int16_t>(m_tensor_place));
    }
    return detail::__get_data<int16_t, int32_t>(m_tensor_place->get_data(), m_tensor_place->get_data_size());
}

template <>
std::vector<int32_t> Tensor::get_data() const {
    if (has_external_data()) {
        return get_external_data<int32_t>();
    }
    if (m_tensor_place->is_raw()) {
        return detail::__get_data<int32_t, int32_t>(m_tensor_place->get_data(),
                                                    raw_value_count<int32_t>(m_tensor_place));
    }
    return detail::__get_data<int32_t, int32_t>(m_tensor_place->get_data(), m_tensor_place->get_data_size());
}

template <>
std::vector<int64_t> Tensor::get_data() const {
    if (has_external_data()) {
        return get_external_data<int64_t>();
    }
    if (m_tensor_place->is_raw()) {
        return detail::__get_data<int64_t, int64_t>(m_tensor_place->get_data(),
                                                    raw_value_count<int64_t>(m_tensor_place));
    }
    return detail::__get_data<int64_t, int64_t>(m_tensor_place->get_data(), m_tensor_place->get_data_size());
}

template <>
std::vector<uint8_t> Tensor::get_data() const {
    if (has_external_data()) {
        return get_external_data<uint8_t>();
    }
    if (m_tensor_place->is_raw()) {
        return detail::__get_data<uint8_t, uint8_t>(m_tensor_place->get_data(),
                                                    raw_value_count<uint8_t>(m_tensor_place));
    }
    return detail::__get_data<uint8_t, int32_t>(m_tensor_place->get_data(), m_tensor_place->get_data_size());
}

template <>
std::vector<uint16_t> Tensor::get_data() const {
    if (has_external_data()) {
        return get_external_data<uint16_t>();
    }
    if (m_tensor_place->is_raw()) {
        return detail::__get_data<uint16_t, uint16_t>(m_tensor_place->get_data(),
                                                      raw_value_count<uint16_t>(m_tensor_place));
    }
    return detail::__get_data<uint16_t, int32_t>(m_tensor_place->get_data(), m_tensor_place->get_data_size());
}

template <>
std::vector<uint32_t> Tensor::get_data() const {
    if (has_external_data()) {
        return get_external_data<uint32_t>();
    }
    if (m_tensor_place->is_raw()) {
        return detail::__get_data<uint32_t, uint32_t>(m_tensor_place->get_data(),
                                                      raw_value_count<uint32_t>(m_tensor_place));
    }
    return detail::__get_data<uint32_t, uint64_t>(m_tensor_place->get_data(), m_tensor_place->get_data_size());
}

template <>
std::vector<uint64_t> Tensor::get_data() const {
    if (has_external_data()) {
        return get_external_data<uint64_t>();
    }
    if (m_tensor_place->is_raw()) {
        return detail::__get_data<uint64_t, uint64_t>(m_tensor_place->get_data(),
                                                      raw_value_count<uint64_t>(m_tensor_place));
    }
    return detail::__get_data<uint64_t, uint64_t>(m_tensor_place->get_data(), m_tensor_place->get_data_size());
}

template <>
std::vector<ov::float8_e4m3> Tensor::get_data() const {
    if (has_external_data()) {
        return get_external_data<ov::float8_e4m3>();
    }
    if (m_tensor_place->is_raw()) {
        return detail::__get_data<ov::float8_e4m3, ov::float8_e4m3>(m_tensor_place->get_data(),
                                                                    raw_value_count<ov::float8_e4m3>(m_tensor_place));
    }
    return detail::__get_data<ov::float8_e4m3, int32_t>(m_tensor_place->get_data(), m_tensor_place->get_data_size());
}

template <>
std::vector<ov::float8_e5m2> Tensor::get_data() const {
    if (has_external_data()) {
        return get_external_data<ov::float8_e5m2>();
    }
    if (m_tensor_place->is_raw()) {
        return detail::__get_data<ov::float8_e5m2, ov::float8_e5m2>(m_tensor_place->get_data(),
                                                                    raw_value_count<ov::float8_e5m2>(m_tensor_place));
    }
    return detail::__get_data<ov::float8_e5m2, int32_t>(m_tensor_place->get_data(), m_tensor_place->get_data_size());
}

template <>
std::vector<ov::float8_e8m0> Tensor::get_data() const {
    const auto bits_to_float8_e8m0 = [](const auto& int32_data) {
        std::vector<ov::float8_e8m0> float8_data;
        float8_data.reserve(int32_data.size());
        std::transform(std::begin(int32_data), std::end(int32_data), std::back_inserter(float8_data), [](int32_t elem) {
            return ov::float8_e8m0::from_bits(static_cast<uint8_t>(elem));
        });
        return float8_data;
    };

    if (has_external_data()) {
        return get_external_data<ov::float8_e8m0>();
    }
    if (m_tensor_place->is_raw()) {
        return detail::__get_data<ov::float8_e8m0, ov::float8_e8m0>(m_tensor_place->get_data(),
                                                                    raw_value_count<ov::float8_e8m0>(m_tensor_place));
    }
    const auto* const int32_data = static_cast<const int32_t*>(m_tensor_place->get_data());
    return bits_to_float8_e8m0(std::vector<int32_t>(int32_data, int32_data + m_tensor_place->get_data_size()));
}

template <>
std::vector<char> Tensor::get_data() const {
    // Boolean values are stored as char because std::vector<bool>
    // can behave differently from other vector containers.
    if (has_external_data()) {
        return get_external_data<char>();
    }
    if (m_tensor_place->is_raw()) {
        return detail::__get_data<char, char>(m_tensor_place->get_data(), raw_value_count<char>(m_tensor_place));
    }
    return detail::__get_data<char, int32_t>(m_tensor_place->get_data(), m_tensor_place->get_data_size());
}

template <>
std::vector<std::string> Tensor::get_data() const {
    if (has_external_data()) {
        FRONT_END_THROW("External strings are not supported");
    }
    FRONT_END_GENERAL_CHECK(!m_tensor_place->is_raw(), "Loading strings from raw data isn't supported");
    FRONT_END_GENERAL_CHECK(m_tensor_place->get_data_any().is<std::vector<std::string>>(),
                            "Tensor data type mismatch for strings");
    return m_tensor_place->get_data_any().as<std::vector<std::string>>();
}

std::shared_ptr<ov::op::v0::Constant> Tensor::get_ov_constant() const {
    std::shared_ptr<ov::op::v0::Constant> constant{nullptr};
    ov::element::Type ov_type = get_ov_type();
    size_t element_count = get_data_size();
    const auto shape_elements = shape_size(m_shape);
    if (ov::element::is_nibble_type(ov_type)) {
        element_count *= 2;  // Each byte contains 2 data items
        if (shape_elements % 2) {
            // Odd elements
            element_count--;
        }
    }
    std::shared_ptr<ov::AlignedBuffer> constant_buffer;
    bool external_data_valid = has_external_data();
    // Only set for data backed by an external file. In the ORT case the "offset" is a raw
    // memory address of a temporary buffer, not a reloadable file offset, so it is skipped.
    bool has_weightless_offset = false;
    size_t weightless_offset = 0;
    if (external_data_valid) {
        const auto ext_data = detail::TensorExternalData(*m_tensor_place->get_data_location(),
                                                         reinterpret_cast<size_t>(m_tensor_place->get_data()),
                                                         m_tensor_place->get_data_size());

        if (ext_data.data_location() == detail::ORT_MEM_ADDR) {
            constant_buffer = ext_data.load_external_mem_data();
        } else if (m_mmap_cache) {
            constant_buffer = ext_data.load_external_mmap_data(m_model_dir, m_mmap_cache);
            has_weightless_offset = true;
            weightless_offset = ext_data.offset();
        } else {
            constant_buffer = ext_data.load_external_data(m_model_dir);
            has_weightless_offset = true;
            weightless_offset = ext_data.offset();
        }
        if (element_count == 0 && constant_buffer) {
            element_count = constant_buffer->size() * 8 / ov_type.bitwidth();
        }
    }

    if (element_count != shape_elements && !(element_count == 0 && m_shape.empty())) {
        std::string error_msg =
            external_data_valid
                ? "The size of the external data file does not match the byte size of an initializer '"
                : "The size of the initializer does not match the number of elements implied by its shape for tensor '";
        error_msg += get_name() + "' in the model";
        throw error::invalid_external_data(error_msg);
    }

    if (element_count == 0) {
        // A failsafe constant holds no external data, so it has no offset there
        has_weightless_offset = false;
        constant = common::make_failsafe_constant(ov_type);
    } else if (constant_buffer) {
        try {
            constant = std::make_shared<ov::op::v0::Constant>(ov_type, m_shape, constant_buffer);
        } catch (const ov::Exception&) {
            throw error::invalid_external_data(
                "The size of the external data file does not match the byte size of an initializer '" + get_name() +
                "' in the model");
        }
    } else {
        auto elemnt_type = m_tensor_place->get_element_type();

        if (!m_tensor_place->is_const_data_reusable() || elemnt_type == ov::element::string) {
            switch (elemnt_type) {
            case ov::element::f32:
            case ov::element::f64:
            case ov::element::i32:
            case ov::element::i64:
            case ov::element::u32:
            case ov::element::u64:
                constant = std::make_shared<ov::op::v0::Constant>(ov_type, m_shape, get_data_ptr());
                break;
            case ov::element::i4:
                constant = std::make_shared<ov::op::v0::Constant>(ov_type, m_shape, get_data<int8_t>().data());
                break;
            case ov::element::i8:
                constant = std::make_shared<ov::op::v0::Constant>(ov_type, m_shape, get_data<int8_t>().data());
                break;
            case ov::element::i16:
                constant = std::make_shared<ov::op::v0::Constant>(ov_type, m_shape, get_data<int16_t>().data());
                break;
            case ov::element::u4:
                constant = std::make_shared<ov::op::v0::Constant>(ov_type, m_shape, get_data<uint8_t>().data());
                break;
            case ov::element::u8:
                constant = std::make_shared<ov::op::v0::Constant>(ov_type, m_shape, get_data<uint8_t>().data());
                break;
            case ov::element::u16:
                constant = std::make_shared<ov::op::v0::Constant>(ov_type, m_shape, get_data<uint16_t>().data());
                break;
            case ov::element::boolean:
                constant = std::make_shared<ov::op::v0::Constant>(ov_type, m_shape, get_data<char>().data());
                break;
            case ov::element::bf16:
                constant = std::make_shared<ov::op::v0::Constant>(ov_type, m_shape, get_data<ov::bfloat16>().data());
                break;
            case ov::element::f16:
                constant = std::make_shared<ov::op::v0::Constant>(ov_type, m_shape, get_data<ov::float16>().data());
                break;
            case ov::element::f4e2m1:
                // f4e2m1 is a nibble type - two values are packed into a single byte, same as in ONNX
                constant = std::make_shared<ov::op::v0::Constant>(ov_type, m_shape, get_data<uint8_t>().data());
                break;
            case ov::element::f8e4m3:
                constant = std::make_shared<ov::op::v0::Constant>(ov_type, m_shape, get_data<ov::float8_e4m3>().data());
                break;
            case ov::element::f8e5m2:
                constant = std::make_shared<ov::op::v0::Constant>(ov_type, m_shape, get_data<ov::float8_e5m2>().data());
                break;
            case ov::element::f8e8m0:
                constant = std::make_shared<ov::op::v0::Constant>(ov_type, m_shape, get_data<ov::float8_e8m0>().data());
                break;
            case ov::element::string:
                constant = std::make_shared<ov::op::v0::Constant>(ov_type, m_shape, get_data<std::string>().data());
                break;
            default:
                OPENVINO_THROW("Unsupported data type ",
                               elemnt_type,
                               " expected: BOOL, BFLOAT16, FLOAT4E2M1, FLOAT8E4M3FN, FLOAT8E5M2, FLOAT8E8M0, FLOAT, "
                               "FLOAT16, DOUBLE, INT4, INT8, INT16, INT32, INT64, UINT4, UINT8, UINT16, UINT32, "
                               "UINT64, STRING");
            }
        } else {
            const void* data_ptr = m_tensor_place->get_data();
            auto constant_buffer = std::make_shared<const void*>(data_ptr);
            constant = std::make_shared<ov::op::v0::Constant>(ov_type, m_shape, data_ptr, constant_buffer);
        }
    }

    const auto& names = m_tensor_place->get_names();
    if (names.size() > 0) {
        constant->set_friendly_name(names[0]);
        constant->get_default_output().set_names({names.begin(), names.end()});
    }

    if (has_weightless_offset) {
        constant->get_rt_info()[ov::WeightlessCacheAttribute::get_type_info_static()] =
            ov::WeightlessCacheAttribute(constant->get_byte_size(), weightless_offset, constant->get_element_type());
    }

    return constant;
}

void ov::frontend::onnx::TensorONNXPlace::translate(ov::Output<ov::Node>& output) {
    const auto names = get_names();
    output.add_names({names.begin(), names.end()});
}

}  // namespace ov::frontend::onnx
