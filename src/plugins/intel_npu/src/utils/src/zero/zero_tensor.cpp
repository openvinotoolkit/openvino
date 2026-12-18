// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_npu/utils/zero/zero_tensor.hpp"

#include <algorithm>

#include "intel_npu/utils/logger/logger.hpp"
#include "intel_npu/utils/utils.hpp"
#include "intel_npu/utils/zero/zero_api.hpp"
#include "intel_npu/utils/zero/zero_host_tensor.hpp"
#include "intel_npu/utils/zero/zero_mem_pool.hpp"
#include "intel_npu/utils/zero/zero_mem_types.hpp"
#include "intel_npu/utils/zero/zero_remote_tensor.hpp"
#include "intel_npu/utils/zero/zero_utils.hpp"
#include "openvino/core/memory_util.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "openvino/runtime/properties.hpp"
#include "openvino/runtime/tensor.hpp"

namespace {
bool is_pointer_representable(const ov::element::Type& tensor_type, const ov::element::Type& type) {
    if (type == ov::element::dynamic) {
        return true;
    } else {
        return (type.bitwidth() == tensor_type.bitwidth() && type.is_real() == tensor_type.is_real() &&
                type != ov::element::string && tensor_type != ov::element::string) ||
               (type == ov::element::string && tensor_type == ov::element::string);
    }
}

bool is_label_character(const char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '.' ||
           c == '/' || c == '-';
}

void append_label(std::string& name, const std::string_view label) {
    if (label.empty()) {
        name += '-';
        return;
    }

    const size_t length = std::min(label.size(), intel_npu::MAX_ALLOCATION_LABEL_LENGTH);
    for (size_t i = 0; i < length; ++i) {
        name += is_label_character(label[i]) ? label[i] : '_';
    }
}

void append_type_and_shape(std::string& name, const ov::element::Type& type, const ov::Shape& shape) {
    name += ':';
    name += type.get_type_name();
    name += '[';
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) {
            name += ',';
        }
        name += std::to_string(shape[i]);
    }
    name += ']';
}

void append_index(std::string& name, const std::optional<size_t> index) {
    if (index.has_value()) {
        name += '#';
        name += std::to_string(index.value());
    }
}
}  // namespace

namespace intel_npu {

const char* name_origin_to_string(const name_origin origin) {
    switch (origin) {
    case name_origin::port:
        return "port";
    case name_origin::port_list:
        return "port_list";
    case name_origin::variable_state:
        return "variable_state";
    case name_origin::weightless_init:
        return "weightless_init";
    case name_origin::remote_l0:
        return "remote_l0";
    case name_origin::remote_shared:
        return "remote_shared";
    case name_origin::remote_mmap:
        return "remote_mmap";
    case name_origin::remote_cpu_va:
        return "remote_cpu_va";
    case name_origin::remote_file:
        return "remote_file";
    case name_origin::other:
    default:
        return "other";
    }
}

std::string make_allocation_name(const name_origin origin,
                                 const std::string_view label,
                                 const ov::element::Type& type,
                                 const ov::Shape& shape,
                                 const std::optional<size_t> index) {
    if (!Logger::global().isActive(ov::log::Level::INFO)) {
        return {};
    }

    std::string name = name_origin_to_string(origin);
    name += ':';
    append_label(name, label);
    append_type_and_shape(name, type, shape);
    append_index(name, index);

    return name;
}

void update_allocation_name(std::string& name, const ov::element::Type& type, const ov::Shape& shape) {
    // the label never contains ':' or '#', so the type starts at the second ':' and the index at the '#' after it
    const size_t origin_end = name.find(':');
    const size_t type_start = origin_end == std::string::npos ? std::string::npos : name.find(':', origin_end + 1);
    if (type_start == std::string::npos) {
        return;
    }

    const size_t index_start = name.find('#', type_start);
    std::string updated = name.substr(0, type_start);
    append_type_and_shape(updated, type, shape);
    if (index_start != std::string::npos) {
        updated.append(name, index_start, std::string::npos);
    }
    name = std::move(updated);
}

ZeroTensor::ZeroTensor(const std::shared_ptr<ZeroInitStructsHolder>& init_structs,
                       const ov::element::Type element_type,
                       const ov::Shape& shape,
                       const bool is_input,
                       const AllocationInfo& info)
    : _init_structs(init_structs),
      _logger("ZeroTensor", Logger::global().level()),
      _element_type{element_type},
      _shape{shape},
      _strides{},
      _strides_once{},
      _is_input(is_input),
      _alloc_info(info) {
    OPENVINO_ASSERT(_element_type.is_static());
    const auto byte_size = ov::util::get_memory_size_safe(element_type, _shape);
    OPENVINO_ASSERT(byte_size, "Cannot allocate memory for type: ", element_type, " and shape: ", _shape);

    _bytes_capacity = get_byte_size();

    _mem_ref =
        zero_mem::allocate_memory(_init_structs, byte_size.value(), utils::STANDARD_PAGE_SIZE, _is_input, _alloc_info);
    auto data = _mem_ref->data();
    OPENVINO_ASSERT(byte_size.value() == 0 || data != nullptr, "Failed to allocate zero memory");
    _ptr = data;
    _can_be_reused = true;
}

ZeroTensor::ZeroTensor(const std::shared_ptr<ZeroInitStructsHolder>& init_structs,
                       const ov::SoPtr<ov::ITensor>& user_tensor,
                       const AllocationInfo& info)
    : _init_structs(init_structs),
      _logger("ZeroTensor", Logger::global().level()),
      _user_tensor(user_tensor),
      _element_type{_user_tensor->get_element_type()},
      _shape{_user_tensor->get_shape()},
      _strides{ov::util::can_compute_byte_strides(_element_type, _shape) ? _user_tensor->get_strides() : ov::Strides{}},
      _strides_once{},
      _alloc_info(info) {
    OPENVINO_ASSERT(_element_type.is_static());

    _bytes_capacity = get_bytes_capacity();

    // Data pointer of the given user_tensor must be a valid address in the level zero context
    // Check first if the given tensor is a ov::IRemoteTensor (which has a different methods to expose the internal
    // storage)
    if (auto remote_tensor = std::dynamic_pointer_cast<ov::IRemoteTensor>(_user_tensor._ptr)) {
        if (auto zero_remote_tensor = std::dynamic_pointer_cast<ZeroRemoteTensor>(remote_tensor)) {
            _ptr = zero_remote_tensor->get_original_memory();
        } else {
            std::optional<void*> mem_handle_object =
                zeroUtils::extract_object(remote_tensor->get_properties(), ov::intel_npu::mem_handle);
            OPENVINO_ASSERT(mem_handle_object.has_value(),
                            "Parameter with key ",
                            ov::intel_npu::mem_handle.name(),
                            " not found");
            _ptr = static_cast<uint8_t*>(mem_handle_object.value()) + ov::get_tensor_data_offset(*remote_tensor);
        }
    } else {
        if (std::dynamic_pointer_cast<ZeroTensor>(_user_tensor._ptr) == nullptr &&
            std::dynamic_pointer_cast<ZeroHostTensor>(_user_tensor._ptr) == nullptr) {
            _is_custom_user_tensor = true;
        }

        _ptr = _user_tensor->data();
    }

    // Check if [data, data + size] was previously imported or allocated in the current level zero context. In such case
    // _mem_ref will keep a reference to that allocation. Otherwise the function will try to import it into the level
    // zero context.
    _logger.debug("ZeroTensor::ZeroTensor - get tensor from pool or import it");
    _mem_ref = zero_mem::import_standard_allocation_memory(_init_structs, _ptr, _bytes_capacity, false, _alloc_info);
}

// Note: Override data() members to not used OpenVINO library code to improve performance
void* ZeroTensor::data() {
    return _ptr;
}

void* ZeroTensor::data(const ov::element::Type& type) {
    OPENVINO_ASSERT(is_pointer_representable(get_element_type(), type),
                    "Tensor data with element type ",
                    get_element_type(),
                    ", is not representable as pointer to ",
                    type);
    return data();
}

void* ZeroTensor::data_rw() {
    return data();
}

void* ZeroTensor::data_rw(const ov::element::Type& type) {
    return data(type);
}

const void* ZeroTensor::data() const {
    return _ptr;
}

const void* ZeroTensor::data(const ov::element::Type& type) const {
    OPENVINO_ASSERT(is_pointer_representable(get_element_type(), type),
                    "Tensor data with element type ",
                    get_element_type(),
                    ", is not representable as pointer to ",
                    type);
    return data();
}

const ov::element::Type& ZeroTensor::get_element_type() const {
    return _element_type;
}

void ZeroTensor::set_element_type(const ov::element::Type& element_type) {
    OPENVINO_ASSERT(element_type == ov::element::boolean && _element_type == ov::element::u8,
                    "set_element_type should be used only for special case of boolean and u8 types!");
    _element_type = element_type;
}

const ov::Shape& ZeroTensor::get_shape() const {
    return _shape;
}

void ZeroTensor::update_strides() const {
    auto& shape = get_shape();
    if (_strides.empty() && ov::util::can_compute_byte_strides(_element_type, shape)) {
        _strides = ov::util::get_dense_byte_strides(_element_type, shape);
    }
}

size_t ZeroTensor::get_bytes_capacity() const {
    size_t original_shape_size = ov::shape_size(_shape);

    if (_user_tensor == nullptr || !ov::util::can_compute_byte_strides(_element_type, _shape) ||
        original_shape_size == 0 || _shape.empty() || _strides.empty()) {
        return ov::util::get_memory_size(_element_type, original_shape_size);
    }

    return intel_npu::zeroUtils::get_capacity_size(_element_type, _shape, _strides);
}

const ov::Strides& ZeroTensor::get_strides() const {
    OPENVINO_ASSERT(ov::util::can_compute_byte_strides(_element_type, _shape),
                    "Could not get strides for tensor type: ",
                    _element_type);

    std::call_once(_strides_once, &ZeroTensor::update_strides, this);

    return _strides;
}

void ZeroTensor::set_shape(ov::Shape new_shape) {
    if (_shape == new_shape) {
        return;
    }

    _shape = std::move(new_shape);

    if (get_byte_size() > _bytes_capacity) {
        OPENVINO_ASSERT(_init_structs->getMutableCommandListExtVersion() >= ZE_MAKE_VERSION(1, 0),
                        "Re-shaping the tensor with a larger shape is not available using this driver version. "
                        "Please update the driver to the latest version.");

        OPENVINO_ASSERT(_user_tensor == nullptr,
                        "set_shape is not supported. Tensor re-allocation is not allowed for imported tensors.");

        // Check against the driver's allocation limit here, before calling into ZeroMem, so a rejected growth
        // reports the offending shape rather than just the raw byte count. A driver-reported 0 means the limit is
        // unavailable (e.g. a failed RAM query), not a genuine zero-byte limit: skip this check and leave it to
        // zeMemAllocHost to determine actual availability.
        const uint64_t maxAllocSize = _init_structs->getMaxMemAllocSize();
        OPENVINO_ASSERT(maxAllocSize == 0 || get_byte_size() <= maxAllocSize,
                        "Cannot set shape ",
                        _shape,
                        " for the tensor: requires ",
                        get_byte_size(),
                        " bytes, which exceeds the driver's maximum single allocation size of ",
                        maxAllocSize,
                        " bytes");

        _mem_ref.reset();
        _ptr = nullptr;

        update_allocation_name(_alloc_info.name, _element_type, _shape);

        // allocate buffer and initialize objects from scratch
        const auto byte_size = ov::util::get_memory_size_safe(_element_type, _shape);
        OPENVINO_ASSERT(byte_size, "Cannot allocate memory for type: ", _element_type, " and shape: ", _shape);
        _mem_ref = zero_mem::allocate_memory(_init_structs,
                                             byte_size.value(),
                                             utils::STANDARD_PAGE_SIZE,
                                             _is_input,
                                             _alloc_info);
        _ptr = _mem_ref->data();
        OPENVINO_ASSERT(byte_size.value() == 0 || _ptr != nullptr, "Failed to allocate zero memory");
        _bytes_capacity = get_byte_size();

        _reset_tensor_memory = true;
    }

    _strides.clear();
    update_strides();
}

bool ZeroTensor::memory_address_changed() {
    return _reset_tensor_memory;
}

void ZeroTensor::reset_memory_flag() {
    _reset_tensor_memory = false;
}

void ZeroTensor::prevent_reuse() {
    _can_be_reused = false;
}

bool ZeroTensor::can_be_reused() {
    return _can_be_reused;
}

void ZeroTensor::allocate_data() {
    _logger.debug("ZeroTensor::allocate_data - import the tensor data");
    _ptr = _user_tensor->data();
    _mem_ref = zero_mem::import_standard_allocation_memory(_init_structs, _ptr, _bytes_capacity, false, _alloc_info);
}

void ZeroTensor::detach_imported_allocation_for_custom_tensor() {
    if (_is_custom_user_tensor) {
        _logger.debug("ZeroTensor::detach_imported_allocation_for_custom_tensor - deallocate the tensor data");
        _mem_ref = nullptr;
        _ptr = nullptr;
    }
}

ZeroTensor::~ZeroTensor() {
    _mem_ref = nullptr;  // Ensure that zero memory is destroyed before the user tensor is released
}

}  // namespace intel_npu
