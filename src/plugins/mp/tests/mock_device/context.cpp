// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "context.hpp"

#include <cstring>

#include "openvino/core/except.hpp"
#include "openvino/util/math_util.hpp"

namespace ov::test::mp_mock {
namespace {

ov::Strides dense_strides(const ov::Shape& shape, const ov::element::Type& type) {
    ov::Strides strides(shape.size());
    size_t stride = type.size();
    for (size_t axis = shape.size(); axis-- > 0;) {
        strides[axis] = stride;
        stride *= shape[axis];
    }
    return strides;
}

/// A device tensor is copied at a byte offset within its allocation, a host tensor from its origin.
void check_region(const ov::ITensor& tensor, size_t offset, const ov::Shape& region) {
    const auto* remote = dynamic_cast<const RemoteTensor*>(&tensor);
    OPENVINO_ASSERT(remote || !dynamic_cast<const ov::IRemoteTensor*>(&tensor),
                    "[MOCK] a tensor of another device is copied");
    for (size_t axis = 0; axis < region.size(); ++axis)
        OPENVINO_ASSERT(region[axis] <= tensor.get_shape()[axis],
                        "[MOCK] a copy of ",
                        region,
                        " does not fit the tensor of ",
                        tensor.get_shape());
    if (!remote) {
        OPENVINO_ASSERT(offset == 0, "[MOCK] a host tensor is copied from its origin, not from byte ", offset);
        return;
    }
    size_t end = offset;
    bool overflow = ov::util::add_overflow(end, tensor.get_element_type().size(), end);
    for (size_t axis = 0; axis < region.size(); ++axis)
        overflow = overflow || ov::util::add_overflow(end, (region[axis] - 1) * tensor.get_strides()[axis], end);
    OPENVINO_ASSERT(!overflow && end <= remote->capacity(),
                    "[MOCK] a copy of ",
                    region,
                    " at byte ",
                    offset,
                    " reaches past the ",
                    remote->capacity(),
                    " bytes of the device tensor");
}

void copy_region(const uint8_t* src,
                 const ov::Strides& src_strides,
                 uint8_t* dst,
                 const ov::Strides& dst_strides,
                 const ov::Shape& region,
                 size_t element_size,
                 size_t axis) {
    if (axis == region.size()) {
        std::memmove(dst, src, element_size);
        return;
    }
    // memmove: a tensor may copy blocks onto itself.
    if (axis + 1 == region.size() && src_strides[axis] == element_size && dst_strides[axis] == element_size) {
        std::memmove(dst, src, region[axis] * element_size);
        return;
    }
    for (size_t i = 0; i < region[axis]; ++i)
        copy_region(src + i * src_strides[axis],
                    src_strides,
                    dst + i * dst_strides[axis],
                    dst_strides,
                    region,
                    element_size,
                    axis + 1);
}

void copy(const ov::ITensor& src, size_t src_offset, ov::ITensor& dst, size_t dst_offset, const ov::Shape& roi_shape) {
    const auto& type = src.get_element_type();
    OPENVINO_ASSERT(type == dst.get_element_type(), "[MOCK] a copy from ", type, " to ", dst.get_element_type());
    if (roi_shape.empty() && dst.get_shape() != src.get_shape())
        dst.set_shape(src.get_shape());
    const auto& region = roi_shape.empty() ? src.get_shape() : roi_shape;
    OPENVINO_ASSERT(region.size() == src.get_shape().size() && region.size() == dst.get_shape().size(),
                    "[MOCK] a copy of ",
                    region,
                    " from a tensor of ",
                    src.get_shape(),
                    " to one of ",
                    dst.get_shape());
    if (ov::shape_size(region) == 0)
        return;
    check_region(src, src_offset, region);
    check_region(dst, dst_offset, region);
    const auto* src_remote = dynamic_cast<const RemoteTensor*>(&src);
    const auto* dst_remote = dynamic_cast<const RemoteTensor*>(&dst);
    const auto* from = src_remote ? src_remote->bytes() + src_offset : static_cast<const uint8_t*>(src.data());
    auto* to = dst_remote ? dst_remote->bytes() + dst_offset : static_cast<uint8_t*>(dst.data_rw());
    copy_region(from, src.get_strides(), to, dst.get_strides(), region, type.size(), 0);
}

}  // namespace

Context::Context(std::string name, Device& device, std::shared_ptr<Communicator> communicator, ov::AnyMap properties)
    : m_name(std::move(name)),
      m_device(device),
      m_communicator(std::move(communicator)),
      m_properties(std::move(properties)) {}

const std::string& Context::get_device_name() const {
    return m_name;
}

const ov::AnyMap& Context::get_property() const {
    return m_properties;
}

ov::SoPtr<ov::IRemoteTensor> Context::create_tensor(const ov::element::Type& type,
                                                    const ov::Shape& shape,
                                                    const ov::AnyMap& params) {
    OPENVINO_ASSERT(params.empty(), "[MOCK] a device tensor takes no parameters, got ", params.begin()->first);
    return {std::make_shared<RemoteTensor>(m_name, m_device, type, shape), nullptr};
}

RemoteTensor::RemoteTensor(std::string device_name,
                           Device& device,
                           const ov::element::Type& type,
                           const ov::Shape& shape)
    : m_device_name(std::move(device_name)),
      m_device(device),
      m_type(type) {
    OPENVINO_ASSERT(type.is_static() && type.bitwidth() % 8 == 0, "[MOCK] there are no device tensors of ", type);
    allocate(shape);
}

void RemoteTensor::allocate(const ov::Shape& shape) {
    size_t bytes = 0;
    OPENVINO_ASSERT(!ov::util::mul_overflow(ov::shape_size(shape), m_type.size(), bytes),
                    "[MOCK] a tensor of ",
                    m_type,
                    shape,
                    " is too large");
    if (!m_data || bytes > m_capacity) {
        auto allocation = m_device.allocate(bytes, "a tensor of " + shape.to_string());
        m_data = std::make_unique<uint8_t[]>(bytes);
        m_allocation = std::move(allocation);
        m_capacity = bytes;
    }
    m_shape = shape;
    m_strides = dense_strides(shape, m_type);
}

void RemoteTensor::set_shape(ov::Shape shape) {
    allocate(shape);
}

const ov::element::Type& RemoteTensor::get_element_type() const {
    return m_type;
}

const ov::Shape& RemoteTensor::get_shape() const {
    return m_shape;
}

const ov::Strides& RemoteTensor::get_strides() const {
    return m_strides;
}

const ov::AnyMap& RemoteTensor::get_properties() const {
    return m_properties;
}

const std::string& RemoteTensor::get_device_name() const {
    return m_device_name;
}

void RemoteTensor::copy_to(const std::shared_ptr<ov::ITensor>& dst,
                           size_t src_offset,
                           size_t dst_offset,
                           const ov::Shape& roi_shape) const {
    copy(*this, src_offset, *dst, dst_offset, roi_shape);
}

void RemoteTensor::copy_from(const std::shared_ptr<const ov::ITensor>& src,
                             size_t src_offset,
                             size_t dst_offset,
                             const ov::Shape& roi_shape) {
    copy(*src, src_offset, *this, dst_offset, roi_shape);
}

ov::Tensor RemoteTensor::view() const {
    return ov::Tensor(m_type, m_shape, m_data.get());
}

}  // namespace ov::test::mp_mock
