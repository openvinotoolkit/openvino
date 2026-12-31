// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/runtime/iremote_context.hpp"

#include <utility>

#include "openvino/core/memory_util.hpp"
#include "openvino/runtime/make_tensor.hpp"

namespace {

/**
 * @brief Host tensor on top of the memory of an ov::AlignedBuffer (or a derived class, e.g. ov::SharedBuffer).
 * The buffer is stored in the tensor, so the memory stays valid while the tensor exists.
 */
class BufferHostTensor : public ov::ITensor {
public:
    BufferHostTensor(const ov::element::Type type,
                     const ov::Shape& shape,
                     const std::shared_ptr<ov::AlignedBuffer>& buffer)
        : m_buffer(buffer),
          m_view(ov::make_tensor(type, shape, m_buffer->data())) {}

    void set_shape(ov::Shape shape) override {
        const auto byte_size = ov::util::get_memory_size_safe(m_view->get_element_type(), shape);
        OPENVINO_ASSERT(byte_size,
                        "Cannot compute memory size for type: ",
                        m_view->get_element_type(),
                        " and shape: ",
                        shape);
        OPENVINO_ASSERT(m_buffer->size() >= *byte_size,
                        "Host memory buffer size (",
                        m_buffer->size(),
                        " bytes) is smaller than the tensor size (",
                        *byte_size,
                        " bytes) for type: ",
                        m_view->get_element_type(),
                        " and shape: ",
                        shape);
        m_view->set_shape(std::move(shape));
    }
    const ov::element::Type& get_element_type() const override {
        return m_view->get_element_type();
    }
    const ov::Shape& get_shape() const override {
        return m_view->get_shape();
    }
    const ov::Strides& get_strides() const override {
        return m_view->get_strides();
    }
    void* data() override {
        return m_view->data();
    }
    const void* data() const override {
        return std::as_const(*m_view).data();
    }
    void* data_rw() override {
        return m_view->data_rw();
    }
    void* data(const ov::element::Type& type) override {
        return m_view->data(type);
    }
    const void* data(const ov::element::Type& type) const override {
        return std::as_const(*m_view).data(type);
    }
    void* data_rw(const ov::element::Type& type) override {
        return m_view->data_rw(type);
    }

private:
    // Declared before m_view to outlive it
    std::shared_ptr<ov::AlignedBuffer> m_buffer;
    std::shared_ptr<ov::ITensor> m_view;
};

}  // namespace

ov::SoPtr<ov::ITensor> ov::IRemoteContext::create_host_tensor(const ov::element::Type type, const ov::Shape& shape) {
    return ov::SoPtr<ov::ITensor>(ov::make_tensor(type, shape), nullptr);
}

ov::SoPtr<ov::ITensor> ov::IRemoteContext::create_host_tensor_from_buffer(
    const ov::element::Type type,
    const ov::Shape& shape,
    const std::shared_ptr<ov::AlignedBuffer>& buffer) {
    OPENVINO_ASSERT(buffer != nullptr, "Host memory buffer must not be null");
    OPENVINO_ASSERT(buffer->data() != nullptr, "Host memory buffer data must not be null");
    const auto byte_size = ov::util::get_memory_size_safe(type, shape);
    OPENVINO_ASSERT(byte_size, "Cannot compute memory size for type: ", type, " and shape: ", shape);
    OPENVINO_ASSERT(buffer->size() >= *byte_size,
                    "Host memory buffer size (",
                    buffer->size(),
                    " bytes) is smaller than the tensor size (",
                    *byte_size,
                    " bytes) for type: ",
                    type,
                    " and shape: ",
                    shape);
    return ov::SoPtr<ov::ITensor>(std::make_shared<BufferHostTensor>(type, shape, buffer), nullptr);
}
