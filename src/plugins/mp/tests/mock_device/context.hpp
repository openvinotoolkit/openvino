// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <string>

#include "collectives.hpp"
#include "device.hpp"
#include "openvino/runtime/iremote_context.hpp"
#include "openvino/runtime/iremote_tensor.hpp"
#include "openvino/runtime/tensor.hpp"

namespace ov::test::mp_mock {

/// A context of one mock device; with a communicator, the MP context of a rank.
class Context : public ov::IRemoteContext {
public:
    Context(std::string name, Device& device, std::shared_ptr<Communicator> communicator, ov::AnyMap properties);

    const std::string& get_device_name() const override;
    const ov::AnyMap& get_property() const override;
    ov::SoPtr<ov::IRemoteTensor> create_tensor(const ov::element::Type& type,
                                               const ov::Shape& shape,
                                               const ov::AnyMap& params = {}) override;

    Device& device() const {
        return m_device;
    }
    /// Null unless an MP context.
    const std::shared_ptr<Communicator>& communicator() const {
        return m_communicator;
    }

private:
    std::string m_name;
    Device& m_device;
    std::shared_ptr<Communicator> m_communicator;
    ov::AnyMap m_properties;
};

/// Memory of a mock device. The host copies into and out of it at byte offsets; an inference reads and writes it
/// in place.
class RemoteTensor : public ov::IRemoteTensor {
public:
    RemoteTensor(std::string device_name, Device& device, const ov::element::Type& type, const ov::Shape& shape);

    void set_shape(ov::Shape shape) override;
    const ov::element::Type& get_element_type() const override;
    const ov::Shape& get_shape() const override;
    const ov::Strides& get_strides() const override;
    const ov::AnyMap& get_properties() const override;
    const std::string& get_device_name() const override;

    void copy_to(const std::shared_ptr<ov::ITensor>& dst,
                 size_t src_offset,
                 size_t dst_offset,
                 const ov::Shape& roi_shape) const override;
    void copy_from(const std::shared_ptr<const ov::ITensor>& src,
                   size_t src_offset,
                   size_t dst_offset,
                   const ov::Shape& roi_shape) override;

    /// The memory, shaped as the tensor.
    ov::Tensor view() const;
    uint8_t* bytes() const {
        return m_data.get();
    }
    size_t capacity() const {
        return m_capacity;
    }

private:
    void allocate(const ov::Shape& shape);

    std::string m_device_name;
    Device& m_device;
    ov::element::Type m_type;
    ov::Shape m_shape;
    ov::Strides m_strides;
    ov::AnyMap m_properties;
    size_t m_capacity = 0;
    std::unique_ptr<uint8_t[]> m_data;
    std::unique_ptr<Allocation> m_allocation;
};

}  // namespace ov::test::mp_mock
