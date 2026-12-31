// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "intel_npu/utils/zero/zero_init.hpp"
#include "openvino/runtime/aligned_buffer.hpp"
#include "openvino/runtime/itensor.hpp"
#include "zero_remote_tensor.hpp"

namespace intel_npu {

class ZeroHostTensor : public ov::ITensor {
public:
    ZeroHostTensor(const std::shared_ptr<ov::IRemoteContext>& context,
                   const std::shared_ptr<ZeroInitStructsHolder>& init_structs,
                   const ov::element::Type element_type,
                   const ov::Shape& shape,
                   ov::intel_npu::TensorType tensor_type = ov::intel_npu::TensorType::BINDED);

    /**
     * @brief Creates a host tensor on top of the memory of the given buffer (ov::AlignedBuffer or a derived class,
     * e.g. ov::SharedBuffer). The memory is imported into the level zero context, it is not copied. The tensor stores
     * the buffer, so the memory stays valid while the tensor exists.
     * @param buffer Buffer with the host memory. Its data() must be aligned to the standard page size, its size()
     * must be a multiple of the standard page size and not smaller than the tensor byte size.
     */
    ZeroHostTensor(const std::shared_ptr<ov::IRemoteContext>& context,
                   const std::shared_ptr<ZeroInitStructsHolder>& init_structs,
                   const ov::element::Type element_type,
                   const ov::Shape& shape,
                   const std::shared_ptr<ov::AlignedBuffer>& buffer,
                   ov::intel_npu::TensorType tensor_type = ov::intel_npu::TensorType::BINDED);

    ~ZeroHostTensor() override = default;

    void* data() override;
    void* data(const ov::element::Type& element_type) override;
    void* data_rw() override;
    void* data_rw(const ov::element::Type& element_type) override;
    const void* data() const override;
    const void* data(const ov::element::Type& element_type) const override;
    const ov::element::Type& get_element_type() const override;

    const ov::Shape& get_shape() const override;

    const ov::Strides& get_strides() const override;

    void set_shape(ov::Shape new_shape) override;

    std::shared_ptr<ZeroRemoteTensor> get_impl() const;

private:
    // Host memory buffer the tensor is created on top of (if any). Declared before _impl, so the memory outlives the
    // level zero import done by _impl.
    std::shared_ptr<ov::AlignedBuffer> _buffer;
    std::shared_ptr<ZeroRemoteTensor> _impl;
};

}  // namespace intel_npu
