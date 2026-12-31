// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/runtime/iremote_context.hpp"

#include "openvino/core/memory_util.hpp"
#include "openvino/runtime/make_tensor.hpp"

ov::SoPtr<ov::ITensor> ov::IRemoteContext::create_host_tensor(const ov::element::Type type, const ov::Shape& shape) {
    return ov::SoPtr<ov::ITensor>(ov::make_tensor(type, shape), nullptr);
}

ov::SoPtr<ov::ITensor> ov::IRemoteContext::create_host_tensor(const ov::element::Type type,
                                                              const ov::Shape& shape,
                                                              void* host_ptr,
                                                              const size_t size) {
    OPENVINO_ASSERT(host_ptr != nullptr, "Host memory pointer must not be null");
    const auto byte_size = ov::util::get_memory_size_safe(type, shape);
    OPENVINO_ASSERT(byte_size, "Cannot compute memory size for type: ", type, " and shape: ", shape);
    OPENVINO_ASSERT(size >= *byte_size,
                    "Host memory size (",
                    size,
                    " bytes) is smaller than the tensor size (",
                    *byte_size,
                    " bytes) for type: ",
                    type,
                    " and shape: ",
                    shape);
    return ov::SoPtr<ov::ITensor>(ov::make_tensor(type, shape, host_ptr), nullptr);
}
