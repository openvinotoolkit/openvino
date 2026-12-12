// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <sstream>

#include "intel_npu/utils/zero/zero_utils.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/memory_util.hpp"
#include "vm_runtime/mem_ref.hpp"

namespace intel_npu::vm {

void MemRef::setArg(const void* arg) {
    if (basePtr != arg || data != arg) {
        markDirty(DirtyFlag::BUFFER_PTR);
    }
    basePtr = data = arg;
}

void MemRef::setOffset(int64_t newOffset) {
    if (offset != newOffset) {
        markDirty(DirtyFlag::OFFSET);
    }
    offset = newOffset;
}

void MemRef::setSize(const ov::Shape& shape) {
    // Note: check difference between shape from compiler and shape from IR.
    if (dimsCount == 0) {
        if (!sizes.empty() || !strides.empty() || dimsCount != static_cast<int64_t>(shape.size())) {
            markDirty(DirtyFlag::SIZES);
        }
        dimsCount = static_cast<int64_t>(shape.size());
        sizes.resize(shape.size());
        strides.resize(shape.size());
    } else if (dimsCount != static_cast<int64_t>(shape.size())) {
        OPENVINO_THROW("Dimension count mismatch. Current dimension count: ",
                       dimsCount,
                       ", new dimension count: ",
                       shape.size());
    }

    for (int64_t dimIndex = 0; dimIndex < dimsCount; ++dimIndex) {
        const auto size = static_cast<int64_t>(shape[dimIndex]);
        if (sizes[dimIndex] != size) {
            markDirty(DirtyFlag::SIZES);
        }
        sizes[dimIndex] = size;
    }
}

void MemRef::setStrides(const ov::Strides& newStrides, int32_t elementSize) {
    if (dimsCount == 0 && !newStrides.empty()) {
        OPENVINO_THROW("Dimension count is zero, shall call setSize before setStrides");
    } else if (dimsCount != static_cast<int64_t>(newStrides.size())) {
        OPENVINO_THROW("Dimension count mismatch. Current dimension count: ",
                       dimsCount,
                       ", new dimension count: ",
                       newStrides.size());
    }

    for (int64_t dimIndex = 0; dimIndex < dimsCount; ++dimIndex) {
        const auto stride = static_cast<int64_t>(newStrides[dimIndex] / elementSize);
        if (strides[dimIndex] != stride) {
            markDirty(DirtyFlag::STRIDES);
        }
        strides[dimIndex] = stride;
    }
}

void MemRef::set(const void* arg, int64_t newOffset, std::shared_ptr<ov::ITensor> tensor) {
    setArg(arg);
    setOffset(newOffset);
    setSize(tensor->get_shape());
    if (!ov::util::can_compute_byte_strides(tensor->get_element_type(), tensor->get_shape())) {
        // Byte strides are not representable for this type/shape (e.g. an unaligned sub-byte row) -
        // fall back to shape-derived contiguous element strides.
        updateStride();
        return;
    }
    setStrides(zeroUtils::byte_strides_to_element_strides(tensor->get_strides(), tensor->get_element_type()), 1);
}

void MemRef::updateStride() {
    // Note: NCHW layout style
    uint64_t stride = 1;
    for (int64_t dimIndex = dimsCount - 1; dimIndex >= 0; --dimIndex) {
        if (strides[dimIndex] != static_cast<int64_t>(stride)) {
            markDirty(DirtyFlag::STRIDES);
        }
        strides[dimIndex] = stride;
        stride *= sizes[dimIndex];
    }
}

bool MemRef::hasSameLayout(const MemRef& other) const {
    if (other.dimsCount != dimsCount || sizes.size() != other.sizes.size() || strides.size() != other.strides.size()) {
        return false;
    }
    const auto rank = static_cast<size_t>(dimsCount);
    if (other.sizes.size() != rank || other.strides.size() != rank) {
        return false;
    }
    for (size_t i = 0; i < rank; ++i) {
        if (sizes[i] != other.sizes[i] || strides[i] != other.strides[i]) {
            return false;
        }
    }
    return true;
}

std::ostream& operator<<(std::ostream& os, const MemRef& memRef) {
    os << "BasePtr: " << memRef.basePtr << ", Data: " << memRef.data << ", Offset: " << memRef.offset << ", Sizes: [";
    for (int64_t size : memRef.sizes) {
        os << size << " ";
    }
    os << "], Strides: [";
    for (int64_t stride : memRef.strides) {
        os << stride << " ";
    }
    os << "]";

    return os;
}

std::string MemRef::toString() const {
    std::stringstream stream;
    stream << *this;
    return stream.str();
}

}  // namespace intel_npu::vm
