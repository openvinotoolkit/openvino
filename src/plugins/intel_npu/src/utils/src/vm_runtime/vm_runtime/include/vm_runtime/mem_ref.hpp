// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <iosfwd>
#include <memory>
#include <string>
#include <vector>

#include "openvino/core/except.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/runtime/itensor.hpp"

namespace intel_npu::vm {

// Describes a host or device tensor view passed between the NPU plugin and the VM runtime.
// Layout matches the internal VM MemRef descriptor directly so no per-call C handle wrapping is needed.
struct MemRef {
    enum class DirtyFlag : uint32_t {
        NONE = 0,
        BUFFER_PTR = 0x01,
        OFFSET = 0x02,
        SIZES = 0x04,
        STRIDES = 0x08,
        ALL = 0xFF
    };

    const void* basePtr = nullptr;
    const void* data = nullptr;
    int64_t offset = 0;
    int64_t dimsCount = 0;
    std::vector<int64_t> sizes;
    std::vector<int64_t> strides;
    uint32_t dirtyFlags = static_cast<uint32_t>(DirtyFlag::ALL);

    MemRef() = default;

    explicit MemRef(int64_t dims) {
        OPENVINO_ASSERT(dims >= 0, "MemRef dimsCount must be non-negative, got: ", dims);
        dimsCount = dims;
        sizes.assign(static_cast<size_t>(dims), 0);
        strides.assign(static_cast<size_t>(dims), 0);
    }

    MemRef(const void* basePtr,
           const void* data,
           int64_t offset,
           std::vector<int64_t> sizes,
           std::vector<int64_t> strides,
           int64_t dimsCount)
        : basePtr(basePtr),
          data(data),
          offset(offset),
          dimsCount(dimsCount),
          sizes(std::move(sizes)),
          strides(std::move(strides)) {}

    void setArg(const void* arg);
    void setOffset(int64_t newOffset);
    void setSize(const ov::Shape& shape);
    void setStrides(const ov::Strides& newStrides, int32_t elementSize = 1);
    void set(const void* arg, int64_t newOffset, std::shared_ptr<ov::ITensor> tensor);
    void updateStride();

    bool isDirty() const {
        return dirtyFlags != static_cast<uint32_t>(DirtyFlag::NONE);
    }

    uint32_t getDirtyFlag() const {
        return dirtyFlags;
    }

    void markDirty(DirtyFlag flag) {
        dirtyFlags |= static_cast<uint32_t>(flag);
    }

    void resetDirtyBits() {
        dirtyFlags = static_cast<uint32_t>(DirtyFlag::NONE);
    }

    // Checks whether shape and strides match.
    bool hasSameLayout(const MemRef& other) const;

    friend std::ostream& operator<<(std::ostream& os, const MemRef& memRef);
    std::string toString() const;
};

}  // namespace intel_npu::vm
