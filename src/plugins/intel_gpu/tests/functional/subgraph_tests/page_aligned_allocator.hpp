// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#pragma once

#include <cstddef>
#include <new>

namespace ov::test::gpu {
constexpr size_t kPage = 1 << 16;

// Page-aligned storage owned by the tensor that uses it (and so by the Constant built over that tensor).
struct PageAlignedAllocator {
    void* allocate(size_t bytes, size_t) {
        return ::operator new(bytes, std::align_val_t{kPage});
    }
    void deallocate(void* p, size_t, size_t) noexcept {
        ::operator delete(p, std::align_val_t{kPage});
    }
    bool is_equal(const PageAlignedAllocator&) const {
        return true;
    }
};

}  // namespace ov::test::gpu
