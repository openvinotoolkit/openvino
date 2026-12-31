// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include "openvino/runtime/allocator.hpp"
#include "openvino/runtime/hsm_writer.hpp"
#include "openvino/runtime/tensor.hpp"
#include "openvino/util/memory.hpp"

namespace intel_npu {

namespace utils {

constexpr std::size_t STANDARD_PAGE_SIZE = 4096;

constexpr std::size_t DEFAULT_BATCH_SIZE = 1;
constexpr std::size_t BATCH_AXIS = 0;

/**
 * @brief Batch size value stored by the plugin for a model whose batch is dynamic (e.g. an "ov::Dimension" with bounds)
 * and handled by the plugin. The batch size is known only at inference time in this case. It is also stored in the
 * blob metadata, where the absence of a batch size is encoded as 0.
 */
constexpr std::int64_t DYNAMIC_BATCH_SIZE = -1;

struct AlignedAllocator {
public:
    AlignedAllocator(const size_t align_size) : _align_size(align_size) {}

    void* allocate(const size_t bytes, const size_t /*alignment*/) {
        return ::operator new(bytes, std::align_val_t(_align_size));
    }

    void deallocate(void* handle, const size_t /*bytes*/, const size_t /*alignment*/) noexcept {
        ::operator delete(handle, std::align_val_t(_align_size));
    }

    bool is_equal(const AlignedAllocator&) const {
        return true;
    }

private:
    const size_t _align_size;
};

inline bool memory_and_size_aligned_to_standard_page_size(const void* addr, size_t size) {
    auto addr_int = reinterpret_cast<uintptr_t>(addr);

    // addr is aligned to standard page size
    return (addr_int % STANDARD_PAGE_SIZE == 0) && (size % STANDARD_PAGE_SIZE == 0);
}

inline size_t align_size_to_standard_page_size(size_t size) {
    return (size + utils::STANDARD_PAGE_SIZE - 1) & ~(utils::STANDARD_PAGE_SIZE - 1);
}

inline ov::Tensor allocate_aligned_tensor(size_t blobSize) {
    ov::Allocator customAllocator{utils::AlignedAllocator{utils::STANDARD_PAGE_SIZE}};
    if (blobSize > static_cast<decltype(blobSize)>(std::numeric_limits<std::streamsize>::max())) {
        OPENVINO_THROW("Blob size is too large to be represented on a std::streamsize!");
    }

    return ov::Tensor(ov::element::u8, ov::Shape{blobSize}, customAllocator);
}

inline bool has_only_digits(const std::string_view sv) {
    return !sv.empty() && std::all_of(sv.begin(), sv.end(), [](unsigned char c) {
        return std::isdigit(c);
    });
}

inline std::pair<uint64_t, std::optional<uint32_t>> write_blob(const ov::Tensor& blob,
                                                               const ov::runtime::hsm::SectionSink& sink,
                                                               const bool computeHash = false) {
    const size_t blobSize = blob.get_byte_size();
    if (blobSize > static_cast<size_t>(std::numeric_limits<std::streamsize>::max())) {
        OPENVINO_THROW("Blob size is too large to be represented on a std::streamsize!");
    }
    sink(ov::util::MemoryView(reinterpret_cast<const std::byte*>(blob.data()), blobSize));

    std::optional<uint32_t> blobHash = std::nullopt;
    if (computeHash) {
        blobHash = 1171117u;
        const auto* blobPtr = blob.data<const uint8_t>();
        for (const uint8_t* it = blobPtr; it != blobPtr + blobSize; ++it) {
            blobHash = ((blobHash.value() << 7) + blobHash.value()) + static_cast<uint32_t>(*it);
        }
    }

    size_t sizeWithPadding = utils::align_size_to_standard_page_size(blobSize);
    size_t paddingSize = sizeWithPadding - blobSize;
    if (paddingSize > 0) {
        const std::vector<uint8_t> padding(paddingSize, 0);
        sink(ov::util::as_memory_view(padding));
    }

    return {sizeWithPadding, blobHash};
}

}  // namespace utils

}  // namespace intel_npu
