// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>
#include <nodes/concat.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ConcatNodeTest {
namespace {

using ov::intel_cpu::node::Concat;

constexpr size_t kGuardBytes = 16;
constexpr uint8_t kSentinel = 0xAA;

void verifyCopyData(size_t size, size_t l1Size, size_t srcOffset, size_t dstOffset) {
    // Allocate enough space so we can align a base pointer to 4 bytes,
    // keep kGuardBytes before and after the target region, and apply offset in [0, 3].
    const size_t alignmentPad = sizeof(uint32_t);
    const size_t totalBufSize = alignmentPad + kGuardBytes + srcOffset + size + kGuardBytes + sizeof(uint32_t);
    const size_t totalDstSize = alignmentPad + kGuardBytes + dstOffset + size + kGuardBytes + sizeof(uint32_t);

    std::vector<uint8_t> srcBuf(totalBufSize, kSentinel);
    std::vector<uint8_t> dstBuf(totalDstSize, kSentinel);

    auto alignUp4 = [](uint8_t* ptr) -> uint8_t* {
        const auto addr = reinterpret_cast<uintptr_t>(ptr);
        const auto rem = addr % sizeof(uint32_t);
        return rem == 0 ? ptr : ptr + (sizeof(uint32_t) - rem);
    };

    uint8_t* srcBase = alignUp4(srcBuf.data()) + kGuardBytes;
    uint8_t* dstBase = alignUp4(dstBuf.data()) + kGuardBytes;

    uint8_t* srcPtr = srcBase + srcOffset;
    uint8_t* dstPtr = dstBase + dstOffset;

    for (size_t i = 0; i < size; ++i) {
        srcPtr[i] = static_cast<uint8_t>((i * 37 + 13) & 0xFF);
    }

    Concat::copyData(srcPtr, dstPtr, size, l1Size);

    for (size_t i = 0; i < size; ++i) {
        ASSERT_EQ(dstPtr[i], srcPtr[i]) << "Mismatch at byte " << i << " (size=" << size << ", l1Size=" << l1Size
                                        << ", srcOffset=" << srcOffset << ", dstOffset=" << dstOffset << ")";
    }

    // Verify guard bytes before and after dstPtr were not overwritten.
    const auto dstStartIdx = static_cast<size_t>(dstPtr - dstBuf.data());
    for (size_t i = 0; i < dstStartIdx; ++i) {
        ASSERT_EQ(dstBuf[i], kSentinel) << "Underwrite before dst at index " << i << " (size=" << size
                                        << ", l1Size=" << l1Size << ", dstOffset=" << dstOffset << ")";
    }
    for (size_t i = dstStartIdx + size; i < dstBuf.size(); ++i) {
        ASSERT_EQ(dstBuf[i], kSentinel) << "Overwrite after dst at index " << i << " (size=" << size
                                        << ", l1Size=" << l1Size << ", dstOffset=" << dstOffset << ")";
    }
}

}  // namespace

TEST(ConcatNodeTest, CopyDataHandlesZeroL1SizeWithoutUnderflow) {
    const std::vector<size_t> sizes = {0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 32, 64, 128, 1024};
    for (size_t size : sizes) {
        for (size_t srcOffset = 0; srcOffset < sizeof(uint32_t); ++srcOffset) {
            for (size_t dstOffset = 0; dstOffset < sizeof(uint32_t); ++dstOffset) {
                verifyCopyData(size, 0, srcOffset, dstOffset);
            }
        }
    }
}

TEST(ConcatNodeTest, CopyDataHandlesSubUint32SizesWithSmallL1Size) {
    const std::vector<size_t> l1Sizes = {0, 1, 2, 3};
    const std::vector<size_t> sizes = {0, 1, 2, 3};
    for (size_t l1Size : l1Sizes) {
        for (size_t size : sizes) {
            for (size_t srcOffset = 0; srcOffset < sizeof(uint32_t); ++srcOffset) {
                for (size_t dstOffset = 0; dstOffset < sizeof(uint32_t); ++dstOffset) {
                    verifyCopyData(size, l1Size, srcOffset, dstOffset);
                }
            }
        }
    }
}

TEST(ConcatNodeTest, CopyDataHandlesSizesUpToL1Size) {
    constexpr size_t l1Size = 64;
    const std::vector<size_t> sizes = {0, 1, 2, 3, 4, 15, 16, 31, 63, 64};
    for (size_t size : sizes) {
        for (size_t srcOffset = 0; srcOffset < sizeof(uint32_t); ++srcOffset) {
            for (size_t dstOffset = 0; dstOffset < sizeof(uint32_t); ++dstOffset) {
                verifyCopyData(size, l1Size, srcOffset, dstOffset);
            }
        }
    }
}

TEST(ConcatNodeTest, CopyDataHandlesSizesAboveL1SizeAcrossAlignments) {
    struct TestCase {
        size_t l1Size;
        std::vector<size_t> sizes;
    };
    const std::vector<TestCase> testCases = {
        {1, {4, 5, 6, 7, 8}},
        {16, {17, 18, 19, 20, 21, 22, 23, 24, 31, 32, 33, 63, 64, 65, 257, 1024}},
    };
    for (const auto& testCase : testCases) {
        for (size_t size : testCase.sizes) {
            for (size_t srcOffset = 0; srcOffset < sizeof(uint32_t); ++srcOffset) {
                for (size_t dstOffset = 0; dstOffset < sizeof(uint32_t); ++dstOffset) {
                    verifyCopyData(size, testCase.l1Size, srcOffset, dstOffset);
                }
            }
        }
    }
}

}  // namespace ConcatNodeTest
