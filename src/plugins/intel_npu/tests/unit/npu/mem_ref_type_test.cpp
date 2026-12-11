// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "openvino/runtime/make_tensor.hpp"
#include "vm_runtime/mem_ref.hpp"

namespace {

class NpuMemRefTypeTest : public testing::TestWithParam<ov::element::Type> {};

TEST_P(NpuMemRefTypeTest, SetsContiguousElementStrides) {
    const auto tensor = ov::make_tensor(GetParam(), ov::Shape{2, 3});
    if (GetParam().bitwidth() < 8) {
        EXPECT_THROW(tensor->get_strides(), ov::Exception);
    }

    intel_npu::vm::MemRef memref;
    ASSERT_NO_THROW(memref.set(tensor->data(), 0, tensor));
    EXPECT_EQ(memref.sizes, (std::vector<int64_t>{2, 3}));
    EXPECT_EQ(memref.strides, (std::vector<int64_t>{3, 1}));
    EXPECT_EQ(memref.data, tensor->data());
}

INSTANTIATE_TEST_SUITE_P(HostCompile,
                         NpuMemRefTypeTest,
                         testing::Values(ov::element::u4, ov::element::i4, ov::element::nf4, ov::element::f16));

TEST(NpuMemRefStridedTensorTest, PreservesNonContiguousF16Strides) {
    std::vector<uint16_t> storage(16);
    const auto tensor = ov::make_tensor(ov::element::f16, ov::Shape{2, 3}, storage.data(), ov::Strides{16, 4});
    intel_npu::vm::MemRef memref;
    ASSERT_NO_THROW(memref.set(tensor->data(), 0, tensor));
    EXPECT_EQ(memref.strides, (std::vector<int64_t>{8, 2}));
    EXPECT_EQ(memref.data, storage.data());
}

class NpuMemRefStridedSubByteTest : public testing::TestWithParam<ov::element::Type> {};

TEST_P(NpuMemRefStridedSubByteTest, PreservesNonContiguousSubByteStrides) {
    const auto type = GetParam();
    constexpr size_t row_elements = 16;
    const size_t dense_row_bytes = row_elements * type.bitwidth() / 8;
    const size_t padded_row_bytes = 2 * dense_row_bytes;
    std::vector<uint8_t> storage(2 * padded_row_bytes);

    const auto tensor =
        ov::make_tensor(type, ov::Shape{2, row_elements}, storage.data(), ov::Strides{padded_row_bytes, 1});

    intel_npu::vm::MemRef memref;
    ASSERT_NO_THROW(memref.set(tensor->data(), 0, tensor));
    EXPECT_EQ(memref.sizes, (std::vector<int64_t>{2, static_cast<int64_t>(row_elements)}));
    EXPECT_EQ(memref.strides, (std::vector<int64_t>{static_cast<int64_t>(padded_row_bytes * 8 / type.bitwidth()), 1}));
    EXPECT_EQ(memref.data, storage.data());
}

TEST(NpuMemRefDirtyFlagTest, DefaultDirtyAndMutationTracking) {
    intel_npu::vm::MemRef memref;
    EXPECT_TRUE(memref.isDirty());
    EXPECT_EQ(memref.getDirtyFlag(), static_cast<uint32_t>(intel_npu::vm::MemRef::DirtyFlag::ALL));

    memref.resetDirtyBits();
    EXPECT_FALSE(memref.isDirty());

    int value = 0;
    memref.setArg(&value);
    EXPECT_EQ(memref.getDirtyFlag(), static_cast<uint32_t>(intel_npu::vm::MemRef::DirtyFlag::BUFFER_PTR));
    memref.resetDirtyBits();

    memref.setOffset(4);
    EXPECT_EQ(memref.getDirtyFlag(), static_cast<uint32_t>(intel_npu::vm::MemRef::DirtyFlag::OFFSET));
    memref.resetDirtyBits();

    memref.setSize(ov::Shape{2, 3});
    EXPECT_EQ(memref.getDirtyFlag(), static_cast<uint32_t>(intel_npu::vm::MemRef::DirtyFlag::SIZES));
    memref.resetDirtyBits();

    memref.updateStride();
    EXPECT_EQ(memref.getDirtyFlag(), static_cast<uint32_t>(intel_npu::vm::MemRef::DirtyFlag::STRIDES));
    memref.resetDirtyBits();

    // Re-applying identical values must keep dirtyFlags clean
    memref.setArg(&value);
    memref.setOffset(4);
    memref.setSize(ov::Shape{2, 3});
    memref.updateStride();
    EXPECT_FALSE(memref.isDirty());
}

TEST(NpuMemRefValidationTest, RejectsNegativeDimsCount) {
    EXPECT_THROW(intel_npu::vm::MemRef(-1), ov::Exception);
}

INSTANTIATE_TEST_SUITE_P(HostCompile,
                         NpuMemRefStridedSubByteTest,
                         testing::Values(ov::element::u1,
                                         ov::element::u2,
                                         ov::element::u4,
                                         ov::element::i4,
                                         ov::element::nf4,
                                         ov::element::f4e2m1));

}  // namespace
