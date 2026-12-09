// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "memory_desc/cpu_memory_desc_utils.h"

#include <gtest/gtest.h>

#include <climits>
#include <cstdint>
#include <limits>
#include <tuple>
#include <vector>

#include "memory_desc/cpu_blocked_memory_desc.h"
#include "nodes/common/blocked_desc_creator.h"
#include "openvino/core/partial_shape.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/core/strides.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "openvino/runtime/tensor.hpp"

using namespace ov::intel_cpu;

TEST(GenerateCpuBlockedMemoryDescTest, DenseTensorUsesRowMajorStrides) {
    std::vector<float> buffer(6);
    ov::Tensor tensor(ov::element::f32, ov::Shape{2, 3}, buffer.data());

    const auto desc = MemoryDescUtils::generateCpuBlockedMemoryDesc(ov::get_tensor_impl(tensor));

    EXPECT_EQ(desc->getStrides(), VectorDims({3, 1}));
}

TEST(GenerateCpuBlockedMemoryDescTest, StridedTensorConvertsByteStridesToElementStrides) {
    // Each row holds 3 real floats but is padded to 4 floats (16 bytes).
    std::vector<float> buffer(2 * 4);
    ov::Tensor tensor(ov::element::f32, ov::Shape{2, 3}, buffer.data(), ov::Strides{16, 4});

    const auto desc = MemoryDescUtils::generateCpuBlockedMemoryDesc(ov::get_tensor_impl(tensor));

    EXPECT_EQ(desc->getStrides(), VectorDims({4, 1}));
}

TEST(GenerateCpuBlockedMemoryDescTest, StridedTensorAvoidsOverflowConvertingLargeByteStrides) {
    constexpr auto shift = std::numeric_limits<size_t>::digits - 3;
    std::vector<float> buffer(2);
    const ov::Strides huge_byte_strides{size_t{1} << shift, sizeof(float)};
    ov::Tensor tensor(ov::element::f32, ov::Shape{2, 1}, buffer.data(), huge_byte_strides);

    const auto desc = MemoryDescUtils::generateCpuBlockedMemoryDesc(ov::get_tensor_impl(tensor));

    EXPECT_EQ(desc->getStrides(), VectorDims({size_t{1} << (shift - 2), 1}));
}

TEST(GenerateCpuBlockedMemoryDescTest, NonUnitInnermostStrideIsPreservedForByteGranularType) {
    // Every other f16 element is used: innermost element stride is 2, not 1.
    std::vector<uint16_t> buffer(2 * 8);
    ov::Tensor tensor(ov::element::f16, ov::Shape{2, 3}, buffer.data(), ov::Strides{16, 4});

    const auto desc = MemoryDescUtils::generateCpuBlockedMemoryDesc(ov::get_tensor_impl(tensor));

    EXPECT_EQ(desc->getStrides(), VectorDims({8, 2}));
}

TEST(GenerateCpuBlockedMemoryDescTest, DenseSubByteTensorUsesRowMajorStrides) {
    // u4: 100 elements per row, byte-aligned (100 * 4 bits == 50 bytes).
    std::vector<uint8_t> buffer(2 * 50);
    ov::Tensor tensor(ov::element::u4, ov::Shape{2, 100}, buffer.data());

    const auto desc = MemoryDescUtils::generateCpuBlockedMemoryDesc(ov::get_tensor_impl(tensor));

    EXPECT_EQ(desc->getStrides(), VectorDims({100, 1}));
}

TEST(GenerateCpuBlockedMemoryDescTest, StridedSubByteTensorConvertsByteStridesToElementStrides) {
    // u4: 100 real elements (50 bytes) per row, padded to 64 bytes per row.
    std::vector<uint8_t> buffer(2 * 64);
    ov::Tensor tensor(ov::element::u4, ov::Shape{2, 100}, buffer.data(), ov::Strides{64, 1});

    const auto desc = MemoryDescUtils::generateCpuBlockedMemoryDesc(ov::get_tensor_impl(tensor));

    // 64 bytes == 128 u4 elements per row.
    EXPECT_EQ(desc->getStrides(), VectorDims({128, 1}));
}

TEST(GenerateCpuBlockedMemoryDescTest, UnalignedSubByteShapeFallsBackToRowMajorStrides) {
    // u4 with an odd last-dimension count (3 * 4 bits == 12 bits) is not byte-aligned, so byte
    // strides are not representable and dense element strides are used instead.
    std::vector<uint8_t> buffer(3);
    ov::Tensor tensor(ov::element::u4, ov::Shape{2, 3}, buffer.data());

    const auto desc = MemoryDescUtils::generateCpuBlockedMemoryDesc(ov::get_tensor_impl(tensor));

    EXPECT_EQ(desc->getStrides(), VectorDims({3, 1}));
}

class GenerateCpuBlockedMemoryDescSubByteTest : public ::testing::TestWithParam<ov::element::Type> {
protected:
    static constexpr size_t cols = 16;

    size_t row_bytes() const {
        return cols * GetParam().bitwidth() / CHAR_BIT;
    }
};

TEST_P(GenerateCpuBlockedMemoryDescSubByteTest, DenseTensorUsesRowMajorStrides) {
    std::vector<uint8_t> buffer(2 * row_bytes());
    ov::Tensor tensor(GetParam(), ov::Shape{2, cols}, buffer.data());

    const auto desc = MemoryDescUtils::generateCpuBlockedMemoryDesc(ov::get_tensor_impl(tensor));

    EXPECT_EQ(desc->getStrides(), VectorDims({cols, 1}));
}

TEST_P(GenerateCpuBlockedMemoryDescSubByteTest, PaddedTensorConvertsByteStridesToElementStrides) {
    const auto padded_row_bytes = 2 * row_bytes();
    std::vector<uint8_t> buffer(2 * padded_row_bytes);
    ov::Tensor tensor(GetParam(), ov::Shape{2, cols}, buffer.data(), ov::Strides{padded_row_bytes, 1});

    const auto desc = MemoryDescUtils::generateCpuBlockedMemoryDesc(ov::get_tensor_impl(tensor));

    EXPECT_EQ(desc->getStrides(), VectorDims({2 * cols, 1}));
}

TEST_P(GenerateCpuBlockedMemoryDescSubByteTest, RoiTensorKeepsRowStrideOfParent) {
    std::vector<uint8_t> buffer(4 * row_bytes());
    ov::Tensor parent(GetParam(), ov::Shape{4, cols}, buffer.data());
    ov::Tensor roi(parent, ov::Coordinate{1, 0}, ov::Coordinate{3, cols});

    const auto desc = MemoryDescUtils::generateCpuBlockedMemoryDesc(ov::get_tensor_impl(roi));

    EXPECT_EQ(desc->getShape().getStaticDims(), VectorDims({2, cols}));
    EXPECT_EQ(desc->getStrides(), VectorDims({cols, 1}));
}

TEST_P(GenerateCpuBlockedMemoryDescSubByteTest, OneDimensionalTensorHasUnitStride) {
    std::vector<uint8_t> buffer(row_bytes());
    ov::Tensor tensor(GetParam(), ov::Shape{cols}, buffer.data());

    const auto desc = MemoryDescUtils::generateCpuBlockedMemoryDesc(ov::get_tensor_impl(tensor));

    EXPECT_EQ(desc->getStrides(), VectorDims({1}));
}

TEST_P(GenerateCpuBlockedMemoryDescSubByteTest, ZeroSizedTensorKeepsShape) {
    ov::Tensor tensor(GetParam(), ov::Shape{0, cols});

    CpuBlockedMemoryDescPtr desc;
    ASSERT_NO_THROW(desc = MemoryDescUtils::generateCpuBlockedMemoryDesc(ov::get_tensor_impl(tensor)));
    EXPECT_EQ(desc->getShape().getStaticDims(), VectorDims({0, cols}));
}

INSTANTIATE_TEST_SUITE_P(SubByteTypes,
                         GenerateCpuBlockedMemoryDescSubByteTest,
                         ::testing::Values(ov::element::u1,
                                           ov::element::u2,
                                           ov::element::u4,
                                           ov::element::i4,
                                           ov::element::nf4,
                                           ov::element::f4e2m1),
                         [](const ::testing::TestParamInfo<ov::element::Type>& info) {
                             return info.param.get_type_name();
                         });

TEST(GenerateCpuBlockedMemoryDescTest, NonByteAlignedBitWidthFallsBackToRowMajorStrides) {
    // u3 values straddle byte boundaries, so byte strides are not representable.
    std::vector<uint8_t> buffer(6);
    ov::Tensor tensor(ov::element::u3, ov::Shape{2, 8}, buffer.data());

    const auto desc = MemoryDescUtils::generateCpuBlockedMemoryDesc(ov::get_tensor_impl(tensor));

    EXPECT_EQ(desc->getStrides(), VectorDims({8, 1}));
}

TEST(CpuBlockedMemoryDescTest, SubByteMemSizeIsBitPacked) {
    for (const auto& [type, dims, bytes] : {std::tuple{ov::element::u1, VectorDims{2, 8}, size_t{2}},
                                            std::tuple{ov::element::u1, VectorDims{3, 5}, size_t{2}},
                                            std::tuple{ov::element::u2, VectorDims{2, 8}, size_t{4}},
                                            std::tuple{ov::element::u4, VectorDims{2, 8}, size_t{8}}}) {
        SCOPED_TRACE(type.get_type_name());
        EXPECT_EQ(CpuBlockedMemoryDesc(type, Shape{dims}).getCurrentMemSize(), bytes);
    }
}

TEST(CpuBlockedMemoryDescTest, U1NspcDescriptorPacksWholeBytesPerPixel) {
    const auto& nspcCreator = BlockedDescCreator::getCommonCreators().at(LayoutType::nspc);
    for (const size_t channels : {1UL, 3UL, 5UL, 8UL, 12UL, 33UL}) {
        SCOPED_TRACE(channels);
        const size_t pixels = 1 * 256;
        const auto desc = nspcCreator->createDesc(ov::element::u1, Shape{VectorDims{1, channels, 1, 256}});
        EXPECT_EQ(desc.getCurrentMemSize(), pixels * ((channels + 7) / 8));
        EXPECT_EQ(desc.getStrides().at(2), (channels + 7) / 8 * 8);
    }
}

TEST(CpuBlockedMemoryDescTest, U1NspcChannelPaddingSurvivesCloneWithNewDims) {
    const auto& nspcCreator = BlockedDescCreator::getCommonCreators().at(LayoutType::nspc);
    const auto desc = nspcCreator->createDesc(ov::element::u1, Shape{ov::PartialShape{1, 5, -1, -1}});
    const auto cloned = desc.cloneWithNewDims({1, 5, 1, 16});

    EXPECT_EQ(cloned->getCurrentMemSize(), 16U);
    EXPECT_EQ(cloned->as<CpuBlockedMemoryDesc>()->getStrides().at(2), 8U);
}
