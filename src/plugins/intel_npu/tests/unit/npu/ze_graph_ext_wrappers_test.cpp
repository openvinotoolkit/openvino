// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "ze_graph_ext_wrappers.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

#include "common_test_utils/test_assertions.hpp"
#include "intel_npu/utils/zero/zero_types.hpp"

namespace {

constexpr uint32_t kArgumentIndex = 7;

ze_graph_argument_properties_3_t makeArgument(uint32_t dimsCount) {
    ze_graph_argument_properties_3_t arg = {};
    arg.stype = ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTIES_3;
    arg.type = ZE_GRAPH_ARGUMENT_TYPE_INPUT;
    arg.devicePrecision = ZE_GRAPH_ARGUMENT_PRECISION_FP32;
    arg.dims_count = dimsCount;
    std::strncpy(arg.name, "input", sizeof(arg.name) - 1);
    std::strncpy(arg.debug_friendly_name, "input_node", sizeof(arg.debug_friendly_name) - 1);

    const uint32_t initializedDims = std::min<uint32_t>(dimsCount, ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE);
    for (uint32_t dim = 0; dim < initializedDims; ++dim) {
        arg.dims[dim] = dim == 0 ? 4 : 32;
    }

    return arg;
}

ze_graph_argument_metadata_t makeMetadata(uint32_t shapeSize) {
    ze_graph_argument_metadata_t metadata = {};
    metadata.stype = ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_METADATA;
    metadata.type = ZE_GRAPH_ARGUMENT_TYPE_INPUT;
    metadata.shape_size = shapeSize;

    const uint32_t initializedDims = std::min<uint32_t>(shapeSize, ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE_8);
    for (uint32_t dim = 0; dim < initializedDims; ++dim) {
        metadata.shape[dim] = dim == 0 ? 4 : 32;
    }

    return metadata;
}

}  // namespace

TEST(ZeGraphExtWrappersTest, RejectsMetadataRankGreaterThanArgumentRank) {
    constexpr uint32_t argRank = 1;
    constexpr uint32_t metadataRank = 2;
    auto arg = makeArgument(argRank);
    auto metadata = makeMetadata(metadataRank);
    metadata.shape[1] = std::numeric_limits<uint64_t>::max();

    OV_EXPECT_THROW_HAS_SUBSTRING(
        intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, arg, metadata),
        ov::Exception,
        "metadata shape_size " + std::to_string(metadataRank) + " does not match the rank " + std::to_string(argRank));
}

TEST(ZeGraphExtWrappersTest, RejectsArgumentRankAboveAbiLimit) {
    const uint32_t aboveAbiLimit = ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE + 1;
    auto arg = makeArgument(aboveAbiLimit);

    OV_EXPECT_THROW_HAS_SUBSTRING(intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, arg, std::nullopt),
                                  ov::Exception,
                                  "dims_count " + std::to_string(aboveAbiLimit) + " exceeds ABI limit " +
                                      std::to_string(ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE));
}

TEST(ZeGraphExtWrappersTest, RejectsMetadataRankAboveAbiLimit) {
    const uint32_t aboveAbiLimit = ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE_8 + 1;
    auto arg = makeArgument(1);
    auto metadata = makeMetadata(aboveAbiLimit);

    OV_EXPECT_THROW_HAS_SUBSTRING(intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, arg, metadata),
                                  ov::Exception,
                                  "metadata shape_size " + std::to_string(aboveAbiLimit) + " exceeds ABI limit " +
                                      std::to_string(ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE_8));
}

TEST(ZeGraphExtWrappersTest, AcceptsMatchingDynamicMetadataRank) {
    auto arg = makeArgument(2);
    auto metadata = makeMetadata(2);
    metadata.shape[1] = std::numeric_limits<uint64_t>::max();

    const auto descriptor = intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, arg, metadata);

    EXPECT_EQ(descriptor.indexUsedByDriver, kArgumentIndex);
    ASSERT_TRUE(descriptor.shapeFromIRModel.has_value());
    EXPECT_EQ(descriptor.shapeFromCompiler, ov::PartialShape({4, 32}));
    EXPECT_EQ(*descriptor.shapeFromIRModel, ov::PartialShape({4, ov::Dimension(1, 32)}));
}

TEST(ZeGraphExtWrappersTest, DecodesUnboundedDimensionAsFullyDynamic) {
    auto arg = makeArgument(2);
    arg.dims[1] = 0;
    auto metadata = makeMetadata(2);
    metadata.shape[1] = std::numeric_limits<uint64_t>::max();

    const auto descriptor = intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, arg, metadata);

    ASSERT_TRUE(descriptor.shapeFromIRModel.has_value());
    EXPECT_EQ(descriptor.shapeFromCompiler, ov::PartialShape({4, 0}));
    EXPECT_EQ(*descriptor.shapeFromIRModel, ov::PartialShape({4, ov::Dimension::dynamic()}));
    EXPECT_TRUE(descriptor.shapeFromIRModel->compatible(ov::PartialShape({4, 4096})));
}

TEST(ZeGraphExtWrappersTest, KeepsStaticZeroDimension) {
    auto arg = makeArgument(2);
    arg.dims[1] = 0;
    auto metadata = makeMetadata(2);
    metadata.shape[1] = 0;

    const auto descriptor = intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, arg, metadata);

    ASSERT_TRUE(descriptor.shapeFromIRModel.has_value());
    EXPECT_EQ(*descriptor.shapeFromIRModel, ov::PartialShape({4, 0}));
}

TEST(ZeGraphExtWrappersTest, AcceptsPluginBatchingMetadata) {
    auto arg = makeArgument(2);
    arg.dims[0] = 1;
    auto metadata = makeMetadata(2);
    metadata.shape[0] = 4;

    const auto descriptor = intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, arg, metadata);

    EXPECT_EQ(descriptor.shapeFromCompiler, ov::PartialShape({1, 32}));
    ASSERT_TRUE(descriptor.shapeFromIRModel.has_value());
    EXPECT_EQ(*descriptor.shapeFromIRModel, ov::PartialShape({4, 32}));
}

TEST(ZeGraphExtWrappersTest, RejectsUndersizedPluginBatchingMetadata) {
    auto arg = makeArgument(2);
    arg.dims[0] = 1;
    auto metadata = makeMetadata(2);
    metadata.shape[0] = 0;

    OV_EXPECT_THROW_HAS_SUBSTRING(intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, arg, metadata),
                                  ov::Exception,
                                  "static metadata dimension 0 value 0 does not match driver argument dimension 1");
}

TEST(ZeGraphExtWrappersTest, RejectsStaticMetadataDriverSpanMismatch) {
    // Same rank on both sides, but the static metadata shape ([1]) undersizes the real
    // driver argument span ([1024]); a naive tensor sized from metadata alone would let the
    // driver write/read out of bounds relative to the (smaller) OpenVINO-visible allocation.
    auto arg = makeArgument(1);
    arg.dims[0] = 1024;
    auto metadata = makeMetadata(1);
    metadata.shape[0] = 1;

    OV_EXPECT_THROW_HAS_SUBSTRING(intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, arg, metadata),
                                  ov::Exception,
                                  "static metadata dimension 0 value 1 does not match driver argument dimension 1024");
}

TEST(ZeGraphExtWrappersTest, RejectsCompilerAndIrRankMismatchZeroRank) {
    // Compiler shape rank 0 (empty shapeFromCompiler) paired with a one-axis dynamic IR shape:
    // without the rank-equality guard, indexing shapeFromCompiler[0] to resolve the dynamic
    // upper bound would read out of bounds of the empty vector.
    auto arg = makeArgument(0);
    auto metadata = makeMetadata(1);
    metadata.shape[0] = std::numeric_limits<uint64_t>::max();

    OV_EXPECT_THROW_HAS_SUBSTRING(intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, arg, metadata),
                                  ov::Exception,
                                  "metadata shape_size 1 does not match the rank 0");
}

TEST(ZeGraphExtWrappersTest, RejectsUnterminatedName) {
    // A compromised driver/parser can fill arg.name with exactly ZE_MAX_GRAPH_ARGUMENT_NAME
    // non-NUL bytes; constructing a std::string from it would scan past the buffer.
    auto arg = makeArgument(0);
    std::memset(arg.name, 'A', sizeof(arg.name));

    OV_EXPECT_THROW_HAS_SUBSTRING(intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, arg, std::nullopt),
                                  ov::Exception,
                                  "name is not NUL-terminated");
}

TEST(ZeGraphExtWrappersTest, RejectsUnterminatedDebugFriendlyName) {
    auto arg = makeArgument(0);
    std::memset(arg.debug_friendly_name, 'A', sizeof(arg.debug_friendly_name));

    OV_EXPECT_THROW_HAS_SUBSTRING(intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, arg, std::nullopt),
                                  ov::Exception,
                                  "debug_friendly_name is not NUL-terminated");
}

TEST(ZeGraphExtWrappersTest, RejectsUnterminatedAssociatedTensorName) {
    auto arg = makeArgument(0);
    arg.associated_tensor_names_count = 1;
    std::memset(arg.associated_tensor_names[0], 'A', sizeof(arg.associated_tensor_names[0]));

    OV_EXPECT_THROW_HAS_SUBSTRING(intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, arg, std::nullopt),
                                  ov::Exception,
                                  "associated_tensor_names is not NUL-terminated");
}

TEST(ZeGraphExtWrappersTest, RejectsAssociatedTensorNamesCountAboveAbiLimit) {
    auto arg = makeArgument(0);
    const auto aboveAbiLimit = ZE_MAX_GRAPH_TENSOR_NAMES_SIZE + 1;
    arg.associated_tensor_names_count = aboveAbiLimit;

    OV_EXPECT_THROW_HAS_SUBSTRING(intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, arg, std::nullopt),
                                  ov::Exception,
                                  "associated_tensor_names_count " + std::to_string(aboveAbiLimit) +
                                      " exceeds ABI limit " + std::to_string(ZE_MAX_GRAPH_TENSOR_NAMES_SIZE));
}

TEST(ZeGraphExtWrappersTest, AcceptsFullCapacityNameWithTrailingNul) {
    // Negative control from the report: 255 non-NUL bytes followed by the parser-initialized
    // final NUL byte is a legitimate full-length terminated name and must still be accepted.
    auto arg = makeArgument(0);
    std::memset(arg.name, 'A', sizeof(arg.name) - 1);
    arg.name[sizeof(arg.name) - 1] = '\0';

    const auto descriptor = intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, arg, std::nullopt);
    EXPECT_EQ(descriptor.nameFromCompiler.size(), sizeof(arg.name) - 1);
}

namespace {

constexpr uint32_t kMaxRank = ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE_8;

// The dimensions past the rank are zeros, as the drivers report them
ze_graph_argument_properties_4_t makeArgument4(uint32_t rank) {
    ze_graph_argument_properties_4_t arg = {};
    arg.stype = ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTIES_4;
    arg.type = ZE_GRAPH_ARGUMENT_TYPE_INPUT;
    arg.precision = ZE_GRAPH_ARGUMENT_PRECISION_FP32;
    for (uint32_t dim = 0; dim < rank; ++dim) {
        arg.dims[dim] = dim + 1;
    }
    return arg;
}

// Static IR shape equal to the leading dimensions of `arg`
std::vector<uint64_t> makeIrShape4(const ze_graph_argument_properties_4_t& arg, uint32_t rank) {
    return std::vector<uint64_t>(std::begin(arg.dims), std::begin(arg.dims) + rank);
}

ze_graph_argument_metadata_t makeMetadata4(const std::vector<uint64_t>& irShape) {
    ze_graph_argument_metadata_t metadata = {};
    metadata.stype = ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_METADATA;
    metadata.shape_size = static_cast<uint32_t>(irShape.size());
    std::copy(irShape.begin(), irShape.end(), std::begin(metadata.shape));
    return metadata;
}

intel_npu::IODescriptor createDescriptor4(const ze_graph_argument_properties_4_t& arg,
                                          const std::optional<std::vector<uint64_t>>& irShape) {
    std::optional<ze_graph_argument_metadata_t> metadata;
    if (irShape.has_value()) {
        metadata = makeMetadata4(*irShape);
    }

    return intel_npu::createIODescriptorFromLevelZero(kArgumentIndex,
                                                      arg,
                                                      "input",
                                                      "input_node",
                                                      {},
                                                      metadata);
}

intel_npu::IODescriptor createDescriptor4WithGraphShape(const ze_graph_argument_properties_4_t& arg,
                                                        const ze_graph_argument_shape_t& graphShape) {
    return intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, arg, graphShape, "input", "input_node", {});
}

intel_npu::IODescriptor createDescriptor4WithGraphShape(const ze_graph_argument_properties_4_t& arg,
                                                        uint32_t reportedRank,
                                                        const std::optional<std::vector<uint64_t>>& irShape =
                                                            std::nullopt) {
    ze_graph_argument_shape_t graphShape = {};
    graphShape.stype = ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_SHAPE;
    graphShape.dims_count = reportedRank;
    if (irShape.has_value()) {
        graphShape.flags = ZE_GRAPH_ARGUMENT_SHAPE_FLAG_IR_SHAPE;
        graphShape.shape_size = static_cast<uint32_t>(irShape->size());
        std::copy(irShape->begin(), irShape->end(), std::begin(graphShape.shape));
    }

    return createDescriptor4WithGraphShape(arg, graphShape);
}

}  // namespace

TEST(ZeGraphExtWrappersTest, Properties4ReportsFullAbiRank) {
    const auto arg = makeArgument4(kMaxRank);

    const auto descriptor = createDescriptor4(arg, makeIrShape4(arg, kMaxRank));

    EXPECT_EQ(descriptor.shapeFromCompiler, ov::PartialShape({1, 2, 3, 4, 5, 6, 7, 8}));
    EXPECT_EQ(descriptor.indexUsedByDriver, kArgumentIndex);
}

TEST(ZeGraphExtWrappersTest, Properties4ReadsPrecisionAndNames) {
    auto arg = makeArgument4(2);
    arg.precision = ZE_GRAPH_ARGUMENT_PRECISION_INT8;

    const auto descriptor = intel_npu::createIODescriptorFromLevelZero(kArgumentIndex,
                                                                       arg,
                                                                       "input",
                                                                       "input_node",
                                                                       {"a", "b"},
                                                                       std::optional<ze_graph_argument_metadata_t>{
                                                                           makeMetadata4(makeIrShape4(arg, 2))});

    EXPECT_EQ(descriptor.precision, ov::element::i8);
    EXPECT_EQ(descriptor.nameFromCompiler, "input");
    EXPECT_EQ(descriptor.nodeFriendlyName, "input_node");
    EXPECT_EQ(descriptor.outputTensorNames, (std::unordered_set<std::string>{"a", "b"}));
}

TEST(ZeGraphExtWrappersTest, Properties4TakesRankFromIrShape) {
    const auto arg = makeArgument4(2);

    const auto descriptor = createDescriptor4(arg, makeIrShape4(arg, 2));

    EXPECT_EQ(descriptor.shapeFromCompiler, ov::PartialShape({1, 2}));
    ASSERT_TRUE(descriptor.shapeFromIRModel.has_value());
    EXPECT_EQ(*descriptor.shapeFromIRModel, ov::PartialShape({1, 2}));
}

TEST(ZeGraphExtWrappersTest, Properties4KeepsDimensionsOfOneInsideIrShapeRank) {
    auto arg = makeArgument4(0);
    std::fill_n(std::begin(arg.dims), 3, 1);
    const auto scalar = makeArgument4(0);

    EXPECT_EQ(createDescriptor4(arg, makeIrShape4(arg, 3)).shapeFromCompiler, ov::PartialShape({1, 1, 1}));
    EXPECT_EQ(createDescriptor4(scalar, makeIrShape4(scalar, 0)).shapeFromCompiler, ov::PartialShape{});
}

TEST(ZeGraphExtWrappersTest, Properties4KeepsTrailingUnboundedDimensionOfIrShape) {
    // An unbounded dynamic dimension is reported with 0, like the unused dimensions
    auto arg = makeArgument4(2);
    arg.dims[1] = 0;
    auto irShape = makeIrShape4(arg, 2);
    irShape[1] = std::numeric_limits<uint64_t>::max();

    const auto descriptor = createDescriptor4(arg, irShape);

    EXPECT_EQ(descriptor.shapeFromCompiler, ov::PartialShape({1, 0}));
    ASSERT_TRUE(descriptor.shapeFromIRModel.has_value());
    EXPECT_EQ(*descriptor.shapeFromIRModel, ov::PartialShape({1, ov::Dimension::dynamic()}));
}

TEST(ZeGraphExtWrappersTest, Properties4RejectsIrShapeRankBelowDimensionsReported) {
    const auto arg = makeArgument4(3);
    auto irShape = makeIrShape4(arg, 2);
    irShape[1] = std::numeric_limits<uint64_t>::max();

    OV_EXPECT_THROW_HAS_SUBSTRING(createDescriptor4(arg, irShape),
                                  ov::Exception,
                                  "metadata shape_size 2 is below the rank 3 implied by the dimensions");
}

TEST(ZeGraphExtWrappersTest, Properties4RejectsIrShapeRankAboveAbiLimit) {
    const auto arg = makeArgument4(kMaxRank);
    auto metadata = makeMetadata4(makeIrShape4(arg, kMaxRank));
    metadata.shape_size = kMaxRank + 1;

    OV_EXPECT_THROW_HAS_SUBSTRING(
        intel_npu::createIODescriptorFromLevelZero(kArgumentIndex,
                                                   arg,
                                                   "input",
                                                   "input_node",
                                                   {},
                                                   metadata),
        ov::Exception,
        "metadata shape_size " + std::to_string(kMaxRank + 1) + " exceeds ABI limit " + std::to_string(kMaxRank));
}

TEST(ZeGraphExtWrappersTest, Properties4AcceptsIrShapeWithFullAbiRank) {
    const auto arg = makeArgument4(kMaxRank);
    auto irShape = makeIrShape4(arg, kMaxRank);
    irShape[kMaxRank - 1] = std::numeric_limits<uint64_t>::max();

    const auto descriptor = createDescriptor4(arg, irShape);

    ASSERT_TRUE(descriptor.shapeFromIRModel.has_value());
    EXPECT_EQ(*descriptor.shapeFromIRModel, ov::PartialShape({1, 2, 3, 4, 5, 6, 7, ov::Dimension(1, 8)}));
}

TEST(ZeGraphExtWrappersTest, Properties4ReportsDynamicStridesSupportOnlyUpToTheStridesAbiRank) {
    ze_graph_argument_property_strides_t supportsStrides = {};
    supportsStrides.stype = ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTY_STRIDES;

    // "userStrides" has room for ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE entries, whatever the driver reports
    for (const uint32_t rank : std::initializer_list<uint32_t>{ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE, kMaxRank}) {
        auto arg = makeArgument4(rank);
        arg.pNext = &supportsStrides;
        const auto irShape = makeIrShape4(arg, rank);
        const bool fitsUserStrides = rank <= ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE;

        supportsStrides.supportsDynamicStrides = true;
        EXPECT_EQ(createDescriptor4(arg, irShape).supportsStridedLayout, fitsUserStrides) << "rank " << rank;

        supportsStrides.supportsDynamicStrides = false;
        EXPECT_FALSE(createDescriptor4(arg, irShape).supportsStridedLayout) << "rank " << rank;
    }
}

TEST(ZeGraphExtWrappersTest, Properties4DoesNotReportDynamicStridesSupportForOtherStructures) {
    ze_graph_input_hash_t other = {};
    other.stype = ZE_STRUCTURE_TYPE_GRAPH_INPUT_HASH;
    auto arg = makeArgument4(2);

    EXPECT_FALSE(createDescriptor4(arg, std::nullopt).supportsStridedLayout);

    arg.pNext = &other;
    EXPECT_FALSE(createDescriptor4(arg, std::nullopt).supportsStridedLayout);
}

namespace {

// An argument added by the compiler: no IR shape, so the rank comes from the dimensions
ov::Shape shapeOfArgumentWithoutIrShape(const std::vector<uint32_t>& shape) {
    auto arg = makeArgument4(0);
    std::copy(shape.begin(), shape.end(), std::begin(arg.dims));

    return createDescriptor4(arg, std::nullopt).shapeFromCompiler.to_shape();
}

}  // namespace

TEST(ZeGraphExtWrappersTest, Properties4WithoutIrShapeKeepsTrailingOnes) {
    const std::vector<std::vector<uint32_t>> shapes = {{2, 3, 2, 3, 2, 1}, {2, 3, 1}, {2, 3, 2, 3, 2, 3, 2}, {1}, {}};
    for (const auto& shape : shapes) {
        EXPECT_EQ(shapeOfArgumentWithoutIrShape(shape), ov::Shape(shape.begin(), shape.end()));
    }
}

TEST(ZeGraphExtWrappersTest, Properties4UsesReportedRankForCompilerAddedArguments) {
    auto arg = makeArgument4(6);
    arg.dims[5] = 1;

    const auto descriptor = createDescriptor4WithGraphShape(arg, 6);

    EXPECT_EQ(descriptor.shapeFromCompiler, ov::PartialShape({1, 2, 3, 4, 5, 1}));
    EXPECT_FALSE(descriptor.shapeFromIRModel.has_value());
}

TEST(ZeGraphExtWrappersTest, Properties4ReportedRankKeepsTrailingZeroDimension) {
    auto arg = makeArgument4(2);

    const auto descriptor = createDescriptor4WithGraphShape(arg, 3);

    EXPECT_EQ(descriptor.shapeFromCompiler, ov::PartialShape({1, 2, 0}));
}

TEST(ZeGraphExtWrappersTest, Properties4AcceptsScalarIrShape) {
    const auto arg = makeArgument4(0);

    const auto descriptor = createDescriptor4WithGraphShape(arg, 0, std::vector<uint64_t>{});

    EXPECT_EQ(descriptor.shapeFromCompiler, ov::PartialShape{});
    ASSERT_TRUE(descriptor.shapeFromIRModel.has_value());
    EXPECT_EQ(*descriptor.shapeFromIRModel, ov::PartialShape{});
}

TEST(ZeGraphExtWrappersTest, Properties4AcceptsCompilerAddedScalarWithoutIrShape) {
    const auto arg = makeArgument4(0);

    const auto descriptor = createDescriptor4WithGraphShape(arg, 0);

    EXPECT_EQ(descriptor.shapeFromCompiler, ov::PartialShape{});
    EXPECT_FALSE(descriptor.shapeFromIRModel.has_value());
}

TEST(ZeGraphExtWrappersTest, Properties4GraphShapeFlagPreservesScalarIrShape) {
    const auto arg = makeArgument4(0);
    ze_graph_argument_shape_t graphShape = {};
    graphShape.stype = ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_SHAPE;
    graphShape.flags = ZE_GRAPH_ARGUMENT_SHAPE_FLAG_IR_SHAPE;
    graphShape.dims_count = 0;
    graphShape.shape_size = 0;

    const auto descriptor = createDescriptor4WithGraphShape(arg, graphShape);

    EXPECT_EQ(descriptor.shapeFromCompiler, ov::PartialShape{});
    ASSERT_TRUE(descriptor.shapeFromIRModel.has_value());
    EXPECT_EQ(*descriptor.shapeFromIRModel, ov::PartialShape{});
}

TEST(ZeGraphExtWrappersTest, Properties4GraphShapeWithoutIrFlagDoesNotCreateIrShape) {
    const auto arg = makeArgument4(6);
    ze_graph_argument_shape_t graphShape = {};
    graphShape.stype = ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_SHAPE;
    graphShape.dims_count = 6;

    const auto descriptor = createDescriptor4WithGraphShape(arg, graphShape);

    EXPECT_EQ(descriptor.shapeFromCompiler, ov::PartialShape({1, 2, 3, 4, 5, 6}));
    EXPECT_FALSE(descriptor.shapeFromIRModel.has_value());
}

TEST(ZeGraphExtWrappersTest, Properties4RejectsReportedRankAboveAbiLimit) {
    const auto arg = makeArgument4(kMaxRank);

    OV_EXPECT_THROW_HAS_SUBSTRING(
    createDescriptor4WithGraphShape(arg, kMaxRank + 1),
        ov::Exception,
        "dims_count " + std::to_string(kMaxRank + 1) + " exceeds ABI limit " + std::to_string(kMaxRank));
}

TEST(ZeGraphExtWrappersTest, Properties4RejectsIrShapeRankDifferentFromReportedRank) {
    const auto arg = makeArgument4(3);

    OV_EXPECT_THROW_HAS_SUBSTRING(createDescriptor4WithGraphShape(arg, 2, makeIrShape4(arg, 3)),
                                  ov::Exception,
                                  "metadata shape_size 3 does not match the rank 2");
}

TEST(ZeGraphExtWrappersTest, Properties4UsesReportedIrShape) {
    const auto arg = makeArgument4(2);
    auto irShape = makeIrShape4(arg, 2);
    irShape[1] = std::numeric_limits<uint64_t>::max();

    const auto descriptor = createDescriptor4WithGraphShape(arg, 2, irShape);

    EXPECT_EQ(descriptor.shapeFromCompiler, ov::PartialShape({1, 2}));
    ASSERT_TRUE(descriptor.shapeFromIRModel.has_value());
    EXPECT_EQ(*descriptor.shapeFromIRModel, ov::PartialShape({1, ov::Dimension(1, 2)}));
}

TEST(ZeGraphExtWrappersTest, Properties4RejectsReportedIrShapeRankAboveAbiLimit) {
    const auto arg = makeArgument4(kMaxRank);
    ze_graph_argument_shape_t graphShape = {};
    graphShape.stype = ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_SHAPE;
    graphShape.flags = ZE_GRAPH_ARGUMENT_SHAPE_FLAG_IR_SHAPE;
    graphShape.dims_count = kMaxRank;
    graphShape.shape_size = kMaxRank + 1;

    OV_EXPECT_THROW_HAS_SUBSTRING(
        createDescriptor4WithGraphShape(arg, graphShape),
        ov::Exception,
        "metadata shape_size " + std::to_string(kMaxRank + 1) + " exceeds ABI limit " + std::to_string(kMaxRank));
}

TEST(ZeGraphExtWrappersTest, Properties4GraphShapeReadsDynamicStridesSupportChainedToTheShape) {
    ze_graph_argument_property_strides_t supportsStrides = {};
    supportsStrides.stype = ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTY_STRIDES;
    supportsStrides.supportsDynamicStrides = true;
    ze_graph_argument_shape_t graphShape = {};
    graphShape.stype = ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_SHAPE;
    graphShape.pNext = &supportsStrides;

    graphShape.dims_count = 2;
    EXPECT_TRUE(createDescriptor4WithGraphShape(makeArgument4(2), graphShape).supportsStridedLayout);

    // "userStrides" has room for ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE entries only
    graphShape.dims_count = kMaxRank;
    EXPECT_FALSE(createDescriptor4WithGraphShape(makeArgument4(kMaxRank), graphShape).supportsStridedLayout);

    supportsStrides.supportsDynamicStrides = false;
    graphShape.dims_count = 2;
    EXPECT_FALSE(createDescriptor4WithGraphShape(makeArgument4(2), graphShape).supportsStridedLayout);
}

TEST(ZeGraphExtWrappersTest, ParseTensorNamesSplitsOnCommas) {
    EXPECT_EQ(intel_npu::parseTensorNames("a,b,c"), (std::unordered_set<std::string>{"a", "b", "c"}));
    EXPECT_EQ(intel_npu::parseTensorNames("only"), (std::unordered_set<std::string>{"only"}));
}

TEST(ZeGraphExtWrappersTest, ParseTensorNamesDropsTheTerminatorOfTheDocumentedList) {
    EXPECT_EQ(intel_npu::parseTensorNames(std::string("a,b\0", 4)), (std::unordered_set<std::string>{"a", "b"}));
    EXPECT_EQ(intel_npu::parseTensorNames(std::string("only\0", 5)), (std::unordered_set<std::string>{"only"}));
}

TEST(ZeGraphExtWrappersTest, ParseTensorNamesDropsEmptyEntries) {
    EXPECT_TRUE(intel_npu::parseTensorNames("").empty());
    EXPECT_TRUE(intel_npu::parseTensorNames(",,").empty());
    EXPECT_EQ(intel_npu::parseTensorNames(",a,,b,"), (std::unordered_set<std::string>{"a", "b"}));
}

namespace {

// What the fake "pfnGetArgumentNames" answers; "sizeReportedWithData" replaces the size set along with the data
struct FakeArgumentNamesAnswer {
    std::string text;
    std::optional<size_t> sizeReportedWithData;
};

FakeArgumentNamesAnswer fakeAnswer;

ze_result_t ZE_APICALL
fakeGetArgumentNames(ze_graph_handle_t, uint32_t, ze_graph_argument_name_type_t, size_t* pSize, char* pNames) {
    if (pNames == nullptr) {
        *pSize = fakeAnswer.text.size();
        return ZE_RESULT_SUCCESS;
    }

    std::memcpy(pNames, fakeAnswer.text.data(), std::min(*pSize, fakeAnswer.text.size()));
    *pSize = fakeAnswer.sizeReportedWithData.value_or(fakeAnswer.text.size());
    return ZE_RESULT_SUCCESS;
}

class ZeGraphArgumentNamesTest : public ::testing::Test {
protected:
    void SetUp() override {
        fakeAnswer = {};
        graphDdiTableImpl.pfnGetArgumentNames = fakeGetArgumentNames;
    }

    std::vector<char> query() {
        return intel_npu::queryArgumentNames(graphDdiTable,
                                             nullptr,
                                             kArgumentIndex,
                                             ZE_GRAPH_ARGUMENT_ASSOCIATED_TENSOR_NAMES);
    }

    std::string getName() {
        return intel_npu::getArgumentName(graphDdiTable, nullptr, kArgumentIndex, ZE_GRAPH_ARGUMENT_NAME, "name");
    }

    ze_graph_dditable_ext_t graphDdiTableImpl = {};
    ze_graph_dditable_ext_curr_t graphDdiTable{&graphDdiTableImpl, ZE_GRAPH_EXT_VERSION_1_22};
};

}  // namespace

TEST_F(ZeGraphArgumentNamesTest, QueryArgumentNamesReturnsTheWholeAnswer) {
    fakeAnswer.text = std::string("a,b\0", 4);

    const auto answer = query();

    EXPECT_EQ(std::string(answer.begin(), answer.end()), fakeAnswer.text);
}

TEST_F(ZeGraphArgumentNamesTest, QueryArgumentNamesKeepsTheSizeReportedWithTheData) {
    fakeAnswer.text = std::string("name\0\0\0", 7);
    fakeAnswer.sizeReportedWithData = 5;

    EXPECT_EQ(query().size(), size_t{5});
}

TEST_F(ZeGraphArgumentNamesTest, QueryArgumentNamesReturnsNothingForAnEmptyAnswer) {
    EXPECT_TRUE(query().empty());
}

TEST_F(ZeGraphArgumentNamesTest, QueryArgumentNamesRejectsSizeAboveTheQueriedOne) {
    fakeAnswer.text = std::string("name\0", 5);
    fakeAnswer.sizeReportedWithData = 6;

    OV_EXPECT_THROW_HAS_SUBSTRING(query(), ov::Exception, "pfnGetArgumentNames size 6 exceeds the queried size 5");
}

TEST_F(ZeGraphArgumentNamesTest, GetArgumentNameStopsAtTheTerminator) {
    fakeAnswer.text = std::string("abc\0", 4);

    EXPECT_EQ(getName(), "abc");
}

TEST_F(ZeGraphArgumentNamesTest, GetArgumentNameReturnsEmptyForAnEmptyAnswer) {
    EXPECT_TRUE(getName().empty());
}

TEST_F(ZeGraphArgumentNamesTest, GetArgumentNameRejectsAnswerWithoutTerminator) {
    fakeAnswer.text = "abc";

    OV_EXPECT_THROW_HAS_SUBSTRING(getName(), ov::Exception, "name is not NUL-terminated within its 3-byte buffer");
}
