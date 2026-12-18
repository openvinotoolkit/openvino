// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_npu/utils/zero/zero_graph_ext_wrappers.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

#include "common_test_utils/test_assertions.hpp"
#include "intel_npu/utils/zero/zero_utils.hpp"

namespace {

constexpr uint32_t kArgumentIndex = 7;

std::unordered_set<std::string> parse(const std::string& text) {
    std::vector<char> data(text.begin(), text.end());
    return intel_npu::parseQueryResult(data);
}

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

    const uint32_t initializedDims = std::min<uint32_t>(shapeSize, ZE_MAX_GRAPH_TENSOR_REF_DIMS);
    for (uint32_t dim = 0; dim < initializedDims; ++dim) {
        metadata.shape[dim] = dim == 0 ? 4 : 32;
    }

    return metadata;
}

}  // namespace

TEST(ZeroGraphExtWrappersTest, RejectsMetadataRankGreaterThanArgumentRank) {
    constexpr uint32_t argRank = 1;
    constexpr uint32_t metadataRank = 2;
    auto arg = makeArgument(argRank);
    auto metadata = makeMetadata(metadataRank);
    metadata.shape[1] = std::numeric_limits<uint64_t>::max();

    OV_EXPECT_THROW_HAS_SUBSTRING(intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, arg, metadata),
                                  ov::Exception,
                                  "metadata shape_size " + std::to_string(metadataRank) +
                                      " does not match dims_count " + std::to_string(argRank));
}

TEST(ZeroGraphExtWrappersTest, RejectsArgumentRankAboveAbiLimit) {
    const uint32_t aboveAbiLimit = ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE + 1;
    auto arg = makeArgument(aboveAbiLimit);

    OV_EXPECT_THROW_HAS_SUBSTRING(intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, arg, std::nullopt),
                                  ov::Exception,
                                  "dims_count " + std::to_string(aboveAbiLimit) + " exceeds ABI limit " +
                                      std::to_string(ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE));
}

TEST(ZeroGraphExtWrappersTest, RejectsMetadataRankAboveAbiLimit) {
    const uint32_t aboveAbiLimit = ZE_MAX_GRAPH_TENSOR_REF_DIMS + 1;
    auto arg = makeArgument(1);
    auto metadata = makeMetadata(aboveAbiLimit);

    OV_EXPECT_THROW_HAS_SUBSTRING(intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, arg, metadata),
                                  ov::Exception,
                                  "metadata shape_size " + std::to_string(aboveAbiLimit) + " exceeds ABI limit " +
                                      std::to_string(ZE_MAX_GRAPH_TENSOR_REF_DIMS));
}

TEST(ZeroGraphExtWrappersTest, AcceptsMatchingDynamicMetadataRank) {
    auto arg = makeArgument(2);
    auto metadata = makeMetadata(2);
    metadata.shape[1] = std::numeric_limits<uint64_t>::max();

    const auto descriptor = intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, arg, metadata);

    EXPECT_EQ(descriptor.indexUsedByDriver, kArgumentIndex);
    ASSERT_TRUE(descriptor.shapeFromIRModel.has_value());
    EXPECT_EQ(descriptor.shapeFromCompiler, ov::PartialShape({4, 32}));
    EXPECT_EQ(*descriptor.shapeFromIRModel, ov::PartialShape({4, ov::Dimension(1, 32)}));
}

TEST(ZeroGraphExtWrappersTest, DecodesUnboundedDimensionAsFullyDynamic) {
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

TEST(ZeroGraphExtWrappersTest, KeepsStaticZeroDimension) {
    auto arg = makeArgument(2);
    arg.dims[1] = 0;
    auto metadata = makeMetadata(2);
    metadata.shape[1] = 0;

    const auto descriptor = intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, arg, metadata);

    ASSERT_TRUE(descriptor.shapeFromIRModel.has_value());
    EXPECT_EQ(*descriptor.shapeFromIRModel, ov::PartialShape({4, 0}));
}

TEST(ZeroGraphExtWrappersTest, AcceptsPluginBatchingMetadata) {
    auto arg = makeArgument(2);
    arg.dims[0] = 1;
    auto metadata = makeMetadata(2);
    metadata.shape[0] = 4;

    const auto descriptor = intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, arg, metadata);

    EXPECT_EQ(descriptor.shapeFromCompiler, ov::PartialShape({1, 32}));
    ASSERT_TRUE(descriptor.shapeFromIRModel.has_value());
    EXPECT_EQ(*descriptor.shapeFromIRModel, ov::PartialShape({4, 32}));
}

TEST(ZeroGraphExtWrappersTest, RejectsUndersizedPluginBatchingMetadata) {
    auto arg = makeArgument(2);
    arg.dims[0] = 1;
    auto metadata = makeMetadata(2);
    metadata.shape[0] = 0;

    OV_EXPECT_THROW_HAS_SUBSTRING(intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, arg, metadata),
                                  ov::Exception,
                                  "static metadata dimension 0 value 0 does not match driver argument dimension 1");
}

TEST(ZeroGraphExtWrappersTest, RejectsStaticMetadataDriverSpanMismatch) {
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

TEST(ZeroGraphExtWrappersTest, RejectsCompilerAndIrRankMismatchZeroRank) {
    // Compiler shape rank 0 (empty shapeFromCompiler) paired with a one-axis dynamic IR shape:
    // without the rank-equality guard, indexing shapeFromCompiler[0] to resolve the dynamic
    // upper bound would read out of bounds of the empty vector.
    auto arg = makeArgument(0);
    auto metadata = makeMetadata(1);
    metadata.shape[0] = std::numeric_limits<uint64_t>::max();

    OV_EXPECT_THROW_HAS_SUBSTRING(intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, arg, metadata),
                                  ov::Exception,
                                  "metadata shape_size 1 does not match dims_count 0");
}

TEST(ZeroGraphExtWrappersTest, RejectsUnterminatedName) {
    // A compromised driver/parser can fill arg.name with exactly ZE_MAX_GRAPH_ARGUMENT_NAME
    // non-NUL bytes; constructing a std::string from it would scan past the buffer.
    auto arg = makeArgument(0);
    std::memset(arg.name, 'A', sizeof(arg.name));

    OV_EXPECT_THROW_HAS_SUBSTRING(intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, arg, std::nullopt),
                                  ov::Exception,
                                  "name is not NUL-terminated");
}

TEST(ZeroGraphExtWrappersTest, RejectsUnterminatedDebugFriendlyName) {
    auto arg = makeArgument(0);
    std::memset(arg.debug_friendly_name, 'A', sizeof(arg.debug_friendly_name));

    OV_EXPECT_THROW_HAS_SUBSTRING(intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, arg, std::nullopt),
                                  ov::Exception,
                                  "debug_friendly_name is not NUL-terminated");
}

TEST(ZeroGraphExtWrappersTest, RejectsUnterminatedAssociatedTensorName) {
    auto arg = makeArgument(0);
    arg.associated_tensor_names_count = 1;
    std::memset(arg.associated_tensor_names[0], 'A', sizeof(arg.associated_tensor_names[0]));

    OV_EXPECT_THROW_HAS_SUBSTRING(intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, arg, std::nullopt),
                                  ov::Exception,
                                  "associated_tensor_names is not NUL-terminated");
}

TEST(ZeroGraphExtWrappersTest, RejectsAssociatedTensorNamesCountAboveAbiLimit) {
    auto arg = makeArgument(0);
    const auto aboveAbiLimit = ZE_MAX_GRAPH_TENSOR_NAMES_SIZE + 1;
    arg.associated_tensor_names_count = aboveAbiLimit;

    OV_EXPECT_THROW_HAS_SUBSTRING(intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, arg, std::nullopt),
                                  ov::Exception,
                                  "associated_tensor_names_count " + std::to_string(aboveAbiLimit) +
                                      " exceeds ABI limit " + std::to_string(ZE_MAX_GRAPH_TENSOR_NAMES_SIZE));
}

TEST(ZeroGraphExtWrappersTest, AcceptsFullCapacityNameWithTrailingNul) {
    // Negative control from the report: 255 non-NUL bytes followed by the parser-initialized
    // final NUL byte is a legitimate full-length terminated name and must still be accepted.
    auto arg = makeArgument(0);
    std::memset(arg.name, 'A', sizeof(arg.name) - 1);
    arg.name[sizeof(arg.name) - 1] = '\0';

    const auto descriptor = intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, arg, std::nullopt);
    EXPECT_EQ(descriptor.nameFromCompiler.size(), sizeof(arg.name) - 1);
}

namespace {

ze_graph_argument_properties_3_t makeNamedArgument(const char* name, ze_graph_argument_type_t type) {
    auto arg = makeArgument(0);
    arg.type = type;
    std::memset(arg.name, 0, sizeof(arg.name));
    std::strncpy(arg.name, name, sizeof(arg.name) - 1);
    return arg;
}

}  // namespace

TEST(ZeroGraphExtWrappersTest, PlainNameHasNoSpecialFlags) {
    const auto arg = makeNamedArgument("input", ZE_GRAPH_ARGUMENT_TYPE_INPUT);

    const auto descriptor = intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, arg, std::nullopt);

    EXPECT_EQ(descriptor.nameFromCompiler, "input");
    EXPECT_FALSE(descriptor.isStateInput);
    EXPECT_FALSE(descriptor.isStateOutput);
    EXPECT_FALSE(descriptor.isShapeTensor);
    EXPECT_FALSE(descriptor.isInitInputWeights);
    EXPECT_FALSE(descriptor.isInitOutputWeights);
    EXPECT_FALSE(descriptor.isMainInputWeights);
    EXPECT_FALSE(descriptor.relatedDescriptorIndex.has_value());
}

TEST(ZeroGraphExtWrappersTest, StateInputPrefixIsStrippedAndFlagged) {
    const auto arg = makeNamedArgument("vpux_ie_read_value_state0", ZE_GRAPH_ARGUMENT_TYPE_INPUT);

    const auto descriptor = intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, arg, std::nullopt);

    EXPECT_EQ(descriptor.nameFromCompiler, "state0");
    EXPECT_TRUE(descriptor.isStateInput);
    EXPECT_FALSE(descriptor.isStateOutput);
}

TEST(ZeroGraphExtWrappersTest, StateOutputPrefixIsStrippedAndFlagged) {
    const auto arg = makeNamedArgument("vpux_ie_assign_state0", ZE_GRAPH_ARGUMENT_TYPE_OUTPUT);

    const auto descriptor = intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, arg, std::nullopt);

    EXPECT_EQ(descriptor.nameFromCompiler, "state0");
    EXPECT_TRUE(descriptor.isStateOutput);
    EXPECT_FALSE(descriptor.isStateInput);
}

TEST(ZeroGraphExtWrappersTest, StatePrefixOnTheWrongDirectionIsKept) {
    // the "read value" prefix marks an input and the "assign" prefix marks an output, the other direction is a plain
    // name
    const auto output = makeNamedArgument("vpux_ie_read_value_state0", ZE_GRAPH_ARGUMENT_TYPE_OUTPUT);
    const auto input = makeNamedArgument("vpux_ie_assign_state0", ZE_GRAPH_ARGUMENT_TYPE_INPUT);

    const auto outputDescriptor = intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, output, std::nullopt);
    const auto inputDescriptor = intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, input, std::nullopt);

    EXPECT_EQ(outputDescriptor.nameFromCompiler, "vpux_ie_read_value_state0");
    EXPECT_FALSE(outputDescriptor.isStateInput);
    EXPECT_FALSE(outputDescriptor.isStateOutput);
    EXPECT_EQ(inputDescriptor.nameFromCompiler, "vpux_ie_assign_state0");
    EXPECT_FALSE(inputDescriptor.isStateInput);
    EXPECT_FALSE(inputDescriptor.isStateOutput);
}

TEST(ZeroGraphExtWrappersTest, ShapeTensorPrefixIsStrippedForInputsAndOutputs) {
    for (const auto type : {ZE_GRAPH_ARGUMENT_TYPE_INPUT, ZE_GRAPH_ARGUMENT_TYPE_OUTPUT}) {
        const auto arg = makeNamedArgument("vpux_ie_shape_tensor0", type);

        const auto descriptor = intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, arg, std::nullopt);

        EXPECT_EQ(descriptor.nameFromCompiler, "tensor0");
        EXPECT_TRUE(descriptor.isShapeTensor);
    }
}

TEST(ZeroGraphExtWrappersTest, InitInputWeightsPrefixIsStrippedAndFlagged) {
    const auto arg = makeNamedArgument("vpux_ow_weight0", ZE_GRAPH_ARGUMENT_TYPE_INPUT);

    const auto descriptor = intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, arg, std::nullopt);

    EXPECT_EQ(descriptor.nameFromCompiler, "weight0");
    EXPECT_TRUE(descriptor.isInitInputWeights);
    EXPECT_FALSE(descriptor.isInitOutputWeights);
    EXPECT_FALSE(descriptor.isMainInputWeights);
}

TEST(ZeroGraphExtWrappersTest, TheSameWeightsPrefixMeansDifferentThingsOnInputsAndOutputs) {
    // "vpux_tw_" is both the init output prefix and the main input prefix, the direction of the argument decides
    const auto output = makeNamedArgument("vpux_tw_weight0", ZE_GRAPH_ARGUMENT_TYPE_OUTPUT);
    const auto input = makeNamedArgument("vpux_tw_weight0", ZE_GRAPH_ARGUMENT_TYPE_INPUT);

    const auto outputDescriptor = intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, output, std::nullopt);
    const auto inputDescriptor = intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, input, std::nullopt);

    EXPECT_EQ(outputDescriptor.nameFromCompiler, "weight0");
    EXPECT_TRUE(outputDescriptor.isInitOutputWeights);
    EXPECT_FALSE(outputDescriptor.isMainInputWeights);
    EXPECT_EQ(inputDescriptor.nameFromCompiler, "weight0");
    EXPECT_TRUE(inputDescriptor.isMainInputWeights);
    EXPECT_FALSE(inputDescriptor.isInitOutputWeights);
}

TEST(ZeroGraphExtWrappersTest, CopiesPrecisionShapeIndexAndFriendlyName) {
    const auto arg = makeArgument(2);

    const auto descriptor = intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, arg, std::nullopt);

    EXPECT_EQ(descriptor.precision, ov::element::f32);
    EXPECT_EQ(descriptor.shapeFromCompiler, (ov::PartialShape{4, 32}));
    EXPECT_EQ(descriptor.indexUsedByDriver, kArgumentIndex);
    EXPECT_EQ(descriptor.nodeFriendlyName, "input_node");
    // no metadata from the driver, so nothing is known about the shape of the IR model
    EXPECT_FALSE(descriptor.shapeFromIRModel.has_value());
}

TEST(ZeroGraphExtWrappersTest, ShapeFromIRModelIsSetWhenMetadataIsGiven) {
    const auto arg = makeArgument(2);
    const auto metadata = makeMetadata(2);

    const auto descriptor = intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, arg, metadata);

    ASSERT_TRUE(descriptor.shapeFromIRModel.has_value());
    EXPECT_EQ(descriptor.shapeFromIRModel.value(), (ov::PartialShape{4, 32}));
}

TEST(ZeroGraphExtWrappersTest, CollectsTheAssociatedTensorNames) {
    auto arg = makeArgument(0);
    arg.associated_tensor_names_count = 2;
    std::strncpy(arg.associated_tensor_names[0], "first", ZE_MAX_GRAPH_ARGUMENT_NAME - 1);
    std::strncpy(arg.associated_tensor_names[1], "second", ZE_MAX_GRAPH_ARGUMENT_NAME - 1);

    const auto descriptor = intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, arg, std::nullopt);

    EXPECT_EQ(descriptor.outputTensorNames, (std::unordered_set<std::string>{"first", "second"}));
}

TEST(ZeroGraphExtWrappersTest, StridesSupportIsReadFromTheNextStructure) {
    auto arg = makeArgument(0);

    // no structure chained
    EXPECT_FALSE(intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, arg, std::nullopt).supportsStridedLayout);

    ze_graph_argument_property_strides_t strides = {};
    strides.stype = ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTY_STRIDES;
    arg.pNext = &strides;

    strides.supportsDynamicStrides = true;
    EXPECT_TRUE(intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, arg, std::nullopt).supportsStridedLayout);

    strides.supportsDynamicStrides = false;
    EXPECT_FALSE(intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, arg, std::nullopt).supportsStridedLayout);

    // a chained structure of another type is not read as the strides property
    strides.supportsDynamicStrides = true;
    strides.stype = ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_METADATA;
    EXPECT_FALSE(intel_npu::createIODescriptorFromLevelZero(kArgumentIndex, arg, std::nullopt).supportsStridedLayout);
}

TEST(ZeroGraphExtWrappersTest, QueryResultIsSplitIntoNames) {
    EXPECT_EQ(parse("<layer_0><layer_1><layer_2>"), (std::unordered_set<std::string>{"layer_0", "layer_1", "layer_2"}));
}

TEST(ZeroGraphExtWrappersTest, QueryResultWithASingleNameHasOneEntry) {
    EXPECT_EQ(parse("<layer_0>"), (std::unordered_set<std::string>{"layer_0"}));
}

TEST(ZeroGraphExtWrappersTest, RepeatedNamesInTheQueryResultAreKeptOnce) {
    EXPECT_EQ(parse("<layer_0><layer_0>"), (std::unordered_set<std::string>{"layer_0"}));
}

TEST(ZeroGraphExtWrappersTest, EmptyQueryResultHasNoNames) {
    EXPECT_TRUE(parse("").empty());
}

TEST(ZeroGraphExtWrappersTest, QueryResultWithoutBracketsHasNoNames) {
    EXPECT_TRUE(parse("layer_0").empty());
}

// The next two tests pin the current behaviour of the parser for malformed input, they are not a statement that this is
// the wanted result. If the parser is made stricter, update them together with it.
TEST(ZeroGraphExtWrappersTest, NameWithoutAClosingBracketIsDropped) {
    EXPECT_EQ(parse("<layer_0><layer_1"), (std::unordered_set<std::string>{"layer_0"}));
}

TEST(ZeroGraphExtWrappersTest, EmptyNameBetweenBracketsIsAnEmptyEntry) {
    EXPECT_EQ(parse("<>"), (std::unordered_set<std::string>{""}));
}
