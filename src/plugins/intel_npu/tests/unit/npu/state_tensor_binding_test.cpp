// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Verifies that NetworkMetadata::bindRelatedDescriptors() rejects a state input
// and state output that share a name but differ in shape or precision, and that
// a shape tensor is never paired with a state descriptor.
//
// A state input and its state output are two views of the same variable, so
// their shape and precision must match; the plugin later shares a single Level
// Zero buffer between them, sized from the input. If the output were larger, the
// device would write past that buffer. These tests run on the host with no NPU.

#include <gtest/gtest.h>

#include "intel_npu/common/network_metadata.hpp"
#include "openvino/core/except.hpp"

using intel_npu::IODescriptor;
using intel_npu::NetworkMetadata;

namespace {

IODescriptor makeStateInput(const std::string& name,
                            const ov::PartialShape& shape,
                            const ov::element::Type& precision) {
    IODescriptor desc;
    desc.nameFromCompiler = name;
    desc.precision = precision;
    desc.shapeFromCompiler = shape;
    desc.isStateInput = true;
    return desc;
}

IODescriptor makeStateOutput(const std::string& name,
                             const ov::PartialShape& shape,
                             const ov::element::Type& precision) {
    IODescriptor desc;
    desc.nameFromCompiler = name;
    desc.precision = precision;
    desc.shapeFromCompiler = shape;
    desc.isStateOutput = true;
    return desc;
}

IODescriptor makeShapeTensor(const std::string& name) {
    IODescriptor desc;
    desc.nameFromCompiler = name;
    desc.precision = ov::element::u32;
    desc.shapeFromCompiler = ov::PartialShape{1};
    desc.isShapeTensor = true;
    return desc;
}

IODescriptor makeRegular(const std::string& name) {
    IODescriptor desc;
    desc.nameFromCompiler = name;
    desc.precision = ov::element::f32;
    desc.shapeFromCompiler = ov::PartialShape{ov::Dimension(1, 8)};
    return desc;
}

}  // namespace

// A shape mismatch between the paired state descriptors must be rejected.
TEST(NpuStateTensorBindingTest, BindThrowsOnStateShapeMismatch) {
    NetworkMetadata metadata;
    metadata.inputs.push_back(makeStateInput("state", ov::PartialShape{1}, ov::element::f32));
    metadata.outputs.push_back(makeStateOutput("state", ov::PartialShape{1048576}, ov::element::f32));

    EXPECT_THROW(metadata.bindRelatedDescriptors(), ov::Exception);
}

// A precision mismatch between the paired state descriptors must be rejected.
TEST(NpuStateTensorBindingTest, BindThrowsOnStatePrecisionMismatch) {
    NetworkMetadata metadata;
    metadata.inputs.push_back(makeStateInput("state", ov::PartialShape{4}, ov::element::u8));
    metadata.outputs.push_back(makeStateOutput("state", ov::PartialShape{4}, ov::element::f32));

    EXPECT_THROW(metadata.bindRelatedDescriptors(), ov::Exception);
}

// Matching state descriptors are bound to each other without error.
TEST(NpuStateTensorBindingTest, BindAcceptsMatchingStateDescriptors) {
    NetworkMetadata metadata;
    metadata.inputs.push_back(makeStateInput("state", ov::PartialShape{2, 3}, ov::element::f32));
    metadata.outputs.push_back(makeStateOutput("state", ov::PartialShape{2, 3}, ov::element::f32));

    ASSERT_NO_THROW(metadata.bindRelatedDescriptors());

    ASSERT_TRUE(metadata.inputs.at(0).relatedDescriptorIndex.has_value());
    ASSERT_TRUE(metadata.outputs.at(0).relatedDescriptorIndex.has_value());
    EXPECT_EQ(*metadata.inputs.at(0).relatedDescriptorIndex, 0u);
    EXPECT_EQ(*metadata.outputs.at(0).relatedDescriptorIndex, 0u);
}

// An output shape tensor must not claim a state output of the same name; the state output's index points into the
// inputs vector.
TEST(NpuStateTensorBindingTest, OutputShapeTensorSkipsStateOutput) {
    NetworkMetadata metadata;
    metadata.inputs.push_back(makeStateInput("s", ov::PartialShape{1}, ov::element::u8));
    metadata.outputs.push_back(makeShapeTensor("T"));
    metadata.outputs.push_back(makeStateOutput("T", ov::PartialShape{8}, ov::element::u8));
    metadata.outputs.push_back(makeStateOutput("s", ov::PartialShape{1}, ov::element::u8));

    ASSERT_NO_THROW(metadata.bindRelatedDescriptors());

    EXPECT_FALSE(metadata.outputs.at(0).relatedDescriptorIndex.has_value());
    EXPECT_FALSE(metadata.outputs.at(1).relatedDescriptorIndex.has_value());
    ASSERT_TRUE(metadata.inputs.at(0).relatedDescriptorIndex.has_value());
    ASSERT_TRUE(metadata.outputs.at(2).relatedDescriptorIndex.has_value());
    EXPECT_EQ(*metadata.inputs.at(0).relatedDescriptorIndex, 2u);
    EXPECT_EQ(*metadata.outputs.at(2).relatedDescriptorIndex, 0u);
}

// Same as above without any state input in the network.
TEST(NpuStateTensorBindingTest, OutputShapeTensorSkipsUnpairedStateOutput) {
    NetworkMetadata metadata;
    metadata.outputs.push_back(makeShapeTensor("T"));
    metadata.outputs.push_back(makeStateOutput("T", ov::PartialShape{8}, ov::element::u8));

    ASSERT_NO_THROW(metadata.bindRelatedDescriptors());

    EXPECT_FALSE(metadata.outputs.at(0).relatedDescriptorIndex.has_value());
    EXPECT_FALSE(metadata.outputs.at(1).relatedDescriptorIndex.has_value());
}

// An input shape tensor placed before a state input of the same name must not claim it, so the state input is still
// paired with its state output.
TEST(NpuStateTensorBindingTest, InputShapeTensorSkipsStateInput) {
    NetworkMetadata metadata;
    metadata.inputs.push_back(makeShapeTensor("T"));
    metadata.inputs.push_back(makeStateInput("T", ov::PartialShape{4}, ov::element::f32));
    metadata.outputs.push_back(makeStateOutput("T", ov::PartialShape{4}, ov::element::f32));

    ASSERT_NO_THROW(metadata.bindRelatedDescriptors());

    EXPECT_FALSE(metadata.inputs.at(0).relatedDescriptorIndex.has_value());
    ASSERT_TRUE(metadata.inputs.at(1).relatedDescriptorIndex.has_value());
    ASSERT_TRUE(metadata.outputs.at(0).relatedDescriptorIndex.has_value());
    EXPECT_EQ(*metadata.inputs.at(1).relatedDescriptorIndex, 0u);
    EXPECT_EQ(*metadata.outputs.at(0).relatedDescriptorIndex, 1u);
}

// A shape tensor and the dynamic input it describes are bound to each other.
TEST(NpuStateTensorBindingTest, InputShapeTensorBindsRegularInput) {
    NetworkMetadata metadata;
    metadata.inputs.push_back(makeRegular("x"));
    metadata.inputs.push_back(makeShapeTensor("x"));

    ASSERT_NO_THROW(metadata.bindRelatedDescriptors());

    ASSERT_TRUE(metadata.inputs.at(0).relatedDescriptorIndex.has_value());
    ASSERT_TRUE(metadata.inputs.at(1).relatedDescriptorIndex.has_value());
    EXPECT_EQ(*metadata.inputs.at(0).relatedDescriptorIndex, 1u);
    EXPECT_EQ(*metadata.inputs.at(1).relatedDescriptorIndex, 0u);
}

// A shape tensor and the dynamic output it describes are bound to each other.
TEST(NpuStateTensorBindingTest, OutputShapeTensorBindsRegularOutput) {
    NetworkMetadata metadata;
    metadata.outputs.push_back(makeShapeTensor("y"));
    metadata.outputs.push_back(makeRegular("y"));

    ASSERT_NO_THROW(metadata.bindRelatedDescriptors());

    ASSERT_TRUE(metadata.outputs.at(0).relatedDescriptorIndex.has_value());
    ASSERT_TRUE(metadata.outputs.at(1).relatedDescriptorIndex.has_value());
    EXPECT_EQ(*metadata.outputs.at(0).relatedDescriptorIndex, 1u);
    EXPECT_EQ(*metadata.outputs.at(1).relatedDescriptorIndex, 0u);
}

// A shape tensor must not claim a weights input of the same name.
TEST(NpuStateTensorBindingTest, InputShapeTensorSkipsWeights) {
    NetworkMetadata metadata;
    IODescriptor weights = makeRegular("w");
    weights.isMainInputWeights = true;
    metadata.inputs.push_back(weights);
    metadata.inputs.push_back(makeShapeTensor("w"));

    ASSERT_NO_THROW(metadata.bindRelatedDescriptors());

    EXPECT_FALSE(metadata.inputs.at(0).relatedDescriptorIndex.has_value());
    EXPECT_FALSE(metadata.inputs.at(1).relatedDescriptorIndex.has_value());
}

// A second shape tensor of the same name must not take over an already bound tensor.
TEST(NpuStateTensorBindingTest, DuplicateShapeTensorDoesNotRebind) {
    NetworkMetadata metadata;
    metadata.inputs.push_back(makeRegular("x"));
    metadata.inputs.push_back(makeShapeTensor("x"));
    metadata.inputs.push_back(makeShapeTensor("x"));

    ASSERT_NO_THROW(metadata.bindRelatedDescriptors());

    ASSERT_TRUE(metadata.inputs.at(0).relatedDescriptorIndex.has_value());
    ASSERT_TRUE(metadata.inputs.at(1).relatedDescriptorIndex.has_value());
    EXPECT_EQ(*metadata.inputs.at(0).relatedDescriptorIndex, 1u);
    EXPECT_EQ(*metadata.inputs.at(1).relatedDescriptorIndex, 0u);
    EXPECT_FALSE(metadata.inputs.at(2).relatedDescriptorIndex.has_value());
}
