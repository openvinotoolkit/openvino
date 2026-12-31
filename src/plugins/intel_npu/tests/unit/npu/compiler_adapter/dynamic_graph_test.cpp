// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "dynamic_graph.hpp"

#include <gtest/gtest.h>

#include "npu_bytecode_utils/network_description.hpp"
#include "openvino/core/except.hpp"

namespace {

intel_npu::IODescriptor convertVMInput(const ov::PartialShape& compilerShape, const ov::PartialShape& irShape) {
    intel_npu::vm::IODescriptor input;
    input.shapeFromCompiler = compilerShape;
    input.shapeFromIRModel = irShape;
    return intel_npu::convertVMIODescriptor(0, true, input, intel_npu::Logger::global());
}

TEST(ConvertVMIODescriptorTest, DecodesUnboundedDimension) {
    const auto desc = convertVMInput({1, 3, -1, 224}, {1, 3, -1, 224});
    EXPECT_EQ(desc.shapeFromCompiler, ov::PartialShape({1, 3, 0, 224}));
    EXPECT_EQ(desc.shapeFromIRModel, ov::PartialShape({1, 3, -1, 224}));
}

TEST(ConvertVMIODescriptorTest, RestoresBoundedDynamicDimension) {
    const auto desc = convertVMInput({1, 3, 640, 224}, {1, 3, -1, 224});
    EXPECT_EQ(desc.shapeFromIRModel, ov::PartialShape({1, 3, ov::Dimension(1, 640), 224}));
}

TEST(ConvertVMIODescriptorTest, KeepsDynamicBatchDimension) {
    const auto desc = convertVMInput({1, 3, 224, 224}, {-1, 3, 224, 224});
    EXPECT_EQ(desc.shapeFromIRModel, ov::PartialShape({ov::Dimension(1, -1), 3, 224, 224}));
}

TEST(ConvertVMIODescriptorTest, AcceptsPluginBatching) {
    const auto desc = convertVMInput({1, 3, 224, 224}, {8, 3, 224, 224});
    EXPECT_EQ(desc.shapeFromCompiler, ov::PartialShape({1, 3, 224, 224}));
    EXPECT_EQ(desc.shapeFromIRModel, ov::PartialShape({8, 3, 224, 224}));
}

TEST(ConvertVMIODescriptorTest, RejectsRankMismatch) {
    EXPECT_THROW(convertVMInput({1, 3, 224, 224}, {1, 3, 224}), ov::Exception);
}

TEST(ConvertVMIODescriptorTest, RejectsStaticDimensionMismatch) {
    EXPECT_THROW(convertVMInput({1, 3, 224, 224}, {1, 3, 128, 224}), ov::Exception);
}

}  // namespace
