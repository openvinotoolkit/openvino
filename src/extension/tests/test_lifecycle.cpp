// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Objects created by the extension may outlive every ov::Core (the library is pinned).

#include <gtest/gtest.h>

#include "openvino/core/model.hpp"
#include "openvino/runtime/core.hpp"
#include "test_utils.hpp"

using namespace ov_ext_test;

namespace {

SerializedModel make_ir() {
    return serialize(make_scale_add_model(ov::element::f32, {1, 3, 8, 8}, 2.0f, 1.0f));
}

}  // namespace

TEST(RuntimeExtensionLifecycle, ModelAndNodeOutliveCore) {
    const auto ir = make_ir();
    std::shared_ptr<ov::Model> model;
    std::shared_ptr<ov::Node> node;
    {
        ov::Core core;
        core.add_extension(sample_library());
        model = core.read_model(ir.xml, ir.weights());
        for (const auto& op : model->get_ordered_ops()) {
            if (std::string(op->get_type_name()) == "SampleScaleAdd") {
                node = op;
            }
        }
    }  // Core and its extension objects are gone; the library stays loaded
    ASSERT_NE(node, nullptr);
    auto cloned = model->clone();
    model.reset();
    EXPECT_EQ(node->get_output_partial_shape(0), (ov::PartialShape{1, 3, 8, 8}));
    auto copy = node->clone_with_new_inputs(node->input_values());
    EXPECT_STREQ(copy->get_type_info().version_id, "ve1");
    cloned.reset();
    node.reset();
    copy.reset();
}

TEST(RuntimeExtensionLifecycle, ManyCoresLoadAndReleaseTheExtension) {
    const auto ir = make_ir();
    for (int i = 0; i < 5; ++i) {
        ov::Core core;
        core.add_extension(sample_library());
        EXPECT_NO_THROW(core.read_model(ir.xml, ir.weights()));
    }
}
