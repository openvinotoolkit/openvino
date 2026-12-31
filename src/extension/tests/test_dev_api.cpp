// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// UT-DEVAPI: the way a consumer outside this repository (the GenAI extension) uses the library: only the developer API
// header and the exported library are used, no extension source is compiled. The test depends on the public OpenVINO
// API only.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <sstream>

#include "openvino/core/model.hpp"
#include "openvino/extension/dev/ops/ve1/ext_scale_add.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/pass/serialize.hpp"
#include "openvino/runtime/core.hpp"

namespace {

using ov::op::extension::ve1::ExtScaleAdd;

std::shared_ptr<ov::Model> make_model(float alpha, float beta, bool relu) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{2, 3, 4});
    auto y = std::make_shared<ExtScaleAdd>(x, alpha, beta, relu);
    return std::make_shared<ov::Model>(ov::OutputVector{y}, ov::ParameterVector{x});
}

bool has_gpu(ov::Core& core) {
    for (const auto& d : core.get_available_devices()) {
        if (d.rfind("GPU", 0) == 0) {
            return true;
        }
    }
    return false;
}

/// The extension library this test links. The gates of an installed package hand it over through the environment (see
/// ov_ext_gates.CTestfile.in), so the same binary runs against the library of the package it was installed into.
std::filesystem::path library_path() {
    if (const char* env = std::getenv("OV_EXT_LIBRARY_PATH"); env != nullptr && *env != '\0') {
        return std::filesystem::path(env);
    }
    return std::filesystem::path(OV_EXT_LIBRARY_PATH);
}

}  // namespace

TEST(RuntimeExtensionDevApi, ConstructAndInspect) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 8});
    auto op = std::make_shared<ExtScaleAdd>(x, 2.0f, 0.5f, true);

    EXPECT_EQ(std::string(op->get_type_info().name), "ExtScaleAdd");
    EXPECT_EQ(std::string(op->get_type_info().version_id), "ve1");
    EXPECT_EQ(op->get_output_element_type(0), ov::element::f32);
    EXPECT_EQ(op->get_output_partial_shape(0), (ov::PartialShape{1, 8}));
    EXPECT_FLOAT_EQ(op->get_alpha(), 2.0f);
    EXPECT_FLOAT_EQ(op->get_beta(), 0.5f);
    EXPECT_TRUE(op->get_relu());
    EXPECT_FALSE(op->has_evaluate());
}

// RTTI across the shared library boundary: the typeinfo of the class is exported, so casts work in both directions.
TEST(RuntimeExtensionDevApi, RttiAndClone) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{4});
    std::shared_ptr<ov::Node> op = std::make_shared<ExtScaleAdd>(x, 3.0f, 1.0f);

    EXPECT_TRUE(ov::is_type<ExtScaleAdd>(op));
    EXPECT_NE(std::dynamic_pointer_cast<ExtScaleAdd>(op), nullptr);

    auto clone = op->clone_with_new_inputs({x});
    auto typed = ov::as_type_ptr<ExtScaleAdd>(clone);
    ASSERT_NE(typed, nullptr);
    EXPECT_FLOAT_EQ(typed->get_alpha(), 3.0f);
    EXPECT_FLOAT_EQ(typed->get_beta(), 1.0f);
    EXPECT_FALSE(typed->get_relu());
}

TEST(RuntimeExtensionDevApi, SerializeAndReadBack) {
    std::stringstream xml, bin;
    ov::pass::Serialize(xml, bin).run_on_model(make_model(2.0f, 0.5f, true));

    // Without the extension the IR cannot be read.
    ov::Core without_extension;
    ov::Tensor weights(ov::element::u8, ov::Shape{bin.str().size()});
    if (!bin.str().empty()) {
        std::memcpy(weights.data(), bin.str().data(), bin.str().size());
    }
    EXPECT_THROW(without_extension.read_model(xml.str(), weights), ov::Exception);

    // The same library (linked by this test) is loaded by path: the instance is shared.
    ov::Core core;
    core.add_extension(library_path());
    auto model = core.read_model(xml.str(), weights);

    std::shared_ptr<ExtScaleAdd> found;
    for (const auto& node : model->get_ordered_ops()) {
        if (auto typed = ov::as_type_ptr<ExtScaleAdd>(node)) {
            found = typed;
        }
    }
    ASSERT_NE(found, nullptr);
    EXPECT_FLOAT_EQ(found->get_alpha(), 2.0f);
    EXPECT_FLOAT_EQ(found->get_beta(), 0.5f);
    EXPECT_TRUE(found->get_relu());
}

TEST(RuntimeExtensionDevApi, InferOnGpu) {
    ov::Core core;
    if (!has_gpu(core)) {
        GTEST_SKIP() << "No GPU device available";
    }
    core.add_extension(library_path());

    auto compiled =
        core.compile_model(make_model(2.0f, 0.5f, true), "GPU", ov::hint::inference_precision(ov::element::f32));
    auto req = compiled.create_infer_request();
    ov::Tensor in(ov::element::f32, ov::Shape{2, 3, 4});
    auto* p = in.data<float>();
    for (size_t i = 0; i < in.get_size(); ++i) {
        p[i] = static_cast<float>(i % 7) - 3.0f;
    }
    req.set_input_tensor(in);
    req.infer();
    const auto* o = req.get_output_tensor().data<float>();
    for (size_t i = 0; i < in.get_size(); ++i) {
        ASSERT_NEAR(o[i], std::max(p[i] * 2.0f + 0.5f, 0.0f), 1e-3f) << "index " << i;
    }
}
