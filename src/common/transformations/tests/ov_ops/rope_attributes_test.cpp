// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <cstring>
#include <memory>
#include <sstream>
#include <string>

#include "openvino/core/model.hpp"
#include "openvino/core/op_extension.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/pass/serialize.hpp"
#include "openvino/runtime/core.hpp"
#include "ov_ops/rotary_positional_embeddings.hpp"

namespace {

using ov::op::internal::RoPE;

std::shared_ptr<ov::Model> read_ir(const std::string& xml, const std::string& bin) {
    ov::Tensor weights(ov::element::u8, ov::Shape{bin.size()});
    if (!bin.empty()) {
        std::memcpy(weights.data(), bin.data(), bin.size());
    }
    ov::Core core;
    // RoPE belongs to the internal opset, which the IR reader only resolves through an extension.
    core.add_extension(ov::OpExtension<RoPE>());
    return core.read_model(xml, weights);
}

std::shared_ptr<RoPE> find_rope(const std::shared_ptr<ov::Model>& model) {
    for (const auto& op : model->get_ordered_ops()) {
        if (auto rope = ov::as_type_ptr<RoPE>(op)) {
            return rope;
        }
    }
    return nullptr;
}

}  // namespace

// cos_sin_ndims is read by both the CPU and GPU RoPE kernels, and the CPU model cache round-trips the transformed
// graph through IR. It must survive an IR round trip, otherwise a deserialized model silently falls back to 0.
TEST(RoPEAttributesTest, CosSinNdimsSurvivesIrRoundTrip) {
    RoPE::Config config;
    config.rotary_ndims = 128;
    config.cos_sin_ndims = 64;

    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 12, 128});
    auto cos = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 1, 64});
    auto sin = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 1, 64});
    auto rope = std::make_shared<RoPE>(ov::OutputVector{x, cos, sin}, config);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{rope}, ov::ParameterVector{x, cos, sin});

    std::stringstream xml, bin;
    ov::pass::Serialize(xml, bin).run_on_model(model);

    auto loaded = find_rope(read_ir(xml.str(), bin.str()));
    ASSERT_NE(loaded, nullptr);
    EXPECT_EQ(loaded->get_config().cos_sin_ndims, 64u);
    EXPECT_EQ(loaded->get_config().rotary_ndims, 128u);

    // IR written before the attribute existed must still load, with the default value 0.
    std::string legacy_xml = xml.str();
    const std::string attr = "cos_sin_ndims=\"64\"";
    const auto pos = legacy_xml.find(attr);
    ASSERT_NE(pos, std::string::npos);
    const auto attr_begin = legacy_xml.rfind(' ', pos);
    legacy_xml.erase(attr_begin, pos + attr.size() - attr_begin);
    ASSERT_EQ(legacy_xml.find("cos_sin_ndims"), std::string::npos);

    auto legacy = find_rope(read_ir(legacy_xml, bin.str()));
    ASSERT_NE(legacy, nullptr);
    EXPECT_EQ(legacy->get_config().cos_sin_ndims, 0u);
    EXPECT_EQ(legacy->get_config().rotary_ndims, 128u);
}
