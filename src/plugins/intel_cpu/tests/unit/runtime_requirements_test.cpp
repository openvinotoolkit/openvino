// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "utils/graph_serializer/runtime_requirements.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <vector>

#include "config.h"
#include "openvino/core/model.hpp"
#include "openvino/core/version.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"

using namespace ov::intel_cpu;

namespace {

const std::string major = std::to_string(OPENVINO_VERSION_MAJOR);
const std::string minor = std::to_string(OPENVINO_VERSION_MINOR);
const std::string major_minor = major + "." + minor;
const std::string other_minor = major + "." + std::to_string(OPENVINO_VERSION_MINOR + 1);

std::string plain_model_requirements() {
    auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 8});
    auto result = std::make_shared<ov::op::v0::Result>(parameter);
    const auto model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{parameter});
    return build_runtime_requirements(model, Config{});
}

std::string replace_field(const std::string& requirements, const std::string& key, const std::string& value) {
    const auto begin = requirements.find(key + "=") + key.size() + 1;
    const auto end = requirements.find(';', begin);
    return requirements.substr(0, begin) + value + (end == std::string::npos ? "" : requirements.substr(end));
}

TEST(RuntimeRequirementsVersionTest, SameMajorAndMinorVersionIsCompatible) {
    for (const auto& version : {major_minor + ".0",
                                major_minor + "." + std::to_string(OPENVINO_VERSION_PATCH),
                                major_minor + ".99",
                                major_minor + ".1-12345-abcdef",
                                major_minor + ".1.2-12345-abcdef",
                                std::string(ov::get_openvino_version().buildNumber)}) {
        EXPECT_TRUE(is_openvino_version_compatible(version)) << version;
    }
}

TEST(RuntimeRequirementsVersionTest, OtherMinorOrMajorOrMalformedVersionIsIncompatible) {
    for (const auto& version : {other_minor + ".0",
                                other_minor + ".0-12345-abcdef",
                                std::to_string(OPENVINO_VERSION_MAJOR - 1) + "." + minor + ".0",
                                std::to_string(OPENVINO_VERSION_MAJOR + 1) + "." + minor + ".0-12345-abcdef",
                                std::string{},
                                major,
                                major_minor,
                                major_minor + ".0.1",
                                major_minor + ".x",
                                "x" + major_minor + ".0",
                                major_minor + ".0.1.2-12345-abcdef",
                                major_minor + ".0-",
                                std::string("12345"),
                                "99999999999999999999." + minor + ".0"}) {
        EXPECT_FALSE(is_openvino_version_compatible(version)) << version;
    }
}

TEST(RuntimeRequirementsVersionTest, DescriptorOfOtherPatchVersionIsCompatible) {
    const auto requirements = plain_model_requirements();
    EXPECT_EQ(check_runtime_requirements(requirements), "");
    for (const auto& version : {major_minor + ".0", major_minor + ".99", major_minor + ".0-1-0123abc"}) {
        EXPECT_EQ(check_runtime_requirements(replace_field(requirements, "ov", version)), "") << version;
    }
}

TEST(RuntimeRequirementsVersionTest, DescriptorOfOtherMinorOrMajorVersionIsIncompatible) {
    const auto requirements = plain_model_requirements();
    for (const auto& version : {other_minor + ".0",
                                std::to_string(OPENVINO_VERSION_MAJOR + 1) + "." + minor + ".0",
                                std::string{},
                                major_minor,
                                major_minor + ".0.1"}) {
        EXPECT_NE(check_runtime_requirements(replace_field(requirements, "ov", version)).find("produced by OpenVINO"),
                  std::string::npos)
            << version;
    }
}

TEST(RuntimeRequirementsVersionTest, MismatchedDescriptorIsIncompatible) {
    const auto requirements = plain_model_requirements();
    const std::vector<std::string> incompatible = {
        replace_field(requirements, "arch", "unknown_arch"),
        replace_field(requirements, "caps", "unknown_capability"),
        replace_field(requirements, "meta", "1.0"),
        requirements + ";ops=ie_internal_opset::RMS",
        requirements.substr(0, requirements.find(";caps=")),
        requirements + ";ov=" + major_minor + ".0",
        "meta=1.0;ov=2026.4.0;isa=Intel AVX-512",
    };
    for (const auto& descriptor : incompatible) {
        EXPECT_FALSE(is_runtime_requirements_compatible(descriptor)) << descriptor;
    }
}

}  // namespace
