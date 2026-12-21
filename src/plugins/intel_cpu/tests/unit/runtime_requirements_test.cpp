// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "cpu/platform.hpp"
#include "openvino/core/version.hpp"
#include "utils/graph_serializer/serializer.hpp"

using namespace ov::intel_cpu;

namespace {

const std::string major = std::to_string(OPENVINO_VERSION_MAJOR);
const std::string minor = std::to_string(OPENVINO_VERSION_MINOR);
const std::string major_minor = major + "." + minor;
const std::string other_minor = major + "." + std::to_string(OPENVINO_VERSION_MINOR + 1);

std::string descriptor(const std::string& meta, const std::string& version, const std::string& isa) {
    return "meta=" + meta + ";ov=" + version + ";isa=" + isa;
}

std::string descriptor(const std::string& version) {
    return descriptor("1.0", version, dnnl::impl::cpu::platform::get_isa_info());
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
    EXPECT_TRUE(is_runtime_requirements_compatible(build_runtime_requirements()));
    for (const auto& version : {major_minor + ".0", major_minor + ".99"}) {
        EXPECT_TRUE(is_runtime_requirements_compatible(descriptor(version))) << version;
    }
}

TEST(RuntimeRequirementsVersionTest, MalformedOrMismatchedDescriptorIsIncompatible) {
    const auto version = major_minor + ".0";
    const auto isa = dnnl::impl::cpu::platform::get_isa_info();
    const std::vector<std::string> incompatible = {
        std::string{},
        descriptor(other_minor + ".0"),
        descriptor(std::to_string(OPENVINO_VERSION_MAJOR + 1) + "." + minor + ".0"),
        descriptor(""),
        descriptor(major_minor),
        descriptor("2.0", version, isa),
        descriptor("1.0", version, "unknown isa"),
        "meta=1.0;ov=" + version,
        descriptor(version) + ";",
        descriptor(version) + ";ov=" + version,
        descriptor(version) + ";extra=1",
        "meta=1.0;ov=" + version + ";isa",
    };
    for (const auto& requirements : incompatible) {
        EXPECT_FALSE(is_runtime_requirements_compatible(requirements)) << requirements;
    }
}

}  // namespace
