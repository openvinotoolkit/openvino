// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

#include "common_test_utils/common_utils.hpp"
#include "common_test_utils/file_utils.hpp"
#include "common_test_utils/subgraph_builders/conv_pool_relu.hpp"
#include "openvino/core/version.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/intel_cpu/properties.hpp"
#include "openvino/runtime/internal_properties.hpp"
#include "openvino/runtime/properties.hpp"
#include "shared_test_classes/base/ov_behavior_test_utils.hpp"

namespace {

class CompatibilityStringCPU : public ::testing::Test {
public:
    std::shared_ptr<ov::Model> model;

    void SetUp() override {
        model = ov::test::utils::make_conv_pool_relu();
    }
};

TEST_F(CompatibilityStringCPU, RuntimeRequirementsIsSupportedAndNonEmpty) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    ov::Core core;
    ov::CompiledModel compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = core.compile_model(model, ov::test::utils::DEVICE_CPU));

    auto supported = compiled_model.get_property(ov::supported_properties);
    ASSERT_NE(std::find(supported.begin(), supported.end(), ov::runtime_requirements.name()), supported.end());

    std::string requirements;
    OV_ASSERT_NO_THROW(requirements = compiled_model.get_property(ov::runtime_requirements));
    ASSERT_FALSE(requirements.empty());
}

TEST_F(CompatibilityStringCPU, CompatibilityCheckListedInSupportedProperties) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    ov::Core core;
    auto supported = core.get_property(ov::test::utils::DEVICE_CPU, ov::supported_properties);
    ASSERT_NE(std::find(supported.begin(), supported.end(), ov::compatibility_check.name()), supported.end());
}

TEST_F(CompatibilityStringCPU, GenerateAndCheckSupported) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    ov::Core core;
    ov::CompiledModel compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = core.compile_model(model, ov::test::utils::DEVICE_CPU));

    const auto requirements = compiled_model.get_property(ov::runtime_requirements);

    ov::CompatibilityCheck result = ov::CompatibilityCheck::NOT_APPLICABLE;
    OV_ASSERT_NO_THROW(result = core.get_property(ov::test::utils::DEVICE_CPU,
                                                  ov::compatibility_check,
                                                  {{ov::runtime_requirements.name(), requirements}}));
    ASSERT_EQ(result, ov::CompatibilityCheck::SUPPORTED);
}

TEST_F(CompatibilityStringCPU, TamperedRequirementsUnsupported) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    ov::Core core;
    ov::CompiledModel compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = core.compile_model(model, ov::test::utils::DEVICE_CPU));

    auto requirements = compiled_model.get_property(ov::runtime_requirements);
    requirements += ";tampered=1";

    ov::CompatibilityCheck result = ov::CompatibilityCheck::NOT_APPLICABLE;
    OV_ASSERT_NO_THROW(result = core.get_property(ov::test::utils::DEVICE_CPU,
                                                  ov::compatibility_check,
                                                  {{ov::runtime_requirements.name(), requirements}}));
    ASSERT_EQ(result, ov::CompatibilityCheck::UNSUPPORTED);
}

TEST_F(CompatibilityStringCPU, EmptyAndNoArgumentNotApplicable) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    ov::Core core;

    ov::CompatibilityCheck empty_result = ov::CompatibilityCheck::SUPPORTED;
    OV_ASSERT_NO_THROW(empty_result = core.get_property(ov::test::utils::DEVICE_CPU,
                                                        ov::compatibility_check,
                                                        {{ov::runtime_requirements.name(), std::string{}}}));
    ASSERT_EQ(empty_result, ov::CompatibilityCheck::NOT_APPLICABLE);

    ov::CompatibilityCheck missing_result = ov::CompatibilityCheck::SUPPORTED;
    OV_ASSERT_NO_THROW(missing_result = core.get_property(ov::test::utils::DEVICE_CPU, ov::compatibility_check));
    ASSERT_EQ(missing_result, ov::CompatibilityCheck::NOT_APPLICABLE);
}

TEST_F(CompatibilityStringCPU, ExportImportPreservesRequirements) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    ov::Core core;
    ov::CompiledModel compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = core.compile_model(model, ov::test::utils::DEVICE_CPU));
    const auto requirements = compiled_model.get_property(ov::runtime_requirements);

    std::stringstream blob;
    OV_ASSERT_NO_THROW(compiled_model.export_model(blob));

    ov::CompiledModel imported;
    OV_ASSERT_NO_THROW(imported = core.import_model(blob, ov::test::utils::DEVICE_CPU));

    std::string imported_requirements;
    OV_ASSERT_NO_THROW(imported_requirements = imported.get_property(ov::runtime_requirements));
    ASSERT_EQ(requirements, imported_requirements);
}

TEST_F(CompatibilityStringCPU, DescriptorBlockIsMagicGuardedInBlob) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    ov::Core core;
    ov::CompiledModel compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = core.compile_model(model, ov::test::utils::DEVICE_CPU));

    std::stringstream blob;
    OV_ASSERT_NO_THROW(compiled_model.export_model(blob));
    const std::string data = blob.str();

    constexpr uint64_t expected_magic = 0x4F564350555F5252ULL;  // "OVCPU_RR" in ASCII
    ASSERT_GE(data.size(), sizeof(expected_magic));

    uint64_t magic = 0;
    std::memcpy(&magic, data.data(), sizeof(magic));
    ASSERT_EQ(magic, expected_magic);
}

TEST_F(CompatibilityStringCPU, ImportRejectsCorruptedDescriptorHeader) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    ov::Core core;
    ov::CompiledModel compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = core.compile_model(model, ov::test::utils::DEVICE_CPU));

    std::stringstream good_blob;
    OV_ASSERT_NO_THROW(compiled_model.export_model(good_blob));
    const std::string original = good_blob.str();

    constexpr size_t magic_offset = 0;
    constexpr size_t version_offset = magic_offset + sizeof(uint64_t);
    ASSERT_GE(original.size(), version_offset + sizeof(uint32_t));

    std::stringstream blob(original);
    ov::CompiledModel imported;
    OV_ASSERT_NO_THROW(imported = core.import_model(blob, ov::test::utils::DEVICE_CPU));

    std::string magic_corrupted = original;
    magic_corrupted[magic_offset] ^= 0xFF;
    std::stringstream magic_corrupted_blob(magic_corrupted);
    EXPECT_THROW((void)core.import_model(magic_corrupted_blob, ov::test::utils::DEVICE_CPU), ov::Exception);

    std::string version_corrupted = original;
    const uint32_t bad_version = 0xFFFFFFFFu;
    std::memcpy(&version_corrupted[version_offset], &bad_version, sizeof(bad_version));
    std::stringstream version_corrupted_blob(version_corrupted);
    EXPECT_THROW((void)core.import_model(version_corrupted_blob, ov::test::utils::DEVICE_CPU), ov::Exception);
}

TEST_F(CompatibilityStringCPU, ImportRejectsMismatchedRuntimeRequirements) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    ov::Core core;
    ov::CompiledModel compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = core.compile_model(model, ov::test::utils::DEVICE_CPU));
    const auto requirements = compiled_model.get_property(ov::runtime_requirements);
    ASSERT_FALSE(requirements.empty());

    std::stringstream good_blob;
    OV_ASSERT_NO_THROW(compiled_model.export_model(good_blob));
    std::string data = good_blob.str();

    const size_t descriptor_offset = sizeof(uint64_t) + sizeof(uint32_t) + sizeof(uint64_t);
    ASSERT_GT(data.size(), descriptor_offset);

    std::stringstream blob(data);
    ov::CompiledModel imported;
    OV_ASSERT_NO_THROW(imported = core.import_model(blob, ov::test::utils::DEVICE_CPU));

    data[descriptor_offset] ^= 0x01;
    std::stringstream corrupted_blob(data);
    EXPECT_THROW((void)core.import_model(corrupted_blob, ov::test::utils::DEVICE_CPU), ov::Exception);
}

enum class ONNXRuntimeCompatibility {
    EP_NOT_APPLICABLE = 0,
    EP_SUPPORTED_OPTIMAL,
    EP_UNSUPPORTED,
};

ONNXRuntimeCompatibility to_onnx_runtime_compatibility(ov::CompatibilityCheck check) {
    switch (check) {
        case ov::CompatibilityCheck::SUPPORTED:
            return ONNXRuntimeCompatibility::EP_SUPPORTED_OPTIMAL;
        case ov::CompatibilityCheck::UNSUPPORTED:
            return ONNXRuntimeCompatibility::EP_UNSUPPORTED;
        case ov::CompatibilityCheck::NOT_APPLICABLE:
        default:
            return ONNXRuntimeCompatibility::EP_NOT_APPLICABLE;
    }
}

TEST_F(CompatibilityStringCPU, ONNXRuntimeFactoryValidationFlow) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    std::string descriptor;

    ov::Core producer_core;
    ov::CompiledModel compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = producer_core.compile_model(model, ov::test::utils::DEVICE_CPU));
    OV_ASSERT_NO_THROW(descriptor = compiled_model.get_property(ov::runtime_requirements));
    ASSERT_FALSE(descriptor.empty());

    std::stringstream channel;
    channel << descriptor;
    const std::string received = channel.str();
    ASSERT_EQ(descriptor, received) << "descriptor must round-trip byte-for-byte";

    ov::Core validator_core;
    ov::CompatibilityCheck matched = ov::CompatibilityCheck::NOT_APPLICABLE;
    OV_ASSERT_NO_THROW(matched = validator_core.get_property(ov::test::utils::DEVICE_CPU,
                                                             ov::compatibility_check,
                                                             {{ov::runtime_requirements.name(), received}}));
    EXPECT_EQ(to_onnx_runtime_compatibility(matched), ONNXRuntimeCompatibility::EP_SUPPORTED_OPTIMAL);

    ov::CompatibilityCheck tampered = ov::CompatibilityCheck::NOT_APPLICABLE;
    OV_ASSERT_NO_THROW(tampered =
                           validator_core.get_property(ov::test::utils::DEVICE_CPU,
                                                       ov::compatibility_check,
                                                       {{ov::runtime_requirements.name(), received + ";tampered=1"}}));
    EXPECT_EQ(to_onnx_runtime_compatibility(tampered), ONNXRuntimeCompatibility::EP_UNSUPPORTED);

    ov::CompatibilityCheck empty = ov::CompatibilityCheck::SUPPORTED;
    OV_ASSERT_NO_THROW(empty = validator_core.get_property(ov::test::utils::DEVICE_CPU,
                                                           ov::compatibility_check,
                                                           {{ov::runtime_requirements.name(), std::string{}}}));
    EXPECT_EQ(to_onnx_runtime_compatibility(empty), ONNXRuntimeCompatibility::EP_NOT_APPLICABLE);
}

std::string get_field(const std::string& requirements, const std::string& key) {
    const auto begin = requirements.find(key + "=") + key.size() + 1;
    return requirements.substr(begin, requirements.find(';', begin) - begin);
}

std::string replace_field(const std::string& requirements, const std::string& key, const std::string& value) {
    const auto begin = requirements.find(key + "=") + key.size() + 1;
    const auto end = requirements.find(';', begin);
    return requirements.substr(0, begin) + value + (end == std::string::npos ? "" : requirements.substr(end));
}

std::string with_other_minor(const std::string& version) {
    auto result = version;
    auto& digit = result[result.find('.', result.find('.') + 1) - 1];
    digit = digit == '0' ? '1' : static_cast<char>(digit - 1);
    return result;
}

std::string with_other_patch(const std::string& version) {
    auto result = version;
    auto& digit = result[std::min(result.find('-'), result.size()) - 1];
    digit = digit == '0' ? '1' : static_cast<char>(digit - 1);
    return result;
}

std::string with_major(const std::string& version, size_t major) {
    return std::to_string(major) + version.substr(version.find('.'));
}

std::string with_tweak(const std::string& build_number, const std::string& tweak = ".1") {
    const auto build_info = build_number.find('-');
    const auto patch_end = build_number.find('.', build_number.find('.', build_number.find('.') + 1) + 1);
    return build_number.substr(0, std::min(patch_end, build_info)) + tweak + build_number.substr(build_info);
}

std::string replace_blob_requirements(const std::string& blob, const std::string& requirements) {
    constexpr size_t size_offset = sizeof(uint64_t) + sizeof(uint32_t);
    uint64_t old_size = 0;
    std::memcpy(&old_size, blob.data() + size_offset, sizeof(old_size));
    const uint64_t new_size = requirements.size();
    std::string result = blob.substr(0, size_offset);
    result.append(reinterpret_cast<const char*>(&new_size), sizeof(new_size));
    result.append(requirements);
    result.append(blob.substr(size_offset + sizeof(uint64_t) + old_size));
    return result;
}

class VersionCompatibilityCPU : public CompatibilityStringCPU {
public:
    void SetUp() override {
        CompatibilityStringCPU::SetUp();
        compiled_model = core.compile_model(model, ov::test::utils::DEVICE_CPU);
        requirements = compiled_model.get_property(ov::runtime_requirements);
        version = get_field(requirements, "ov");
    }

    ov::CompatibilityCheck check(const std::string& requirements) {
        return core.get_property(ov::test::utils::DEVICE_CPU,
                                 ov::compatibility_check,
                                 {{ov::runtime_requirements.name(), requirements}});
    }

    ov::Core core;
    ov::CompiledModel compiled_model;
    std::string requirements;
    std::string version;
};

TEST_F(VersionCompatibilityCPU, DescriptorOfOtherPatchVersionSupported) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    const auto major_minor = std::to_string(OPENVINO_VERSION_MAJOR) + "." + std::to_string(OPENVINO_VERSION_MINOR);
    for (const auto& other : {with_other_patch(version), major_minor + ".0", major_minor + ".99"}) {
        EXPECT_EQ(check(replace_field(requirements, "ov", other)), ov::CompatibilityCheck::SUPPORTED) << other;
    }
}

TEST_F(VersionCompatibilityCPU, DescriptorOfOtherMinorOrMajorVersionUnsupported) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    for (const auto& other : {with_other_minor(version),
                              with_major(version, OPENVINO_VERSION_MAJOR - 1),
                              with_major(version, OPENVINO_VERSION_MAJOR + 1)}) {
        EXPECT_EQ(check(replace_field(requirements, "ov", other)), ov::CompatibilityCheck::UNSUPPORTED) << other;
    }
}

TEST_F(VersionCompatibilityCPU, MalformedOrMismatchedDescriptorUnsupported) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    const auto major = std::to_string(OPENVINO_VERSION_MAJOR);
    const auto major_minor = major + "." + std::to_string(OPENVINO_VERSION_MINOR);
    const std::vector<std::string> incompatible = {
        replace_field(requirements, "ov", ""),
        replace_field(requirements, "ov", major),
        replace_field(requirements, "ov", major_minor),
        replace_field(requirements, "ov", major_minor + ".0.1"),
        replace_field(requirements, "ov", major_minor + ".x"),
        replace_field(requirements, "ov", "x" + version),
        replace_field(requirements, "isa", "unknown isa"),
        replace_field(requirements, "meta", "2.0"),
        requirements.substr(0, requirements.find(";isa=")),
        requirements + ";",
        requirements + ";ov=" + version,
    };
    for (const auto& req : incompatible) {
        EXPECT_EQ(check(req), ov::CompatibilityCheck::UNSUPPORTED) << req;
    }
}

TEST_F(VersionCompatibilityCPU, ImportFollowsVersionCompatibility) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    std::stringstream blob_stream;
    compiled_model.export_model(blob_stream);
    const auto blob = blob_stream.str();

    std::stringstream other_patch(
        replace_blob_requirements(blob, replace_field(requirements, "ov", with_other_patch(version))));
    ov::CompiledModel imported;
    OV_ASSERT_NO_THROW(imported = core.import_model(other_patch, ov::test::utils::DEVICE_CPU));
    OV_ASSERT_NO_THROW(imported.create_infer_request().infer());

    std::stringstream other_minor(
        replace_blob_requirements(blob, replace_field(requirements, "ov", with_other_minor(version))));
    EXPECT_THROW((void)core.import_model(other_minor, ov::test::utils::DEVICE_CPU), ov::Exception);

    std::stringstream other_major(
        replace_blob_requirements(blob,
                                  replace_field(requirements, "ov", with_major(version, OPENVINO_VERSION_MAJOR + 1))));
    EXPECT_THROW((void)core.import_model(other_major, ov::test::utils::DEVICE_CPU), ov::Exception);
}

TEST_F(VersionCompatibilityCPU, CacheHeaderOfOtherPatchVersionSupported) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    const std::string build_number = ov::get_openvino_version().buildNumber;
    const auto supported = [&](const std::string& other) {
        return core
            .get_property(ov::test::utils::DEVICE_CPU,
                          ov::internal::compiled_model_runtime_properties_supported.name(),
                          {{ov::internal::compiled_model_runtime_properties.name(), "{OV_VERSION:" + other + "}"}})
            .as<bool>();
    };
    EXPECT_TRUE(supported(build_number));
    EXPECT_TRUE(supported(with_other_patch(build_number)));
    EXPECT_FALSE(supported(with_other_minor(build_number)));
    EXPECT_FALSE(supported(with_major(build_number, OPENVINO_VERSION_MAJOR - 1)));
    EXPECT_FALSE(supported(with_major(build_number, OPENVINO_VERSION_MAJOR + 1)));
    EXPECT_FALSE(supported("x" + build_number));
    EXPECT_TRUE(supported(with_tweak(build_number)));
    EXPECT_TRUE(supported(with_tweak(with_other_patch(build_number))));
    EXPECT_FALSE(supported(with_tweak(with_other_minor(build_number))));
    EXPECT_FALSE(supported(with_tweak(with_major(build_number, OPENVINO_VERSION_MAJOR + 1))));
    EXPECT_FALSE(supported(with_tweak(build_number, ".1.2")));
}

TEST_F(VersionCompatibilityCPU, CacheOfOtherPatchVersionIsReused) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    const std::string cache_dir = ov::test::utils::generateTestFilePrefix() + "_cpu_version_cache";
    const std::string build_number = ov::get_openvino_version().buildNumber;
    const auto compile = [&] {
        ov::Core cache_core;
        cache_core.set_property(ov::cache_dir(cache_dir));
        return cache_core.compile_model(model, ov::test::utils::DEVICE_CPU).get_property(ov::loaded_from_cache);
    };
    std::string cached_build_number = build_number;
    const auto rewrite_cache = [&](const std::string& other_build_number) {
        const auto blobs = ov::test::utils::listFilesWithExt(cache_dir, "blob");
        ASSERT_EQ(blobs.size(), 1u);
        std::string content;
        {
            std::ifstream in(blobs[0], std::ios::binary);
            content.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        }
        const auto replace = [&](const std::string& from, const std::string& to) {
            const auto pos = content.find(from);
            ASSERT_NE(pos, std::string::npos) << from;
            content.replace(pos, from.size(), to);
        };
        const auto short_version = [](const std::string& build) {
            const auto numbers = build.substr(0, build.find('-'));
            return numbers.substr(0, numbers.find('.', numbers.find('.', numbers.find('.') + 1) + 1));
        };
        replace("OV_VERSION:" + cached_build_number, "OV_VERSION:" + other_build_number);
        replace("ov=" + short_version(cached_build_number) + ";", "ov=" + short_version(other_build_number) + ";");
        cached_build_number = other_build_number;
        std::filesystem::permissions(blobs[0], std::filesystem::perms::owner_write, std::filesystem::perm_options::add);
        std::ofstream out(blobs[0], std::ios::binary);
        out.write(content.data(), static_cast<std::streamsize>(content.size()));
    };

    ov::test::utils::removeFilesWithExt(cache_dir, "blob");
    EXPECT_FALSE(compile());
    EXPECT_TRUE(compile());

    rewrite_cache(with_other_patch(build_number));
    EXPECT_TRUE(compile());

    rewrite_cache(with_other_minor(build_number));
    EXPECT_FALSE(compile());
    EXPECT_TRUE(compile());
    cached_build_number = build_number;

    rewrite_cache(with_major(build_number, OPENVINO_VERSION_MAJOR + 1));
    EXPECT_FALSE(compile());
    EXPECT_TRUE(compile());

    ov::test::utils::removeFilesWithExt(cache_dir, "blob");
    ov::test::utils::removeDir(cache_dir);
}

}  // namespace
