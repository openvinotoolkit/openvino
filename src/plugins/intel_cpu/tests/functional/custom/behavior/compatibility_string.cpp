// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common_test_utils/common_utils.hpp"
#include "common_test_utils/file_utils.hpp"
#include "common_test_utils/subgraph_builders/conv_pool_relu.hpp"
#include "internal_properties.hpp"
#include "openvino/core/log.hpp"
#include "openvino/core/version.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/softmax.hpp"
#include "openvino/op/sqrt.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/intel_cpu/properties.hpp"
#include "openvino/runtime/internal_properties.hpp"
#include "openvino/runtime/properties.hpp"
#include "openvino/runtime/system_conf.hpp"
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
    ASSERT_GE(original.size(), magic_offset + sizeof(uint64_t));

    std::stringstream blob(original);
    ov::CompiledModel imported;
    OV_ASSERT_NO_THROW(imported = core.import_model(blob, ov::test::utils::DEVICE_CPU));

    std::string magic_corrupted = original;
    magic_corrupted[magic_offset] ^= 0xFF;
    std::stringstream magic_corrupted_blob(magic_corrupted);
    EXPECT_THROW((void)core.import_model(magic_corrupted_blob, ov::test::utils::DEVICE_CPU), ov::Exception);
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

    const size_t descriptor_offset = sizeof(uint64_t) + sizeof(uint64_t);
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
    OV_ASSERT_NO_THROW(tampered = validator_core.get_property(ov::test::utils::DEVICE_CPU,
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
    const auto begin = requirements.find(key + "=");
    if (begin == std::string::npos) {
        return {};
    }
    const auto value_begin = begin + key.size() + 1;
    return requirements.substr(value_begin, requirements.find(';', value_begin) - value_begin);
}

std::string replace_field(const std::string& requirements, const std::string& key, const std::string& value) {
    const auto begin = requirements.find(key + "=") + key.size() + 1;
    const auto end = requirements.find(';', begin);
    return requirements.substr(0, begin) + value + (end == std::string::npos ? "" : requirements.substr(end));
}

std::string replace_blob_requirements(const std::string& blob, const std::string& requirements) {
    constexpr size_t size_offset = sizeof(uint64_t);
    uint64_t old_size = 0;
    std::memcpy(&old_size, blob.data() + size_offset, sizeof(old_size));
    const uint64_t new_size = requirements.size();
    std::string result = blob.substr(0, size_offset);
    result.append(reinterpret_cast<const char*>(&new_size), sizeof(new_size));
    result.append(requirements);
    result.append(blob.substr(size_offset + sizeof(uint64_t) + old_size));
    return result;
}

[[maybe_unused]] std::shared_ptr<ov::Model> make_rms_model() {
    auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 16, 128});
    auto power = std::make_shared<ov::op::v1::Power>(data, ov::op::v0::Constant::create(ov::element::f32, {}, {2.f}));
    auto mean = std::make_shared<ov::op::v1::ReduceMean>(power,
                                                         ov::op::v0::Constant::create(ov::element::i64, {1}, {-1}),
                                                         true);
    auto eps = std::make_shared<ov::op::v1::Add>(mean, ov::op::v0::Constant::create(ov::element::f32, {}, {1e-5f}));
    auto norm = std::make_shared<ov::op::v1::Divide>(data, std::make_shared<ov::op::v0::Sqrt>(eps));
    auto gamma = ov::op::v0::Constant::create(ov::element::f32, {128}, std::vector<float>(128, 0.5f));
    auto result = std::make_shared<ov::op::v1::Multiply>(norm, gamma);
    return std::make_shared<ov::Model>(ov::OutputVector{result}, ov::ParameterVector{data});
}

std::string read_file(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

ov::CompatibilityCheck check_requirements(ov::Core& core, const std::string& requirements) {
    return core.get_property(ov::test::utils::DEVICE_CPU,
                             ov::compatibility_check,
                             {{ov::runtime_requirements.name(), requirements}});
}

class RuntimeRequirementsCPU : public CompatibilityStringCPU {
public:
    void SetUp() override {
        CompatibilityStringCPU::SetUp();
        compiled_model = core.compile_model(model, ov::test::utils::DEVICE_CPU);
        requirements = compiled_model.get_property(ov::runtime_requirements);
    }

    ov::Core core;
    ov::CompiledModel compiled_model;
    std::string requirements;
};

TEST_F(RuntimeRequirementsCPU, smoke_DescriptorFormat) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    EXPECT_EQ(requirements.rfind("meta=2.0;", 0), 0u) << requirements;
    const std::string version = std::to_string(OPENVINO_VERSION_MAJOR) + "." + std::to_string(OPENVINO_VERSION_MINOR) +
                                "." + std::to_string(OPENVINO_VERSION_PATCH);
    EXPECT_EQ(get_field(requirements, "ov"), version) << requirements;
    EXPECT_FALSE(get_field(requirements, "arch").empty()) << requirements;
    EXPECT_NE(requirements.find(";caps="), std::string::npos) << requirements;
    EXPECT_EQ(requirements.find("ops="), std::string::npos) << requirements;
    EXPECT_LE(requirements.size(), 4096u);
}

TEST_F(RuntimeRequirementsCPU, smoke_PlainModelHasNoCapabilityRequirements) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    const auto fp32_model =
        core.compile_model(model, ov::test::utils::DEVICE_CPU, ov::hint::inference_precision(ov::element::f32));
    const auto fp32_requirements = fp32_model.get_property(ov::runtime_requirements);
    EXPECT_EQ(get_field(fp32_requirements, "caps"), "") << fp32_requirements;
}

std::string with_other_minor(const std::string& version) {
    auto result = version;
    auto& digit = result[result.find('.', result.find('.') + 1) - 1];
    digit = digit == '0' ? '1' : static_cast<char>(digit - 1);
    return result;
}

std::string with_other_patch(const std::string& version) {
    auto result = version;
    const auto patch_end =
        std::min({result.find('.', result.find('.', result.find('.') + 1) + 1), result.find('-'), result.size()});
    auto& digit = result[patch_end - 1];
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

TEST_F(RuntimeRequirementsCPU, smoke_ProducerVersionOfOtherPatchSupported) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    const auto version = get_field(requirements, "ov");
    const auto major_minor = std::to_string(OPENVINO_VERSION_MAJOR) + "." + std::to_string(OPENVINO_VERSION_MINOR);
    for (const auto& other :
         {with_other_patch(version), major_minor + ".0", major_minor + ".99", version + "-1-0123abc"}) {
        EXPECT_EQ(check_requirements(core, replace_field(requirements, "ov", other)), ov::CompatibilityCheck::SUPPORTED)
            << other;
    }
}

TEST_F(RuntimeRequirementsCPU, smoke_ProducerVersionOfOtherMinorOrMajorOrMalformedUnsupported) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    const auto version = get_field(requirements, "ov");
    const auto major = std::to_string(OPENVINO_VERSION_MAJOR);
    const auto major_minor = major + "." + std::to_string(OPENVINO_VERSION_MINOR);
    for (const auto& other : {with_other_minor(version),
                              with_major(version, OPENVINO_VERSION_MAJOR - 1),
                              with_major(version, OPENVINO_VERSION_MAJOR + 1),
                              std::string{},
                              major,
                              major_minor,
                              major_minor + ".0.1",
                              major_minor + ".x",
                              "x" + version}) {
        EXPECT_EQ(check_requirements(core, replace_field(requirements, "ov", other)),
                  ov::CompatibilityCheck::UNSUPPORTED)
            << other;
    }
}

TEST_F(RuntimeRequirementsCPU, smoke_MismatchesUnsupported) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    const std::vector<std::string> incompatible = {
        replace_field(requirements, "arch", "unknown_arch"),
        replace_field(requirements, "caps", "unknown_capability"),
        replace_field(requirements, "meta", "1.0"),
        requirements + ";ops=ie_internal_opset::RMS",
        requirements.substr(0, requirements.find(";caps=")),
        "meta=1.0;ov=2026.4.0;isa=Intel AVX-512",
    };
    for (const auto& req : incompatible) {
        EXPECT_EQ(check_requirements(core, req), ov::CompatibilityCheck::UNSUPPORTED) << req;
    }
}

TEST_F(RuntimeRequirementsCPU, smoke_ImportFollowsRequirements) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    std::stringstream blob_stream;
    compiled_model.export_model(blob_stream);
    const auto blob = blob_stream.str();

    std::stringstream same_blob(blob);
    ov::CompiledModel imported;
    OV_ASSERT_NO_THROW(imported = core.import_model(same_blob, ov::test::utils::DEVICE_CPU));
    EXPECT_EQ(imported.get_property(ov::runtime_requirements), requirements);

    const auto version = get_field(requirements, "ov");
    const auto other_patch = replace_field(requirements, "ov", with_other_patch(version));
    const auto other_patch_blob = replace_blob_requirements(blob, other_patch);
    std::stringstream other_patch_stream(other_patch_blob);
    OV_ASSERT_NO_THROW(imported = core.import_model(other_patch_stream, ov::test::utils::DEVICE_CPU));
    EXPECT_EQ(imported.get_property(ov::runtime_requirements), other_patch);
    OV_ASSERT_NO_THROW(imported.create_infer_request().infer());

    ov::Tensor other_patch_tensor(ov::element::u8, ov::Shape{other_patch_blob.size()});
    std::memcpy(other_patch_tensor.data(), other_patch_blob.data(), other_patch_blob.size());
    OV_ASSERT_NO_THROW((void)core.import_model(other_patch_tensor, ov::test::utils::DEVICE_CPU));

    for (const auto& other_version : {with_other_minor(version), with_major(version, OPENVINO_VERSION_MAJOR + 1)}) {
        SCOPED_TRACE(other_version);
        const auto other_blob = replace_blob_requirements(blob, replace_field(requirements, "ov", other_version));
        std::stringstream other_stream(other_blob);
        OV_EXPECT_THROW((void)core.import_model(other_stream, ov::test::utils::DEVICE_CPU),
                        ov::Exception,
                        testing::HasSubstr("produced by OpenVINO"));

        ov::Tensor other_tensor(ov::element::u8, ov::Shape{other_blob.size()});
        std::memcpy(other_tensor.data(), other_blob.data(), other_blob.size());
        OV_EXPECT_THROW((void)core.import_model(other_tensor, ov::test::utils::DEVICE_CPU),
                        ov::Exception,
                        testing::HasSubstr("produced by OpenVINO"));
    }
}

TEST_F(RuntimeRequirementsCPU, smoke_CacheHeaderOfOtherPatchVersionSupported) {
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

TEST_F(RuntimeRequirementsCPU, smoke_CacheOfOtherPatchVersionIsReused) {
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
        std::string content = read_file(blobs[0]);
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

TEST_F(RuntimeRequirementsCPU, smoke_CacheEntryIsPerPrecisionHint) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    const std::string cache_dir = ov::test::utils::generateTestFilePrefix() + "_cpu_hint_cache";
    const std::vector<ov::AnyMap> configs = {
        {ov::hint::inference_precision(ov::element::f32)},
        {ov::hint::inference_precision(ov::element::bf16)},
        {ov::hint::execution_mode(ov::hint::ExecutionMode::ACCURACY)},
        {ov::hint::execution_mode(ov::hint::ExecutionMode::PERFORMANCE)},
    };
    const auto fresh_precision = [&](const ov::AnyMap& config) {
        return core.compile_model(model, ov::test::utils::DEVICE_CPU, config)
            .get_property(ov::hint::inference_precision);
    };
    ov::test::utils::removeFilesWithExt(cache_dir, "blob");
    for (const bool cached : {false, true}) {
        for (const auto& config : configs) {
            ov::Core cache_core;
            cache_core.set_property(ov::cache_dir(cache_dir));
            const auto compiled_model = cache_core.compile_model(model, ov::test::utils::DEVICE_CPU, config);
            EXPECT_EQ(compiled_model.get_property(ov::hint::inference_precision), fresh_precision(config))
                << config.begin()->first << " " << config.begin()->second.as<std::string>();
            if (cached) {
                EXPECT_TRUE(compiled_model.get_property(ov::loaded_from_cache));
            }
        }
    }
    ov::test::utils::removeFilesWithExt(cache_dir, "blob");
    ov::test::utils::removeDir(cache_dir);
}

TEST_F(CompatibilityStringCPU, smoke_RMSRequiresAvx2) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
#if defined(OPENVINO_ARCH_X86_64)
    if (!ov::with_cpu_x86_avx2()) {
        GTEST_SKIP() << "RMS is decomposed without avx2";
    }
    ov::Core core;
    auto compiled_model = core.compile_model(make_rms_model(), ov::test::utils::DEVICE_CPU);
    const auto requirements = compiled_model.get_property(ov::runtime_requirements);
    EXPECT_EQ(get_field(requirements, "caps"), "ov.avx2") << requirements;
    EXPECT_EQ(check_requirements(core, requirements), ov::CompatibilityCheck::SUPPORTED);
#else
    GTEST_SKIP() << "x86_64 only";
#endif
}

TEST_F(CompatibilityStringCPU, smoke_CacheKeyIsPerCpuModel) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    ov::Core core;
    const auto caching_properties = core.get_property(ov::test::utils::DEVICE_CPU, ov::internal::caching_properties);
    EXPECT_NE(std::find(caching_properties.begin(), caching_properties.end(), ov::device::full_name.name()),
              caching_properties.end());
}

ov::AnyMap plain_blob_config(ov::AnyMap config = {}) {
    ov::EncryptionCallbacks identity;
    identity.encrypt = [](const std::string& str) {
        return str;
    };
    identity.decrypt = identity.encrypt;
    config.emplace(ov::cache_encryption_callbacks(identity));
    return config;
}

std::string export_blob(ov::CompiledModel& compiled_model) {
    std::stringstream stream;
    compiled_model.export_model(stream);
    return stream.str();
}

ov::element::Type imported_precision(ov::Core& core, const std::string& blob, const ov::AnyMap& config) {
    std::stringstream stream(blob);
    return core.import_model(stream, ov::test::utils::DEVICE_CPU, plain_blob_config(config))
        .get_property(ov::hint::inference_precision);
}

TEST_F(RuntimeRequirementsCPU, smoke_InferencePrecisionOfProducerIsKeptOnImport) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    auto f32_model = core.compile_model(model,
                                        ov::test::utils::DEVICE_CPU,
                                        plain_blob_config({ov::hint::inference_precision(ov::element::f32)}));
    const auto f32_blob = export_blob(f32_model);
    EXPECT_NE(f32_blob.find("intel_cpu_producer_info"), std::string::npos);
    EXPECT_EQ(imported_precision(core, f32_blob, {}), ov::element::f32);
    EXPECT_EQ(imported_precision(core, f32_blob, {ov::hint::inference_precision(ov::element::bf16)}), ov::element::f32);

    auto accuracy_model =
        core.compile_model(model,
                           ov::test::utils::DEVICE_CPU,
                           plain_blob_config({ov::hint::execution_mode(ov::hint::ExecutionMode::ACCURACY)}));
    EXPECT_EQ(imported_precision(core, export_blob(accuracy_model), {}), ov::element::dynamic);

    if (ov::with_cpu_x86_bfloat16()) {
        auto bf16_model = core.compile_model(model,
                                             ov::test::utils::DEVICE_CPU,
                                             plain_blob_config({ov::hint::inference_precision(ov::element::bf16)}));
        EXPECT_EQ(imported_precision(core, export_blob(bf16_model), {ov::hint::inference_precision(ov::element::f32)}),
                  ov::element::bf16);
    }
}

TEST_F(RuntimeRequirementsCPU, smoke_LowPrecisionRequirementIsPerNode) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
#if defined(OPENVINO_ARCH_X86_64)
    using Body = std::function<ov::Output<ov::Node>(const std::shared_ptr<ov::Node>&)>;
    const auto caps_of = [&](const ov::element::Type& precision, const Body& body) {
        auto data = std::make_shared<ov::op::v0::Parameter>(precision, ov::Shape{1, 3, 8, 8});
        auto low_precision_model = std::make_shared<ov::Model>(ov::OutputVector{body(data)}, ov::ParameterVector{data});
        const auto requirements = core.compile_model(low_precision_model,
                                                     ov::test::utils::DEVICE_CPU,
                                                     ov::hint::execution_mode(ov::hint::ExecutionMode::ACCURACY),
                                                     ov::intel_cpu::snippets_mode(ov::intel_cpu::SnippetsMode::DISABLE))
                                      .get_property(ov::runtime_requirements);
        return "," + get_field(requirements, "caps") + ",";
    };
    const Body softmax = [](const std::shared_ptr<ov::Node>& data) {
        return std::make_shared<ov::op::v8::Softmax>(data, 1);
    };
    const Body concat = [](const std::shared_ptr<ov::Node>& data) {
        return std::make_shared<ov::op::v0::Concat>(ov::OutputVector{data, data}, 1);
    };
    const Body relu = [](const std::shared_ptr<ov::Node>& data) {
        return std::make_shared<ov::op::v0::Relu>(data);
    };
    bool tested = false;
    for (const auto& [precision, supported] : {std::pair{ov::element::bf16, ov::with_cpu_x86_avx512_core()},
                                               std::pair{ov::element::f16, ov::with_cpu_x86_avx512_core_fp16()}}) {
        if (!supported) {
            continue;
        }
        tested = true;
        SCOPED_TRACE(precision.to_string());
        const auto cap = "," + precision.to_string() + ",";
        EXPECT_NE(caps_of(precision, softmax).find(cap), std::string::npos);
        EXPECT_EQ(caps_of(precision, concat).find(cap), std::string::npos);
        EXPECT_EQ(caps_of(precision, relu).find(cap) != std::string::npos, precision == ov::element::bf16);
    }
    if (!tested) {
        GTEST_SKIP() << "the bf16 / f16 tensors are converted to f32 without bf16 / f16 support";
    }
#elif defined(OPENVINO_ARCH_ARM64)
    if (!ov::with_cpu_neon_fp16()) {
        GTEST_SKIP() << "the f16 tensors are converted to f32 without f16 support";
    }
    const auto caps_of = [&](const std::function<ov::Output<ov::Node>(const ov::Output<ov::Node>&)>& body) {
        auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 3, 8, 8});
        auto f16_model = std::make_shared<ov::Model>(ov::OutputVector{body(data)}, ov::ParameterVector{data});
        const auto requirements = core.compile_model(f16_model,
                                                     ov::test::utils::DEVICE_CPU,
                                                     ov::hint::inference_precision(ov::element::f16),
                                                     ov::intel_cpu::snippets_mode(ov::intel_cpu::SnippetsMode::DISABLE))
                                      .get_property(ov::runtime_requirements);
        return "," + get_field(requirements, "caps") + ",";
    };
    const auto softmax = caps_of([](const ov::Output<ov::Node>& data) {
        return std::make_shared<ov::op::v8::Softmax>(data, 1);
    });
    const auto concat = caps_of([](const ov::Output<ov::Node>& data) {
        return std::make_shared<ov::op::v0::Concat>(ov::OutputVector{data, data}, 1);
    });
    const auto relu = caps_of([](const ov::Output<ov::Node>& data) {
        return std::make_shared<ov::op::v0::Relu>(data);
    });
    EXPECT_NE(softmax.find(",f16,"), std::string::npos) << softmax;
    EXPECT_EQ(concat.find(",f16,"), std::string::npos) << concat;
    EXPECT_EQ(relu.find(",f16,"), std::string::npos) << relu;
#else
    GTEST_SKIP() << "x86_64 and arm64 only";
#endif
}

TEST_F(RuntimeRequirementsCPU, smoke_ConvertedLowPrecisionInputNeedsNoHardware) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    const std::string cache_dir = ov::test::utils::generateTestFilePrefix() + "_cpu_converted_input_cache";
    for (const auto& precision : {ov::element::bf16, ov::element::f16}) {
        SCOPED_TRACE(precision.to_string());
        auto data = std::make_shared<ov::op::v0::Parameter>(precision, ov::Shape{1, 3, 8, 8});
        auto convert = std::make_shared<ov::op::v0::Convert>(data, ov::element::f32);
        auto relu = std::make_shared<ov::op::v0::Relu>(convert);
        auto converted_model = std::make_shared<ov::Model>(ov::OutputVector{relu}, ov::ParameterVector{data});
        const ov::AnyMap config{ov::hint::inference_precision(ov::element::f32)};

        auto compiled = core.compile_model(converted_model, ov::test::utils::DEVICE_CPU, config);
        const auto requirements = compiled.get_property(ov::runtime_requirements);
        const auto caps = "," + get_field(requirements, "caps") + ",";
        EXPECT_EQ(caps.find("," + precision.to_string() + ","), std::string::npos) << requirements;
        std::stringstream blob;
        compiled.export_model(blob);
        EXPECT_NO_THROW(core.import_model(blob, ov::test::utils::DEVICE_CPU, config));

        ov::test::utils::removeFilesWithExt(cache_dir, "blob");
        ov::Core cache_core;
        cache_core.set_property(ov::cache_dir(cache_dir));
        cache_core.compile_model(converted_model, ov::test::utils::DEVICE_CPU, config);
        EXPECT_TRUE(cache_core.compile_model(converted_model, ov::test::utils::DEVICE_CPU, config)
                        .get_property(ov::loaded_from_cache));
    }
    ov::test::utils::removeFilesWithExt(cache_dir, "blob");
    ov::test::utils::removeDir(cache_dir);
}

TEST_F(RuntimeRequirementsCPU, smoke_SnippetsMatMulRequirementIsPerPrecision) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
#if defined(OPENVINO_ARCH_ARM64)
    if (!ov::with_cpu_neon_fp16()) {
        GTEST_SKIP() << "the f16 tensors are converted to f32 without f16 support";
    }
    const auto caps_of = [&](bool with_matmul) {
        auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 4, 16, 32});
        std::shared_ptr<ov::Node> result;
        if (with_matmul) {
            auto scores = std::make_shared<ov::op::v0::MatMul>(data, data, false, true);
            auto softmax = std::make_shared<ov::op::v8::Softmax>(scores, -1);
            result = std::make_shared<ov::op::v0::MatMul>(softmax, data);
        } else {
            result = std::make_shared<ov::op::v1::Add>(std::make_shared<ov::op::v0::Relu>(data), data);
        }
        auto f16_model = std::make_shared<ov::Model>(ov::OutputVector{result}, ov::ParameterVector{data});
        const auto requirements =
            core.compile_model(f16_model, ov::test::utils::DEVICE_CPU, ov::hint::inference_precision(ov::element::f16))
                .get_property(ov::runtime_requirements);
        return "," + get_field(requirements, "caps") + ",";
    };
    const auto mha = caps_of(true);
    const auto eltwise = caps_of(false);
    EXPECT_NE(mha.find(",f16,"), std::string::npos) << mha;
    EXPECT_EQ(eltwise.find(",f16,"), std::string::npos) << eltwise;
#else
    GTEST_SKIP() << "arm64 only";
#endif
}

TEST_F(RuntimeRequirementsCPU, smoke_ArmCapabilitiesFollowTheHost) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
#if defined(OPENVINO_ARCH_ARM64)
    const auto with_caps = [&](const std::string& caps) {
        return requirements.substr(0, requirements.find(";caps=")) + ";caps=" + caps;
    };
    const auto supported = ov::CompatibilityCheck::SUPPORTED;
    EXPECT_EQ(check_requirements(core, with_caps("ov.sve")) == supported, ov::with_cpu_sve());
    EXPECT_EQ(check_requirements(core, with_caps("ov.dotprod")) == supported, ov::with_cpu_arm_dotprod());
    EXPECT_EQ(check_requirements(core, with_caps("f16")) == supported, ov::with_cpu_neon_fp16());
#else
    GTEST_SKIP() << "arm64 only";
#endif
}

TEST_F(RuntimeRequirementsCPU, smoke_DynamicQuantizationGroupSizeIsKeptOnImport) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    constexpr auto per_token = std::numeric_limits<uint64_t>::max();
    // i8 weights with per-channel f32 scales, becomes FullyConnectedCompressed (KleidiAI on arm64 with per-token
    // dynamic quantization)
    constexpr size_t ic = 64;
    constexpr size_t oc = 32;
    auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{4, ic});
    auto weights = ov::op::v0::Constant::create(ov::element::i8, {oc, ic}, std::vector<int8_t>(ic * oc, 3));
    auto convert = std::make_shared<ov::op::v0::Convert>(weights, ov::element::f32);
    auto scale = ov::op::v0::Constant::create(ov::element::f32, {oc, 1}, std::vector<float>(oc, 0.01f));
    auto decompressed = std::make_shared<ov::op::v1::Multiply>(convert, scale);
    auto matmul = std::make_shared<ov::op::v0::MatMul>(data, decompressed, false, true);
    auto fc_model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{data});

    auto compiled = core.compile_model(fc_model,
                                       ov::test::utils::DEVICE_CPU,
                                       plain_blob_config({ov::hint::inference_precision(ov::element::f32),
                                                          ov::hint::dynamic_quantization_group_size(per_token)}));
    const auto blob = export_blob(compiled);
    for (const auto& import_config : {ov::AnyMap{}, ov::AnyMap{ov::hint::dynamic_quantization_group_size(32)}}) {
        std::stringstream stream(blob);
        auto imported = core.import_model(stream, ov::test::utils::DEVICE_CPU, plain_blob_config(import_config));
        EXPECT_EQ(imported.get_property(ov::hint::dynamic_quantization_group_size), per_token);
        auto request = imported.create_infer_request();
        EXPECT_NO_THROW(request.infer());
    }
    const auto caching_properties = core.get_property(ov::test::utils::DEVICE_CPU, ov::internal::caching_properties);
    EXPECT_NE(std::find(caching_properties.begin(),
                        caching_properties.end(),
                        ov::hint::dynamic_quantization_group_size.name()),
              caching_properties.end());
}

TEST_F(RuntimeRequirementsCPU, smoke_ExactIsaCapabilityChecksTheHost) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    const std::string exact_isa = "dnnl.exact_isa.0123456789abcdef";
    EXPECT_EQ(check_requirements(core, replace_field(requirements, "caps", exact_isa)),
              ov::CompatibilityCheck::UNSUPPORTED);
    EXPECT_EQ(check_requirements(core, replace_field(requirements, "caps", "dnnl.exact_isa.")),
              ov::CompatibilityCheck::UNSUPPORTED);
}

class LogCapture {
public:
    LogCapture()
        : m_callback([this](std::string_view message) {
              m_log += message;
              m_log += '\n';
          }) {
        ov::util::set_log_callback(m_callback);
    }
    ~LogCapture() {
        ov::util::reset_log_callback();
    }
    LogCapture(const LogCapture&) = delete;
    LogCapture& operator=(const LogCapture&) = delete;

    [[nodiscard]] const std::string& log() const {
        return m_log;
    }

private:
    std::string m_log;
    std::function<void(std::string_view)> m_callback;
};

std::string with_less_capable_producer(std::string blob) {
    const auto key_pos = blob.find("HOST_CAPABILITIES");
    if (key_pos == std::string::npos) {
        return {};
    }
    const auto begin = blob.find('"', key_pos) + 1;
    const auto end = blob.find('"', begin);
    if (begin == 0 || end == std::string::npos || end == begin) {
        return {};
    }
    std::fill(blob.begin() + begin, blob.begin() + end, 'x');
    return blob;
}

TEST_F(RuntimeRequirementsCPU, smoke_ImportOnMoreCapableHostWarns) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    auto f32_model = core.compile_model(model,
                                        ov::test::utils::DEVICE_CPU,
                                        plain_blob_config({ov::hint::inference_precision(ov::element::f32)}));
    const auto blob = export_blob(f32_model);
    const auto warning = "produced on a less capable CPU";
    const ov::AnyMap warn = {ov::log::level(ov::log::Level::WARNING)};
    const auto import_log = [&](const std::string& blob_to_import, const ov::AnyMap& config) {
        LogCapture capture;
        std::stringstream stream(blob_to_import);
        auto imported = core.import_model(stream, ov::test::utils::DEVICE_CPU, plain_blob_config(config));
        (void)imported.create_infer_request();
        return capture.log();
    };
    EXPECT_EQ(import_log(blob, warn).find(warning), std::string::npos);

    const auto other_blob = with_less_capable_producer(blob);
    if (other_blob.empty()) {
        GTEST_SKIP() << "the host has none of the capabilities, no CPU is less capable";
    }
    EXPECT_EQ(import_log(other_blob, {}).find(warning), std::string::npos);
    const auto log = import_log(other_blob, warn);
    EXPECT_NE(log.find(warning), std::string::npos) << log;
#if defined(OPENVINO_ARCH_X86_64)
    if (ov::with_cpu_x86_avx2()) {
        EXPECT_NE(log.find("ov.avx2"), std::string::npos) << log;
    }
#endif
}

TEST_F(RuntimeRequirementsCPU, smoke_ConflictingImportPrecisionWarns) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    const auto resolved_bf16 =
        core.compile_model(model, ov::test::utils::DEVICE_CPU, ov::hint::inference_precision(ov::element::bf16))
            .get_property(ov::hint::inference_precision);
    auto f32_model = core.compile_model(model,
                                        ov::test::utils::DEVICE_CPU,
                                        plain_blob_config({ov::hint::inference_precision(ov::element::f32)}));
    const auto f32_blob = export_blob(f32_model);
    const auto warning = "requested inference precision";
    const auto import_log = [&](const std::string& blob_to_import, const ov::AnyMap& config) {
        LogCapture capture;
        std::stringstream stream(blob_to_import);
        auto imported = core.import_model(stream, ov::test::utils::DEVICE_CPU, plain_blob_config(config));
        EXPECT_EQ(imported.get_property(ov::hint::inference_precision), ov::element::f32);  // the stored one
        return capture.log();
    };
    const ov::AnyMap warn = {ov::log::level(ov::log::Level::WARNING)};
    const auto with = [&](ov::element::Type precision) {
        auto config = warn;
        config.emplace(ov::hint::inference_precision(precision));
        return config;
    };
    EXPECT_EQ(import_log(f32_blob, warn).find(warning), std::string::npos);
    EXPECT_EQ(import_log(f32_blob, with(ov::element::f32)).find(warning), std::string::npos);
    const auto log = import_log(f32_blob, with(ov::element::bf16));
    EXPECT_EQ(log.find(warning) != std::string::npos, resolved_bf16 != ov::element::f32) << log;
    if (resolved_bf16 != ov::element::f32) {
        EXPECT_NE(log.find("requested inference precision " + resolved_bf16.to_string() + " is ignored"),
                  std::string::npos)
            << log;
        EXPECT_EQ(import_log(f32_blob, {ov::hint::inference_precision(ov::element::bf16)}).find(warning),
                  std::string::npos);
    }
}

#if defined(OPENVINO_ARCH_X86_64) || defined(OPENVINO_ARCH_ARM64)
// Golden blobs: compiled model blobs stored in the repository as data/blobs/<arch>/*.blob, produced once by an earlier
// build.
// They check that the current runtime still reads such blobs: blob layout, requirements descriptor and the serialized
// graph with its internal operations. They are not regenerated for a version change: a blob of another major or minor
// version is rejected, so the test imports them with the current version written into the descriptor.
//
// To regenerate the blobs only for an intended incompatible change, per architecture: on an x86_64 host with bf16 and
// f16 support, on an arm64 host with f16 and dot product support:
// OV_CPU_GOLDEN_BLOBS_GENERATE=<dir> ov_cpu_func_tests --gtest_filter=GoldenBlobsCPU.*, then copy <dir>/*.blob to
// data/blobs/<arch>/.
std::vector<float> make_values(size_t size, float scale) {
    std::vector<float> values(size);
    for (size_t i = 0; i < size; ++i) {
        values[i] = scale * (static_cast<float>((i * 7) % 23) - 11.f) / 11.f;
    }
    return values;
}

std::shared_ptr<ov::Model> make_conv_relu_model() {
    auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 3, 16, 16});
    auto weights = ov::op::v0::Constant::create(ov::element::f32, {4, 3, 3, 3}, make_values(4 * 3 * 3 * 3, 0.5f));
    auto conv = std::make_shared<ov::op::v1::Convolution>(data,
                                                          weights,
                                                          ov::Strides{1, 1},
                                                          ov::CoordinateDiff{1, 1},
                                                          ov::CoordinateDiff{1, 1},
                                                          ov::Strides{1, 1});
    return std::make_shared<ov::Model>(ov::OutputVector{std::make_shared<ov::op::v0::Relu>(conv)},
                                       ov::ParameterVector{data});
}

// becomes a snippets Subgraph
std::shared_ptr<ov::Model> make_eltwise_chain_model() {
    auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 8, 16, 16});
    auto scale = ov::op::v0::Constant::create(ov::element::f32, {1, 8, 1, 1}, make_values(8, 2.f));
    auto shift = ov::op::v0::Constant::create(ov::element::f32, {1, 8, 1, 1}, make_values(8, 0.5f));
    auto mul = std::make_shared<ov::op::v1::Multiply>(data, scale);
    auto add = std::make_shared<ov::op::v1::Add>(mul, shift);
    auto relu = std::make_shared<ov::op::v0::Relu>(add);
    auto sqrt = std::make_shared<ov::op::v0::Sqrt>(relu);
    auto result = std::make_shared<ov::op::v1::Multiply>(sqrt, data);
    return std::make_shared<ov::Model>(ov::OutputVector{result}, ov::ParameterVector{data});
}

// u8 weights with f16 decompression, becomes FullyConnectedCompressed on x86_64
[[maybe_unused]] std::shared_ptr<ov::Model> make_compressed_fc_model() {
    constexpr size_t size = 128;
    auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 4, size});
    std::vector<uint8_t> raw(size * size);
    for (size_t i = 0; i < raw.size(); ++i) {
        raw[i] = static_cast<uint8_t>((i * 13) % 251);
    }
    auto weights =
        std::make_shared<ov::op::v0::Convert>(ov::op::v0::Constant::create(ov::element::u8, {size, size}, raw),
                                              ov::element::f16);
    auto zero_point = std::make_shared<ov::op::v0::Convert>(
        ov::op::v0::Constant::create(ov::element::u8, {size, 1}, std::vector<uint8_t>(size, 128)),
        ov::element::f16);
    auto scale = ov::op::v0::Constant::create(ov::element::f16, {size, 1}, std::vector<float>(size, 0.01f));
    auto decompressed =
        std::make_shared<ov::op::v1::Multiply>(std::make_shared<ov::op::v1::Subtract>(weights, zero_point), scale);
    auto converted = std::make_shared<ov::op::v0::Convert>(decompressed, ov::element::f32);
    return std::make_shared<ov::Model>(
        ov::OutputVector{std::make_shared<ov::op::v0::MatMul>(data, converted, false, true)},
        ov::ParameterVector{data});
}

// symmetric i8 weights with per-channel f32 scales, becomes FullyConnectedCompressed on arm64 (KleidiAI) with per-token
// dynamic quantization
[[maybe_unused]] std::shared_ptr<ov::Model> make_compressed_fc_i8_model() {
    constexpr size_t size = 128;
    auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{4, size});
    std::vector<int8_t> raw(size * size);
    for (size_t i = 0; i < raw.size(); ++i) {
        raw[i] = static_cast<int8_t>(static_cast<int>((i * 13) % 251) - 125);
    }
    auto weights =
        std::make_shared<ov::op::v0::Convert>(ov::op::v0::Constant::create(ov::element::i8, {size, size}, raw),
                                              ov::element::f32);
    auto scale = ov::op::v0::Constant::create(ov::element::f32, {size, 1}, std::vector<float>(size, 0.01f));
    auto decompressed = std::make_shared<ov::op::v1::Multiply>(weights, scale);
    return std::make_shared<ov::Model>(
        ov::OutputVector{std::make_shared<ov::op::v0::MatMul>(data, decompressed, false, true)},
        ov::ParameterVector{data});
}

// attention-like MatMul -> Softmax -> MatMul, becomes a snippets Subgraph with MatMuls in its body
[[maybe_unused]] std::shared_ptr<ov::Model> make_mha_model() {
    auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 4, 16, 32});
    auto scores = std::make_shared<ov::op::v0::MatMul>(data, data, false, true);
    auto softmax = std::make_shared<ov::op::v8::Softmax>(scores, -1);
    return std::make_shared<ov::Model>(ov::OutputVector{std::make_shared<ov::op::v0::MatMul>(softmax, data)},
                                       ov::ParameterVector{data});
}

// bf16 / f16 data that is only moved (and reduced, where the reduction handles it), by nodes that handle it without the
// bf16 / f16 hardware support (low_precision_capabilities() in runtime_requirements.cpp): the blob does not require
// that support and also runs on hosts without it
std::shared_ptr<ov::Model> make_movement_model(const ov::element::Type& precision, bool reduce = true) {
    auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 8, 16, 16});
    auto low_precision = std::make_shared<ov::op::v0::Convert>(data, precision);
    auto gathered = std::make_shared<ov::op::v8::Gather>(low_precision,
                                                         ov::op::v0::Constant::create(ov::element::i32, {3}, {3, 1, 0}),
                                                         ov::op::v0::Constant::create(ov::element::i32, {}, {1}));
    auto concat = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{low_precision, gathered}, 1);
    auto transposed =
        std::make_shared<ov::op::v1::Transpose>(concat,
                                                ov::op::v0::Constant::create(ov::element::i32, {4}, {0, 2, 3, 1}));
    ov::Output<ov::Node> moved = transposed;
    if (reduce) {
        moved = std::make_shared<ov::op::v1::ReduceSum>(transposed,
                                                        ov::op::v0::Constant::create(ov::element::i32, {1}, {3}),
                                                        true);
    }
    return std::make_shared<ov::Model>(ov::OutputVector{std::make_shared<ov::op::v0::Convert>(moved, ov::element::f32)},
                                       ov::ParameterVector{data});
}

struct GoldenBlob {
    std::string name;
    std::function<std::shared_ptr<ov::Model>()> make_model;
    ov::AnyMap config;
    std::string caps;  // capabilities the stored descriptor must list
    float tolerance;
    ov::element::Type low_precision = ov::element::dynamic;
};

std::vector<GoldenBlob> golden_blobs() {
    const ov::AnyMap f32 = {ov::hint::inference_precision(ov::element::f32)};
    const ov::AnyMap f16 = {ov::hint::inference_precision(ov::element::f16)};
    const ov::AnyMap accuracy = {ov::hint::execution_mode(ov::hint::ExecutionMode::ACCURACY)};
#    if defined(OPENVINO_ARCH_ARM64)
    return {
        {"conv_relu_f32", make_conv_relu_model, f32, "", 1e-4f},
        {"conv_relu_f16", make_conv_relu_model, f16, "dnnl.asimd,f16", 1e-2f, ov::element::f16},
        {"eltwise_chain_f32", make_eltwise_chain_model, f32, "dnnl.asimd", 1e-4f},
        {"compressed_fc_i8_f32",
         make_compressed_fc_i8_model,
         {ov::hint::inference_precision(ov::element::f32),
          ov::hint::dynamic_quantization_group_size(std::numeric_limits<uint64_t>::max())},
         "ov.dotprod",
         1e-3f},
        {"movement_f16_accuracy",
         [] {
             return make_movement_model(ov::element::f16, false);
         },
         accuracy,
         "dnnl.asimd",
         1e-2f,
         ov::element::f16},
        {"mha_f16", make_mha_model, f16, "dnnl.asimd,f16", 1e-2f, ov::element::f16},
    };
#    else
    return {
        {"conv_relu_f32", make_conv_relu_model, f32, "", 1e-4f},
        {"conv_relu_f16",
         make_conv_relu_model,
         {ov::hint::inference_precision(ov::element::f16)},
         "dnnl.avx2,f16",
         1e-2f,
         ov::element::f16},
        {"eltwise_chain_f32", make_eltwise_chain_model, f32, "dnnl.avx2", 1e-4f},
        {"rms_f32", make_rms_model, f32, "ov.avx2", 1e-4f},
        {"compressed_fc_u8_f32", make_compressed_fc_model, f32, "dnnl.avx2,ov.avx2", 1e-3f},
        {"movement_bf16_accuracy",
         [] {
             return make_movement_model(ov::element::bf16);
         },
         accuracy,
         "dnnl.avx2",
         1e-2f,
         ov::element::bf16},
        {"movement_f16_accuracy",
         [] {
             return make_movement_model(ov::element::f16);
         },
         accuracy,
         "dnnl.avx2",
         1e-2f,
         ov::element::f16},
    };
#    endif
}

constexpr std::string_view golden_architecture() {
#    if defined(OPENVINO_ARCH_ARM64)
    return "arm64";
#    else
    return "x86_64";
#    endif
}

std::string blob_requirements(const std::string& blob) {
    constexpr size_t size_offset = sizeof(uint64_t);
    uint64_t size = 0;
    std::memcpy(&size, blob.data() + size_offset, sizeof(size));
    return blob.substr(size_offset + sizeof(uint64_t), size);
}

ov::Tensor make_input(const ov::Output<const ov::Node>& input) {
    ov::Tensor tensor(input.get_element_type(), input.get_shape());
    const auto values = make_values(tensor.get_size(), 1.f);
    std::copy(values.begin(), values.end(), tensor.data<float>());
    return tensor;
}

ov::Tensor infer(ov::CompiledModel& compiled_model) {
    auto request = compiled_model.create_infer_request();
    request.set_input_tensor(make_input(compiled_model.input()));
    request.infer();
    return request.get_output_tensor();
}

void expect_close(const ov::Tensor& actual, const ov::Tensor& expected, float tolerance) {
    ASSERT_EQ(actual.get_shape(), expected.get_shape());
    for (size_t i = 0; i < actual.get_size(); ++i) {
        const float e = expected.data<float>()[i];
        ASSERT_NEAR(actual.data<float>()[i], e, tolerance * std::max(1.f, std::abs(e))) << "element " << i;
    }
}

bool has_hardware_support(ov::Core& core, const ov::element::Type& precision) {
    if (precision == ov::element::dynamic) {
        return true;
    }
    return core.compile_model(make_conv_relu_model(),
                              ov::test::utils::DEVICE_CPU,
                              ov::hint::inference_precision(precision))
               .get_property(ov::hint::inference_precision) == precision;
}

TEST(GoldenBlobsCPU, smoke_StoredBlobsAreImportedOrRejectedByCapabilities) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    const char* generate_dir = std::getenv("OV_CPU_GOLDEN_BLOBS_GENERATE");
    ov::Core core;
    for (const auto& golden : golden_blobs()) {
        SCOPED_TRACE(golden.name);
        if (generate_dir != nullptr) {
            std::ofstream out(std::string(generate_dir) + "/" + golden.name + ".blob", std::ios::binary);
            core.compile_model(golden.make_model(), ov::test::utils::DEVICE_CPU, golden.config).export_model(out);
            continue;
        }

        const auto path = ov::test::utils::getExecutableDirectory() + "/cpu_golden_blobs/" +
                          std::string(golden_architecture()) + "/" + golden.name + ".blob";
        const auto blob = read_file(path);
        ASSERT_FALSE(blob.empty()) << "cannot read " << path;
        const auto stored = blob_requirements(blob);
        EXPECT_EQ(stored.rfind("meta=2.0;", 0), 0u) << stored;
        EXPECT_EQ(get_field(stored, "arch"), golden_architecture()) << stored;
        EXPECT_EQ(get_field(stored, "caps"), golden.caps) << stored;
        const auto runtime_version = std::to_string(OPENVINO_VERSION_MAJOR) + "." +
                                     std::to_string(OPENVINO_VERSION_MINOR) + "." +
                                     std::to_string(OPENVINO_VERSION_PATCH);
        const auto with_version = [&](const std::string& version) {
            return replace_blob_requirements(blob, replace_field(stored, "ov", version));
        };

        std::stringstream other_minor_stream(with_version(with_other_minor(runtime_version)));
        OV_EXPECT_THROW((void)core.import_model(other_minor_stream, ov::test::utils::DEVICE_CPU, golden.config),
                        ov::Exception,
                        testing::HasSubstr("produced by OpenVINO"));

        const auto current = replace_field(stored, "ov", runtime_version);
        std::stringstream stream(with_version(runtime_version));
        if (check_requirements(core, current) == ov::CompatibilityCheck::UNSUPPORTED) {
            // the host lacks a capability of the blob, it is rejected before the graph is read
            OV_EXPECT_THROW((void)core.import_model(stream, ov::test::utils::DEVICE_CPU, golden.config),
                            ov::Exception,
                            testing::HasSubstr("host lacks required capability"));
            continue;
        }
        ov::CompiledModel imported;
        OV_ASSERT_NO_THROW(imported = core.import_model(stream, ov::test::utils::DEVICE_CPU, golden.config));
        auto fresh = core.compile_model(golden.make_model(), ov::test::utils::DEVICE_CPU, golden.config);
        expect_close(infer(imported), infer(fresh), golden.tolerance);
        if (has_hardware_support(core, golden.low_precision)) {
            EXPECT_EQ(get_field(fresh.get_property(ov::runtime_requirements), "caps"), golden.caps);
        }
    }
}
#endif  // OPENVINO_ARCH_X86_64 || OPENVINO_ARCH_ARM64

}  // namespace
