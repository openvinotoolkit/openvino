// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cstring>
#include <iostream>
#include <sstream>

#include "common_test_utils/subgraph_builders/conv_pool_relu.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/internal_properties.hpp"
#include "openvino/runtime/intel_gpu/properties.hpp"
#include "openvino/runtime/properties.hpp"
#include "shared_test_classes/base/ov_behavior_test_utils.hpp"

namespace {

class CompatibilityStringGPU : public ::testing::Test {
public:
    std::shared_ptr<ov::Model> model;

    void SetUp() override {
        model = ov::test::utils::make_conv_pool_relu();
    }
};

// The compiled model exposes a non-empty runtime requirements descriptor.
TEST_F(CompatibilityStringGPU, RuntimeRequirementsIsSupportedAndNonEmpty) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    ov::Core core;
    ov::CompiledModel compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = core.compile_model(model, ov::test::utils::DEVICE_GPU));

    auto supported = compiled_model.get_property(ov::supported_properties);
    ASSERT_NE(std::find(supported.begin(), supported.end(), ov::runtime_requirements.name()), supported.end());

    std::string requirements;
    OV_ASSERT_NO_THROW(requirements = compiled_model.get_property(ov::runtime_requirements));
    ASSERT_FALSE(requirements.empty());
    std::cout << "[ INFO     ] GPU ov::runtime_requirements = " << requirements << std::endl;
}

// The plugin advertises compatibility_check among its supported properties.
TEST_F(CompatibilityStringGPU, CompatibilityCheckListedInSupportedProperties) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    ov::Core core;
    auto supported = core.get_property(ov::test::utils::DEVICE_GPU, ov::supported_properties);
    ASSERT_NE(std::find(supported.begin(), supported.end(), ov::compatibility_check.name()), supported.end());
}

TEST_F(CompatibilityStringGPU, ModelSharingContextPropertyIsNotSupportedYet) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    ov::Core core;

    auto internal_supported = core.get_property(ov::test::utils::DEVICE_GPU, ov::internal::supported_properties);
    ASSERT_EQ(std::find(internal_supported.begin(), internal_supported.end(),
                        ov::internal::model_sharing_context.name()),
              internal_supported.end());  // Expect it not to be found in internal supported properties

    auto supported = core.get_property(ov::test::utils::DEVICE_GPU, ov::supported_properties);
    ASSERT_EQ(std::find(supported.begin(), supported.end(), ov::internal::model_sharing_context.name()),
              supported.end()); // Expect it not to be found in public supported properties either
}

// A descriptor generated on this device is reported as SUPPORTED.
TEST_F(CompatibilityStringGPU, GenerateAndCheckSupported) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    ov::Core core;
    ov::CompiledModel compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = core.compile_model(model, ov::test::utils::DEVICE_GPU));

    const auto requirements = compiled_model.get_property(ov::runtime_requirements);

    ov::CompatibilityCheck result = ov::CompatibilityCheck::NOT_APPLICABLE;
    OV_ASSERT_NO_THROW(result = core.get_property(ov::test::utils::DEVICE_GPU,
                                                  ov::compatibility_check,
                                                  {{ov::runtime_requirements.name(), requirements}}));
    ASSERT_EQ(result, ov::CompatibilityCheck::SUPPORTED);
}

TEST_F(CompatibilityStringGPU, PreviousBlobLayoutRequirementsAreUnsupported) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    ov::Core core;
    ov::CompiledModel compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = core.compile_model(model, ov::test::utils::DEVICE_GPU));

    auto requirements = compiled_model.get_property(ov::runtime_requirements);
    const auto schema_version = requirements.find("meta=1.2");
    ASSERT_NE(schema_version, std::string::npos);
    const std::string blob_token = "blob=6";
    const auto blob_version = requirements.find(blob_token);
    ASSERT_NE(blob_version, std::string::npos);
    // Remove the whole blob token together with a single adjacent delimiter to keep the
    // descriptor well-formed (avoid ";;" or leading ';' like "desc=[;rt=...]").
    const auto blob_len = blob_token.size();
    auto erase_pos = blob_version;
    auto erase_len = blob_len;
    if (erase_pos + erase_len < requirements.size() && requirements[erase_pos + erase_len] == ';') {
        // Prefer erasing the trailing delimiter: "blob=6;"
        ++erase_len;
    } else if (erase_pos > 0 && requirements[erase_pos - 1] == ';') {
        // Otherwise erase the leading delimiter: ";blob=6"
        --erase_pos;
        ++erase_len;
    }
    requirements.erase(erase_pos, erase_len);

    ov::CompatibilityCheck result = ov::CompatibilityCheck::NOT_APPLICABLE;
    OV_ASSERT_NO_THROW(result = core.get_property(ov::test::utils::DEVICE_GPU,
                                                  ov::compatibility_check,
                                                  {{ov::runtime_requirements.name(), requirements}}));
    ASSERT_EQ(result, ov::CompatibilityCheck::UNSUPPORTED);
}

// Each blob layout change that the descriptor content does not capture moves the outer
// compatibility schema, so descriptors of a previous layout are reported as UNSUPPORTED:
//   - meta=1.0 -> 1.1: custom primitives persist their shape-inference operation.
//   - meta=1.1 -> 1.2: oneDNN primitives persist the deterministic attribute.
TEST_F(CompatibilityStringGPU, CustomCacheSchemaRejectsLegacyRequirements) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    ov::Core core;
    auto compiled = core.compile_model(model, ov::test::utils::DEVICE_GPU);
    const auto requirements = compiled.get_property(ov::runtime_requirements);
    const std::string current_schema = "meta=1.2;";
    EXPECT_EQ(requirements.find(current_schema), 0u);
    EXPECT_EQ(core.get_property(ov::test::utils::DEVICE_GPU,
                               ov::compatibility_check,
                               {{ov::runtime_requirements.name(), requirements}}),
              ov::CompatibilityCheck::SUPPORTED);
    for (const std::string legacy_schema : {"meta=1.1;", "meta=1.0;"}) {
        auto legacy = requirements;
        legacy.replace(0, current_schema.size(), legacy_schema);
        EXPECT_EQ(core.get_property(ov::test::utils::DEVICE_GPU,
                                   ov::compatibility_check,
                                   {{ov::runtime_requirements.name(), legacy}}),
                  ov::CompatibilityCheck::UNSUPPORTED)
            << legacy_schema;
    }
}

// A tampered descriptor is reported as UNSUPPORTED.
TEST_F(CompatibilityStringGPU, TamperedRequirementsUnsupported) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    ov::Core core;
    ov::CompiledModel compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = core.compile_model(model, ov::test::utils::DEVICE_GPU));

    auto requirements = compiled_model.get_property(ov::runtime_requirements);
    requirements += ";tampered=1";

    ov::CompatibilityCheck result = ov::CompatibilityCheck::NOT_APPLICABLE;
    OV_ASSERT_NO_THROW(result = core.get_property(ov::test::utils::DEVICE_GPU,
                                                  ov::compatibility_check,
                                                  {{ov::runtime_requirements.name(), requirements}}));
    ASSERT_EQ(result, ov::CompatibilityCheck::UNSUPPORTED);
}

// An empty or missing requirements argument yields NOT_APPLICABLE.
TEST_F(CompatibilityStringGPU, EmptyAndNoArgumentNotApplicable) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    ov::Core core;

    ov::CompatibilityCheck empty_result = ov::CompatibilityCheck::SUPPORTED;
    OV_ASSERT_NO_THROW(empty_result = core.get_property(ov::test::utils::DEVICE_GPU,
                                                        ov::compatibility_check,
                                                        {{ov::runtime_requirements.name(), std::string{}}}));
    ASSERT_EQ(empty_result, ov::CompatibilityCheck::NOT_APPLICABLE);

    ov::CompatibilityCheck missing_result = ov::CompatibilityCheck::SUPPORTED;
    OV_ASSERT_NO_THROW(missing_result = core.get_property(ov::test::utils::DEVICE_GPU, ov::compatibility_check));
    ASSERT_EQ(missing_result, ov::CompatibilityCheck::NOT_APPLICABLE);
}

// The descriptor survives an export/import round-trip of the compiled blob.
TEST_F(CompatibilityStringGPU, ExportImportPreservesRequirements) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    ov::Core core;
    ov::CompiledModel compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = core.compile_model(model, ov::test::utils::DEVICE_GPU));
    const auto requirements = compiled_model.get_property(ov::runtime_requirements);

    std::stringstream blob;
    OV_ASSERT_NO_THROW(compiled_model.export_model(blob));

    ov::CompiledModel imported;
    OV_ASSERT_NO_THROW(imported = core.import_model(blob, ov::test::utils::DEVICE_GPU));

    std::string imported_requirements;
    OV_ASSERT_NO_THROW(imported_requirements = imported.get_property(ov::runtime_requirements));
    ASSERT_EQ(requirements, imported_requirements);
}

// Locks the on-disk contract: the compiled blob must begin (after ov::CacheMode) with the
// magic-guarded descriptor block. The magic is far larger than any realistic input count, so a
// non-conforming blob is rejected cleanly instead of being misread as a descriptor length.
TEST_F(CompatibilityStringGPU, DescriptorBlockIsMagicGuardedInBlob) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    ov::Core core;
    ov::CompiledModel compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = core.compile_model(model, ov::test::utils::DEVICE_GPU));

    std::stringstream blob;
    OV_ASSERT_NO_THROW(compiled_model.export_model(blob));
    const std::string data = blob.str();

    // Must match CompiledModel::runtime_requirements_magic ("OVEP_RRQ").
    constexpr uint64_t expected_magic = 0x4F5645505F525251ULL;
    ASSERT_GE(data.size(), sizeof(ov::CacheMode) + sizeof(expected_magic));

    uint64_t magic = 0;
    std::memcpy(&magic, data.data() + sizeof(ov::CacheMode), sizeof(magic));
    ASSERT_EQ(magic, expected_magic);
    // The guard only works if the magic can never collide with a real input count.
    ASSERT_GT(magic, static_cast<uint64_t>(1) << 32) << "magic must dwarf any realistic input count";
}

// A blob whose descriptor header is corrupted, or carries the version of a previous blob layout,
// must be rejected by import rather than mis-parsed. The corruption is byte-for-byte in place, so
// the blob size (and the graph's page alignment) is unchanged and the failure comes purely from
// the magic/version guard. Covers both guard paths:
//   - magic absent                           -> "missing compatibility descriptor"
//   - unrecognized or previous-layout version -> "unsupported compatibility descriptor version"
TEST_F(CompatibilityStringGPU, ImportRejectsCorruptedDescriptorHeader) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    ov::Core core;
    ov::CompiledModel compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = core.compile_model(model, ov::test::utils::DEVICE_GPU));

    std::stringstream good_blob;
    OV_ASSERT_NO_THROW(compiled_model.export_model(good_blob));
    const std::string original = good_blob.str();

    constexpr size_t magic_offset = sizeof(ov::CacheMode);
    constexpr size_t version_offset = magic_offset + sizeof(uint64_t);
    ASSERT_GE(original.size(), version_offset + sizeof(uint32_t));

    // Sanity: the untouched blob imports cleanly (guards the offsets used below).
    {
        std::stringstream blob(original);
        ov::CompiledModel imported;
        OV_ASSERT_NO_THROW(imported = core.import_model(blob, ov::test::utils::DEVICE_GPU));
    }

    // Corrupt the magic: the importer can no longer recognize the descriptor block and must fail.
    {
        std::string corrupted = original;
        corrupted[magic_offset] ^= 0xFF;
        std::stringstream blob(corrupted);
        EXPECT_THROW((void)core.import_model(blob, ov::test::utils::DEVICE_GPU), ov::Exception);
    }

    // A blob using the previous compiled-model layout must be rejected before its graph payload
    // is parsed. This protects serialized condition primitives after their payload layout changes.
    {
        std::string corrupted = original;
        const uint32_t previous_version = 4;
        std::memcpy(&corrupted[version_offset], &previous_version, sizeof(previous_version));
        std::stringstream blob(corrupted);
        EXPECT_THROW((void)core.import_model(blob, ov::test::utils::DEVICE_GPU), ov::Exception);
    }

    // Keep the magic but set an unrecognized descriptor version: import must fail.
    {
        std::string corrupted = original;
        const uint32_t bad_version = 0xFFFFFFFFu;
        std::memcpy(&corrupted[version_offset], &bad_version, sizeof(bad_version));
        std::stringstream blob(corrupted);
        EXPECT_THROW((void)core.import_model(blob, ov::test::utils::DEVICE_GPU), ov::Exception);
    }

    // Keep the magic but write version 4, the layout before oneDNN primitives persisted the
    // deterministic attribute: import must fail instead of misreading the primitives.
    {
        std::string corrupted = original;
        const uint32_t previous_layout_version = 4u;
        std::memcpy(&corrupted[version_offset], &previous_layout_version, sizeof(previous_layout_version));
        std::stringstream blob(corrupted);
        EXPECT_THROW((void)core.import_model(blob, ov::test::utils::DEVICE_GPU), ov::Exception);
    }
}

// import_model must reject a blob whose descriptor content doesn't match this device (a different
// OpenVINO version or GPU driver) -- the CVS-189661 guard. A single descriptor byte is altered in
// place (same length, so the blob layout and page-aligned graph are untouched), so the failure
// comes from the content mismatch, not the structural magic/version guard.
TEST_F(CompatibilityStringGPU, ImportRejectsMismatchedRuntimeRequirements) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    ov::Core core;
    ov::CompiledModel compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = core.compile_model(model, ov::test::utils::DEVICE_GPU));
    const auto requirements = compiled_model.get_property(ov::runtime_requirements);
    ASSERT_FALSE(requirements.empty());

    std::stringstream good_blob;
    OV_ASSERT_NO_THROW(compiled_model.export_model(good_blob));
    std::string data = good_blob.str();

    // Descriptor string bytes follow [ ov::CacheMode ][ uint64 magic ][ uint32 version ][ size_t len ].
    const size_t descriptor_offset =
        sizeof(ov::CacheMode) + sizeof(uint64_t) + sizeof(uint32_t) + sizeof(uint64_t);
    ASSERT_GT(data.size(), descriptor_offset);
    ASSERT_EQ(data.substr(descriptor_offset, requirements.size()), requirements);

    // Sanity: the untouched blob imports cleanly.
    {
        std::stringstream blob(data);
        ov::CompiledModel imported;
        OV_ASSERT_NO_THROW(imported = core.import_model(blob, ov::test::utils::DEVICE_GPU));
    }

    // Alter one descriptor byte in place so the persisted requirements no longer match the device.
    data[descriptor_offset] ^= 0x01;
    std::stringstream blob(data);
    EXPECT_THROW((void)core.import_model(blob, ov::test::utils::DEVICE_GPU), ov::Exception);

    const auto architecture = core.get_property(ov::test::utils::DEVICE_GPU, ov::device::architecture);
    if (architecture.find("vendor=0x10de") != std::string::npos &&
        requirements.find("rt=SYCL") != std::string::npos) {
        // Keep the driver and SM count identical while changing only compute capability.
        const auto ip_field = requirements.find(";ip=");
        ASSERT_NE(ip_field, std::string::npos);
        const auto ip_begin = ip_field + std::string(";ip=").size();
        const auto ip_end = requirements.find(';', ip_begin);
        ASSERT_NE(ip_end, std::string::npos);
        const auto compute_capability = requirements.substr(ip_begin, ip_end - ip_begin);
        ASSERT_NE(compute_capability, "0.0.0") << "NVIDIA architecture must be included in the descriptor";

        std::string different_compute_capability;
        if (compute_capability == "7.5.0") {
            different_compute_capability = "8.6.0";
        } else if (compute_capability == "8.6.0") {
            different_compute_capability = "7.5.0";
        } else {
            different_compute_capability = compute_capability;
            const auto major_minor_separator = different_compute_capability.find('.');
            ASSERT_NE(major_minor_separator, std::string::npos);
            const auto minor_digit = major_minor_separator + 1;
            ASSERT_LT(minor_digit, different_compute_capability.size());
            ASSERT_GE(different_compute_capability[minor_digit], '0');
            ASSERT_LE(different_compute_capability[minor_digit], '9');
            different_compute_capability[minor_digit] = different_compute_capability[minor_digit] == '9' ? '8' : '9';
        }
        ASSERT_EQ(different_compute_capability.size(), compute_capability.size());

        std::string different_architecture_data = good_blob.str();
        different_architecture_data.replace(descriptor_offset + ip_begin,
                                            compute_capability.size(),
                                            different_compute_capability);
        std::stringstream different_architecture_blob(different_architecture_data);
        EXPECT_THROW((void)core.import_model(different_architecture_blob, ov::test::utils::DEVICE_GPU), ov::Exception);
    }
}

// Mirror of the ONNX Runtime OrtCompiledModelCompatibility states that the GPU plugin
// can actually produce. OpenVINO's ov::CompatibilityCheck has 3 states and the GPU
// plugin never reports a "runs but suboptimal" outcome, so the ORT
// EP_SUPPORTED_PREFER_RECOMPILATION state is intentionally not mirrored here.
enum class OrtCompatibility {
    EP_NOT_APPLICABLE = 0,
    EP_SUPPORTED_OPTIMAL,
    EP_UNSUPPORTED,
};

// The mapping an OpenVINO EP would apply when answering ORT's
// ValidateCompiledModelCompatibilityInfo / GetModelCompatibilityForEpDevices.
OrtCompatibility to_ort_compatibility(ov::CompatibilityCheck check) {
    switch (check) {
    case ov::CompatibilityCheck::SUPPORTED:
        return OrtCompatibility::EP_SUPPORTED_OPTIMAL;
    case ov::CompatibilityCheck::UNSUPPORTED:
        return OrtCompatibility::EP_UNSUPPORTED;
    case ov::CompatibilityCheck::NOT_APPLICABLE:
    default:
        return OrtCompatibility::EP_NOT_APPLICABLE;
    }
}

// End-to-end simulation of the ONNX Runtime EP-compatibility handshake:
//   1. Producer side (OrtEp::GetCompiledModelCompatibilityInfo): compile a model and
//      read ov::runtime_requirements to obtain the opaque descriptor string.
//   2. The descriptor crosses an opaque serialization boundary (stand-in for the
//      EPContext node attribute). It must survive byte-for-byte.
//   3. Validator side (OrtEpFactory::ValidateCompiledModelCompatibilityInfo): on a
//      fresh Core, WITHOUT importing or compiling anything, query
//      ov::compatibility_check and map the result to ORT's 4-state enum.
TEST_F(CompatibilityStringGPU, OrtFactoryValidationFlow) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    std::string descriptor;
    {
        // Producer side: a separate Core, as if running in the compiling process.
        ov::Core producer_core;
        ov::CompiledModel compiled_model;
        OV_ASSERT_NO_THROW(compiled_model = producer_core.compile_model(model, ov::test::utils::DEVICE_GPU));
        OV_ASSERT_NO_THROW(descriptor = compiled_model.get_property(ov::runtime_requirements));
        ASSERT_FALSE(descriptor.empty());
    }

    // Opaque transfer of the descriptor (e.g. embedded in an EPContext node).
    std::stringstream channel;
    channel << descriptor;
    const std::string received = channel.str();
    ASSERT_EQ(descriptor, received) << "descriptor must round-trip byte-for-byte";

    // Validator side: a fresh Core with no session/import, mimicking the EP factory.
    ov::Core validator_core;

    ov::CompatibilityCheck matched = ov::CompatibilityCheck::NOT_APPLICABLE;
    OV_ASSERT_NO_THROW(matched = validator_core.get_property(ov::test::utils::DEVICE_GPU,
                                                             ov::compatibility_check,
                                                             {{ov::runtime_requirements.name(), received}}));
    EXPECT_EQ(to_ort_compatibility(matched), OrtCompatibility::EP_SUPPORTED_OPTIMAL);

    ov::CompatibilityCheck tampered = ov::CompatibilityCheck::NOT_APPLICABLE;
    OV_ASSERT_NO_THROW(tampered = validator_core.get_property(ov::test::utils::DEVICE_GPU,
                                                             ov::compatibility_check,
                                                             {{ov::runtime_requirements.name(), received + ";tampered=1"}}));
    EXPECT_EQ(to_ort_compatibility(tampered), OrtCompatibility::EP_UNSUPPORTED);

    ov::CompatibilityCheck empty = ov::CompatibilityCheck::SUPPORTED;
    OV_ASSERT_NO_THROW(empty = validator_core.get_property(ov::test::utils::DEVICE_GPU,
                                                           ov::compatibility_check,
                                                           {{ov::runtime_requirements.name(), std::string{}}}));
    EXPECT_EQ(to_ort_compatibility(empty), OrtCompatibility::EP_NOT_APPLICABLE);
}

}  // namespace
