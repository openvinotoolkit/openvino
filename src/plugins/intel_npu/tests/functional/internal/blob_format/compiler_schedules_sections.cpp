// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "hsm_format/compiler_schedules_sections.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <sstream>
#include <string>

#include "common/functions.hpp"
#include "common/npu_test_env_cfg.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "compiler_impl.hpp"
#include "intel_npu/common/icompiler_adapter.hpp"
#include "intel_npu/config/options.hpp"
#include "intel_npu/utils/utils.hpp"
#include "openvino/core/model_util.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/util/codec_xor.hpp"
#include "plugin_compiler_adapter.hpp"
#include "shared_test_classes/base/ov_behavior_test_utils.hpp"

using namespace ::intel_npu;
using testing::_;

namespace {

constexpr std::string_view STREAM_INVALIDATED_MESSAGE = "Stream invalidated during blob writing";

std::shared_ptr<ov::Model> create_model_with_wca() {
    auto weights = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{5}, std::vector<float>{1.0f});
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1});
    auto add = std::make_shared<ov::op::v1::Add>(input, weights);

    weights->get_rt_info()[ov::WeightlessCacheAttribute::get_type_info_static()] =
        ov::WeightlessCacheAttribute(weights->get_byte_size(), 0, weights->get_element_type());

    return std::make_shared<ov::Model>(ov::OutputVector{add}, ov::ParameterVector{input}, "Simple with WCA");
}

ov::runtime::hsm::ManifestEntry create_manifest_entry_of_type(const ::intel_npu::SectionTypeCode type) {
    ov::runtime::hsm::ManifestEntry manifest_entry;
    manifest_entry.tag = ov::runtime::hsm::SectionTag::make(static_cast<uint32_t>(type), false);
    manifest_entry.device = ov::runtime::hsm::npu_device_id;
    manifest_entry.offset = 0;

    return manifest_entry;
}

}  // namespace

namespace ov::test::behavior {

class CompilerSchedulesSectionsTest : public OVPluginTestBase, public testing::WithParamInterface<GraphKind> {
public:
    void SetUp() override {
        SKIP_IF_CURRENT_TEST_IS_DISABLED();
        ov::AnyMap configuration;
        graph_kind = this->GetParam();

        auto options = std::make_shared<::intel_npu::OptionsDesc>();
        options->add<::intel_npu::PLATFORM>();
        options->add<::intel_npu::COMPILER_TYPE>();
        options->add<::intel_npu::COMPILATION_MODE>();
        options->add<::intel_npu::MODEL_SERIALIZER_VERSION>();
        options->add<::intel_npu::ENABLE_WEIGHTLESS>();
        options->add<::intel_npu::SEPARATE_WEIGHTS_VERSION>();

        auto npu_config = std::make_unique<::intel_npu::Config>(options);
        npu_config->update(ov::intel_npu::compiler_type.name(), ov::intel_npu::CompilerType::PLUGIN);
        npu_config->update(ov::intel_npu::platform.name(),
                           ov::intel_npu::Platform::standardize(
                               ov::test::utils::getTestsPlatformFromEnvironmentOr(ov::test::utils::DEVICE_NPU)));
        if (graph_kind == GraphKind::Dynamic) {
            npu_config->update(ov::intel_npu::compilation_mode.name(), "HostCompile_Interpreter");
        } else if (graph_kind == GraphKind::Weightless) {
            npu_config->update(ov::enable_weightless.name(), true);
            npu_config->update(ov::intel_npu::separate_weights_version.name(), ov::intel_npu::WSVersion::ONE_SHOT);
        }

        ::intel_npu::ZeroTargetVersions targets;
        auto zeroInitStruct = std::make_shared<::intel_npu::ZeroInitStructsHolder>(targets);

        std::shared_ptr<::intel_npu::ICompilerAdapter> compiler;
        try {
            compiler = std::make_shared<::intel_npu::PluginCompilerAdapter>(
                zeroInitStruct,
                std::make_shared<::intel_npu::VCLCompilerImpl>(
                    std::make_shared<::intel_npu::VCLLoader>()->sharedFunctions()));
        } catch (...) {
            GTEST_SKIP() << "Couldn't load compiler library";
        }

        if (graph_kind != GraphKind::Weightless) {
            graph = compiler->compile(create_model_with_wca(), *npu_config, ::intel_npu::AdapterDescriptor{});
        } else {
            graph = compiler->compileWS(create_model_with_wca(), *npu_config, ::intel_npu::AdapterDescriptor{});
        }

        OVPluginTestBase::SetUp();
    }

    static std::string getTestCaseName(const testing::TestParamInfo<GraphKind>& obj) {
        GraphKind graph_kind = obj.param;
        std::string graph_kind_string;

        switch (graph_kind) {
        case GraphKind::Weightful:
            graph_kind_string = "weightful";
            break;
        case GraphKind::Weightless:
            graph_kind_string = "weightless";
            break;
        default:
            graph_kind_string = "dynamic";
        }

        return "graphKind=" + graph_kind_string;
    }

protected:
    std::shared_ptr<IGraph> graph;
    GraphKind graph_kind;
};

using ELFMainScheduleSectionTest = CompilerSchedulesSectionsTest;

/**
 * @brief "decrypt" is meant to be called after "decode", when the object is holding tensors instead of a "graph".
 */
TEST_P(ELFMainScheduleSectionTest, DecryptThrowsIfSectionHasGraph) {
    const auto section = std::make_shared<ELFMainScheduleSection>(graph);
    OV_EXPECT_THROW(section->decrypt(ov::util::codec_xor), ov::Exception, _);
}

TEST_P(ELFMainScheduleSectionTest, GetScheduleThrowsIfSectionHasGraph) {
    const auto section = std::make_shared<ELFMainScheduleSection>(graph);
    OV_EXPECT_THROW(section->get_schedule(), ov::Exception, _);
}

TEST_P(ELFMainScheduleSectionTest, GetIndividualRuntimeRequirements) {
    const auto section = std::make_shared<ELFMainScheduleSection>(graph);
    std::optional<std::string> requirements;
    OV_ASSERT_NO_THROW(requirements = section->get_individual_runtime_requirements());
    ASSERT_TRUE(requirements.has_value());
    ASSERT_TRUE(requirements->size() >= 2);
    ASSERT_EQ(requirements->front(), '[');
    ASSERT_EQ(requirements->back(), ']');
}

TEST_P(ELFMainScheduleSectionTest, GetIndividualRuntimeRequirementsInvalidState) {
    const auto section = std::make_shared<ELFMainScheduleSection>(ov::Tensor());
    OV_EXPECT_THROW(section->get_individual_runtime_requirements(), ov::Exception, _);
}

TEST_P(ELFMainScheduleSectionTest, SetGraph) {
    const auto section = std::make_shared<ELFMainScheduleSection>(graph);

    std::optional<std::string> requirements;
    OV_ASSERT_NO_THROW(requirements = section->get_individual_runtime_requirements());
    ASSERT_TRUE(requirements.has_value());

    OV_ASSERT_NO_THROW(section->set_graph(graph));
    ASSERT_EQ(requirements, section->get_individual_runtime_requirements());
}

TEST_P(ELFMainScheduleSectionTest, SetNullptrGraph) {
    const auto section = std::make_shared<ELFMainScheduleSection>(graph);
    OV_EXPECT_THROW(section->set_graph(nullptr), ov::Exception, _);
}

TEST_P(ELFMainScheduleSectionTest, EncodeEncryptedAndNot) {
    const auto section = std::make_shared<ELFMainScheduleSection>(graph);

    std::stringstream stream;
    const auto sink = [&stream](ov::util::MemoryView data) {
        stream.write(reinterpret_cast<const char*>(data.data()), data.size());
        OPENVINO_ASSERT(stream, STREAM_INVALIDATED_MESSAGE);
    };
    section->encode(sink);

    const std::string plain_blob = stream.str();
    stream.str(std::string());

    section->set_encryption_callback(ov::util::codec_xor);
    section->encode(sink);
    const std::string encrypted_blob = stream.str();

    ASSERT_NE(plain_blob, encrypted_blob);
}

/**
 * @brief The schedule obtained after parsing the section should be the same as the one written via "encode".
 */
TEST_P(ELFMainScheduleSectionTest, RoundTripNoEncryption) {
    const auto section = std::make_shared<ELFMainScheduleSection>(graph);

    std::stringstream stream;
    const auto sink = [&stream](ov::util::MemoryView data) {
        stream.write(reinterpret_cast<const char*>(data.data()), data.size());
        OPENVINO_ASSERT(stream, STREAM_INVALIDATED_MESSAGE);
    };
    section->encode(sink);

    const std::string encoded_schedule = stream.str();
    ov::runtime::hsm::ManifestEntry manifest_entry = create_manifest_entry_of_type(SectionTypeCode::ELF_MAIN_SCHEDULE);
    manifest_entry.size = encoded_schedule.size();

    std::optional<std::shared_ptr<ISection>> decode_result;
    OV_ASSERT_NO_THROW(decode_result = ELFMainScheduleSection::decode(
                           ov::runtime::hsm::Section(manifest_entry, ov::util::as_memory_view(encoded_schedule))));
    ASSERT_TRUE(decode_result.has_value());

    const auto decoded_section = std::dynamic_pointer_cast<ELFMainScheduleSection>(decode_result.value());
    ASSERT_TRUE(decoded_section != nullptr);

    const ov::Tensor decoded_schedule = decoded_section->get_schedule();
    ASSERT_EQ(encoded_schedule.size(), decoded_schedule.get_byte_size());
    ASSERT_TRUE(std::memcmp(encoded_schedule.data(), decoded_schedule.data(), encoded_schedule.size()) == 0);
}

/**
 * @brief The encrypted schedule obtained after parsing the section should be the same as the encrypted one written via
 * "encode".
 */
TEST_P(ELFMainScheduleSectionTest, RoundTripEncryption) {
    const auto section = std::make_shared<ELFMainScheduleSection>(graph);
    section->set_encryption_callback(ov::util::codec_xor);

    std::stringstream stream;
    const auto sink = [&stream](ov::util::MemoryView data) {
        stream.write(reinterpret_cast<const char*>(data.data()), data.size());
        OPENVINO_ASSERT(stream, STREAM_INVALIDATED_MESSAGE);
    };
    section->encode(sink);

    const std::string encoded_schedule = stream.str();
    ov::runtime::hsm::ManifestEntry manifest_entry = create_manifest_entry_of_type(SectionTypeCode::ELF_MAIN_SCHEDULE);
    manifest_entry.size = encoded_schedule.size();

    std::optional<std::shared_ptr<ISection>> decode_result;
    OV_ASSERT_NO_THROW(decode_result = ELFMainScheduleSection::decode(
                           ov::runtime::hsm::Section(manifest_entry, ov::util::as_memory_view(encoded_schedule))));
    ASSERT_TRUE(decode_result.has_value());

    const auto decoded_section = std::dynamic_pointer_cast<ELFMainScheduleSection>(decode_result.value());
    ASSERT_TRUE(decoded_section != nullptr);

    const ov::Tensor decoded_schedule = decoded_section->get_schedule();
    ASSERT_EQ(encoded_schedule.size(), decoded_schedule.get_byte_size());
    ASSERT_TRUE(std::memcmp(encoded_schedule.data(), decoded_schedule.data(), encoded_schedule.size()) == 0);
}

using DynamicScheduleSectionTest = CompilerSchedulesSectionsTest;

/**
 * @brief "decrypt" is meant to be called after "decode", when the object is holding tensors instead of a "graph".
 */
TEST_P(DynamicScheduleSectionTest, DecryptThrowsIfSectionHasGraph) {
    const auto section = std::make_shared<DynamicScheduleSection>(graph);
    OV_EXPECT_THROW(section->decrypt(ov::util::codec_xor), ov::Exception, _);
}

TEST_P(DynamicScheduleSectionTest, GetScheduleThrowsIfSectionHasGraph) {
    const auto section = std::make_shared<DynamicScheduleSection>(graph);
    OV_EXPECT_THROW(section->get_schedule(), ov::Exception, _);
}

TEST_P(DynamicScheduleSectionTest, GetIndividualRuntimeRequirements) {
    const auto section = std::make_shared<DynamicScheduleSection>(graph);
    std::optional<std::string> requirements;
    OV_ASSERT_NO_THROW(requirements = section->get_individual_runtime_requirements());
    ASSERT_FALSE(requirements.has_value());
}

TEST_P(DynamicScheduleSectionTest, GetIndividualRuntimeRequirementsInvalidState) {
    const auto section = std::make_shared<DynamicScheduleSection>(ov::Tensor());
    OV_EXPECT_THROW(section->get_individual_runtime_requirements(), ov::Exception, _);
}

TEST_P(DynamicScheduleSectionTest, SetGraph) {
    const auto section = std::make_shared<DynamicScheduleSection>(graph);
    OV_ASSERT_NO_THROW(section->set_graph(graph));

    std::optional<std::string> requirements;
    OV_ASSERT_NO_THROW(requirements = section->get_individual_runtime_requirements());
    ASSERT_FALSE(requirements.has_value());
}

TEST_P(DynamicScheduleSectionTest, SetNullptrGraph) {
    const auto section = std::make_shared<DynamicScheduleSection>(graph);
    OV_EXPECT_THROW(section->set_graph(nullptr), ov::Exception, _);
}

TEST_P(DynamicScheduleSectionTest, EncodeEncryptedAndNot) {
    const auto section = std::make_shared<DynamicScheduleSection>(graph);

    std::stringstream stream;
    const auto sink = [&stream](ov::util::MemoryView data) {
        stream.write(reinterpret_cast<const char*>(data.data()), data.size());
        OPENVINO_ASSERT(stream, STREAM_INVALIDATED_MESSAGE);
    };
    section->encode(sink);

    const std::string plain_blob = stream.str();
    stream.str(std::string());

    section->set_encryption_callback(ov::util::codec_xor);
    section->encode(sink);
    const std::string encrypted_blob = stream.str();

    ASSERT_NE(plain_blob, encrypted_blob);
}

/**
 * @brief The schedule obtained after parsing the section should be the same as the one written via "encode".
 */
TEST_P(DynamicScheduleSectionTest, RoundTripNoEncryption) {
    const auto section = std::make_shared<DynamicScheduleSection>(graph);

    std::stringstream stream;
    const auto sink = [&stream](ov::util::MemoryView data) {
        stream.write(reinterpret_cast<const char*>(data.data()), data.size());
        OPENVINO_ASSERT(stream, STREAM_INVALIDATED_MESSAGE);
    };
    section->encode(sink);

    const std::string encoded_schedule = stream.str();
    ov::runtime::hsm::ManifestEntry manifest_entry = create_manifest_entry_of_type(SectionTypeCode::DYNAMIC_SCHEDULE);
    manifest_entry.size = encoded_schedule.size();

    std::optional<std::shared_ptr<ISection>> decode_result;
    OV_ASSERT_NO_THROW(decode_result = DynamicScheduleSection::decode(
                           ov::runtime::hsm::Section(manifest_entry, ov::util::as_memory_view(encoded_schedule))));
    ASSERT_TRUE(decode_result.has_value());

    const auto decoded_section = std::dynamic_pointer_cast<DynamicScheduleSection>(decode_result.value());
    ASSERT_TRUE(decoded_section != nullptr);

    const ov::Tensor decoded_schedule = decoded_section->get_schedule();
    ASSERT_EQ(encoded_schedule.size(), decoded_schedule.get_byte_size());
    ASSERT_TRUE(std::memcmp(encoded_schedule.data(), decoded_schedule.data(), encoded_schedule.size()) == 0);
}

/**
 * @brief The encrypted schedule obtained after parsing the section should be the same as the encrypted one written via
 * "encode".
 */
TEST_P(DynamicScheduleSectionTest, RoundTripEncryption) {
    const auto section = std::make_shared<DynamicScheduleSection>(graph);
    section->set_encryption_callback(ov::util::codec_xor);

    std::stringstream stream;
    const auto sink = [&stream](ov::util::MemoryView data) {
        stream.write(reinterpret_cast<const char*>(data.data()), data.size());
        OPENVINO_ASSERT(stream, STREAM_INVALIDATED_MESSAGE);
    };
    section->encode(sink);

    const std::string encoded_schedule = stream.str();
    ov::runtime::hsm::ManifestEntry manifest_entry = create_manifest_entry_of_type(SectionTypeCode::DYNAMIC_SCHEDULE);
    manifest_entry.size = encoded_schedule.size();

    std::optional<std::shared_ptr<ISection>> decode_result;
    OV_ASSERT_NO_THROW(decode_result = DynamicScheduleSection::decode(
                           ov::runtime::hsm::Section(manifest_entry, ov::util::as_memory_view(encoded_schedule))));
    ASSERT_TRUE(decode_result.has_value());

    const auto decoded_section = std::dynamic_pointer_cast<DynamicScheduleSection>(decode_result.value());
    ASSERT_TRUE(decoded_section != nullptr);

    const ov::Tensor decoded_schedule = decoded_section->get_schedule();
    ASSERT_EQ(encoded_schedule.size(), decoded_schedule.get_byte_size());
    ASSERT_TRUE(std::memcmp(encoded_schedule.data(), decoded_schedule.data(), encoded_schedule.size()) == 0);
}

using ELFInitSchedulesSectionTest = CompilerSchedulesSectionsTest;

/**
 * @brief "decrypt" is meant to be called after "decode", when the object is holding tensors instead of a "graph".
 */
TEST_P(ELFInitSchedulesSectionTest, DecryptThrowsIfSectionHasGraph) {
    const auto section = std::make_shared<ELFInitSchedulesSection>(graph);
    OV_EXPECT_THROW(section->decrypt(ov::util::codec_xor), ov::Exception, _);
}

TEST_P(ELFInitSchedulesSectionTest, GetSchedulesThrowsIfSectionHasGraph) {
    const auto section = std::make_shared<ELFInitSchedulesSection>(graph);
    OV_EXPECT_THROW(section->get_schedules(), ov::Exception, _);
}

TEST_P(ELFInitSchedulesSectionTest, GetIndividualRuntimeRequirements) {
    auto section = std::make_shared<ELFInitSchedulesSection>(graph);
    std::optional<std::string> requirements;
    OV_ASSERT_NO_THROW(requirements = section->get_individual_runtime_requirements());
    ASSERT_FALSE(requirements.has_value());

    section = std::make_shared<ELFInitSchedulesSection>(std::vector<ov::Tensor>{});
    OV_ASSERT_NO_THROW(requirements = section->get_individual_runtime_requirements());
    ASSERT_FALSE(requirements.has_value());
}

TEST_P(ELFInitSchedulesSectionTest, SetGraph) {
    const auto section = std::make_shared<ELFInitSchedulesSection>(graph);
    OV_ASSERT_NO_THROW(section->set_graph(graph));

    std::optional<std::string> requirements;
    OV_ASSERT_NO_THROW(requirements = section->get_individual_runtime_requirements());
    ASSERT_FALSE(requirements.has_value());
}

TEST_P(ELFInitSchedulesSectionTest, SetNullptrGraph) {
    const auto section = std::make_shared<ELFInitSchedulesSection>(graph);
    OV_EXPECT_THROW(section->set_graph(nullptr), ov::Exception, _);
}

TEST_P(ELFInitSchedulesSectionTest, EncodeEncryptedAndNot) {
    const auto section = std::make_shared<ELFInitSchedulesSection>(graph);

    std::stringstream stream;
    const auto sink = [&stream](ov::util::MemoryView data) {
        stream.write(reinterpret_cast<const char*>(data.data()), data.size());
        OPENVINO_ASSERT(stream, STREAM_INVALIDATED_MESSAGE);
    };
    section->encode(sink);

    const std::string plain_blob = stream.str();
    stream.str(std::string());

    section->set_encryption_callback(ov::util::codec_xor);
    section->encode(sink);
    const std::string encrypted_blob = stream.str();

    ASSERT_NE(plain_blob, encrypted_blob);
}

/**
 * @brief The schedules obtained after parsing the section should be the same as the ones written via "encode".
 */
TEST_P(ELFInitSchedulesSectionTest, RoundTripNoEncryption) {
    const auto section = std::make_shared<ELFInitSchedulesSection>(graph);

    std::stringstream stream;
    const auto sink = [&stream](ov::util::MemoryView data) {
        stream.write(reinterpret_cast<const char*>(data.data()), data.size());
        OPENVINO_ASSERT(stream, STREAM_INVALIDATED_MESSAGE);
    };
    section->encode(sink);

    const std::string encoded_schedule = stream.str();
    stream.str(std::string());
    ov::runtime::hsm::ManifestEntry manifest_entry = create_manifest_entry_of_type(SectionTypeCode::ELF_INIT_SCHEDULES);
    manifest_entry.size = encoded_schedule.size();

    std::optional<std::shared_ptr<ISection>> decode_result;
    OV_ASSERT_NO_THROW(decode_result = ELFInitSchedulesSection::decode(
                           ov::runtime::hsm::Section(manifest_entry, ov::util::as_memory_view(encoded_schedule))));
    ASSERT_TRUE(decode_result.has_value());

    const auto decoded_section = std::dynamic_pointer_cast<ELFInitSchedulesSection>(decode_result.value());
    ASSERT_TRUE(decoded_section != nullptr);

    const std::vector<ov::Tensor> decoded_schedules = decoded_section->get_schedules();
    ASSERT_FALSE(decoded_schedules.empty());
    ASSERT_GT(encoded_schedule.size(), decoded_schedules.at(0).get_byte_size());
    ASSERT_TRUE(std::memcmp(encoded_schedule.data(),
                            decoded_schedules.at(0).data(),
                            decoded_schedules.at(0).get_byte_size()) == 0);
}

/**
 * @brief The encrypted schedules obtained after parsing the section should be the same as the encrypted ones written
 * via "encode".
 */
TEST_P(ELFInitSchedulesSectionTest, RoundTripEncryption) {
    const auto section = std::make_shared<ELFInitSchedulesSection>(graph);
    section->set_encryption_callback(ov::util::codec_xor);

    std::stringstream stream;
    const auto sink = [&stream](ov::util::MemoryView data) {
        stream.write(reinterpret_cast<const char*>(data.data()), data.size());
        OPENVINO_ASSERT(stream, STREAM_INVALIDATED_MESSAGE);
    };
    section->encode(sink);

    const std::string encoded_schedule = stream.str();
    stream.str(std::string());
    ov::runtime::hsm::ManifestEntry manifest_entry = create_manifest_entry_of_type(SectionTypeCode::ELF_INIT_SCHEDULES);
    manifest_entry.size = encoded_schedule.size();

    std::optional<std::shared_ptr<ISection>> decode_result;
    OV_ASSERT_NO_THROW(decode_result = ELFInitSchedulesSection::decode(
                           ov::runtime::hsm::Section(manifest_entry, ov::util::as_memory_view(encoded_schedule))));
    ASSERT_TRUE(decode_result.has_value());

    const auto decoded_section = std::dynamic_pointer_cast<ELFInitSchedulesSection>(decode_result.value());
    ASSERT_TRUE(decoded_section != nullptr);

    const std::vector<ov::Tensor> decoded_schedules = decoded_section->get_schedules();
    ASSERT_FALSE(decoded_schedules.empty());
    ASSERT_GT(encoded_schedule.size(), decoded_schedules.at(0).get_byte_size());
    ASSERT_TRUE(std::memcmp(encoded_schedule.data(),
                            decoded_schedules.at(0).data(),
                            decoded_schedules.at(0).get_byte_size()) == 0);
}

}  // namespace ov::test::behavior

INSTANTIATE_TEST_SUITE_P(smoke_BehaviorTest,
                         ELFMainScheduleSectionTest,
                         ::testing::Values(GraphKind::Weightful),
                         CompilerSchedulesSectionsTest::getTestCaseName);
INSTANTIATE_TEST_SUITE_P(smoke_BehaviorTest,
                         DynamicScheduleSectionTest,
                         ::testing::Values(GraphKind::Dynamic),
                         CompilerSchedulesSectionsTest::getTestCaseName);
INSTANTIATE_TEST_SUITE_P(smoke_BehaviorTest,
                         ELFInitSchedulesSectionTest,
                         ::testing::Values(GraphKind::Weightless),
                         CompilerSchedulesSectionsTest::getTestCaseName);
