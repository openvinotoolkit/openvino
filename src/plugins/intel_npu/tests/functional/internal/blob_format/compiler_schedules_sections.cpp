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

// duplicate from tests/functional/behavior/weights_separation.hpp
// should we move it to common/utils?
std::shared_ptr<ov::Model> createTestModelWithWCA() {
    using namespace ov;

    constexpr auto precision = element::f32;
    const float weightsValue = 1.0f;
    auto weights = std::make_shared<op::v0::Constant>(precision, Shape{5}, std::vector<float>{weightsValue});
    auto input = std::make_shared<op::v0::Parameter>(precision, Shape{1});
    auto add = std::make_shared<op::v1::Add>(input, weights);

    weights->set_friendly_name("weights");
    input->set_friendly_name("input");
    add->set_friendly_name("add");

    weights->get_rt_info()[WeightlessCacheAttribute::get_type_info_static()] =
        WeightlessCacheAttribute(weights->get_byte_size(), 0, weights->get_element_type());

    auto model = std::make_shared<ov::Model>(OutputVector{add}, ParameterVector{input}, "Simple with WCA");
    ov::util::set_tensors_names(AUTO, *model, {}, {{0, {"add"}}});
    return model;
}

}  // namespace

namespace ov::test::behavior {

class CompilerSchedulesSectionsTest : public OVPluginTestBase, public testing::WithParamInterface<GraphKind> {
public:
    // maybe we can use SetUpTestSuite() for the compilation part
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
            graph = compiler->compile(createTestModelWithWCA(), *npu_config, ::intel_npu::AdapterDescriptor{});
        } else {
            graph = compiler->compileWS(createTestModelWithWCA(), *npu_config, ::intel_npu::AdapterDescriptor{});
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

using DynamicScheduleSectionTest = CompilerSchedulesSectionsTest;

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

using ELFInitSchedulesSectionTest = CompilerSchedulesSectionsTest;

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
