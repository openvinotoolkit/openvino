// Copyright (C) 2018-2027 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <sstream>

#include "common_test_utils/common_utils.hpp"
#include "common_test_utils/file_utils.hpp"
#include "common_test_utils/ov_plugin_cache.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/result.hpp"
#include "openvino/pass/serialize.hpp"
#include "openvino/runtime/properties.hpp"
#include "openvino/util/container_util.hpp"

namespace ov::test {

std::shared_ptr<ov::Model> make_simple_model() {
    auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 3});
    auto relu = std::make_shared<ov::op::v0::Relu>(data);
    auto result = std::make_shared<ov::op::v0::Result>(relu);
    return std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{data});
}

TEST(PropertyTest, CompiledModelExposesRuntimeRequirements) {
    auto core = ov::test::utils::PluginCache::get().core("TEMPLATE");
    auto compiled = core->compile_model(make_simple_model(), "TEMPLATE");

    const auto supported = compiled.get_property(ov::supported_properties);
    ASSERT_TRUE(ov::util::contains(supported, ov::runtime_requirements.name()));

    const auto reqs = compiled.get_property(ov::runtime_requirements);
    EXPECT_FALSE(reqs.empty());
}

TEST(PropertyTest, PluginReportsRequirementsMetForValidRequirements) {
    auto core = ov::test::utils::PluginCache::get().core("TEMPLATE");
    auto compiled = core->compile_model(make_simple_model(), "TEMPLATE");

    const auto reqs = compiled.get_property(ov::runtime_requirements);
    ASSERT_FALSE(reqs.empty());

    const auto compat =
        core->get_property("TEMPLATE", ov::compatibility_check, std::make_pair(ov::runtime_requirements.name(), reqs));
    EXPECT_EQ(compat, ov::CompatibilityCheck::SUPPORTED);
}

TEST(PropertyTest, PluginRejectsModifiedRequirements) {
    auto core = ov::test::utils::PluginCache::get().core("TEMPLATE");
    auto compiled = core->compile_model(make_simple_model(), "TEMPLATE");

    const auto reqs = compiled.get_property(ov::runtime_requirements);
    ASSERT_FALSE(reqs.empty());

    EXPECT_EQ(core->get_property("TEMPLATE",
                                 ov::compatibility_check,
                                 ov::AnyMap{{ov::runtime_requirements.name(), "_tampered"}}),
              ov::CompatibilityCheck::UNSUPPORTED);
}

TEST(PropertyTest, PluginAcceptModifiedRequirements) {
    auto core = ov::test::utils::PluginCache::get().core("TEMPLATE");
    auto compiled = core->compile_model(make_simple_model(), "TEMPLATE");

    const auto reqs = compiled.get_property(ov::runtime_requirements);
    ASSERT_FALSE(reqs.empty());

    std::string tampered = "tampered_" + reqs;

    EXPECT_EQ(core->get_property("TEMPLATE", ov::compatibility_check, {{ov::runtime_requirements.name(), tampered}}),
              ov::CompatibilityCheck::UNSUPPORTED);
}

TEST(PropertyTest, PluginRejectsEmptyRequirements) {
    auto core = ov::test::utils::PluginCache::get().core("TEMPLATE");

    const std::string empty_reqs;
    EXPECT_EQ(core->get_property("TEMPLATE", ov::compatibility_check, {{ov::runtime_requirements.name(), empty_reqs}}),
              ov::CompatibilityCheck::NOT_APPLICABLE);
}

TEST(PropertyTest, PluginReturnsNotApplicableWithoutArguments) {
    auto core = ov::test::utils::PluginCache::get().core("TEMPLATE");
    const auto compat = core->get_property("TEMPLATE", ov::compatibility_check);
    EXPECT_EQ(compat, ov::CompatibilityCheck::NOT_APPLICABLE);
}

TEST(PropertyTest, CompatibilityCheckListedInSupportedProperties) {
    auto core = ov::test::utils::PluginCache::get().core("TEMPLATE");
    const auto supported = core->get_property("TEMPLATE", ov::supported_properties);
    EXPECT_TRUE(ov::util::contains(supported, ov::compatibility_check.name()));
}

namespace {
std::shared_ptr<ov::Model> make_named_model(const std::string& name) {
    auto model = make_simple_model();
    model->set_friendly_name(name);
    return model;
}

ov::AnyMap model_name_config(const std::string& model_name) {
    return {ov::trace_model_info(std::map<std::string, std::string>{{"model_name", model_name}})};
}
}  // namespace

TEST(ModelNameTest, TraceModelInfoIsSupportedByPlugin) {
    auto core = ov::test::utils::PluginCache::get().core("TEMPLATE");
    const auto supported = core->get_property("TEMPLATE", ov::supported_properties);
    EXPECT_TRUE(ov::util::contains(supported, ov::trace_model_info.name()));
}

TEST(ModelNameTest, CompiledModelNameIsModelFriendlyName) {
    auto core = ov::test::utils::PluginCache::get().core("TEMPLATE");
    auto compiled = core->compile_model(make_named_model("org/model"), "TEMPLATE");
    EXPECT_EQ(compiled.get_property(ov::model_name), "org/model");
}

TEST(ModelNameTest, ModelNameInConfigOverridesFriendlyName) {
    auto core = ov::test::utils::PluginCache::get().core("TEMPLATE");
    auto model = make_named_model("org/model");
    auto compiled = core->compile_model(model, "TEMPLATE", model_name_config("explicit/id"));
    EXPECT_EQ(compiled.get_property(ov::model_name), "explicit/id");
    EXPECT_EQ(model->get_friendly_name(), "org/model");
}

TEST(ModelNameTest, ModelNameCanBeGivenAsAnyMap) {
    auto core = ov::test::utils::PluginCache::get().core("TEMPLATE");
    const ov::AnyMap config{{ov::trace_model_info.name(), ov::AnyMap{{"model_name", "any/id"}}}};
    auto compiled = core->compile_model(make_named_model("org/model"), "TEMPLATE", config);
    EXPECT_EQ(compiled.get_property(ov::model_name), "any/id");

    std::stringstream blob;
    compiled.export_model(blob);
    EXPECT_EQ(core->import_model(blob, "TEMPLATE", config).get_property(ov::model_name), "any/id");
}

TEST(ModelNameTest, ModelNameCanBeGivenAsString) {
    auto core = ov::test::utils::PluginCache::get().core("TEMPLATE");
    const ov::AnyMap config{{ov::trace_model_info.name(), "{model_name:my model, {v2}}"}};
    auto compiled = core->compile_model(make_named_model("org/model"), "TEMPLATE", config);
    EXPECT_EQ(compiled.get_property(ov::model_name), "my model, {v2}");
}

TEST(ModelNameTest, MalformedModelNameStringIsRejected) {
    auto core = ov::test::utils::PluginCache::get().core("TEMPLATE");
    const ov::AnyMap config{{ov::trace_model_info.name(), "{key:a,b}"}};
    EXPECT_THROW(core->compile_model(make_named_model("org/model"), "TEMPLATE", config), ov::Exception);
}

TEST(ModelNameTest, ExportedBlobKeepsNameAndImportCanOverrideIt) {
    auto core = ov::test::utils::PluginCache::get().core("TEMPLATE");
    std::stringstream blob;
    core->compile_model(make_named_model("first"), "TEMPLATE").export_model(blob);
    const auto blob_str = blob.str();

    std::stringstream plain{blob_str};
    EXPECT_EQ(core->import_model(plain, "TEMPLATE").get_property(ov::model_name), "first");

    std::stringstream overridden{blob_str};
    EXPECT_EQ(core->import_model(overridden, "TEMPLATE", model_name_config("second")).get_property(ov::model_name),
              "second");
}

TEST(ModelNameTest, ExportAfterModelNameOverrideKeepsOverride) {
    auto core = ov::test::utils::PluginCache::get().core("TEMPLATE");
    std::stringstream blob;
    core->compile_model(make_named_model("first"), "TEMPLATE", model_name_config("explicit/id")).export_model(blob);
    EXPECT_EQ(core->import_model(blob, "TEMPLATE").get_property(ov::model_name), "explicit/id");
}

TEST(ModelNameTest, CacheHitReportsNameOfCallerModelAndSharesTheBlob) {
    const auto cache_dir = ov::test::utils::generateTestFilePrefix() + "_model_name_cache";
    {
        auto core = ov::test::utils::create_core("TEMPLATE");
        core.set_property(ov::cache_dir(cache_dir));

        auto first = core.compile_model(make_named_model("first"), "TEMPLATE");
        EXPECT_EQ(first.get_property(ov::model_name), "first");
        EXPECT_FALSE(first.get_property(ov::loaded_from_cache));

        auto second = core.compile_model(make_named_model("second"), "TEMPLATE");
        EXPECT_TRUE(second.get_property(ov::loaded_from_cache));
        EXPECT_EQ(second.get_property(ov::model_name), "second");

        auto third = core.compile_model(make_named_model("second"), "TEMPLATE", model_name_config("explicit/id"));
        EXPECT_TRUE(third.get_property(ov::loaded_from_cache));
        EXPECT_EQ(third.get_property(ov::model_name), "explicit/id");

        EXPECT_EQ(ov::test::utils::listFilesWithExt(cache_dir, "blob").size(), 1u);
    }
    ov::test::utils::removeFilesWithExt(cache_dir, "blob");
    ov::test::utils::removeDir(cache_dir);
}

TEST(ModelNameTest, EmptyModelNameFallsBackToFriendlyName) {
    auto core = ov::test::utils::PluginCache::get().core("TEMPLATE");
    auto compiled = core->compile_model(make_named_model("org/model"), "TEMPLATE", model_name_config(""));
    EXPECT_EQ(compiled.get_property(ov::model_name), "org/model");
}

class ModelNameRoundTripTest : public ::testing::TestWithParam<std::string> {};

TEST_P(ModelNameRoundTripTest, ModelNameIsKeptAsGivenThroughExportAndImport) {
    const auto& model_name = GetParam();
    auto core = ov::test::utils::PluginCache::get().core("TEMPLATE");
    std::stringstream blob;
    auto compiled = core->compile_model(make_named_model("model"), "TEMPLATE", model_name_config(model_name));
    EXPECT_EQ(compiled.get_property(ov::model_name), model_name);
    compiled.export_model(blob);
    EXPECT_EQ(core->import_model(blob, "TEMPLATE").get_property(ov::model_name), model_name);
}

INSTANTIATE_TEST_SUITE_P(smoke_ModelName,
                         ModelNameRoundTripTest,
                         ::testing::Values("org/model", "../../etc/passwd", std::string(4096, 'x')));

TEST(ModelNameTest, CompileFromPathUsesModelNameAndCachedName) {
    const auto prefix = ov::test::utils::generateTestFilePrefix();
    const auto xml_path = prefix + "_model_name.xml";
    const auto cache_dir = prefix + "_model_name_path_cache";
    ov::save_model(make_named_model("from_file"), xml_path);
    {
        auto core = ov::test::utils::create_core("TEMPLATE");
        EXPECT_EQ(core.compile_model(xml_path, "TEMPLATE").get_property(ov::model_name), "from_file");
        EXPECT_EQ(
            core.compile_model(xml_path, "TEMPLATE", model_name_config("explicit/id")).get_property(ov::model_name),
            "explicit/id");

        core.set_property(ov::cache_dir(cache_dir));
        EXPECT_EQ(core.compile_model(xml_path, "TEMPLATE").get_property(ov::model_name), "from_file");
        auto cached = core.compile_model(xml_path, "TEMPLATE", model_name_config("cached/id"));
        EXPECT_TRUE(cached.get_property(ov::loaded_from_cache));
        EXPECT_EQ(cached.get_property(ov::model_name), "cached/id");
    }
    ov::test::utils::removeIRFiles(xml_path, prefix + "_model_name.bin");
    ov::test::utils::removeFilesWithExt(cache_dir, "blob");
    ov::test::utils::removeDir(cache_dir);
}

TEST(ModelNameTest, CacheHitWithoutModelNameReportsNameStoredInBlob) {
    const auto prefix = ov::test::utils::generateTestFilePrefix();
    const auto xml_path = prefix + "_stored_name.xml";
    const auto cache_dir = prefix + "_stored_name_cache";
    ov::save_model(make_named_model("from_file"), xml_path);
    {
        auto core = ov::test::utils::create_core("TEMPLATE");
        core.set_property(ov::cache_dir(cache_dir));
        core.compile_model(xml_path, "TEMPLATE", model_name_config("first/id"));

        auto unnamed = core.compile_model(xml_path, "TEMPLATE");
        EXPECT_TRUE(unnamed.get_property(ov::loaded_from_cache));
        EXPECT_EQ(unnamed.get_property(ov::model_name), "first/id");

        auto renamed = core.compile_model(xml_path, "TEMPLATE", model_name_config("second/id"));
        EXPECT_EQ(renamed.get_property(ov::model_name), "second/id");
    }
    ov::test::utils::removeIRFiles(xml_path, prefix + "_stored_name.bin");
    ov::test::utils::removeFilesWithExt(cache_dir, "blob");
    ov::test::utils::removeDir(cache_dir);
}

TEST(ModelNameTest, CompileFromMemoryUsesModelNameAndCachedName) {
    std::stringstream xml, bin;
    ov::pass::Serialize(xml, bin).run_on_model(make_named_model("from_memory"));
    const auto model_str = xml.str();
    const auto weights = ov::Tensor{};
    const auto cache_dir = ov::test::utils::generateTestFilePrefix() + "_model_name_memory_cache";
    {
        auto core = ov::test::utils::create_core("TEMPLATE");
        EXPECT_EQ(core.compile_model(model_str, weights, "TEMPLATE").get_property(ov::model_name), "from_memory");
        EXPECT_EQ(core.compile_model(model_str, weights, "TEMPLATE", model_name_config("explicit/id"))
                      .get_property(ov::model_name),
                  "explicit/id");

        core.set_property(ov::cache_dir(cache_dir));
        EXPECT_EQ(core.compile_model(model_str, weights, "TEMPLATE").get_property(ov::model_name), "from_memory");
        auto cached = core.compile_model(model_str, weights, "TEMPLATE", model_name_config("cached/id"));
        EXPECT_TRUE(cached.get_property(ov::loaded_from_cache));
        EXPECT_EQ(cached.get_property(ov::model_name), "cached/id");
    }
    ov::test::utils::removeFilesWithExt(cache_dir, "blob");
    ov::test::utils::removeDir(cache_dir);
}
}  // namespace ov::test
