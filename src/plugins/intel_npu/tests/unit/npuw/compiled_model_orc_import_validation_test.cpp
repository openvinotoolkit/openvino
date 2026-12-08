// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <ranges>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "attn/attn_subgraph.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "host_flash_attention.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"

#define private public
#include "compiled_model.hpp"
#undef private

#include "unit_test_utils/mocks/openvino/runtime/mock_icore.hpp"

namespace {

class TestPlugin final : public ov::IPlugin {
public:
    std::shared_ptr<ov::ICompiledModel> compile_model(const std::shared_ptr<const ov::Model>&,
                                                      const ov::AnyMap&) const override {
        OPENVINO_THROW("Unexpected TestPlugin::compile_model call");
    }
    std::shared_ptr<ov::ICompiledModel> compile_model(const std::shared_ptr<const ov::Model>&,
                                                      const ov::AnyMap&,
                                                      const ov::SoPtr<ov::IRemoteContext>&) const override {
        OPENVINO_THROW("Unexpected TestPlugin::compile_model(context) call");
    }
    std::shared_ptr<ov::ICompiledModel> import_model(std::istream&, const ov::AnyMap&) const override {
        OPENVINO_THROW("Unexpected TestPlugin::import_model(stream) call");
    }
    std::shared_ptr<ov::ICompiledModel> import_model(std::istream&,
                                                     const ov::SoPtr<ov::IRemoteContext>&,
                                                     const ov::AnyMap&) const override {
        OPENVINO_THROW("Unexpected TestPlugin::import_model(stream, context) call");
    }
    std::shared_ptr<ov::ICompiledModel> import_model(const ov::Tensor&, const ov::AnyMap&) const override {
        OPENVINO_THROW("Unexpected TestPlugin::import_model(blob) call");
    }
    std::shared_ptr<ov::ICompiledModel> import_model(const ov::Tensor&,
                                                     const ov::SoPtr<ov::IRemoteContext>&,
                                                     const ov::AnyMap&) const override {
        OPENVINO_THROW("Unexpected TestPlugin::import_model(blob, context) call");
    }
    ov::SupportedOpsMap query_model(const std::shared_ptr<const ov::Model>&, const ov::AnyMap&) const override {
        OPENVINO_THROW("Unexpected TestPlugin::query_model call");
    }
    void set_property(const ov::AnyMap&) override {}
    ov::Any get_property(const std::string&, const ov::AnyMap&) const override {
        OPENVINO_THROW("Test plugin does not expose properties");
    }
    bool is_property_supported(const std::string&, const ov::AnyMap&) const override {
        return false;
    }
    ov::SoPtr<ov::IRemoteContext> create_context(const ov::AnyMap&) const override {
        OPENVINO_THROW("Unexpected TestPlugin::create_context call");
    }
    ov::SoPtr<ov::IRemoteContext> get_default_context(const ov::AnyMap&) const override {
        OPENVINO_THROW("Unexpected TestPlugin::get_default_context call");
    }
};

class FakeSubCompiledModel final : public ov::ICompiledModel {
public:
    FakeSubCompiledModel(const std::shared_ptr<ov::Model>& model, const std::shared_ptr<const ov::IPlugin>& plugin)
        : ov::ICompiledModel(model, plugin, nullptr, nullptr),
          m_model(model) {}

    void export_model(std::ostream& stream) const override {
        stream << "inert test model";
    }
    std::shared_ptr<const ov::Model> get_runtime_model() const override {
        return m_model;
    }
    void set_property(const ov::AnyMap&) override {}
    ov::Any get_property(const std::string& name) const override {
        if (name == ov::execution_devices.name()) {
            return std::vector<std::string>{"NPU"};
        }
        return {};
    }
    std::shared_ptr<ov::ISyncInferRequest> create_sync_infer_request() const override {
        return {};
    }
    std::shared_ptr<ov::IAsyncInferRequest> create_infer_request() const override {
        return {};
    }

private:
    std::shared_ptr<ov::Model> m_model;
};

using TestCore = testing::NiceMock<ov::MockICore>;

std::pair<std::shared_ptr<TestPlugin>, std::shared_ptr<TestCore>> make_test_plugin_with_core() {
    auto plugin = std::make_shared<TestPlugin>();
    auto core = std::make_shared<TestCore>();

    ON_CALL(*core, get_supported_property(testing::_, testing::_, testing::_))
        .WillByDefault([](const std::string&, const ov::AnyMap& properties, const bool) {
            return properties;
        });
    ON_CALL(*core, get_property(testing::_, testing::_, testing::_))
        .WillByDefault([](const std::string&, const std::string& name, const ov::AnyMap&) -> ov::Any {
            if (name == ov::available_devices.name()) {
                return std::vector<std::string>{};
            }
            if (name == ov::intel_npu::compiler_version.name()) {
                return int64_t{0};
            }
            if (name == ov::device::architecture.name()) {
                return std::string{};
            }
            if (name == ov::supported_properties.name() || name == ov::internal::supported_properties.name()) {
                return std::vector<ov::PropertyName>{};
            }
            return {};
        });
    ON_CALL(*core, get_property(testing::_, testing::_))
        .WillByDefault([](const std::string&, const std::string& name) -> ov::Any {
            if (name == ov::available_devices.name()) {
                return std::vector<std::string>{};
            }
            if (name == ov::supported_properties.name()) {
                return std::vector<ov::PropertyName>{};
            }
            if (name == ov::intel_npu::compiler_version.name()) {
                return static_cast<int64_t>(0);
            }
            if (name == ov::device::architecture.name()) {
                return std::string{};
            }
            return {};
        });

    plugin->set_core(core);
    return {plugin, core};
}

std::shared_ptr<TestPlugin> make_test_plugin() {
    return make_test_plugin_with_core().first;
}

std::shared_ptr<ov::npuw::CompiledModel> make_compiled_model_with_input_link(
    const std::pair<std::size_t, std::size_t>& input_link,
    std::size_t num_inputs = 1u,
    std::shared_ptr<TestPlugin> plugin = nullptr) {
    ov::ParameterVector params;
    for (std::size_t i = 0; i < num_inputs; ++i) {
        auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1});
        param->output(0).get_tensor().set_names({"input_" + std::to_string(i)});
        params.push_back(std::move(param));
    }
    auto res = std::make_shared<ov::op::v0::Result>(params.front());
    res->output(0).get_tensor().set_names({"output"});
    auto model = std::make_shared<ov::Model>(ov::OutputVector{res->output(0)}, params, "test_model");

    if (!plugin) {
        plugin = make_test_plugin();
    }
    auto compiled = std::make_shared<ov::npuw::CompiledModel>(model, plugin, true);

    compiled->m_inputs_to_submodels_inputs.resize(num_inputs, ov::npuw::CompiledModel::NO_LINK);
    compiled->m_inputs_to_submodels_inputs[0] = input_link;
    compiled->m_outputs_to_submodels_outputs = {{0u, 0u}};
    compiled->m_param_subscribers.clear();
    compiled->m_submodels_input_to_prev_output.clear();
    compiled->m_dev_list.clear();
    compiled->m_non_npuw_props.clear();
    compiled->set_weights_bank(ov::npuw::weights::bank("test_bank", plugin->get_core(), ""));

    return compiled;
}

std::shared_ptr<ov::Model> make_simple_model(const std::string& name, std::size_t num_inputs = 1u) {
    ov::ParameterVector params;
    ov::OutputVector results;
    for (std::size_t i = 0u; i < num_inputs; ++i) {
        auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1});
        params.push_back(param);
        results.push_back(std::make_shared<ov::op::v0::Result>(param)->output(0));
    }
    return std::make_shared<ov::Model>(results, params, name);
}

class ExportableSubCompiledModel final : public ov::ICompiledModel {
public:
    ExportableSubCompiledModel(const std::shared_ptr<ov::Model>& model,
                               const std::shared_ptr<const ov::IPlugin>& plugin)
        : ov::ICompiledModel(model, plugin, nullptr, nullptr),
          m_model(model) {}

    void export_model(std::ostream& stream) const override {
        stream.write("compiled", 8);
    }
    std::shared_ptr<const ov::Model> get_runtime_model() const override {
        return m_model;
    }
    void set_property(const ov::AnyMap&) override {}
    ov::Any get_property(const std::string& name) const override {
        if (name == ov::execution_devices.name()) {
            return std::vector<std::string>{"NPU"};
        }
        return {};
    }
    std::shared_ptr<ov::ISyncInferRequest> create_sync_infer_request() const override {
        return {};
    }
    std::shared_ptr<ov::IAsyncInferRequest> create_infer_request() const override {
        return {};
    }

private:
    std::shared_ptr<ov::Model> m_model;
};

std::string make_submodel_orc_blob(const std::shared_ptr<TestPlugin>& plugin, const std::shared_ptr<TestCore>& core) {
    auto compiled = std::make_shared<ov::npuw::CompiledModel>(make_simple_model("outer"), plugin, true);
    compiled->m_cfg.update({{"NPUW_DEVICES", "NPU"}});
    compiled->m_dev_list = {"NPU"};
    compiled->m_inputs_to_submodels_inputs = {ov::npuw::CompiledModel::NO_LINK};
    compiled->m_outputs_to_submodels_outputs = {{0u, 0u}};
    compiled->m_param_subscribers.clear();
    compiled->m_submodels_input_to_prev_output.clear();
    compiled->set_weights_bank(ov::npuw::weights::bank("test_bank", core, ""));

    auto submodel_plugin = std::make_shared<TestPlugin>();
    auto submodel_model = make_simple_model("submodel");
    ov::npuw::CompiledModel::CompiledModelDesc desc;
    desc.compiled_model =
        ov::SoPtr<ov::ICompiledModel>{std::make_shared<ExportableSubCompiledModel>(submodel_model, submodel_plugin)};
    compiled->m_compiled_submodels.push_back(std::move(desc));

    std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
    compiled->export_model(stream);
    return stream.str();
}

std::string shorten_submodel_section(std::string blob) {
    std::stringstream stream(blob, std::ios::in | std::ios::out | std::ios::binary);
    ov::npuw::orc::read_file_header(stream);
    ov::npuw::orc::ScopedReadSection root(stream);
    ov::npuw::orc::ScopedReadSection metadata(stream);
    stream.seekg(static_cast<std::streamoff>(metadata.remaining()), std::ios::cur);
    metadata.expect_end();

    const auto section_header_pos = stream.tellg();
    const auto short_size = static_cast<std::uint64_t>(sizeof(std::size_t) + sizeof(bool) + sizeof(std::size_t));
    constexpr auto size_field_offset =
        sizeof(ov::npuw::orc::TypeId) + sizeof(ov::npuw::orc::Version) + sizeof(ov::npuw::orc::SectionFlags);
    stream.seekp(section_header_pos + static_cast<std::streamoff>(size_field_offset));
    stream.write(reinterpret_cast<const char*>(&short_size), sizeof(short_size));
    return stream.str();
}

void add_fake_submodel(const std::shared_ptr<ov::npuw::CompiledModel>& compiled, std::size_t num_inputs = 1u) {
    auto model = make_simple_model("fake_sub", num_inputs);
    auto plugin = make_test_plugin();
    ov::npuw::CompiledModel::CompiledModelDesc desc;
    desc.compiled_model = ov::SoPtr<ov::ICompiledModel>{std::make_shared<FakeSubCompiledModel>(model, plugin)};
    compiled->m_compiled_submodels.push_back(std::move(desc));
}

// Adds a function-call submodel: no compiled model of its own, indices refer to the body.
void add_fake_funcall_submodel(const std::shared_ptr<ov::npuw::CompiledModel>& compiled,
                               std::size_t body_idx,
                               std::size_t param_base,
                               std::size_t closure_size) {
    ov::npuw::CompiledModel::CompiledModelDesc desc;
    desc.replaced_by = body_idx;
    desc.param_base = param_base;
    desc.closure.get().closure.resize(closure_size);
    compiled->m_compiled_submodels.push_back(std::move(desc));
}

// Attaches a spatial descriptor with a single param, as populated by ORC import.
void set_spatial(ov::npuw::CompiledModel::CompiledModelDesc& desc,
                 std::size_t param_idx,
                 std::size_t param_base,
                 std::size_t tail_size) {
    desc.param_base = param_base;

    ov::npuw::compiled::Spatial spatial;
    spatial.nway = 4u;
    spatial.out_dim = 0u;
    spatial.nway_iters = 1u;
    spatial.tail_size = tail_size;
    spatial.range = spatial.nway * spatial.nway_iters + tail_size;
    spatial.params.push_back(ov::npuw::compiled::Spatial::Param{param_idx, 0u});
    desc.spatial = std::move(spatial);
}

// IPlugin keeps only a weak reference to its core, so the caller must hold the returned core.
std::pair<std::shared_ptr<TestPlugin>, std::shared_ptr<TestCore>> make_import_plugin(std::size_t num_inputs) {
    auto [plugin, core] = make_test_plugin_with_core();
    std::weak_ptr<const ov::IPlugin> weak_plugin = plugin;
    ON_CALL(*core, import_model(testing::An<std::istream&>(), testing::An<const std::string&>(), testing::_))
        .WillByDefault([weak_plugin, num_inputs](std::istream&, const std::string&, const ov::AnyMap&) {
            return ov::SoPtr<ov::ICompiledModel>{
                std::make_shared<FakeSubCompiledModel>(make_simple_model("imported", num_inputs), weak_plugin.lock())};
        });
    return {plugin, core};
}

void expect_validation_throw_contains(const std::shared_ptr<ov::npuw::CompiledModel>& compiled,
                                      const std::string& expected_substr) {
    try {
        ov::npuw::CompiledModel::validate_import_routing_tables(compiled);
        FAIL() << "Expected ov::Exception containing: " << expected_substr;
    } catch (const ov::Exception& ex) {
        EXPECT_NE(std::string(ex.what()).find(expected_substr), std::string::npos) << ex.what();
    }
}

enum class SectionBoundary {
    Valid,
    ChildHeader,
    ChildBody,
    MetadataBody,
    MetadataField,
    WeightsBankField,
    LegacyMetadataField,
    LegacyValid,
};

std::string make_section_boundary_blob(const SectionBoundary boundary) {
    namespace orc = ov::npuw::orc;
    auto compiled = make_compiled_model_with_input_link(ov::npuw::CompiledModel::NO_LINK);
    compiled->m_dev_list = {"NPU"};
    compiled->m_cfg.update({{"NPUW_DEVICES", "NPU"}});
    add_fake_submodel(compiled);
    std::stringstream buffer(std::ios::in | std::ios::out | std::ios::binary);
    compiled->export_model(buffer);

    if (boundary == SectionBoundary::WeightsBankField) {
        // Valid WGHT header whose payload lacks the first tensor uid; the next sibling supplies bytes past the bound.
        auto section = orc::read_file(buffer);
        const auto bank = std::ranges::find(section.children, ov::npuw::weights::Bank::kOrcType, &orc::Section::type);
        EXPECT_NE(bank, section.children.end());
        std::stringstream payload(std::ios::in | std::ios::out | std::ios::binary);
        auto payload_writer = orc::Stream::writer(payload);
        std::string bank_name = "test_bank";
        std::size_t device_count = 1u;
        std::string device = "CPU";
        std::size_t tensor_count = 1u;
        payload_writer & bank_name & device_count & device & tensor_count;
        const auto bytes = payload.str();
        const auto* raw = reinterpret_cast<const std::byte*>(bytes.data());
        bank->payload.assign(raw, raw + bytes.size());
        section.children.push_back(orc::Section::raw(bank->type, bank->version, std::vector<std::byte>(64u)));

        std::stringstream rewritten(std::ios::in | std::ios::out | std::ios::binary);
        orc::write_file(rewritten, section, orc::schema_npuw::NPUW_ORC_PARTITIONED_SCHEMA);
        return rewritten.str();
    }

    if (boundary == SectionBoundary::LegacyMetadataField || boundary == SectionBoundary::LegacyValid) {
        auto section = orc::read_file(buffer);
        std::stringstream legacy(std::ios::in | std::ios::out | std::ios::binary);
        orc::write_file_header(legacy, orc::schema_npuw::NPUW_ORC_PARTITIONED_SCHEMA);
        orc::with_section(legacy, section.type, 0u, section.flags, [&] {
            auto writer = orc::Stream::writer(legacy);
            auto& metadata = section.children.front().payload;
            writer.bytes(metadata.data(), metadata.size());
            for (std::size_t idx = 1u; idx < section.children.size(); ++idx) {
                writer & section.children[idx];
            }
        });
        buffer.str(legacy.str());
        buffer.clear();
    }

    orc::read_file_header(buffer);
    const auto root_position = buffer.tellg();
    orc::ScopedReadSection root(buffer);
    auto header = root.header();
    auto position = root_position;

    if (boundary == SectionBoundary::LegacyMetadataField) {
        header.size = 0u;
    } else if (boundary != SectionBoundary::LegacyValid && boundary != SectionBoundary::Valid) {
        const auto metadata_position = buffer.tellg();
        orc::ScopedReadSection metadata(buffer, root.remaining());
        const auto metadata_header = metadata.header();
        metadata.read_remaining_blob();
        const auto child_position = buffer.tellg();
        const auto metadata_extent = static_cast<std::uint64_t>(child_position - metadata_position);
        if (boundary == SectionBoundary::ChildHeader) {
            header.size = metadata_extent + 1u;
        } else if (boundary == SectionBoundary::ChildBody) {
            orc::ScopedReadSection child(buffer, root.remaining());
            header.size = static_cast<std::uint64_t>(buffer.tellg() - metadata_position);
        } else if (boundary == SectionBoundary::MetadataBody) {
            header.size = metadata_extent - 1u;
        } else if (boundary == SectionBoundary::MetadataField) {
            position = metadata_position;
            header = metadata_header;
            header.size = 0u;
        }
    }
    buffer.seekp(position);
    auto writer = orc::Stream::writer(buffer);
    writer & header;
    return buffer.str();
}

void expect_section_boundary_rejected(const SectionBoundary boundary,
                                      const std::string& message,
                                      const int nested_imports = 0) {
    auto [plugin, core] = make_test_plugin_with_core();
    EXPECT_CALL(*core, import_model(testing::A<std::istream&>(), testing::A<const std::string&>(), testing::_))
        .Times(nested_imports);
    std::istringstream input(make_section_boundary_blob(boundary), std::ios::in | std::ios::binary);
    OV_EXPECT_THROW_HAS_SUBSTRING(ov::npuw::CompiledModel::import_model(input, plugin, {}), ov::Exception, message);
}

TEST(CompiledModelOrcImportValidationTest, RejectsOutOfRootChildHeaderBeforeNestedImport) {
    expect_section_boundary_rejected(SectionBoundary::ChildHeader, "header exceeds remaining parent payload");
}

TEST(CompiledModelOrcImportValidationTest, RejectsOutOfRootChildBodyBeforeNestedImport) {
    expect_section_boundary_rejected(SectionBoundary::ChildBody, "exceeds remaining payload");
}

TEST(CompiledModelOrcImportValidationTest, RejectsOutOfRootMetadataBeforeNestedImport) {
    expect_section_boundary_rejected(SectionBoundary::MetadataBody, "exceeds remaining payload");
}

TEST(CompiledModelOrcImportValidationTest, RejectsOutOfMetadataFieldBeforeNestedImport) {
    expect_section_boundary_rejected(SectionBoundary::MetadataField, "ORC read exceeds bounded input stream");
}

TEST(CompiledModelOrcImportValidationTest, RejectsOutOfWeightsBankFieldBeforeSectionEnd) {
    expect_section_boundary_rejected(SectionBoundary::WeightsBankField, "ORC read exceeds bounded input stream", 1);
}

TEST(CompiledModelOrcImportValidationTest, RejectsOutOfLegacyMetadataBeforeNestedImport) {
    expect_section_boundary_rejected(SectionBoundary::LegacyMetadataField, "ORC read exceeds bounded input stream");
}

TEST(CompiledModelOrcImportValidationTest, AcceptsContainedSectionsAndImportsNestedModel) {
    for (const auto boundary : {SectionBoundary::Valid, SectionBoundary::LegacyValid}) {
        auto [plugin, core] = make_test_plugin_with_core();
        EXPECT_CALL(*core, import_model(testing::A<std::istream&>(), testing::A<const std::string&>(), testing::_))
            .WillOnce([](std::istream& model, const std::string& device, const ov::AnyMap&) {
                EXPECT_EQ(device, "NPU");
                std::string payload;
                std::getline(model, payload);
                EXPECT_EQ(payload, "inert test model");
                return ov::SoPtr<ov::ICompiledModel>{};
            });
        std::istringstream input(make_section_boundary_blob(boundary), std::ios::in | std::ios::binary);
        EXPECT_NO_THROW(ov::npuw::CompiledModel::import_model(input, plugin, {}));
    }
}

TEST(CompiledModelOrcImportValidationTest, AcceptsNoLinkInputRouting) {
    auto compiled = make_compiled_model_with_input_link(ov::npuw::CompiledModel::NO_LINK);
    add_fake_submodel(compiled);

    ASSERT_NE(compiled, nullptr);
    EXPECT_NO_THROW(ov::npuw::CompiledModel::validate_import_routing_tables(compiled));
}

TEST(CompiledModelOrcImportValidationTest, RejectsSubmodelBlobOverrunBeforeNestedImport) {
    auto [plugin, core] = make_test_plugin_with_core();
    auto blob = shorten_submodel_section(make_submodel_orc_blob(plugin, core));
    std::stringstream stream(blob, std::ios::in | std::ios::binary);

    EXPECT_CALL(*core, import_model(testing::A<std::istream&>(), testing::A<const std::string&>(), testing::_))
        .Times(0);
    OV_EXPECT_THROW_HAS_SUBSTRING(ov::npuw::CompiledModel::import_model(stream, plugin, {}),
                                  ov::Exception,
                                  "exceeds remaining payload");
}

TEST(CompiledModelOrcImportValidationTest, ImportsSubmodelWithValidSectionSize) {
    auto [plugin, core] = make_test_plugin_with_core();
    auto blob = make_submodel_orc_blob(plugin, core);
    auto imported_model = std::make_shared<ExportableSubCompiledModel>(make_simple_model("imported"), plugin);
    std::stringstream stream(blob, std::ios::in | std::ios::binary);

    EXPECT_CALL(*core, import_model(testing::A<std::istream&>(), testing::A<const std::string&>(), testing::_))
        .WillOnce(testing::Return(ov::SoPtr<ov::ICompiledModel>{imported_model}));
    EXPECT_NO_THROW(ov::npuw::CompiledModel::import_model(stream, plugin, {}));
}

TEST(CompiledModelOrcImportValidationTest, RejectsInputRoutingToMissingSubmodel) {
    auto compiled = make_compiled_model_with_input_link({0u, 0u});
    expect_validation_throw_contains(compiled, "m_inputs_to_submodels_inputs[0] input submodel index 0");
}

TEST(CompiledModelOrcImportValidationTest, RejectsInputPortIndexOutOfRange) {
    auto compiled = make_compiled_model_with_input_link({0u, 1u});
    add_fake_submodel(compiled);

    expect_validation_throw_contains(compiled, "m_inputs_to_submodels_inputs[0] input port index 1");
}

TEST(CompiledModelOrcImportValidationTest, RejectsOutputRoutingToMissingSubmodel) {
    auto compiled = make_compiled_model_with_input_link(ov::npuw::CompiledModel::NO_LINK);
    compiled->m_outputs_to_submodels_outputs = {{0u, 0u}};

    expect_validation_throw_contains(compiled, "m_outputs_to_submodels_outputs[0] output submodel index 0");
}

TEST(CompiledModelOrcImportValidationTest, RejectsOutputPortIndexOutOfRange) {
    auto compiled = make_compiled_model_with_input_link(ov::npuw::CompiledModel::NO_LINK);
    add_fake_submodel(compiled);
    compiled->m_outputs_to_submodels_outputs = {{0u, 1u}};

    expect_validation_throw_contains(compiled, "m_outputs_to_submodels_outputs[0] output port index 1");
}

TEST(CompiledModelOrcImportValidationTest, RejectsNoLinkOutputRouting) {
    auto compiled = make_compiled_model_with_input_link(ov::npuw::CompiledModel::NO_LINK);
    add_fake_submodel(compiled);
    compiled->m_outputs_to_submodels_outputs = {ov::npuw::CompiledModel::NO_LINK};

    expect_validation_throw_contains(compiled, "m_outputs_to_submodels_outputs[0] output link: NO_LINK is not allowed");
}

TEST(CompiledModelOrcImportValidationTest, RejectsReplacedByOutOfRange) {
    auto compiled = make_compiled_model_with_input_link(ov::npuw::CompiledModel::NO_LINK);
    compiled->m_compiled_submodels.emplace_back();
    compiled->m_compiled_submodels[0].replaced_by = 1u;

    expect_validation_throw_contains(compiled, "m_compiled_submodels[0].replaced_by index 1");
}

TEST(CompiledModelOrcImportValidationTest, RejectsReplacedByTargetWithoutCompiledModel) {
    auto compiled = make_compiled_model_with_input_link(ov::npuw::CompiledModel::NO_LINK);
    compiled->m_compiled_submodels.emplace_back();
    compiled->m_compiled_submodels.emplace_back();
    compiled->m_compiled_submodels[1].replaced_by = 0u;

    expect_validation_throw_contains(compiled, "m_compiled_submodels[1].replaced_by target 0 has no compiled model");
}

TEST(CompiledModelOrcImportValidationTest, SubmodelDeviceRejectsOutOfRangeIndex) {
    auto compiled = make_compiled_model_with_input_link(ov::npuw::CompiledModel::NO_LINK);
    compiled->m_compiled_submodels.emplace_back();

    EXPECT_THROW(compiled->submodel_device(1), ov::Exception);
    EXPECT_EQ(compiled->submodel_device(0), "");
}

TEST(CompiledModelOrcImportValidationTest, SubmodelDeviceRejectsOutOfRangeReplacement) {
    auto compiled = make_compiled_model_with_input_link(ov::npuw::CompiledModel::NO_LINK);
    compiled->m_compiled_submodels.emplace_back();
    compiled->m_compiled_submodels[0].replaced_by = 1u;

    EXPECT_THROW(compiled->submodel_device(0), ov::Exception);
    compiled->m_compiled_submodels[0].replaced_by = 0u;
    EXPECT_EQ(compiled->submodel_device(0), "");
}

TEST(CompiledModelOrcImportValidationTest, RejectsInputsTableSizeMismatch) {
    auto compiled = make_compiled_model_with_input_link(ov::npuw::CompiledModel::NO_LINK);
    compiled->m_inputs_to_submodels_inputs.clear();

    expect_validation_throw_contains(compiled, "Invalid m_inputs_to_submodels_inputs size 0");

    compiled->m_inputs_to_submodels_inputs = {ov::npuw::CompiledModel::NO_LINK, ov::npuw::CompiledModel::NO_LINK};
    expect_validation_throw_contains(compiled, "Invalid m_inputs_to_submodels_inputs size 2");
}

TEST(CompiledModelOrcImportValidationTest, RejectsOutputsTableSizeMismatch) {
    auto compiled = make_compiled_model_with_input_link(ov::npuw::CompiledModel::NO_LINK);
    compiled->m_outputs_to_submodels_outputs.clear();

    expect_validation_throw_contains(compiled, "Invalid m_outputs_to_submodels_outputs size 0");

    compiled->m_outputs_to_submodels_outputs = {ov::npuw::CompiledModel::NO_LINK, ov::npuw::CompiledModel::NO_LINK};
    expect_validation_throw_contains(compiled, "Invalid m_outputs_to_submodels_outputs size 2");
}

TEST(CompiledModelOrcImportValidationTest, RejectsParamSubscribersKeyOutOfRange) {
    auto compiled = make_compiled_model_with_input_link(ov::npuw::CompiledModel::NO_LINK);
    add_fake_submodel(compiled);
    compiled->m_param_subscribers = {{1u, {{0u, 0u}}}};

    expect_validation_throw_contains(compiled, "Invalid m_param_subscribers key 1");
}

TEST(CompiledModelOrcImportValidationTest, RejectsNoLinkParamSubscriberEntry) {
    auto compiled = make_compiled_model_with_input_link(ov::npuw::CompiledModel::NO_LINK);
    add_fake_submodel(compiled);
    compiled->m_param_subscribers = {{0u, {ov::npuw::CompiledModel::NO_LINK}}};

    expect_validation_throw_contains(compiled, "m_param_subscribers[0] input link: NO_LINK is not allowed");
}

TEST(CompiledModelOrcImportValidationTest, RejectsParamSubscribersPortOutOfRange) {
    auto compiled = make_compiled_model_with_input_link(ov::npuw::CompiledModel::NO_LINK);
    add_fake_submodel(compiled);
    compiled->m_param_subscribers = {{0u, {{0u, 1u}}}};

    expect_validation_throw_contains(compiled, "m_param_subscribers[0] input port index 1");
}

TEST(CompiledModelOrcImportValidationTest, RejectsParamSubscriberSubmodelOutOfRange) {
    auto compiled = make_compiled_model_with_input_link(ov::npuw::CompiledModel::NO_LINK);
    add_fake_submodel(compiled);
    compiled->m_param_subscribers = {{0u, {{7u, 0u}}}};

    expect_validation_throw_contains(compiled, "m_param_subscribers[0] input submodel index 7");
}

TEST(CompiledModelOrcImportValidationTest, ChecksFuncallPortsAgainstReplacedSubmodel) {
    auto compiled = make_compiled_model_with_input_link(ov::npuw::CompiledModel::NO_LINK);
    add_fake_submodel(compiled);
    ov::npuw::CompiledModel::CompiledModelDesc funcall_desc;
    funcall_desc.replaced_by = 0u;
    compiled->m_compiled_submodels.push_back(std::move(funcall_desc));
    compiled->m_submodels_input_to_prev_output = {{{1u, 1u}, {0u, 0u}}};

    expect_validation_throw_contains(compiled, "m_submodels_input_to_prev_output[0] input port index 1");
}

TEST(CompiledModelOrcImportValidationTest, AcceptsValidPrevOutputRouting) {
    auto compiled = make_compiled_model_with_input_link(ov::npuw::CompiledModel::NO_LINK);
    add_fake_submodel(compiled);
    add_fake_submodel(compiled);
    compiled->m_submodels_input_to_prev_output = {{{1u, 0u}, {0u, 0u}}};

    EXPECT_NO_THROW(ov::npuw::CompiledModel::validate_import_routing_tables(compiled));
}

TEST(CompiledModelOrcImportValidationTest, RejectsPrevOutputConsumerSubmodelOutOfRange) {
    auto compiled = make_compiled_model_with_input_link(ov::npuw::CompiledModel::NO_LINK);
    add_fake_submodel(compiled);
    compiled->m_submodels_input_to_prev_output = {{{7u, 0u}, {0u, 0u}}};

    expect_validation_throw_contains(compiled, "m_submodels_input_to_prev_output[0] input submodel index 7");
}

TEST(CompiledModelOrcImportValidationTest, RejectsPrevOutputConsumerPortOutOfRange) {
    auto compiled = make_compiled_model_with_input_link(ov::npuw::CompiledModel::NO_LINK);
    add_fake_submodel(compiled);
    compiled->m_submodels_input_to_prev_output = {{{0u, 5u}, {0u, 0u}}};

    expect_validation_throw_contains(compiled, "m_submodels_input_to_prev_output[0] input port index 5");
}

TEST(CompiledModelOrcImportValidationTest, RejectsPrevOutputProducerSubmodelOutOfRange) {
    auto compiled = make_compiled_model_with_input_link(ov::npuw::CompiledModel::NO_LINK);
    add_fake_submodel(compiled);
    compiled->m_submodels_input_to_prev_output = {{{0u, 0u}, {9u, 0u}}};

    expect_validation_throw_contains(compiled, "m_submodels_input_to_prev_output[0] output submodel index 9");
}

TEST(CompiledModelOrcImportValidationTest, RejectsPrevOutputProducerPortOutOfRange) {
    auto compiled = make_compiled_model_with_input_link(ov::npuw::CompiledModel::NO_LINK);
    add_fake_submodel(compiled);
    compiled->m_submodels_input_to_prev_output = {{{0u, 0u}, {0u, 3u}}};

    expect_validation_throw_contains(compiled, "m_submodels_input_to_prev_output[0] output port index 3");
}

TEST(CompiledModelOrcImportValidationTest, RejectsNoLinkPrevOutputConsumer) {
    auto compiled = make_compiled_model_with_input_link(ov::npuw::CompiledModel::NO_LINK);
    add_fake_submodel(compiled);
    compiled->m_submodels_input_to_prev_output = {{ov::npuw::CompiledModel::NO_LINK, {0u, 0u}}};

    expect_validation_throw_contains(compiled,
                                     "m_submodels_input_to_prev_output[0] input link: NO_LINK is not allowed");
}

TEST(CompiledModelOrcImportValidationTest, RejectsNoLinkPrevOutputProducer) {
    auto compiled = make_compiled_model_with_input_link(ov::npuw::CompiledModel::NO_LINK);
    add_fake_submodel(compiled);
    compiled->m_submodels_input_to_prev_output = {{{0u, 0u}, ov::npuw::CompiledModel::NO_LINK}};

    expect_validation_throw_contains(compiled,
                                     "m_submodels_input_to_prev_output[0] output link: NO_LINK is not allowed");
}

// Spatial IO is set up from the function body (see the JustInferRequest constructor), so round-trip a body
// and a separate call to it with a nonzero tail.
TEST(CompiledModelOrcImportValidationTest, SpatialFunctionSurvivesExportImport) {
    constexpr std::size_t num_inputs = 2u;
    auto [plugin, core] = make_import_plugin(num_inputs);
    auto compiled = make_compiled_model_with_input_link({0u, 0u}, num_inputs, plugin);
    compiled->m_dev_list = {"CPU"};
    compiled->m_cfg.update({{"NPUW_DEVICES", "CPU"}});
    add_fake_submodel(compiled, num_inputs);
    auto& body = compiled->m_compiled_submodels.back();
    body.replaced_by = 0u;
    set_spatial(body, 1u, num_inputs, 2u);
    add_fake_funcall_submodel(compiled, 0u, num_inputs, 0u);

    std::stringstream blob;
    compiled->export_model(blob);
    std::shared_ptr<ov::npuw::CompiledModel> imported;
    ASSERT_NO_THROW(imported = ov::npuw::CompiledModel::import_model(blob, plugin, {}));

    ASSERT_EQ(imported->m_compiled_submodels.size(), 2u);
    const auto& spatial = imported->m_compiled_submodels[0].spatial;
    ASSERT_TRUE(spatial.has_value());
    EXPECT_EQ(spatial->tail_size, 2u);
    EXPECT_EQ(spatial->range, spatial->nway * spatial->nway_iters + spatial->tail_size);
    ASSERT_EQ(spatial->params.size(), 1u);
    EXPECT_EQ(spatial->params[0].idx, 1u);
    EXPECT_EQ(imported->m_compiled_submodels[1].replaced_by, std::optional<std::size_t>{0u});
    EXPECT_EQ(imported->m_compiled_submodels[1].param_base, num_inputs);
}

TEST(CompiledModelOrcImportValidationTest, RejectsSpatialBlobWithWildParamIdx) {
    auto compiled = make_compiled_model_with_input_link(ov::npuw::CompiledModel::NO_LINK);
    add_fake_submodel(compiled);
    // Shape of a crafted blob: an index far past the port count, paired with a param_base
    // large enough that the spatial IO vectors would be resized to accept it.
    set_spatial(compiled->m_compiled_submodels.back(), 0xDEADBEEFu, 0xFFFFFFFFu, 2u);

    expect_validation_throw_contains(compiled,
                                     "m_compiled_submodels[0].spatial->params[0] input port index 3735928559");
}

TEST(CompiledModelOrcImportValidationTest, RejectsSpatialParamIdxBeyondParamBase) {
    auto compiled = make_compiled_model_with_input_link(ov::npuw::CompiledModel::NO_LINK);
    add_fake_submodel(compiled);
    set_spatial(compiled->m_compiled_submodels.back(), 0u, 0u, 2u);

    expect_validation_throw_contains(compiled, "m_compiled_submodels[0].spatial->params[0] input port index");
}

constexpr std::size_t hfa_logical_inputs = 8u;
constexpr std::size_t hfa_tile_inputs = 7u;

std::shared_ptr<ov::npuw::CompiledModel> make_block_kv_hfa_model(std::shared_ptr<TestPlugin> plugin = nullptr) {
    auto compiled = make_compiled_model_with_input_link(ov::npuw::CompiledModel::NO_LINK, hfa_logical_inputs, plugin);
    add_fake_submodel(compiled, hfa_tile_inputs);

    auto& desc = compiled->m_compiled_submodels.back();
    desc.replaced_by = 0u;
    desc.param_base = hfa_logical_inputs;
    ov::npuw::v1::subgraphs::RuntimeBehaviorSpec behavior;
    behavior.handles_function_prologue = true;
    desc.pipeline.runtime_behavior = std::move(behavior);

    auto hfa = std::make_shared<ov::npuw::compiled::HostFlashAttention>();
    auto& info = hfa->_sdpa_attention_info;
    info._query_size = 1u;
    info._context_size = 3u;
    info._k_seq_dim = 0u;
    info._v_seq_dim = 0u;
    info._sdpa_indices = {4u, {0u, 2u}, {1u, 3u}, 5u, 6u, 7u};
    info._tile_input_indices = {5u, 3u, 4u, 6u, 0u, 1u, 2u};
    info._tile_output_indices = {0u, 1u, 2u};
    hfa->_past_tile_size = 1;
    hfa->_final_tile_size = 1;
    hfa->_compiled_tile_model = desc.compiled_model;
    hfa->_compiled_final_tile_model = desc.compiled_model;
    ov::npuw::attn::put_compiled_hfa(desc.pipeline.context, std::move(hfa));

    for (std::size_t i = 0; i < hfa_logical_inputs; ++i) {
        compiled->m_inputs_to_submodels_inputs[i] = {0u, i};
        compiled->m_param_subscribers[i] = {{1u, i}};
    }
    add_fake_funcall_submodel(compiled, 0u, hfa_logical_inputs, 0u);
    return compiled;
}

std::pair<std::shared_ptr<TestPlugin>, std::shared_ptr<TestCore>> make_block_kv_hfa_import_plugin() {
    return make_import_plugin(hfa_tile_inputs);
}

TEST(CompiledModelOrcImportValidationTest, BlockKvHfaLogicalInputsSurviveExportImport) {
    auto [plugin, core] = make_block_kv_hfa_import_plugin();
    auto compiled = make_block_kv_hfa_model(plugin);
    compiled->m_dev_list = {"CPU"};
    compiled->m_cfg.update({{"NPUW_DEVICES", "CPU"}});

    std::stringstream blob;
    compiled->export_model(blob);
    auto imported = ov::npuw::CompiledModel::import_model(blob, plugin, {});

    ASSERT_EQ(imported->m_compiled_submodels.size(), 2u);
    EXPECT_EQ(imported->m_compiled_submodels[0].param_base, hfa_logical_inputs);
    EXPECT_EQ(imported->m_compiled_submodels[1].param_base, hfa_logical_inputs);
    const auto* imported_hfa = ov::npuw::attn::get_compiled_hfa(imported->m_compiled_submodels[0].pipeline.context);
    ASSERT_NE(imported_hfa, nullptr);
    EXPECT_EQ(imported_hfa->_sdpa_attention_info._sdpa_indices.past_key_blocks, (std::vector<std::size_t>{0u, 2u}));
    EXPECT_EQ(imported_hfa->_sdpa_attention_info._sdpa_indices.past_value_blocks, (std::vector<std::size_t>{1u, 3u}));
    EXPECT_TRUE(imported_hfa->is_valid());
}

TEST(CompiledModelOrcImportValidationTest, RejectsBlockKvHfaClosureBeyondTileInputs) {
    for (const auto submodel_idx : {0u, 1u}) {
        for (const auto param_base : {hfa_tile_inputs - 1u, hfa_logical_inputs}) {
            SCOPED_TRACE(testing::Message() << "submodel: " << submodel_idx << ", param_base: " << param_base);
            auto compiled = make_block_kv_hfa_model();
            auto& desc = compiled->m_compiled_submodels[submodel_idx];
            desc.param_base = param_base;
            desc.closure.get().closure.resize(2u);

            EXPECT_THROW(ov::npuw::validate_submodel_indices(desc.host_gather,
                                                             desc.quant_unpack_gather,
                                                             desc.param_base,
                                                             desc.closure.get().closure.size(),
                                                             true,
                                                             hfa_tile_inputs,
                                                             true),
                         ov::Exception);
        }
    }
}

TEST(CompiledModelOrcImportValidationTest, RejectsBlockKvHfaParamBeyondFunctionInputSources) {
    for (const auto submodel_idx : {0u, 1u}) {
        for (const auto param_base : {std::size_t{1u} << 20, std::numeric_limits<std::size_t>::max()}) {
            SCOPED_TRACE(testing::Message() << "submodel: " << submodel_idx << ", param_base: " << param_base);
            auto compiled = make_block_kv_hfa_model();
            compiled->m_compiled_submodels[submodel_idx].param_base = param_base;

            expect_validation_throw_contains(compiled,
                                             "m_compiled_submodels[" + std::to_string(submodel_idx) + "].param_base");
        }
    }
}

TEST(CompiledModelOrcImportValidationTest, RejectsHfaParamBeyondFunctionArity) {
    {
        auto compiled = make_block_kv_hfa_model();
        auto* hfa = ov::npuw::attn::get_compiled_hfa(compiled->m_compiled_submodels[0].pipeline.context);
        hfa->_sdpa_attention_info._sdpa_indices.query = hfa_logical_inputs;
        expect_validation_throw_contains(compiled, "m_compiled_submodels[0] HFA query parameter index 8");
    }
    {
        auto compiled = make_block_kv_hfa_model();
        auto* hfa = ov::npuw::attn::get_compiled_hfa(compiled->m_compiled_submodels[0].pipeline.context);
        hfa->_sdpa_attention_info._sdpa_indices.past_value_zp_blocks = {1u, hfa_logical_inputs};
        expect_validation_throw_contains(compiled,
                                         "m_compiled_submodels[0] HFA past value zero-point parameter index 8");
    }
}

TEST(CompiledModelOrcImportValidationTest, RejectsHfaParamWithoutRoutedInput) {
    // The attention mask (slot 7) is unrouted for the body, then for the call.
    {
        auto compiled = make_block_kv_hfa_model();
        compiled->m_inputs_to_submodels_inputs[7] = ov::npuw::CompiledModel::NO_LINK;
        expect_validation_throw_contains(compiled,
                                         "m_compiled_submodels[0]: HFA attention mask parameter 7 has no input");
    }
    {
        auto compiled = make_block_kv_hfa_model();
        compiled->m_param_subscribers.erase(7u);
        expect_validation_throw_contains(compiled,
                                         "m_compiled_submodels[1]: HFA attention mask parameter 7 has no input");
    }
    // A routed submodel output satisfies the slot as well as a global input does.
    {
        auto compiled = make_block_kv_hfa_model();
        compiled->m_param_subscribers.erase(7u);
        compiled->m_submodels_input_to_prev_output[{1u, 7u}] = {0u, 0u};
        EXPECT_NO_THROW(ov::npuw::CompiledModel::validate_import_routing_tables(compiled));
    }
    // Quantization params are required only when present, and then must be routed like the rest.
    {
        auto compiled = make_block_kv_hfa_model();
        auto* hfa = ov::npuw::attn::get_compiled_hfa(compiled->m_compiled_submodels[0].pipeline.context);
        hfa->_sdpa_attention_info._sdpa_indices.attention_mask = 4u;
        hfa->_sdpa_attention_info._sdpa_indices.past_key_scale_blocks = {0u, 7u};
        compiled->m_param_subscribers.erase(7u);
        expect_validation_throw_contains(compiled, "m_compiled_submodels[1]: HFA past key scale parameter 7");
    }
}

TEST(CompiledModelOrcImportValidationTest, ImportRejectsBlockKvHfaClosureBeyondTileInputs) {
    for (const auto submodel_idx : {0u, 1u}) {
        SCOPED_TRACE(submodel_idx);
        auto [plugin, core] = make_block_kv_hfa_import_plugin();
        auto compiled = make_block_kv_hfa_model(plugin);
        compiled->m_dev_list = {"CPU"};
        compiled->m_cfg.update({{"NPUW_DEVICES", "CPU"}});
        compiled->m_compiled_submodels.front().forced_to_fcall = true;
        auto& desc = compiled->m_compiled_submodels[submodel_idx];
        desc.param_base = hfa_tile_inputs - 1u;
        auto& closure = desc.closure.get();
        closure.closure = {ov::Tensor(ov::element::f32, ov::Shape{1u})};
        closure.closure_uid = {-1};
        closure.is_remote = {false};

        std::stringstream blob;
        ASSERT_NO_THROW(compiled->export_model(blob));
        auto root = ov::npuw::orc::read_file(blob);
        auto& payload = root.children.at(submodel_idx + 1u).payload;
        auto reader = ov::npuw::s11n::Stream::memory_reader(payload.data(), payload.size());
        std::size_t device_index = 0u;
        bool has_compiled_model = false;
        reader & device_index & has_compiled_model;
        if (has_compiled_model) {
            std::string model_blob;
            reader & model_blob;
        }
        std::optional<std::size_t> replaced_by;
        reader & replaced_by;
        const auto param_base_offset = payload.size() - reader.remaining();
        std::size_t param_base = 0u;
        reader & param_base;
        ASSERT_EQ(param_base, hfa_tile_inputs - 1u);
        // Corrupt an otherwise in-bounds CPU closure without invoking export-time validation.
        std::memcpy(payload.data() + param_base_offset, &hfa_logical_inputs, sizeof(hfa_logical_inputs));

        std::stringstream malformed_blob;
        ov::npuw::orc::write_file(malformed_blob, root, ov::npuw::orc::schema_npuw::NPUW_ORC_PARTITIONED_SCHEMA);
        try {
            ov::npuw::CompiledModel::import_model(malformed_blob, plugin, {});
            FAIL() << "Expected import to reject an out-of-bounds HFA closure";
        } catch (const ov::Exception& ex) {
            EXPECT_NE(std::string(ex.what()).find("param_base"), std::string::npos) << ex.what();
        }
    }
}

TEST(CompiledModelOrcImportValidationTest, RejectsBlockKvHfaSpatialParamIdxAtTileInputCount) {
    auto compiled = make_block_kv_hfa_model();
    set_spatial(compiled->m_compiled_submodels.front(), hfa_tile_inputs, hfa_logical_inputs, 2u);

    expect_validation_throw_contains(compiled, "m_compiled_submodels[0].spatial->params[0] input port index");
}

// The port vector read at the paired site stays in range (idx < inputs()), so only the
// idx < param_base bound rejects the out-of-range write into the param_base-sized tail vector.
TEST(CompiledModelOrcImportValidationTest, RejectsSpatialParamIdxInClosureRange) {
    auto compiled = make_compiled_model_with_input_link(ov::npuw::CompiledModel::NO_LINK);
    add_fake_submodel(compiled, 2u);
    auto& desc = compiled->m_compiled_submodels.back();
    desc.closure.get().closure.resize(1u);
    set_spatial(desc, 1u, 1u, 2u);

    expect_validation_throw_contains(compiled, "m_compiled_submodels[0].spatial->params[0] input port index 1");
}

// param_base is inflated past the real port count so that the param_base-sized vectors accept
// an idx that is still out of range for the port vector itself.
TEST(CompiledModelOrcImportValidationTest, RejectsInflatedParamBaseWithParamIdxAtPortCount) {
    auto compiled = make_compiled_model_with_input_link(ov::npuw::CompiledModel::NO_LINK);
    add_fake_submodel(compiled, 2u);
    set_spatial(compiled->m_compiled_submodels.back(), 2u, 3u, 2u);

    expect_validation_throw_contains(compiled, "m_compiled_submodels[0].spatial->params[0] input port index 2");
}

}  // namespace
