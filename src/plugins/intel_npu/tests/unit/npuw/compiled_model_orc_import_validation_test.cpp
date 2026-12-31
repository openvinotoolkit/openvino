// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <map>
#include <memory>
#include <ranges>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "common_test_utils/test_assertions.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"

#define private public
#include "compiled_model.hpp"
#undef private

#include "attn/attn_subgraph.hpp"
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
    const std::pair<std::size_t, std::size_t>& input_link) {
    auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1});
    param->output(0).get_tensor().set_names({"input"});
    auto res = std::make_shared<ov::op::v0::Result>(param);
    res->output(0).get_tensor().set_names({"output"});
    auto model =
        std::make_shared<ov::Model>(ov::OutputVector{res->output(0)}, ov::ParameterVector{param}, "test_model");

    auto plugin = make_test_plugin();
    auto compiled = std::make_shared<ov::npuw::CompiledModel>(model, plugin, true);

    compiled->m_inputs_to_submodels_inputs = {input_link};
    compiled->m_outputs_to_submodels_outputs = {{0u, 0u}};
    compiled->m_param_subscribers.clear();
    compiled->m_submodels_input_to_prev_output.clear();
    compiled->m_dev_list.clear();
    compiled->m_non_npuw_props.clear();
    compiled->set_weights_bank(ov::npuw::weights::bank("test_bank", plugin->get_core(), ""));

    return compiled;
}

std::shared_ptr<ov::Model> make_simple_model(const std::string& name) {
    auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1});
    auto res = std::make_shared<ov::op::v0::Result>(param);
    return std::make_shared<ov::Model>(ov::OutputVector{res->output(0)}, ov::ParameterVector{param}, name);
}

class ExportableSubCompiledModel final : public ov::ICompiledModel {
public:
    // An NPU compiled model without a physical device reports an empty execution_devices list (offline compile)
    ExportableSubCompiledModel(const std::shared_ptr<ov::Model>& model,
                               const std::shared_ptr<const ov::IPlugin>& plugin,
                               std::vector<std::string> exec_devices = {"NPU"})
        : ov::ICompiledModel(model, plugin, nullptr, nullptr),
          m_model(model),
          m_exec_devices(std::move(exec_devices)) {}

    void export_model(std::ostream& stream) const override {
        stream.write("compiled", 8);
    }
    std::shared_ptr<const ov::Model> get_runtime_model() const override {
        return m_model;
    }
    void set_property(const ov::AnyMap&) override {}
    ov::Any get_property(const std::string& name) const override {
        if (name == ov::execution_devices.name()) {
            return m_exec_devices;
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
    std::vector<std::string> m_exec_devices;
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

void add_fake_submodel(const std::shared_ptr<ov::npuw::CompiledModel>& compiled) {
    auto model = make_simple_model("fake_sub");
    auto plugin = make_test_plugin();
    ov::npuw::CompiledModel::CompiledModelDesc desc;
    desc.compiled_model = ov::SoPtr<ov::ICompiledModel>{std::make_shared<FakeSubCompiledModel>(model, plugin)};
    compiled->m_compiled_submodels.push_back(std::move(desc));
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

    compiled->m_inputs_to_submodels_inputs = {ov::npuw::CompiledModel::NO_LINK,
                                              ov::npuw::CompiledModel::NO_LINK};
    expect_validation_throw_contains(compiled, "Invalid m_inputs_to_submodels_inputs size 2");
}

TEST(CompiledModelOrcImportValidationTest, RejectsOutputsTableSizeMismatch) {
    auto compiled = make_compiled_model_with_input_link(ov::npuw::CompiledModel::NO_LINK);
    compiled->m_outputs_to_submodels_outputs.clear();

    expect_validation_throw_contains(compiled, "Invalid m_outputs_to_submodels_outputs size 0");

    compiled->m_outputs_to_submodels_outputs = {ov::npuw::CompiledModel::NO_LINK,
                                                ov::npuw::CompiledModel::NO_LINK};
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

TEST(CompiledModelOrcImportValidationTest, ChecksFuncallOutputPortsAgainstReplacedSubmodel) {
    auto compiled = make_compiled_model_with_input_link(ov::npuw::CompiledModel::NO_LINK);
    add_fake_submodel(compiled);
    ov::npuw::CompiledModel::CompiledModelDesc funcall_desc;
    funcall_desc.replaced_by = 0u;
    compiled->m_compiled_submodels.push_back(std::move(funcall_desc));
    // The function body has a single output
    compiled->m_outputs_to_submodels_outputs = {{1u, 1u}};

    expect_validation_throw_contains(compiled, "m_outputs_to_submodels_outputs[0] output port index 1");
}

TEST(CompiledModelOrcImportValidationTest, BoundsBlockKVHFAFuncallPortsByFunctionBodyParamBase) {
    auto compiled = make_compiled_model_with_input_link(ov::npuw::CompiledModel::NO_LINK);
    add_fake_submodel(compiled);
    add_fake_submodel(compiled);

    // Block-KV HFA routes one function param per KV block, more than the single input of the body's
    // tile model. Only the function body carries the pipeline and the param_base; the call's own
    // param_base is left at 0.
    auto& body = compiled->m_compiled_submodels[1];
    body.param_base = 4u;
    ov::npuw::v1::subgraphs::RuntimeBehaviorSpec behavior;
    behavior.handles_function_prologue = true;
    body.pipeline.runtime_behavior = std::move(behavior);
    auto hfa = std::make_shared<ov::npuw::compiled::HostFlashAttention>();
    auto& sdpa_indices = hfa->_sdpa_attention_info._sdpa_indices;
    sdpa_indices.past_key_blocks = {0, 2};
    sdpa_indices.past_value_blocks = {1, 3};
    ov::npuw::attn::put_compiled_hfa(body.pipeline.context, hfa);

    ov::npuw::CompiledModel::CompiledModelDesc funcall_desc;
    funcall_desc.replaced_by = 1u;
    compiled->m_compiled_submodels.push_back(std::move(funcall_desc));

    compiled->m_submodels_input_to_prev_output = {{{2u, 3u}, {0u, 0u}}};
    EXPECT_NO_THROW(ov::npuw::CompiledModel::validate_import_routing_tables(compiled));

    compiled->m_submodels_input_to_prev_output = {{{2u, 4u}, {0u, 0u}}};
    expect_validation_throw_contains(compiled, "m_submodels_input_to_prev_output[0] input port index 4");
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

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// Offline (no physical device) export/import through the real ORC path with a mocked core
// ---------------------------------------------------------------------------------------------------------------
namespace {

struct OfflineBlobSpec {
    std::vector<std::string> dev_list;
    std::string compile_device;             // what compile_for_success records
    std::vector<std::string> exec_devices;  // what the compiled submodel reports
    bool ensure_compatibility = false;
    bool off_device_weights = false;  // weights were banked off-device (no bank references in these fixtures)
};

std::shared_ptr<ov::npuw::CompiledModel> make_offline_compiled_model(const std::shared_ptr<TestPlugin>& plugin,
                                                                     const std::shared_ptr<TestCore>& core,
                                                                     const OfflineBlobSpec& spec) {
    auto compiled = std::make_shared<ov::npuw::CompiledModel>(make_simple_model("outer"), plugin, true);
    std::map<std::string, std::string> props = {{"NPUW_DEVICES", spec.dev_list.front()}};
    if (spec.ensure_compatibility) {
        props["NPUW_ENSURE_COMPATIBILITY"] = "YES";
    }
    compiled->m_cfg.update(props);
    compiled->m_dev_list = spec.dev_list;
    compiled->m_inputs_to_submodels_inputs = {ov::npuw::CompiledModel::NO_LINK};
    compiled->m_outputs_to_submodels_outputs = {{0u, 0u}};
    compiled->m_param_subscribers.clear();
    compiled->m_submodels_input_to_prev_output.clear();
    compiled->set_weights_bank(ov::npuw::weights::bank("test_bank", core, ""));

    ov::npuw::CompiledModel::CompiledModelDesc desc;
    desc.compiled_model =
        ov::SoPtr<ov::ICompiledModel>{std::make_shared<ExportableSubCompiledModel>(make_simple_model("submodel"),
                                                                                   std::make_shared<TestPlugin>(),
                                                                                   spec.exec_devices)};
    desc.compile_device = spec.compile_device;
    desc.off_device_weights = spec.off_device_weights;
    desc.replaced_by = 0;
    compiled->m_compiled_submodels.push_back(std::move(desc));
    return compiled;
}

std::string export_blob(const ov::npuw::CompiledModel& compiled) {
    std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
    compiled.export_model(stream);
    return stream.str();
}

// Imports the blob and returns the device name NPUW asked the core to import the submodel on
std::string import_and_get_device(const std::string& blob,
                                  const std::shared_ptr<TestPlugin>& plugin,
                                  const std::shared_ptr<TestCore>& core,
                                  const std::vector<std::string>& imported_exec_devices,
                                  std::shared_ptr<ov::npuw::CompiledModel>* result = nullptr) {
    std::string device;
    EXPECT_CALL(*core, import_model(testing::A<std::istream&>(), testing::A<const std::string&>(), testing::_))
        .WillOnce([&](std::istream&, const std::string& dev, const ov::AnyMap&) {
            device = dev;
            return ov::SoPtr<ov::ICompiledModel>{
                std::make_shared<ExportableSubCompiledModel>(make_simple_model("imported"),
                                                             plugin,
                                                             imported_exec_devices)};
        });
    std::istringstream input(blob, std::ios::in | std::ios::binary);
    auto imported = ov::npuw::CompiledModel::import_model(input, plugin, {});
    if (result) {
        *result = imported;
    }
    return device;
}

}  // namespace

// The bug: an NPU submodel compiled without a device reports no execution device and export threw.
TEST(OfflineExportTest, ExportsAndImportsOnTheCompileDevice) {
    auto [plugin, core] = make_test_plugin_with_core();
    auto compiled = make_offline_compiled_model(plugin, core, {{"NPU"}, "NPU", {}});
    std::string blob;
    ASSERT_NO_THROW(blob = export_blob(*compiled));
    EXPECT_EQ(std::string::npos, blob.find("OFF_DEVICE"));
    EXPECT_EQ("NPU", import_and_get_device(blob, plugin, core, {"NPU.0"}));
}

// Without a recorded compile device there is nothing to export for: a readable error, not an assertion
TEST(OfflineExportTest, MissingCompileDeviceGivesReadableError) {
    auto [plugin, core] = make_test_plugin_with_core();
    auto compiled = make_offline_compiled_model(plugin, core, {{"NPU"}, "", {}});
    OV_EXPECT_THROW_HAS_SUBSTRING(export_blob(*compiled), ov::Exception, "not listed in NPUW_DEVICES (NPU)");
}

// NPUW_DEVICES=NPU.4000,NPU.5010 with a subgraph compiled for the second entry keeps that entry
TEST(OfflineExportTest, PinnedSecondDeviceSurvivesRoundTrip) {
    auto [plugin, core] = make_test_plugin_with_core();
    auto compiled = make_offline_compiled_model(plugin, core, {{"NPU.4000", "NPU.5010"}, "NPU.5010", {}});
    const auto blob = export_blob(*compiled);
    EXPECT_EQ("NPU.5010", import_and_get_device(blob, plugin, core, {}));
}

TEST(OfflineExportTest, FirstOfTwoDevicesIsKept) {
    auto [plugin, core] = make_test_plugin_with_core();
    auto compiled = make_offline_compiled_model(plugin, core, {{"NPU.4000", "NPU.5010"}, "NPU.4000", {}});
    EXPECT_EQ("NPU.4000", import_and_get_device(export_blob(*compiled), plugin, core, {}));
}

// Baseline behaviour pinned: the recorded device name is handed to the core verbatim. NPUW does not retarget a
// device the host may not have (e.g. NPU.99); the plugin decides ("Device not found.").
TEST(OfflineExportTest, RecordedDeviceIsImportedVerbatim) {
    auto [plugin, core] = make_test_plugin_with_core();
    auto compiled = make_offline_compiled_model(plugin, core, {{"NPU.99"}, "NPU.99", {}});
    EXPECT_EQ("NPU.99", import_and_get_device(export_blob(*compiled), plugin, core, {}));
}

// An on-device model keeps using its execution device; the compile device is never consulted
TEST(OfflineExportTest, OnDeviceExportIsUnchanged) {
    auto [plugin, core] = make_test_plugin_with_core();
    auto compiled = make_offline_compiled_model(plugin, core, {{"NPU"}, "CPU", {"NPU.0"}});
    EXPECT_EQ("NPU", import_and_get_device(export_blob(*compiled), plugin, core, {"NPU.0"}));
}

// NPUW_ENSURE_COMPATIBILITY used to reject the empty device of an off-device submodel
TEST(OfflineExportTest, EnsureCompatibilityAcceptsOfflineNpu) {
    auto [plugin, core] = make_test_plugin_with_core();
    auto compiled = make_offline_compiled_model(plugin, core, {{"NPU"}, "NPU", {}, true});
    EXPECT_NO_THROW(export_blob(*compiled));
}

TEST(OfflineExportTest, EnsureCompatibilityStillRejectsNonNpu) {
    auto [plugin, core] = make_test_plugin_with_core();
    auto compiled = make_offline_compiled_model(plugin, core, {{"CPU"}, "CPU", {}, true});
    OV_EXPECT_THROW_HAS_SUBSTRING(export_blob(*compiled), ov::Exception, "device \"CPU\"");
    auto on_device_cpu = make_offline_compiled_model(plugin, core, {{"CPU"}, "CPU", {"CPU"}, true});
    OV_EXPECT_THROW_HAS_SUBSTRING(export_blob(*on_device_cpu), ov::Exception, "device \"CPU\"");
}

// An imported model can be exported again even if it still has no execution device
TEST(OfflineExportTest, ReExportAfterImportKeepsTheDevice) {
    auto [plugin, core] = make_test_plugin_with_core();
    auto compiled = make_offline_compiled_model(plugin, core, {{"NPU.4000", "NPU.5010"}, "NPU.5010", {}});
    std::shared_ptr<ov::npuw::CompiledModel> imported;
    ASSERT_EQ("NPU.5010", import_and_get_device(export_blob(*compiled), plugin, core, {}, &imported));
    ASSERT_NE(nullptr, imported);

    std::string again;
    ASSERT_NO_THROW(again = export_blob(*imported));
    EXPECT_EQ("NPU.5010", import_and_get_device(again, plugin, core, {}));
}

// On a host with the device the imported submodel reports its physical device ("NPU.0"), not the selector it was
// imported on. A re-export must still keep the pinned entry instead of falling back to the first NPU entry.
TEST(OfflineExportTest, ReExportAfterImportOnPhysicalNpuKeepsPinnedSelector) {
    auto [plugin, core] = make_test_plugin_with_core();
    auto compiled = make_offline_compiled_model(plugin, core, {{"NPU.4000", "NPU.5010"}, "NPU.5010", {}});
    std::shared_ptr<ov::npuw::CompiledModel> imported;
    ASSERT_EQ("NPU.5010", import_and_get_device(export_blob(*compiled), plugin, core, {"NPU.0"}, &imported));
    ASSERT_NE(nullptr, imported);

    std::string again;
    ASSERT_NO_THROW(again = export_blob(*imported));
    EXPECT_EQ("NPU.5010", import_and_get_device(again, plugin, core, {"NPU.0"}));
}

// The same for the first entry and for an un-indexed selector
TEST(OfflineExportTest, ReExportOnPhysicalNpuKeepsOtherSelectors) {
    for (const auto& selector : std::vector<std::string>{"NPU.4000", "NPU"}) {
        auto [plugin, core] = make_test_plugin_with_core();
        auto compiled = make_offline_compiled_model(plugin, core, {{"NPU.4000", "NPU.5010", "NPU"}, selector, {}});
        std::shared_ptr<ov::npuw::CompiledModel> imported;
        ASSERT_EQ(selector, import_and_get_device(export_blob(*compiled), plugin, core, {"NPU.0"}, &imported));
        EXPECT_EQ(selector, import_and_get_device(export_blob(*imported), plugin, core, {"NPU.0"})) << selector;
    }
}

// An offline subgraph without bank references needs no bank on import: it can be exported after it failed over to
// CPU and is imported on the device it runs on now.
TEST(OfflineExportTest, ExportAfterFailoverWithoutBankedWeights) {
    auto [plugin, core] = make_test_plugin_with_core();
    auto compiled = make_offline_compiled_model(plugin, core, {{"NPU", "CPU"}, "NPU", {"CPU"}, false, true});
    std::string blob;
    ASSERT_NO_THROW(blob = export_blob(*compiled));
    EXPECT_EQ("CPU", import_and_get_device(blob, plugin, core, {"CPU"}));
}
