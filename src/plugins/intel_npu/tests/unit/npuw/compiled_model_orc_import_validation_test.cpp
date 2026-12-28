// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <optional>
#include <ranges>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "common_test_utils/test_assertions.hpp"
#include "intel_npu/config/config.hpp"
#include "intel_npu/config/npuw.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/util/codec_xor.hpp"

#define private public
#include "compiled_model.hpp"
#undef private
#define protected public
#include "llm_compiled_model.hpp"
#undef protected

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
    FakeSubCompiledModel(const std::shared_ptr<ov::Model>& model,
                        const std::shared_ptr<const ov::IPlugin>& plugin,
                        std::string execution_device = "NPU")
        : ov::ICompiledModel(model, plugin, nullptr, nullptr),
          m_model(model),
          m_execution_device(std::move(execution_device)) {}

    void export_model(std::ostream& stream) const override {
        stream << "inert test model";
    }
    std::shared_ptr<const ov::Model> get_runtime_model() const override {
        return m_model;
    }
    void set_property(const ov::AnyMap&) override {}
    ov::Any get_property(const std::string& name) const override {
        // Needed by CompiledModel::submodel_device() to resolve which m_dev_list entry this submodel belongs to.
        if (name == ov::execution_devices.name() && !m_execution_device.empty()) {
            return std::vector<std::string>{m_execution_device};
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
    std::string m_execution_device;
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

// IPlugin::set_core() only keeps a weak_ptr, so callers that need the core to stay alive and
// mockable past this call (e.g. to assert on it later) must use make_test_plugin_with_core().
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

void add_fake_submodel(const std::shared_ptr<ov::npuw::CompiledModel>& compiled, std::string device = "NPU") {
    auto model = make_simple_model("fake_sub");
    auto plugin = make_test_plugin();
    ov::npuw::CompiledModel::CompiledModelDesc desc;
    desc.compiled_model =
        ov::SoPtr<ov::ICompiledModel>{std::make_shared<FakeSubCompiledModel>(model, plugin, std::move(device))};
    compiled->m_compiled_submodels.push_back(std::move(desc));
}

std::string build_llm_blob_with_shared_bank_device(const std::string& bank_device) {
    auto [plugin, core] = make_test_plugin_with_core();
    auto shared_bank = ov::npuw::weights::bank("llm_shared_bank", core, "");
    shared_bank->m_device_banks[bank_device].storage[0].tensor = ov::Tensor(ov::element::u8, ov::Shape{1});

    auto stage_model = make_simple_model("llm_prefill");
    auto stage = std::make_shared<ov::npuw::CompiledModel>(stage_model, plugin, true);
    stage->m_inputs_to_submodels_inputs = {ov::npuw::CompiledModel::NO_LINK};
    stage->m_outputs_to_submodels_outputs = {{0u, 0u}};
    stage->m_dev_list = {"NPU"};
    stage->m_cfg.update({{"NPUW_DEVICES", "NPU"},
                         {"NPUW_FOLD", "NO"},
                         {"NPUW_FOLD_ONLY", ""},
                         {"NPUW_CWAI", "NO"},
                         {"NPUW_ENSURE_COMPATIBILITY", "NO"}});
    stage->set_weights_bank(shared_bank);
    add_fake_submodel(stage, "NPU");

    auto llm = std::make_shared<ov::npuw::LLMCompiledModel>(make_simple_model("llm"), plugin, true);
    llm->m_cfg.update({{"NPUW_LLM_PREFILL_CHUNK_SIZE", "1024"}});
    llm->m_non_llm_props[ov::cache_mode.name()] = ov::CacheMode::OPTIMIZE_SPEED;
    llm->m_prefill_compiled = stage;
    // Import requires at least one generate variant for a non-encoder-embedding model.
    llm->m_kvcache_sizes = {1024u};
    llm->m_generate_compiled_variants = {stage};
    llm->m_kvcache_compiled = stage;

    std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
    llm->export_model(stream);
    return stream.str();
}

void expect_llm_shared_bank_import(const std::string& blob,
                                   const std::optional<std::string>& allowed_devices,
                                   bool should_throw) {
    auto [plugin, core] = make_test_plugin_with_core();
    ON_CALL(*core, get_default_context(testing::_))
        .WillByDefault([](const std::string&) -> ov::SoPtr<ov::IRemoteContext> {
            OPENVINO_THROW("Shared-bank remote allocation was reached");
        });

    std::stringstream stream(blob, std::ios::in | std::ios::out | std::ios::binary);
    ov::AnyMap properties;
    if (allowed_devices) {
        properties["NPUW_DEVICES"] = *allowed_devices;
    }
    if (should_throw) {
        EXPECT_CALL(*core, get_default_context(testing::_)).Times(0);
        try {
            ov::npuw::LLMCompiledModel::import_model(stream, plugin, properties);
            FAIL() << "Expected shared-bank device to be rejected by NPUW_DEVICES";
        } catch (const ov::Exception& ex) {
            EXPECT_NE(std::string(ex.what()).find("NPUW_DEVICES"), std::string::npos) << ex.what();
        }
    } else {
        EXPECT_NO_THROW(ov::npuw::LLMCompiledModel::import_model(stream, plugin, properties));
    }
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

// Builds a genuine ORC blob (via the real export path, not hand-written bytes) with a single
// submodel assigned to `device`. Reused by every test below so that none of them call
// validate_import_devices_against_allowlist() or make_submodel_import_config() directly - they all
// exercise the real deserialize_orc_container() / CompiledModelDesc::serialize() call sites.
// `embedded_devices` and `weights_bank_alloc`, when set, configure the blob's own untrusted
// NPUW config and must never be able to widen the caller-supplied device policy.
std::string build_single_submodel_orc_blob(const std::string& device,
                                           bool encrypted = false,
                                           const std::optional<std::string>& embedded_devices = std::nullopt,
                                           const std::optional<std::string>& weights_bank_alloc = std::nullopt,
                                           const std::optional<std::string>& weights_bank_device = std::nullopt) {
    auto compiled = make_compiled_model_with_input_link(ov::npuw::CompiledModel::NO_LINK);
    compiled->m_dev_list = {device};
    compiled->m_cfg.update({{"NPUW_DEVICES", embedded_devices.value_or(device)}});
    if (weights_bank_alloc) {
        compiled->m_cfg.update({{"NPUW_WEIGHTS_BANK_ALLOC", *weights_bank_alloc}});
    }
    if (weights_bank_device) {
        compiled->m_weights_bank = ov::npuw::weights::bank("", nullptr, "");
        compiled->m_weights_bank->m_device_banks[*weights_bank_device].storage[0].tensor =
            ov::Tensor(ov::element::u8, ov::Shape{1});
    }

    auto sub_model = make_simple_model("fake_sub");
    auto sub_plugin = make_test_plugin();
    ov::npuw::CompiledModel::CompiledModelDesc desc;
    desc.compiled_model =
        ov::SoPtr<ov::ICompiledModel>{std::make_shared<FakeSubCompiledModel>(sub_model, sub_plugin, device)};
    compiled->m_compiled_submodels.push_back(std::move(desc));

    if (encrypted) {
        compiled->m_non_npuw_props[ov::cache_encryption_callbacks.name()] =
            ov::EncryptionCallbacks{ov::util::codec_xor, ov::util::codec_xor};
    }

    std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
    compiled->export_model(stream);
    return stream.str();
}

// Imports `blob` through the public CompiledModel::import_model() entry point and asserts:
// (1) it is rejected by the device policy (not by an unrelated metadata error), and (2) the
// nested-import choke point (the plugin Core's import_model) is never reached - this fails
// both if the check is deleted and if it is moved too late.
void expect_rejected_before_nested_import(const std::string& blob, const ov::AnyMap& properties) {
    auto [plugin, core] = make_test_plugin_with_core();
    ASSERT_NE(core, nullptr);
    EXPECT_CALL(*core,
               import_model(testing::A<std::istream&>(), testing::A<const std::string&>(), testing::_))
        .Times(0);

    std::stringstream stream(blob, std::ios::in | std::ios::out | std::ios::binary);

    try {
        ov::npuw::CompiledModel::import_model(stream, plugin, properties);
        FAIL() << "Expected ov::Exception for a blob device outside the caller allowlist";
    } catch (const ov::Exception& ex) {
        EXPECT_NE(std::string(ex.what()).find("NPUW_DEVICES"), std::string::npos) << ex.what();
    }
}

void expect_rejected_before_nested_import(const std::string& blob, const std::string& allowed_devices) {
    expect_rejected_before_nested_import(blob, ov::AnyMap{{"NPU_USE_NPUW", "YES"}, {"NPUW_DEVICES", allowed_devices}});
}

// Imports a genuine ORC `blob` with `properties` and returns how many times the choke-point
// Core::import_model() was actually invoked - 0 means the allowlist check rejected the blob
// before any nested submodel was touched, >=1 means it was let through.
int import_and_count_nested_calls_for_blob(const std::string& blob, const ov::AnyMap& properties) {
    auto [plugin, core] = make_test_plugin_with_core();

    int call_count = 0;
    ON_CALL(*core, import_model(testing::A<std::istream&>(), testing::A<const std::string&>(), testing::_))
        .WillByDefault(testing::Invoke(
            [&](std::istream&, const std::string&, const ov::AnyMap&) -> ov::SoPtr<ov::ICompiledModel> {
                ++call_count;
                return {};
            }));

    std::stringstream stream(blob, std::ios::in | std::ios::out | std::ios::binary);
    try {
        ov::npuw::CompiledModel::import_model(stream, plugin, properties);
    } catch (const ov::Exception&) {
        // Some scenarios legitimately reject before reaching the nested import; the caller
        // only cares whether that nested import was attempted, not whether the whole
        // deserialization eventually succeeds.
    }
    return call_count;
}

// Imports a single-submodel blob assigned to `device` with `properties` and returns how many
// times the choke-point Core::import_model was actually invoked - 0 means the allowlist check
// rejected the blob before any nested submodel was touched, >=1 means it was let through.
int import_and_count_nested_calls(const std::string& device, const ov::AnyMap& properties) {
    return import_and_count_nested_calls_for_blob(build_single_submodel_orc_blob(device), properties);
}

TEST(CompiledModelOrcImportValidationTest, RejectsDisallowedDeviceBeforeNestedImportPlainContainer) {
    expect_rejected_before_nested_import(build_single_submodel_orc_blob("GPU"), "NPU");
}

TEST(CompiledModelOrcImportValidationTest, RejectsDisallowedDeviceBeforeNestedImportEncryptedContainer) {
    expect_rejected_before_nested_import(build_single_submodel_orc_blob("GPU", /*encrypted=*/true), "NPU");
}

// The blob's serialized NPUW_DEVICES cannot authorize its own m_dev_list.
TEST(CompiledModelOrcImportValidationTest, RejectsDisallowedDeviceEvenWhenBlobEmbedsConflictingDeviceList) {
    const auto blob = build_single_submodel_orc_blob("GPU", /*encrypted=*/false, /*embedded_devices=*/"GPU");

    expect_rejected_before_nested_import(blob, ov::AnyMap{{"NPUW_DEVICES", "NPU"}});
}

TEST(CompiledModelOrcImportValidationTest, RejectsWeightsBankAllocationOutsideCallerDeviceList) {
    const auto blob = build_single_submodel_orc_blob("NPU",
                                                     /*encrypted=*/false,
                                                     /*embedded_devices=*/"NPU",
                                                     /*weights_bank_alloc=*/"GPU");

    expect_rejected_before_nested_import(blob, ov::AnyMap{{"NPUW_DEVICES", "NPU"}});
}

// NPUW_DEVICES and NPUW_WEIGHTS_BANK_ALLOC are independent compile options (e.g. the default LLM config
// compiles for NPU and allocates weights on CPU), so importing with the very same options must work.
TEST(CompiledModelOrcImportValidationTest, AcceptsWeightsBankAllocationNamedByCallerAllocationOption) {
    const auto blob = build_single_submodel_orc_blob("NPU",
                                                     /*encrypted=*/false,
                                                     /*embedded_devices=*/"NPU",
                                                     /*weights_bank_alloc=*/"CPU");
    const ov::AnyMap properties{{"NPUW_DEVICES", "NPU"}, {"NPUW_WEIGHTS_BANK_ALLOC", "CPU"}};

    EXPECT_EQ(import_and_count_nested_calls_for_blob(blob, properties), 1);
}

TEST(CompiledModelOrcImportValidationTest, RejectsWeightsBankAllocationWhenCallerDidNotNameIt) {
    const auto blob = build_single_submodel_orc_blob("NPU",
                                                     /*encrypted=*/false,
                                                     /*embedded_devices=*/"NPU",
                                                     /*weights_bank_alloc=*/"CPU");

    expect_rejected_before_nested_import(blob, ov::AnyMap{{"NPUW_DEVICES", "NPU"}});
}

TEST(CompiledModelOrcImportValidationTest, RejectsWeightsBankAllocationDifferentFromCallerAllocationOption) {
    const auto blob = build_single_submodel_orc_blob("NPU",
                                                     /*encrypted=*/false,
                                                     /*embedded_devices=*/"NPU",
                                                     /*weights_bank_alloc=*/"GPU");

    expect_rejected_before_nested_import(blob, ov::AnyMap{{"NPUW_DEVICES", "NPU"}, {"NPUW_WEIGHTS_BANK_ALLOC", "CPU"}});
}

// The caller's allocation target authorizes allocation only, never a compute device in the blob.
TEST(CompiledModelOrcImportValidationTest, CallerAllocationOptionDoesNotAuthorizeBlobComputeDevice) {
    const auto blob = build_single_submodel_orc_blob("CPU");

    expect_rejected_before_nested_import(blob, ov::AnyMap{{"NPUW_DEVICES", "NPU"}, {"NPUW_WEIGHTS_BANK_ALLOC", "CPU"}});
}

// An ORC blob's own m_dev_list is untrusted (it comes from the deserialized blob metadata,
// not from the caller), and directly picks which backend Core::import_model() invokes for
// each nested submodel. If the trusted caller supplies NPUW_DEVICES, any blob
// device outside that allowlist must be rejected before any nested submodel/device is touched.
TEST(CompiledModelOrcImportValidationTest, AcceptsDevListDeviceInsideCallerAllowlist) {
    const ov::AnyMap properties{{"NPUW_DEVICES", "NPU,CPU"}};
    EXPECT_EQ(import_and_count_nested_calls("NPU", properties), 1);
}

TEST(CompiledModelOrcImportValidationTest, AcceptsAnyDevListWhenCallerOmitsDeviceList) {
    EXPECT_EQ(import_and_count_nested_calls("GPU", ov::AnyMap{}), 1);
}

TEST(CompiledModelOrcImportValidationTest, AcceptsWeightsBankAllocationInsideCallerDeviceList) {
    const auto blob = build_single_submodel_orc_blob("NPU",
                                                     /*encrypted=*/false,
                                                     /*embedded_devices=*/"NPU,CPU",
                                                     /*weights_bank_alloc=*/"CPU");
    const ov::AnyMap properties{{"NPUW_DEVICES", "NPU,CPU"}};

    EXPECT_EQ(import_and_count_nested_calls_for_blob(blob, properties), 1);
}

TEST(CompiledModelOrcImportValidationTest, RejectsDisallowedDeviceInLlmSharedWeightsBank) {
    expect_llm_shared_bank_import(build_llm_blob_with_shared_bank_device("GPU"), "NPU", true);
}

TEST(CompiledModelOrcImportValidationTest, AcceptsAllowedDeviceInLlmSharedWeightsBank) {
    expect_llm_shared_bank_import(build_llm_blob_with_shared_bank_device("CPU"), "NPU,CPU", false);
}

TEST(CompiledModelOrcImportValidationTest, AcceptsLlmSharedBankDeviceWhenCallerOmitsDeviceList) {
    expect_llm_shared_bank_import(build_llm_blob_with_shared_bank_device("CPU"), std::nullopt, false);
}

// An allowlist entry naming a specific device ID authorizes only that exact ID, not other
// IDs of the same device.
TEST(CompiledModelOrcImportValidationTest, AcceptsExactDeviceIdInAllowlist) {
    const ov::AnyMap properties{{"NPUW_DEVICES", "GPU.0"}};
    EXPECT_EQ(import_and_count_nested_calls("GPU.0", properties), 1);
}

TEST(CompiledModelOrcImportValidationTest, AcceptsExplicitEmptyWeightsBankAllocation) {
    const auto blob = build_single_submodel_orc_blob("NPU", false, "NPU", "");
    const ov::AnyMap properties{{"NPUW_DEVICES", "NPU"}};

    EXPECT_EQ(import_and_count_nested_calls_for_blob(blob, properties), 1);
}

TEST(CompiledModelOrcImportValidationTest, RejectsOtherDeviceIdWhenAllowlistNamesExactId) {
    expect_rejected_before_nested_import(build_single_submodel_orc_blob("GPU.1"),
                                         ov::AnyMap{{"NPUW_DEVICES", "GPU.0"}});
}

// An ID-less allowlist entry ("GPU") is a wildcard authorizing every ID of that device.
TEST(CompiledModelOrcImportValidationTest, AcceptsDeviceIdWhenAllowlistNamesWildcardDevice) {
    const ov::AnyMap properties{{"NPUW_DEVICES", "GPU"}};
    EXPECT_EQ(import_and_count_nested_calls("GPU.0", properties), 1);
}

// Captures the `import_config` AnyMap that reaches the real choke point (Core::import_model)
// for a genuine single-submodel blob assigned to `device`, instead of calling
// make_submodel_import_config() directly. `outer_devices`, when set, authorizes `device` at
// the outer deserialize_orc_container() gate so execution reaches the per-submodel import path
// being observed here.
ov::AnyMap capture_submodel_import_config(const std::string& device,
                                          const std::optional<std::string>& outer_devices,
                                          const std::optional<std::string>& outer_weights_bank_alloc = std::nullopt) {
    const auto blob = build_single_submodel_orc_blob(device);
    auto [plugin, core] = make_test_plugin_with_core();

    ov::AnyMap captured_config;
    ON_CALL(*core, import_model(testing::A<std::istream&>(), testing::A<const std::string&>(), testing::_))
        .WillByDefault(testing::Invoke(
            [&](std::istream&, const std::string&, const ov::AnyMap& config) -> ov::SoPtr<ov::ICompiledModel> {
                captured_config = config;
                return {};
            }));

    ov::AnyMap properties;
    if (outer_devices) {
        properties["NPUW_DEVICES"] = *outer_devices;
    }
    if (outer_weights_bank_alloc) {
        properties["NPUW_WEIGHTS_BANK_ALLOC"] = *outer_weights_bank_alloc;
    }

    std::stringstream stream(blob, std::ios::in | std::ios::out | std::ios::binary);
    EXPECT_NO_THROW(ov::npuw::CompiledModel::import_model(stream, plugin, properties));

    return captured_config;
}

// CWE-862 follow-up: a submodel's own blob can be a nested NPUW ORC container (e.g.
// attention/MoE submodels), which recurses back into deserialize_orc_container() using this
// very config as its `properties`. The caller's device list must be forwarded so that recursive
// import stays governed by the same policy - but only for NPU-targeted submodels, since the
// property is NPU/NPUW-specific and must not reach unrelated plugins.
TEST(CompiledModelOrcImportValidationTest, ForwardsAllowlistToNestedNpuSubmodelImport) {
    const auto config = capture_submodel_import_config("NPU", "NPU");

    const auto it = config.find("NPUW_DEVICES");
    ASSERT_NE(it, config.end());
    EXPECT_EQ(it->second.as<std::string>(), "NPU");
}

TEST(CompiledModelOrcImportValidationTest, DoesNotForwardAllowlistToNonNpuSubmodelImport) {
    const auto config = capture_submodel_import_config("GPU", "GPU");

    EXPECT_EQ(config.find("NPUW_DEVICES"), config.end());
}

TEST(CompiledModelOrcImportValidationTest, DoesNotForwardAllowlistWhenCallerDidNotSetOne) {
    const auto config = capture_submodel_import_config("NPU", std::nullopt);

    EXPECT_EQ(config.find("NPUW_DEVICES"), config.end());
    EXPECT_EQ(config.find("NPUW_WEIGHTS_BANK_ALLOC"), config.end());
}

// A nested NPUW blob must see the same allocation policy as the outer one, or it would reject the
// allocation target the caller already authorized.
TEST(CompiledModelOrcImportValidationTest, ForwardsWeightsBankAllocToNestedNpuSubmodelImport) {
    const auto config = capture_submodel_import_config("NPU", "NPU", "CPU");

    const auto it = config.find("NPUW_WEIGHTS_BANK_ALLOC");
    ASSERT_NE(it, config.end());
    EXPECT_EQ(it->second.as<std::string>(), "CPU");
}

TEST(CompiledModelOrcImportValidationTest, DoesNotForwardWeightsBankAllocToNonNpuSubmodelImport) {
    const auto config = capture_submodel_import_config("GPU", "GPU", "CPU");

    EXPECT_EQ(config.find("NPUW_WEIGHTS_BANK_ALLOC"), config.end());
}

void expect_weights_bank_context_calls(const std::string& device,
                                       const ov::AnyMap& properties,
                                       int expected_calls,
                                       bool encrypted = false) {
    const auto blob = build_single_submodel_orc_blob("NPU", encrypted, device, std::nullopt, device);
    auto [plugin, core] = make_test_plugin_with_core();
    EXPECT_CALL(*core, get_default_context(device))
        .Times(expected_calls)
        .WillRepeatedly(testing::Invoke([](const std::string&) -> ov::SoPtr<ov::IRemoteContext> {
            OPENVINO_THROW("Test weights bank remote context reached");
        }));

    auto import_properties = properties;
    if (encrypted) {
        import_properties[ov::cache_encryption_callbacks.name()] =
            ov::EncryptionCallbacks{ov::util::codec_xor, ov::util::codec_xor};
    }
    std::stringstream stream(blob, std::ios::in | std::ios::out | std::ios::binary);
    try {
        ov::npuw::CompiledModel::import_model(stream, plugin, import_properties);
        FAIL() << "Expected weights bank import to throw";
    } catch (const ov::Exception& ex) {
        const std::string expected_message =
            expected_calls == 0 ? "NPUW_DEVICES" : "Test weights bank remote context reached";
        EXPECT_NE(std::string(ex.what()).find(expected_message), std::string::npos) << ex.what();
    }
}

TEST(CompiledModelOrcImportValidationTest, RejectsWeightsBankDeviceBeforeRemoteContextPlainContainer) {
    expect_weights_bank_context_calls("GPU", {{"NPUW_DEVICES", "NPU"}}, 0);
}

TEST(CompiledModelOrcImportValidationTest, RejectsWeightsBankDeviceBeforeRemoteContextEncryptedContainer) {
    expect_weights_bank_context_calls("GPU", {{"NPUW_DEVICES", "NPU"}}, 0, true);
}

TEST(CompiledModelOrcImportValidationTest, RejectsWeightsBankOtherDeviceIdWhenCallerNamesExactId) {
    expect_weights_bank_context_calls("GPU.1", {{"NPUW_DEVICES", "NPU,GPU.0"}}, 0);
}

TEST(CompiledModelOrcImportValidationTest, AcceptsWeightsBankExactDeviceId) {
    expect_weights_bank_context_calls("GPU.0", {{"NPUW_DEVICES", "NPU,GPU.0"}}, 1);
}

TEST(CompiledModelOrcImportValidationTest, AcceptsWeightsBankDeviceIdWhenCallerNamesWildcardDevice) {
    expect_weights_bank_context_calls("GPU.1", {{"NPUW_DEVICES", "NPU,GPU"}}, 1);
}

TEST(CompiledModelOrcImportValidationTest, AcceptsWeightsBankDeviceWhenCallerOmitsDeviceList) {
    expect_weights_bank_context_calls("GPU", {}, 1);
}

TEST(CompiledModelOrcImportValidationTest, AcceptsWeightsBankCpuDeviceInsideCallerDeviceList) {
    const auto blob = build_single_submodel_orc_blob("NPU", false, "CPU", std::nullopt, "CPU");
    auto [plugin, core] = make_test_plugin_with_core();
    EXPECT_CALL(*core, get_default_context(testing::_)).Times(0);

    std::stringstream stream(blob, std::ios::in | std::ios::out | std::ios::binary);
    EXPECT_NO_THROW(ov::npuw::CompiledModel::import_model(stream, plugin, {{"NPUW_DEVICES", "NPU,CPU"}}));
}

// The weights bank is keyed by the allocation target, which is independent of NPUW_DEVICES.
TEST(CompiledModelOrcImportValidationTest, AcceptsWeightsBankDeviceNamedByCallerAllocationOption) {
    const auto blob = build_single_submodel_orc_blob("NPU", false, "NPU", "CPU", "CPU");
    auto [plugin, core] = make_test_plugin_with_core();
    EXPECT_CALL(*core, get_default_context(testing::_)).Times(0);

    std::stringstream stream(blob, std::ios::in | std::ios::out | std::ios::binary);
    EXPECT_NO_THROW(
        ov::npuw::CompiledModel::import_model(stream,
                                              plugin,
                                              {{"NPUW_DEVICES", "NPU"}, {"NPUW_WEIGHTS_BANK_ALLOC", "CPU"}}));
}

TEST(CompiledModelOrcImportValidationTest, RejectsWeightsBankDeviceWhenCallerDidNotNameAllocation) {
    expect_weights_bank_context_calls("CPU", {{"NPUW_DEVICES", "NPU"}}, 0);
}

class RetainedWeightlessBankImportTest : public testing::TestWithParam<bool> {
protected:
    void check_import(const std::string& allocation_device,
                      const std::optional<std::string>& stored_device,
                      const std::optional<std::string>& allowed_devices,
                      bool should_throw) {
        auto [plugin, core] = make_test_plugin_with_core();
        EXPECT_CALL(*core, get_default_context(testing::_)).Times(0);
        auto retained_bank = ov::npuw::weights::bank("retained_weightless_import_bank", core, allocation_device);
        if (stored_device) {
            retained_bank->m_device_banks[*stored_device].storage[0].tensor = ov::Tensor(ov::element::u8, ov::Shape{1});
        }

        auto constant = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1}, {1.0f});
        constant->get_rt_info()[ov::WeightlessCacheAttribute::get_type_info_static()] =
            ov::WeightlessCacheAttribute(constant->get_byte_size(), 0, constant->get_element_type());
        auto weights_model = std::make_shared<ov::Model>(ov::OutputVector{constant}, ov::ParameterVector{});
        auto stage = make_compiled_model_with_input_link(ov::npuw::CompiledModel::NO_LINK);
        stage->m_dev_list = {"NPU"};
        stage->m_cfg.update({{"NPUW_DEVICES", "NPU"},
                             {"NPUW_FOLD", "YES"},
                             {"NPUW_WEIGHTS_BANK_ALLOC", ""},
                             {"NPUW_ENSURE_COMPATIBILITY", "NO"}});
        stage->m_const_to_offset.emplace(constant->get_data_ptr(), 0);
        stage->set_weights_bank(retained_bank);
        add_fake_submodel(stage, "NPU");

        std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
        if (GetParam()) {
            auto llm = std::make_shared<ov::npuw::LLMCompiledModel>(make_simple_model("llm"), plugin, true);
            llm->m_cfg.update({{"NPUW_LLM_PREFILL_CHUNK_SIZE", "1024"}});
            llm->m_prefill_compiled = stage;
            // Import requires at least one generate variant for a non-encoder-embedding model.
            llm->m_kvcache_sizes = {1024u};
            llm->m_generate_compiled_variants = {stage};
            llm->m_kvcache_compiled = stage;
            llm->export_model(stream);
        } else {
            stage->export_model(stream);
        }
        stream.seekg(0);

        ov::AnyMap properties{{ov::hint::model.name(), std::shared_ptr<const ov::Model>(weights_model)}};
        if (allowed_devices) {
            properties["NPUW_DEVICES"] = *allowed_devices;
        }
        auto import = [&, plugin = plugin]() {
            if (GetParam()) {
                auto imported = ov::npuw::LLMCompiledModel::import_model(stream, plugin, properties);
                EXPECT_EQ(imported->m_prefill_compiled->get_weights_bank(), retained_bank);
                std::dynamic_pointer_cast<ov::npuw::CompiledModel>(imported->m_prefill_compiled)->m_eval_future.get();
            } else {
                auto imported = ov::npuw::CompiledModel::import_model(stream, plugin, properties);
                EXPECT_EQ(imported->get_weights_bank(), retained_bank);
                imported->m_eval_future.get();
            }
        };
        if (should_throw) {
            try {
                import();
                FAIL() << "Expected retained-bank device to be rejected";
            } catch (const ov::Exception& ex) {
                EXPECT_NE(std::string(ex.what()).find("NPUW_DEVICES"), std::string::npos) << ex.what();
            }
        } else {
            EXPECT_NO_THROW(import());
        }
    }
};

TEST_P(RetainedWeightlessBankImportTest, RejectsDisallowedAllocationOverride) {
    check_import("GPU", std::nullopt, "NPU", true);
}

TEST_P(RetainedWeightlessBankImportTest, RejectsDisallowedStoredDevice) {
    check_import("", "GPU", "NPU", true);
}

TEST_P(RetainedWeightlessBankImportTest, AcceptsAllowedAllocationOverride) {
    check_import("CPU", "CPU", "NPU,CPU", false);
}

TEST_P(RetainedWeightlessBankImportTest, AcceptsEmptyAllocationOverride) {
    check_import("", std::nullopt, "NPU", false);
}

TEST_P(RetainedWeightlessBankImportTest, AcceptsOverrideWhenCallerOmitsDeviceList) {
    check_import("GPU", std::nullopt, std::nullopt, false);
}

TEST_P(RetainedWeightlessBankImportTest, RejectsOtherDeviceIdInAllocationOverride) {
    check_import("GPU.1", std::nullopt, "NPU,GPU.0", true);
}

TEST_P(RetainedWeightlessBankImportTest, AcceptsExactDeviceIdInAllocationOverride) {
    check_import("GPU.0", std::nullopt, "NPU,GPU.0", false);
}

INSTANTIATE_TEST_SUITE_P(StandaloneAndLlm,
                         RetainedWeightlessBankImportTest,
                         testing::Bool(),
                         [](const testing::TestParamInfo<bool>& info) {
                             return info.param ? "Llm" : "Standalone";
                         });

// A weightless blob with one lazy closure tensor owned by a submodel on `blob_device`, plus the properties
// (weights source and caller device list) needed to import it.
struct WeightlessLazyClosureImport {
    std::string blob;
    ov::AnyMap properties;
};

WeightlessLazyClosureImport make_weightless_lazy_closure_import(const std::string& blob_device,
                                                                const std::string& allowed_devices) {
    auto constant = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1}, {1.0f});
    constant->get_rt_info()[ov::WeightlessCacheAttribute::get_type_info_static()] =
        ov::WeightlessCacheAttribute(constant->get_byte_size(), 0, constant->get_element_type());
    auto weights_model = std::make_shared<ov::Model>(ov::OutputVector{constant}, ov::ParameterVector{});

    auto compiled = make_compiled_model_with_input_link(ov::npuw::CompiledModel::NO_LINK);
    compiled->m_dev_list = {blob_device};
    compiled->m_cfg.update({{"NPUW_DEVICES", blob_device},
                            {"NPUW_FOLD", "YES"},
                            {"NPUW_WEIGHTS_BANK_ALLOC", ""},
                            {"NPUW_ENSURE_COMPATIBILITY", "NO"}});
    compiled->m_const_to_offset.emplace(constant->get_data_ptr(), 0);
    add_fake_submodel(compiled, blob_device);

    auto& desc = compiled->m_compiled_submodels.back();
    desc.replaced_by = 0u;  // a function body replaces itself, as is_read_by_host() requires
    auto& closure = desc.closure.get();
    closure.closure.resize(1);
    closure.closure_uid.assign(1, 0);
    closure.is_remote.assign(1, false);
    desc.lazy_closure = {ov::npuw::weights::LazyTensor(constant)};

    std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
    compiled->export_model(stream);
    return {
        stream.str(),
        {{ov::hint::model.name(), std::shared_ptr<const ov::Model>(weights_model)}, {"NPUW_DEVICES", allowed_devices}}};
}

// The nested import returns a child that reports `child_device` as its execution device, which is what
// the lazy weights are registered and allocated for.
void make_nested_import_report_device(const std::shared_ptr<TestPlugin>& plugin,
                                      const std::shared_ptr<TestCore>& core,
                                      const std::string& child_device) {
    ON_CALL(*core, import_model(testing::A<std::istream&>(), testing::A<const std::string&>(), testing::_))
        .WillByDefault([plugin, child_device](std::istream&, const std::string&, const ov::AnyMap&) {
            return ov::SoPtr<ov::ICompiledModel>{
                std::make_shared<FakeSubCompiledModel>(make_simple_model("child"), plugin, child_device)};
        });
}

void expect_weightless_lazy_closure_rejected_before_allocation(const std::string& blob_device,
                                                               const std::string& child_device,
                                                               const std::string& allowed_devices) {
    const auto source = make_weightless_lazy_closure_import(blob_device, allowed_devices);
    auto [plugin, core] = make_test_plugin_with_core();
    make_nested_import_report_device(plugin, core, child_device);
    EXPECT_CALL(*core, get_default_context(testing::_)).Times(0);
    EXPECT_CALL(*core, create_context(testing::_, testing::_)).Times(0);

    std::stringstream stream(source.blob, std::ios::in | std::ios::out | std::ios::binary);
    OV_EXPECT_THROW_HAS_SUBSTRING(ov::npuw::CompiledModel::import_model(stream, plugin, source.properties),
                                  ov::Exception,
                                  "NPUW_DEVICES");
}

// The weights allocation reaching the remote context of `child_device` fails the (otherwise asynchronous)
// finalization, which the import then waits for - that is how these tests observe the allocation target.
void expect_weightless_lazy_closure_allocates_on(const std::string& blob_device,
                                                 const std::string& child_device,
                                                 const std::string& allowed_devices) {
    auto source = make_weightless_lazy_closure_import(blob_device, allowed_devices);
    if (allowed_devices.empty()) {
        source.properties.erase("NPUW_DEVICES");
    }
    auto [plugin, core] = make_test_plugin_with_core();
    make_nested_import_report_device(plugin, core, child_device);
    const auto reach_remote_context = [] {
        OPENVINO_THROW("Test weights bank remote context reached");
    };
    // NPU weights are allocated with tensor-type parameters, which requires a dedicated context.
    if (child_device.rfind("NPU", 0) == 0) {
        EXPECT_CALL(*core, create_context(child_device, testing::_))
            .Times(testing::AtLeast(1))
            .WillRepeatedly(testing::InvokeWithoutArgs([&]() -> ov::SoPtr<ov::IRemoteContext> {
                reach_remote_context();
                return {};
            }));
    } else {
        EXPECT_CALL(*core, get_default_context(child_device))
            .Times(testing::AtLeast(1))
            .WillRepeatedly(testing::InvokeWithoutArgs([&]() -> ov::SoPtr<ov::IRemoteContext> {
                reach_remote_context();
                return {};
            }));
    }

    std::stringstream stream(source.blob, std::ios::in | std::ios::out | std::ios::binary);
    OV_EXPECT_THROW_HAS_SUBSTRING(ov::npuw::CompiledModel::import_model(stream, plugin, source.properties),
                                  ov::Exception,
                                  "Test weights bank remote context reached");
}

// The child's execution device is not taken from the serialized m_dev_list, so it needs its own authorization.
TEST(CompiledModelOrcImportValidationTest, RejectsWeightlessLazyClosureOnChildDeviceOutsideCallerDeviceList) {
    expect_weightless_lazy_closure_rejected_before_allocation("NPU", "GPU.0", "NPU");
}

// The NPU plugin reports "NPU.0" whatever device ID it was asked for, so for an exact ID the serialized and
// the effective identities differ and the effective one must match the caller's policy too.
TEST(CompiledModelOrcImportValidationTest, RejectsWeightlessLazyClosureWhenChildIdDiffersFromCallerExactId) {
    expect_weightless_lazy_closure_rejected_before_allocation("NPU.1", "NPU.0", "NPU.1");
}

TEST(CompiledModelOrcImportValidationTest, AcceptsWeightlessLazyClosureOnChildDeviceIdOfCallerWildcardDevice) {
    expect_weightless_lazy_closure_allocates_on("NPU.1", "NPU.0", "NPU");
}

TEST(CompiledModelOrcImportValidationTest, AcceptsWeightlessLazyClosureOnChildDeviceWhenCallerOmitsDeviceList) {
    expect_weightless_lazy_closure_allocates_on("NPU", "GPU.0", "");
}

}  // namespace
