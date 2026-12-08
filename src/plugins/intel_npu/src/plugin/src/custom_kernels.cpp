// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "custom_kernels.hpp"

#include <fstream>
#include <iterator>
#include <sstream>
#include <unordered_set>

#include "intel_npu/ops/npu_custom_op.hpp"
#include "intel_npu/utils/logger/logger.hpp"
#include "openvino/core/attribute_visitor.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "pugixml.hpp"

namespace intel_npu {

namespace {

using ov::intel_npu::op::NPUCustomOp;

// Collects the scalar attributes of a user op, in visit order. OpenVINO attribute adapters widen every integer type to
// int64_t and float to double, so a visitor observes only bool, int64 and double; this is also what the compiler
// frontend sees for user ops (CustomOperatorAttrVisitor). The compiler packs integers as int64 and floats as float32
// into the kernel params.
class KernelParamCollector : public ov::AttributeVisitor {
public:
    explicit KernelParamCollector(const ov::Node& node) : _node(node) {}

    void on_adapter(const std::string& name, ov::ValueAccessor<void>&) override {
        unsupported(name, "this type");
    }
    void on_adapter(const std::string& name, ov::ValueAccessor<std::string>&) override {
        unsupported(name, "string (or enum)");
    }
    void on_adapter(const std::string& name, ov::ValueAccessor<bool>& adapter) override {
        _params.push_back(NPUCustomOp::make_param(name, adapter.get()));
    }
    void on_adapter(const std::string& name, ov::ValueAccessor<int64_t>& adapter) override {
        _params.push_back(NPUCustomOp::make_param(name, NPUCustomOp::ParamType::i64, adapter.get()));
    }
    void on_adapter(const std::string& name, ov::ValueAccessor<double>& adapter) override {
        _params.push_back(NPUCustomOp::make_param(name, adapter.get()));
    }

    std::vector<NPUCustomOp::Param> params() && {
        return std::move(_params);
    }

private:
    [[noreturn]] void unsupported(const std::string& name, const char* type) const {
        OPENVINO_THROW("NPU custom kernel '",
                       _node.get_type_name(),
                       "' (node '",
                       _node.get_friendly_name(),
                       "'): attribute '",
                       name,
                       "' of ",
                       type,
                       " is not supported. Custom kernel parameters must be bool, integer, float or double scalars.");
    }

    const ov::Node& _node;
    std::vector<NPUCustomOp::Param> _params;
};

std::vector<uint8_t> read_kernel_binary(const std::filesystem::path& path, const std::string& kernel) {
    std::ifstream file(path, std::ios::binary);
    OPENVINO_ASSERT(file.is_open(), "NPU custom kernel '", kernel, "': cannot open kernel binary ", path.string());
    std::vector<uint8_t> data{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    OPENVINO_ASSERT(data.size() >= 4 && data[0] == 0x7F && data[1] == 'E' && data[2] == 'L' && data[3] == 'F',
                    "NPU custom kernel '",
                    kernel,
                    "': ",
                    path.string(),
                    " is not an ELF file");
    return data;
}

bool is_graph_boundary(const ov::Node& node) {
    return ov::is_type<ov::op::v0::Parameter>(&node) || ov::is_type<ov::op::v0::Result>(&node) ||
           ov::is_type<ov::op::v0::Constant>(&node);
}

}  // namespace

std::shared_ptr<CustomKernelConfig> CustomKernelConfig::load(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    OPENVINO_ASSERT(file.is_open(), "Cannot open NPU custom kernel config ", path.string());
    std::stringstream content;
    content << file.rdbuf();
    return parse(content.str(), std::filesystem::absolute(path).parent_path());
}

std::shared_ptr<CustomKernelConfig> CustomKernelConfig::parse(const std::string& xml,
                                                              const std::filesystem::path& base_dir) {
    pugi::xml_document doc;
    const auto result = doc.load_string(xml.c_str());
    OPENVINO_ASSERT(result, "Cannot parse NPU custom kernel config: ", result.description());

    const auto root = doc.child("CustomLayerCollection");
    OPENVINO_ASSERT(root, "NPU custom kernel config: missing <CustomLayerCollection> root element");

    auto config = std::make_shared<CustomKernelConfig>();
    for (const auto layer : root.children("CustomLayer")) {
        Entry entry;
        entry.name = layer.attribute("name").as_string();
        OPENVINO_ASSERT(!entry.name.empty(), "NPU custom kernel config: <CustomLayer> without a name");
        OPENVINO_ASSERT(config->m_entries.count(entry.name) == 0,
                        "NPU custom kernel config: duplicate <CustomLayer name=\"",
                        entry.name,
                        "\">");

        for (const auto source : layer.child("Kernel").children("Source")) {
            std::filesystem::path path = source.attribute("path").as_string();
            OPENVINO_ASSERT(!path.empty(), "NPU custom kernel config: <Source> without a path in ", entry.name);
            if (path.is_relative()) {
                path = base_dir / path;
            }
            entry.sources.push_back({source.attribute("platform").as_string(), path});
        }
        OPENVINO_ASSERT(!entry.sources.empty(), "NPU custom kernel config: no <Kernel><Source> for ", entry.name);

        std::ostringstream layer_xml;
        layer.print(layer_xml, "", pugi::format_raw);
        entry.layer_xml = layer_xml.str();

        auto name = entry.name;
        config->m_entries.emplace(std::move(name), std::move(entry));
    }
    return config;
}

const CustomKernelConfig::Entry* CustomKernelConfig::find(const std::string& name) const {
    const auto it = m_entries.find(name);
    return it == m_entries.end() ? nullptr : &it->second;
}

const CustomKernelConfig::Source& CustomKernelConfig::select_source(const Entry& entry,
                                                                    const std::string& platform) const {
    const Source* same_generation = nullptr;
    const Source* generic = nullptr;
    for (const auto& source : entry.sources) {
        if (source.platform == platform) {
            return source;
        }
        if (!source.platform.empty() && !platform.empty() && source.platform.front() == platform.front() &&
            same_generation == nullptr) {
            same_generation = &source;
        }
        if (source.platform.empty() && generic == nullptr) {
            generic = &source;
        }
    }
    if (same_generation != nullptr) {
        return *same_generation;
    }
    OPENVINO_ASSERT(generic != nullptr,
                    "NPU custom kernel '",
                    entry.name,
                    "': no kernel binary for platform '",
                    platform,
                    "'");
    return *generic;
}

ConvertToNPUCustomOp::ConvertToNPUCustomOp(std::shared_ptr<const CustomKernelConfig> config, std::string platform)
    : m_config(std::move(config)),
      m_platform(std::move(platform)) {}

bool ConvertToNPUCustomOp::run_on_model(const std::shared_ptr<ov::Model>& model) {
    OPENVINO_ASSERT(m_config != nullptr, "ConvertToNPUCustomOp: no custom kernel config");
    const Logger logger("ConvertToNPUCustomOp", Logger::global().level());

    // Kernel resources are loaded and stored in the model once per kernel, even if the op occurs many times.
    std::unordered_set<std::string> stored_kernels;

    bool changed = false;
    for (const auto& node : model->get_ordered_ops()) {
        if (is_graph_boundary(*node) || ov::is_type<NPUCustomOp>(node)) {
            continue;
        }
        const auto* entry = m_config->find(node->get_type_name());
        if (entry == nullptr) {
            continue;
        }

        NPUCustomOp::Attributes attributes;
        attributes.kernel_id = node->get_type_name();
        attributes.original_type = std::string(node->get_type_info().version_id) + "::" + node->get_type_name();

        KernelParamCollector collector(*node);
        node->visit_attributes(collector);
        attributes.params = std::move(collector).params();

        for (const auto& output : node->outputs()) {
            OPENVINO_ASSERT(output.get_partial_shape().is_static() && output.get_element_type().is_static(),
                            "NPU custom kernel '",
                            attributes.kernel_id,
                            "' (node '",
                            node->get_friendly_name(),
                            "'): output ",
                            output.get_index(),
                            " must have a static shape and element type, got ",
                            output.get_element_type(),
                            " ",
                            output.get_partial_shape());
            attributes.outputs.push_back({output.get_element_type(), output.get_shape()});
        }

        if (stored_kernels.insert(attributes.kernel_id).second) {
            const auto& source = m_config->select_source(*entry, m_platform);
            logger.debug("Kernel %s: using binary %s for platform '%s'",
                         attributes.kernel_id.c_str(),
                         source.path.string().c_str(),
                         m_platform.c_str());
            NPUCustomOp::set_kernel_resources(
                *model,
                attributes.kernel_id,
                {entry->layer_xml, source.platform, read_kernel_binary(source.path, entry->name)});
        }

        auto custom_op = std::make_shared<NPUCustomOp>(node->input_values(), std::move(attributes));
        custom_op->set_friendly_name(node->get_friendly_name());
        ov::copy_runtime_info(node, custom_op);
        ov::replace_node(node, custom_op);

        logger.debug("Replaced %s node %s with NPUCustomOp",
                     node->get_type_name(),
                     node->get_friendly_name().c_str());
        changed = true;
    }
    return changed;
}

}  // namespace intel_npu
