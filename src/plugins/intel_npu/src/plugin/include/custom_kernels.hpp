// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "openvino/pass/pass.hpp"

namespace intel_npu {

/**
 * @brief Minimal view of an NPU custom kernel config file (<CustomLayerCollection target="NPU">).
 *
 * The plugin only needs the layer names and the kernel binaries. Every <CustomLayer> element is kept as XML text and
 * forwarded to the compiler, which remains the owner of the full config schema.
 */
class CustomKernelConfig {
public:
    struct Source {
        /// Value of the optional "platform" attribute (e.g. "4000"); empty if the source is not platform specific.
        std::string platform;
        std::filesystem::path path;
    };

    struct Entry {
        std::string name;
        std::string layer_xml;
        std::vector<Source> sources;
    };

    /// Relative <Source path> values are resolved against the directory of the config file.
    static std::shared_ptr<CustomKernelConfig> load(const std::filesystem::path& path);
    static std::shared_ptr<CustomKernelConfig> parse(const std::string& xml, const std::filesystem::path& base_dir);

    const Entry* find(const std::string& name) const;

    /**
     * @brief Selects the kernel binary for the target platform: a source whose platform attribute equals the platform,
     * then one of the same NPU generation (same leading digit), then a source without a platform attribute.
     */
    const Source& select_source(const Entry& entry, const std::string& platform) const;

private:
    std::map<std::string, Entry> m_entries;
};

/**
 * @brief Replaces every op whose type name has an entry in the custom kernel config with
 * ov::intel_npu::op::NPUCustomOp, so the model can be deserialized by the compiler without the user's extension.
 */
class ConvertToNPUCustomOp : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("intel_npu::ConvertToNPUCustomOp");

    ConvertToNPUCustomOp(std::shared_ptr<const CustomKernelConfig> config, std::string platform);

    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;

private:
    std::shared_ptr<const CustomKernelConfig> m_config;
    std::string m_platform;
};

}  // namespace intel_npu
