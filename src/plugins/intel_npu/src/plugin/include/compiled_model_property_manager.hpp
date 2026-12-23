// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "intel_npu/common/igraph.hpp"
#include "intel_npu/common/npu.hpp"
#include "intel_npu/config/config.hpp"
#include "intel_npu/utils/logger/logger.hpp"
#include "openvino/runtime/properties.hpp"
#include "property_registration.hpp"

namespace intel_npu {

class CompiledModelPropertyManager final : private PropertyRegistrationBase {
public:
    CompiledModelPropertyManager(const Config& config,
                                 const ov::AnyMap& properties,
                                 const std::shared_ptr<IDevice>& device,
                                 const std::shared_ptr<IGraph>& graph,
                                 const std::vector<std::shared_ptr<IGraph>>& additionalGraphs,
                                 const std::optional<int64_t>& batchSize,
                                 Logger& logger);

    void setProperty(const ov::AnyMap& properties);
    ov::Any getProperty(const std::string& name) const;

    Config getConfig() const;

    /**
     * @brief Returns the configuration to be used for exporting the compiled model.
     * @details Throws if NPU_EXPORT_RAW_BLOB is enabled but the compiled model cannot be exported as a raw blob. The
     * property may have been provided at compilation time, which does not go through its setter.
     */
    Config getConfigForExport() const;

private:
    void registerProperties();

    /**
     * @brief Throws if the compiled model cannot be exported as a raw blob, i.e. without the plugin metadata.
     * @details A raw blob contains only the ELF main schedule. Anything that would have to be stored as metadata in
     * order to import the model correctly cannot be represented. Does not lock: the callers already hold the lock.
     */
    void checkRawBlobExportSupported() const;

    Config _config;

    const std::shared_ptr<IDevice> _device;
    std::shared_ptr<IGraph> _graph;
    // Graphs compiled for other device variants, exported along with _graph. Only part of RUNTIME_REQUIREMENTS.
    std::vector<std::shared_ptr<IGraph>> _additionalGraphs;
    std::optional<int64_t> _batchSize;
    Logger& _logger;

    mutable std::mutex _mutex;
};

}  // namespace intel_npu
