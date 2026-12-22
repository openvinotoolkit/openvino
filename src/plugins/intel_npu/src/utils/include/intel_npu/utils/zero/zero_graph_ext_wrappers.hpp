// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <ze_graph_ext.h>

#include <memory>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

#include "intel_npu/utils/logger/logger.hpp"
#include "intel_npu/utils/network_metadata.hpp"
#include "intel_npu/utils/zero/zero_init.hpp"

namespace intel_npu {

struct GraphDescriptor {
    GraphDescriptor(ze_graph_handle_t handle = nullptr, bool memoryPersistent = false);

    ze_graph_handle_t _handle = nullptr;
    bool _memoryPersistent = false;
};

/**
 * Adapter to use CiD through ZeroAPI
 */
class ZeroGraphExtWrappers {
public:
    explicit ZeroGraphExtWrappers(const std::shared_ptr<ZeroInitStructsHolder>& zeroInitStruct);
    ZeroGraphExtWrappers(const ZeroGraphExtWrappers&) = delete;
    ZeroGraphExtWrappers& operator=(const ZeroGraphExtWrappers&) = delete;
    ~ZeroGraphExtWrappers();

    std::unordered_set<std::string> queryGraph(const uint8_t* buffer,
                                               size_t bufferSize,
                                               const std::string& buildFlags) const;

    GraphDescriptor compileGraph(const uint8_t* buffer,
                                 size_t bufferSize,
                                 const std::optional<uint64_t>& hash,
                                 const std::string& buildFlags,
                                 const bool bypassUmdCache = false,
                                 const bool secureCompile = false) const;

    GraphDescriptor parseGraph(const void* data, size_t size) const;

    NetworkMetadata getNetworkMeta(GraphDescriptor& graphDescriptor) const;

    void destroyGraph(GraphDescriptor& graphDescriptor);

    /**
     * @brief Returns the list of compiler options supported by the driver.
     * @return `std::optional<std::string>` containing the list of supported options if the query is supported,
     *         or `std::nullopt` if the query itself is not supported.
     */
    std::optional<std::string> getCompilerSupportedOptions() const;

    /**
     * @brief Checks whether the specified driver/compiler option is supported by the driver.
     * @param optName The name of the option to check.
     * @param optValue The value of the option to check (optional).
     * @return `true` if the option is supported, `false` if it is not supported,
     *         and `std::nullopt` if the option-support query itself is not supported.
     */
    std::optional<bool> isOptionSupported(const std::string& optName,
                                          const std::optional<std::string>& optValue = std::nullopt) const;

    /**
     * @brief Tells us whether or not the driver is able to receive and take into account a hash of the model instead of
     * computing its own within the UMD.
     */
    bool isPluginModelHashSupported() const;

    void getGraphBinary(const GraphDescriptor& graphDescriptor,
                        std::vector<uint8_t>& blob,
                        const uint8_t*& blobPtr,
                        size_t& blobSize) const;

    void setGraphArgumentValue(const GraphDescriptor& graphDescriptor, uint32_t id, const void* data) const;

    void setGraphArgumentValueWithStrides(const GraphDescriptor& graphDescriptor,
                                          uint32_t id,
                                          const void* data,
                                          const std::vector<size_t>& strides) const;

    void initializeGraph(const GraphDescriptor& graphDescriptor) const;

    bool isBlobDataImported(const GraphDescriptor& graphDescriptor) const;

    /**
     * @brief Tells whether the graph is known to require the initialize stage.
     * @return `true` only when the driver states the requirement. Anything that leaves it
     *         unestablished - no graph handle, a driver too old to express it, or a failed
     *         query - reports `false`.
     */
    bool isInitStageRequired(const GraphDescriptor& graphDescriptor) const;

    /**
     * @brief Tells whether the graph was compiled with layer profiling enabled.
     * @return `std::nullopt` if the driver is too old to answer.
     */
    std::optional<bool> isProfilingEnabled(const GraphDescriptor& graphDescriptor) const;

    void evict_memory(const GraphDescriptor& graphDescriptor) const;

    /**
     * @brief Fetches the compatibility descriptor of a compiled graph.
     * @return The descriptor string if the driver supports the feature and the graph carries one,
     *         or `std::nullopt` otherwise.
     */
    std::optional<std::string> getCompatibilityDescriptor(ze_graph_handle_t graphHandle) const;

private:
    void getMetadata(ze_graph_handle_t graphHandle,
                     uint32_t indexUsedByDriver,
                     std::vector<IODescriptor>& inputs,
                     std::vector<IODescriptor>& outputs) const;

    void initializeGraphThroughCommandList(ze_graph_handle_t graphHandle) const;

    bool canCpuVaBeImported(const void* data, size_t size) const;

    std::shared_ptr<ZeroInitStructsHolder> _zeroInitStruct;
    // Kept next to the holder, they are what the command list and the command queue of the graph initialization use
    std::shared_ptr<IContext> _context;
    std::shared_ptr<IDevice> _device;
    uint32_t _graphExtVersion;
    bool _isCompilerOptionQuerySupported;

    Logger _logger;
};

/**
 * @brief Extracts the I/O metadata from Level Zero specific structures and converts them into OpenVINO specific
 * ones.
 *
 * @param arg The main Level Zero structure from which most metadata will be extracted.
 * @param metadata The secondary Level Zero structure from which metadata will be extracted. More specifically, the
 * argument is used for populating "shapeFromIRModel". Not providing this argument will lead to an empty value for
 * the referenced attribute.
 * @returns A descriptor object containing the metadata converted in OpenVINO specific structures.
 */
IODescriptor createIODescriptorFromLevelZero(uint32_t indexUsedByDriver,
                                             const ze_graph_argument_properties_3_t& arg,
                                             const std::optional<ze_graph_argument_metadata_t>& metadata);

// Parse the result string of query from format <name_0><name_1><name_2> to unordered_set of string
std::unordered_set<std::string> parseQueryResult(std::vector<char>& data);

}  // namespace intel_npu
