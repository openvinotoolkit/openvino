// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <ze_graph_ext.h>

#include <optional>

#include "intel_npu/utils/network_metadata.hpp"
#include "intel_npu/utils/zero/ze_graph_ext_wrappers.hpp"

namespace intel_npu {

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

/**
 * @brief Reads the arguments of a graph through the wrappers and converts them into the network metadata.
 */
NetworkMetadata getNetworkMeta(const ZeGraphExtWrappers& zeGraphExt, const GraphDescriptor& graphDescriptor);

}  // namespace intel_npu
