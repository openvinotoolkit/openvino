// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "node_context.hpp"
#include "quant/gguf.hpp"

namespace ov::frontend::gguf {

struct GgufGraph;  // defined in gguf_graph.hpp; only used here as a shared_ptr return type
class ArchRegistry;

using GraphBuilder = std::function<std::shared_ptr<GgufGraph>(const std::unordered_map<std::string, CreatorFunction>&,
                                                              const std::string& component)>;
GraphBuilder make_gguf_builder(GGUFLoad loaded, const ArchRegistry& registry);
// Parse the file and select a definition; invoke the builder with the converters and component active at conversion.
GraphBuilder load_gguf_builder(const std::filesystem::path& file, const ArchRegistry& registry);
GraphBuilder load_gguf_builder(const std::vector<std::filesystem::path>& files, const ArchRegistry& registry);

}  // namespace ov::frontend::gguf
