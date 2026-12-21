// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <set>
#include <string>

#include "megakernel/manifest/json_reader.hpp"
#include "megakernel/manifest/manifest.hpp"

// parseManifest reads model.json in sections, in this order. A section parser throws on the first problem; what a
// later section needs from an earlier one is in the Manifest or in the Context.

namespace intel_npu::megakernel::manifest_detail {

struct Context {
    const value& root;
    Manifest& m;
    std::set<std::string> unusedStages;  // kernels of pipeline.prefill_full: in the package, not run by the plugin
    std::string altStage;                // pipeline.decode_alt
    std::uint32_t altFrom = 0;
};

void parseTarget(Context& ctx);
void parseStatus(Context& ctx);
void parseLimits(Context& ctx);
void parsePipeline(Context& ctx);
void parseResources(Context& ctx);  // the resources, the KV pool and the tables
void parsePerBufferKernels(Context& ctx);
void parseArenas(Context& ctx);          // version 3: arenas and inputs
void parseArenaKernels(Context& ctx);    // version 3: the kernels' Args
void parsePackageSection(Context& ctx);  // the weights list and package.*

}  // namespace intel_npu::megakernel::manifest_detail
