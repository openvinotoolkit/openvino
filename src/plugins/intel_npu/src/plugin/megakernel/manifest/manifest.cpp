// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "megakernel/manifest/manifest.hpp"

#include "megakernel/manifest/parse.hpp"

namespace intel_npu::megakernel {

Manifest parseManifest(const std::string& source) {
    using namespace manifest_detail;
    value root;
    try {
        root = value::parse(source);
    } catch (const value::exception& e) {
        bad("document", e.what());
    }
    object(root, "document");
    if (text(key(root, "format", "format"), "format") != "npudsl-model") {
        bad("format", "is not npudsl-model");
    }
    if (u32(key(root, "version", "version"), "version") != 1) {
        bad("version", "unsupported (this plugin reads version 1)");
    }

    Manifest m;
    m.name = text(key(root, "name", "name"), "name");

    Context ctx{root, m};
    parseTarget(ctx);
    parseStatus(ctx);
    parseLimits(ctx);
    parseTable(ctx);
    parseKvSource(ctx);
    parsePipeline(ctx);
    parseKernels(ctx);
    parsePackageSection(ctx);
    return m;
}

}  // namespace intel_npu::megakernel
