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
    const auto version = u32(key(root, "version", "version"), "version");
    if (version != 2 && version != 3) {
        bad("version",
            "unsupported (this plugin reads version 2 and 3; eng/models_e2e/common/bindings.py upgrade writes version "
            "2 "
            "from version 1)");
    }

    Manifest m;
    m.version = version;
    if (version == 3 && text(key(root, "abi", "abi"), "abi") != "compiler_list_v1") {
        bad("abi", "this plugin launches a version-3 package with compiler_list_v1");
    }
    m.name = text(key(root, "name", "name"), "name");

    Context ctx{root, m};
    parseTarget(ctx);
    parseStatus(ctx);
    parseLimits(ctx);
    parsePipeline(ctx);
    parseResources(ctx);
    if (version == 3) {
        parseArenas(ctx);
        parseArenaKernels(ctx);
    } else {
        parsePerBufferKernels(ctx);
    }
    parsePackageSection(ctx);
    return m;
}

}  // namespace intel_npu::megakernel
