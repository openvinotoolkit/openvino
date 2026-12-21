// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "megakernel/manifest/parse.hpp"

namespace intel_npu::megakernel::manifest_detail {

void parsePackageSection(Context& ctx) {
    const value& root = ctx.root;
    Manifest& m = ctx.m;
    const auto& package = key(root, "package", "package");
    for (const char* unsupported : {"global_files", "generated", "shared_index", "prefix", "kinds"}) {
        if (package.contains(unsupported)) {
            bad(std::string("package.") + unsupported, "is not supported");
        }
    }
    auto& p = m.package;
    p.index = text(key(package, "index", "package"), "package.index");
    p.globals = text(key(package, "globals", "package"), "package.globals");
    p.alignment = u64(key(package, "alignment", "package"), "package.alignment");
    for (const auto& f : array(key(package, "layers", "package"), "package.layers")) {
        p.layers.push_back(text(f, "package.layers"));
    }
    if (p.alignment == 0 || (p.alignment & (p.alignment - 1)) != 0) {
        bad("package.alignment", "must be a power of two");
    }
    std::set<std::string> files;
    std::vector<std::string> names{p.index, p.globals};
    names.insert(names.end(), p.layers.begin(), p.layers.end());
    for (const auto& f : names) {
        if (!safeFileName(f) || !files.insert(f).second) {
            bad("package", "unsafe or duplicate file name \"" + f + "\"");
        }
    }

    for (const auto& g : m.globals) {
        m.weights.push_back({g.first, -1, g.second});
    }
    for (auto& r : m.resources) {
        if (r.type != ResourceType::Weight) {
            continue;
        }
        const auto file = std::find(p.layers.begin(), p.layers.end(), r.file);
        if (file == p.layers.end()) {
            bad("resources", "the weight " + r.file + ":" + r.tensor + " is in no file of package.layers");
        }
        r.weight = m.weights.size();
        m.weights.push_back({r.tensor, static_cast<int>(file - p.layers.begin()), r.bytes});
    }
    if (m.longRope) {
        const auto& lr = *m.longRope;
        if (files.count(lr.file) != 0) {
            bad("pipeline.long_rope.file", "is a file of the package's own");
        }
        if (m.globals.count(lr.table) == 0) {
            bad("pipeline.long_rope.table", "is not a global of the kernels");
        }
        for (const auto* k : m.kernels()) {
            if (m.version == 3) {
                break;  // parseArenaKernels checked that every kernel takes the table through its pointer slot
            }
            const auto slot = std::find_if(k->params.begin(), k->params.end(), [&](const ParamDesc& d) {
                return d.name == lr.table;
            });
            if (slot == k->params.end() || slot->role != ParamRole::Global) {
                bad("pipeline.long_rope.table", "kernel " + k->name + " has no global " + lr.table);
            }
        }
    }
}

}  // namespace intel_npu::megakernel::manifest_detail
