// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "megakernel/contracts/table/kinds_file.hpp"

#include <sstream>
#include <string>
#include <vector>

#include "megakernel/package/package_files.hpp"
#include "openvino/core/except.hpp"

namespace intel_npu::megakernel {

namespace fs = std::filesystem;

// The file that names the kind of every layer: a line is `<kind>`, or `<layer> <kind> <kv source layer>`. It has to say
// what the manifest says, or the weight files were made for another model.
void checkLayerKinds(const fs::path& directory, const Manifest& m) {
    if (m.package.kinds.empty()) {
        return;
    }
    const auto& file = m.package.kinds;
    std::istringstream in(readText(directory / file));
    std::vector<std::string> lines;
    for (std::string line; std::getline(in, line);) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        lines.push_back(line);
    }
    while (!lines.empty() && lines.back().find_first_not_of(" \t") == std::string::npos) {
        lines.pop_back();
    }
    OPENVINO_ASSERT(lines.size() == m.table.layers.size(),
                    "Megakernel: ",
                    file,
                    ": ",
                    lines.size(),
                    " layers, the model has ",
                    m.table.layers.size());
    for (std::size_t i = 0; i < lines.size(); ++i) {
        std::istringstream row(lines[i]);
        std::vector<std::string> fields;
        for (std::string word; row >> word;) {
            fields.push_back(word);
        }
        OPENVINO_ASSERT(fields.size() == 1 || fields.size() == 3,
                        "Megakernel: ",
                        file,
                        ": layer ",
                        i,
                        ": expected `<kind>` or `<layer> <kind> <kv source>`");
        const auto& kind = fields.size() == 1 ? fields[0] : fields[1];
        if (fields.size() == 3) {
            OPENVINO_ASSERT(parseIndexNumber(fields[0]) == i && parseIndexNumber(fields[2]) == m.table.kvSource[i],
                            "Megakernel: ",
                            file,
                            ": layer ",
                            i,
                            " is numbered ",
                            fields[0],
                            " and takes its KV state from layer ",
                            fields[2],
                            ", the model expects ",
                            m.table.kvSource[i]);
        }
        const auto& expected = m.table.layerKinds[m.table.layers[i]].tag();
        OPENVINO_ASSERT(kind == expected,
                        "Megakernel: ",
                        file,
                        ": layer ",
                        i,
                        " is ",
                        kind,
                        ", the model expects ",
                        expected);
    }
}

}  // namespace intel_npu::megakernel
