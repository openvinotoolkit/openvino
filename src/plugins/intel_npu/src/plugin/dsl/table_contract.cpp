// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "dsl/table_contract.hpp"

#include <algorithm>
#include <cstring>

#include "openvino/core/except.hpp"

namespace intel_npu::dsl {

void BoundKernel::set(const char* bind, std::uint32_t value) const {
    if (const auto* field = desc->configBind(bind)) {
        std::memcpy(config + field->offset, &value, sizeof(value));
    }
}

std::uint32_t* buildLayerTable(Package& package,
                               const std::vector<std::vector<void*>>& stateAt,
                               const Allocate& allocate) {
    const auto& m = package.manifest();
    const std::uint32_t words = m.rowWords();
    auto* table = static_cast<std::uint32_t*>(allocate(std::uint64_t(m.layers.size()) * words * 4));
    for (std::size_t layer = 0; layer < m.layers.size(); ++layer) {
        std::uint32_t* row = table + layer * words;
        const auto& kind = m.kinds[m.layers[layer]];
        row[0] = kind.id;
        for (const auto column : kind.columns) {
            const auto& c = m.columns[column];
            const void* ptr = c.role == Role::State ? stateAt[layer][column]
                                                    : static_cast<const void*>(package.weight(int(layer), c.name));
            const auto address = package.device().deviceAddress(ptr);
            row[m.headerWords + 2 * column] = static_cast<std::uint32_t>(address);
            row[m.headerWords + 2 * column + 1] = static_cast<std::uint32_t>(address >> 32);
        }
    }
    return table;
}

BoundKernel bindKernel(Package& package,
                       const KernelDesc& kernel,
                       std::uint32_t* table,
                       const std::map<std::string, void*>& io,
                       const Allocate& allocate) {
    const auto& m = package.manifest();
    BoundKernel bound;
    bound.desc = &kernel;
    bound.config = static_cast<std::uint8_t*>(allocate(std::max<std::uint32_t>(kernel.configBytes, 64)));
    bound.set("n_layers", m.nLayers());
    for (const auto& f : kernel.config) {
        if (f.hasValue) {
            std::memcpy(bound.config + f.offset, &f.value, sizeof(f.value));
        }
    }
    bound.params.push_back(bound.config);
    for (const auto& p : kernel.params) {
        switch (p.role) {
        case Role::Table:
            bound.params.push_back(table);
            break;
        case Role::Global:
            bound.params.push_back(package.weight(-1, p.name));
            break;
        case Role::Scratch:
            bound.params.push_back(package.scratch(p.name));
            break;
        case Role::Io:
            bound.params.push_back(io.at(p.bind));
            break;
        default:
            OPENVINO_THROW("DSL: kernel parameter ", p.name, " has a table-column role");
        }
    }
    const std::uint64_t statusBytes =
        std::uint64_t(m.workers) * (std::uint64_t(m.statusSlotBytes) + m.statusProfileBytes + m.statusTraceBytes);
    bound.status = static_cast<std::uint32_t*>(allocate(statusBytes));
    bound.params.push_back(bound.status);
    return bound;
}

}  // namespace intel_npu::dsl
