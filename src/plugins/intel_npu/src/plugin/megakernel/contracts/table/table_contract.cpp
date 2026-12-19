// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "megakernel/contracts/table/table_contract.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>

#include "openvino/core/except.hpp"
#include "openvino/core/type/float16.hpp"

namespace intel_npu::megakernel {

namespace {

constexpr std::uint32_t kNotWritten = 0xFFFFFFFFu;

bool halfLogits(const Manifest& m) {
    const auto kernels = m.kernels();
    return std::any_of(kernels.begin(), kernels.end(), [](const KernelDesc* k) {
        return k->ioBind("logits")->dtype == "f16";
    });
}

}  // namespace

void BoundKernel::set(const char* bind, std::uint32_t value) const {
    if (const auto* field = desc->configBind(bind)) {
        std::memcpy(config + field->offset, &value, sizeof(value));
    }
}

namespace {

// The address words of a layer's column in a row of a layer table (low word, high word).
void writeAddress(std::uint32_t* row, std::uint32_t first, std::uint64_t address) {
    row[first] = static_cast<std::uint32_t>(address);
    row[first + 1] = static_cast<std::uint32_t>(address >> 32);
}

// The layer tables, by the name of the table parameter that takes them. The weights are the package's, the state is the
// session's. One table: per layer a row of the kind id and the address of every column of the layer's kind. A table per
// kind: per layer of the kind a row of the addresses of the kind's own columns, in the order the kind lists them.
std::map<std::string, std::uint32_t*> buildLayerTables(Package& package,
                                                       const std::vector<std::vector<void*>>& stateAt,
                                                       const Allocate& allocate) {
    const auto& m = package.manifest();
    const auto address = [&](std::size_t layer, std::size_t column) {
        const auto& c = m.table.perLayer[column];
        const void* ptr = c.kind == PerLayerKind::State
                              ? stateAt[layer][column]
                              : static_cast<const void*>(package.weight(static_cast<int>(layer), c.name));
        return package.device().deviceAddress(ptr);
    };
    std::map<std::string, std::uint32_t*> tables;
    if (!m.table.kindTables()) {
        const std::uint32_t words = m.table.rowWords();
        auto* table = static_cast<std::uint32_t*>(allocate(std::uint64_t(m.table.layers.size()) * words * 4));
        for (std::size_t layer = 0; layer < m.table.layers.size(); ++layer) {
            std::uint32_t* row = table + layer * words;
            const auto& kind = m.table.layerKinds[m.table.layers[layer]];
            if (kind.header.empty()) {
                row[0] = kind.id;
            } else {
                std::copy(kind.header.begin(), kind.header.end(), row);
            }
            for (const auto column : kind.perLayer) {
                writeAddress(row, m.table.headerWords + 2 * static_cast<std::uint32_t>(column), address(layer, column));
            }
        }
        for (const auto* kernel : m.kernels()) {
            for (const auto& p : kernel->params) {
                if (p.role == ParamRole::Table) {
                    tables[p.name] = table;
                }
            }
        }
        return tables;
    }
    for (std::size_t k = 0; k < m.table.layerKinds.size(); ++k) {
        const auto& kind = m.table.layerKinds[k];
        std::uint64_t bytes = 0;
        for (const auto* kernel : m.kernels()) {
            for (const auto& p : kernel->params) {
                if (p.role == ParamRole::Table && p.name == kind.table) {
                    bytes = std::max(bytes, p.bytes);
                }
            }
        }
        const std::uint32_t words = m.table.rowWords(k);
        auto* table = static_cast<std::uint32_t*>(allocate(bytes));
        std::size_t rowIndex = 0;
        for (std::size_t layer = 0; layer < m.table.layers.size(); ++layer) {
            if (m.table.layers[layer] != k) {
                continue;
            }
            std::uint32_t* row = table + rowIndex++ * words;
            std::uint32_t local = 0;
            for (const auto column : kind.perLayer) {
                writeAddress(row, m.table.headerWords + 2 * local++, address(layer, column));
            }
        }
        tables[kind.table] = table;
    }
    return tables;
}

// Wires the parameters of `kernel` to the package's weights and scratch, the session's tables and io buffers.
BoundKernel bindKernel(Package& package,
                       const KernelDesc& kernel,
                       const std::map<std::string, std::uint32_t*>& tables,
                       void* ones,
                       const std::map<std::string, void*>& io,
                       const Allocate& allocate) {
    const auto& m = package.manifest();
    BoundKernel bound;
    bound.desc = &kernel;
    bound.params.reserve(kernel.launchParameters());
    bound.config = static_cast<std::uint8_t*>(allocate(std::max<std::uint32_t>(kernel.configBytes, 64)));
    bound.set("n_layers", m.table.nLayers());
    for (const auto& f : kernel.config) {
        if (f.hasValue) {
            std::memcpy(bound.config + f.offset, &f.value, sizeof(f.value));
        }
    }
    bound.params.push_back(bound.config);
    for (const auto& p : kernel.params) {
        switch (p.role) {
        case ParamRole::Table:
            bound.params.push_back(tables.at(p.name));
            break;
        case ParamRole::Ones:
            bound.params.push_back(ones);
            break;
        case ParamRole::Global:
            bound.params.push_back(package.weight(-1, p.name));
            break;
        case ParamRole::Scratch:
            bound.params.push_back(package.scratch(p.name));
            break;
        case ParamRole::Io:
            bound.params.push_back(io.at(p.bind));
            break;
        }
    }
    const std::uint64_t statusBytes =
        std::uint64_t(m.workers) * (std::uint64_t(m.statusSlotBytes) + m.statusProfileBytes + m.statusTraceBytes);
    bound.status = static_cast<std::uint32_t*>(allocate(statusBytes));
    bound.params.push_back(bound.status);
    return bound;
}

}  // namespace

TableContract::TableContract(Package& package, const Allocate& allocate)
    : m_package(package),
      m_epilogue(package.manifest().logitSoftcap, halfLogits(package.manifest())) {
    const auto& m = package.manifest();
    // The state of every layer, zero at the start: here the page directory of a paged KV cache, or the whole cache. A
    // layer that shares the state of an earlier one uses that layer's memory.
    std::vector<std::vector<void*>> stateAt(m.table.layers.size(),
                                            std::vector<void*>(m.table.perLayer.size(), nullptr));
    const PerLayerDesc* paged = nullptr;
    for (std::size_t layer = 0; layer < m.table.layers.size(); ++layer) {
        const auto source = m.table.kvSource[layer];
        for (const auto column : m.table.layerKinds[m.table.layers[layer]].perLayer) {
            const auto& c = m.table.perLayer[column];
            if (c.kind != PerLayerKind::State) {
                continue;
            }
            if (source != layer) {
                for (const auto twin : m.table.layerKinds[m.table.layers[source]].perLayer) {
                    const auto& t = m.table.perLayer[twin];
                    if (t.kind == PerLayerKind::State && t.name == c.name && t.bytes == c.bytes) {
                        stateAt[layer][column] = stateAt[source][twin];
                    }
                }
                continue;
            }
            stateAt[layer][column] = allocate(c.bytes);
            if (c.paged) {
                paged = &c;
                continue;
            }
            m_flatStates.emplace_back(stateAt[layer][column], c.bytes);
            const auto ring = m.table.kvRing.find(c.name);
            if (ring == m.table.kvRing.end()) {
                m_flatStateWithoutRing = true;
            } else {
                m_rings.emplace(ring->first, ring->second);
            }
        }
    }
    if (paged) {
        m_directory = std::make_unique<PageDirectory>();
        m_kv = std::make_unique<KvPool>(
            allocate,
            [this](void* p) {
                return m_package.device().deviceAddress(p);
            },
            [this](std::size_t layer, std::uint64_t page, std::uint64_t address) {
                m_directory->set(layer, page, address);
            },
            paged->pages.page,
            paged->pages.maxPages,
            paged->pages.kBytes,
            paged->pages.vBytes);
        for (std::size_t layer = 0; layer < m.table.layers.size(); ++layer) {
            if (m.table.kvSource[layer] != layer) {
                continue;  // it uses the directory of its source
            }
            for (const auto column : m.table.layerKinds[m.table.layers[layer]].perLayer) {
                if (m.table.perLayer[column].paged) {
                    const auto index = m_kv->addLayer();
                    OPENVINO_ASSERT(m_directory->addLayer(static_cast<std::uint32_t*>(stateAt[layer][column])) ==
                                    index);
                }
            }
        }
    }

    std::map<std::string, std::uint64_t> ioBytes;
    std::uint64_t onesBytes = 0;
    for (const auto* kernel : m.kernels()) {
        for (const auto& p : kernel->params) {
            if (p.role == ParamRole::Io) {
                ioBytes[p.bind] = std::max(ioBytes[p.bind], p.bytes);
            } else if (p.role == ParamRole::Ones) {
                onesBytes = std::max(onesBytes, p.bytes);
            }
        }
    }
    for (const auto& io : ioBytes) {
        m_io[io.first] = allocate(io.second);
    }
    if (onesBytes != 0) {
        m_ones = allocate(onesBytes);
        auto* half = static_cast<std::uint16_t*>(m_ones);
        std::fill(half, half + onesBytes / 2, ov::float16(1.0f).to_bits());
    }
    const auto tables = buildLayerTables(package, stateAt, allocate);
    const auto kernels = m.kernels();
    for (std::size_t k = 0; k < kernels.size(); ++k) {
        m_kernels.push_back(bindKernel(package, *kernels[k], tables, m_ones, m_io, allocate));
        m_kernels.back().compiled = package.kernel(k);
    }
    if (m.longRope) {
        for (std::size_t k = 0; k < m_kernels.size(); ++k) {
            const auto& params = m_kernels[k].desc->params;
            for (std::size_t i = 0; i < params.size(); ++i) {
                if (params[i].name == m.longRope->table) {
                    m_ropeSlots.push_back({k, i + 1, m_kernels[k].params[i + 1]});  // params[0] is the config block
                }
            }
        }
    }
}

void TableContract::useLongRope(bool on) {
    for (const auto& s : m_ropeSlots) {
        m_kernels[s.kernel].params[s.slot] = on ? m_package.longRopeTable() : s.shortTable;
    }
}

bool TableContract::stateHolds(std::size_t pos, std::size_t ringHigh) const {
    if (m_flatStateWithoutRing) {
        return false;
    }
    if (pos == 0) {
        return true;  // nothing before position 0 is read
    }
    return std::all_of(m_rings.begin(), m_rings.end(), [&](const auto& ring) {
        const std::uint64_t low = pos > ring.second.window ? pos - ring.second.window : 0;
        return low + ring.second.length >= ringHigh;
    });
}

void TableContract::reset() {
    if (m_kv) {
        m_kv->zeroPages();
    }
    for (const auto& state : m_flatStates) {
        std::memset(state.first, 0, static_cast<std::size_t>(state.second));
    }
}

void TableContract::validate(std::size_t index, std::size_t n) const {
    const BoundKernel& kernel = m_kernels[index];
    if (const auto* ids = kernel.desc->ioBind("tokens")) {
        OPENVINO_ASSERT(n <= ids->bytes / 4,
                        "Megakernel: ",
                        n,
                        " tokens exceed the token buffer of the ",
                        kernel.desc->name,
                        " kernel");
    }
    if (const auto* embeds = kernel.desc->ioBind("embeds")) {
        OPENVINO_ASSERT(n * m_package.manifest().embedWidth * 2 <= embeds->bytes,
                        "Megakernel: ",
                        n,
                        " tokens exceed the embeddings buffer of the ",
                        kernel.desc->name,
                        " kernel");
    }
}

std::size_t TableContract::maxStepTokens() const {
    const auto& m = m_package.manifest();
    const auto& prefill = *m_kernels[kPrefillKernel].desc;
    const std::uint64_t capacity = m.embedWidth != 0
                                       ? prefill.ioBind("embeds")->bytes / (std::uint64_t(m.embedWidth) * 2)
                                       : prefill.ioBind("tokens")->bytes / 4;
    return static_cast<std::size_t>(
        std::min<std::uint64_t>({capacity, m.maxSeq, std::uint64_t(m_package.prefillChunk())}));
}

void TableContract::prepare(std::size_t index,
                            const StepInput& input,
                            std::size_t n,
                            std::size_t pos,
                            bool wantLogits) {
    if (m_kv) {
        m_kv->ensure(pos + n);
    }
    const BoundKernel& kernel = m_kernels[index];
    if (kernel.desc->ioBind("tokens")) {
        std::memcpy(m_io.at("tokens"), input.tokens, n * sizeof(*input.tokens));
    }
    if (kernel.desc->ioBind("embeds")) {
        std::memcpy(m_io.at("embeds"), input.embeds, n * m_package.manifest().embedWidth * sizeof(*input.embeds));
    }
    kernel.set("position", static_cast<std::uint32_t>(pos));
    if (input.tokens) {
        kernel.set("token", input.tokens[0]);
    }
    kernel.set("n_tokens", static_cast<std::uint32_t>(n));
    kernel.set("want_logits", wantLogits ? 1u : 0u);
}

void TableContract::armStatus(std::size_t kernel) {
    const auto& m = m_package.manifest();
    const std::uint32_t stride = m.statusSlotBytes / 4;
    std::uint32_t* status = m_kernels[kernel].status;
    for (std::uint32_t w = 0; w < m.workers; ++w) {
        status[w * stride] = kNotWritten;
        status[w * stride + 2] = kNotWritten;
    }
}

void TableContract::verifyStatus(std::size_t kernel) const {
    const auto& m = m_package.manifest();
    const std::uint32_t stride = m.statusSlotBytes / 4;
    for (std::uint32_t w = 0; w < m.workers; ++w) {
        const std::uint32_t* s = m_kernels[kernel].status + w * stride;
        if (m.statusCmx != 0 && s[0] == m.statusCmx) {
            OPENVINO_THROW("Megakernel: ",
                           m_kernels[kernel].desc->name,
                           ": SHAVE ",
                           w,
                           " is out of CMX: needs ",
                           s[1],
                           " B per tile, ",
                           s[2],
                           " B free at entry");
        }
        OPENVINO_ASSERT(s[0] == m.statusOk,
                        "Megakernel: ",
                        m_kernels[kernel].desc->name,
                        ": SHAVE ",
                        w,
                        " status ",
                        s[0],
                        " detail ",
                        s[1]);
    }
}

void TableContract::readLogits(std::size_t kernel, float* logits, std::size_t count) const {
    count = std::min<std::size_t>(count, m_package.manifest().logitsRows);
    const void* src = m_io.at("logits");
    if (m_kernels[kernel].desc->ioBind("logits")->dtype == "f16") {
        m_epilogue.fromHalf(static_cast<const std::uint16_t*>(src), logits, count);
    } else {
        m_epilogue.fromFloat(static_cast<const float*>(src), logits, count);
    }
}

}  // namespace intel_npu::megakernel
