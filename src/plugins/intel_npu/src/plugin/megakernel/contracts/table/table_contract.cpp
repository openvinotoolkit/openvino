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

}  // namespace

void BoundKernel::set(const char* bind, std::uint32_t value) const {
    if (const auto* field = desc->configBind(bind)) {
        std::memcpy(config + field->offset, &value, sizeof(value));
    }
}

namespace {

// The layer table: per layer a row of the kind id and the device address (low word, high word) of every per-layer
// entry of the layer's kind (the weights are the package's, the state is the session's).
std::uint32_t* buildLayerTable(Package& package,
                               const std::vector<std::vector<void*>>& stateAt,
                               const Allocate& allocate) {
    const auto& m = package.manifest();
    const std::uint32_t words = m.rowWords();
    auto* table = static_cast<std::uint32_t*>(allocate(std::uint64_t(m.layers.size()) * words * 4));
    for (std::size_t layer = 0; layer < m.layers.size(); ++layer) {
        std::uint32_t* row = table + layer * words;
        const auto& kind = m.layerKinds[m.layers[layer]];
        row[0] = kind.id;
        for (const auto column : kind.perLayer) {
            const auto& c = m.perLayer[column];
            const void* ptr = c.kind == PerLayerKind::State
                                  ? stateAt[layer][column]
                                  : static_cast<const void*>(package.weight(static_cast<int>(layer), c.name));
            const auto address = package.device().deviceAddress(ptr);
            row[m.headerWords + 2 * column] = static_cast<std::uint32_t>(address);
            row[m.headerWords + 2 * column + 1] = static_cast<std::uint32_t>(address >> 32);
        }
    }
    return table;
}

// Wires the parameters of `kernel` to the package's weights and scratch, the session's table and io buffers.
BoundKernel bindKernel(Package& package,
                       const KernelDesc& kernel,
                       std::uint32_t* table,
                       const std::map<std::string, void*>& io,
                       const Allocate& allocate) {
    const auto& m = package.manifest();
    BoundKernel bound;
    bound.desc = &kernel;
    bound.params.reserve(kernel.launchParameters());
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
        case ParamRole::Table:
            bound.params.push_back(table);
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

TableContract::TableContract(Package& package, const Allocate& allocate) : m_package(package) {
    const auto& m = package.manifest();
    // The state of every layer, zero at the start: here the page directory of the KV cache.
    std::vector<std::vector<void*>> stateAt(m.layers.size(), std::vector<void*>(m.perLayer.size(), nullptr));
    const PerLayerDesc* paged = nullptr;
    for (std::size_t layer = 0; layer < m.layers.size(); ++layer) {
        for (const auto column : m.layerKinds[m.layers[layer]].perLayer) {
            if (m.perLayer[column].kind == PerLayerKind::State) {
                stateAt[layer][column] = allocate(m.perLayer[column].bytes);
                paged = m.perLayer[column].paged ? &m.perLayer[column] : paged;
                m_rewindable = m_rewindable && m.perLayer[column].paged;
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
        for (std::size_t layer = 0; layer < m.layers.size(); ++layer) {
            for (const auto column : m.layerKinds[m.layers[layer]].perLayer) {
                if (m.perLayer[column].paged) {
                    const auto index = m_kv->addLayer();
                    OPENVINO_ASSERT(m_directory->addLayer(static_cast<std::uint32_t*>(stateAt[layer][column])) ==
                                    index);
                }
            }
        }
    }

    std::map<std::string, std::uint64_t> ioBytes;
    for (const auto* kernel : {&m.decode, &m.prefill}) {
        for (const auto& p : kernel->params) {
            if (p.role == ParamRole::Io) {
                ioBytes[p.bind] = std::max(ioBytes[p.bind], p.bytes);
            }
        }
    }
    for (const auto& io : ioBytes) {
        m_io[io.first] = allocate(io.second);
    }
    auto* table = buildLayerTable(package, stateAt, allocate);
    m_kernels.push_back(bindKernel(package, m.decode, table, m_io, allocate));
    m_kernels.back().compiled = package.decodeKernel();
    m_kernels.push_back(bindKernel(package, m.prefill, table, m_io, allocate));
    m_kernels.back().compiled = package.prefillKernel();
}

void TableContract::reset() {
    if (m_kv) {
        m_kv->zeroPages();
    }
}

void TableContract::validate(std::size_t n) const {
    const BoundKernel& kernel = m_kernels[kernelFor(n)];
    if (const auto* ids = kernel.desc->ioBind("tokens")) {
        OPENVINO_ASSERT(n <= ids->bytes / 4,
                        "Megakernel: ",
                        n,
                        " tokens exceed the token buffer of the ",
                        kernel.desc->name,
                        " kernel");
    }
}

std::size_t TableContract::maxStepTokens() const {
    const auto* ids = m_kernels[kPrefill].desc->ioBind("tokens");
    return static_cast<std::size_t>(std::min<std::uint64_t>(ids->bytes / 4, m_package.manifest().maxSeq));
}

std::size_t TableContract::prepare(const std::uint32_t* tokens, std::size_t n, std::size_t pos, bool wantLogits) {
    if (m_kv) {
        m_kv->ensure(pos + n);
    }
    const std::size_t index = kernelFor(n);
    const BoundKernel& kernel = m_kernels[index];
    if (kernel.desc->ioBind("tokens")) {
        std::memcpy(m_io.at("tokens"), tokens, n * sizeof(*tokens));
    }
    kernel.set("position", static_cast<std::uint32_t>(pos));
    kernel.set("token", tokens[0]);
    kernel.set("n_tokens", static_cast<std::uint32_t>(n));
    kernel.set("want_logits", wantLogits ? 1u : 0u);
    return index;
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

void TableContract::readLogits(float* logits) const {
    const std::size_t rows = m_package.manifest().logitsRows;
    const void* src = m_io.at("logits");
    if (m_kernels[kDecode].desc->ioBind("logits")->dtype == "f16") {
        const auto* half = static_cast<const std::uint16_t*>(src);
        for (std::size_t i = 0; i < rows; ++i) {
            logits[i] = static_cast<float>(ov::float16::from_bits(half[i]));
        }
    } else {
        std::memcpy(logits, src, rows * sizeof(float));
    }
    for (std::size_t i = 0; i < rows; ++i) {
        OPENVINO_ASSERT(std::isfinite(logits[i]), "Megakernel: nonfinite logit at index ", i);
    }
}

}  // namespace intel_npu::megakernel
