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

// Wires the parameters of `kernel` to the package's weights and scratch, the session's tables, constants and io buffers.
BoundKernel bindKernel(Package& package,
                       const KernelDesc& kernel,
                       const std::map<std::string, void*>& tables,
                       const std::map<std::string, void*>& consts,
                       const std::map<std::string, void*>& io,
                       const Allocate& allocate) {
    const auto& m = package.manifest();
    BoundKernel bound;
    bound.desc = &kernel;
    bound.params.reserve(kernel.launchParameters());
    bound.config = static_cast<std::uint8_t*>(allocate(std::max<std::uint32_t>(kernel.configBytes, 64)));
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
        case ParamRole::Const:
            bound.params.push_back(consts.at(p.name));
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
    // The memory of every resource: the package's weights; the session's state and page directories, zero at the start.
    std::vector<const void*> memory;
    memory.reserve(m.resources.size());
    std::vector<std::uint32_t*> directories;
    for (const auto& r : m.resources) {
        switch (r.type) {
        case ResourceType::Weight:
            memory.push_back(package.weight(r.layer, r.tensor));
            break;
        case ResourceType::PageDirectory:
            directories.push_back(static_cast<std::uint32_t*>(allocate(r.bytes)));
            memory.push_back(directories.back());
            break;
        case ResourceType::State:
            memory.push_back(allocate(r.bytes));
            m_flatStates.emplace_back(const_cast<void*>(memory.back()), r.bytes);  // allocate() gave it: writable
            if (r.ring) {
                m_rings.push_back(*r.ring);
            } else {
                m_flatStateWithoutRing = true;
            }
            break;
        }
    }
    if (!directories.empty()) {
        m_directory = std::make_unique<PageDirectory>();
        m_kv = std::make_unique<KvPool>(
            allocate,
            [this](void* p) {
                return m_package.device().deviceAddress(p);
            },
            [this](std::size_t layer, std::uint64_t page, std::uint64_t address) {
                m_directory->set(layer, page, address);
            },
            m.pages->page,
            m.pages->maxPages,
            m.pages->kBytes,
            m.pages->vBytes);
        for (auto* directory : directories) {
            const auto index = m_kv->addLayer();
            OPENVINO_ASSERT(m_directory->addLayer(directory) == index);
        }
    }

    std::map<std::string, std::uint64_t> ioBytes, tableBytes, constBytes;
    std::map<std::string, std::uint16_t> constFill;
    for (const auto* kernel : m.kernels()) {
        for (const auto& p : kernel->params) {
            if (p.role == ParamRole::Io) {
                ioBytes[p.bind] = std::max(ioBytes[p.bind], p.bytes);
            } else if (p.role == ParamRole::Table) {
                tableBytes[p.name] = std::max(tableBytes[p.name], p.bytes);
            } else if (p.role == ParamRole::Const) {
                constBytes[p.name] = std::max(constBytes[p.name], p.bytes);
                constFill[p.name] = p.fill;
            }
        }
    }
    for (const auto& io : ioBytes) {
        m_io[io.first] = allocate(io.second);
    }
    std::map<std::string, void*> consts;
    for (const auto& c : constBytes) {
        auto* half = static_cast<std::uint16_t*>(allocate(c.second));
        std::fill(half, half + c.second / 2, constFill.at(c.first));
        consts[c.first] = half;
    }
    // The tables: zero, the constant words, then the device address of a resource at each address word.
    std::map<std::string, void*> tables;
    for (const auto& t : m.tables) {
        auto* words = static_cast<std::uint32_t*>(allocate(tableBytes.at(t.first)));
        for (const auto& w : t.second.init) {
            words[w.first] = w.second;
        }
        for (const auto& a : t.second.addresses) {
            const std::uint64_t address = package.device().deviceAddress(memory[a.second]);
            words[a.first] = static_cast<std::uint32_t>(address);
            words[a.first + 1] = static_cast<std::uint32_t>(address >> 32);
        }
        tables[t.first] = words;
    }
    const auto kernels = m.kernels();
    for (std::size_t k = 0; k < kernels.size(); ++k) {
        m_kernels.push_back(bindKernel(package, *kernels[k], tables, consts, m_io, allocate));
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
    return std::all_of(m_rings.begin(), m_rings.end(), [&](const KvRing& ring) {
        const std::uint64_t low = pos > ring.window ? pos - ring.window : 0;
        return low + ring.length >= ringHigh;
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
