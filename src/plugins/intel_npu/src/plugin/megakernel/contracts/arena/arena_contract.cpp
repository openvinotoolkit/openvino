// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "megakernel/contracts/arena/arena_contract.hpp"

#include <algorithm>
#include <cstring>

#include "megakernel/contracts/arena/launch_words.hpp"
#include "openvino/core/except.hpp"

namespace intel_npu::megakernel {

ArenaContract::ArenaContract(Package& package, const Allocate& allocate) : m_package(package) {
    const auto& m = package.manifest();
    OPENVINO_ASSERT(m.version == 3 && m.arenas, "Megakernel: the arena contract runs a version-3 manifest");
    const auto& a = *m.arenas;
    m_state = static_cast<std::uint8_t*>(allocate(std::max<std::uint64_t>(a.stateBytes, 64)));
    m_io = static_cast<std::uint8_t*>(allocate(std::max<std::uint64_t>(a.ioBytes, 64)));
    // Every state and page directory is at its place in State, zero at the start.
    std::vector<std::uint32_t*> directories;
    for (std::size_t r = 0; r < m.resources.size(); ++r) {
        const auto& d = m.resources[r];
        if (d.type == ResourceType::PageDirectory) {
            directories.push_back(reinterpret_cast<std::uint32_t*>(m_state + a.statePlace[r]));
        } else if (d.type == ResourceType::State) {
            m_flatStates.emplace_back(m_state + a.statePlace[r], d.bytes);
            if (d.ring) {
                m_rings.push_back(*d.ring);
            } else {
                m_flatStateWithoutRing = true;
            }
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
    for (std::size_t k = 0; k < package.kernelCount(); ++k) {
        m_kernels.push_back(package.kernel(k));
    }
    for (const auto& p : a.pointers) {
        writeSlot(p.slot, package.global(p.global));
    }
    m_inputs.assign(a.inputs.size(), {nullptr, 0});
    try {
        for (std::size_t i = 0; i < a.inputs.size(); ++i) {
            growInput(i, a.inputs[i].rowBytes);  // a decode step's row; a longer request grows it
        }
    } catch (...) {
        for (const auto& in : m_inputs) {
            if (in.first) {
                m_package.device().release(in.first);
            }
        }
        throw;
    }
    m_params.assign(launch_words::kLaunchParameters, nullptr);
}

ArenaContract::~ArenaContract() {
    for (const auto& in : m_inputs) {
        if (in.first) {
            try {
                m_package.device().release(in.first);
            } catch (...) {
            }
        }
    }
}

void ArenaContract::writeSlot(std::uint64_t offset, const void* target) {
    const std::uint64_t address = m_package.device().deviceAddress(target);
    std::memcpy(m_io + offset, &address, sizeof(address));
}

void ArenaContract::writeStep(const char* field, std::uint32_t value) {
    const auto& step = m_package.manifest().arenas->step;
    const auto it = step.find(field);
    if (it != step.end()) {
        std::memcpy(m_io + it->second, &value, sizeof(value));
    }
}

// The buffer of input `i` holds at least `bytes`: a larger one replaces it (no launch is running: the session launches one
// at a time and waits for it), 10 % more than asked so that a conversation growing token by token does not reallocate
// every step, at most the row of every position of the model.
void ArenaContract::growInput(std::size_t i, std::uint64_t bytes) {
    auto& in = m_inputs[i];
    if (bytes <= in.second) {
        return;
    }
    const auto& m = m_package.manifest();
    const std::uint64_t row = m.arenas->inputs[i].rowBytes;
    const std::uint64_t most = std::uint64_t(m.maxSeq) * row;
    OPENVINO_ASSERT(bytes <= most, "Megakernel: ", bytes / row, " tokens exceed limits.max_seq ", m.maxSeq);
    const std::uint64_t capacity = std::min(most, std::max({bytes, in.second + in.second / 10, std::uint64_t(64)}));
    auto& device = m_package.device();
    void* buffer = device.allocate(static_cast<std::size_t>(capacity));
    std::memset(buffer, 0, static_cast<std::size_t>(capacity));
    try {
        writeSlot(m.arenas->inputs[i].slot, buffer);
    } catch (...) {
        device.release(buffer);
        throw;
    }
    if (in.first) {
        device.release(in.first);
    }
    in = {buffer, capacity};
}

bool ArenaContract::stateHolds(std::size_t pos, std::size_t ringHigh) const {
    return step_protocol::stateHolds(m_rings, m_flatStateWithoutRing, pos, ringHigh);
}

void ArenaContract::reset() {
    if (m_kv) {
        m_kv->zeroPages();
    }
    for (const auto& state : m_flatStates) {  // the page directories keep the pages they point at
        std::memset(state.first, 0, static_cast<std::size_t>(state.second));
    }
}

void ArenaContract::useLongRope(bool on) {
    const auto& m = m_package.manifest();
    for (const auto& p : m.arenas->pointers) {
        if (p.global == m.longRope->table) {
            writeSlot(p.slot, on ? m_package.longRopeTable() : m_package.global(p.global));
        }
    }
}

void ArenaContract::validate(std::size_t kernel, std::size_t n) const {
    OPENVINO_ASSERT(kernel < m_kernels.size() && n != 0, "Megakernel: no step of ", n, " tokens on kernel ", kernel);
}

void ArenaContract::prepare(std::size_t kernel, const StepInput& input, std::size_t n, std::size_t pos, bool wantLogits) {
    const auto& m = m_package.manifest();
    if (m_kv) {
        m_kv->ensure(pos + n);
    }
    const auto& slots = m.arenas->inputs;
    std::size_t row = 0;  // the next block of input.rows: Manifest::inputs is Arenas::inputs without input_ids
    for (std::size_t i = 0; i < slots.size(); ++i) {
        const bool ids = slots[i].port == kIdsPort;
        const auto* source = ids ? reinterpret_cast<const std::uint8_t*>(input.tokens) : input.rows.at(row++);
        OPENVINO_ASSERT(source != nullptr, "Megakernel: no rows of the model input ", slots[i].port);
        const std::uint64_t bytes = std::uint64_t(n) * slots[i].rowBytes;
        growInput(i, bytes);
        std::memcpy(m_inputs[i].first, source, static_cast<std::size_t>(bytes));
    }
    writeStep("position", static_cast<std::uint32_t>(pos));
    writeStep("n_tokens", static_cast<std::uint32_t>(n));
    writeStep("want_logits", wantLogits ? 1u : 0u);
    m_params = {m_package.bind(kernel), m_package.scratchArena(), m_state, m_io};
}

void ArenaContract::launch(std::size_t, GraphLaunch& launch) {
    launch.run(m_params);
}

void ArenaContract::armStatus(std::size_t) {
    const auto& m = m_package.manifest();
    step_protocol::armStatus(m, reinterpret_cast<std::uint32_t*>(m_io + m.arenas->io.at("status").offset));
}

void ArenaContract::verifyStatus(std::size_t kernel) const {
    const auto& m = m_package.manifest();
    step_protocol::verifyStatus(m,
                                reinterpret_cast<const std::uint32_t*>(m_io + m.arenas->io.at("status").offset),
                                m.kernels()[kernel]->name);
}

void ArenaContract::readLogits(std::size_t kernel, float* logits, std::size_t count) const {
    const auto& m = m_package.manifest();
    step_protocol::readLogits(m,
                              reinterpret_cast<const float*>(m_io + m.arenas->io.at("logits").offset),
                              logits,
                              count,
                              m.kernels()[kernel]->name);
}

}  // namespace intel_npu::megakernel
