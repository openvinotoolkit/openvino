// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "megakernel/session.hpp"

#include <cstring>
#include <mutex>

#include "openvino/core/except.hpp"

namespace intel_npu::megakernel {

Session::Session(std::shared_ptr<Package> package) : m_package(std::move(package)) {
    const auto& m = m_package->manifest();
    const Allocate alloc = [this](std::uint64_t bytes) {
        return allocate(bytes);
    };
    try {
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
                alloc,
                [this](void* p) {
                    return m_package->device().deviceAddress(p);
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

        m_contract = std::make_unique<TableContract>(*m_package, stateAt, alloc);
        for (std::size_t k = 0; k < m_contract->kernelCount(); ++k) {
            m_launches.push_back(m_contract->kernel(k).compiled->createLaunch());
        }
    } catch (...) {
        m_launches.clear();
        m_kv.reset();
        m_directory.reset();
        for (auto it = m_allocations.rbegin(); it != m_allocations.rend(); ++it) {
            m_package->device().release(*it);
        }
        throw;
    }
}

Session::~Session() {
    m_launches.clear();
    m_kv.reset();
    m_directory.reset();
    for (auto it = m_allocations.rbegin(); it != m_allocations.rend(); ++it) {
        try {
            m_package->device().release(*it);
        } catch (...) {
        }
    }
}

void* Session::allocate(std::uint64_t bytes) {
    void* p = m_package->device().allocate(static_cast<std::size_t>(bytes));
    m_allocations.push_back(p);
    std::memset(p, 0, static_cast<std::size_t>(bytes));
    return p;
}

void Session::seek(std::size_t pos) {
    OPENVINO_ASSERT(pos <= m_position,
                    "Megakernel: seek to ",
                    pos,
                    ": the session is at ",
                    m_position,
                    " (a seek only goes back)");
    OPENVINO_ASSERT(canRewindTo(pos), "Megakernel: seek to ", pos, ": the state of this model cannot be rewound");
    m_position = pos;
}

void Session::reset() {
    OPENVINO_ASSERT(!m_failed && !m_package->unsafe().load(), "Megakernel: cannot reset a session after a device error");
    if (m_kv) {
        m_kv->zeroPages();
    }
    m_position = 0;
}

void Session::check(const std::uint32_t* tokens, std::size_t n, std::size_t pos) const {
    const auto& m = manifest();
    OPENVINO_ASSERT(!m_failed && !m_package->unsafe().load(),
                    "Megakernel: the session is poisoned by an earlier device error; create a new request");
    OPENVINO_ASSERT(tokens != nullptr && n != 0, "Megakernel: no tokens");
    OPENVINO_ASSERT(pos == m_position && pos <= m.maxSeq && n <= m.maxSeq - pos,
                    "Megakernel: position ",
                    pos,
                    " + ",
                    n,
                    " tokens: expected position ",
                    m_position,
                    " and at most ",
                    m.maxSeq,
                    " positions");
    for (std::size_t i = 0; i < n; ++i) {
        OPENVINO_ASSERT(tokens[i] < m.vocab, "Megakernel: token ", tokens[i], " is outside the vocabulary");
    }
    m_contract->validate(n);
}

void Session::fill(const std::uint32_t* tokens, std::size_t n, std::size_t pos) {
    check(tokens, n, pos);
    evaluate(tokens, n, pos, nullptr);
}

void Session::eval(const std::uint32_t* tokens, std::size_t n, std::size_t pos, float* logits) {
    check(tokens, n, pos);
    OPENVINO_ASSERT(logits != nullptr, "Megakernel: no logits buffer");
    evaluate(tokens, n, pos, logits);
}

void Session::evaluate(const std::uint32_t* tokens, std::size_t n, std::size_t pos, float* logits) {
    if (m_kv) {
        m_kv->ensure(pos + n);
    }
    const std::size_t kernel = m_contract->prepare(tokens, n, pos, logits != nullptr);
    run(kernel);
    if (logits) {
        try {
            m_contract->readLogits(logits);
        } catch (...) {
            m_failed = true;  // the state has moved on on the device
            throw;
        }
    }
    m_position = pos + n;
}

void Session::run(std::size_t kernel) {
    std::lock_guard<std::mutex> lock(m_package->launchMutex());  // the scratch is shared by all sessions
    OPENVINO_ASSERT(!m_package->unsafe().load(),
                    "Megakernel: a launch on this device ended with its completion unknown; create a new request");
    m_contract->armStatus(kernel);
    try {
        m_launches[kernel]->run(m_contract->kernel(kernel).params);
    } catch (...) {
        m_package->unsafe().store(true);  // queued or not, the launch may still be running
        m_failed = true;
        throw;
    }
    try {
        m_contract->verifyStatus(kernel);
    } catch (...) {
        m_failed = true;
        throw;
    }
}

}  // namespace intel_npu::megakernel
