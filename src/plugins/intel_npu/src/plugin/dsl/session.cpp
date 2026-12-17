// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "dsl/session.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>

#include "openvino/core/except.hpp"
#include "openvino/core/type/float16.hpp"

namespace intel_npu::dsl {

namespace {

constexpr std::uint32_t kNotWritten = 0xFFFFFFFFu;

}  // namespace

Session::Session(std::shared_ptr<Package> package) : m_package(std::move(package)) {
    const auto& m = m_package->manifest();
    const Allocate alloc = [this](std::uint64_t bytes) {
        return allocate(bytes);
    };
    try {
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

        // The state of every layer, zero at the start: here the page directory of the KV cache.
        std::vector<std::vector<void*>> stateAt(m.layers.size(), std::vector<void*>(m.perLayer.size(), nullptr));
        const PerLayerDesc* paged = nullptr;
        for (std::size_t layer = 0; layer < m.layers.size(); ++layer) {
            for (const auto column : m.layerKinds[m.layers[layer]].perLayer) {
                if (m.perLayer[column].kind == PerLayerKind::State) {
                    stateAt[layer][column] = allocate(m.perLayer[column].bytes);
                    paged = m.perLayer[column].paged ? &m.perLayer[column] : paged;
                }
            }
        }
        if (paged) {
            m_kv = std::make_unique<KvPages>(
                alloc,
                [this](void* p) {
                    return m_package->device().deviceAddress(p);
                },
                paged->pages.page,
                paged->pages.maxPages,
                paged->pages.kBytes,
                paged->pages.vBytes);
            for (std::size_t layer = 0; layer < m.layers.size(); ++layer) {
                for (const auto column : m.layerKinds[m.layers[layer]].perLayer) {
                    if (m.perLayer[column].paged) {
                        m_kv->addLayer(static_cast<std::uint32_t*>(stateAt[layer][column]));
                    }
                }
            }
        }

        auto* table = buildLayerTable(*m_package, stateAt, alloc);
        m_decode.kernel = bindKernel(*m_package, m.decode, table, m_io, alloc);
        m_decode.compiled = m_package->decodeKernel();
        m_prefill.kernel = bindKernel(*m_package, m.prefill, table, m_io, alloc);
        m_prefill.compiled = m_package->prefillKernel();
        m_decode.launch = std::make_unique<GraphLaunch>(m_package->device(), m_decode.compiled);
        m_prefill.launch = std::make_unique<GraphLaunch>(m_package->device(), m_prefill.compiled);
    } catch (...) {
        m_decode.launch.reset();
        m_prefill.launch.reset();
        m_kv.reset();
        for (auto it = m_allocations.rbegin(); it != m_allocations.rend(); ++it) {
            m_package->device().release(*it);
        }
        throw;
    }
}

Session::~Session() {
    m_decode.launch.reset();
    m_prefill.launch.reset();
    m_kv.reset();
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
                    "DSL: seek to ",
                    pos,
                    ": the session is at ",
                    m_position,
                    " (a seek only goes back)");
    m_position = pos;
}

void Session::reset() {
    OPENVINO_ASSERT(!m_failed && !m_package->unsafe().load(), "DSL: cannot reset a session after a device error");
    if (m_kv) {
        m_kv->zeroPages();
    }
    m_position = 0;
}

void Session::check(const std::uint32_t* tokens, std::size_t n, std::size_t pos) const {
    const auto& m = manifest();
    OPENVINO_ASSERT(!m_failed && !m_package->unsafe().load(),
                    "DSL: the session is poisoned by an earlier device error; create a new request");
    OPENVINO_ASSERT(tokens != nullptr && n != 0, "DSL: no tokens");
    OPENVINO_ASSERT(pos == m_position && pos <= m.maxSeq && n <= m.maxSeq - pos,
                    "DSL: position ",
                    pos,
                    " + ",
                    n,
                    " tokens: expected position ",
                    m_position,
                    " and at most ",
                    m.maxSeq,
                    " positions");
    for (std::size_t i = 0; i < n; ++i) {
        OPENVINO_ASSERT(tokens[i] < m.vocab, "DSL: token ", tokens[i], " is outside the vocabulary");
    }
}

void Session::fill(const std::uint32_t* tokens, std::size_t n, std::size_t pos) {
    check(tokens, n, pos);
    evaluate(tokens, n, pos, nullptr);
}

void Session::eval(const std::uint32_t* tokens, std::size_t n, std::size_t pos, float* logits) {
    check(tokens, n, pos);
    OPENVINO_ASSERT(logits != nullptr, "DSL: no logits buffer");
    evaluate(tokens, n, pos, logits);
}

void Session::evaluate(const std::uint32_t* tokens, std::size_t n, std::size_t pos, float* logits) {
    Call& call = n == 1 ? m_decode : m_prefill;
    const auto* ids = call.kernel.desc->ioBind("tokens");
    OPENVINO_ASSERT(ids == nullptr || n <= ids->bytes / 4,
                    "DSL: ",
                    n,
                    " tokens exceed the token buffer of the ",
                    call.kernel.desc->name,
                    " kernel");
    if (m_kv) {
        m_kv->ensure(pos + n);
    }
    if (ids) {
        std::memcpy(m_io.at("tokens"), tokens, n * sizeof(*tokens));
    }
    call.kernel.set("position", static_cast<std::uint32_t>(pos));
    call.kernel.set("token", tokens[0]);
    call.kernel.set("n_tokens", static_cast<std::uint32_t>(n));
    call.kernel.set("want_logits", logits ? 1u : 0u);
    run(call);
    try {
        if (logits) {
            publishLogits(logits);
        }
    } catch (...) {
        m_failed = true;  // the state has moved on on the device
        throw;
    }
    m_position = pos + n;
}

void Session::run(Call& call) {
    const auto& m = manifest();
    const std::uint32_t stride = m.statusSlotBytes / 4;
    std::lock_guard<std::mutex> lock(m_package->launchMutex());  // the scratch is shared by all sessions
    OPENVINO_ASSERT(!m_package->unsafe().load(),
                    "DSL: a launch on this device ended with its completion unknown; create a new request");
    for (std::uint32_t w = 0; w < m.workers; ++w) {
        call.kernel.status[w * stride] = kNotWritten;
        call.kernel.status[w * stride + 2] = kNotWritten;
    }
    try {
        call.launch->run(call.kernel.params);
    } catch (...) {
        m_package->unsafe().store(true);  // queued or not, the launch may still be running
        m_failed = true;
        throw;
    }
    for (std::uint32_t w = 0; w < m.workers; ++w) {
        const std::uint32_t* s = call.kernel.status + w * stride;
        if (s[0] != m.statusOk) {
            m_failed = true;
            OPENVINO_THROW("DSL: ", call.kernel.desc->name, ": SHAVE ", w, " status ", s[0], " detail ", s[1]);
        }
    }
}

void Session::publishLogits(float* logits) {
    const auto& m = manifest();
    const auto* io = m_decode.kernel.desc->ioBind("logits");
    const void* src = m_io.at("logits");
    const std::size_t rows = m.logitsRows;
    if (io->dtype == "f16") {
        const auto* half = static_cast<const std::uint16_t*>(src);
        for (std::size_t i = 0; i < rows; ++i) {
            logits[i] = static_cast<float>(ov::float16::from_bits(half[i]));
        }
    } else {
        std::memcpy(logits, src, rows * sizeof(float));
    }
    for (std::size_t i = 0; i < rows; ++i) {
        OPENVINO_ASSERT(std::isfinite(logits[i]), "DSL: nonfinite logit at index ", i);
    }
}

}  // namespace intel_npu::dsl
