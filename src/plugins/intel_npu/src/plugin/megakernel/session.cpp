// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "megakernel/session.hpp"

#include <algorithm>
#include <cstring>
#include <mutex>

#include "openvino/core/except.hpp"

namespace intel_npu::megakernel {

Session::Session(std::shared_ptr<Package> package) : m_package(std::move(package)) {
    try {
        m_contract = std::make_unique<TableContract>(*m_package, [this](std::uint64_t bytes) {
            return allocate(bytes);
        });
        for (std::size_t k = 0; k < m_contract->kernelCount(); ++k) {
            m_launches.push_back(m_contract->kernel(k).compiled->createLaunch());
        }
    } catch (...) {
        m_launches.clear();
        m_contract.reset();
        for (auto it = m_allocations.rbegin(); it != m_allocations.rend(); ++it) {
            m_package->device().release(*it);
        }
        throw;
    }
}

Session::~Session() {
    m_launches.clear();
    m_contract.reset();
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
    if (manifest().longRope) {
        m_history.resize(pos);
    }
}

void Session::reset() {
    OPENVINO_ASSERT(!m_failed && !m_package->unsafe().load(),
                    "Megakernel: cannot reset a session after a device error");
    m_contract->reset();
    m_position = 0;
    m_ringHigh = 0;
    if (manifest().longRope) {
        m_longRope = false;
        m_history.clear();
        m_contract->useLongRope(false);
    }
}

void Session::expectLength(std::size_t end) {
    const auto& lr = manifest().longRope;
    if (lr && !m_longRope && end > lr->from) {
        enterLongRope();
    }
}

void Session::enterLongRope() {
    OPENVINO_ASSERT(!m_failed && !m_package->unsafe().load(),
                    "Megakernel: the session is poisoned by an earlier device error; create a new request");
    m_longRope = true;
    m_contract->useLongRope(true);
    // The tokens held were cached with the short table: run them again, from position 0, state only.
    const std::size_t chunk = m_contract->maxStepTokens();
    for (std::size_t first = 0; first < m_position; first += chunk) {
        const std::size_t count = std::min(chunk, m_position - first);
        run(m_contract->prepare(StepInput(m_history.data() + first), count, first, false));
    }
}

void Session::check(const StepInput& input, std::size_t n, std::size_t pos) const {
    const auto& m = manifest();
    OPENVINO_ASSERT(!m_failed && !m_package->unsafe().load(),
                    "Megakernel: the session is poisoned by an earlier device error; create a new request");
    OPENVINO_ASSERT((m.embedWidth != 0 ? input.embeds != nullptr : input.tokens != nullptr) && n != 0,
                    "Megakernel: no tokens");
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
    for (std::size_t i = 0; m.embedWidth == 0 && i < n; ++i) {
        OPENVINO_ASSERT(input.tokens[i] < m.vocab, "Megakernel: token ", input.tokens[i], " is outside the vocabulary");
    }
    m_contract->validate(n);
}

void Session::fill(const StepInput& input, std::size_t n, std::size_t pos) {
    check(input, n, pos);
    evaluate(input, n, pos, nullptr, 0);
}

void Session::eval(const StepInput& input, std::size_t n, std::size_t pos, float* logits, std::size_t count) {
    check(input, n, pos);
    OPENVINO_ASSERT(logits != nullptr, "Megakernel: no logits buffer");
    if (n > 1 && m_contract->prefillKvOnly()) {
        evaluate(input, n - 1, pos, nullptr, 0);
        evaluate(input.from(n - 1, manifest().embedWidth), 1, pos + n - 1, logits, count);
        return;
    }
    evaluate(input, n, pos, logits, count);
}

void Session::evaluate(const StepInput& input, std::size_t n, std::size_t pos, float* logits, std::size_t count) {
    expectLength(pos + n);
    const std::size_t kernel = m_contract->prepare(input, n, pos, logits != nullptr);
    m_ringHigh = std::max(m_ringHigh, pos + n);  // before the launch: a failed launch may have written too
    run(kernel);
    if (logits) {
        try {
            m_contract->readLogits(kernel, logits, count);
        } catch (...) {
            m_failed = true;  // the state has moved on on the device
            throw;
        }
    }
    m_position = pos + n;
    if (manifest().longRope) {
        m_history.insert(m_history.end(), input.tokens, input.tokens + n);
    }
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
