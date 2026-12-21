// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "megakernel/session.hpp"

#include <algorithm>
#include <cstring>
#include <mutex>

#include "megakernel/contracts/arena/arena_contract.hpp"
#include "megakernel/contracts/per_buffer/per_buffer_contract.hpp"
#include "openvino/core/except.hpp"

namespace intel_npu::megakernel {

Session::Session(std::shared_ptr<Package> package) : m_package(std::move(package)), m_longRope(m_package->manifest()) {
    try {
        const auto allocateZeroed = [this](std::uint64_t bytes) {
            return allocate(bytes);
        };
        if (m_package->manifest().version == 3) {
            m_contract = std::make_unique<ArenaContract>(*m_package, allocateZeroed);
        } else {
            m_contract = std::make_unique<PerBufferContract>(*m_package, allocateZeroed);
        }
        for (std::size_t k = 0; k < m_contract->kernelCount(); ++k) {
            m_launches.push_back(m_contract->compiled(k)->createLaunch());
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
    m_longRope.truncate(pos);
}

void Session::reset() {
    OPENVINO_ASSERT(!m_failed && !m_package->unsafe().load(),
                    "Megakernel: cannot reset a session after a device error");
    m_contract->reset();
    m_position = 0;
    m_ringHigh = 0;
    if (m_longRope.enabled()) {
        m_longRope.reset();
        m_contract->useLongRope(false);
    }
}

void Session::expectLength(std::size_t end) {
    if (m_longRope.needsSwitch(end)) {
        enterLongRope();
    }
}

void Session::enterLongRope() {
    ensureUsable();
    m_longRope.enter();
    m_contract->useLongRope(true);
    if (m_position != 0) {  // the tokens held were cached with the short table: run them again, state only
        const std::size_t kernel = pickKernel(manifest(), m_position, 0);
        m_contract->prepare(kernel, StepInput(m_longRope.tokens()), m_position, 0, false);
        run(kernel);
    }
}

void Session::process(const StepInput& input, std::size_t n, std::size_t pos0, float* logits, std::size_t count) {
    if (pos0 != m_position) {
        OPENVINO_ASSERT(pos0 < m_position && canRewindTo(pos0),
                        "Megakernel: the request continues at position ",
                        pos0,
                        " but the KV cache holds ",
                        m_position,
                        " and cannot be rewound to it");
        seek(pos0);
    }
    expectLength(pos0 + n);  // before the first launch: the long table applies from position 0
    eval(input, n, pos0, logits, count);
}

void Session::ensureUsable() const {
    OPENVINO_ASSERT(!m_failed && !m_package->unsafe().load(),
                    "Megakernel: the session is poisoned by an earlier device error; create a new request");
}

void Session::check(const StepInput& input, std::size_t n, std::size_t pos) const {
    const auto& m = manifest();
    ensureUsable();
    OPENVINO_ASSERT((!m.hasIds || input.tokens != nullptr) && n != 0, "Megakernel: no tokens");
    OPENVINO_ASSERT(input.rows.size() == m.inputs.size() && std::none_of(input.rows.begin(),
                                                                         input.rows.end(),
                                                                         [](const std::uint8_t* r) {
                                                                             return r == nullptr;
                                                                         }),
                    "Megakernel: the step has ",
                    input.rows.size(),
                    " model inputs, the package takes ",
                    m.inputs.size());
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
    for (std::size_t i = 0; m.hasIds && i < n; ++i) {
        OPENVINO_ASSERT(input.tokens[i] < m.modelVocab,
                        "Megakernel: token ",
                        input.tokens[i],
                        " is outside the vocabulary");
    }
    m_contract->validate(pickKernel(m, n, pos), n);
}

void Session::eval(const StepInput& input, std::size_t n, std::size_t pos, float* logits, std::size_t count) {
    check(input, n, pos);
    OPENVINO_ASSERT(logits != nullptr, "Megakernel: no logits buffer");
    if (n > 1 &&
        manifest().prefillKvOnly) {  // the prefill kernel returns no logits: the last token goes through decode
        launch(input, n - 1, pos, nullptr, 0);
        launch(input.from(n - 1, manifest()), 1, pos + n - 1, logits, count);
        return;
    }
    launch(input, n, pos, logits, count);
}

void Session::launch(const StepInput& input, std::size_t n, std::size_t pos, float* logits, std::size_t count) {
    expectLength(pos + n);
    const std::size_t kernel = pickKernel(manifest(), n, pos);
    m_contract->prepare(kernel, input, n, pos, logits != nullptr);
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
    m_longRope.append(input.tokens, n);
}

void Session::run(std::size_t kernel) {
    std::lock_guard<std::mutex> lock(m_package->launchMutex());  // the scratch is shared by all sessions
    OPENVINO_ASSERT(!m_package->unsafe().load(),
                    "Megakernel: a launch on this device ended with its completion unknown; create a new request");
    m_contract->armStatus(kernel);
    try {
        m_contract->launch(kernel, *m_launches[kernel]);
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
