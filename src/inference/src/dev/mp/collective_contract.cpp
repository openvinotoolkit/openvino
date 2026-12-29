// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/runtime/mp/collective_contract.hpp"

#include <condition_variable>
#include <map>
#include <mutex>

namespace ov::mp {
namespace {

struct InProcessGroupState {
    std::mutex mutex;
    std::condition_variable cv;
    uint32_t world_size = 0;
    std::chrono::milliseconds timeout{0};
    struct Round {
        std::vector<Payload> payloads;  // indexed by rank
        uint32_t published = 0;
        uint32_t collected = 0;
    };
    std::map<uint64_t, Round> rounds;  // rounds in flight; erased once every rank has collected
};

class InProcessEndpoint final : public IExchange {
public:
    InProcessEndpoint(std::shared_ptr<InProcessGroupState> state, uint32_t rank)
        : m_state(std::move(state)),
          m_rank(rank) {}

    uint32_t rank() const override {
        return m_rank;
    }

    uint32_t world_size() const override {
        return m_state->world_size;
    }

    void publish(const Payload& local) override {
        OPENVINO_ASSERT(!m_published, "[MP] exchange: rank ", m_rank, " published twice without collecting");
        auto& s = *m_state;
        std::lock_guard<std::mutex> lock(s.mutex);
        auto& round = s.rounds[m_round];
        if (round.payloads.empty()) {
            round.payloads.resize(s.world_size);
        }
        round.payloads[m_rank] = local;
        if (++round.published == s.world_size) {
            s.cv.notify_all();
        }
        m_published = true;
    }

    std::vector<Payload> collect() override {
        OPENVINO_ASSERT(m_published, "[MP] exchange: rank ", m_rank, " collects without having published");
        auto& s = *m_state;
        std::unique_lock<std::mutex> lock(s.mutex);
        // std::map references stay valid while other ranks add later rounds.
        auto& round = s.rounds[m_round];
        const auto all_published = [&] {
            return round.published == s.world_size;
        };
        if (s.timeout.count() == 0) {
            s.cv.wait(lock, all_published);
        } else {
            OPENVINO_ASSERT(s.cv.wait_for(lock, s.timeout, all_published),
                            "[MP] exchange timed out after ",
                            s.timeout.count(),
                            " ms: ",
                            round.published,
                            " of ",
                            s.world_size,
                            " ranks published");
        }
        std::vector<Payload> result = round.payloads;
        if (++round.collected == s.world_size) {
            s.rounds.erase(m_round);
        }
        ++m_round;
        m_published = false;
        return result;
    }

private:
    std::shared_ptr<InProcessGroupState> m_state;
    uint32_t m_rank = 0;
    uint64_t m_round = 0;
    bool m_published = false;
};

}  // namespace

std::vector<std::shared_ptr<IExchange>> InProcessExchange::create_group(uint32_t world_size,
                                                                        std::chrono::milliseconds timeout) {
    OPENVINO_ASSERT(world_size >= 1, "[MP] exchange: world size must be positive, got ", world_size);
    OPENVINO_ASSERT(timeout.count() >= 0, "[MP] exchange: timeout must not be negative");
    auto state = std::make_shared<InProcessGroupState>();
    state->world_size = world_size;
    state->timeout = timeout;
    std::vector<std::shared_ptr<IExchange>> endpoints;
    endpoints.reserve(world_size);
    for (uint32_t rank = 0; rank < world_size; ++rank) {
        endpoints.push_back(std::make_shared<InProcessEndpoint>(state, rank));
    }
    return endpoints;
}

}  // namespace ov::mp
