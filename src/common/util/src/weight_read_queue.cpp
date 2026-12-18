// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/util/weight_read_queue.hpp"

#include <algorithm>
#include <condition_variable>
#include <deque>
#include <exception>
#include <iterator>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace ov::util {

namespace detail {
struct WeightReadState {
    std::mutex mutex;
    std::condition_variable done;
    size_t remaining = 0;
    std::exception_ptr error;
    bool canceled = false;
    uint64_t group = 0;
    std::weak_ptr<WeightReadQueue::Impl> queue;
};
}  // namespace detail

namespace {
struct Piece {
    char* dst;
    size_t bytes;
    size_t offset;
    std::shared_ptr<detail::WeightReadState> state;
};
}  // namespace

struct WeightReadQueue::Impl {
    Impl(const std::filesystem::path& path, const Options& opts) : reader(path, opts.mode), options(opts) {}

    void execute(const Piece& piece) {
        std::exception_ptr error;
        try {
            reader.read(piece.dst, piece.bytes, piece.offset);
        } catch (...) {
            error = std::current_exception();
        }
        bool finished = false;
        {
            std::lock_guard<std::mutex> lock(piece.state->mutex);
            if (error && !piece.state->error) {
                piece.state->error = error;
            }
            finished = --piece.state->remaining == 0;
        }
        if (finished) {
            piece.state->done.notify_all();
        }
    }

    // Runs the pieces of `state` that no I/O thread has started; returns when none is left queued
    void help(const std::shared_ptr<detail::WeightReadState>& state) {
        for (;;) {
            Piece piece;
            {
                std::lock_guard<std::mutex> lock(mutex);
                const auto take = [&](std::deque<Piece>& source) {
                    const auto it = std::find_if(source.begin(), source.end(), [&](const Piece& p) {
                        return p.state == state;
                    });
                    if (it == source.end()) {
                        return false;
                    }
                    piece = std::move(*it);
                    source.erase(it);
                    return true;
                };
                if (!take(urgent) && !take(normal)) {
                    return;
                }
            }
            execute(piece);
        }
    }

    // Drops the queued pieces `matches` selects; returns the number of requests that lost pieces
    template <typename Match>
    size_t cancel(const Match& matches) {
        std::vector<std::pair<std::shared_ptr<detail::WeightReadState>, size_t>> dropped;
        {
            std::lock_guard<std::mutex> lock(mutex);
            for (auto* source : {&urgent, &normal}) {
                auto kept = source->begin();
                for (auto it = source->begin(); it != source->end(); ++it) {
                    if (!matches(*it)) {
                        if (kept != it) {
                            *kept = std::move(*it);
                        }
                        ++kept;
                        continue;
                    }
                    const auto entry = std::find_if(dropped.begin(), dropped.end(), [&](const auto& d) {
                        return d.first == it->state;
                    });
                    if (entry == dropped.end()) {
                        dropped.emplace_back(it->state, 1);
                    } else {
                        ++entry->second;
                    }
                }
                source->erase(kept, source->end());
            }
        }
        for (const auto& [state, pieces] : dropped) {
            bool finished = false;
            {
                std::lock_guard<std::mutex> lock(state->mutex);
                state->canceled = true;
                state->remaining -= pieces;
                finished = state->remaining == 0;
            }
            if (finished) {
                state->done.notify_all();
            }
        }
        return dropped.size();
    }

    // Moves the queued pieces `matches` selects to the back of `priority`; returns the number of requests moved
    template <typename Match>
    size_t reprioritize(const Match& matches, Priority priority) {
        std::vector<const detail::WeightReadState*> moved;
        {
            std::lock_guard<std::mutex> lock(mutex);
            auto& target = priority == Priority::URGENT ? urgent : normal;
            auto& source = priority == Priority::URGENT ? normal : urgent;
            auto kept = source.begin();
            for (auto it = source.begin(); it != source.end(); ++it) {
                if (!matches(*it)) {
                    if (kept != it) {
                        *kept = std::move(*it);
                    }
                    ++kept;
                    continue;
                }
                if (std::find(moved.begin(), moved.end(), it->state.get()) == moved.end()) {
                    moved.push_back(it->state.get());
                }
                target.push_back(std::move(*it));
            }
            source.erase(kept, source.end());
        }
        if (!moved.empty()) {
            ready.notify_all();
        }
        return moved.size();
    }

    void run() {
        const size_t normal_limit = options.max_inflight - options.urgent_reserved;
        for (;;) {
            Piece piece;
            bool is_normal = false;
            {
                std::unique_lock<std::mutex> lock(mutex);
                ready.wait(lock, [&] {
                    return stop || !urgent.empty() || (!normal.empty() && running_normal < normal_limit);
                });
                if (!urgent.empty()) {
                    piece = std::move(urgent.front());
                    urgent.pop_front();
                } else if (!normal.empty() && (running_normal < normal_limit || stop)) {
                    piece = std::move(normal.front());
                    normal.pop_front();
                    is_normal = true;
                    ++running_normal;
                } else if (stop && normal.empty()) {
                    return;
                } else {
                    continue;
                }
            }
            if (is_normal) {
                execute(piece);
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    --running_normal;
                }
                ready.notify_one();
            } else {
                execute(piece);
            }
        }
    }

    void shutdown() noexcept {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        ready.notify_all();
        for (auto& thread : threads) {
            if (thread.joinable()) {
                thread.join();
            }
        }
    }

    WeightFileReader reader;
    Options options;
    std::mutex mutex;
    std::condition_variable ready;
    std::deque<Piece> urgent;
    std::deque<Piece> normal;
    size_t running_normal = 0;
    bool stop = false;
    std::vector<std::thread> threads;
};

WeightReadQueue::Handle::Handle(std::shared_ptr<detail::WeightReadState> state) : m_state(std::move(state)) {}

bool WeightReadQueue::Handle::ready() const {
    if (!m_state) {
        return true;
    }
    std::lock_guard<std::mutex> lock(m_state->mutex);
    return m_state->remaining == 0;
}

void WeightReadQueue::Handle::wait() const {
    if (!m_state) {
        return;
    }
    if (auto queue = m_state->queue.lock()) {
        queue->help(m_state);
    }
    std::unique_lock<std::mutex> lock(m_state->mutex);
    m_state->done.wait(lock, [this] {
        return m_state->remaining == 0;
    });
    if (m_state->error) {
        std::rethrow_exception(m_state->error);
    }
    if (m_state->canceled) {
        throw WeightReadCanceled("Weight read was cancelled");
    }
}

bool WeightReadQueue::Handle::cancel() const {
    const auto queue = m_state ? m_state->queue.lock() : nullptr;
    return queue && queue->cancel([this](const Piece& piece) {
        return piece.state == m_state;
    }) > 0;
}

bool WeightReadQueue::Handle::reprioritize(Priority priority) const {
    const auto queue = m_state ? m_state->queue.lock() : nullptr;
    return queue && queue->reprioritize(
                        [this](const Piece& piece) {
                            return piece.state == m_state;
                        },
                        priority) > 0;
}

WeightReadQueue::WeightReadQueue(const std::filesystem::path& path, const Options& options) {
    if (options.max_inflight == 0 || options.max_request_bytes == 0) {
        throw std::invalid_argument("WeightReadQueue needs non-zero max_inflight and max_request_bytes");
    }
    if (options.urgent_reserved >= options.max_inflight) {
        throw std::invalid_argument("WeightReadQueue urgent_reserved must be smaller than max_inflight");
    }
    m_impl = std::make_shared<Impl>(path, options);
    try {
        for (size_t i = 0; i < options.max_inflight; ++i) {
            m_impl->threads.emplace_back([impl = m_impl.get()] {
                impl->run();
            });
        }
    } catch (...) {
        m_impl->shutdown();
        throw;
    }
}

WeightReadQueue::~WeightReadQueue() {
    m_impl->shutdown();
}

size_t WeightReadQueue::size() const noexcept {
    return m_impl->reader.size();
}

size_t WeightReadQueue::in_place_capacity(size_t offset, size_t bytes) const noexcept {
    return m_impl->reader.in_place_capacity(offset, bytes);
}

WeightReadQueue::InPlace WeightReadQueue::submit_in_place(void* buffer,
                                                          size_t bytes,
                                                          size_t offset,
                                                          Priority priority,
                                                          uint64_t group) {
    const auto range = m_impl->reader.widened(offset, bytes, buffer);
    return {submit(buffer, range.bytes, range.offset, priority, group), range.prefix};
}

const WeightReadQueue::Options& WeightReadQueue::options() const noexcept {
    return m_impl->options;
}

WeightReadQueue::Handle WeightReadQueue::submit(void* dst,
                                                size_t bytes,
                                                size_t offset,
                                                Priority priority,
                                                uint64_t group) {
    const size_t file_size = m_impl->reader.size();
    if (offset > file_size || bytes > file_size - offset) {
        throw std::out_of_range("Weight read [" + std::to_string(offset) + ", +" + std::to_string(bytes) +
                                ") is outside file of " + std::to_string(file_size) + " bytes");
    }
    if (bytes == 0) {
        return {};
    }
    const size_t step = m_impl->options.max_request_bytes;
    const size_t end = offset + bytes;
    std::vector<Piece> pieces;
    auto state = std::make_shared<detail::WeightReadState>();
    state->queue = m_impl;
    state->group = group;
    for (size_t position = offset; position < end;) {
        // Larger requests are cut on multiples of the request size, keeping interior O_DIRECT pieces aligned.
        const size_t next = bytes <= step ? end : std::min(end, (position / step + 1) * step);
        pieces.push_back({static_cast<char*>(dst) + (position - offset), next - position, position, state});
        position = next;
    }
    state->remaining = pieces.size();
    const size_t count = pieces.size();
    {
        std::lock_guard<std::mutex> lock(m_impl->mutex);
        auto& target = priority == Priority::URGENT ? m_impl->urgent : m_impl->normal;
        std::move(pieces.begin(), pieces.end(), std::back_inserter(target));
    }
    for (size_t i = 0; i < std::min(count, m_impl->threads.size()); ++i) {
        m_impl->ready.notify_one();
    }
    return Handle(std::move(state));
}

size_t WeightReadQueue::cancel_group(uint64_t group) {
    if (group == no_group) {
        return 0;
    }
    return m_impl->cancel([group](const Piece& piece) {
        return piece.state->group == group;
    });
}

size_t WeightReadQueue::reprioritize_group(uint64_t group, Priority priority) {
    if (group == no_group) {
        return 0;
    }
    return m_impl->reprioritize(
        [group](const Piece& piece) {
            return piece.state->group == group;
        },
        priority);
}

std::shared_ptr<WeightReadQueue> WeightReadQueue::shared(const std::filesystem::path& path, const Options& options) {
    static std::mutex registry_mutex;
    static std::map<std::pair<std::filesystem::path, WeightFileReader::Mode>, std::weak_ptr<WeightReadQueue>> registry;
    std::lock_guard<std::mutex> lock(registry_mutex);
    auto& entry = registry[{std::filesystem::absolute(path).lexically_normal(), options.mode}];
    auto queue = entry.lock();
    if (!queue) {
        queue = std::make_shared<WeightReadQueue>(path, options);
        entry = queue;
    }
    return queue;
}

}  // namespace ov::util
