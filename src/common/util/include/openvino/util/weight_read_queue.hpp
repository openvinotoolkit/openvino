// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

/**
 * @brief A header file for a bounded queue of concurrent weights-file reads.
 * @file weight_read_queue.hpp
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <stdexcept>

#include "openvino/util/weight_file_reader.hpp"

namespace ov::util {

namespace detail {
struct WeightReadState;
}  // namespace detail

/** @brief Thrown by WeightReadQueue::Handle::wait() for a read that was cancelled before all of it was read. */
class WeightReadCanceled : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/**
 * @brief Runs reads from one weights file concurrently into caller-owned host memory.
 *
 * The queue owns read concurrency: a request is split into pieces of at most Options::max_request_bytes
 * and at most Options::max_inflight pieces are read at once. URGENT pieces are dispatched before NORMAL ones,
 * and Options::urgent_reserved of the reads in flight are kept free of NORMAL pieces for them.
 * Pieces that have not started can be cancelled or moved to the other priority, per request or per group.
 * Copying the data to device memory is left to the caller.
 */
class WeightReadQueue {
public:
    enum class Priority { URGENT, NORMAL };

    /** @brief Requests submitted with group 0 belong to no group. */
    static constexpr uint64_t no_group = 0;

    struct Options {
        WeightFileReader::Mode mode = WeightFileReader::Mode::BUFFERED;
        size_t max_inflight = 8;             ///< Reads in flight, one I/O thread each.
        size_t max_request_bytes = 1 << 20;  ///< Larger requests are split on multiples of this file offset.
        size_t urgent_reserved = 0;          ///< Reads in flight that NORMAL pieces may not use.
    };

    /** @brief Completion of one submitted read. A default-constructed handle is already complete. */
    class Handle {
    public:
        Handle() = default;

        /** @brief Whether every piece of the read has finished. */
        bool ready() const;

        /**
         * @brief Blocks until every piece has finished; rethrows the first read error.
         *
         * Pieces no I/O thread has started yet are read on the calling thread instead of waiting for one.
         * @throws WeightReadCanceled If the read was cancelled; its destination is no longer written once this returns.
         */
        void wait() const;

        /**
         * @brief Drops the pieces of the read that have not started; pieces being read still finish.
         * @return Whether any piece was dropped, in which case wait() throws WeightReadCanceled.
         */
        bool cancel() const;

        /**
         * @brief Moves the pieces of the read that have not started to @p priority, after the pieces already there.
         * @return Whether any piece was moved.
         */
        bool reprioritize(Priority priority) const;

    private:
        friend class WeightReadQueue;
        explicit Handle(std::shared_ptr<detail::WeightReadState> state);
        std::shared_ptr<detail::WeightReadState> m_state;
    };

    /**
     * @throws std::invalid_argument If max_inflight or max_request_bytes is zero, or urgent_reserved leaves no
     *                               capacity for NORMAL pieces.
     * @throws std::runtime_error    If the file cannot be opened in the requested mode.
     */
    WeightReadQueue(const std::filesystem::path& path, const Options& options);

    /** @brief Finishes every submitted read before returning. */
    ~WeightReadQueue();

    WeightReadQueue(const WeightReadQueue&) = delete;
    WeightReadQueue& operator=(const WeightReadQueue&) = delete;

    size_t size() const noexcept;
    const Options& options() const noexcept;

    /** @brief WeightFileReader::in_place_capacity() of the file this queue reads. */
    size_t in_place_capacity(size_t offset, size_t bytes) const noexcept;

    struct InPlace {
        Handle handle;
        size_t prefix;  ///< Where the bytes asked for start in the buffer.
    };

    /**
     * @brief Queues WeightFileReader::read_in_place() of @p bytes at @p offset into @p buffer.
     *
     * @p buffer, of at least in_place_capacity() bytes, must stay valid until the handle completes.
     * @throws std::out_of_range If the range lies outside the file.
     */
    InPlace submit_in_place(void* buffer,
                            size_t bytes,
                            size_t offset,
                            Priority priority = Priority::NORMAL,
                            uint64_t group = no_group);

    /**
     * @brief Queues a read of @p bytes at file offset @p offset into @p dst.
     *
     * @p dst must stay valid until the returned handle completes. A non-zero @p group lets
     * cancel_group() and reprioritize_group() address the request together with the others of the group.
     * @throws std::out_of_range If the range lies outside the file.
     */
    Handle submit(void* dst,
                  size_t bytes,
                  size_t offset,
                  Priority priority = Priority::NORMAL,
                  uint64_t group = no_group);

    /**
     * @brief Handle::cancel() for every request of @p group.
     * @return The number of requests that had pieces dropped.
     */
    size_t cancel_group(uint64_t group);

    /**
     * @brief Handle::reprioritize() for every request of @p group.
     * @return The number of requests that had pieces moved.
     */
    size_t reprioritize_group(uint64_t group, Priority priority);

    /**
     * @brief Returns the queue shared by every caller reading @p path in the same mode.
     *
     * The first caller's limits apply while the queue is alive, so concurrency stays bounded per file.
     */
    static std::shared_ptr<WeightReadQueue> shared(const std::filesystem::path& path, const Options& options);

private:
    friend struct detail::WeightReadState;
    struct Impl;
    std::shared_ptr<Impl> m_impl;
};

}  // namespace ov::util
