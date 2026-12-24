// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

/**
 * @brief Private collective contract between the orchestrator of model-parallel ranks (the MP plugin or an
 * external harness) and the device plugin that runs the collectives.
 *
 * Backend-neutral: no device types and no backend vocabulary. A backend is an opaque name the device plugin
 * defines and resolves; the only name defined here is "AUTO". Payload bodies are opaque bytes; only their common
 * header is defined here.
 *
 * @file openvino/runtime/mp/collective_contract.hpp
 */
#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <ostream>
#include <string>
#include <vector>

#include "openvino/core/except.hpp"
#include "openvino/runtime/attention_cache.hpp"
#include "openvino/runtime/common.hpp"
#include "openvino/runtime/properties.hpp"

namespace ov {
namespace mp {

/// The setup payload: what one rank publishes at setup, a PayloadHeader followed by a backend-specific body. Owned
/// bytes without pointers or handles, so that an exchange could carry them between processes; a backend may still
/// require all ranks in one process. Tensor data never goes through the exchange.
using Payload = std::vector<std::byte>;

/// The only backend name the contract defines; the device plugin resolves it to one of its own names.
inline constexpr const char* auto_backend = "AUTO";

/**
 * @brief One rank's endpoint of a collective group: a two-phase all-gather of setup payloads, used at setup only.
 *
 * Every rank calls publish() and collect() alternately, the same number of times and in the same order.
 * publish() never blocks; collect() returns the payloads of all ranks for the round this rank published last,
 * indexed by rank, once every rank has published it, and throws on timeout. publish({}) followed by collect()
 * acts as a barrier.
 */
struct IExchange {
    virtual ~IExchange() = default;
    virtual uint32_t rank() const = 0;
    virtual uint32_t world_size() const = 0;
    virtual void publish(const Payload& local) = 0;
    virtual std::vector<Payload> collect() = 0;
};

/// Reference IExchange for ranks that are threads of one process.
class OPENVINO_RUNTIME_API InProcessExchange {
public:
    /// One shared group state and one endpoint per rank. A zero timeout waits indefinitely.
    static std::vector<std::shared_ptr<IExchange>> create_group(uint32_t world_size, std::chrono::milliseconds timeout);
};

/// Configuration of one collective group on one rank.
struct CollectiveGroup {
    std::shared_ptr<IExchange> exchange;  ///< this rank's endpoint of the group
    std::string backend = auto_backend;   ///< passed through unchanged from the user or harness
};

inline std::ostream& operator<<(std::ostream& os, const CollectiveGroup& group) {
    os << "{backend:" << group.backend;
    if (group.exchange) {
        os << ",rank:" << group.exchange->rank() << '/' << group.exchange->world_size();
    }
    return os << '}';
}

/**
 * @brief Common header of every exchanged payload (fixed size, little-endian).
 *
 * Carries the backend name the device plugin resolved ("AUTO" never appears here). Receivers validate the headers
 * of all ranks -- same magic, same resolved backend, a known and equal version -- before parsing the body.
 */
struct PayloadHeader {
    uint32_t magic = 0x504D564F;     // "OVMP"
    std::array<char, 32> backend{};  // resolved backend name, NUL-padded (at most 31 characters)
    uint32_t version = 0;            // version of the backend-specific body
};
static_assert(sizeof(PayloadHeader) == 40, "PayloadHeader is exchanged as raw bytes and must keep its layout");

namespace internal {

// ---- create_context() parameters ----

/// The device group: the rank devices in rank order, e.g. {"GPU.0", ..., "GPU.N-1"}.
static constexpr ov::Property<std::vector<std::string>> device_group{"MP_DEVICE_GROUP"};

/// group_id -> this rank's configuration of that group. Never serialized.
static constexpr ov::Property<std::map<uint32_t, CollectiveGroup>> groups{"MP_GROUPS"};

/// Number of channels of the communicator (default 1): one per stream of the models bound to the context.
static constexpr ov::Property<uint32_t> channels{"MP_CHANNELS"};

/// Optional fixed size of the staging buffer of each channel; larger payloads are chunked.
static constexpr ov::Property<uint64_t> communication_buffer_size{"MP_COMMUNICATION_BUFFER_SIZE"};

/// Timeout of the setup rendezvous, the per-call rendezvous, and of collectives that do not complete.
static constexpr ov::Property<int64_t> communication_timeout_ms{"MP_COMMUNICATION_TIMEOUT_MS"};

// ---- compile_model() / import_model() config ----

/// Optional, default 0: stream s of the compiled model uses channel channel_base + s.
static constexpr ov::Property<uint32_t> channel_base{"MP_CHANNEL_BASE"};

// ---- Queries, arguments: device_group[, communication_backend] ----

/// Backend names the device plugin supports for the device group, in the order "AUTO" prefers them.
static constexpr ov::Property<std::vector<std::string>, ov::PropertyMutability::RO> communication_backends{"MP_COMMUNICATION_BACKENDS"};

/// Empty if the device group is supported with the backend, otherwise the reason. Does not throw for an
/// unsupported group.
static constexpr ov::Property<std::string, ov::PropertyMutability::RO> communication_support{"MP_COMMUNICATION_SUPPORT"};

/// Argument of the support query (default "AUTO").
static constexpr ov::Property<std::string> communication_backend{"MP_COMMUNICATION_BACKEND"};

/// Memory of one device, in bytes.
struct DeviceMemory {
    uint64_t total = 0;           ///< device memory
    uint64_t used = 0;            ///< in use by every context on the device, the MP contexts included
    uint64_t max_allocation = 0;  ///< largest single allocation
};

/// Memory of the device named by the argument ov::device::id: what the MP plugin sizes the caches it
/// manages against.
static constexpr ov::Property<DeviceMemory, ov::PropertyMutability::RO> device_memory{"MP_DEVICE_MEMORY"};

// ---- Compiled-model queries ----

/// The caches of a compiled rank model that the orchestrator allocates, empty if there are none. Every tensor is
/// an input of the model, named, typed and shaped as that input reports; dimension 0 counts blocks and, in a
/// KEY_VALUE group, dimension 1 the KV heads. block_size is the tokens per block the device uses,
/// block_size_in_bytes one block of all tensors of the group on this rank.
static constexpr ov::Property<std::vector<ov::AttentionCache::GroupInfo>, ov::PropertyMutability::RO> cache_groups{
    "MP_CACHE_GROUPS"};

}  // namespace internal
}  // namespace mp
}  // namespace ov
