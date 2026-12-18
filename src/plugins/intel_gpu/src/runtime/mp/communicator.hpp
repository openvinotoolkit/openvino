// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "intel_gpu/runtime/device.hpp"

namespace cldnn {
class engine;
}  // namespace cldnn

namespace cldnn::mp {

/// A collective of a model, as far as binding it to a communicator is concerned.
struct CollectiveUse {
    std::string name;
    uint64_t collective_id = 0;
    uint32_t rank = 0;
    uint32_t world_size = 0;
};

/// One rank's end of its group on one channel, whatever backend runs it. A network bound to a
/// collective context holds one; the collective impls chosen for the same backend run over it.
class Channel {
public:
    virtual ~Channel() = default;

    virtual uint32_t rank() const = 0;
    /// Throws if the group has failed: whatever the devices produced since may be garbage.
    virtual void throw_if_aborted() const = 0;
    /// Fails the whole group, so that no peer waits for this rank until its timeout.
    virtual void abort(const std::string& reason) const = 0;
};

/// The communicator of one rank, owned by that rank's remote context.
class Communicator {
public:
    virtual ~Communicator() = default;

    /// The resolved communication backend.
    virtual std::string_view backend() const = 0;
    /// Whether the backend's collectives rely on the model's queue running in submission order.
    virtual bool requires_in_order_queue() const = 0;
    /// The device this rank's context runs on.
    virtual device::ptr rank_device() const = 0;
    /// The engine of this rank's context, built on rank_device(); the collectives allocate or count their memory
    /// through it. Before the first bind.
    virtual void set_rank_engine(std::weak_ptr<engine> engine) = 0;
    /// Binds a model's collectives to channel `channel`; null for a model without collectives. Must not wait for
    /// the other ranks to bind: one thread may compile the rank models one after another.
    virtual std::shared_ptr<Channel> bind(const std::vector<CollectiveUse>& collectives, uint32_t channel) = 0;
};

}  // namespace cldnn::mp
