// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "intel_gpu/runtime/device.hpp"
#include "mp/communicator.hpp"
#include "openvino/runtime/mp/collective_contract.hpp"

namespace ov::intel_gpu {
struct ExecutionConfig;
}  // namespace ov::intel_gpu

namespace cldnn::mp {

/// A device group: the rank devices, as far as the plugin could resolve their names.
struct DeviceGroup {
    std::vector<std::string> names;    // as given, e.g. "GPU.1"
    std::vector<device::ptr> devices;  // rank order; valid only without a problem
    std::string problem;               // why the names do not form a device group; empty if they do
};

/// What a rank's communicator is created from, besides its device group.
struct RankSetup {
    std::shared_ptr<ov::mp::IExchange> exchange;
    uint32_t channels = 1;  // one per stream of the models bound to the context
    std::chrono::milliseconds timeout{0};
    uint64_t communication_buffer_size = 0;
};

/// A communication backend: a way to run the collectives of a device group.
class Backend {
public:
    virtual ~Backend() = default;

    virtual std::string_view name() const = 0;
    /// Empty if the backend serves `group`, which has no problem; otherwise why not.
    virtual std::string support(const DeviceGroup& group) const = 0;
    /// The communicator of this rank of `group`, which the backend serves; `config` holds the collectives' options.
    /// Must not wait for the other ranks: one thread may create them one after another.
    virtual std::shared_ptr<Communicator> create_communicator(const DeviceGroup& group,
                                                              const RankSetup& setup,
                                                              const ov::intel_gpu::ExecutionConfig& config) const = 0;
};

/// The backend names that serve `group`, in the order "AUTO" prefers them; empty if none does.
std::vector<std::string> supported_backends(const DeviceGroup& group);

/// Empty if `backend` -- a name or "AUTO" -- serves `group`, otherwise why not. Does not throw for a group or
/// name it cannot serve.
std::string backend_support(const DeviceGroup& group, const std::string& backend);

/// The backend `requested` stands for on `group` ("AUTO": the first supported one). Throws with
/// backend_support()'s reason and the backends that do serve `group` if there is none.
const Backend& resolve_backend(const DeviceGroup& group, const std::string& requested);

}  // namespace cldnn::mp
