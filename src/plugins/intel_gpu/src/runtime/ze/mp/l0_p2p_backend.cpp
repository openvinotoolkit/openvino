// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "l0_p2p_backend.hpp"

#include <sstream>

#include "intel_gpu/runtime/debug_configuration.hpp"
#include "intel_gpu/runtime/execution_config.hpp"
#include "openvino/core/except.hpp"
#include "rank_communicator.hpp"
#include "ze/ze_device.hpp"

namespace cldnn {
namespace ze {
namespace mp {

namespace {

// The group's Level Zero driver and devices, or why its devices have none.
struct L0Group {
    ze_driver_handle_t driver{nullptr};
    std::vector<ze_device_handle_t> devices;
    std::string problem;
};

L0Group l0_group_of(const cldnn::mp::DeviceGroup& group) {
    L0Group l0;
    for (std::size_t r = 0; r < group.devices.size(); ++r) {
        const auto device = std::dynamic_pointer_cast<ze_device>(group.devices[r]);
        if (!device) {
            l0.problem = "device " + group.names[r] + " does not run on Level Zero";
            return l0;
        }
        const auto driver = device->get_driver().handle();
        if (r != 0 && driver != l0.driver) {
            l0.problem = "all devices of a group must share a Level Zero driver, " + group.names[r] + " belongs to a different one than " + group.names[0];
            return l0;
        }
        l0.driver = driver;
        l0.devices.push_back(device->get_device().handle());
    }
    return l0;
}

CollectiveOptions collective_options(const ov::intel_gpu::ExecutionConfig& config) {
    CollectiveOptions options;
    options.enable_halving = config.get_mp_tp_enable_halving();
    options.halving_max_bytes = config.get_mp_tp_halving_max_bytes();
    options.force_sync_collective = GPU_DEBUG_VALUE_OR(config.get_mp_force_sync_collective(), false);
    options.skip_collective = GPU_DEBUG_VALUE_OR(config.get_mp_skip_collective(), false);
    options.validate_allreduce_output = GPU_DEBUG_VALUE_OR(config.get_mp_tp_validate_allreduce_output(), false);
    options.verbosity = GPU_DEBUG_VALUE_OR(config.get_mp_verbose(), ov::log::Level::NO);

    const auto profiling = GPU_DEBUG_VALUE_OR(config.get_mp_profiling(), ov::intel_gpu::MPProfilingMode::NONE);
    options.profiling_host = profiling == ov::intel_gpu::MPProfilingMode::HOST || profiling == ov::intel_gpu::MPProfilingMode::ALL;
    options.profiling_device = profiling == ov::intel_gpu::MPProfilingMode::DEVICE || profiling == ov::intel_gpu::MPProfilingMode::ALL;
    if (profiling != ov::intel_gpu::MPProfilingMode::NONE) {
        const auto period = static_cast<std::size_t>(GPU_DEBUG_VALUE_OR(config.get_mp_dump_period(), uint64_t{0}));
        options.dump_period = period != 0 ? period : 1;
        options.profiling_csv_dir = GPU_DEBUG_VALUE_OR(config.get_mp_dump_profiling_data_path(), std::string{});
    }
    return options;
}

class L0P2PBackend final : public cldnn::mp::Backend {
public:
    const std::string& name() const override {
        return m_name;
    }

    // Every device reaches every other device's memory, in both directions.
    std::string support(const cldnn::mp::DeviceGroup& group) const override {
        const auto l0 = l0_group_of(group);
        if (!l0.problem.empty()) {
            return l0.problem;
        }
        for (std::size_t i = 0; i < l0.devices.size(); ++i) {
            for (std::size_t j = 0; j < l0.devices.size(); ++j) {
                if (i == j) {
                    continue;
                }
                ze_bool_t can_access = 0;
                const auto result = ov::zeDeviceCanAccessPeer(l0.devices[i], l0.devices[j], &can_access);
                if (result != ZE_RESULT_SUCCESS) {
                    std::ostringstream reason;
                    reason << "cannot query peer access from " << group.names[i] << " to " << group.names[j] << " (Level Zero error 0x" << std::hex
                           << static_cast<uint32_t>(result) << ")";
                    return reason.str();
                }
                if (!can_access) {
                    return "P2P access from " + group.names[i] + " to " + group.names[j] + " is not available; communication backend " + m_name +
                           " needs it between every pair of devices of the group. Check the BIOS settings and the "
                           "GPU driver version";
                }
            }
        }
        return {};
    }

    std::shared_ptr<cldnn::mp::Communicator> create_communicator(const cldnn::mp::DeviceGroup& group,
                                                                 const cldnn::mp::RankSetup& setup,
                                                                 const ov::intel_gpu::ExecutionConfig& config) const override {
        OPENVINO_ASSERT(setup.channels == 1, "[GPU][MP] communication backend ", m_name, " supports only one channel per context, got ", setup.channels);
        const auto l0 = l0_group_of(group);
        OPENVINO_ASSERT(l0.problem.empty(), "[GPU][MP] ", l0.problem);
        return std::make_shared<RankCommunicator>(setup.exchange,
                                                  m_name,
                                                  acquire_shared_context(l0.driver, l0.devices),
                                                  setup.timeout,
                                                  collective_options(config),
                                                  setup.communication_buffer_size);
    }

private:
    std::string m_name{l0_p2p_backend};
};

}  // namespace

const cldnn::mp::Backend& l0_p2p() {
    static const L0P2PBackend backend;
    return backend;
}

}  // namespace mp
}  // namespace ze
}  // namespace cldnn
