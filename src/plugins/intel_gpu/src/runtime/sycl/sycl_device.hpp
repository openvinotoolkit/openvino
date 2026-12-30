// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Copyright (C) 2026 FUJITSU LIMITED
//

#pragma once

#include <cstdint>
#include <optional>

#include "intel_gpu/runtime/device.hpp"
#include "sycl_common.hpp"

namespace cldnn {
namespace sycl {

bool matches_build_config(uint32_t vendor_id, ::sycl::backend backend) noexcept;

// Parses the PCI address of a device, unset if the backend does not provide it or it is malformed
std::optional<pci_bus_info> get_pci_bus_info(const ::sycl::device& device);

// The UUID of the physical device behind a device, unset if the backend does not provide it, i.e. the device lacks
// the aspect or reports a UUID of zeros. A failed query of the driver is left to the caller.
std::optional<ov::device::UUID> get_device_uuid(const ::sycl::device& device);

struct sycl_device : public device {
public:
    sycl_device(const ::sycl::device dev, const ::sycl::context& ctx, const ::sycl::platform& platform);

    const device_info& get_info() const override { return _info; }
    memory_capabilities get_mem_caps() const override { return _mem_caps; }

    void initialize() override;
    bool is_initialized() const override { return _is_initialized; };

    const ::sycl::device& get_device() const { return _device; }
    const ::sycl::context& get_context() const { return _context; }
    const ::sycl::platform& get_platform() const { return _platform; }

    bool is_same(const device::ptr other) override;

    void set_mem_caps(const memory_capabilities& memory_capabilities) override;

    ~sycl_device() = default;

private:
    ::sycl::context _context;
    ::sycl::device _device;
    ::sycl::platform _platform;
    device_info _info;
    memory_capabilities _mem_caps;
    bool _is_initialized = false;
};

}  // namespace sycl
}  // namespace cldnn
