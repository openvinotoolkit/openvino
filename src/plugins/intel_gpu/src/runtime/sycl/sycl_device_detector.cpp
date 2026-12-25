// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Copyright (C) 2026 FUJITSU LIMITED
//

#include "sycl_device_detector.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "sycl_device.hpp"
#include "sycl_common.hpp"

#include <string>
#include <vector>

// NOTE: Due to buggy scope transition of warnings we need to disable warning in place of use/instantation
//       of some types (even though we already disabled them in scope of definition of these types).
//       Moreover this warning is pretty much now only for annoyance: it is generated due to lack
//       of proper support for mangling of custom GCC attributes into type name (usually when used
//       with templates, even from standard library).
#if defined __GNUC__ && __GNUC__ >= 6
#pragma GCC diagnostic ignored "-Wignored-attributes"
#endif

namespace {
#if defined(OV_GPU_VENDOR_NVIDIA)
// Whether the CUDA device `device` can run the NVIDIA OpenCL compatibility prelude, whose newest instruction is the
// fma.rn.f16 of sm_53 (see nvidia/compat_common.cl), and the half kernels at all. Without it, every kernel built on
// the prelude fails in ptxas with an error that does not say why. aspect::fp16 says exactly that: the CUDA backend
// reports cl_khr_fp16, which the aspect stands for, from compute capability 5.3.
bool supports_nvidia_kernels(const ::sycl::device& device) {
    if (!device.has(::sycl::aspect::fp16)) {
        GPU_DEBUG_LOG << "[GPU] Skipping " << device.get_info<::sycl::info::device::name>()
                      << ": it has no half support (aspect::fp16), which the NVIDIA kernels need" << std::endl;
        return false;
    }
    return true;
}
#endif

bool does_device_match_config(const ::sycl::device& device) {
    if (!device.is_gpu()) {
        return false;
    }

#if defined(OV_GPU_VENDOR_NVIDIA)
    // The plugin is built for NVIDIA GPUs through the CUDA backend only, so skip GPUs of other vendors
    // (e.g. an Intel iGPU next to an NVIDIA dGPU) and NVIDIA GPUs exposed through other backends
    // (e.g. OpenCL), which cannot run the CUDA device images of this build: otherwise they would be
    // listed and could even become the default "GPU" device
    if (device.get_info<::sycl::info::device::vendor_id>() != cldnn::NVIDIA_VENDOR_ID ||
        device.get_backend() != ::sycl::backend::ext_oneapi_cuda) {
        return false;
    }
    if (!supports_nvidia_kernels(device)) {
        return false;
    }
#endif

    return true;
}
}  // namespace

namespace cldnn {
namespace sycl {

static std::vector<::sycl::device> getSubDevices(const ::sycl::device& rootDevice) {
    uint32_t maxSubDevices = rootDevice.get_info<::sycl::info::device::partition_max_sub_devices>();
    if (maxSubDevices == 0) {
        return {};
    }

    const auto partitionProperties = rootDevice.get_info<::sycl::info::device::partition_properties>();
    const auto partitionable = std::any_of(partitionProperties.begin(), partitionProperties.end(),
                                            [](const decltype(partitionProperties)::value_type& prop) {
                                                return prop == ::sycl::info::partition_property::partition_by_affinity_domain;
                                            });

    if (!partitionable) {
        return {};
    }

    const auto partitionAffinityDomains = rootDevice.get_info<::sycl::info::device::partition_affinity_domains>();

    if (std::find(partitionAffinityDomains.begin(), partitionAffinityDomains.end(),
                  ::sycl::info::partition_affinity_domain::numa) == partitionAffinityDomains.end() ||
        std::find(partitionAffinityDomains.begin(), partitionAffinityDomains.end(),
                  ::sycl::info::partition_affinity_domain::next_partitionable) == partitionAffinityDomains.end()) {
        return {};
    }

    auto subDevices = rootDevice.create_sub_devices<::sycl::info::partition_property::partition_by_affinity_domain>
                                                                        (::sycl::info::partition_affinity_domain::numa);

    return subDevices;
}

std::map<std::string, device::ptr> sycl_device_detector::get_available_devices(void* user_context,
                                                                               void* user_device,
                                                                               int ctx_device_id,
                                                                               int target_tile_id) const {
    std::vector<device::ptr> devices_list;
    if (user_context != nullptr) {
        devices_list = create_device_list_from_user_context(user_context, ctx_device_id);
    } else if (user_device != nullptr) {
        devices_list = create_device_list_from_user_device(user_device);
    } else {
        devices_list = create_device_list();
    }

    devices_list = sort_devices(devices_list);

    std::map<std::string, device::ptr> ret;
    uint32_t idx = 0;
    for (auto& dptr : devices_list) {
        auto map_id = std::to_string(idx++);
        ret[map_id] = dptr;

        auto root_device = std::dynamic_pointer_cast<sycl_device>(dptr);
        OPENVINO_ASSERT(root_device != nullptr, "[GPU] Invalid device type created in sycl_device_detector");

        // A sub-device is created in a SYCL context of its own, so it can't belong to a user context. Don't partition the
        // device of a user context at all.
        auto sub_devices = user_context == nullptr ? getSubDevices(root_device->get_device()) : std::vector<::sycl::device>{};
        if (!sub_devices.empty()) {
            uint32_t sub_idx = 0;
            for (auto& sub_device : sub_devices) {
                if (target_tile_id != -1 && static_cast<int>(sub_idx) != target_tile_id) {
                    sub_idx++;
                    continue;
                }
                auto sub_device_ptr = std::make_shared<sycl_device>(sub_device, ::sycl::context(sub_device), root_device->get_platform());
                ret[map_id + "." + std::to_string(sub_idx++)] = sub_device_ptr;
            }
        }
    }
    return ret;
}

std::vector<device::ptr> sycl_device_detector::create_device_list() const {
    auto platforms = ::sycl::platform::get_platforms();

    std::vector<device::ptr> supported_devices;
    for (auto& platform : platforms) {
        try {
            auto devices = platform.get_devices();
            for (auto& device : devices) {
                if (!does_device_match_config(device))
                    continue;
                supported_devices.emplace_back(std::make_shared<sycl_device>(device, ::sycl::context(device), platform));
            }
        } catch (std::exception& ex) {
            GPU_DEBUG_LOG << "Devices query/creation failed for " << platform.get_info<::sycl::info::platform::name>() << ": " << ex.what() << std::endl;
            GPU_DEBUG_LOG << "Platform is skipped" << std::endl;
            continue;
        }
    }
    return supported_devices;
}

std::vector<device::ptr> sycl_device_detector::create_device_list_from_user_context(void* user_context, int ctx_device_id) const {
    auto& ctx = *(static_cast<::sycl::context*>(user_context));
    auto all_devices = ctx.get_devices();

    std::vector<device::ptr> supported_devices;
    for (size_t i = 0; i < all_devices.size(); i++) {
        auto& device = all_devices[i];
        if (!does_device_match_config(device) || static_cast<int>(i) != ctx_device_id)
            continue;
        supported_devices.emplace_back(std::make_shared<sycl_device>(device, ctx, device.get_platform()));
    }

    OPENVINO_ASSERT(!supported_devices.empty(), "[GPU] User defined context does not have supported GPU device.");
    return supported_devices;
}

std::vector<device::ptr> sycl_device_detector::create_device_list_from_user_device(void* user_device) const {
    OPENVINO_THROW("[GPU] User specified device is not supported for SYCL runtime.");
}

}  // namespace sycl
}  // namespace cldnn
