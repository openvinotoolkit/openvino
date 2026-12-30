// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "ocl_device_detector.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "ocl_device.hpp"
#include "ocl_common.hpp"

#include <algorithm>
#include <iterator>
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
const char create_device_error_msg[] = "[GPU] No supported OCL devices found or unexpected error happened during devices query.\n"
                                       "[GPU] Please check OpenVINO documentation for GPU drivers setup guide.\n";

std::vector<std::string> split(const std::string& s, char delim) {
    std::vector<std::string> result;
    std::stringstream ss(s);
    std::string item;

    while (getline(ss, item, delim)) {
        result.push_back(item);
    }
    return result;
}

bool does_device_match_config(const cl::Device& device) {
    if (device.getInfo<CL_DEVICE_TYPE>() != CL_DEVICE_TYPE_GPU) {
        return false;
    }

    int32_t ocl_major = -1;
    int32_t ocl_minor = -1;
    // Spec says that the format of this string is OpenCL<space><major_version.minor_version><space><vendor-specific information>
    auto ocl_version_string = device.getInfo<CL_DEVICE_VERSION>();
    auto tokens = split(ocl_version_string, ' ');

    if (tokens.size() > 1) {
        auto version_string = tokens[1];
        auto version_tokens = split(version_string, '.');
        if (version_tokens.size() == 2) {
            ocl_major = std::stoi(version_tokens[0]);
            ocl_minor = std::stoi(version_tokens[1]);
        }
    }

    if (ocl_major != -1 && ocl_minor != -1) {
        int32_t ocl_version = ocl_major*100 + ocl_minor*10;
#if CL_TARGET_OPENCL_VERSION >= 200
        int32_t min_ocl_version = 200;
#else
        int32_t min_ocl_version = 120;
#endif
        if (ocl_version < min_ocl_version) {
            return false;
        }
    }

    return true;
}

}  // namespace

namespace cldnn {
namespace ocl {
static constexpr auto INTEL_PLATFORM_VENDOR = "Intel(R) Corporation";
#ifdef _WIN32
static constexpr auto INTEL_D3D11_SHARING_EXT_NAME = "cl_khr_d3d11_sharing";
#endif // _WIN32

static std::vector<cl::Device> getSubDevices(cl::Device& rootDevice) {
    cl_uint maxSubDevices;
    size_t maxSubDevicesSize;
    const auto err = clGetDeviceInfo(rootDevice(),
                                     CL_DEVICE_PARTITION_MAX_SUB_DEVICES,
                                     sizeof(maxSubDevices),
                                     &maxSubDevices, &maxSubDevicesSize);

    OPENVINO_ASSERT(err == CL_SUCCESS && maxSubDevicesSize == sizeof(maxSubDevices),
                    "[GPU] clGetDeviceInfo(..., CL_DEVICE_PARTITION_MAX_SUB_DEVICES,...)");
    if (maxSubDevices == 0) {
        return {};
    }

    const auto partitionProperties = rootDevice.getInfo<CL_DEVICE_PARTITION_PROPERTIES>();
    const auto partitionable = std::any_of(partitionProperties.begin(), partitionProperties.end(),
                                            [](const decltype(partitionProperties)::value_type& prop) {
                                                return prop == CL_DEVICE_PARTITION_BY_AFFINITY_DOMAIN;
                                            });

    if (!partitionable) {
        return {};
    }

    const auto partitionAffinityDomain = rootDevice.getInfo<CL_DEVICE_PARTITION_AFFINITY_DOMAIN>();
    const decltype(partitionAffinityDomain) expectedFlags =
        CL_DEVICE_AFFINITY_DOMAIN_NUMA | CL_DEVICE_AFFINITY_DOMAIN_NEXT_PARTITIONABLE;

    if ((partitionAffinityDomain & expectedFlags) != expectedFlags) {
        return {};
    }

    std::vector<cl::Device> subDevices;
    cl_device_partition_property partitionProperty[] = {CL_DEVICE_PARTITION_BY_AFFINITY_DOMAIN,
                                                        CL_DEVICE_AFFINITY_DOMAIN_NUMA, 0};

    rootDevice.createSubDevices(partitionProperty, &subDevices);

    return subDevices;
}

std::map<std::string, device::ptr> ocl_device_detector::get_available_devices(void* user_context,
                                                                              void* user_device,
                                                                              int ctx_device_id,
                                                                              int target_tile_id,
                                                                              bool initialize_devices) {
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
        bool initialize_device = initialize_devices;
        // Unconditionally initialize the device when the user provides either cl_device or cl_context
        // Additionally, for Intel GPUs, there may be cases where device is not clearly identifiable due to
        // driver issues - to maintain compatibility, initialize them immediately
        // For other vendors, allow deferred initialization to optimize power consumption

        bool is_intel_gpu = dptr->get_info().vendor_id == cldnn::INTEL_VENDOR_ID;
        if (user_context != nullptr || user_device != nullptr || is_intel_gpu) {
            initialize_device = true;
        }

        auto root_device = std::dynamic_pointer_cast<ocl_device>(dptr);
        OPENVINO_ASSERT(root_device != nullptr, "[GPU] Invalid device type created in ocl_device_detector");

        auto map_id = std::to_string(idx++);
        ret[map_id] = std::make_shared<ocl_device>(root_device, initialize_device);

        OPENVINO_ASSERT(root_device->is_initialized() || !is_intel_gpu, "[GPU] Device is not initialized");

        auto sub_devices = getSubDevices(root_device->get_device());
        if (!sub_devices.empty()) {
            uint32_t sub_idx = 0;
            for (auto& sub_device : sub_devices) {
                if (target_tile_id != -1 && static_cast<int>(sub_idx) != target_tile_id) {
                    sub_idx++;
                    continue;
                }
                auto sub_device_ptr = std::make_shared<ocl_device>(sub_device, cl::Context(sub_device), root_device->get_platform(), initialize_device);
                sub_device_ptr->set_sub_device_idx(sub_idx);
                ret[map_id + "." + std::to_string(sub_idx++)] = sub_device_ptr;
            }
        }
    }
    return ret;
}

static std::vector<cl_platform_id> get_platform_ids() {
    cl_uint num_platforms = 0;
    // Get number of platforms available
    cl_int error_code = clGetPlatformIDs(0, nullptr, &num_platforms);
    if (num_platforms == 0 || error_code == CL_PLATFORM_NOT_FOUND_KHR) {
        return {};
    }

    OPENVINO_ASSERT(error_code == CL_SUCCESS, create_device_error_msg, "[GPU] clGetPlatformIDs error code: ", std::to_string(error_code));
    // Get platform list
    std::vector<cl_platform_id> platform_ids(num_platforms);
    error_code = clGetPlatformIDs(num_platforms, platform_ids.data(), nullptr);
    OPENVINO_ASSERT(error_code == CL_SUCCESS, create_device_error_msg, "[GPU] clGetPlatformIDs error code: ", std::to_string(error_code));

    // The ICD loader doesn't guarantee platform order. Keep Intel devices first.
    const auto intel_platform = std::find_if(platform_ids.begin(), platform_ids.end(), [](const cl_platform_id id) {
        return cl::Platform(id).getInfo<CL_PLATFORM_VENDOR>() == INTEL_PLATFORM_VENDOR;
    });
    if (intel_platform != platform_ids.end()) {
        std::rotate(platform_ids.begin(), intel_platform, std::next(intel_platform));
    }
    return platform_ids;
}

std::optional<device_info> ocl_device_detector::try_get_single_probe_device() {
    try {
        cl::Device candidate;
        cl::Platform candidate_platform;
        for (auto* const id : get_platform_ids()) {
            cl::Platform platform(id);
            std::vector<cl::Device> devices;
            platform.getDevices(CL_DEVICE_TYPE_ALL, &devices);
            for (const auto& device : devices) {
                if (!does_device_match_config(device)) {
                    continue;
                }
                if (candidate.get() != nullptr || device.getInfo<CL_DEVICE_VENDOR_ID>() != INTEL_VENDOR_ID) {
                    return std::nullopt;
                }
                candidate = device;
                candidate_platform = platform;
            }
        }

        if (candidate.get() == nullptr || candidate.getInfo<CL_DEVICE_AVAILABLE>() == CL_FALSE ||
            !getSubDevices(candidate).empty()) {
            return std::nullopt;
        }

        const ocl_device probe_device(candidate, cl::Context(), candidate_platform, false);
        const auto& info = probe_device.get_info();
        if (info.pci_info == pci_bus_info{} || info.gfx_ver.major == 0) {
            return std::nullopt;
        }
        return info;
    } catch (const std::exception& ex) {
        GPU_DEBUG_LOG << "Context-free device query failed: " << ex.what() << std::endl;
        return std::nullopt;
    }
}

std::vector<device::ptr> ocl_device_detector::create_device_list() {
    std::vector<device::ptr> supported_devices;
    for (auto* const id : get_platform_ids()) {
        cl::Platform platform = cl::Platform(id);

        try {
            std::vector<cl::Device> devices;
            platform.getDevices(CL_DEVICE_TYPE_ALL, &devices);
            for (auto& device : devices) {
                if (!does_device_match_config(device)) {
                    continue;
                }

                if (device.getInfo<CL_DEVICE_VENDOR_ID>() == cldnn::INTEL_VENDOR_ID) {
                    supported_devices.emplace_back(std::make_shared<ocl_device>(device, cl::Context(device), platform));
                } else {
                    supported_devices.emplace_back(std::make_shared<ocl_device>(device, cl::Context(), platform, false));
                }
            }
        } catch (std::exception& ex) {
            GPU_DEBUG_LOG << "Devices query/creation failed for " << platform.getInfo<CL_PLATFORM_NAME>() << ": " << ex.what() << std::endl;
            GPU_DEBUG_LOG << "Platform is skipped" << std::endl;
            continue;
        }
    }
    return supported_devices;
}

std::vector<device::ptr> ocl_device_detector::create_device_list_from_user_context(void* user_context, int ctx_device_id) {
    cl::Context ctx = cl::Context(static_cast<cl_context>(user_context), true);
    auto all_devices = ctx.getInfo<CL_CONTEXT_DEVICES>();

    std::vector<device::ptr> supported_devices;
    for (size_t i = 0; i < all_devices.size(); i++) {
        auto& device = all_devices[i];
        if (!does_device_match_config(device) || static_cast<int>(i) != ctx_device_id) {
            continue;
        }
        supported_devices.emplace_back(std::make_shared<ocl_device>(device, ctx, cl::Platform(device.getInfo<CL_DEVICE_PLATFORM>())));
    }

    OPENVINO_ASSERT(!supported_devices.empty(), "[GPU] User defined context does not have supported GPU device.");
    return supported_devices;
}

std::vector<device::ptr> ocl_device_detector::create_device_list_from_user_device(void* user_device) {
    cl_uint num_platforms = 0;
    // Get number of platforms availible
    cl_int error_code = clGetPlatformIDs(0, nullptr, &num_platforms);
    OPENVINO_ASSERT(error_code == CL_SUCCESS, create_device_error_msg, "[GPU] clGetPlatformIDs error code: ", std::to_string(error_code));

    // Get platform list
    std::vector<cl_platform_id> platform_ids(num_platforms);
    error_code = clGetPlatformIDs(num_platforms, platform_ids.data(), nullptr);
    OPENVINO_ASSERT(error_code == CL_SUCCESS, create_device_error_msg, "[GPU] clGetPlatformIDs error code: ", std::to_string(error_code));

    std::vector<device::ptr> supported_devices;
    for (auto& id : platform_ids) {
        cl::PlatformVA platform = cl::PlatformVA(id);

        if (platform.getInfo<CL_PLATFORM_VENDOR>() != INTEL_PLATFORM_VENDOR) {
            continue;
        }

        std::vector<cl::Device> devices;
#ifdef _WIN32
        // From OpenCL Docs:
        // A non-NULL return value for clGetExtensionFunctionAddressForPlatform
        // does not guarantee that an extension function is actually supported
        // by the platform. The application must also make a corresponding query
        // using clGetPlatformInfo (platform, CL_PLATFORM_EXTENSIONS, …​ ) or
        // clGetDeviceInfo (device,CL_DEVICE_EXTENSIONS, …​ )
        // to determine if an extension is supported by the OpenCL implementation.
        const std::string& ext = platform.getInfo<CL_PLATFORM_EXTENSIONS>();
        if (ext.empty() || ext.find(INTEL_D3D11_SHARING_EXT_NAME) == std::string::npos) {
            continue;
        }

        platform.getDevices(CL_D3D11_DEVICE_KHR,
            user_device,
            CL_PREFERRED_DEVICES_FOR_D3D11_KHR,
#else
        platform.getDevices(CL_VA_API_DISPLAY_INTEL,
            user_device,
            CL_PREFERRED_DEVICES_FOR_VA_API_INTEL,
#endif
            &devices);

        for (auto& device : devices) {
            if (!does_device_match_config(device)) {
                continue;
            }

            cl_context_properties props[] = {
#ifdef _WIN32
                CL_CONTEXT_D3D11_DEVICE_KHR,
#else
                CL_CONTEXT_VA_API_DISPLAY_INTEL,
#endif
                (intptr_t)user_device,
                CL_CONTEXT_INTEROP_USER_SYNC, CL_FALSE,
                CL_CONTEXT_PLATFORM, (cl_context_properties)id,
                0 };
            supported_devices.emplace_back(std::make_shared<ocl_device>(device, cl::Context(device, props), platform));
        }
    }
    OPENVINO_ASSERT(!supported_devices.empty(), "[GPU] User specified device is not supported.");
    return supported_devices;
}

}  // namespace ocl
}  // namespace cldnn
