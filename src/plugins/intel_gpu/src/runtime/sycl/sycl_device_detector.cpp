// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Copyright (C) 2026 FUJITSU LIMITED
//

#include "sycl_device_detector.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "sycl_device.hpp"
#include "sycl_common.hpp"

#include <algorithm>
#include <exception>
#include <functional>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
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
    if (!device.is_gpu() ||
        !cldnn::sycl::matches_build_config(device.get_info<::sycl::info::device::vendor_id>(), device.get_backend())) {
        return false;
    }
#if defined(OV_GPU_VENDOR_NVIDIA)
    return supports_nvidia_kernels(device);
#else
    return true;
#endif
}

// Lower is preferred. Native backends come before OpenCL, and CUDA before HIP, as the latter may expose the same GPUs.
// Level Zero comes first, like with the SYCL default selector.
size_t get_backend_priority(::sycl::backend backend) {
    switch (backend) {
    case ::sycl::backend::ext_oneapi_level_zero:
        return 0;
    case ::sycl::backend::ext_oneapi_cuda:
        return 1;
    case ::sycl::backend::ext_oneapi_hip:
        return 2;
    case ::sycl::backend::opencl:
        return 3;
    default:
        return 4;
    }
}

// Both parts are required: cards of one model may share a UUID, and a card and its tiles share a PCI address.
// pci_bus_info has no ordering, so the key is ordered by its fields as a tuple.
struct physical_device_key {
    decltype(ov::device::UUID::uuid) uuid;
    cldnn::pci_bus_info pci;

    auto as_tuple() const {
        return std::tie(uuid, pci.pci_domain, pci.pci_bus, pci.pci_device, pci.pci_function);
    }

    bool operator<(const physical_device_key& other) const {
        return as_tuple() < other.as_tuple();
    }
};

// Unset when the candidate cannot be matched with any other one, i.e. its UUID or its PCI address is unknown
std::optional<physical_device_key> get_physical_device_key(const cldnn::sycl::device_candidate_info& candidate) {
    const auto& identity = candidate.identity;
    if (!identity.uuid || !identity.pci_address) {
        return std::nullopt;
    }
    return physical_device_key{identity.uuid->uuid, *identity.pci_address};
}

// Uses only what was enumerated, as querying the device or its platform again may throw
std::string describe_candidate(const cldnn::sycl::device_candidate_info& candidate) {
    std::ostringstream description;
    description << "device " << candidate.id.device_idx << " of platform " << candidate.id.platform_idx;
    if (candidate.identity.uuid) {
        description << " (UUID " << *candidate.identity.uuid << ")";
    }
    return description.str();
}

// A platform exposes a physical device once, so a key found twice on one platform belongs to different devices, and
// which of them a candidate of another platform is cannot be told.
std::set<physical_device_key> find_ambiguous_keys(const std::vector<cldnn::sycl::device_candidate_info>& candidates) {
    std::set<std::pair<physical_device_key, size_t>> platforms_of_keys;
    std::set<physical_device_key> ambiguous_keys;
    for (const auto& candidate : candidates) {
        const auto key = get_physical_device_key(candidate);
        if (key && !platforms_of_keys.emplace(*key, candidate.id.platform_idx).second) {
            ambiguous_keys.insert(*key);
        }
    }
    return ambiguous_keys;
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

std::vector<std::vector<device_candidate_info>> group_device_candidates(const std::vector<device_candidate_info>& candidates) {
    // A key may turn out to be ambiguous after some of its candidates are seen, so all the candidates are seen first
    const auto ambiguous_keys = find_ambiguous_keys(candidates);

    // Taken in the order of enumeration, so that the groups and their candidates are ordered by preference
    std::vector<std::vector<device_candidate_info>> groups;
    std::map<physical_device_key, size_t> group_idx_of_key;
    for (const auto& candidate : candidates) {
        const auto key = get_physical_device_key(candidate);
        if (!key || ambiguous_keys.contains(*key)) {
            groups.push_back({candidate});
            continue;
        }
        const auto [found, inserted] = group_idx_of_key.emplace(*key, groups.size());
        if (inserted) {
            groups.emplace_back();
        }
        groups[found->second].push_back(candidate);
    }
    return groups;
}

std::vector<device_candidate_info> enumerate_platform_candidates(size_t platform_idx,
                                                                 size_t device_count,
                                                                 const std::function<bool(size_t)>& is_candidate,
                                                                 const std::function<device_identity(size_t)>& identify) {
    std::vector<device_candidate_info> candidates;
    for (size_t device_idx = 0; device_idx < device_count; ++device_idx) {
        try {
            if (!is_candidate(device_idx)) {
                continue;
            }
        } catch (const std::exception& ex) {
            GPU_DEBUG_LOG << "Device " << device_idx << " of platform " << platform_idx
                          << " is skipped, as whether it matches the configuration is unknown: " << ex.what() << std::endl;
            continue;
        }

        device_candidate_info candidate{{platform_idx, device_idx}, {}};
        try {
            candidate.identity = identify(device_idx);
        } catch (const std::exception& ex) {
            GPU_DEBUG_LOG << "Identification failed for " << describe_candidate(candidate) << ": " << ex.what()
                          << ", so it is not matched with other candidates" << std::endl;
        }
        candidates.push_back(candidate);
    }
    return candidates;
}

std::vector<device::ptr> create_device_per_group(const std::vector<std::vector<device_candidate_info>>& groups,
                                                 const std::function<device::ptr(const device_candidate_info&)>& create_device) {
    std::vector<device::ptr> devices;
    for (const auto& group : groups) {
        // Fall back to another backend exposing the same physical device if the device creation fails
        for (auto used = group.begin(); used != group.end(); ++used) {
            device::ptr created;
            try {
                created = create_device(*used);
            } catch (const std::exception& ex) {
                GPU_DEBUG_LOG << "Device creation failed for " << describe_candidate(*used) << ": " << ex.what() << std::endl;
                continue;
            }
            // Out of the try block, so that a failure to keep the device is not taken for a failure of its backend
            devices.push_back(std::move(created));
            for (auto unused = std::next(used); unused != group.end(); ++unused) {
                GPU_DEBUG_LOG << "Candidate " << describe_candidate(*unused) << " exposes the same physical device as " << describe_candidate(*used)
                              << ", which is used" << std::endl;
            }
            break;
        }
    }
    return devices;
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
    // Preferred backends first, so that their devices are used and listed first; stable for equally preferred ones
    auto platforms = ::sycl::platform::get_platforms();
    std::ranges::stable_sort(platforms, {}, [](const ::sycl::platform& platform) {
        return get_backend_priority(platform.get_backend());
    });

    // The devices are kept, so that the id of a candidate finds its device even if a later query fails
    std::vector<std::vector<::sycl::device>> devices_per_platform(platforms.size());
    std::vector<device_candidate_info> candidates;
    for (size_t platform_idx = 0; platform_idx < platforms.size(); ++platform_idx) {
        // get_backend() is noexcept, so naming the backend cannot stop the enumeration
        GPU_DEBUG_LOG << "Enumerating platform " << platform_idx << " (backend " << platforms[platform_idx].get_backend() << ")" << std::endl;
        try {
            devices_per_platform[platform_idx] = platforms[platform_idx].get_devices();
        } catch (const std::exception& ex) {
            // Named by its index: a query of its name may throw out of the enumeration of the other platforms
            GPU_DEBUG_LOG << "Devices query failed for platform " << platform_idx << ": " << ex.what() << std::endl;
            GPU_DEBUG_LOG << "Platform is skipped" << std::endl;
            continue;
        }

        const auto& devices = devices_per_platform[platform_idx];
        const auto platform_candidates = enumerate_platform_candidates(
            platform_idx,
            devices.size(),
            [&](size_t device_idx) {
                return does_device_match_config(devices[device_idx]);
            },
            [&](size_t device_idx) -> device_identity {
                return {get_device_uuid(devices[device_idx]), get_pci_bus_info(devices[device_idx])};
            });
        candidates.insert(candidates.end(), platform_candidates.begin(), platform_candidates.end());
    }

    return create_device_per_group(group_device_candidates(candidates), [&](const device_candidate_info& candidate) -> device::ptr {
        const auto& [platform_idx, device_idx] = candidate.id;
        const auto& device = devices_per_platform.at(platform_idx).at(device_idx);
        return std::make_shared<sycl_device>(device, ::sycl::context(device), platforms.at(platform_idx));
    });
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
