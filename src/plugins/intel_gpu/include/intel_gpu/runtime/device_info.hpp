// Copyright (C) 2018-2027 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/runtime/properties.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <vector>
#include <tuple>
#include <optional>

namespace cldnn {
/// @addtogroup cpp_api C++ API
/// @{

/// @defgroup cpp_device GPU Device
/// @{

/// @brief Enumeration of supported device types
enum class device_type {
    integrated_gpu = 0,
    discrete_gpu = 1
};

enum class gpu_arch {
    unknown = 0,
    gen9 = 1,
    gen11 = 2,
    xe_lp = 3,
    xe_hp = 4,
    xe_hpg = 5,
    xe_hpc = 6,
    xe2 = 7,
    xe3 = 8,
    xe3p = 9,
};

/// @brief Defines version of GFX IP
struct gfx_version {
    uint16_t major;
    uint8_t minor;
    uint8_t revision;
    friend bool operator < (const gfx_version& l, const gfx_version& r)  {
        return std::tie(l.major, l.minor, l.revision)
               < std::tie(r.major, r.minor, r.revision); // same order
    }

    friend bool operator >= (const gfx_version& l, const gfx_version& r)  {
        return std::tie(l.major, l.minor, l.revision)
               >= std::tie(r.major, r.minor, r.revision); // same order
    }

    friend bool operator <= (const gfx_version& l, const gfx_version& r)  {
        return std::tie(l.major, l.minor, l.revision)
               <= std::tie(r.major, r.minor, r.revision); // same order
    }

    bool operator==(const gfx_version& other) const {
        return major == other.major &&
               minor == other.minor &&
               revision == other.revision;
    }

    bool operator!=(const gfx_version& other) const {
        return !(*this == other);
    }
};

struct pci_bus_info {
    uint32_t pci_domain = 0;
    uint32_t pci_bus = 0;
    uint32_t pci_device = 0;
    uint32_t pci_function = 0;

    bool operator==(const pci_bus_info& other) const {
        return pci_domain == other.pci_domain &&
               pci_bus == other.pci_bus &&
               pci_device == other.pci_device &&
               pci_function == other.pci_function;
    }

    bool operator!=(const pci_bus_info& other) const {
        return !(*this == other);
    }
};

/// @brief Information about the device properties and capabilities.
struct device_info {
    uint32_t execution_units_count;             ///< Number of available execution units.
    uint32_t gpu_frequency;                     ///< Clock frequency in MHz.

    uint64_t max_work_group_size;               ///< Maximum number of work-items in a work-group executing a kernel using the data parallel execution model.
    /// Maximum number of work-items in each dimension of a work-group, in OpenCL dimension order (dim 0 is the
    /// fastest-varying one), as the device reports it. 0 means the per-dimension limit is unknown. Use
    /// get_max_work_item_size(), which combines it with max_work_group_size, rather than reading it directly.
    std::array<uint64_t, 3> max_work_item_sizes = {0, 0, 0};
    uint64_t max_local_mem_size;                ///< Maximum size of local memory arena in bytes.
    uint64_t max_global_mem_size;               ///< Maximum size of global device memory in bytes.
    uint64_t max_alloc_mem_size;                ///< Maximum size of memory object allocation in bytes.
    uint64_t max_global_cache_size;             ///< Maximum size of cache memory bytes.

    uint64_t max_image2d_width;                 ///< Maximum image 2d width supported by the device.
    uint64_t max_image2d_height;                ///< Maximum image 2d height supported by the device.

    bool supports_fp16;                         ///< Does engine support FP16.
    bool supports_fp64;                         ///< Does engine support FP64.
    bool supports_fp16_denorms;                 ///< Does engine support denormalized FP16.
    bool supports_khr_subgroups;                ///< Does engine support cl_khr_subgroups extension.
    bool supports_intel_subgroups;              ///< Does engine support cl_intel_subgroups extension.
    bool supports_intel_subgroups_short;        ///< Does engine support cl_intel_subgroups_short extension.
    bool supports_intel_subgroups_char;         ///< Does engine support cl_intel_subgroups_char extension.
    bool supports_intel_required_subgroup_size; ///< Does engine support cl_intel_required_subgroup_size extension.
    bool supports_queue_families;               ///< Does engine support cl_intel_command_queue_families extension.
    bool supports_image;                        ///< Does engine support images (CL_DEVICE_IMAGE_SUPPORT cap).
    bool supports_intel_planar_yuv;             ///< Does engine support cl_intel_planar_yuv extension.
    bool supports_work_group_collective_functions; ///< Does engine support CL_DEVICE_WORK_GROUP_COLLECTIVE_FUNCTIONS_SUPPORT.
    bool supports_opencl_c_2_0 = false;            ///< Does the compiler support OpenCL C 2.0.

    bool supports_imad;                         ///< Does engine support int8 mad.
    bool supports_immad;                        ///< Does engine support int8 multi mad.
    bool supports_bf16;                         ///< Does engine support bf16 inference

    bool supports_mutable_command_list;         ///< [ZE] Does the target runtime/device support mutable command list feature

    bool supports_usm;                          ///< Does engine support unified shared memory.
    bool has_separate_cache;                    ///< Does the target hardware has separate cache for usm_device and usm_host

    bool supports_cp_offload;                   ///< [L0] Does the command queue support copy offload
    bool supports_counter_based_events;         ///< [L0] Does the target runtime support counter based events
    bool supports_leo;                          ///< [L0] Does the device support Level Zero - OpenCL interoperability (LEO)
    bool supports_external_memmap_sysmem;       ///< [L0] Does the driver support mapping an existing host pointer directly via zeMemAllocHost

    std::vector<size_t> supported_simd_sizes;   ///< List of SIMD sizes supported by current device and compiler

    uint32_t vendor_id;                         ///< Vendor ID
    std::string dev_name;                       ///< Device ID string
    std::string driver_version;                 ///< Version of OpenCL driver
    std::string platform_vendor;                ///< Vendor of the OpenCL platform used for compilation.

    device_type dev_type;                       ///< Defines type of current GPU device (integrated or discrete)

    gfx_version gfx_ver;                        ///< Defines GFX IP version
    gpu_arch arch;                              ///< Defines arch human readable name
    uint32_t ip_version;                        ///< Defines raw GFX IP version
    uint32_t device_id;                         ///< ID of current GPU
    uint32_t num_slices;                        ///< Number of slices
    uint32_t num_sub_slices_per_slice;          ///< Number of subslices in a slice
    uint32_t num_eus_per_sub_slice;             ///< Number of execution units per subslice
    uint32_t num_threads_per_eu;                ///< Number of hardware threads per execution unit
    uint32_t num_ccs;                           ///< Number of compute command streamers
    uint32_t sub_device_idx;                    ///< Index of sub-device
    std::optional<uint32_t> cacheline_size;     ///< Cache line size in bytes
    std::optional<uint32_t> sub_buffer_base_alignment;  ///< Alignment requirement (in bytes) for sub-buffer offsets
    pci_bus_info pci_info;                      ///< PCI bus information for the device

    uint64_t timer_resolution;                  ///< [ZE] Resolution of device timer used for profiling in cycles/sec
    uint32_t kernel_timestamp_valid_bits;       ///< [ZE] Number of valid bits in the kernel timestamp values
    uint32_t compute_queue_group_ordinal;       ///< [ZE] Ordinal of the command queue group to use for compute
    uint32_t device_memory_ordinal;             ///< [ZE] Ordinal of the selected global device memory

    ov::device::UUID uuid;                      ///< UUID of the gpu device
    ov::device::LUID luid;                      ///< LUID of the gpu device

    bool is_same_device(const device_info& other) const {
        // Relying solely on the UUID is not reliable in all the cases (particularly on legacy platforms),
        // where the UUID may be missing or incorrectly generated
        // Therefore, we also validate other attributes
        if (uuid.uuid != other.uuid.uuid) {
            return false;
        }

        if (pci_info != other.pci_info) {
            return false;
        }

        if (sub_device_idx != other.sub_device_idx) {
            return false;
        }

        if (vendor_id != other.vendor_id ||
            dev_name != other.dev_name ||
            driver_version != other.driver_version) {
            return false;
        }

        if (dev_type != other.dev_type ||
            gfx_ver != other.gfx_ver ||
            arch != other.arch) {
            return false;
        }

        if (ip_version != other.ip_version || device_id != other.device_id) {
            return false;
        }

        return execution_units_count == other.execution_units_count && max_global_mem_size == other.max_global_mem_size;
    }

    /// Whether kernels using sub-group built-ins can run: the device supports cl_intel_subgroups or cl_khr_subgroups.
    /// The single place that decides it, so that the layout choice, the implementation managers and the kernels agree.
    [[nodiscard]] bool supports_sub_groups() const {
        return supports_intel_subgroups || supports_khr_subgroups;
    }

    /// Maximum number of work-items along dimension `dim` (0, 1 or 2) of a work-group. Some devices limit each
    /// dimension separately (CUDA allows at most 64 along z), so a local size within max_work_group_size can still be
    /// unlaunchable. The per-dimension limit capped by max_work_group_size, or max_work_group_size alone when the
    /// per-dimension limit is unknown, and never below 1. The single place that combines the two limits.
    [[nodiscard]] uint64_t get_max_work_item_size(size_t dim) const {
        const uint64_t limit = dim < max_work_item_sizes.size() ? max_work_item_sizes[dim] : 0;
        return std::max<uint64_t>(1, limit == 0 ? max_work_group_size : std::min(limit, max_work_group_size));
    }
};

/// @}

/// @}

}  // namespace cldnn
