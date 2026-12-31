// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "ze_device.hpp"
#include "ze_common.hpp"
#include "ze_kernel_builder.hpp"
#include "ze_ocl_interop.hpp"
#include "device_arch.hpp"
#include "level_zero/zex_common.h"

#include "level_zero/ze_intel_gpu.h"
#include <vector>
#include <algorithm>
#include <cassert>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <SetupAPI.h>
#include <devguid.h>
#include <cstring>
#else
#    include <dlfcn.h>
#    include <link.h>
#    include <unistd.h>

#    include <climits>
#endif

#ifdef ENABLE_ONEDNN_FOR_GPU
#include "gpu/intel/jit/generator.hpp"
#include "ngen_level_zero.hpp"
#endif

namespace cldnn {
namespace ze {

namespace {
#ifdef ENABLE_ONEDNN_FOR_GPU
//TODO merge this with ocl_device
gpu_arch convert_ngen_arch(ngen::HW gpu_arch) {
    switch (gpu_arch) {
        case ngen::HW::Gen9: return gpu_arch::gen9;
        case ngen::HW::Gen11: return gpu_arch::gen11;
        case ngen::HW::XeLP: return gpu_arch::xe_lp;
        case ngen::HW::XeHP: return gpu_arch::xe_hp;
        case ngen::HW::XeHPG: return gpu_arch::xe_hpg;
        case ngen::HW::XeHPC: OPENVINO_THROW("[GPU] XeHPC is not supported");
        case ngen::HW::Xe2: return gpu_arch::xe2;
        case ngen::HW::Xe3: return gpu_arch::xe3;
        case ngen::HW::Xe3p: return gpu_arch::xe3p;
        case ngen::HW::Gen10:
        case ngen::HW::Unknown: return gpu_arch::unknown;
    }
    return gpu_arch::unknown;
}
#endif

gfx_version parse_version(uint32_t gmdid) {
    union GMDID {
        uint32_t value;
        struct {
            uint32_t revision : 6;
            uint32_t reserved : 8;
            uint32_t release : 8;
            uint32_t architecture : 10;
        };
    };

    GMDID gmd_id = {gmdid};
    if (gmd_id.architecture > 0 && gmd_id.architecture < 100) {
        // New format
        return { static_cast<uint16_t>(gmd_id.architecture), static_cast<uint8_t>(gmd_id.release), static_cast<uint8_t>(gmd_id.revision)};
    }
    // Old format
    uint32_t ver = gmdid;
    uint16_t major = ver >> 16;
    uint8_t minor = (ver >> 8) & 0xFF;
    uint8_t revision = ver & 0xFF;

    return {major, minor, revision};
}

bool supports_extension(const std::vector<ze_driver_extension_properties_t>& extensions, const std::string& ext_name, uint32_t ext_ver) {
    return std::find_if(extensions.begin(), extensions.end(), [&ext_name, &ext_ver](const ze_driver_extension_properties_t& ep) {
        return std::string(ep.name) == ext_name && ep.version == ext_ver;
    }) != extensions.end();
}

device_info init_device_info(ze_driver_handle_t driver, ze_device_handle_t device) {
    device_info info = {};

    uint32_t num_ext = 0;
    OV_ZE_EXPECT(ze::zeDriverGetExtensionProperties(driver, &num_ext, nullptr));

    std::vector<ze_driver_extension_properties_t> extensions(num_ext);
    OV_ZE_EXPECT(ze::zeDriverGetExtensionProperties(driver, &num_ext, extensions.data()));

    ze_driver_properties_t driver_properties{ZE_STRUCTURE_TYPE_DRIVER_PROPERTIES};
    OV_ZE_EXPECT(ze::zeDriverGetProperties(driver, &driver_properties));

    bool supports_luid = supports_extension(extensions, ZE_DEVICE_LUID_EXT_NAME, ZE_DEVICE_LUID_EXT_VERSION_1_0);
    bool supports_ip_version = supports_extension(extensions, ZE_DEVICE_IP_VERSION_EXT_NAME, ZE_DEVICE_IP_VERSION_VERSION_1_0);
    bool supports_eu_count = supports_extension(extensions, ZE_EU_COUNT_EXT_NAME, ZE_EU_COUNT_EXT_VERSION_1_0);
    bool supports_mutable_list = supports_extension(extensions, ZE_MUTABLE_COMMAND_LIST_EXP_NAME, ZE_MUTABLE_COMMAND_LIST_EXP_VERSION_1_0);
    bool supports_pci_properties = supports_extension(extensions, ZE_PCI_PROPERTIES_EXT_NAME, ZE_PCI_PROPERTIES_EXT_VERSION_1_0);
    bool supports_counter_based_events = supports_extension(extensions, ZEX_COUNTER_BASED_EVENT_EXT_NAME, ZEX_COUNTER_BASED_EVENT_VERSION_1_0);
    bool supports_cp_offload =
        supports_extension(extensions, ZEX_INTEL_QUEUE_COPY_OPERATIONS_OFFLOAD_HINT_EXP_NAME, ZEX_INTEL_QUEUE_COPY_OPERATIONS_OFFLOAD_HINT_EXP_VERSION_1_0);
    bool supports_dp_properties =
        supports_extension(extensions, ZE_INTEL_DEVICE_MODULE_DP_PROPERTIES_EXP_NAME, ZE_INTEL_DEVICE_MODULE_DP_PROPERTIES_EXP_VERSION_1_0);
    bool supports_external_memmap_sysmem =
        supports_extension(extensions, ZE_EXTERNAL_MEMORY_MAPPING_EXT_NAME, ZE_EXTERNAL_MEMMAP_SYSMEM_EXT_VERSION_1_0);

    void *device_properties_next = nullptr;
    ze_device_ip_version_ext_t ip_version_properties = {ZE_STRUCTURE_TYPE_DEVICE_IP_VERSION_EXT, device_properties_next, 0};
    if (supports_ip_version) {
        device_properties_next = &ip_version_properties;
    }
    ze_eu_count_ext_t eu_count_properties = {ZE_STRUCTURE_TYPE_EU_COUNT_EXT, device_properties_next, 0};
    if (supports_eu_count) {
        device_properties_next = &eu_count_properties;
    }
    ze_device_properties_t device_properties{ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2, device_properties_next};
    OV_ZE_EXPECT(ze::zeDeviceGetProperties(device, &device_properties));

    ze_device_compute_properties_t device_compute_properties{ZE_STRUCTURE_TYPE_DEVICE_COMPUTE_PROPERTIES};
    OV_ZE_EXPECT(ze::zeDeviceGetComputeProperties(device, &device_compute_properties));

    uint32_t queue_properties_count = 0;
    OV_ZE_EXPECT(ze::zeDeviceGetCommandQueueGroupProperties(device, &queue_properties_count, nullptr));

    std::vector<ze_command_queue_group_properties_t> queue_properties(queue_properties_count);
    for (auto& mp : queue_properties) {
        mp.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
    }

    OV_ZE_EXPECT(ze::zeDeviceGetCommandQueueGroupProperties(device, &queue_properties_count, queue_properties.data()));

    auto compute_queue_props = queue_properties.end();
    for (auto it = queue_properties.begin(); it != queue_properties.end(); it++) {
        if ((it->flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) != 0) {
            if (compute_queue_props == queue_properties.end() || it->numQueues > compute_queue_props->numQueues) {
                compute_queue_props = it;
            }
        }
    }

    OPENVINO_ASSERT(compute_queue_props != queue_properties.end());

    uint32_t memory_properties_count = 0;
    OV_ZE_EXPECT(ze::zeDeviceGetMemoryProperties(device, &memory_properties_count, nullptr));

    std::vector<ze_device_memory_properties_t> device_memory_properties(memory_properties_count);
    for (auto& mp : device_memory_properties) {
        mp.stype = ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES;
    }
    OV_ZE_EXPECT(ze::zeDeviceGetMemoryProperties(device, &memory_properties_count, device_memory_properties.data()));

    ze_device_memory_access_properties_t device_memory_access_properties{ZE_STRUCTURE_TYPE_DEVICE_MEMORY_ACCESS_PROPERTIES};
    OV_ZE_EXPECT(ze::zeDeviceGetMemoryAccessProperties(device, &device_memory_access_properties));

    auto mem_properties = std::find_if(device_memory_properties.begin(), device_memory_properties.end(), [](const ze_device_memory_properties_t& p) {
        auto name = std::string(p.name);
        return name == "DDR" || name == "HBM";
    });

    ze_device_module_properties_t device_module_properties{ZE_STRUCTURE_TYPE_DEVICE_MODULE_PROPERTIES};
    ze_intel_device_module_dp_exp_properties_t dp_properties{ZE_STRUCTURE_INTEL_DEVICE_MODULE_DP_EXP_PROPERTIES, nullptr};
    if (supports_dp_properties) {
        device_module_properties.pNext = &dp_properties;
    }
    OV_ZE_EXPECT(ze::zeDeviceGetModuleProperties(device, &device_module_properties));

    ze_device_image_properties_t device_image_properties{ZE_STRUCTURE_TYPE_DEVICE_IMAGE_PROPERTIES};
    OV_ZE_EXPECT(ze::zeDeviceGetImageProperties(device, &device_image_properties));

    info.vendor_id = device_properties.vendorId;
    info.dev_name = device_properties.name;
    // ZE returns drivers version in different format than OCL
    info.driver_version = std::to_string(driver_properties.driverVersion);
    info.dev_type = (device_properties.flags & ZE_DEVICE_PROPERTY_FLAG_INTEGRATED) ? device_type::integrated_gpu : device_type::discrete_gpu;
    ze_device_cache_line_size_ext_t devCacheLineSize = {ZE_STRUCTURE_TYPE_DEVICE_CACHELINE_SIZE_EXT, nullptr};
    ze_device_cache_properties_t devCacheProps = {ZE_STRUCTURE_TYPE_DEVICE_CACHE_PROPERTIES, &devCacheLineSize};
    uint32_t count = 1;
    if (ze::zeDeviceGetCacheProperties(device, &count, &devCacheProps) == ZE_RESULT_SUCCESS) {
        info.cacheline_size = static_cast<uint32_t>(devCacheLineSize.cacheLineSize);
    }

    // Level Zero has no CL_DEVICE_MEM_BASE_ADDR_ALIGN equivalent; query it through the OCL interop
    // device when available, same as ocl_device.cpp. Falls back to 128 otherwise.
    // Compute Runtime currently defines memBaseAddressAlign as 1024 bits: https://github.com/intel/compute-runtime/blob/master/level_zero/api/opencl/source/cl_device/leo_cl_device_caps.cpp#L242
    // Its sub-buffer check converts the bit count to bytes by dividing by 8: https://github.com/intel/compute-runtime/blob/master/level_zero/api/opencl/source/mem_obj/leo_buffer.cpp#L260
    auto& ocl_interop = ze_ocl_interop::get_instance();
    if (ocl_interop.check_support(device)) {
        cl_uint bits = 0;
        if (clGetDeviceInfo(ocl_interop.find_ocl_device(device), CL_DEVICE_MEM_BASE_ADDR_ALIGN, sizeof(bits), &bits, nullptr) == CL_SUCCESS) {
            info.sub_buffer_base_alignment = std::max<uint32_t>(1, bits / 8);
        }
    }
    if (!info.sub_buffer_base_alignment.has_value()) {
        GPU_DEBUG_LOG << "WARNING: Failed to query sub-buffer base alignment through OCL interop; using 128 bytes" << std::endl;
        info.sub_buffer_base_alignment = 128;
    }

    if (!supports_eu_count) {
        OPENVINO_THROW("Failed to query execution unit count. ZE_extension_eu_count is not supported");
    }
    info.execution_units_count = eu_count_properties.numTotalEUs;

    info.gpu_frequency = device_properties.coreClockRate;

    info.supported_simd_sizes.resize(device_compute_properties.numSubGroupSizes);
    std::copy_n(device_compute_properties.subGroupSizes, device_compute_properties.numSubGroupSizes, info.supported_simd_sizes.begin());
    info.has_separate_cache = true;

    info.max_work_group_size = device_compute_properties.maxTotalGroupSize;
    info.max_work_item_sizes = {device_compute_properties.maxGroupSizeX,
                                device_compute_properties.maxGroupSizeY,
                                device_compute_properties.maxGroupSizeZ};
    info.max_local_mem_size = device_compute_properties.maxSharedLocalMemory;
    uint32_t cache_properties_count = 0;
    OV_ZE_EXPECT(ze::zeDeviceGetCacheProperties(device, &cache_properties_count, nullptr));
    info.max_global_cache_size = 0;
    if (cache_properties_count > 0) {
        std::vector<ze_device_cache_properties_t> cache_properties(cache_properties_count);
        OV_ZE_EXPECT(ze::zeDeviceGetCacheProperties(device, &cache_properties_count, cache_properties.data()));
        // Assume first property is L3 cache
        info.max_global_cache_size = cache_properties[0].cacheSize;
    }

    if (mem_properties != device_memory_properties.end()) {
        info.max_global_mem_size = mem_properties->totalSize;
        info.device_memory_ordinal = static_cast<uint32_t>(std::distance(device_memory_properties.begin(), mem_properties));
    } else {
        info.max_global_mem_size = 0;
        info.device_memory_ordinal = 0;
    }

    info.max_alloc_mem_size = device_properties.maxMemAllocSize;

    info.supports_image = device_image_properties.maxSamplers > 0;
    info.max_image2d_width = device_image_properties.maxImageDims2D;
    info.max_image2d_height = device_image_properties.maxImageDims2D;

    info.supports_fp16 = (device_module_properties.flags & ZE_DEVICE_MODULE_FLAG_FP16) != 0;
    info.supports_fp64 = (device_module_properties.flags & ZE_DEVICE_MODULE_FLAG_FP64) != 0;
    info.supports_fp16_denorms = info.supports_fp16 && (device_module_properties.fp16flags & ZE_DEVICE_FP_FLAG_DENORM) != 0;

    info.supports_cp_offload = supports_cp_offload;
    info.supports_counter_based_events = supports_counter_based_events;

    info.supports_imad = (device_module_properties.flags & ZE_DEVICE_MODULE_FLAG_DP4A) != 0;
    info.supports_immad = supports_dp_properties && (dp_properties.flags & ZE_INTEL_DEVICE_MODULE_EXP_FLAG_DPAS) != 0;

    info.supports_usm = device_memory_access_properties.hostAllocCapabilities != 0 && device_memory_access_properties.deviceAllocCapabilities != 0;
    info.supports_leo = ze_ocl_interop::get_instance().check_support(device);
    info.supports_external_memmap_sysmem = supports_external_memmap_sysmem;

    info.supports_work_group_collective_functions = false;
    info.supports_opencl_c_2_0 = false;
    info.supports_intel_planar_yuv = false;
    info.supports_khr_subgroups = true;
    info.supports_intel_subgroups = true;
    info.supports_intel_subgroups_short = true;
    info.supports_intel_subgroups_char = true;
    info.supports_intel_required_subgroup_size = true;
    // queue families correspond to ZE cmd queue ordinal and index
    info.supports_queue_families = true;

    if (supports_ip_version) {
        info.ip_version = ip_version_properties.ipVersion;
        info.gfx_ver = parse_version(ip_version_properties.ipVersion);
    }
    info.sub_device_idx = (std::numeric_limits<uint32_t>::max)();

    info.device_id = device_properties.deviceId;
    info.num_slices = device_properties.numSlices;
    info.num_sub_slices_per_slice = device_properties.numSubslicesPerSlice;
    info.num_eus_per_sub_slice = device_properties.numEUsPerSubslice;
    info.num_threads_per_eu = device_properties.numThreadsPerEU;

    info.num_ccs = compute_queue_props->numQueues;

    info.kernel_timestamp_valid_bits  = device_properties.kernelTimestampValidBits;
    info.timer_resolution  = device_properties.timerResolution;
    info.compute_queue_group_ordinal = static_cast<uint32_t>(std::distance(queue_properties.begin(), compute_queue_props));

    static_assert(ZE_MAX_DEVICE_UUID_SIZE == ov::device::UUID::MAX_UUID_SIZE, "");
    static_assert(ZE_MAX_DEVICE_LUID_SIZE_EXT == ov::device::LUID::MAX_LUID_SIZE, "");
    std::copy_n(&device_properties.uuid.id[0], ZE_MAX_DEVICE_UUID_SIZE, info.uuid.uuid.begin());

    if (supports_luid) {
        ze_device_luid_ext_properties_t luid_props{ZE_STRUCTURE_TYPE_DEVICE_LUID_EXT_PROPERTIES, nullptr};
        ze_device_properties_t device_properties{ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES, &luid_props};
        if (ze::zeDeviceGetProperties(device, &device_properties) == ZE_RESULT_SUCCESS) {
            std::copy_n(&luid_props.luid.id[0], ZE_MAX_DEVICE_LUID_SIZE_EXT, info.luid.luid.begin());
        }
    }

    info.supports_mutable_command_list = false;
    if (supports_mutable_list) {
        ze_mutable_command_list_exp_properties_t mutable_list_props = { ZE_STRUCTURE_TYPE_MUTABLE_COMMAND_LIST_EXP_PROPERTIES,  nullptr, 0, 0 };
        ze_device_properties_t device_properties{ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES, &mutable_list_props};
        if (ze::zeDeviceGetProperties(device, &device_properties) == ZE_RESULT_SUCCESS) {
            ze_mutable_command_exp_flags_t required_features = ZE_MUTABLE_COMMAND_EXP_FLAG_KERNEL_INSTRUCTION |
                                                               ZE_MUTABLE_COMMAND_EXP_FLAG_KERNEL_ARGUMENTS |
                                                               ZE_MUTABLE_COMMAND_EXP_FLAG_GROUP_COUNT |
                                                               ZE_MUTABLE_COMMAND_EXP_FLAG_GROUP_SIZE |
                                                               ZE_MUTABLE_COMMAND_EXP_FLAG_GLOBAL_OFFSET |
                                                               ZE_MUTABLE_COMMAND_EXP_FLAG_SIGNAL_EVENT |
                                                               ZE_MUTABLE_COMMAND_EXP_FLAG_WAIT_EVENTS;

            info.supports_mutable_command_list = (mutable_list_props.mutableCommandFlags & required_features) == required_features;
        }
    }
    if (supports_pci_properties) {
        ze_pci_ext_properties_t pci_properties{ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES, nullptr};
        if (ze::zeDevicePciGetPropertiesExt(device, &pci_properties) == ZE_RESULT_SUCCESS) {
            info.pci_info.pci_bus = pci_properties.address.bus;
            info.pci_info.pci_device = pci_properties.address.device;
            info.pci_info.pci_domain = pci_properties.address.domain;
            info.pci_info.pci_function = pci_properties.address.function;
        }
    }

#ifdef ENABLE_ONEDNN_FOR_GPU
    using namespace dnnl::impl::gpu::intel::jit;
    // Create temporary context just for OneDNN HW detection
    ze_context_desc_t context_desc = { ZE_STRUCTURE_TYPE_CONTEXT_DESC, nullptr, 0 };
    ze_context_handle_t context;
    OV_ZE_EXPECT(ze::zeContextCreate(driver, &context_desc, &context));
    ngen::Product product = ngen::LevelZeroCodeGenerator<ngen::HW::Unknown>::detectHWInfo(context, device);
    OV_ZE_WARN(ze::zeContextDestroy(context));
    info.arch = convert_ngen_arch(ngen::getCore(product.family));

    if (product.family == ngen::ProductFamily::Unknown) {
        info.supports_immad = false;
    }
#else  // ENABLE_ONEDNN_FOR_GPU
    info.arch = arch_from_gfx_ver(info.vendor_id, info.gfx_ver);
    OPENVINO_ASSERT(info.arch != gpu_arch::xe_hpc, "[GPU] XeHPC is not supported");
#endif  // ENABLE_ONEDNN_FOR_GPU
    info.supports_bf16 = info.supports_immad;

    return info;
}

memory_capabilities init_memory_caps(ze_device_handle_t device, const device_info& info) {
    std::vector<allocation_type> memory_caps;

    ze_device_memory_access_properties_t device_memory_access_properties{ZE_STRUCTURE_TYPE_DEVICE_MEMORY_ACCESS_PROPERTIES};
    OV_ZE_EXPECT(ze::zeDeviceGetMemoryAccessProperties(device, &device_memory_access_properties));

    if (info.supports_usm) {
        if (device_memory_access_properties.hostAllocCapabilities) {
            memory_caps.push_back(allocation_type::usm_host);
        }
        if (device_memory_access_properties.sharedSingleDeviceAllocCapabilities) {
            memory_caps.push_back(allocation_type::usm_shared);
        }
        if (device_memory_access_properties.deviceAllocCapabilities) {
            memory_caps.push_back(allocation_type::usm_device);
            if (info.supports_leo) {
                memory_caps.push_back(allocation_type::cl_mem);
            }
        }
    }
    if (info.supports_image) {
        memory_caps.push_back(allocation_type::ze_image);
    }

    return memory_capabilities(memory_caps);
}

}  // namespace


ze_device::ze_device(ze_driver_resource driver, ze_device_resource device, ze_context_resource context, bool initialize_device)
: _driver(std::move(driver))
, _device(std::move(device))
, _context(std::move(context))
, _info(init_device_info(_driver.handle(), _device.handle()))
, _mem_caps(init_memory_caps(_device.handle(), _info)) {
    OPENVINO_ASSERT(!_driver.is_empty(), "[GPU] Expected non-empty driver when creating ze_device");
    OPENVINO_ASSERT(!_device.is_empty(), "[GPU] Expected non-empty device when creating ze_device");
    if (is_initialized()) {
        ze_kernel_builder(*this).query_compiler_info(_info);
    } else if (initialize_device) {
        initialize();
    }
}

void ze_device::initialize() {
    if (is_initialized()) {
        return;
    }

    ze_context_desc_t context_desc = { ZE_STRUCTURE_TYPE_CONTEXT_DESC, nullptr, 0 };
    ze_context_handle_t ctx = nullptr;
    OV_ZE_EXPECT(ze::zeContextCreate(_driver.handle(), &context_desc, &ctx));
    _context = ze_context_resource{ctx};
    ze_kernel_builder(*this).query_compiler_info(_info);
}

bool ze_device::is_initialized() const {
    return !_context.is_empty();
}

bool ze_device::is_same(const device::ptr other) {
    auto casted = std::dynamic_pointer_cast<ze_device>(other);
    if (!casted) {
        return false;
    }

    return _device.handle() == casted->get_device().handle()
        && _driver.handle() == casted->get_driver().handle();
}

void ze_device::set_mem_caps(const memory_capabilities& memory_capabilities) {
    _mem_caps = memory_capabilities;
}

}  // namespace ze
}  // namespace cldnn
