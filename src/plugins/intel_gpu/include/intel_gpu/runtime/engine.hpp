// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "device.hpp"
#include "event.hpp"
#include "kernel.hpp"
#include "memory_caps.hpp"
#include "memory_pool.hpp"
#include "layout.hpp"
#include "execution_config.hpp"
#include "engine_configuration.hpp"
#include "kernel_builder.hpp"
#include "openvino/runtime/intel_gpu/remote_properties.hpp"

#include <memory>
#include <set>
#include <utility>
#include <string>
#include <atomic>

#ifdef ENABLE_ONEDNN_FOR_GPU
#include <oneapi/dnnl/dnnl.hpp>
#endif

namespace cldnn {

class stream;

using memory_ptr = std::shared_ptr<memory>;
using stream_ptr = std::shared_ptr<stream>;

using primitive_id = std::string;

class engine {
public:
    /// Default destructor
    virtual ~engine() = default;

    /// Returns type of the engine
    virtual engine_types type() const = 0;
    /// Returns runtime type used in the engine
    virtual runtime_types runtime_type() const = 0;
    /// Returns backend type used in the engine
    virtual backend_types backend_type() const = 0;

    /// Create memory object attached to the buffer allocated by user.
    /// @param ptr  The pointer to user allocated buffer.
    /// @note Size (in bytes) of the buffer should be equal to @p layout.bytes_count()
    /// User is responsible for buffer deallocation. Buffer lifetime should be bigger than lifetime of the memory object.
    static memory_ptr attach_memory(const layout& layout, void* ptr);

    /// Allocate gpu memory using specified @p layout and alloation @p type
    virtual memory_ptr allocate_memory(const layout& layout, allocation_type type, bool reset = true) = 0;

    /// Allocate gpu memory using specified @p layout. Allocation type is selected automatically based on engine/device configuration
    memory_ptr allocate_memory(const layout& layout, bool reset = true);

    /// Created memory object from memory @p params and reinterpred the data using specified @p layout
    virtual memory_ptr reinterpret_handle(const layout& new_layout, shared_mem_params params) = 0;

    /// Created subbuffer memory object from the other @p memory and reinterpred the data using specified @p new_layout
    virtual memory_ptr create_subbuffer(const memory& memory, const layout& new_layout, size_t byte_offset) = 0;

    /// Created memory object by wrapping a writable host-allocated layout region.
    /// Backends that support access flags should use read-write permissions.
    virtual memory_ptr create_hostbuffer(void* cpu_address, size_t data_size, allocation_type _allocation_type, layout output_layout) = 0;

    /// Created memory object by wrapping a read-only host-allocated layout region.
    /// Backends that support access flags should use read-only permissions.
    /// @param host_read_only When true, additionally hints that the host side will never write this
    ///                       memory either (e.g. it originates from a read-only file mapping)
    virtual memory_ptr create_hostbuffer(const void* cpu_address,
                                         size_t data_size,
                                         allocation_type _allocation_type,
                                         layout output_layout,
                                         bool host_read_only = false) = 0;

    /// Created memory object from the other @p memory and reinterpred the data using specified @p new_layout
    virtual memory_ptr reinterpret_buffer(const memory& memory, const layout& new_layout) = 0;

    /// Create shared memory object using user-supplied memory buffer @p buf using specified @p layout
    memory_ptr share_buffer(const layout& layout, shared_handle buf);

    // Create memory object from user-supplied shared handle e.g from system HANDLE created by DX12
    virtual memory_ptr import_buffer(const layout& layout, ov::intel_gpu::os_handle_param external_handle) = 0;

    /// Create shared memory object using user-supplied USM pointer @p usm_ptr using specified @p layout
    memory_ptr share_usm(const layout& layout, shared_handle usm_ptr);

    /// Create shared memory object using user-supplied 2D image @p img using specified @p layout
    memory_ptr share_image(const layout& layout, shared_handle img);

    /// Create shared memory object over specified @p plane of video decoder surface @p surf using specified @p layout
#ifdef _WIN32
    memory_ptr share_surface(const layout& layout, shared_handle surf, uint32_t plane);
    memory_ptr share_dx_buffer(const layout& layout, shared_handle res);
#else
    memory_ptr share_surface(const layout& layout, shared_surface surf, uint32_t plane);
#endif

    /// Checks whether two memory objects represents the same physical memory
    virtual bool is_the_same_buffer(const memory& mem1, const memory& mem2) const = 0;

    bool check_allocatable(const layout& layout, allocation_type type) const;

    /// Returns basic allocation type which will be used as a fallback when allocation type is not specified or device doesn't support some features.
    virtual allocation_type get_default_allocation_type() const = 0;

    /// Returns preferred allocation type which can be mapped to host ptr
    allocation_type get_lockable_preferred_memory_allocation_type(bool is_image_layout = false) const;

    /// Returns preferred device allocation type which may be not lockable
    allocation_type get_preferred_memory_allocation_type(bool is_image_layout = false) const;

    /// Checks if the current engine supports speicied allocation @p type
    bool supports_allocation(allocation_type type) const;

    /// Returns true if current engine supports zero copy via host buffer access
    bool can_use_host_usm_zero_copy() const;

    /// Returns true if constants are kept in usm_device memory on this engine
    bool keeps_constants_in_device_memory() const;

    /// Returns device structure which represents stores device capabilities
    const device_info& get_device_info() const;

    /// Returns device object associated with the engine
    device::ptr get_device() const;

    /// Returns L0 or OpenCL user context handle which was used to create the engine.
    virtual void* get_user_context(runtime_types rt_type) const = 0;

    /// Returns the total maximum amount of GPU memory allocated by engine in current process for all allocation types
    uint64_t get_max_used_device_memory() const;

    /// Returns the maximum amount of GPU memory allocated by engine in current process for the specified allocation @p type
    uint64_t get_max_used_device_memory(allocation_type type) const;

    /// Returns the amount of GPU memory specified allocation @p type that currently used by the engine
    uint64_t get_used_device_memory(allocation_type type) const;

    /// Returns statistics of GPU memory allocated by engine in current process for all allocation types.
    /// @note It contains information about current memory usage
    std::map<std::string, uint64_t> get_memory_statistics() const;

    /// The same, summed over every live engine of the device described by @p info (matched by UUID),
    /// whichever context created it.
    static std::map<std::string, uint64_t> get_device_memory_statistics(const device_info& info);

    /// Adds @p bytes count to currently used memory size of the specified allocation @p type
    void add_memory_used(uint64_t bytes, allocation_type type);

    /// Subtracts @p bytes count from currently used memory size of the specified allocation @p type
    void subtract_memory_used(uint64_t bytes, allocation_type type);

    /// Returns true if USM is enabled in engine config and device/driver supports required features
    bool use_unified_shared_memory() const;

    /// Returns the size of the larger of the GPU memory and CPU memory.
    uint64_t get_max_memory_size() const;

    /// Returns the size of CPU memory.
    static uint64_t get_host_memory_size();

    /// Create stream object for current engine
    virtual stream_ptr create_stream(const ExecutionConfig& config) const = 0;

    /// Creates stream object from user handle
    virtual stream_ptr create_stream(const ExecutionConfig& config, void *handle) const = 0;

    /// Returns service stream which can be used during program build and optimizations
    stream& get_service_stream() const;

    virtual std::shared_ptr<kernel_builder> create_kernel_builder() const = 0;

    virtual allocation_type detect_usm_allocation_type(const void* memory) const = 0;

    void set_enable_large_allocations(bool enable_large_allocations);

    bool get_enable_large_allocations() const;

#ifdef ENABLE_ONEDNN_FOR_GPU
    /// Creates onednn engine object which shares device and context with current engine
    virtual void create_onednn_engine(const ExecutionConfig& config) = 0;

    /// Returns onednn engine object which shares device and context with current engine
    dnnl::engine& get_onednn_engine() const;

    /// Serializes oneDNN primitive execution belonging to this engine.
    /// Workaround for MFDNN-15356: concurrent oneDNN dispatches race inside the
    /// Level Zero runtime. The state being protected is per device, so the lock
    /// is scoped to a single engine and independent devices do not wait on each
    /// other. To be removed once MFDNN-15356 is resolved.
    std::mutex& get_onednn_execution_mutex() const { return onednn_execution_mutex; }
#endif

    /// Factory method which creates engine object with impl configured by @p engine_type
    /// @param engine_type requested engine type
    /// @param runtime_type requested execution runtime for the engine. @note some runtime/engine types configurations might be unsupported
    /// @param device specifies the device which the engine is created for
    static std::shared_ptr<cldnn::engine> create(engine_types engine_type, runtime_types runtime_type, device::ptr device);

    /// Factory method which creates engine object with impl configured by @p engine_type
    /// @param engine_type requested engine type
    /// @param runtime_type requested execution runtime for the engine. @note some runtime/engine types configurations might be unsupported
    /// @note engine is created for the first device returned by devices query
    static std::shared_ptr<cldnn::engine> create(engine_types engine_type, runtime_types runtime_type);

protected:
    /// Create engine for given @p device
    engine(device::ptr device);
    const device::ptr _device;
    bool enable_large_allocations = false;
    std::unique_ptr<stream> _service_stream;

#ifdef ENABLE_ONEDNN_FOR_GPU
    mutable std::mutex onednn_mutex;
    mutable std::mutex onednn_execution_mutex;
    std::shared_ptr<dnnl::engine> _onednn_engine;
#endif

    std::array<std::atomic<uint64_t>, static_cast<size_t>(allocation_type::max_value)> _memory_usage_data{};
    std::array<std::atomic<uint64_t>, static_cast<size_t>(allocation_type::max_value)> _peak_memory_usage_data{};
};

}  // namespace cldnn
