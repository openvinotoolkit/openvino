// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "ze_common.hpp"
#include "ze_resource.hpp"
#include "ze_engine.hpp"
#include "ze_base_event.hpp"
#include "intel_gpu/runtime/memory.hpp"

#include <cassert>
#include <mutex>
#include <memory>
#include <variant>

namespace cl {
class SharedSurfLock;
}

namespace cldnn {
namespace ze {
struct lockable_gpu_mem : public memory {
    lockable_gpu_mem(engine* engine, const layout& layout, allocation_type type, std::shared_ptr<MemoryTracker> mem_tracker) :
        memory(engine, layout, type, mem_tracker),
        _lock_count(0),
        _mapped_ptr(nullptr),
        _copy_back_to_device(false) {}

    void* lock(const stream& stream, mem_lock_type type) override final {
        if (stream.get_recorder()->stop_recording()) {
            GPU_DEBUG_TRACE << "[REC] Recording interrupted by memory::lock" << std::endl;
        }
        return lock_impl(stream, type);
    }
protected:
    virtual void* lock_impl(const stream& stream, mem_lock_type type) = 0;

    std::mutex _mutex;
    unsigned _lock_count;
    void* _mapped_ptr;
    bool _copy_back_to_device;
};

struct gpu_usm : public lockable_gpu_mem{
    gpu_usm(ze_engine* engine, const layout& new_layout, ze_usm_resource usm_buffer, allocation_type type, std::shared_ptr<MemoryTracker> mem_tracker);
    gpu_usm(ze_engine* engine, const layout& new_layout, ze_usm_resource usm_buffer, std::shared_ptr<MemoryTracker> mem_tracker);
    gpu_usm(ze_engine* engine, const layout& layout, allocation_type type);

    void unlock(const stream& stream) override;

    event::ptr fill(stream& stream, unsigned char pattern, const std::vector<event::ptr>& dep_events = {}, bool blocking = true) override;
    event::ptr fill(stream& stream, const std::vector<event::ptr>& dep_events = {}, bool blocking = true) override;
    shared_mem_params get_internal_params(runtime_types rt_type) const override;
    void* buffer_ptr() const override;
    ze_usm_resource get_resource() const { return _buffer; }
    // Resource that owns the underlying allocation: the parent's resource for sub-buffers, otherwise own resource.
    ze_usm_resource get_owning_resource() const { return _parent_buffer.is_empty() ? _buffer : _parent_buffer; }
    // Sub-buffers borrow the parent's pointer, so keep the owning resource alive for the sub-buffer lifetime.
    void set_parent_resource(ze_usm_resource parent) { _parent_buffer = std::move(parent); }

    event::ptr copy_from(stream& stream, const void* data_ptr, size_t src_offset, size_t dst_offset, size_t size, bool blocking) override;
    event::ptr copy_from(stream& stream, const memory& src_mem, size_t src_offset, size_t dst_offset, size_t size, bool blocking) override;
    event::ptr copy_to(stream& stream, void* data_ptr, size_t src_offset, size_t dst_offset, size_t size, bool blocking) const override;
#ifdef ENABLE_ONEDNN_FOR_GPU
    dnnl::memory get_onednn_memory(dnnl::memory::desc desc, int64_t offset) const override;
    dnnl::memory get_onednn_grouped_memory(dnnl::memory::desc desc, const memory& offsets) const override;
#endif

    static allocation_type detect_allocation_type(const ze_engine* engine, const void* mem_ptr);
    static allocation_type detect_allocation_type(const ze_engine* engine, ze_usm_resource buffer);

protected:
    void* lock_impl(const stream& stream, mem_lock_type type) override;

    mutable ze_usm_resource _buffer;
    ze_usm_resource _host_buffer;
    ze_usm_resource _parent_buffer;
};

struct gpu_image2d : public lockable_gpu_mem {
    gpu_image2d(ze_engine* engine, const layout& new_layout, ze_image_resource image, std::shared_ptr<MemoryTracker> mem_tracker);
    gpu_image2d(ze_engine* engine, const layout& layout);

    void unlock(const stream& stream) override;
    event::ptr fill(stream& stream, unsigned char pattern, const std::vector<event::ptr>& dep_events = {}, bool blocking = true) override;
    shared_mem_params get_internal_params(runtime_types rt_type) const override;
    ze_image_handle_t get_handle() const {
        OPENVINO_ASSERT(0 == _lock_count, "[GPU] Cannot get image handle when memory is locked");
        return _image_holder.handle();
    }
    ze_image_resource get_resource() const { return _image_holder; }

    event::ptr copy_from(stream& stream, const void* data_ptr, size_t src_offset = 0, size_t dst_offset = 0, size_t size = 0, bool blocking = true) override;
    event::ptr copy_from(stream& stream, const memory& src_mem, size_t src_offset = 0, size_t dst_offset = 0, size_t size = 0, bool blocking = true) override;
    event::ptr copy_to(stream& stream, void* data_ptr, size_t src_offset = 0, size_t dst_offset = 0, size_t size = 0, bool blocking = true) const override;

protected:
    void* lock_impl(const stream& stream, mem_lock_type type) override;

    mutable ze_image_resource _image_holder;
    ze_usm_resource _host_buffer;
    size_t _width;
    size_t _height;
    bool _needs_write_back;
};

#ifdef _WIN32
struct gpu_dx_buffer : public gpu_usm {
    gpu_dx_buffer(ze_engine* engine, const layout& new_layout, shared_mem_params params);
    shared_mem_params get_internal_params(runtime_types rt_type) const override;

private:
    void* _device;
    void* _resource;
};
#endif

struct gpu_media_buffer : public gpu_image2d {
    using d3d11_texture_t = void*;
    using va_surface_t = uint32_t;
    gpu_media_buffer(ze_engine* engine, const layout& new_layout, shared_mem_params params);
    shared_mem_params get_internal_params(runtime_types rt_type) const override;
private:
    void* _device;
    std::variant<d3d11_texture_t, va_surface_t> _surface;
    uint32_t _plane;
};

struct gpu_buffer_from_handle : public gpu_usm {
    gpu_buffer_from_handle(ze_engine* engine, const layout& layout, ov::intel_gpu::os_handle_param external_handle);
};

struct ze_surfaces_lock : public surfaces_lock {
    ze_surfaces_lock(std::vector<memory::ptr> mem, const stream& stream);
    ~ze_surfaces_lock() override = default;
private:
    std::unique_ptr<cl::SharedSurfLock> _lock = nullptr;
};

}  // namespace ze
}  // namespace cldnn
