// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/runtime/debug_configuration.hpp"
#include "intel_gpu/runtime/error_handler.hpp"
#include "intel_gpu/runtime/memory.hpp"
#include "intel_gpu/runtime/utils.hpp"
#include "runtime_common.hpp"
#include "ocl_memory.hpp"
#include "ocl_engine.hpp"
#include "ocl_stream.hpp"
#include "ocl_event.hpp"
#include <algorithm>
#include <stdexcept>
#include <vector>

#ifdef ENABLE_ONEDNN_FOR_GPU
#include <oneapi/dnnl/dnnl_ocl.hpp>
#endif

#define TRY_CATCH_CL_ERROR(...)               \
    try {                                     \
        __VA_ARGS__;                          \
    } catch (cl::Error const& err) {          \
        OPENVINO_THROW(OCL_ERR_MSG_FMT(err)); \
    }

namespace cldnn {
namespace ocl {

static inline cldnn::event::ptr create_event(stream& stream, size_t bytes_count, bool need_user_event) {
    if (bytes_count == 0) {
        GPU_DEBUG_TRACE_DETAIL << "Skip memory operation for 0 size tensor" << std::endl;
        return nullptr;
    }

    return need_user_event ? nullptr : stream.create_base_event();
}

static int get_cl_map_type(mem_lock_type type) {
    switch (type) {
        case mem_lock_type::read:
            return CL_MAP_READ;
        case mem_lock_type::write:
            return CL_MAP_WRITE;
        case mem_lock_type::read_write:
            return CL_MAP_READ | CL_MAP_WRITE;
        default:
            throw std::runtime_error("Unsupported lock type for cl_memory buffer\n");
    }
}

gpu_buffer::gpu_buffer(ocl_engine* engine, const layout& layout) : memory(engine, layout, allocation_type::cl_mem, nullptr) {
    const auto actual_bytes_count = std::max<size_t>(_bytes_count, 1);
    _buffer = cl::Buffer(engine->get_cl_context(), CL_MEM_READ_WRITE, actual_bytes_count);
    m_mem_tracker = std::make_shared<MemoryTracker>(engine, _buffer.get(), actual_bytes_count, allocation_type::cl_mem);
}

gpu_buffer::gpu_buffer(ocl_engine* engine,
                       const layout& new_layout,
                       const cl::Buffer& buffer,
                       std::shared_ptr<MemoryTracker> mem_tracker)
    : memory(engine, new_layout, allocation_type::cl_mem, mem_tracker)
    , _buffer(buffer) {}

void* gpu_buffer::lock(const stream& stream, mem_lock_type type) {
    const auto& cl_stream = downcast<const ocl_stream>(stream);
    std::lock_guard<std::mutex> locker(_mutex);
    if (0 == _lock_count && size() != 0) {
        try {
             _mapped_ptr = cl_stream.get_cl_queue().enqueueMapBuffer(_buffer, CL_TRUE, get_cl_map_type(type), 0, size());
        } catch (cl::Error const& err) {
            OPENVINO_THROW(OCL_ERR_MSG_FMT(err));
        }
    }
    _lock_count++;
    return _mapped_ptr;
}

void gpu_buffer::unlock(const stream& stream) {
    const auto& cl_stream = downcast<const ocl_stream>(stream);
    std::lock_guard<std::mutex> locker(_mutex);
    _lock_count--;
    if (0 == _lock_count && _mapped_ptr != nullptr) {
        try {
            cl::Event ev;
            cl_stream.get_cl_queue().enqueueUnmapMemObject(_buffer, _mapped_ptr, nullptr, &ev);
            ev.wait();
        } catch (cl::Error const& err) {
            OPENVINO_THROW(OCL_ERR_MSG_FMT(err));
        }
        _mapped_ptr = nullptr;
    }
}

event::ptr gpu_buffer::fill(stream& stream, const std::vector<event::ptr>& dep_events, bool blocking) {
    return fill(stream, 0, dep_events, blocking);
}

event::ptr gpu_buffer::fill(stream& stream, unsigned char pattern, const std::vector<event::ptr>& dep_events, bool blocking) {
    if (_bytes_count == 0) {
        GPU_DEBUG_TRACE_DETAIL << "Skip EnqueueMemcpy for 0 size tensor" << std::endl;
        return nullptr;
    }
    auto& cl_stream = downcast<ocl_stream>(stream);
    auto ev = stream.create_base_event();
    auto& ev_ocl = downcast<ocl_event>(ev.get())->get();
    auto dep_ev_ocl = utils::get_cl_events(dep_events);
    try {
        cl_stream.get_cl_queue().enqueueFillBuffer<unsigned char>(_buffer,
                                                                  pattern,
                                                                  0,
                                                                  size(),
                                                                  dep_ev_ocl.empty() ? nullptr : &dep_ev_ocl,
                                                                  &ev_ocl);
        if (blocking) {
            ev_ocl.wait();
        }
    } catch (cl::Error const& err) {
        OPENVINO_THROW(OCL_ERR_MSG_FMT(err));
    }

    return ev;
}

shared_mem_params gpu_buffer::get_internal_params(runtime_types rt_type) const {
    OPENVINO_ASSERT(rt_type == runtime_types::ocl, "[GPU] Can not provide internal params for non-OCL runtime");
    const auto* cl_engine = downcast<const ocl_engine>(_engine);
    return {shared_mem_type::shared_mem_buffer, static_cast<shared_handle>(cl_engine->get_cl_context().get()), nullptr,
            static_cast<shared_handle>(_buffer.get()),
#ifdef _WIN32
        nullptr,
#else
        0,
#endif
        0};
}

event::ptr gpu_buffer::copy_from(stream& stream, const void* data_ptr, size_t src_offset, size_t dst_offset, size_t size, bool blocking) {
    auto result_event = create_event(stream, size, blocking);
    if (size == 0) {
        return result_event;
    }

    check_boundaries(SIZE_MAX, src_offset, _bytes_count, dst_offset, size, "gpu_buffer::copy_from(void*)");

    auto* cl_stream = downcast<ocl_stream>(&stream);
    auto* cl_event = blocking ? nullptr : &downcast<ocl_event>(result_event.get())->get();
    const auto* src_ptr = reinterpret_cast<const char*>(data_ptr) + src_offset;

    TRY_CATCH_CL_ERROR(cl_stream->get_cl_queue().enqueueWriteBuffer(_buffer, blocking, dst_offset, size, src_ptr, nullptr, cl_event))

    return result_event;
}

event::ptr gpu_buffer::copy_from(stream& stream, const memory& src_mem, size_t src_offset, size_t dst_offset, size_t size, bool blocking) {
    auto result_event = create_event(stream, size, false);
    if (size == 0) {
        return result_event;
    }

    check_boundaries(src_mem.size(), src_offset, _bytes_count, dst_offset, size, "gpu_buffer::copy_from(memory&)");

    if (src_mem.get_allocation_type() == allocation_type::cl_mem) {
        OPENVINO_ASSERT(!src_mem.get_layout().format.is_image_2d());

        if (src_mem.get_engine() == this->get_engine()) {
            auto* cl_stream = downcast<ocl_stream>(&stream);
            const auto* cl_mem_buffer = downcast<const gpu_buffer>(&src_mem);
            auto* ev_ocl = &downcast<ocl_event>(result_event.get())->get();

            TRY_CATCH_CL_ERROR(
                cl_stream->get_cl_queue().enqueueCopyBuffer(cl_mem_buffer->get_buffer(), get_buffer(), src_offset, dst_offset, size, nullptr, ev_ocl));

            if (blocking) {
                result_event->wait();
            }

            return result_event;
        }
    } else if (memory_capabilities::is_usm_type(src_mem.get_allocation_type())) {
        if (src_mem.get_allocation_type() != allocation_type::usm_device && src_mem.get_engine() == this->get_engine()) {
            const auto* usm_mem = downcast<const gpu_usm>(&src_mem);
            return copy_from(stream, usm_mem->buffer_ptr(), src_offset, dst_offset, size, blocking);
        }
    } else {
        OPENVINO_THROW("[GPU] Unsupported buffer type for gpu_buffer::copy_from() function");
    }

    // Fallback host-staging branch for cross-engine transfers or usm_device -> cl_mem copies.
    // D2H copy must execute on the source engine's own service stream to prevent the destination GPU queue
    // from attempting to access foreign VRAM or mismatched OpenCL contexts.
    auto tmp_buf = std::make_shared<std::vector<char>>(size);
    auto& src_stream = src_mem.get_engine()->get_service_stream();
    src_mem.copy_to(src_stream, tmp_buf->data(), src_offset, 0, size, true);

    GPU_DEBUG_TRACE_DETAIL << "Suboptimal copy call from " << src_mem.get_allocation_type() << " to " << get_allocation_type() << "\n";
    auto res_event = copy_from(stream, tmp_buf->data(), 0, dst_offset, size, blocking);
    if (!blocking && res_event) {
        res_event->add_event_handler([tmp_buf](void*) {}, nullptr);
    }
    return res_event;
}

event::ptr gpu_buffer::copy_to(stream& stream, void* data_ptr, size_t src_offset, size_t dst_offset, size_t size, bool blocking) const {
    auto result_event = create_event(stream, size, blocking);
    if (size == 0) {
        return result_event;
    }

    check_boundaries(_bytes_count, src_offset, SIZE_MAX, dst_offset, size, "gpu_buffer::copy_to(void*)");

    auto* cl_stream = downcast<ocl_stream>(&stream);
    auto* cl_event = blocking ? nullptr : &downcast<ocl_event>(result_event.get())->get();
    auto* dst_ptr = reinterpret_cast<char*>(data_ptr) + dst_offset;

    TRY_CATCH_CL_ERROR(cl_stream->get_cl_queue().enqueueReadBuffer(_buffer, blocking, src_offset, size, dst_ptr, nullptr, cl_event));

    return result_event;
}

#ifdef ENABLE_ONEDNN_FOR_GPU
dnnl::memory gpu_buffer::get_onednn_memory(dnnl::memory::desc desc, int64_t offset) const {
#ifdef OV_GPU_VENDOR_INTEL
    auto onednn_engine = _engine->get_onednn_engine();
    dnnl::memory dnnl_mem(desc, onednn_engine, DNNL_MEMORY_NONE);
#ifdef OV_GPU_WITH_ZE_RT
    OPENVINO_THROW("[GPU] Using OCL OneDNN API with Level Zero runtime");
#else
    dnnl::ocl_interop::set_mem_object(dnnl_mem, _buffer.get());
#endif
    return dnnl_mem;
#else
    OPENVINO_THROW("[GPU] get_onednn_memory can be used for Intel GPUs only");
#endif
}

dnnl::memory gpu_buffer::get_onednn_grouped_memory(dnnl::memory::desc desc, const memory& offsets) const {
    OPENVINO_THROW("[GPU] Grouped memory is not supported for gpu_buffer.");
}
#endif

gpu_buffer_from_handle::~gpu_buffer_from_handle() {
    try {
        const auto* cl_engine = downcast<const ocl_engine>(_engine);
        cl_engine->release_external_memory(static_cast<cl_mem>(_buffer.get()));
    } catch (const std::exception& ex) {
        GPU_DEBUG_LOG << "[GPU] ~gpu_buffer_from_handle: release_external_memory failed: " << ex.what() << std::endl;
    } catch (...) {
        GPU_DEBUG_LOG << "[GPU] ~gpu_buffer_from_handle: release_external_memory failed: unknown exception" << std::endl;
    }
}

gpu_image2d::gpu_image2d(ocl_engine* engine, const layout& layout)
    : memory(engine, layout, allocation_type::cl_mem, nullptr)
    , _width(0)
    , _height(0)
    , _row_pitch(0)
    , _slice_pitch(0) {
    cl_channel_type type = layout.data_type == data_types::f16 ? CL_HALF_FLOAT : CL_FLOAT;
    cl_channel_order order = CL_R;
    switch (layout.format) {
        case format::image_2d_weights_c1_b_fyx:
            _width = layout.batch();
            _height = layout.spatial(0) * layout.feature() * layout.spatial(1);
            break;
        case format::image_2d_weights_winograd_6x3_s1_fbxyb:
            _height = layout.feature();
            _width = layout.spatial(0) * layout.batch() * layout.spatial(1) * 8 / 3;
            break;
        case format::image_2d_weights_winograd_6x3_s1_xfbyb:
            _height = layout.feature() * layout.spatial(0) * 8 / 3;
            _width = layout.batch() * layout.spatial(1);
            break;
        case format::image_2d_weights_c4_fyx_b:
            _width = layout.batch();
            _height = layout.spatial(0) * layout.feature() * layout.spatial(1);
            order = CL_RGBA;
            break;
        case format::image_2d_rgba:
            _width = layout.spatial(0);
            _height = layout.spatial(1);
            order = CL_RGBA;
            if (layout.feature() != 3 && layout.feature() != 4) {
                CLDNN_ERROR_MESSAGE("2D image allocation", "invalid number of channels in image_2d_rgba input image (should be 3 or 4)!");
            }
            type = CL_UNORM_INT8;
            break;
        case format::nv12:
        {
            // [NHWC] dimensions order
            auto shape = layout.get_shape();
            _width = shape[2];
            _height = shape[1];
            if (shape[3] == 2) {
                order = CL_RG;
            } else if (shape[3] > 2) {
                CLDNN_ERROR_MESSAGE("2D image allocation", "invalid number of channels in NV12 input image!");
            }
            type = CL_UNORM_INT8;
            break;
        }
        default:
            CLDNN_ERROR_MESSAGE("2D image allocation", "unsupported image type!");
    }

    cl::ImageFormat imageFormat(order, type);
    _buffer = cl::Image2D(engine->get_cl_context(), CL_MEM_READ_WRITE, imageFormat, _width, _height, 0);
    size_t elem_size = _buffer.getImageInfo<CL_IMAGE_ELEMENT_SIZE>();
    _bytes_count = elem_size * _width * _height;
    m_mem_tracker = std::make_shared<MemoryTracker>(engine, _buffer.get(), layout.bytes_count(), allocation_type::cl_mem);
}

gpu_image2d::gpu_image2d(ocl_engine* engine,
                         const layout& new_layout,
                         const cl::Image2D& buffer,
                         std::shared_ptr<MemoryTracker> mem_tracker)
    : memory(engine, new_layout, allocation_type::cl_mem, mem_tracker),
      _buffer(buffer) {
    _width = _buffer.getImageInfo<CL_IMAGE_WIDTH>();
    _height = _buffer.getImageInfo<CL_IMAGE_HEIGHT>();
    _row_pitch = _buffer.getImageInfo<CL_IMAGE_ROW_PITCH>();
    _slice_pitch = _buffer.getImageInfo<CL_IMAGE_SLICE_PITCH>();
}

event::ptr gpu_image2d::fill(stream& stream, const std::vector<event::ptr>& dep_events, bool blocking) {
    return fill(stream, 0, dep_events, blocking);
}

event::ptr gpu_image2d::fill(stream& stream, unsigned char pattern, const std::vector<event::ptr>& dep_events, bool blocking) {
    if (_bytes_count == 0) {
        GPU_DEBUG_TRACE_DETAIL << "Skip EnqueueMemcpy for 0 size tensor" << std::endl;
        return nullptr;
    }
    auto& cl_stream = downcast<ocl_stream>(stream);
    auto ev = stream.create_base_event();
    auto& ev_ocl = downcast<ocl_event>(ev.get())->get();
    auto dep_ev_ocl = utils::get_cl_events(dep_events);
    cl_uint4 pattern_uint4 = {{pattern, pattern, pattern, pattern}};
    try {
        cl_stream.get_cl_queue().enqueueFillImage(_buffer,
                                                  pattern_uint4,
                                                  {0, 0, 0},
                                                  {_width, _height, 1},
                                                  dep_ev_ocl.empty() ? nullptr : &dep_ev_ocl,
                                                  &ev_ocl);
        if (blocking) {
            ev_ocl.wait();
        }
    } catch (cl::Error const& err) {
        OPENVINO_THROW(OCL_ERR_MSG_FMT(err));
    }
    // TODO: do we need sync here?
    cl_stream.finish();

    return ev;
}

void* gpu_image2d::lock(const stream& stream, mem_lock_type type) {
    const auto& cl_stream = downcast<const ocl_stream>(stream);
    std::lock_guard<std::mutex> locker(_mutex);
    if (0 == _lock_count) {
        try {
            _mapped_ptr = cl_stream.get_cl_queue()
                    .enqueueMapImage(_buffer,
                                    CL_TRUE,
                                    get_cl_map_type(type),
                                    {0, 0, 0},
                                    {_width, _height, 1},
                                    &_row_pitch,
                                    &_slice_pitch);
        } catch (cl::Error const& err) {
            OPENVINO_THROW(OCL_ERR_MSG_FMT(err));
        }
    }
    _lock_count++;
    return _mapped_ptr;
}

void gpu_image2d::unlock(const stream& stream) {
    const auto& cl_stream = downcast<const ocl_stream>(stream);
    std::lock_guard<std::mutex> locker(_mutex);
    _lock_count--;
    if (0 == _lock_count) {
        try {
            cl::Event ev;
            cl_stream.get_cl_queue().enqueueUnmapMemObject(_buffer, _mapped_ptr, nullptr, &ev);
            ev.wait();
        } catch (cl::Error const& err) {
            OPENVINO_THROW(OCL_ERR_MSG_FMT(err));
        }
        _mapped_ptr = nullptr;
    }
}


shared_mem_params gpu_image2d::get_internal_params(runtime_types rt_type) const {
    OPENVINO_ASSERT(rt_type == runtime_types::ocl, "[GPU] gpu_image2d can not provide internal params for non-OCL runtime");
    const auto* cl_engine = downcast<const ocl_engine>(_engine);
    return {shared_mem_type::shared_mem_image, static_cast<shared_handle>(cl_engine->get_cl_context().get()), nullptr,
            static_cast<shared_handle>(_buffer.get()),
#ifdef _WIN32
        nullptr,
#else
        0,
#endif
        0};
}

event::ptr gpu_image2d::copy_from(stream& stream, const void* data_ptr, size_t src_offset, size_t dst_offset, size_t size, bool blocking) {
    auto result_event = create_event(stream, size, blocking);
    if (size == 0) {
        return result_event;
    }

    OPENVINO_ASSERT(dst_offset == 0, "[GPU] Unsupported dst_offset value for gpu_image2d::copy_from() function");
    OPENVINO_ASSERT(size == _bytes_count, "[GPU] Unsupported data_size value for gpu_image2d::copy_from() function");

    auto* cl_stream = downcast<ocl_stream>(&stream);
    auto* cl_event = blocking ? nullptr : &downcast<ocl_event>(result_event.get())->get();
    const auto* src_ptr = reinterpret_cast<const char*>(data_ptr) + src_offset;

    TRY_CATCH_CL_ERROR(
        cl_stream->get_cl_queue().enqueueWriteImage(_buffer, blocking, {0, 0, 0}, {_width, _height, 1}, _row_pitch, _slice_pitch, src_ptr, nullptr, cl_event));

    return result_event;
}

event::ptr gpu_image2d::copy_from(stream& stream, const memory& src_mem, size_t src_offset, size_t dst_offset, size_t size, bool blocking) {
    auto result_event = create_event(stream, size, false);
    if (size == 0) {
        return result_event;
    }

    OPENVINO_ASSERT(src_mem.get_layout().format.is_image_2d(), "Unsupported buffer type for gpu_image2d::copy_from() function");
    OPENVINO_ASSERT(src_offset == 0, "[GPU] Unsupported dst_offset value for gpu_image2d::copy_from() function");
    OPENVINO_ASSERT(dst_offset == 0, "[GPU] Unsupported dst_offset value for gpu_image2d::copy_from() function");
    OPENVINO_ASSERT(size == _bytes_count, "[GPU] Unsupported data_size value for gpu_image2d::copy_from() function");

    auto* cl_stream = downcast<ocl_stream>(&stream);
    auto* cl_event = &downcast<ocl_event>(result_event.get())->get();
    const auto* cl_image_mem = downcast<const gpu_image2d>(&src_mem);

    TRY_CATCH_CL_ERROR(
        cl_stream->get_cl_queue().enqueueCopyImage(cl_image_mem->get_buffer(), get_buffer(), {0, 0, 0}, {0, 0, 0}, {_width, _height, 1}, nullptr, cl_event));

    if (blocking) {
        cl_event->wait();
    }

    return result_event;
}

event::ptr gpu_image2d::copy_to(stream& stream, void* data_ptr, size_t src_offset, size_t dst_offset, size_t size, bool blocking) const {
    auto result_event = create_event(stream, size, blocking);
    if (size == 0) {
        return result_event;
    }

    OPENVINO_ASSERT(src_offset == 0, "[GPU] Unsupported src_offset value for gpu_image2d::copy_from() function");
    OPENVINO_ASSERT(size == _bytes_count, "[GPU] Unsupported data_size value for gpu_image2d::copy_from() function");

    auto* cl_stream = downcast<ocl_stream>(&stream);
    auto* cl_event = blocking ? nullptr : &downcast<ocl_event>(result_event.get())->get();
    auto* dst_ptr = reinterpret_cast<char*>(data_ptr) + dst_offset;

    TRY_CATCH_CL_ERROR(
        cl_stream->get_cl_queue().enqueueReadImage(_buffer, blocking, {0, 0, 0}, {_width, _height, 1}, _row_pitch, _slice_pitch, dst_ptr, nullptr, cl_event));

    return result_event;
}

gpu_media_buffer::gpu_media_buffer(ocl_engine* engine,
                                   const layout& new_layout,
                                   shared_mem_params params)
    : gpu_image2d(engine, new_layout, cl::ImageVA(engine->get_cl_context(), CL_MEM_READ_WRITE, params.surface, params.plane), nullptr),
    device(params.user_device),
    surface(params.surface),
    plane(params.plane) { }

shared_mem_params gpu_media_buffer::get_internal_params(runtime_types rt_type) const {
    OPENVINO_ASSERT(rt_type == runtime_types::ocl, "[GPU] gpu_media_buffer can not provide internal params for non-OCL runtime");
    const auto* cl_engine = downcast<const ocl_engine>(_engine);
    return {shared_mem_type::shared_mem_vasurface, static_cast<shared_handle>(cl_engine->get_cl_context().get()), device,
            static_cast<shared_handle>(_buffer.get()), surface, plane };
}

#ifdef _WIN32
gpu_dx_buffer::gpu_dx_buffer(ocl_engine* engine,
                             const layout& new_layout,
                             shared_mem_params params)
    : gpu_buffer(engine, new_layout,
                cl::BufferDX(engine->get_cl_context(), CL_MEM_READ_WRITE, params.mem), nullptr),
    device(params.user_device),
    resource(params.mem) { }

shared_mem_params gpu_dx_buffer::get_internal_params(runtime_types rt_type) const {
    OPENVINO_ASSERT(rt_type == runtime_types::ocl, "[GPU] gpu_dx_buffer can not provide internal params for non-OCL runtime");
    auto cl_engine = downcast<const ocl_engine>(_engine);
    return {shared_mem_type::shared_mem_dxbuffer, static_cast<shared_handle>(cl_engine->get_cl_context().get()), device,
            static_cast<shared_handle>(_buffer.get()), resource, 0 };
}
#endif

gpu_usm::gpu_usm(ocl_engine* engine, const layout& new_layout, const cl::UsmMemory& buffer, allocation_type type, std::shared_ptr<MemoryTracker> mem_tracker)
    : memory(engine, new_layout, type, mem_tracker)
    , _buffer(buffer)
    , _host_buffer(engine->get_usm_helper()) {
}

gpu_usm::gpu_usm(ocl_engine* engine, const layout& new_layout, const cl::UsmMemory& buffer, std::shared_ptr<MemoryTracker> mem_tracker)
    : memory(engine, new_layout, detect_allocation_type(engine, buffer), mem_tracker)
    , _buffer(buffer)
    , _host_buffer(engine->get_usm_helper()) {
}

gpu_usm::gpu_usm(ocl_engine* engine, const layout& layout, allocation_type type)
    : memory(engine, layout, type, nullptr)
    , _buffer(engine->get_usm_helper())
    , _host_buffer(engine->get_usm_helper()) {
    auto actual_bytes_count = _bytes_count;
    if (actual_bytes_count == 0) {
        actual_bytes_count = 1;
    }

    std::vector<cl_mem_properties_intel> properties = {0};
    if (engine->get_enable_large_allocations()) {
        properties = {CL_MEM_FLAGS, CL_MEM_ALLOW_UNRESTRICTED_SIZE_INTEL, 0};
    }

    switch (get_allocation_type()) {
    case allocation_type::usm_host:
        _buffer.allocateHost(actual_bytes_count, properties.data());
        break;
    case allocation_type::usm_shared:
        _buffer.allocateShared(actual_bytes_count, properties.data());
        break;
    case allocation_type::usm_device:
        _buffer.allocateDevice(actual_bytes_count, properties.data());
        break;
    default:
        OPENVINO_THROW("[GPU] gpu_usm allocation type: unknown unified shared memory type!");
    }

    m_mem_tracker = std::make_shared<MemoryTracker>(engine, _buffer.get(), actual_bytes_count, type);
}

void* gpu_usm::lock(const stream& stream, mem_lock_type type) {
    std::lock_guard<std::mutex> locker(_mutex);
    if (0 == _lock_count) {
        const auto& cl_stream = downcast<const ocl_stream>(stream);
        if (get_allocation_type() == allocation_type::usm_device && _bytes_count == 0) {
            _mapped_ptr = nullptr;
        } else if (get_allocation_type() == allocation_type::usm_device) {
            GPU_DEBUG_LOG << "Copy usm_device buffer to host buffer." << std::endl;
            _host_buffer.allocateHost(_bytes_count);
            // Always copy device data to host buffer (treat write as read_write internally).
            // This ensures the host buffer always has valid data, making nested locks safe.
            try {
                cl_stream.get_usm_helper().enqueue_memcpy(cl_stream.get_cl_queue(), _host_buffer.get(), _buffer.get(), _bytes_count, CL_TRUE);
            } catch (cl::Error const& err) {
                OPENVINO_THROW(OCL_ERR_MSG_FMT(err));
            }
            _host_buffer_has_device_data = true;
            _copy_back_to_device = (type != mem_lock_type::read);
            _mapped_ptr = _host_buffer.get();
        } else {
            _mapped_ptr = _buffer.get();
        }
    } else if (get_allocation_type() == allocation_type::usm_device && _bytes_count != 0) {
        if (type != mem_lock_type::read) {
            _copy_back_to_device = true;
        }
    }
    _lock_count++;
    return _mapped_ptr;
}

void gpu_usm::unlock(const stream& stream) {
    std::lock_guard<std::mutex> locker(_mutex);
    OPENVINO_ASSERT(_lock_count != 0, "[GPU] Trying to unlock an already unlocked buffer");
    _lock_count--;
    if (0 == _lock_count) {
        if (get_allocation_type() == allocation_type::usm_device && _bytes_count != 0) {
            if (_copy_back_to_device) {
                const auto& cl_stream = downcast<const ocl_stream>(stream);
                try {
                    cl_stream.get_usm_helper().enqueue_memcpy(cl_stream.get_cl_queue(), _buffer.get(), _host_buffer.get(), _bytes_count, CL_TRUE);
                } catch (cl::Error const& err) {
                    OPENVINO_THROW(OCL_ERR_MSG_FMT(err));
                }
            }
            _host_buffer.freeMem();
            _copy_back_to_device = false;
            _host_buffer_has_device_data = false;
        }
        _mapped_ptr = nullptr;
    }
}

event::ptr gpu_usm::fill(stream& stream, unsigned char pattern, const std::vector<event::ptr>& dep_events, bool blocking) {
    if (_bytes_count == 0) {
        GPU_DEBUG_TRACE_DETAIL << "Skip gpu_usm::fill for 0 size tensor" << std::endl;
        return nullptr;
    }
    auto& cl_stream = downcast<ocl_stream>(stream);
    auto ev = stream.create_base_event();
    auto& ev_ocl = downcast<ocl_event>(ev.get())->get();
    auto dep_ev_ocl = utils::get_cl_events(dep_events);
    try {
        cl_int err = cl_stream.get_usm_helper().enqueue_fill_mem(cl_stream.get_cl_queue(),
                                                                 _buffer.get(),
                                                                 static_cast<const void*>(&pattern),
                                                                 sizeof(unsigned char),
                                                                 _bytes_count,
                                                                 dep_ev_ocl.empty() ? nullptr : &dep_ev_ocl,
                                                                 &ev_ocl);
        OPENVINO_ASSERT(err == CL_SUCCESS, "[GPU] clEnqueueMemFillINTEL failed with error code: ", err);
        if (blocking) {
            ev_ocl.wait();
        }
    } catch (cl::Error const& err) {
        OPENVINO_THROW(OCL_ERR_MSG_FMT(err));
    }

    return ev;
}

event::ptr gpu_usm::fill(stream& stream, const std::vector<event::ptr>& dep_events, bool blocking) {
    return fill(stream, 0, dep_events, blocking);
}

event::ptr gpu_usm::copy_from(stream& stream, const void* data_ptr, size_t src_offset, size_t dst_offset, size_t size, bool blocking) {
    auto result_event = create_event(stream, size, blocking);
    if (size == 0) {
        return result_event;
    }

    check_boundaries(SIZE_MAX, src_offset, _bytes_count, dst_offset, size, "gpu_usm::copy_from(void*)");

    auto* cl_stream = downcast<ocl_stream>(&stream);
    auto* cl_event = blocking ? nullptr : &downcast<ocl_event>(result_event.get())->get();
    const auto* src_ptr = reinterpret_cast<const char*>(data_ptr) + src_offset;
    auto* dst_ptr = reinterpret_cast<char*>(buffer_ptr()) + dst_offset;

    TRY_CATCH_CL_ERROR(cl_stream->get_usm_helper().enqueue_memcpy(cl_stream->get_cl_queue(), dst_ptr, src_ptr, size, blocking, nullptr, cl_event));

    return result_event;
}

event::ptr gpu_usm::copy_from(stream& stream, const memory& src_mem, size_t src_offset, size_t dst_offset, size_t size, bool blocking) {
    auto result_event = create_event(stream, size, blocking);
    if (size == 0) {
        return result_event;
    }

    check_boundaries(src_mem.size(), src_offset, _bytes_count, dst_offset, size, "gpu_usm::copy_from(memory&)");

    auto* cl_stream = downcast<ocl_stream>(&stream);
    auto* cl_event = blocking ? nullptr : &downcast<ocl_event>(result_event.get())->get();

    if (src_mem.get_allocation_type() == allocation_type::cl_mem) {
        if (src_mem.get_engine() == this->get_engine() && this->get_allocation_type() != allocation_type::usm_device) {
            const auto* cl_mem_buffer = downcast<const gpu_buffer>(&src_mem);
            auto* dst_ptr = reinterpret_cast<char*>(buffer_ptr());

            return cl_mem_buffer->copy_to(stream, dst_ptr, src_offset, dst_offset, size, blocking);
        }
    } else if (memory_capabilities::is_usm_type(src_mem.get_allocation_type()) && src_mem.get_engine() == this->get_engine()) {
        // Direct USM memcpy requires same engine (same OpenCL context / virtual address space).
        // Cross-engine USM copies cause hardware BCS page faults on discrete multi-GPU setups. See #37692.
        const auto* usm_mem = downcast<const gpu_usm>(&src_mem);
        const auto* src_ptr = reinterpret_cast<const char*>(usm_mem->buffer_ptr()) + src_offset;
        auto* dst_ptr = reinterpret_cast<char*>(buffer_ptr()) + dst_offset;

        TRY_CATCH_CL_ERROR(cl_stream->get_usm_helper().enqueue_memcpy(cl_stream->get_cl_queue(), dst_ptr, src_ptr, size, blocking, nullptr, cl_event));
        return result_event;
    }

    // Fallback host-staging branch for cross-engine transfers or cl_mem -> usm_device copies.
    // D2H copy must execute on the source engine's own service stream to prevent the destination GPU queue
    // from attempting to access foreign VRAM or mismatched OpenCL contexts.
    auto tmp_buf = std::make_shared<std::vector<char>>(size);
    auto& src_stream = src_mem.get_engine()->get_service_stream();
    src_mem.copy_to(src_stream, tmp_buf->data(), src_offset, 0, size, true);

    GPU_DEBUG_TRACE_DETAIL << "Suboptimal copy call from " << src_mem.get_allocation_type() << " to " << get_allocation_type() << "\n";
    auto res_event = copy_from(stream, tmp_buf->data(), 0, dst_offset, size, blocking);
    if (!blocking && res_event) {
        res_event->add_event_handler([tmp_buf](void*) {}, nullptr);
    }
    return res_event;
}

event::ptr gpu_usm::copy_to(stream& stream, void* data_ptr, size_t src_offset, size_t dst_offset, size_t size, bool blocking) const {
    auto result_event = create_event(stream, size, blocking);
    if (size == 0) {
        return result_event;
    }

    check_boundaries(_bytes_count, src_offset, SIZE_MAX, dst_offset, size, "gpu_usm::copy_to(void*)");

    auto* cl_stream = downcast<ocl_stream>(&stream);
    auto* cl_event = blocking ? nullptr : &downcast<ocl_event>(result_event.get())->get();
    const auto* src_ptr = reinterpret_cast<const char*>(buffer_ptr()) + src_offset;
    auto* dst_ptr = reinterpret_cast<char*>(data_ptr) + dst_offset;

    TRY_CATCH_CL_ERROR(cl_stream->get_usm_helper().enqueue_memcpy(cl_stream->get_cl_queue(), dst_ptr, src_ptr, size, blocking, nullptr, cl_event));

    return result_event;
}

#ifdef ENABLE_ONEDNN_FOR_GPU
dnnl::memory gpu_usm::get_onednn_memory(dnnl::memory::desc desc, int64_t offset) const {
    auto onednn_engine = _engine->get_onednn_engine();
#ifdef OV_GPU_WITH_ZE_RT
        OPENVINO_THROW("[GPU] Using OCL OneDNN API with Level Zero runtime");
#else
    dnnl::memory dnnl_mem = dnnl::ocl_interop::make_memory(desc, onednn_engine, dnnl::ocl_interop::memory_kind::usm,
        reinterpret_cast<uint8_t*>(_buffer.get()) + offset);
    return dnnl_mem;
#endif
}

dnnl::memory gpu_usm::get_onednn_grouped_memory(dnnl::memory::desc desc, const memory& offsets) const {
    auto onednn_engine = _engine->get_onednn_engine();
#ifdef OV_GPU_WITH_ZE_RT
        OPENVINO_THROW("[GPU] Using OCL OneDNN API with Level Zero runtime");
#else
    OPENVINO_ASSERT(memory_capabilities::is_usm_type(offsets.get_allocation_type()));
    OPENVINO_ASSERT(offsets.get_engine() == this->_engine);
    dnnl::memory dnnl_mem = dnnl::ocl_interop::make_memory(desc, onednn_engine, dnnl::ocl_interop::memory_kind::usm,
        {reinterpret_cast<uint8_t*>(_buffer.get()), reinterpret_cast<uint8_t*>(offsets.buffer_ptr())});
    return dnnl_mem;
#endif
}
#endif

shared_mem_params gpu_usm::get_internal_params(runtime_types rt_type) const {
    OPENVINO_ASSERT(rt_type == runtime_types::ocl, "[GPU] gpu_usm can not provide internal params for non-OCL runtime");
    const auto* cl_engine = downcast<const ocl_engine>(_engine);
    return {
        shared_mem_type::shared_mem_usm,  // shared_mem_type
        static_cast<shared_handle>(cl_engine->get_cl_context().get()),  // context handle
        nullptr,        // user_device handle
        _buffer.get(),  // mem handle
#ifdef _WIN32
        nullptr,  // surface handle
#else
        0,  // surface handle
#endif
        0  // plane
    };
}

allocation_type gpu_usm::detect_allocation_type(const ocl_engine* engine, const void* mem_ptr) {
    auto cl_alloc_type = engine->get_usm_helper().get_usm_allocation_type(mem_ptr);

    allocation_type res;
    switch (cl_alloc_type) {
        case CL_MEM_TYPE_DEVICE_INTEL: res = allocation_type::usm_device; break;
        case CL_MEM_TYPE_HOST_INTEL: res = allocation_type::usm_host; break;
        case CL_MEM_TYPE_SHARED_INTEL: res = allocation_type::usm_shared; break;
        default: res = allocation_type::unknown;
    }

    return res;
}

allocation_type gpu_usm::detect_allocation_type(const ocl_engine* engine, const cl::UsmMemory& buffer) {
    auto alloc_type = detect_allocation_type(engine, buffer.get());
    OPENVINO_ASSERT(alloc_type == allocation_type::usm_device ||
                    alloc_type == allocation_type::usm_host ||
                    alloc_type == allocation_type::usm_shared, "[GPU] Unsupported USM alloc type: " + to_string(alloc_type));
    return alloc_type;
}

std::vector<cl_mem> ocl_surfaces_lock::get_handles(std::vector<memory::ptr> mem) {
    std::vector<cl_mem> res;
    for (auto& m : mem) {
        auto mem_type = m->get_internal_params().mem_type;
        if (is_lock_needed(mem_type)) {
            res.push_back(static_cast<cl_mem>(m->get_internal_params().mem));
        }
    }

    return res;
}

ocl_surfaces_lock::ocl_surfaces_lock(std::vector<memory::ptr> mem, const stream& stream)
    : _handles(get_handles(mem))
    , _lock(nullptr) {
    cl_int err = CL_SUCCESS;

    const auto& cl_stream = downcast<const ocl_stream>(stream);
    auto queue = cl_stream.get_cl_queue();
    _lock.reset(new cl::SharedSurfLock(queue.get(), _handles, &err));
    // TODO: err code for some reason is 32766
    if (/* err != CL_SUCCESS || */ !_lock) {
        throw std::runtime_error("Unable to lock shared surface (" + std::to_string(err) + ")");
    }
}

}  // namespace ocl
}  // namespace cldnn
