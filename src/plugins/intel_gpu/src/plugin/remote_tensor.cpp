// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/plugin/remote_tensor.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>

#include "intel_gpu/plugin/common_utils.hpp"
#include "intel_gpu/plugin/plugin.hpp"
#include "intel_gpu/plugin/remote_context.hpp"
#include "intel_gpu/runtime/itt.hpp"
#include "intel_gpu/runtime/memory_caps.hpp"
#include "openvino/core/memory_util.hpp"
#include "openvino/runtime/intel_gpu/remote_properties.hpp"
#include "openvino/util/math_util.hpp"

template <>
struct std::hash<ov::intel_gpu::SharedBufferHandle> {
    size_t operator()(const ov::intel_gpu::SharedBufferHandle& handle) const noexcept {
        return std::hash<ov::intel_gpu::SharedBufferHandle::value_type>{}(handle.value);
    }
};

template <>
struct std::hash<ov::intel_gpu::VirtualAddressMemory> {
    size_t operator()(const ov::intel_gpu::VirtualAddressMemory& mem) const noexcept {
        // Hash pointer, size and access mode to distinguish different allocations/imports
        size_t seed = 0;
        seed = cldnn::hash_combine(seed, mem.ptr);
        seed = cldnn::hash_combine(seed, mem.size);
        seed = cldnn::hash_combine(seed, mem.access);
        return seed;
    }
};

namespace ov::intel_gpu {

namespace {
void validate_tensor_descriptor(const ov::element::Type& type, const ov::Shape& shape) {
    OPENVINO_ASSERT(type.is_static(), "[GPU] Dynamic element types are unsupported");
    OPENVINO_ASSERT(shape.size() <= cldnn::layout::max_rank(), "[GPU] Tensor rank exceeds the maximum supported rank of ", cldnn::layout::max_rank());
    constexpr auto max_dimension = static_cast<uint64_t>((std::numeric_limits<ov::Dimension::value_type>::max)());
    OPENVINO_ASSERT(std::all_of(shape.begin(),
                                shape.end(),
                                [](size_t dim) {
                                    return dim < max_dimension;
                                }),
                    "[GPU] Tensor dimension is out of range");

    const auto byte_size = ov::util::get_memory_size_safe(type, shape);
    OPENVINO_ASSERT(byte_size.has_value(), "[GPU] Tensor byte size exceeds the supported range");
    // A zero dimension can hide the size of the non-empty suffix used for strides.
    if (*byte_size == 0 && shape.size() > 1 && ov::util::can_compute_byte_strides(type, shape)) {
        const auto row_size = ov::util::get_memory_size_safe(type, shape.back());
        OPENVINO_ASSERT(row_size.has_value(), "[GPU] Tensor byte strides exceed the supported range");
        auto stride = *row_size;
        for (auto axis = shape.size() - 2; axis > 0; --axis) {
            OPENVINO_ASSERT(!ov::util::mul_overflow(stride, shape[axis], stride), "[GPU] Tensor byte strides exceed the supported range");
        }
    }
}

ov::Strides calculate_strides(const ov::Shape& shape, const ov::element::Type& element_type) {
    return ov::util::can_compute_byte_strides(element_type, shape) ? ov::util::get_dense_byte_strides(element_type, shape) : ov::Strides{};
}

struct MemWrapper {
    MemWrapper(cldnn::stream& stream, cldnn::memory_ptr mem_ptr, void* data_ptr)
        : m_stream(stream)
        , m_mem_ptr(mem_ptr)
        , m_data_ptr(data_ptr) {
            OPENVINO_ASSERT((m_data_ptr != nullptr) != (m_mem_ptr != nullptr), "[GPU] Invalid memory configuration");
        }

    void copy_to(MemWrapper& dst, size_t src_offset, size_t dst_offset, size_t size) const {
        const bool is_blocking = true;
        if (m_data_ptr != nullptr) {
            OPENVINO_ASSERT(dst.m_mem_ptr, "[GPU] Unexpected host to host copy call for Remote Tensors");

            // Device <== Host
            dst.m_mem_ptr->copy_from(m_stream, m_data_ptr, src_offset, dst_offset, size, is_blocking);
        } else {
            if (dst.m_data_ptr != nullptr) {
                // Device ==> Host
                m_mem_ptr->copy_to(m_stream, dst.m_data_ptr, src_offset, dst_offset, size, is_blocking);
            } else {
                // Device ==> Device
                m_mem_ptr->copy_to(m_stream, *dst.m_mem_ptr, src_offset, dst_offset, size, is_blocking);
            }
        }
    }

private:
    cldnn::stream& m_stream;
    cldnn::memory_ptr m_mem_ptr = nullptr;
    void* m_data_ptr = nullptr;
};

void copy_roi_recursively(const MemWrapper& src_mem,
                          MemWrapper& dst_mem,
                          const size_t axis,
                          const size_t src_offset,
                          const size_t dst_offset,
                          const ov::Shape& roi_shape,
                          const ov::Strides& src_strides,
                          const ov::Strides& dst_strides,
                          const ov::Strides& roi_strides) {
    if (axis == roi_shape.size() - 1) {
        // Copy the innermost dimension
        const auto size = roi_strides[axis] * roi_shape[axis];
        src_mem.copy_to(dst_mem, src_offset, dst_offset, size);
    } else {
        // Check if the current dimension and all inner dimensions can be copied as a single chunk
        bool can_copy_as_chunk = true;
        for (size_t i = axis; i < roi_shape.size(); i++) {
            if (src_strides[i] != roi_strides[i] || dst_strides[i] != roi_strides[i]) {
                can_copy_as_chunk = false;
                break;
            }
        }

        if (can_copy_as_chunk) {
            const auto chunk_size = roi_strides[axis] * roi_shape[axis];
            src_mem.copy_to(dst_mem, src_offset, dst_offset, chunk_size);
        } else {
            for (size_t i = 0; i < roi_shape[axis]; i++) {
                const auto src_offset_new = src_offset + i * src_strides[axis];
                const auto dst_offset_new = dst_offset + i * dst_strides[axis];
                copy_roi_recursively(src_mem, dst_mem, axis + 1, src_offset_new, dst_offset_new, roi_shape, src_strides, dst_strides, roi_strides);
            }
        }
    }
}

void copy_roi(const MemWrapper& src_mem,
              MemWrapper& dst_mem,
              const size_t src_offset,
              const size_t dst_offset,
              const ov::Strides& src_strides,
              const ov::Strides& dst_strides,
              const ov::Strides& roi_strides,
              const ov::Shape& src_shape,
              const ov::Shape& dst_shape,
              const ov::Shape& roi_shape) {
    const size_t start_axis = 0;
    copy_roi_recursively(src_mem, dst_mem, start_axis, src_offset, dst_offset, roi_shape, src_strides, dst_strides, roi_strides);
}

void validate_and_check_shapes(const std::shared_ptr<const ov::ITensor>& src, const std::shared_ptr<ov::ITensor>& dst, const ov::Shape& roi_shape) {
    OPENVINO_ASSERT(src->get_element_type() == dst->get_element_type(),
                    "[GPU] Tensor element types are not equal. (src: ",
                    src->get_element_type(),
                    " != dst: ",
                    dst->get_element_type(),
                    ")");
    // Sub-byte types require contiguous (non-ROI) copies
    OPENVINO_ASSERT(src->get_element_type().bitwidth() >= 8 || roi_shape.empty(),
                    "[GPU] ROI copy is not supported for sub-byte element type: ", src->get_element_type());

    // If it's a simple copy_to/copy_from call, then change dst shape
    if (roi_shape.empty()) {
        const auto& shape = src->get_shape();
        if (shape != dst->get_shape()) {
            dst->set_shape(shape);
        }
    }
}

cldnn::memory::ptr allocate_internal_buffer(cldnn::engine& engine, const cldnn::layout& layout, TensorType& mem_type) {
    using cldnn::allocation_type;
    if (mem_type == TensorType::BT_BUF_INTERNAL) {
        for (const auto type : {allocation_type::cl_mem, allocation_type::sycl_buffer, engine.get_default_allocation_type()}) {
            if (type != allocation_type::unknown && !cldnn::memory_capabilities::is_usm_type(type) && engine.supports_allocation(type)) {
                return engine.allocate_memory(layout, type, false);
            }
        }
        GPU_DEBUG_INFO << "[Warning] [GPU] Could not allocate cl_mem, using usm_device allocation instead\n";
        mem_type = TensorType::BT_USM_DEVICE_INTERNAL;
    }

    const auto type = mem_type == TensorType::BT_USM_HOST_INTERNAL ? allocation_type::usm_host : allocation_type::usm_device;
    return engine.allocate_memory(layout, type, false);
}
}  // namespace

TensorType RemoteTensorImpl::allocation_type_to_tensor_type(cldnn::allocation_type t) {
    switch (t) {
    case cldnn::allocation_type::cl_mem: return TensorType::BT_BUF_INTERNAL;
    case cldnn::allocation_type::usm_host: return TensorType::BT_USM_HOST_INTERNAL;
    case cldnn::allocation_type::usm_device: return TensorType::BT_USM_DEVICE_INTERNAL;
    default: return TensorType::BT_EMPTY;
    }

    return TensorType::BT_EMPTY;
}

RemoteTensorImpl::RemoteTensorImpl(RemoteContextImpl::Ptr context,
                                   const ov::Shape& shape,
                                   const ov::element::Type& element_type,
                                   TensorType mem_type,
                                   cldnn::shared_handle mem,
                                   cldnn::shared_surface surf,
                                   uint32_t plane,
                                   ov::intel_gpu::SharedBufferHandle shared_buffer_handle,
                                   ov::intel_gpu::VirtualAddressMemory va_mem,
                                   std::shared_ptr<ov::MappedMemory> mapped_memory)
    : m_context(context),
      m_element_type(element_type),
      m_shape(shape),
      m_mem_type(mem_type),
      m_mem(mem),
      m_surf(surf),
      m_plane(plane),
      m_shared_buffer_handle(shared_buffer_handle),
      m_va_mem(va_mem),
      m_mapped_memory(std::move(mapped_memory)) {
#ifdef OV_GPU_WITH_SYCL_RT
    // TODO: enable RemoteTensor for SYCL_RT once SYCL interop is wired up.
    OPENVINO_THROW("[GPU] RemoteTensor is not supported with SYCL runtime yet");
#endif
    validate_tensor_descriptor(element_type, shape);
    m_layout = cldnn::layout{ov::PartialShape{shape}, element_type, cldnn::format::get_default_format(shape.size())};
    if (m_mem_type == TensorType::BT_CPU_VA && m_va_mem.size < 0) {
        // Resolve the "derive from tensor shape" size (-1) before the cache key is computed, so that the cache key,
        // the imported host buffer and the reported cpu_va_size always agree. Otherwise re-wrapping the memory with
        // the reported (explicit) size would miss the cache and import the same host memory into a second buffer.
        // A host buffer cannot be imported with a size of 0 (both clCreateBuffer and zeMemAllocHost reject it), so zero
        // dimensions are counted as 1 and an empty tensor still imports a non-empty buffer.
        auto import_shape = m_shape;
        for (auto& dim : import_shape) {
            if (dim == 0) {
                dim = 1;
            }
        }
        const cldnn::layout import_layout{ov::PartialShape{import_shape}, m_element_type, m_layout.format};
        m_va_mem.size = static_cast<int64_t>(import_layout.bytes_count());
    }
    update_hash();
    allocate();
}

RemoteTensorImpl::~RemoteTensorImpl() {
    deallocate();
}

const ov::element::Type& RemoteTensorImpl::get_element_type() const {
    return m_element_type;
}

const ov::Shape& RemoteTensorImpl::get_shape() const {
    return m_shape;
}

void RemoteTensorImpl::update_strides() {
    m_strides = calculate_strides(get_shape(), m_element_type);
}

const ov::Strides& RemoteTensorImpl::get_strides() const {
    return m_strides;
}

void RemoteTensorImpl::copy_to(const std::shared_ptr<ov::ITensor>& dst,
                               size_t src_offset,
                               size_t dst_offset,
                               const ov::Shape& roi_shape) const {
    validate_and_check_shapes(shared_from_this(), dst, roi_shape);

    auto& stream = m_context->get_engine().get_service_stream();
    auto dst_remote_tensor = std::dynamic_pointer_cast<RemoteTensorImpl>(dst);
    auto shape = roi_shape.empty() ? get_shape() : roi_shape;

    // Sub-byte types and scalars use a flat contiguous copy.
    if (m_element_type.bitwidth() < 8 || shape.empty()) {
        const auto byte_size = get_byte_size();
        if (dst_remote_tensor != nullptr) {
            auto src_mem = MemWrapper(stream, get_memory(), nullptr);
            auto dst_mem = MemWrapper(stream, dst_remote_tensor->get_memory(), nullptr);
            src_mem.copy_to(dst_mem, src_offset, dst_offset, byte_size);
        } else {
            OPENVINO_ASSERT(!std::dynamic_pointer_cast<ov::IRemoteTensor>(dst), "[GPU] Unsupported Remote Tensor type");
            auto src_mem = MemWrapper(stream, get_memory(), nullptr);
            auto dst_mem = MemWrapper(stream, nullptr, dst->data());
            src_mem.copy_to(dst_mem, src_offset, dst_offset, byte_size);
        }
        return;
    }

    ov::Strides roi_strides = calculate_strides(shape, m_element_type);
    if (dst_remote_tensor != nullptr) {
        GPU_DEBUG_TRACE_DETAIL << "Copying from RemoteTensor (" << get_memory()->get_allocation_type() << ") to RemoteTensor ("
                               << dst_remote_tensor->get_memory()->get_allocation_type() << "), src_offset=" << src_offset << ", dst_offset="
                               << dst_offset << ", roi_shape=" << shape << ", src_shape=" << get_shape() << ", dst_shape=" << dst->get_shape() << "\n";

        auto src_mem = MemWrapper(stream, get_memory(), nullptr);
        auto dst_mem = MemWrapper(stream, dst_remote_tensor->get_memory(), nullptr);

        copy_roi(src_mem, dst_mem, src_offset, dst_offset, get_strides(), dst->get_strides(), roi_strides, get_shape(), dst->get_shape(), shape);
    } else {
        GPU_DEBUG_TRACE_DETAIL << "Copying from RemoteTensor (" << get_memory()->get_allocation_type() << ") to host tensor, src_offset="
                               << src_offset << ", dst_offset=" << dst_offset << ", roi_shape=" << shape << ", src_shape=" << get_shape()
                               << ", dst_shape=" << dst->get_shape() << "\n";

        OPENVINO_ASSERT(!std::dynamic_pointer_cast<ov::IRemoteTensor>(dst), "[GPU] Unsupported Remote Tensor type");

        auto src_mem = MemWrapper(stream, get_memory(), nullptr);
        auto dst_mem = MemWrapper(stream, nullptr, dst->data());

        copy_roi(src_mem, dst_mem, src_offset, dst_offset, get_strides(), dst->get_strides(), roi_strides, get_shape(), dst->get_shape(), shape);
    }
}

void RemoteTensorImpl::copy_from(const std::shared_ptr<const ov::ITensor>& src,
                                 size_t src_offset,
                                 size_t dst_offset,
                                 const ov::Shape& roi_shape) {
    validate_and_check_shapes(src, shared_from_this(), roi_shape);
    auto shape = roi_shape.empty() ? get_shape() : roi_shape;

    auto& stream = m_context->get_engine().get_service_stream();
    auto src_remote_tensor = std::dynamic_pointer_cast<const RemoteTensorImpl>(src);

    // Sub-byte types and scalars use a flat contiguous copy.
    if (m_element_type.bitwidth() < 8 || shape.empty()) {
        const auto byte_size = get_byte_size();
        if (src_remote_tensor != nullptr) {
            auto src_mem = MemWrapper(stream, src_remote_tensor->get_memory(), nullptr);
            auto dst_mem = MemWrapper(stream, get_memory(), nullptr);
            src_mem.copy_to(dst_mem, src_offset, dst_offset, byte_size);
        } else {
            OPENVINO_ASSERT(!std::dynamic_pointer_cast<const ov::IRemoteTensor>(src), "[GPU] Unsupported Remote Tensor type");
            auto src_mem = MemWrapper(stream, nullptr, const_cast<void*>(src->data()));
            auto dst_mem = MemWrapper(stream, get_memory(), nullptr);
            src_mem.copy_to(dst_mem, src_offset, dst_offset, byte_size);
        }
        return;
    }

    ov::Strides roi_strides = calculate_strides(shape, m_element_type);
    if (src_remote_tensor != nullptr) {
        GPU_DEBUG_TRACE_DETAIL << "Copying from RemoteTensor (" << src_remote_tensor->get_memory()->get_allocation_type() << ") to RemoteTensor ("
                               << get_memory()->get_allocation_type() << "), src_offset=" << src_offset << ", dst_offset="
                               << dst_offset << ", roi_shape=" << shape << ", src_shape" << src->get_shape() << ", dst_shape=" << get_shape() << "\n";

        auto src_mem = MemWrapper(stream, src_remote_tensor->get_memory(), nullptr);
        auto dst_mem = MemWrapper(stream, get_memory(), nullptr);

        copy_roi(src_mem, dst_mem, src_offset, dst_offset, src->get_strides(), get_strides(), roi_strides, src->get_shape(), get_shape(), shape);
    } else {
        GPU_DEBUG_TRACE_DETAIL << "Copying from host tensor to RemoteTensor (" << get_memory()->get_allocation_type() << "), src_offset="
                               << src_offset << ", dst_offset=" << dst_offset << ", roi_shape=" << shape << ", src_shape" << src->get_shape()
                               << ", dst_shape=" << get_shape() << "\n";

        OPENVINO_ASSERT(!std::dynamic_pointer_cast<const ov::IRemoteTensor>(src), "[GPU] Unsupported Remote Tensor type");

        // MemWrapper use tensor pointer as read-only, so const_cast is safe here
        auto src_mem = MemWrapper(stream, nullptr, const_cast<void*>(src->data()));
        auto dst_mem = MemWrapper(stream, get_memory(), nullptr);

        copy_roi(src_mem, dst_mem, src_offset, dst_offset, src->get_strides(), get_strides(), roi_strides, src->get_shape(), get_shape(), shape);
    }
}

const AnyMap& RemoteTensorImpl::get_properties() const {
    return m_properties;
}

void RemoteTensorImpl::set_shape(ov::Shape shape) {
    validate_tensor_descriptor(m_element_type, shape);
    const ov::PartialShape partial_shape{shape};
    auto strides = calculate_strides(shape, m_element_type);
    if (ov::shape_size(shape) > m_memory_object->count()) {
        GPU_DEBUG_TRACE_DETAIL << "Remote realloc" << std::endl;
        OPENVINO_ASSERT(!is_shared(), "Cannot call set_shape for Tensor created on top of preallocated memory if shape was increased.");

        auto mem_type = m_mem_type;
        auto memory = allocate_internal_buffer(m_context->get_engine(), m_layout.clone_with_other_shape(partial_shape), mem_type);
        auto properties = get_memory_properties(*memory, mem_type);
        m_layout.set_partial_shape(partial_shape);
        m_memory_object = std::move(memory);
        m_mem_type = mem_type;
        m_properties = std::move(properties);
    } else {
        m_layout.set_partial_shape(partial_shape);
    }
    m_shape = std::move(shape);
    m_strides = std::move(strides);
}

bool RemoteTensorImpl::deallocate() noexcept {
    m_memory_object.reset();
    return m_memory_object == nullptr;
}

bool RemoteTensorImpl::is_allocated() const noexcept {
    return m_memory_object != nullptr;
}

void RemoteTensorImpl::allocate() {
    OV_ITT_SCOPED_TASK(itt::domains::intel_gpu_plugin, "RemoteTensorImpl::Allocate");

    auto context = std::dynamic_pointer_cast<RemoteContextImpl>(m_context);
    auto enable_caching = supports_caching();

    if (is_surface()) {
        m_layout.format = cldnn::format::nv12;  // Other formats are not supported
    }

    if (enable_caching) {
        m_memory_object = context->try_get_cached_memory(m_hash);
        if (m_memory_object) {
            update_properties();
            update_strides();
            return;
        }
    }

    auto& engine = context->get_engine();
    switch (m_mem_type) {
    case TensorType::BT_BUF_INTERNAL:
    case TensorType::BT_USM_HOST_INTERNAL:
    case TensorType::BT_USM_DEVICE_INTERNAL:
        m_memory_object = allocate_internal_buffer(engine, m_layout, m_mem_type);
        break;
    case TensorType::BT_BUF_SHARED: {
        m_memory_object = engine.share_buffer(m_layout, m_mem);
        break;
    }
    case TensorType::BT_BUF_SHARED_FROM_HANDLE: {
        m_memory_object = engine.import_buffer(m_layout, m_shared_buffer_handle.value);
        break;
    }
    case TensorType::BT_USM_SHARED: {
        m_memory_object = engine.share_usm(m_layout, m_mem);
        break;
    }
    case TensorType::BT_CPU_VA: {
        // The size was resolved in the constructor if the tensor was created with size -1.
        const auto buffer_size = static_cast<size_t>(m_va_mem.size);
        if (m_va_mem.access == ov::intel_gpu::AccessMode::READ) {
            // host_read_only is set for the file-mmap case, since the host side will never write it either.
            m_memory_object = engine.create_hostbuffer(static_cast<const void*>(m_va_mem.ptr),
                                            buffer_size,
                                            cldnn::allocation_type::cl_mem,
                                            m_layout,
                                            /*host_read_only=*/m_mapped_memory != nullptr);
        } else {
            m_memory_object = engine.create_hostbuffer(m_va_mem.ptr,
                                            buffer_size,
                                            cldnn::allocation_type::cl_mem,
                                            m_layout);
        }
        break;
    }
#ifdef _WIN32
    case TensorType::BT_SURF_SHARED: {
        m_memory_object = engine.share_surface(m_layout, m_mem, m_plane);
        break;
    }
    case TensorType::BT_DX_BUF_SHARED: {
        m_memory_object = engine.share_dx_buffer(m_layout, m_mem);
        break;
    }
#else
    case TensorType::BT_SURF_SHARED: {
        m_memory_object = engine.share_surface(m_layout, m_surf, m_plane);
        break;
    }
#endif
    case TensorType::BT_IMG_SHARED: {
        m_memory_object = engine.share_image(m_layout, m_mem);
        break;
    }
    default:
        m_memory_object.reset();
    }

    update_properties();
    update_strides();

    // update_properties() already asserts that m_memory_object is allocated
    if (enable_caching) {
        context->add_to_cache(m_hash, m_memory_object);
    }
}

const std::string& RemoteTensorImpl::get_device_name() const {
    return m_context->get_device_name();
}

bool RemoteTensorImpl::is_shared() const noexcept {
    return m_mem_type == TensorType::BT_BUF_SHARED ||
           m_mem_type == TensorType::BT_BUF_SHARED_FROM_HANDLE ||
           m_mem_type == TensorType::BT_CPU_VA ||
           m_mem_type == TensorType::BT_USM_SHARED ||
           m_mem_type == TensorType::BT_IMG_SHARED ||
           m_mem_type == TensorType::BT_SURF_SHARED ||
           m_mem_type == TensorType::BT_DX_BUF_SHARED;
}

bool RemoteTensorImpl::supports_caching() const {
    return is_shared() && !m_mapped_memory;
}

void RemoteTensorImpl::update_hash() {
    if (supports_caching()) {
        m_hash = cldnn::hash_combine(0, m_mem);
        m_hash = cldnn::hash_combine(m_hash, m_shared_buffer_handle);
        m_hash = cldnn::hash_combine(m_hash, m_va_mem);
        m_hash = cldnn::hash_combine(m_hash, m_surf);
        m_hash = cldnn::hash_combine(m_hash, m_plane);
        m_hash = cldnn::hash_combine(m_hash, m_shape.size());
        m_hash = cldnn::hash_combine(m_hash, m_element_type.hash());
        for (const auto& d : m_shape) {
            m_hash = cldnn::hash_combine(m_hash, d);
        }
    }
}

bool RemoteTensorImpl::is_surface() const noexcept {
    return m_mem_type == TensorType::BT_SURF_SHARED ||
           m_mem_type == TensorType::BT_IMG_SHARED;
}

cldnn::memory::ptr RemoteTensorImpl::get_memory() const {
    auto* engine = m_memory_object->get_engine();
    return engine->reinterpret_buffer(*m_memory_object, m_layout);
}

cldnn::memory::ptr RemoteTensorImpl::get_original_memory() const {
    return m_memory_object;
}

void* RemoteTensorImpl::get_original_memory_buf_ptr() const {
    return m_memory_object->buffer_ptr();
}

void RemoteTensorImpl::set_memory(cldnn::memory::ptr memory, size_t actual_size) {
    auto* engine = m_memory_object->get_engine();
    m_layout = memory->get_layout();
    m_shape = m_layout.get_shape();

    auto actual_layout = m_layout;
    actual_layout.set_partial_shape({ov::Dimension(actual_size)});
    m_memory_object = engine->reinterpret_buffer(*memory, actual_layout);

    update_properties();
    update_strides();
}

std::shared_ptr<RemoteContextImpl> RemoteTensorImpl::get_context() const {
    return m_context;
}

AnyMap RemoteTensorImpl::get_memory_properties(const cldnn::memory& memory, TensorType mem_type) const {
    const auto& ctx_props = m_context->get_property();
    if (ctx_props.empty()) {
        return {};
    }
    const auto it = ctx_props.find(ov::intel_gpu::context_type.name());
    OPENVINO_ASSERT(it != ctx_props.end(), "[GPU] Could not find context type in RemoteContext properties");
    const auto ctx_type = it->second.as<ContextType>();

    cldnn::shared_mem_params params;
    if (ctx_type == ContextType::OCL || ctx_type == ContextType::VA_SHARED) {
        params = memory.get_internal_params(cldnn::runtime_types::ocl);
    } else if (ctx_type == ContextType::ZE) {
        params = memory.get_internal_params(cldnn::runtime_types::ze);
    } else {
        OPENVINO_THROW("[GPU] Can't update RemoteTensorImpl properties for unsupported context type (", ctx_type, ")");
    }

    switch (mem_type) {
    case TensorType::BT_BUF_INTERNAL:
    case TensorType::BT_BUF_SHARED:
        return {
            ov::intel_gpu::shared_mem_type(ov::intel_gpu::SharedMemType::OCL_BUFFER),
            ov::intel_gpu::ocl_context(params.context),
            ov::intel_gpu::mem_handle(params.mem),
        };
    case TensorType::BT_BUF_SHARED_FROM_HANDLE:
        return {
            ov::intel_gpu::shared_mem_type(ov::intel_gpu::SharedMemType::BUFFER_FROM_HANDLE),
            ov::intel_gpu::ocl_context(params.context),
            ov::intel_gpu::mem_handle(params.mem),
        };
    case TensorType::BT_USM_SHARED:
        return {
            ov::intel_gpu::shared_mem_type(ov::intel_gpu::SharedMemType::USM_USER_BUFFER),
            ov::intel_gpu::ocl_context(params.context),
            ov::intel_gpu::mem_handle(params.mem),
        };
    case TensorType::BT_CPU_VA: {
        // Report the size and access mode together with the pointer so that the properties returned by
        // get_properties() are sufficient to re-wrap the same memory with create_tensor(), which requires
        // cpu_va_size. This is the size the host buffer was imported with (resolved in the constructor for size -1),
        // so it is also correct for tensors that were found in the memory cache.
        return {
            ov::intel_gpu::shared_mem_type(ov::intel_gpu::SharedMemType::CPU_VA),
            ov::intel_gpu::ocl_context(params.context),
            ov::intel_gpu::mem_handle(params.mem),
            ov::intel_gpu::cpu_va(m_va_mem.ptr),
            ov::intel_gpu::cpu_va_size(m_va_mem.size),
            ov::intel_gpu::cpu_va_access(m_va_mem.access),
        };
    }
    case TensorType::BT_USM_HOST_INTERNAL:
        return {
            ov::intel_gpu::shared_mem_type(ov::intel_gpu::SharedMemType::USM_HOST_BUFFER),
            ov::intel_gpu::ocl_context(params.context),
            ov::intel_gpu::mem_handle(params.mem),
        };
    case TensorType::BT_USM_DEVICE_INTERNAL:
        return {
            ov::intel_gpu::shared_mem_type(ov::intel_gpu::SharedMemType::USM_DEVICE_BUFFER),
            ov::intel_gpu::ocl_context(params.context),
            ov::intel_gpu::mem_handle(params.mem),
        };

#ifdef _WIN32
    case TensorType::BT_DX_BUF_SHARED:
        return {
            ov::intel_gpu::shared_mem_type(ov::intel_gpu::SharedMemType::DX_BUFFER),
            ov::intel_gpu::ocl_context(params.context),
            ov::intel_gpu::va_device(params.user_device),
            ov::intel_gpu::mem_handle(params.mem),
            ov::intel_gpu::dev_object_handle(params.surface),
        };
#endif
    case TensorType::BT_IMG_SHARED:
        return {
            ov::intel_gpu::shared_mem_type(ov::intel_gpu::SharedMemType::OCL_IMAGE2D),
            ov::intel_gpu::ocl_context(params.context),
            ov::intel_gpu::mem_handle(params.mem),
        };
    case TensorType::BT_SURF_SHARED:
        return {
            ov::intel_gpu::shared_mem_type(ov::intel_gpu::SharedMemType::VA_SURFACE),
            ov::intel_gpu::ocl_context(params.context),
            ov::intel_gpu::va_device(params.user_device),
            ov::intel_gpu::mem_handle(params.mem),
            ov::intel_gpu::dev_object_handle(params.surface),
            ov::intel_gpu::va_plane(params.plane),
        };
    default:
        OPENVINO_THROW("[GPU] Unsupported shared object type ", static_cast<int>(mem_type));
    }
}

void RemoteTensorImpl::update_properties() {
    OPENVINO_ASSERT(is_allocated(), "[GPU] Can't initialize RemoteTensorImpl parameters as memory was not allocated");
    m_properties = get_memory_properties(*m_memory_object, m_mem_type);
}

}  // namespace ov::intel_gpu
