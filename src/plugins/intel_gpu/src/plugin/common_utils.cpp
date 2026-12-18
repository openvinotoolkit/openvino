// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/plugin/common_utils.hpp"
#include "intel_gpu/plugin/remote_tensor.hpp"
#include "intel_gpu/plugin/usm_host_tensor.hpp"
#include "intel_gpu/graph/tensor_conversion.hpp"
#include "intel_gpu/runtime/layout.hpp"
#include "intel_gpu/runtime/memory.hpp"
#include "intel_gpu/runtime/memory_caps.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"

#include "openvino/core/model.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/reference/convert.hpp"
#include "openvino/runtime/tensor.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "openvino/op/paged_attention.hpp"
#include "openvino/op/paged_causal_conv1d.hpp"
#include "openvino/op/paged_gated_delta_net.hpp"
#include "openvino/op/paged_selective_ssm.hpp"
#include "openvino/op/util/op_types.hpp"

#include <algorithm>
#include <cstring>
#include <memory>

namespace {

using namespace cldnn;
using namespace std;

inline void get_linear_offset_params(layout& layout, tensor& start_pos, tensor& end_pos, vector<int64_t>& padded_sizes, vector<int64_t>& axes_map) {
    auto fmt = layout.get_format();
    auto data_padding = layout.get_padding();
    auto default_fmt = format::get_default_format(fmt.dimension(), format::is_weights_format(fmt), format::is_grouped(fmt));

    vector<tensor::value_type> lower_sizes, upper_sizes;
    lower_sizes.assign(data_padding._lower_size.begin(), data_padding._lower_size.begin() + fmt.dimension());
    upper_sizes.assign(data_padding._upper_size.begin(), data_padding._upper_size.begin() + fmt.dimension());
    start_pos = tensor(default_fmt, lower_sizes, 0);
    const auto& u_padd = tensor(default_fmt, upper_sizes, 0);

    auto t = layout.get_tensor();
    end_pos = t + start_pos;

    replace(t.raw.begin(), t.raw.end(), 0, 1);

    axes_map = format::get_internal_dims(fmt);
    padded_sizes = (t + start_pos + u_padd).sizes(fmt);

    if (padded_sizes.size() < axes_map.size()) {
        OPENVINO_THROW("Unsupported padded layout dimension" + to_string(padded_sizes.size()));
    }
}

template <typename src_t, typename dst_t>
inline void convert_and_copy_padded_source_fast(const src_t* src, dst_t* dst, layout& layout, bool transpose) {
    tensor axes_start_pos, axes_end_pos;
    vector<int64_t> padded_sizes, axes_map;

    get_linear_offset_params(layout, axes_start_pos, axes_end_pos, padded_sizes, axes_map);
    const size_t map_len = axes_map.size();
    const auto shape = layout.get_shape();
    OPENVINO_ASSERT(!transpose || shape.size() >= 2, "[GPU] Transposed state requires at least two axes");
    const size_t columns = transpose ? shape.back() : 1;
    const size_t rows = transpose ? shape[shape.size() - 2] : 1;
    const size_t plane = rows * columns;
    size_t index = 0;

    for (int64_t b = axes_start_pos.batch[0]; b < axes_end_pos.batch[0]; b++) {
        for (int64_t f = axes_start_pos.feature[0]; f < axes_end_pos.feature[0]; f++) {
            for (int64_t w = axes_start_pos.spatial[3]; w < axes_end_pos.spatial[3]; w++) {
                for (int64_t z = axes_start_pos.spatial[2]; z < axes_end_pos.spatial[2]; z++) {
                    for (int64_t y = axes_start_pos.spatial[1]; y < axes_end_pos.spatial[1]; y++) {
                        for (int64_t x = axes_start_pos.spatial[0]; x < axes_end_pos.spatial[0]; x++) {
                            int64_t element_sizes[6] = {b, f, x, y, z, w};
                            size_t offset = element_sizes[axes_map[0]];

                            for (size_t i = 1; i < map_len; i++) {
                                offset = offset * padded_sizes[i] + element_sizes[axes_map[i]];
                            }

                            const size_t dst_index = transpose ? (index / plane) * plane +
                                (index % columns) * rows + (index / columns) % rows : index;
                            dst[dst_index] = static_cast<dst_t>(src[offset]);
                            ++index;
                        }
                    }
                }
            }
        }
    }
}

template <typename src_t, typename dst_t>
void convert_and_copy_padded_source(const src_t* src, dst_t* dst, layout& layout, bool transpose) {
    if (format::is_default_format(layout.get_format())) {
        return convert_and_copy_padded_source_fast(src, dst, layout, transpose);
    }

    cldnn::tensor size = layout.get_tensor();
    const auto shape = layout.get_shape();
    OPENVINO_ASSERT(!transpose || shape.size() >= 2, "[GPU] Transposed state requires at least two axes");
    const size_t columns = transpose ? shape.back() : 1;
    const size_t rows = transpose ? shape[shape.size() - 2] : 1;
    const size_t plane = rows * columns;
    size_t index = 0;
    for (int64_t b = 0; b < size.batch[0]; b++) {
        for (int64_t f = 0; f < size.feature[0]; f++) {
            for (int64_t w = 0; w < size.spatial[3]; w++) {
                for (int64_t z = 0; z < size.spatial[2]; z++) {
                    for (int64_t y = 0; y < size.spatial[1]; y++) {
                        for (int64_t x = 0; x < size.spatial[0]; x++) {
                            const size_t dst_index = transpose ? (index / plane) * plane +
                                (index % columns) * rows + (index / columns) % rows : index;
                            dst[dst_index] = static_cast<dst_t>(src[layout.get_linear_offset(cldnn::tensor(b, f, x, y, z, w))]);
                            ++index;
                        }
                    }
                }
            }
        }
    }
}

template <typename src_t, typename dst_t>
void convert_and_copy_no_pad(const src_t* src, dst_t* dst, size_t size) {
    OPENVINO_ASSERT(src && dst, "[GPU] Src or Dst ptr is null");
    ov::reference::convert(src, dst, size);
}

template <typename src_t, typename dst_t>
void convert_and_copy_transposed(const src_t* src, dst_t* dst, ov::Shape shape) {
    OPENVINO_ASSERT(shape.size() >= 2, "[GPU] Transposed shape must have a rank not lower than 2");
    size_t prefix_size = std::accumulate(shape.begin(), shape.end() - 2, static_cast<size_t>(1), std::multiplies<size_t>());
    size_t y = shape[shape.size() - 2];
    size_t x = shape[shape.size() - 1];

    for (size_t prefix_idx = 0; prefix_idx < prefix_size; ++prefix_idx) {
        for (size_t i = 0; i < y; ++i) {
            for (size_t j = 0; j < x; ++j) {
                size_t offset = y * x * prefix_idx;
                size_t dst_idx = offset + j * y + i;
                dst[dst_idx] = static_cast<dst_t>(*src++);
            }
        }
    }
}

void convert_and_copy(const void* src_ptr, ov::element::Type src_et, void* dst_ptr, ov::element::Type dst_et,
                      size_t size, cldnn::layout layout, bool transpose = false) {
    if (size == 0) {
        return;
    }

    if (src_et == dst_et && !layout.data_padding && !transpose) {
        std::memcpy(dst_ptr, src_ptr, size * src_et.size());
        return;
    }

    #define CASE(s_et, d_et, s_type, d_type)                                                                                                \
        if (src_et == s_et && dst_et == d_et) {                                                                                             \
            if (static_cast<bool>(layout.data_padding)) {                                                                                   \
                return convert_and_copy_padded_source(static_cast<const s_type*>(src_ptr), static_cast<d_type*>(dst_ptr), layout, transpose); \
            }                                                                                                                               \
            if (transpose) {                                                                                                                \
                return convert_and_copy_transposed(static_cast<const s_type*>(src_ptr), static_cast<d_type*>(dst_ptr), layout.get_shape()); \
            }                                                                                                                               \
            return convert_and_copy_no_pad(static_cast<const s_type*>(src_ptr), static_cast<d_type*>(dst_ptr), size);                        \
        }

    // For unsupported inputs
    CASE(ov::element::f64, ov::element::f32, double, float);
    CASE(ov::element::i16, ov::element::f32, int16_t, float);
    CASE(ov::element::u16, ov::element::f32, uint16_t, float);
    CASE(ov::element::u64, ov::element::i32, uint64_t, int32_t);
    CASE(ov::element::i64, ov::element::i32, int64_t, int32_t);
    CASE(ov::element::u32, ov::element::i32, uint32_t, int32_t);

    // For unsupported outputs
    CASE(ov::element::f32, ov::element::f64, float, double);
    CASE(ov::element::i32, ov::element::i64, int32_t, int64_t);
    CASE(ov::element::i32, ov::element::u64, int32_t, uint64_t);
    CASE(ov::element::i32, ov::element::u32, int32_t, uint32_t);
    CASE(ov::element::f32, ov::element::i16, float, int16_t);
    CASE(ov::element::f32, ov::element::u16, float, uint16_t);

    // TODO: Need instances below?
    CASE(ov::element::u32, ov::element::i64, uint32_t, int64_t);
    CASE(ov::element::u32, ov::element::u64, uint32_t, uint64_t);

    // For state conversions
    CASE(ov::element::f32, ov::element::f32, float, float);
    CASE(ov::element::f32, ov::element::f16, float, ov::float16);
    CASE(ov::element::f16, ov::element::f32, ov::float16, float);
    CASE(ov::element::f16, ov::element::f16, ov::float16, ov::float16);
    CASE(ov::element::bf16, ov::element::f32, ov::bfloat16, float);
    CASE(ov::element::bf16, ov::element::f16, ov::bfloat16, ov::float16);
    CASE(ov::element::bf16, ov::element::bf16, ov::bfloat16, ov::bfloat16);
    CASE(ov::element::f32, ov::element::bf16, float, ov::bfloat16);
    CASE(ov::element::f16, ov::element::bf16, ov::float16, ov::bfloat16);
    CASE(ov::element::boolean, ov::element::u8, bool, uint8_t);

    OPENVINO_THROW("[GPU] Unsupported element types combination for copy: ", src_et, " -> ", dst_et);
}

}  // namespace

namespace ov::intel_gpu {

bool is_supported(ov::element::Type_t et) {
    switch (et) {
        case ov::element::Type_t::dynamic: return true;
        case ov::element::Type_t::boolean: return true; // converted to u8
        case ov::element::Type_t::bf16: return false;
        case ov::element::Type_t::f16: return true;
        case ov::element::Type_t::f32: return true;
        case ov::element::Type_t::f64: return true; // converted to inference precision
        case ov::element::Type_t::i4: return true;
        case ov::element::Type_t::i8: return true;
        case ov::element::Type_t::i16: return false;
        case ov::element::Type_t::i32: return true;
        case ov::element::Type_t::i64: return true; // converted to i32
        case ov::element::Type_t::u1: return true;
        case ov::element::Type_t::u2: return true;
        case ov::element::Type_t::u3: return false;
        case ov::element::Type_t::u4: return true;
        case ov::element::Type_t::u6: return true;
        case ov::element::Type_t::u8: return true;
        case ov::element::Type_t::u16: return true; // converted to i32
        case ov::element::Type_t::u32: return true; // converted to i32
        case ov::element::Type_t::u64: return true; // converted to i32
        case ov::element::Type_t::nf4: return false;
        case ov::element::Type_t::f4e2m1: return true;
        case ov::element::Type_t::f8e4m3: return true;
        case ov::element::Type_t::f8e5m2: return true;
        case ov::element::Type_t::string: return false;
        default: return false;
    }

    return false;
}

bool data_types_are_supported(const ov::Node* node) {
    for (size_t i = 0; i < node->get_input_size(); i++) {
        if (!is_supported(node->get_input_element_type(i))) {
            return false;
        }
    }

    for (size_t i = 0; i < node->get_output_size(); i++) {
        if (!is_supported(node->get_output_element_type(i))) {
            return false;
        }
    }

    return true;
}

void PendingConversion::wait() {
    // An absent event does not prove submitted work completed.
    if (!done) {
        return;
    }
    done->wait();
    clear_after_completion();
}

void PendingConversion::clear_after_completion() noexcept {
    done.reset();
    staging.reset();
}

bool convert_and_copy_async(const ov::ITensor* src, const cldnn::memory::ptr& dst,
                            cldnn::stream& stream, const cldnn::layout& src_layout,
                            const std::shared_ptr<cldnn::tensor_conversion>& conversion,
                            PendingConversion& pending, bool transpose) {
    if (!conversion ||
        dst->get_layout().data_padding ||
        !cldnn::format::is_default_format(src_layout.format) ||
        src_layout.format != dst->get_layout().format ||
        src->get_shape() != dst->get_layout().get_shape()) {
        return false;
    }

    const cldnn::tensor_conversion_key key{static_cast<ov::element::Type_t>(src->get_element_type()), dst->get_layout().data_type};
    if (!conversion->has_kernel(key)) {
        return false;
    }

    cldnn::tensor_conversion_input input;
    if (!cldnn::tensor_conversion::prepare_input(src_layout, src->get_strides(), transpose, input)) {
        return false;
    }
    const auto source_span_bytes = input.source_span_bytes;

    auto* dst_engine = dst->get_engine();
    if (!dst_engine || dst_engine->runtime_type() != cldnn::runtime_types::ocl ||
        (dst->get_allocation_type() != cldnn::allocation_type::usm_device &&
         dst->get_allocation_type() != cldnn::allocation_type::cl_mem) ||
        !conversion->compatible_with(*dst_engine)) {
        return false;
    }

    if (!dst_engine->supports_allocation(cldnn::allocation_type::usm_host)) {
        return false;
    }

    const void* staging_source = nullptr;
    cldnn::memory::ptr input_memory;
    if (const auto* host = dynamic_cast<const USMHostTensor*>(src)) {
        input_memory = host->get_impl()->get_original_memory();
        if (!input_memory) {
            return false;
        }
    } else if (const auto* remote = dynamic_cast<const RemoteTensorImpl*>(src)) {
        input_memory = remote->get_original_memory();
        if (!input_memory) {
            return false;
        }
    } else if (dynamic_cast<const ov::IRemoteTensor*>(src)) {
        return false;
    } else {
        staging_source = src->data();
        if (staging_source == nullptr) {
            return false;
        }
    }

    if (input_memory) {
        auto* src_engine = input_memory->get_engine();
        if ((input_memory->get_allocation_type() != cldnn::allocation_type::usm_host &&
             input_memory->get_allocation_type() != cldnn::allocation_type::usm_device &&
             input_memory->get_allocation_type() != cldnn::allocation_type::cl_mem) ||
            !src_engine || src_engine->runtime_type() != cldnn::runtime_types::ocl ||
            src_engine->get_user_context(cldnn::runtime_types::ocl) !=
                dst_engine->get_user_context(cldnn::runtime_types::ocl)) {
            return false;
        }
    }

    // Preserve row gaps without reading beyond the view's last element.
    const cldnn::layout span_layout(ov::Shape{source_span_bytes / src->get_element_type().size()},
                                   src->get_element_type(), cldnn::format::bfyx);
    pending.staging = dst_engine->allocate_memory(span_layout, cldnn::allocation_type::usm_host, false);
    try {
        if (!input_memory || input_memory->get_allocation_type() == cldnn::allocation_type::usm_host) {
            if (input_memory) {
                OPENVINO_ASSERT(source_span_bytes <= input_memory->size(), "[GPU] State source span exceeds input memory");
                staging_source = input_memory->buffer_ptr();
            }
            // Snapshot host input before returning; GPU conversion reads only staging.
            std::memcpy(pending.staging->buffer_ptr(), staging_source, source_span_bytes);
            pending.done = conversion->execute(key, pending.staging, dst, stream, input);
        } else {
            auto copy_event = pending.staging->copy_from(stream, *input_memory, 0, 0, source_span_bytes, false);
            OPENVINO_ASSERT(copy_event, "[GPU] State staging copy did not return an event");
            pending.done = conversion->execute(key, pending.staging, dst, stream, input, {copy_event});
            copy_event->wait();
        }
        OPENVINO_ASSERT(pending.done, "[GPU] State conversion did not return a completion event");
    } catch (...) {
        // Drain submitted work before source or staging memory can be released.
        try {
            stream.finish();
            pending.clear_after_completion();
        } catch (...) {
            // Keep staging if GPU completion cannot be confirmed.
        }
        throw;
    }
    return true;
}

void convert_and_copy(const ov::ITensor* src, cldnn::memory::ptr dst, cldnn::stream& stream, const cldnn::layout& src_layout, bool transpose) {
    const bool blocking = true;
    auto src_et = src->get_element_type();
    auto dst_et = dst->get_layout().data_type;

    if (dst_et == src_et && !transpose && !src_layout.data_padding) {
        if (const auto* remote = dynamic_cast<const ov::intel_gpu::RemoteTensorImpl*>(src)) {
            auto mem = remote->get_original_memory();
            dst->copy_from(stream, *mem, blocking);
        } else {
            dst->copy_from(stream, src->data(), blocking);
        }
        return;
    }

    OPENVINO_ASSERT(dynamic_cast<const ov::intel_gpu::RemoteTensorImpl*>(src) == nullptr,
                    "[GPU] CPU conversion cannot access a remote source tensor");
    size_t size = ov::shape_size(src->get_shape());
    GPU_DEBUG_INFO << "[convert_and_copy] CPU dtype=" << src_et << "->" << ov::element::Type(dst_et)
                   << " count=" << size << " padded=" << static_cast<bool>(src_layout.data_padding)
                   << " transpose=" << transpose << std::endl;
    ov::Tensor tmp_tensor(dst_et, src->get_shape());
    ::convert_and_copy(src->data(), src_et, tmp_tensor.data(), dst_et, size, src_layout, transpose);
    dst->copy_from(stream, tmp_tensor.data(), blocking);
}

void convert_and_copy(const cldnn::memory::ptr src, ov::ITensor* dst, const cldnn::stream& stream) {
    auto src_et = src->get_layout().data_type;
    auto dst_et = dst->get_element_type();

    size_t size = ov::shape_size(dst->get_shape());

    cldnn::mem_lock<uint8_t, cldnn::mem_lock_type::read> src_lock(src, stream);
    std::unique_ptr<cldnn::mem_lock<uint8_t>> dst_lock = nullptr;

    const void* src_ptr = src_lock.data();
    void* dst_ptr = nullptr;

    if (const auto* remote = dynamic_cast<const ov::intel_gpu::RemoteTensorImpl*>(dst)) {
        auto mem = remote->get_original_memory();
        dst_lock.reset(new cldnn::mem_lock<uint8_t>(mem, stream));
        dst_ptr = dst_lock->data();
    } else {
        dst_ptr = dst->data();
    }

    ::convert_and_copy(src_ptr, src_et, dst_ptr, dst_et, size, src->get_layout());
}

void convert_and_copy(const cldnn::memory::ptr src, cldnn::memory::ptr dst, cldnn::stream& stream) {
    const bool blocking = true;
    auto src_et = src->get_layout().data_type;
    auto dst_et = dst->get_layout().data_type;

    cldnn::mem_lock<uint8_t, cldnn::mem_lock_type::read> src_lock(src, stream);
    const void* src_ptr = src_lock.data();

    size_t size = ov::shape_size(src->get_layout().get_shape());
    ov::Tensor tmp_tensor(dst_et, src->get_layout().get_shape());
    ::convert_and_copy(src_ptr, src_et, tmp_tensor.data(), dst_et, size, src->get_layout());
    dst->copy_from(stream, tmp_tensor.data(), blocking);
}

void convert_and_copy(const ov::ITensor* src, ov::ITensor* dst, const cldnn::stream& stream) {
    auto src_et = src->get_element_type();
    auto dst_et = dst->get_element_type();

    size_t size = ov::shape_size(dst->get_shape());

    const void* src_ptr = nullptr;
    void* dst_ptr = nullptr;

    std::unique_ptr<cldnn::mem_lock<uint8_t, cldnn::mem_lock_type::read>> src_lock = nullptr;
    std::unique_ptr<cldnn::mem_lock<uint8_t>> dst_lock = nullptr;
    ov::Tensor tmp_tensor;

    if (const auto* remote = dynamic_cast<const ov::intel_gpu::RemoteTensorImpl*>(src)) {
        auto mem = remote->get_original_memory();
        src_lock.reset(new cldnn::mem_lock<uint8_t, cldnn::mem_lock_type::read>(mem, stream));
        src_ptr = src_lock->data();
    } else if (dynamic_cast<const ov::IRemoteTensor*>(src)) {
        tmp_tensor = ov::Tensor(src_et, src->get_shape());
        src->copy_to(get_tensor_impl(tmp_tensor)._ptr);
        src_ptr = tmp_tensor.data();
    } else {
        src_ptr = src->data();
    }

    if (const auto* remote = dynamic_cast<const ov::intel_gpu::RemoteTensorImpl*>(dst)) {
        auto mem = remote->get_original_memory();
        dst_lock.reset(new cldnn::mem_lock<uint8_t>(mem, stream));
        dst_ptr = dst_lock->data();
    } else if (auto* remote = dynamic_cast<ov::IRemoteTensor*>(dst)) {
        tmp_tensor = ov::Tensor(dst_et, src->get_shape());
        ::convert_and_copy(src_ptr,
                           src_et,
                           tmp_tensor.data(),
                           dst_et,
                           size,
                           cldnn::layout({}, ov::element::dynamic, cldnn::format::bfyx, cldnn::padding()));
        remote->copy_from(get_tensor_impl(tmp_tensor)._ptr);
        return;
    } else {
        dst_ptr = dst->data();
    }

    ::convert_and_copy(src_ptr, src_et, dst_ptr, dst_et, size, cldnn::layout({}, ov::element::dynamic, cldnn::format::bfyx, cldnn::padding()));
}

void convert_and_copy(const void* src_ptr, ov::element::Type src_et, void* dst_ptr, ov::element::Type dst_et, size_t size, const cldnn::layout& layout) {
    ::convert_and_copy(src_ptr, src_et, dst_ptr, dst_et, size, layout);
}

std::vector<cldnn::optional_data_type> get_output_data_types(const ov::Node* op, PrecisionMap precision_map) {
    std::vector<cldnn::optional_data_type> output_data_types;
    for (size_t i = 0; i < op->get_output_size(); i++) {
        auto type = op->get_output_element_type(i);
        if (precision_map.find(type) != precision_map.end()) {
            type = precision_map.at(type);
        }
        output_data_types.push_back(cldnn::element_type_to_data_type(type));
    }
    return output_data_types;
}

ov::element::Type get_paged_ops_activation_type(const ov::Model& model) {
    ov::element::Type activation_type = ov::element::dynamic;
    for (const auto& op : model.get_ordered_ops()) {
        ov::element::Type type = ov::element::dynamic;
        if (ov::is_type<ov::op::PagedAttentionExtension>(op)) {
            type = op->get_input_element_type(1);  // key
        } else if (ov::is_type<ov::op::internal::PagedCausalConv1D>(op) || ov::is_type<ov::op::internal::PagedGatedDeltaNet>(op)) {
            type = op->get_input_element_type(0);  // input_embeds / query
        } else if (ov::is_type<ov::op::internal::PagedSelectiveSSM>(op)) {
            type = op->get_input_element_type(3);  // x
        }
        if (type.is_static()) {
            OPENVINO_ASSERT(activation_type.is_dynamic() || activation_type == type,
                            "[GPU] The paged ops of a model must share one activation type: ",
                            op->get_friendly_name(),
                            " has ",
                            type,
                            ", an earlier paged op has ",
                            activation_type);
            activation_type = type;
        }
    }
    return activation_type;
}

}  // namespace ov::intel_gpu
