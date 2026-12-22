// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "llm_longrope_kv.hpp"

#include <algorithm>
#include <cmath>
#include <type_traits>

#include "logging.hpp"
#include "openvino/core/parallel.hpp"
#include "openvino/core/type/float16.hpp"
#include "util.hpp"
#include "util_xarch.hpp"

namespace {

// Turns one rotate_half key row: components j and j + half belong to the same plane.
template <typename T>
void rerotate_row(T* row, const float* delta_cos, const float* delta_sin, size_t half) {
    for (size_t j = 0; j < half; ++j) {
        const float a = static_cast<float>(row[j]);
        const float b = static_cast<float>(row[j + half]);
        row[j] = static_cast<T>(a * delta_cos[j] - b * delta_sin[j]);
        row[j + half] = static_cast<T>(b * delta_cos[j] + a * delta_sin[j]);
    }
}

template <typename T>
void rerotate_planes(T* data,
                     size_t outer,
                     size_t seq_len,
                     size_t seq_stride,
                     size_t rows_per_token,
                     size_t head_dim,
                     size_t num_tokens,
                     const float* delta_cos,
                     const float* delta_sin,
                     size_t half) {
    for (size_t o = 0; o < outer; ++o) {
        T* plane = data + o * seq_len * seq_stride;
        for (size_t t = 0; t < num_tokens; ++t) {
            const float* dcos = delta_cos + t * half;
            const float* dsin = delta_sin + t * half;
            T* token = plane + t * seq_stride;
            for (size_t r = 0; r < rows_per_token; ++r) {
                rerotate_row(token + r * head_dim, dcos, dsin, half);
            }
        }
    }
}

// A quantized key row is turned through f32: dequantize it, rotate it, and quantize it
// again with the same per-row formula the graph used when it stored the row, so the
// result is what the model would have cached had it run in the new mode from the start.
// The formulas mirror DecomposeDynamicQuantize (i8) and DecomposeDynamicQuantize2
// (asymmetric u8) in npuw_transformations/kv_cache_compressed.cpp.
float round_half_even(float x) {
    return std::nearbyint(x);  // the default rounding mode is round-half-to-even
}

void requantize_i8_row(const float* x, size_t head_dim, int8_t* q, float* scale, int8_t* zp) {
    float lo = 0.0f;
    float hi = 0.0f;
    float amax = 0.0f;
    for (size_t j = 0; j < head_dim; ++j) {
        lo = std::min(lo, x[j]);
        hi = std::max(hi, x[j]);
        amax = std::max(amax, std::abs(x[j]));
    }
    // lo/hi already include 0, as the graph's asymmetric range does.
    const float range = zp ? hi - lo : amax;
    const float s = range == 0.0f ? 1.0f : range * (1.0f / (zp ? 254.0f : 127.0f));
    float z = 0.0f;
    if (zp) {
        z = std::clamp(round_half_even(-127.0f - lo / s), -127.0f, 127.0f);
        *zp = static_cast<int8_t>(z);
    }
    *scale = s;
    for (size_t j = 0; j < head_dim; ++j) {
        q[j] = static_cast<int8_t>(std::clamp(round_half_even(x[j] / s) + z, -127.0f, 127.0f));
    }
}

void requantize_u8_row(const float* x, size_t head_dim, uint8_t* q, float* scale, uint8_t* zp) {
    float lo = 0.0f;
    float hi = 0.0f;
    for (size_t j = 0; j < head_dim; ++j) {
        lo = std::min(lo, x[j]);
        hi = std::max(hi, x[j]);
    }
    const float span = hi - lo;
    if (span == 0.0f) {
        // An all-zero row stays all-zero under rotation and its stored codes already
        // decode to zero. The graph has no zero-span guard to mirror here.
        return;
    }
    const float s = span / 255.0f;
    const float z = std::clamp(round_half_even((0.0f - lo) / s), 0.0f, 255.0f);
    *scale = s;
    *zp = static_cast<uint8_t>(z);
    for (size_t j = 0; j < head_dim; ++j) {
        q[j] = static_cast<uint8_t>(std::clamp(round_half_even(x[j] * 255.0f / span) + z, 0.0f, 255.0f));
    }
}

template <typename Q>
void rerotate_quantized_planes(const ov::npuw::longrope::KeyTensorLayout& layout,
                               size_t num_tokens,
                               const float* delta_cos,
                               const float* delta_sin,
                               size_t half) {
    auto* data = static_cast<Q*>(layout.data);
    auto* zps = static_cast<Q*>(layout.zp);
    std::vector<float> row(layout.head_dim);
    for (size_t o = 0; o < layout.outer; ++o) {
        for (size_t t = 0; t < num_tokens; ++t) {
            for (size_t r = 0; r < layout.rows_per_token; ++r) {
                // scale/zp hold one entry per key row, in the key's own row order.
                const size_t idx = (o * layout.seq_len + t) * layout.rows_per_token + r;
                Q* q = data + idx * layout.head_dim;
                const float zp = zps ? static_cast<float>(zps[idx]) : 0.0f;
                for (size_t j = 0; j < layout.head_dim; ++j) {
                    row[j] = (static_cast<float>(q[j]) - zp) * layout.scale[idx];
                }
                rerotate_row(row.data(), delta_cos + t * half, delta_sin + t * half, half);
                if constexpr (std::is_same_v<Q, int8_t>) {
                    requantize_i8_row(row.data(), layout.head_dim, q, layout.scale + idx, zps ? zps + idx : nullptr);
                } else {
                    requantize_u8_row(row.data(), layout.head_dim, q, layout.scale + idx, zps + idx);
                }
            }
        }
    }
}

// Throws unless the tensor is a host-accessible, densely packed tensor of the given
// type and shape, and returns its data pointer.
void* check_dense_tensor(const ov::SoPtr<ov::ITensor>& tensor,
                         const ov::element::Type& type,
                         const ov::Shape& shape,
                         const char* what) {
    OPENVINO_ASSERT(tensor, "NPUW: the LongRoPE re-rotation found no tensor bound to the ", what, " input.");
    OPENVINO_ASSERT(tensor->get_element_type() == type,
                    "NPUW: LongRoPE re-rotation expects an ",
                    type,
                    " ",
                    what,
                    ", got ",
                    tensor->get_element_type(),
                    ".");
    OPENVINO_ASSERT(tensor->get_shape() == shape,
                    "NPUW: LongRoPE re-rotation expects a ",
                    what,
                    " of shape ",
                    shape,
                    ", got ",
                    tensor->get_shape(),
                    ".");

    // Rows are addressed arithmetically from a single base pointer, which holds only
    // for a canonically packed tensor. Checking the sequence stride alone is not
    // enough: a view that crops the sequence axis keeps its parent's outer strides, so
    // every plane past the first would be read at the wrong offset. Demand the whole
    // row-major stride vector instead.
    const auto& strides = tensor->get_strides();
    OPENVINO_ASSERT(strides.size() == shape.size(),
                    "NPUW: ",
                    what,
                    " tensor reports ",
                    strides.size(),
                    " strides for rank ",
                    shape.size(),
                    ".");
    size_t dense_stride = type.size();
    for (size_t d = shape.size(); d-- > 0;) {
        OPENVINO_ASSERT(strides[d] == dense_stride,
                        "NPUW: ",
                        what,
                        " tensor is not densely packed (stride ",
                        strides[d],
                        " at axis ",
                        d,
                        ", expected ",
                        dense_stride,
                        "), cannot re-rotate in place.");
        dense_stride *= shape[d];
    }

    // Resolving the pointer here is itself a check: a device-side tensor that cannot be
    // mapped to the host throws, and it does so before any other layer was touched.
    return tensor->data();
}

}  // anonymous namespace

ov::npuw::longrope::ModeDelta ov::npuw::longrope::make_mode_delta(
    ov::npuw::patterns::pre_compute::LongRopeCosSin& tables,
    int64_t first_position_id,
    uint32_t num_tokens,
    bool to_long) {
    ModeDelta delta;
    if (num_tokens == 0u || !tables.has_long) {
        // Without a distinct long-factor set both modes share the same coefficients,
        // so a flip changes nothing about the cached keys.
        return delta;
    }
    OPENVINO_ASSERT(tables.is_valid(), "NPUW: LongRoPE mode flipped but the cos/sin tables are missing.");

    const size_t rotary_ndims = tables.rotary_ndims;
    OPENVINO_ASSERT(rotary_ndims % 2u == 0u, "NPUW: LongRoPE rotary dimension must be even.");
    OPENVINO_ASSERT(first_position_id >= 0 && static_cast<size_t>(first_position_id) + num_tokens <= tables.max_len,
                    "NPUW: cached LongRoPE positions [",
                    first_position_id,
                    ", ",
                    first_position_id + num_tokens,
                    ") fall outside the coefficient tables (",
                    tables.max_len,
                    " rows).");

    delta.half = rotary_ndims / 2u;
    delta.cos.resize(static_cast<size_t>(num_tokens) * delta.half);
    delta.sin.resize(static_cast<size_t>(num_tokens) * delta.half);

    // Row p of either mode holds the coefficients of absolute position p.
    auto cos_old = tables.cos_rows(tables.max_len, !to_long);
    auto sin_old = tables.sin_rows(tables.max_len, !to_long);
    auto cos_new = tables.cos_rows(tables.max_len, to_long);
    auto sin_new = tables.sin_rows(tables.max_len, to_long);

    const size_t skip = static_cast<size_t>(first_position_id) * rotary_ndims;
    const auto* co = cos_old.data<ov::float16>() + skip;
    const auto* so = sin_old.data<ov::float16>() + skip;
    const auto* cn = cos_new.data<ov::float16>() + skip;
    const auto* sn = sin_new.data<ov::float16>() + skip;

    // Rows are independent; at the context limit this is ~200K of them.
    ov::parallel_for(num_tokens, [&](size_t t) {
        for (size_t j = 0; j < delta.half; ++j) {
            const float c_old = static_cast<float>(co[t * rotary_ndims + j]);
            const float s_old = static_cast<float>(so[t * rotary_ndims + j]);
            const float c_new = static_cast<float>(cn[t * rotary_ndims + j]);
            const float s_new = static_cast<float>(sn[t * rotary_ndims + j]);
            const float norm = c_old * c_old + s_old * s_old;
            delta.cos[t * delta.half + j] = (c_new * c_old + s_new * s_old) / norm;
            delta.sin[t * delta.half + j] = (s_new * c_old - c_new * s_old) / norm;
        }
    });
    return delta;
}

void ov::npuw::longrope::rerotate_keys(const KeyTensorLayout& layout,
                                       uint32_t num_tokens,
                                       const ModeDelta& delta,
                                       size_t delta_row_offset) {
    if (delta.half == 0u || num_tokens == 0u) {
        return;
    }
    OPENVINO_ASSERT((delta_row_offset + num_tokens) * delta.half <= delta.cos.size(),
                    "NPUW: LongRoPE delta rows [",
                    delta_row_offset,
                    ", ",
                    delta_row_offset + num_tokens,
                    ") fall outside the delta built for this transition.");
    const float* delta_cos = delta.cos.data() + delta_row_offset * delta.half;
    const float* delta_sin = delta.sin.data() + delta_row_offset * delta.half;
    if (layout.type == ov::element::f16) {
        // f16 goes through the SIMD kernel: expressed with ov::float16 the loop would
        // spend all its time in that class's out-of-line float conversions.
        auto* data = static_cast<uint16_t*>(layout.data);
        for (size_t o = 0; o < layout.outer; ++o) {
            ov::npuw::util::XARCH::rerotate_f16_rows(data + o * layout.seq_len * layout.seq_stride,
                                                     num_tokens,
                                                     layout.seq_stride,
                                                     layout.rows_per_token,
                                                     layout.head_dim,
                                                     delta_cos,
                                                     delta_sin,
                                                     delta.half);
        }
    } else if (layout.type == ov::element::i8) {
        rerotate_quantized_planes<int8_t>(layout, num_tokens, delta_cos, delta_sin, delta.half);
    } else if (layout.type == ov::element::u8) {
        rerotate_quantized_planes<uint8_t>(layout, num_tokens, delta_cos, delta_sin, delta.half);
    } else {
        rerotate_planes(static_cast<float*>(layout.data),
                        layout.outer,
                        layout.seq_len,
                        layout.seq_stride,
                        layout.rows_per_token,
                        layout.head_dim,
                        num_tokens,
                        delta_cos,
                        delta_sin,
                        delta.half);
    }
}

ov::npuw::longrope::KeyTensorLayout ov::npuw::longrope::check_key_tensor(const ov::SoPtr<ov::ITensor>& tensor,
                                                                         uint32_t seq_dim,
                                                                         uint32_t num_tokens,
                                                                         const ModeDelta& delta,
                                                                         const ov::SoPtr<ov::ITensor>& scale,
                                                                         const ov::SoPtr<ov::ITensor>& zp) {
    OPENVINO_ASSERT(tensor, "NPUW: a past-key input of a LongRoPE model has no tensor bound to it.");

    // A quantized cache is turned through its scale (and zero-point, if asymmetric);
    // no other element type reaches the kernels below.
    const auto type = tensor->get_element_type();
    const bool quantized = (type == ov::element::i8 && scale) || (type == ov::element::u8 && scale && zp);
    OPENVINO_ASSERT(type == ov::element::f16 || type == ov::element::f32 || quantized,
                    "NPUW: a LongRoPE mode change cannot re-rotate a KV cache of element type ",
                    type,
                    "; only f16, f32 and dynamically quantized i8/u8 caches can be turned in place.");

    const auto& shape = tensor->get_shape();
    const size_t rank = shape.size();
    OPENVINO_ASSERT(rank >= 2u && seq_dim + 1u < rank,
                    "NPUW: unexpected past-key layout for LongRoPE re-rotation: sequence axis ",
                    seq_dim,
                    " of a rank-",
                    rank,
                    " tensor.");
    const size_t head_dim = shape[rank - 1];
    OPENVINO_ASSERT(head_dim >= delta.half * 2u,
                    "NPUW: past-key head dimension ",
                    head_dim,
                    " is smaller than the rotary dimension ",
                    delta.half * 2u,
                    ".");
    const size_t seq_len = shape[seq_dim];
    OPENVINO_ASSERT(num_tokens <= seq_len, "NPUW: more cached tokens than the past-key tensor can hold.");

    size_t seq_stride = 1u;
    for (size_t d = seq_dim + 1u; d < rank; ++d) {
        seq_stride *= shape[d];
    }

    KeyTensorLayout layout;
    layout.data = check_dense_tensor(tensor, type, shape, "past-key");
    layout.type = type;
    layout.outer = tensor->get_size() / (seq_len * seq_stride);
    layout.seq_len = seq_len;
    layout.seq_stride = seq_stride;
    layout.rows_per_token = seq_stride / head_dim;
    layout.head_dim = head_dim;
    if (quantized) {
        // One scale (and zero-point) per head row: the key shape with the head axis cut to 1.
        auto row_shape = shape;
        row_shape.back() = 1u;
        layout.scale = static_cast<float*>(check_dense_tensor(scale, ov::element::f32, row_shape, "past-key scale"));
        if (zp) {
            layout.zp = check_dense_tensor(zp, type, row_shape, "past-key zero-point");
        }
    }
    return layout;
}

void ov::npuw::longrope::rerotate_keys(const ov::SoPtr<ov::ITensor>& tensor,
                                       uint32_t seq_dim,
                                       uint32_t num_tokens,
                                       const ModeDelta& delta) {
    if (delta.half == 0u || num_tokens == 0u) {
        return;
    }
    rerotate_keys(check_key_tensor(tensor, seq_dim, num_tokens, delta), num_tokens, delta);
}

void ov::npuw::longrope::rerotate_cached_keys(const std::shared_ptr<ov::IAsyncInferRequest>& request,
                                              const PortsMap& in_ports,
                                              const std::vector<std::string>& past_kv_names,
                                              ov::npuw::patterns::pre_compute::LongRopeCosSin& tables,
                                              uint32_t seq_dim,
                                              uint32_t num_tokens,
                                              int64_t first_position_id,
                                              bool to_long) {
    const auto delta = make_mode_delta(tables, first_position_id, num_tokens, to_long);
    if (delta.half == 0u) {
        return;
    }

    // Resolve and check every live key first. Anything that throws does so here, with
    // the cache still wholly in the previous mode and the caller's mode flag not
    // yet advanced.
    std::vector<KeyTensorLayout> layouts;
    layouts.reserve(past_kv_names.size());
    for (const auto& name : past_kv_names) {
        if (!ov::npuw::util::isPastKeyParam(name)) {
            continue;
        }
        const auto port_it = in_ports.find(name);
        OPENVINO_ASSERT(port_it != in_ports.end(),
                        "NPUW: past-key input ",
                        name,
                        " is missing from the request the LongRoPE mode change has to re-rotate.");
        // A dynamically quantized cache keeps its per-row scale and zero-point in
        // separate inputs, named after the layer the key belongs to.
        ov::SoPtr<ov::ITensor> scale, zp;
        if (const auto layer = ov::npuw::util::isPastKeyValuesKeyContiguous(name)) {
            const std::string dq_prefix = "DynamicQuantize/" + std::to_string(*layer) + "/past_key_values/key/";
            if (const auto it = in_ports.find(dq_prefix + "scale"); it != in_ports.end()) {
                scale = request->get_tensor(it->second);
            }
            if (const auto it = in_ports.find(dq_prefix + "zp"); it != in_ports.end()) {
                zp = request->get_tensor(it->second);
            }
        }
        layouts.push_back(
            check_key_tensor(request->get_tensor(port_it->second), seq_dim, num_tokens, delta, scale, zp));
    }

    LOG_DEBUG("Re-rotating " << num_tokens << " cached keys of " << layouts.size() << " layers into the "
                             << (to_long ? "long" : "short") << "-factor LongRoPE mode.");

    ov::parallel_for(layouts.size(), [&](size_t idx) {
        rerotate_keys(layouts[idx], num_tokens, delta);
    });
}

void ov::npuw::longrope::rerotate_cached_key_blocks(const std::vector<KeyBlock>& blocks,
                                                    ov::npuw::patterns::pre_compute::LongRopeCosSin& tables,
                                                    uint32_t seq_dim,
                                                    uint32_t num_cached_tokens,
                                                    int64_t first_position_id,
                                                    bool to_long) {
    // One delta for the whole conversation; each block reads the rows its own positions
    // land on, so the blocks need not be contiguous or in any particular order.
    const auto delta = make_mode_delta(tables, first_position_id, num_cached_tokens, to_long);
    if (delta.half == 0u) {
        return;
    }

    std::vector<KeyTensorLayout> layouts;
    layouts.reserve(blocks.size());
    for (const auto& block : blocks) {
        OPENVINO_ASSERT(static_cast<size_t>(block.first_token) + block.num_tokens <= num_cached_tokens,
                        "NPUW: a key block covering tokens [",
                        block.first_token,
                        ", ",
                        block.first_token + block.num_tokens,
                        ") reaches past the ",
                        num_cached_tokens,
                        " tokens the LongRoPE mode change was given.");
        layouts.push_back(check_key_tensor(block.tensor, seq_dim, block.num_tokens, delta));
    }

    LOG_DEBUG("Re-rotating " << num_cached_tokens << " cached keys held in " << layouts.size() << " blocks into the "
                             << (to_long ? "long" : "short") << "-factor LongRoPE mode.");

    ov::parallel_for(layouts.size(), [&](size_t idx) {
        rerotate_keys(layouts[idx], blocks[idx].num_tokens, delta, blocks[idx].first_token);
    });
}
