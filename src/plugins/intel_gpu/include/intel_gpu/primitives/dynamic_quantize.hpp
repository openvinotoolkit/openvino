// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once
#include "primitive.hpp"

#include "ov_ops/dynamic_quantize.hpp"

namespace cldnn {

/// @brief Token count up to which FullyConnected layers with u2 weights keep f16 activations: below it oneDNN's u2 x s8 GEMM
///        is slower than f16 on Xe2 and Xe3. Applies on top of dynamic_quantization_threshold.
constexpr size_t u2_dynamic_quantization_threshold = 192;

/// @brief Dynamic Quantize primitive
/// @details Performs dynamic quantization
struct dynamic_quantize : public primitive_base<dynamic_quantize> {
    CLDNN_DECLARE_PRIMITIVE(dynamic_quantize);

    using Attributes = ov::op::internal::DynamicQuantize::Attributes;

    dynamic_quantize() : primitive_base("", {})
            , input_size(3) {}

    /// @brief Constructs dynamic_quantize primitive
    /// @param id This primitive id
    /// @param input Input primitive id
    /// @param attrs Quantization attributes
    /// @param input_size Rank of input tensor
    /// @param innermost_size Length of the innermost input dimension, or 0 if unknown. Quantization groups are
    ///                       formed along that dimension, so it has to take part in impl caching even when the
    ///                       input layout keeps it dynamic.
    dynamic_quantize(const primitive_id& id,
           const input_info& input,
           const Attributes& attrs,
           const size_t input_size = 3,
           const size_t innermost_size = 0)
           : primitive_base(id, {input})
           , attrs(attrs)
           , input_size(input_size)
           , innermost_size(innermost_size) {
        num_outputs = 2;
        if (attrs.quantization_type == ov::op::internal::DynamicQuantize::QuantizationType::Asymmetric &&
            attrs.output_storage_type == ov::op::internal::DynamicQuantize::OutputStorageType::Planar) {
            num_outputs++;
        }
        if (attrs.precomputed_reduction) {
            num_outputs++;
        }
    }

    Attributes attrs;
    size_t input_size;
    size_t innermost_size = 0;

    size_t hash() const override {
        size_t seed = primitive::hash();
        seed = hash_range(seed, attrs.scales_zp_output_order.begin(), attrs.scales_zp_output_order.end());
        seed = hash_range(seed, attrs.group_sizes.begin(), attrs.group_sizes.end());
        seed = hash_combine(seed, attrs.quantization_type);
        seed = hash_combine(seed, attrs.quantization_dt.hash());
        seed = hash_combine(seed, attrs.scale_dt.hash());
        seed = hash_combine(seed, attrs.zp_dt.hash());
        seed = hash_combine(seed, attrs.output_storage_type);
        seed = hash_combine(seed, attrs.precomputed_reduction);
        seed = hash_combine(seed, attrs.precomputed_reduction_dt.hash());
        seed = hash_combine(seed, input_size);
        seed = hash_combine(seed, innermost_size);

        return seed;
    }

    bool operator==(const primitive& rhs) const override {
        if (!compare_common_params(rhs)) {
            return false;
        }

        auto rhs_casted = downcast<const dynamic_quantize>(rhs);

        return attrs.scales_zp_output_order == rhs_casted.attrs.scales_zp_output_order &&
               attrs.output_storage_type == rhs_casted.attrs.output_storage_type &&
               attrs.group_sizes == rhs_casted.attrs.group_sizes &&
               attrs.quantization_dt == rhs_casted.attrs.quantization_dt &&
               attrs.scale_dt == rhs_casted.attrs.scale_dt &&
               attrs.zp_dt == rhs_casted.attrs.zp_dt &&
               attrs.quantization_type == rhs_casted.attrs.quantization_type &&
               attrs.precomputed_reduction == rhs_casted.attrs.precomputed_reduction &&
               attrs.precomputed_reduction_dt == rhs_casted.attrs.precomputed_reduction_dt &&
               input_size == rhs_casted.input_size &&
               innermost_size == rhs_casted.innermost_size;
    }

    void save(BinaryOutputBuffer& ob) const override {
        primitive_base<dynamic_quantize>::save(ob);

        ob << make_data(&attrs.quantization_type, sizeof(attrs.quantization_type));
        ob << make_data(&attrs.quantization_dt, sizeof(attrs.quantization_dt));
        ob << make_data(&attrs.scale_dt, sizeof(attrs.scale_dt));
        ob << make_data(&attrs.zp_dt, sizeof(attrs.zp_dt));
        ob << make_data(&attrs.output_storage_type, sizeof(attrs.output_storage_type));
        ob << make_data(&attrs.precomputed_reduction_dt, sizeof(attrs.precomputed_reduction_dt));
        ob << attrs.scales_zp_output_order;
        ob << attrs.group_sizes;
        ob << attrs.precomputed_reduction;
        ob << input_size;
        ob << innermost_size;
    }

    void load(BinaryInputBuffer& ib) override {
        primitive_base<dynamic_quantize>::load(ib);

        ib >> make_data(&attrs.quantization_type, sizeof(attrs.quantization_type));
        ib >> make_data(&attrs.quantization_dt, sizeof(attrs.quantization_dt));
        ib >> make_data(&attrs.scale_dt, sizeof(attrs.scale_dt));
        ib >> make_data(&attrs.zp_dt, sizeof(attrs.zp_dt));
        ib >> make_data(&attrs.output_storage_type, sizeof(attrs.output_storage_type));
        ib >> make_data(&attrs.precomputed_reduction_dt, sizeof(attrs.precomputed_reduction_dt));
        ib >> attrs.scales_zp_output_order;
        ib >> attrs.group_sizes;
        ib >> attrs.precomputed_reduction;
        ib >> input_size;
        ib >> innermost_size;
    }
};
}  // namespace cldnn
