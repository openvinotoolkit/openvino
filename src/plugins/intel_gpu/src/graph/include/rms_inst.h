// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once
#include <optional>
#include <string>

#include "intel_gpu/primitives/rms.hpp"
#include "primitive_inst.h"

namespace cldnn {

template <>
struct typed_program_node<rms> : public typed_program_node_base<rms> {
    using parent = typed_program_node_base<rms>;

public:
    using parent::parent;

    program_node& input(size_t index = 0) const { return get_dependency(index); }
    std::vector<size_t> get_shape_infer_dependencies() const override { return {}; }

    void fuse_residual_input(const input_info& new_in0, const input_info& residual_in, bool emit_sum) {
        auto cloned = typed_desc()->typed_clone();
        OPENVINO_ASSERT(!cloned->input.empty(), "[GPU] rms primitive must have at least 1 input");
        cloned->input[0] = new_in0;
        cloned->input.push_back(residual_in);
        cloned->has_residual_input = true;
        cloned->emit_residual_sum = emit_sum;
        desc = std::move(cloned);
        if (emit_sum && get_outputs_count() < 2) {
            set_num_outputs(2);
        }
    }
};

using rms_node = typed_program_node<rms>;

// FC users of the quantized output of an RMS with a fused dynamic_quantize.
struct rms_dynamic_quantize_fc_users {
    size_t skip_threshold = 0;  // rows up to which the quantization is skipped at runtime
    size_t rows_per_token = 1;  // above 1 when a Reshape packs several rows into one FC token
    bool through_reshape = false;
};

// Returns nullopt when a user needs the activations quantized. row_size is the normalized row length.
std::optional<rms_dynamic_quantize_fc_users> get_rms_dynamic_quantize_fc_users(const program_node& node, size_t row_size);

template <>
class typed_primitive_inst<rms> : public typed_primitive_inst_base<rms> {
    using parent = typed_primitive_inst_base<rms>;
    using parent::parent;

public:
    template<typename ShapeType>
    static std::vector<layout> calc_output_layouts(rms_node const& node, const kernel_impl_params& impl_params);
    static layout calc_output_layout(rms_node const& node, const kernel_impl_params& impl_params);
    static std::string to_string(rms_node const& node);

    typed_primitive_inst(network& network, rms_node const& node);
};

using rms_inst = typed_primitive_inst<rms>;

}  // namespace cldnn
