// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once
#include "intel_gpu/primitives/vl_sdpa.hpp"
#include "primitive_inst.h"

#include <string>

namespace cldnn {

template <>
struct typed_program_node<vl_sdpa> : public typed_program_node_base<vl_sdpa> {
    using parent = typed_program_node_base<vl_sdpa>;

public:
    using parent::parent;

    program_node& input(size_t index = 0) const { return get_dependency(index); }
    std::set<size_t> get_lockable_input_ids() const override {
        if (get_dependencies().empty()) {
            return {};
        }
        return {get_dependencies().size() - 1};
    }
    std::vector<size_t> get_shape_infer_dependencies() const override {
        // cu_seq_lens is the last input; dispatch_data_func reads it via mem_lock.
        if (get_dependencies().empty()) {
            return {3};
        }
        return {get_dependencies().size() - 1};
    }
};
using vl_sdpa_node = typed_program_node<vl_sdpa>;

template <>
class typed_primitive_inst<vl_sdpa> : public typed_primitive_inst_base<vl_sdpa> {
    using parent = typed_primitive_inst_base<vl_sdpa>;
    using parent::parent;

public:
    template<typename ShapeType>
    static std::vector<layout> calc_output_layouts(const vl_sdpa_node& /*node*/, const kernel_impl_params& impl_params) {
        return forward_input0_shape<ShapeType>(impl_params);
    }
    static layout calc_output_layout(const vl_sdpa_node& node, const kernel_impl_params& impl_params) {
        return calc_output_layouts<ov::PartialShape>(node, impl_params)[0];
    }

    static std::string to_string(const vl_sdpa_node& node);

    typed_primitive_inst(network& network, const vl_sdpa_node& node);
};

using vl_sdpa_inst = typed_primitive_inst<vl_sdpa>;
}  // namespace cldnn
