// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <string>

#include "intel_gpu/primitives/dsv4.hpp"
#include "primitive_inst.h"

namespace cldnn {

template <>
struct typed_program_node<dsv4> : public typed_program_node_base<dsv4> {
    using parent = typed_program_node_base<dsv4>;

public:
    using parent::parent;

    program_node& input(size_t index = 0) const {
        return get_dependency(index);
    }

    // The paged compressor emits the rows completed by this call: past_lens and subsequence_begins.
    std::vector<size_t> get_shape_infer_dependencies() const override {
        if (get_primitive()->kind == dsv4::Kind::paged_compress)
            return {2, 3};
        return {};
    }
};

using dsv4_node = typed_program_node<dsv4>;

template <>
class typed_primitive_inst<dsv4> : public typed_primitive_inst_base<dsv4> {
    using parent = typed_primitive_inst_base<dsv4>;
    using parent::parent;

public:
    template <typename ShapeType>
    static std::vector<layout> calc_output_layouts(const dsv4_node& node, const kernel_impl_params& impl_param);
    static layout calc_output_layout(const dsv4_node& node, const kernel_impl_params& impl_param);
    static std::string to_string(const dsv4_node& node);
    typed_primitive_inst(network& network, const dsv4_node& node);
};

using dsv4_inst = typed_primitive_inst<dsv4>;

}  // namespace cldnn
