// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once
#include "intel_gpu/primitives/data.hpp"
#include "primitive_inst.h"

#include <string>
#include <memory>

namespace cldnn {

template <>
struct typed_program_node<data> : public typed_program_node_base<data> {
    using parent = typed_program_node_base<data>;

    typed_program_node(std::shared_ptr<data> prim, program& prog);

    // Memory attached from the host (engine::attach_memory) is not usable by kernels and may be the model's own data,
    // so the first access copies it to engine memory; program::transfer_memory_to_device() places the rest.
    // Implementations are created in parallel and the placement uses the program's stream, so all accesses take one lock.
    memory& get_attached_memory() const {
        const auto attached_mem = get_attached_memory_ptr();
        OPENVINO_ASSERT(attached_mem != nullptr, "[GPU] Constant ", id(), " has no memory");
        return *attached_mem;
    }
    memory::ptr get_attached_memory_ptr() const;
    layout get_attached_layout() const;
    // Model constant that the attached memory views until it is placed; the caller of place_memory() releases its pages
    std::shared_ptr<ov::op::v0::Constant> get_attached_constant() const;
    bool is_memory_placed() const;
    void place_memory(memory::ptr& staging) const;
    void attach_memory(memory::ptr new_mem, bool invalidate_users_if_changed = true);

private:
    bool placed_locked() const;
    void place_memory_locked(memory::ptr& staging) const;

    mutable memory::ptr mem;
};

using data_node = typed_program_node<data>;

template <>
class typed_primitive_inst<data> : public typed_primitive_inst_base<data> {
    using parent = typed_primitive_inst_base<data>;
    using parent::parent;

public:
    template<typename ShapeType>
    static std::vector<layout> calc_output_layouts(data_node const& node, const kernel_impl_params& impl_param) {
        return { node.get_attached_layout() };
    }

    static layout calc_output_layout(data_node const& node, kernel_impl_params const& impl_param) {
        return node.get_attached_layout();
    }

    static std::string to_string(data_node const& node);

    typed_primitive_inst(network& network, data_node const& node);
};

using data_inst = typed_primitive_inst<data>;

}  // namespace cldnn
