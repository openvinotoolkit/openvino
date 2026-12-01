// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once
#include "intel_gpu/primitives/scatter_update.hpp"
#include "primitive_inst.h"

#include <string>
#include <type_traits>

namespace cldnn {
struct program_node;
struct scatter_elements_update;

// UIA-2b-scatter: dynamic ScatterUpdate / ScatterElementsUpdate(NONE) / ScatterNDUpdate may write in place into the buffer of dep(0) instead of
// copying it first. Sub-switch enable_scatter_inplace_nocopy (default off). The compile-time proposal is an overwrite_optional edge on port 0 (on top of the
// conditional-skip view), the war_safe planner keeps or vetoes it, the runtime binding below follows the surviving contract.
namespace scatter_nocopy {
// sub-switch ON, enable_inplace_conflict_resolution ON, in-order queue, non-body program
bool enabled(const program_node& node);
// enabled() and the compiled contract of port 0 is overwrite_optional (not vetoed) and the node is not a network output
bool spec_active(const program_node& node);
// spec_active() and the live state allows the alias: no fused ops, identical in/out layout, dep(0) memory present, non-CPU impl
bool wanted(const primitive_inst& inst);
// wanted() and the output buffer of port 0 really is the dep(0) buffer: the only state in which the copy stage may be skipped
bool skip_copy(const primitive_inst& inst);
// Compile-time proposal (called from propose_inplace_bindings). Upgrades the conditional-skip view of port 0 to overwrite_optional.
bool propose(program_node& node, bool reduction_is_none);
}  // namespace scatter_nocopy

// Runtime binding of the output to dep(0) for the in-place (no copy) rounds. A friend of the three typed instances (access to the protected members).
template <class Inst>
void scatter_nocopy_update_output_memory(Inst& self);

template <>
struct typed_program_node<scatter_update> : public typed_program_node_base<scatter_update> {
private:
    using parent = typed_program_node_base<scatter_update>;

public:
    using parent::parent;
    program_node& input(std::size_t i = 0) const { return get_dependency(i); }

    std::vector<size_t> get_shape_infer_dependencies() const override { return {}; }
};

using scatter_update_node = typed_program_node<scatter_update>;

template <>
class typed_primitive_inst<scatter_update> : public typed_primitive_inst_base<scatter_update> {
    using parent = typed_primitive_inst_base<scatter_update>;
    using parent::parent;

public:
    template<typename ShapeType>
    static std::vector<layout> calc_output_layouts(scatter_update_node const& /*node*/, const kernel_impl_params& impl_param) {
        return forward_input0_shape<ShapeType>(impl_param);
    }
    static layout calc_output_layout(scatter_update_node const& node, kernel_impl_params const& impl_param);
    static std::string to_string(scatter_update_node const& node);

    typed_primitive_inst(network& network, scatter_update_node const& desc);
    void update_output_memory() override;

    template <class Inst>
    friend void scatter_nocopy_update_output_memory(Inst& self);

private:
    void on_execute() override;
};

using scatter_update_inst = typed_primitive_inst<scatter_update>;

template <class Inst>
void scatter_nocopy_update_output_memory(Inst& self) {
    if (self._node == nullptr || !scatter_nocopy::spec_active(*self._node) || self.can_be_optimized() || self.is_output() || self._impl_params->is_dynamic()) {
        return;
    }
    self.build_deps();
    auto& engine = self._network.get_engine();
    const bool aliased = !self._outputs.empty() && static_cast<bool>(self._outputs[0]) && self.dep_memory_ptr(0) != nullptr &&
                         engine.is_the_same_buffer(*self._outputs[0], *self.dep_memory_ptr(0));
    // a user that needs the output zero-filled (padded input of conv/deconv, blocked reduce) would clear the buffer of dep(0) through the alias
    // ScatterElementsUpdate is excluded until its impl (impls/ocl/scatter_elements_update.cpp, outside the review-fix whitelist) switches from wanted() to
    // skip_copy(): an unaliased output with a skipped copy stage would be wrong
    constexpr bool reset_aware = !std::is_same_v<Inst, typed_primitive_inst<scatter_elements_update>>;
    if (!scatter_nocopy::wanted(self) || (reset_aware && self.need_reset_output_memory())) {
        if (aliased) {
            // the alias is no longer allowed in this round: take an own buffer again
            self._mem_allocated = false;
            self.clear_output_memory();
            self._outputs = self.allocate_outputs(nullptr, false, self.is_dynamic());
            for (size_t i = 0; i < self._outputs.size(); ++i) {
                self.note_allocated_output(i);
            }
            self._mem_allocated = true;
            self.set_flag(ExecutionFlags::MEMORY_CHANGED);
            self.set_flag(ExecutionFlags::ARG_UPDATE_REQUIRED);
            self.set_arguments();
        }
        return;
    }
    if (aliased && self._outputs[0]->get_layout().identical(self._impl_params->get_output_layout())) {
        return;
    }
    self.bind_output_alias_of_input(0, 0, self._impl_params->get_output_layout());
    self._mem_allocated = false;
    self.set_flag(ExecutionFlags::MEMORY_CHANGED);
    self.set_flag(ExecutionFlags::ARG_UPDATE_REQUIRED);
    // the kernel list of the impl depends on the binding (the copy stage is skipped on the aliased output): refresh it right now
    self.set_arguments();
}
}  // namespace cldnn
