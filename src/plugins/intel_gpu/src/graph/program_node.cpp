// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "program_node.h"

#include <algorithm>

#include "activation_inst.h"
#include "condition_inst.h"
#include "concatenation_inst.h"
#include "dynamic_quantize_inst.h"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "loop_inst.h"
#include "primitive_inst.h"
#include "program_helpers.h"
#include "quantize_inst.h"
#include "reorder_inst.h"
#include "shape_of_inst.h"
#include "swiglu_inst.h"
#ifdef ENABLE_ONEDNN_FOR_GPU
#    include <impls/onednn/utils.hpp>

#    include "convolution_inst.h"
#    include "deconvolution_inst.h"
#    include "fully_connected_inst.h"
#    include "gemm_inst.h"
#    include "pooling_inst.h"
#    include "reduce_inst.h"
#endif  // ENABLE_ONEDNN_FOR_GPU

#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "json_object.h"
#include "to_string_utils.h"

using namespace cldnn;

static size_t get_shape_data_size(const layout& l) {
    if (l.is_static()) {
        return 0;
    }

    size_t size = layout::max_rank();  // all dimensions are stored
    const auto& dynamic_pad = l.data_padding._dynamic_dims_mask;
    for (size_t j = 0; j < layout::max_rank(); ++j) {
        if (static_cast<int>(dynamic_pad[j]) == 1) {
            size += 2;  // lower + upper
        }
    }

    return size;
}

void program_node::set_unique_id() {
    if (unique_id == 0) {
        unique_id = myprog.allocate_unique_id();
    }
}

program_node::program_node(std::shared_ptr<primitive> prim, program& prog)
    : desc(prim),
      myprog(prog),
      preferred_input_fmts({}),
      preferred_output_fmts({}),
      org_id(prim ? (prim->id) : std::string()) {
    if (prim) {
        num_outputs = prim->num_outputs;
        for (size_t i = 0; i < num_outputs; ++i) {
            layout output_layout = layout{ov::PartialShape{}, data_types::f32, format::bfyx};
            output_layout.data_padding = prim->get_output_padding(i);
            output_layouts.push_back(output_layout);
            valid_output_layouts.push_back(false);
        }
    }
    port_binding_specs.resize(std::max<size_t>(1, num_outputs));
}

void program_node::can_be_optimized(bool opt) {
    if (opt) {
        if (optimized.mode == exec_mode::run_kernel) {
            optimized.mode = exec_mode::noop_skip;
        }
    } else {
#ifndef NDEBUG
        if (is_type<concatenation>()) {
            for (const auto& dep : dependencies) {
                if (dep.first == nullptr) {
                    continue;
                }
                const size_t p = static_cast<size_t>(std::max(0, dep.second));
                if (p < dep.first->get_port_binding_specs().size()) {
                    const auto& ps = dep.first->get_port_binding(p);
                    const bool points_here = ps.anchor == provider_anchor::downstream_holder &&
                                             ps.relation == alias_relation::slice_write &&
                                             (ps.transient_holder == this || (unique_id != 0 && ps.holder_uid == unique_id));
                    OPENVINO_ASSERT(!points_here,
                                    "[GPU] Concat ",
                                    id(),
                                    " cannot be revoked via raw can_be_optimized(false); use inplace_proposal_guard::revoke_concat_inplace");
                }
            }
        }
#endif
        if (optimized.mode == exec_mode::run_kernel) {
            // run_kernel: nothing to undo; a no-op must not clear specs (overwrite specs and a revoked cascade concat's outer slot spec live here).
            return;
        }
        optimized.mode = exec_mode::run_kernel;
        for (auto& spec : port_binding_specs) {
            spec.reset_to_own_storage(false);
        }
    }
}

void program_node::replace_dependency(size_t idx, std::pair<program_node*, int32_t> new_dep, bool remove_if_dangling) {
    if (idx >= dependencies.size()) {
        return;
    }
    if (dependencies[idx].first == new_dep.first) {
        return;
    }

    if (is_type<loop>()) {
        loop_node& loop = *this;
        loop.update_primitive_map(dependencies[idx].first->id(), new_dep.first->id(), true);
    } else if (is_type<condition>()) {
        // condition maps its inputs to the branch parameters by input id, so keep the map in sync when an input is replaced
        // (e.g. by a reorder inserted in front of condition).
        condition_node& cond = *this;
        cond.update_primitive_map(dependencies[idx].first->id(), new_dep.first->id());
    }

    auto it = std::find(dependencies[idx].first->users.begin(), dependencies[idx].first->users.end(), this);
    if (it != dependencies[idx].first->users.end()) {
        dependencies[idx].first->users.erase(it);
    }

    if (remove_if_dangling) {
        myprog.remove_if_dangling(*dependencies[idx].first);
    }

    dependencies[idx].first = new_dep.first;
    dependencies[idx].second = new_dep.second;
    new_dep.first->users.push_back(this);
}

std::vector<layout> program_node::get_input_layouts() const {
    std::vector<layout> layouts;
    for (size_t i = 0; i < dependencies.size(); i++) {
        auto input_layout = get_input_layout(i);
        layouts.push_back(input_layout);
    }
    return layouts;
}

const layout& program_node::get_input_layout(size_t idx) const {
    const auto& d = get_dependency_with_port(idx);
    return d.first->get_output_layout(true, d.second);
}

const ov::PartialShape& program_node::get_input_pshape(size_t idx) const {
    return get_input_layout(idx).get_partial_shape();
}

ov::PartialShape program_node::get_output_pshape(size_t idx) const {
    if (!is_valid_output_layout(idx)) {
        return calc_output_layouts()[idx].get_partial_shape();
    }
    return get_output_layout(idx).get_partial_shape();
}

std::vector<layout> program_node::get_shape_info_input_layouts() const {
    std::vector<layout> res;
    for (size_t i = 0; i < get_dependencies().size(); i++) {
        const auto& d = get_dependency_with_port(i);
        res.push_back(d.first->get_output_layout(false, d.second));
    }

    return res;
}

std::map<size_t, size_t> program_node::get_input_port_to_shape_info_offset_map() const {
    std::map<size_t, size_t> res;
    size_t offset = 0;
    const auto& deps = get_shape_info_input_layouts();
    for (size_t i = 0; i < deps.size(); i++) {
        res[i] = offset;
        offset += get_shape_data_size(deps[i]);
    }

    return res;
}

std::map<size_t, size_t> program_node::get_output_port_to_shape_info_offset_map() const {
    std::map<size_t, size_t> res;
    size_t offset = get_total_shape_info_input_size();
    for (size_t i = 0; i < output_layouts.size(); i++) {
        res[i] = offset;
        offset += get_shape_data_size(output_layouts[i]);
    }

    return res;
}

size_t program_node::get_total_shape_info_input_size() const {
    size_t offset = 0;
    const auto& deps = get_shape_info_input_layouts();
    for (size_t i = 0; i < deps.size(); i++) {
        offset += get_shape_data_size(deps[i]);
    }

    return offset;
}

size_t program_node::get_total_shape_info_output_size() const {
    size_t offset = 0;
    for (size_t i = 0; i < output_layouts.size(); i++) {
        offset += get_shape_data_size(output_layouts[i]);
    }

    return offset;
}

size_t program_node::get_total_shape_info_size() const {
    return get_total_shape_info_input_size() + get_total_shape_info_output_size();
}

void program_node::replace_dependency(size_t idx, program_node& new_dep, bool remove_if_dangling) {
    replace_dependency(idx, std::make_pair(&new_dep, 0), remove_if_dangling);
}

void program_node::replace_dependency(const program_node& old_dep, std::pair<program_node*, int32_t> new_dep, bool remove_if_dangling) {
    for (size_t i = 0; i < dependencies.size(); ++i) {
        if (dependencies[i].first == &old_dep) {
            replace_dependency(i, new_dep, remove_if_dangling);
            return;
        }
    }
}

void program_node::replace_dependency(const program_node& old_dep, program_node& new_dep, bool remove_if_dangling) {
    replace_dependency(old_dep, std::make_pair(&new_dep, 0), remove_if_dangling);
}

std::vector<primitive_id> program_node::get_dependencies_ids() const {
    std::vector<primitive_id> dep_ids;
    for (const auto& dependency : dependencies) {
        dep_ids.push_back(dependency.first->get_primitive()->id);
    }
    return dep_ids;
}

void program_node::remove_dependency(size_t idx) {
    if (idx >= dependencies.size()) {
        return;
    }

    dependencies[idx].first->users.remove(this);
    myprog.remove_if_dangling(*dependencies[idx].first);
    dependencies.erase(dependencies.begin() + idx);
}

const std::vector<uint32_t>& program_node::get_memory_dependencies() const {
    return memory_dependencies.values();
}

bool program_node::has_memory_dependency(uint32_t id) const {
    return memory_dependencies.contains(id);
}

void program_node::add_memory_dependency(std::vector<size_t> prim_list) {
    for (size_t val : prim_list) {
        OPENVINO_ASSERT(val <= std::numeric_limits<uint32_t>::max(), "[GPU] Memory dependency id is out of uint32_t range: ", std::to_string(val));
        memory_dependencies.insert(static_cast<uint32_t>(val));
    }
}

void program_node::add_memory_dependency(const program_node& dep) {
    if (dep.may_use_mempool() && may_use_mempool()) {
        memory_dependencies.insert(static_cast<uint32_t>(dep.get_unique_id()));
    }
}

std::unique_ptr<json_composite> program_node::desc_to_json() const {
    std::unique_ptr<json_composite> node_info = std::unique_ptr<json_composite>(new json_composite());
    node_info->add("ptr", "node_" + std::to_string(reinterpret_cast<uintptr_t>(this)));
    node_info->add("id", id());
    node_info->add("type", desc->type_string());
    node_info->add("valid output layout", bool_to_str(valid_output_layouts[0]));
    std::stringstream s;
    s << get_preferred_impl_type();
    node_info->add("preferred impl", s.str());

    json_composite output_layouts_desc;
    for (size_t i = 0; i < output_layouts.size(); i++) {
        output_layouts_desc.add(std::to_string(i), output_layouts[i].to_short_string());
    }
    node_info->add("output layouts", output_layouts_desc);

    node_info->add("constant", bool_to_str(constant));
    node_info->add("in data flow", bool_to_str(data_flow));
    node_info->add("output", bool_to_str(output));
    node_info->add("optimized", bool_to_str(can_be_optimized()));

    json_composite fused_nodes_info;
    size_t index = 0;
    for (const auto& fused_desc : get_fused_primitives()) {
        json_composite fused_node_info;
        fused_node_info.add("id", fused_desc.desc->id);
        std::vector<primitive_id> dep_ids;
        for (auto dep : fused_desc.deps) {
            dep_ids.push_back(dep.first);
        }
        fused_node_info.add("dependencies", dep_ids);
        fused_node_info.add("dep start_idx", fused_desc.outer_dep_start_idx);
        json_composite info;
        for (size_t i = 0; i < fused_desc.output_layouts.size(); ++i) {
            info.add("data type" + std::to_string(i), dt_to_str(fused_desc.output_layouts[i].data_type));
        }
        info.add("format", output_layouts[0].format.to_string());
        info.add("size", output_layouts[0].to_short_string());
        fused_node_info.add("output layout", info);
        fused_nodes_info.add("fused primitive idx " + std::to_string(index++), fused_node_info);
    }
    node_info->add("fused primitives", fused_nodes_info);

#ifdef ENABLE_ONEDNN_FOR_GPU
    const auto& onednn_post_ops = get_fused_primitives_onednn();
    if (!onednn_post_ops.empty()) {
        size_t post_op_index = 0;
        json_composite post_ops_info;
        for (const auto& fused_prim_desc : onednn_post_ops) {
            json_composite post_op_info;
            post_op_info.add("post op", onednn_post_op_type_to_str(fused_prim_desc.op_type));
            post_op_info.add("memory dependency", fused_prim_desc.mem_dep);
            post_op_info.add("memory offset", fused_prim_desc.mem_offset);
            post_ops_info.add("post ops idx " + std::to_string(post_op_index++), post_op_info);
        }
        node_info->add("onednn post ops", post_ops_info);
    }
#endif

    std::vector<std::string> deps_ptrs;
    {
        bool empty = true;
        auto itr = dependencies.begin();
        while (itr != dependencies.end()) {
            if (empty) {
                empty = false;
            }
            auto ptr = std::to_string(reinterpret_cast<uintptr_t>(itr->first));
            auto port = std::to_string(itr->second);
            deps_ptrs.push_back(ptr + "(" + port + ")");
            itr++;
        }
        if (deps_ptrs.empty()) {
            deps_ptrs.push_back("null");
        }
    }
    node_info->add("dependencies", deps_ptrs);

    std::vector<std::string> users_ptrs;
    {
        bool empty = true;
        auto itr = users.begin();
        while (itr != users.end()) {
            if (empty) {
                empty = false;
            }
            users_ptrs.push_back(std::to_string(reinterpret_cast<uintptr_t>(*itr++)));
        }
        if (users_ptrs.empty()) {
            users_ptrs.push_back("null");
        }
    }
    node_info->add("users", users_ptrs);
    std::vector<std::string> impls;
    if (!selected_impl) {
        impls.push_back("null");
    } else {
#ifdef __clang__
#    pragma clang diagnostic push
#    pragma clang diagnostic ignored "-Wpotentially-evaluated-expression"
#endif
        impls.push_back(selected_impl->get_kernel_name());

        auto preferred_impl_type = get_preferred_impl_type();
        if (preferred_impl_type != impl_types::onednn && preferred_impl_type != impl_types::cpu) {
            auto kernels_dump_info = selected_impl->get_kernels_dump_info(*get_kernel_impl_params());
            json_composite cl_dump_info;
            cl_dump_info.add("batch_hash", kernels_dump_info.get_batch_hash());
            cl_dump_info.add("kernel_entry", kernels_dump_info.get_entries());
            node_info->add("cl dump_ info", cl_dump_info);
        }
#ifdef __clang__
#    pragma clang diagnostic pop
#endif
    }
    node_info->add("implementation", impls);

    std::vector<std::string> dependant_shape_of_nodes_ids;
    for (const auto* shape_of : dependant_shape_of_nodes) {
        dependant_shape_of_nodes_ids.push_back(shape_of->id());
    }
    node_info->add("dependant_shape_of_nodes_ids", dependant_shape_of_nodes_ids);
    node_info->add("in_shape_of_subgraph", in_shape_of_subgraph);
    return node_info;
}

void program_node::remove_dependency(program_node& node) {
    for (size_t i = 0; i < dependencies.size(); ++i) {
        if (dependencies[i].first == &node) {
            remove_dependency(i);
        }
    }
}

size_t program_node::get_user_index(const program_node& node) const {
    size_t idx = 0;
    for (const auto& user : users) {
        if (user == &node) {
            return idx;
        }
        idx++;
    }

    OPENVINO_THROW("[GPU] Search invalid user node" + node.id() + " node");
}

int32_t program_node::get_dependency_output_port(const program_node& node) const {
    for (size_t i = 0; i < dependencies.size(); ++i) {
        if (dependencies[i].first == &node) {
            return dependencies[i].second;
        }
    }

    OPENVINO_THROW("[GPU] Search invalid dependency output port" + node.id() + " node");
}
size_t program_node::get_dependency_index(const program_node& node) const {
    for (size_t i = 0; i < dependencies.size(); ++i) {
        if (dependencies[i].first == &node) {
            return i;
        }
    }

    OPENVINO_THROW("[GPU] Search invalid dependency node" + node.id() + " node");
}

bool program_node::is_detached(bool whole_branch) {
    if (!users.empty()) {
        return false;
    }
    return whole_branch || dependencies.empty();
}

layout program_node::calc_output_layout() const {
    bool allow_new_shape_infer = get_program().is_new_shape_infer();
    if (allow_new_shape_infer) {
        auto out_layouts = type()->calc_output_layouts(*this, *get_kernel_impl_params());
        if (!out_layouts.empty()) {
            GPU_DEBUG_TRACE_DETAIL << id() << ": calc_output_layout(new):" << out_layouts[0] << std::endl;
            return out_layouts[0];
        }
    }

    auto res = type()->calc_output_layout(*this, *get_kernel_impl_params());
    GPU_DEBUG_TRACE_DETAIL << id() << ": calc_output_layout:" << res << std::endl;

    return res;
}

std::vector<layout> program_node::calc_output_layouts() const {
    bool allow_new_shape_infer = get_program().is_new_shape_infer();
    if (allow_new_shape_infer) {
        auto out_layouts = type()->calc_output_layouts(*this, *get_kernel_impl_params());
        if (!out_layouts.empty()) {
            return out_layouts;
        }
    }

    return {type()->calc_output_layout(*this, *get_kernel_impl_params())};
}

const layout& program_node::get_output_layout(bool invalidate_users_if_changed, size_t idx) {
    if (valid_output_layouts[idx]) {
        return output_layouts[idx];
    }

    auto new_layouts = calc_output_layouts();
    set_output_layouts(new_layouts, invalidate_users_if_changed);
    return output_layouts[idx];
}

const layout& program_node::get_output_layout(size_t idx) const {
    if (!valid_output_layouts[idx]) {
        throw std::runtime_error("Output layout not calculated for " + id() + " node");
    }

    return output_layouts[idx];
}

const std::vector<layout>& program_node::get_output_layouts(bool invalidate_users_if_changed) {
    if (is_all_valid_output_layouts()) {
        return output_layouts;
    }

    auto new_layouts = calc_output_layouts();
    set_output_layouts(new_layouts, invalidate_users_if_changed);
    return output_layouts;
}

const std::vector<layout>& program_node::get_output_layouts() const {
    if (!is_all_valid_output_layouts()) {
        throw std::runtime_error("Output layouts not calculated for " + id() + " node");
    }

    return output_layouts;
}

layout program_node::get_non_padded_output_layout(bool invalidate_users_if_changed, size_t idx) {
    auto out_layout = get_output_layout(invalidate_users_if_changed, idx);
    auto result = layout({out_layout.data_type, out_layout.format, out_layout.get_tensor()});
    return result;
}

bool program_node::set_output_layout(layout& new_layout, bool invalidate_users_if_changed, size_t idx) {
    merge_output_padding(new_layout.data_padding, idx);
    OPENVINO_ASSERT(idx < output_layouts.size(),
                    id(),
                    " has invalid index : index is ",
                    std::to_string(idx),
                    " but output_layouts length is ",
                    std::to_string(output_layouts.size()));
    new_layout.data_padding = output_layouts[idx].data_padding;
    bool changed = (new_layout != output_layouts[idx]);
    if (changed && invalidate_users_if_changed) {  // output_layout has changed!
                                                   // invalidate users
        invalidate_users();
    }

    output_layouts[idx] = new_layout;
    valid_output_layouts[idx] = true;
    return changed;
}

bool program_node::set_output_layouts(std::vector<layout>& new_layouts, bool invalidate_users_if_changed) {
    bool changed = false;
    for (size_t i = 0; i < new_layouts.size(); ++i) {
        auto new_layout = new_layouts[i];
        changed |= set_output_layout(new_layout, invalidate_users_if_changed, i);
    }
    for (auto v : valid_output_layouts) {
        v = true;
    }
    return changed;
}

bool program_node::recalc_output_layout(bool invalidate_users_if_changed) {
    auto new_layout = calc_output_layout();
    return set_output_layout(new_layout, invalidate_users_if_changed);
}

bool program_node::recalc_output_layouts(bool invalidate_users_if_changed) {
    auto new_layouts = calc_output_layouts();
    return set_output_layouts(new_layouts, invalidate_users_if_changed);
}

bool program_node::is_dynamic() const {
    for (const auto& input : get_dependencies()) {
        if (input.first->is_dynamic_output_layout(input.second)) {
            return true;
        }
    }

    for (size_t i = 0; i < output_layouts.size(); ++i) {
        if (output_layouts[i].is_dynamic()) {
            return true;
        }
    }
    return false;
}

bool program_node::is_dynamic() {
    for (const auto& input : get_dependencies()) {
        if (input.first->is_dynamic_output_layout(input.second)) {
            return true;
        }
    }

    for (size_t i = 0; i < output_layouts.size(); ++i) {
        if (output_layouts[i].is_dynamic()) {
            return true;
        }
    }
    return false;
}

bool program_node::is_dynamic_output_layout(size_t idx) const {
    return output_layouts[idx].is_dynamic();
}

bool program_node::is_dynamic_output_layout(size_t idx) {
    return output_layouts[idx].is_dynamic();
}

bool program_node::has_padded_dependency() const {
    return std::any_of(get_dependencies().begin(), get_dependencies().end(), [](const std::pair<program_node*, int32_t>& dep) {
        return dep.first->is_padded();
    });
}

bool program_node::is_fused_dep(size_t dep_idx) const {
    const auto& fused_primitives = get_fused_primitives();
    return std::any_of(fused_primitives.begin(), fused_primitives.end(), [dep_idx](auto fused) {
        return fused.has_outer_dep() && static_cast<int32_t>(dep_idx) >= fused.outer_dep_start_idx;
    });
}

std::set<size_t> program_node::get_lockable_input_ids() const {
    auto* const impl = get_selected_impl();
    const bool has_cpu_impl = get_preferred_impl_type() == impl_types::cpu || ((impl != nullptr) && impl->is_cpu());
    if (has_cpu_impl && !is_type<shape_of>()) {
        std::set<size_t> dependencies_indexes;
        for (size_t i = 0; i < get_dependencies().size(); i++) {
            dependencies_indexes.insert(i);
        }

        return dependencies_indexes;
    }
    return {};
}

std::map<size_t, memory::ptr> program_node::get_const_memory_deps() const {
    std::map<size_t, memory::ptr> mem_deps;
    for (auto& i : get_shape_infer_dependencies()) {
        // Some primitives may have flexible count of deps (e.g. reshape), thus allow skipping some deps
        if (i >= get_dependencies().size()) {
            continue;
        }

        // exclude fused dependency
        if (is_fused_dep(i)) {
            continue;
        }

        // constant type only
        auto& dep = get_dependency(i);
        if (dep.is_type<data>()) {
            mem_deps.insert({i, dep.as<data>().get_attached_memory_ptr()});
        }
    }
    return mem_deps;
}

void program_node::invalidate_users() const {
    for (const auto& user : users) {
        for (size_t i = 0; i < user->valid_output_layouts.size(); ++i) {
            if (user->valid_output_layouts[i]) {
                if (user->get_preferred_output_fmt() != format::any) {
                    continue;
                }
                user->valid_output_layouts[i] = false;
                user->invalidate_users();
            }
        }
    }
}

void program_node::support_padding_all(bool support) {
    std::fill(_support_padding_in_axis.begin(), _support_padding_in_axis.end(), support);
}

bool program_node::is_padding_supported(int axis, int padding) const {
    if (!support_padding(axis)) {
        return false;
    }

    auto fmt = output_layouts[0].format;

    // WA for known cases of padding not supported in implementations
    if (fmt == format::b_fs_yx_fsv16) {
        if (axis == 0 || (axis == 1 && padding % 16 != 0)) {
            return false;
        }
    }

    if (fmt == format::fs_b_yx_fsv32 && (axis == 0)) {
        return false;
    }

    auto block_sizes_dims = format::per_axis_block_size(fmt);
    return std::all_of(block_sizes_dims.begin(), block_sizes_dims.end(), [axis, padding](const auto& block) {
        size_t block_axis = block.first;
        int block_size = block.second;

        if (axis != static_cast<int>(block_axis)) {
            return true;
        }

        return padding % block_size == 0;
    });
}

bool program_node::is_padded_spatial(size_t idx) const {
    const auto& layout = get_output_layout(idx);
    const auto& lower_size = layout.data_padding._lower_size;
    const auto& upper_size = layout.data_padding._upper_size;
    return std::any_of(std::begin(lower_size) + 2,
                       std::begin(lower_size) + 2 + layout.get_spatial_rank(),
                       [](const tensor::value_type& el) {
                           return el != 0;
                       }) ||
           std::any_of(std::begin(upper_size) + 2, std::begin(upper_size) + 2 + layout.get_spatial_rank(), [](const tensor::value_type& el) {
               return el != 0;
           });
}

void program_node::set_selected_impl(std::unique_ptr<primitive_impl> impl) {
    selected_impl = std::move(impl);
}

bool program_node::need_lockable_memory() const {
    bool need_lockable_mem = get_users().empty() || std::any_of(get_users().begin(), get_users().end(), [](const program_node* n) {
                                 auto* impl = n->get_selected_impl();
                                 return impl ? impl->is_cpu() : n->get_preferred_impl_type() == impl_types::cpu;
                             });

    return need_lockable_mem;
}

void program_node::init_preferred_fmt(size_t dep_node, size_t user_node) {
    preferred_input_fmts.resize(dep_node, format::any);
    preferred_output_fmts.resize(user_node, format::any);
}

void program_node::set_preferred_input_fmt(size_t idx, format::type type) {
    if (idx >= preferred_input_fmts.size()) {
        preferred_input_fmts.resize(idx + 1, format::any);
    }

    preferred_input_fmts.at(idx) = type;
}

void program_node::set_preferred_output_fmt(size_t idx, format::type type) {
    if (idx >= preferred_output_fmts.size()) {
        preferred_output_fmts.resize(idx + 1, format::any);
    }

    preferred_output_fmts.at(idx) = type;
}

bool program_node::can_use(impl_types impl_type) const {
    return get_primitive()->type->has_impl_for(*this, impl_type);
}

void program_node::select_preferred_formats(impl_types impl_type) {
    std::tie(preferred_input_fmts, preferred_output_fmts) = get_primitive()->type->query_preferred_formats(*this, impl_type);
}

void program_node::add_dependant_shape_of_node(const program_node* node) {
    OPENVINO_ASSERT(node->is_type<shape_of>() || node->is_type<input_layout>() || node->get_primitive()->is_shape_of_subgraph_root,
                    "[GPU] Expected node type is shape_of");
    dependant_shape_of_nodes.insert(node);
}

void program_node::set_num_outputs(size_t new_num_outputs) {
    OPENVINO_ASSERT(new_num_outputs >= num_outputs, "Decreasing number of outputs not supported.");

    num_outputs = new_num_outputs;
    if (valid_output_layouts.size() < new_num_outputs) {
        valid_output_layouts.insert(valid_output_layouts.end(), new_num_outputs - valid_output_layouts.size(), false);
    }
    if (output_layouts.size() < new_num_outputs) {
        output_layouts.insert(output_layouts.end(), new_num_outputs - output_layouts.size(), {});
    }
    if (preferred_output_fmts.size() < new_num_outputs) {
        preferred_output_fmts.insert(preferred_output_fmts.end(), new_num_outputs - preferred_output_fmts.size(), format::any);
    }
    if (port_binding_specs.size() < std::max<size_t>(1, new_num_outputs)) {
        port_binding_specs.resize(std::max<size_t>(1, new_num_outputs));
    }

    desc->num_outputs = new_num_outputs;
    if (desc->output_paddings.size() < new_num_outputs) {
        desc->output_paddings.insert(desc->output_paddings.end(), new_num_outputs - desc->output_paddings.size(), padding());
    }
    if (desc->output_data_types.size() < num_outputs) {
        desc->output_data_types.insert(desc->output_data_types.end(), num_outputs - desc->output_data_types.size(), optional_data_type());
    }
}

void program_node::save(cldnn::BinaryOutputBuffer& ob) const {
    ob << unique_id;
    ob << valid_output_layouts;
    ob << output_layouts;

    ob << preferred_input_fmts.size();
    for (auto preferred_input_fmt : preferred_input_fmts) {
        int32_t format_type_int = preferred_input_fmt;
        ob << format_type_int;
    }

    ob << preferred_output_fmts.size();
    for (auto preferred_output_fmt : preferred_output_fmts) {
        int32_t format_type_int = preferred_output_fmt;
        ob << format_type_int;
    }

    ob << dependencies.size();
    for (const auto& dep_pair : dependencies) {
        ob << dep_pair.first->id();
        ob << dep_pair.second;
    }

    ob << users.size();
    for (const auto& user_node : users) {
        ob << user_node->id();
    }

    ob << get_memory_dependencies();

    ob << make_data(&impl_type, sizeof(impl_type));
    ob << constant;
    ob << data_flow;
    ob << in_shape_of_subgraph;
    ob << static_cast<uint8_t>(optimized.mode);

    ob << output;
    ob << output_ports_mask.size();
    for (const bool b : output_ports_mask) {
        ob << static_cast<uint8_t>(b ? 1 : 0);
    }
    ob << user_mark;
    ob << port_binding_specs.size();
    for (const auto& ps : port_binding_specs) {
        const uint32_t huid = (ps.holder_uid == 0 && ps.transient_holder != nullptr)
                                  ? static_cast<uint32_t>(ps.transient_holder->get_unique_id())
                                  : ps.holder_uid;
        ob << static_cast<uint8_t>(ps.certainty);
        ob << static_cast<uint8_t>(ps.relation);
        ob << static_cast<uint8_t>(ps.off_mode);
        ob << static_cast<uint8_t>(ps.anchor);
        ob << ps.edge_idx;
        ob << huid;
        ob << ps.provider_port;
        ob << ps.static_byte_offset;
        ob << ps.allow_empty_noop_view;
    }
    ob << share_buffer;
    ob << pool_class_root;
    ob << alias_pool_root_uid;
    for (const auto& _support_padding : _support_padding_in_axis) {
        ob << _support_padding;
    }

    ob << has_reused_memory;
    ob << reused_memory_color;

    // fused_prims;
    {
        ob << fused_prims.size();
        for (const auto& f_desc : fused_prims) {
            if (get_program().has_node(f_desc.desc->id)) {
                ob << true;
                ob << f_desc.desc->id;
            } else {
                ob << false;
                ob << f_desc.desc;
            }
            ob << f_desc.input_layout;
            size_t num_output_layouts = f_desc.output_layouts.size();
            ob << num_output_layouts;
            for (const auto& output_layout : f_desc.output_layouts) {
                ob << output_layout;
            }
            ob << cldnn::prim_map_storage::instance().get_type_string(f_desc.f_param->type());
            if (f_desc.f_param->type() == activation::type_id()) {
                auto casted = std::dynamic_pointer_cast<ActivationFuseParams>(f_desc.f_param);
                if (get_program().has_node(casted->_desc->id)) {
                    ob << true;
                    ob << casted->_desc->id;
                } else {
                    ob << false;
                    ob << casted->_desc;
                }
            } else if (f_desc.f_param->type() == reorder::type_id()) {
                auto casted = std::dynamic_pointer_cast<ReorderFuseParams>(f_desc.f_param);
                ob << casted->_in;
                ob << casted->_out;
            } else if (f_desc.f_param->type() == eltwise::type_id()) {
                auto casted = std::dynamic_pointer_cast<EltwiseFuseParams>(f_desc.f_param);
                if (get_program().has_node(casted->_desc->id)) {
                    ob << true;
                    ob << casted->_desc->id;
                } else {
                    ob << false;
                    ob << casted->_desc;
                }
            } else if (f_desc.f_param->type() == quantize::type_id()) {
                auto casted = std::dynamic_pointer_cast<QuantizeFuseParams>(f_desc.f_param);
                ob << casted->_out_layout;
                ob << casted->_scale_shift_opt;
                ob << casted->_need_post_scale;
                ob << casted->_need_post_shift;
                ob << casted->_need_pre_shift;
                ob << casted->_need_clamp;
                ob << casted->_need_min_clamp;
                ob << casted->_need_max_clamp;
                ob << casted->_per_tensor_input_range;
                ob << casted->_per_tensor_input_scale;
                ob << casted->_per_tensor_input_shift;
                ob << casted->_per_tensor_output_range;
                ob << casted->_per_tensor_output_scale;
                ob << casted->_per_tensor_output_shift;
                ob << casted->_in_lo;
                ob << casted->_in_hi;
                ob << casted->_in_scale;
                ob << casted->_in_shift;
                ob << casted->_out_lo;
                ob << casted->_out_hi;
                ob << casted->_out_scale;
                ob << casted->_out_shift;
            } else if (f_desc.f_param->type() == swiglu::type_id()) {
                auto casted = std::dynamic_pointer_cast<SwigluFuseParams>(f_desc.f_param);
                if (get_program().has_node(casted->_desc->id)) {
                    ob << true;
                    ob << casted->_desc->id;
                } else {
                    ob << false;
                    ob << casted->_desc;
                }
            } else if (f_desc.f_param->type() == dynamic_quantize::type_id()) {
                auto casted = std::dynamic_pointer_cast<DynamicQuantizeFuseParams>(f_desc.f_param);
				ob << make_data(&casted->_attrs.quantization_type, sizeof(casted->_attrs.quantization_type));
				ob << make_data(&casted->_attrs.quantization_dt, sizeof(casted->_attrs.quantization_dt));
				ob << make_data(&casted->_attrs.scale_dt, sizeof(casted->_attrs.scale_dt));
				ob << make_data(&casted->_attrs.zp_dt, sizeof(casted->_attrs.zp_dt));
				ob << make_data(&casted->_attrs.precomputed_reduction_dt, sizeof(casted->_attrs.precomputed_reduction_dt));
				ob << casted->_attrs.precomputed_reduction;
				ob << casted->_attrs.group_sizes;
				ob << casted->_attrs.scales_zp_output_order;
				ob << make_data(&casted->_attrs.output_storage_type, sizeof(casted->_attrs.output_storage_type));
                ob << casted->_input_size;
            }

            ob << f_desc.deps.size();
            for (const auto& dep : f_desc.deps) {
                ob << dep.first;
                ob << dep.second;
            }
            ob << f_desc.fused_deps.size();
            for (const auto& f_dep : f_desc.fused_deps) {
                ob << f_dep.first;
                ob << f_dep.second;
            }
            ob << f_desc.outer_dep_start_idx;
            ob << f_desc.total_num_deps;

            ob << f_desc.inputs.size();
            for (const auto& f_in : f_desc.inputs) {
                ob << static_cast<int32_t>(f_in.m_element_type);
                ob << static_cast<int32_t>(f_in.m_type);
                ob << f_in.m_idx;
            }
        }
    }
#ifdef ENABLE_ONEDNN_FOR_GPU
    size_t num_fused_prims = fused_prims_onednn.size();
    ob << num_fused_prims;
    for (auto fused_prim : fused_prims_onednn) {
        ob << make_data(&fused_prim.op_type, sizeof(onednn_post_op_type));
        ob << fused_prim.mem_offset;
        ob << fused_prim.mem_dep;
        ob << make_data(&fused_prim.tag, sizeof(dnnl::memory::format_tag));
        ob << fused_prim.flatten;
        ob << fused_prim.dims;
        ob << make_data(&fused_prim.dt, sizeof(dnnl::memory::data_type));
    }
#endif  // ENABLE_ONEDNN_FOR_GPU
}

void program_node::load(cldnn::BinaryInputBuffer& ib) {
    ib >> unique_id;
    ib >> valid_output_layouts;
    ib >> output_layouts;

    {
        // preferred_input_fmts
        size_t preferred_input_fmts_size;
        int32_t format_type_int;
        ib >> preferred_input_fmts_size;
        preferred_input_fmts.clear();
        for (size_t i = 0; i < preferred_input_fmts_size; ++i) {
            ib >> format_type_int;
            preferred_input_fmts.push_back((format::type)format_type_int);
        }
    }

    {
        // preferred_input_fmts
        size_t preferred_output_fmts_size;
        int32_t format_type_int;
        ib >> preferred_output_fmts_size;
        preferred_output_fmts.clear();
        for (size_t i = 0; i < preferred_output_fmts_size; ++i) {
            ib >> format_type_int;
            preferred_output_fmts.push_back((format::type)format_type_int);
        }
    }

    {
        // dependencies
        size_t deps_size;
        primitive_id dep_id;
        int32_t dep_idx;
        ib >> deps_size;
        dependencies.clear();
        for (size_t i = 0; i < deps_size; ++i) {
            ib >> dep_id;
            ib >> dep_idx;
            dependencies.emplace_back(std::make_pair(get_program().get_node_ptr(dep_id).get(), dep_idx));
        }
    }

    {
        // users
        size_t users_size;
        primitive_id user_id;
        ib >> users_size;
        users.clear();
        users.resize(0);
        for (size_t i = 0; i < users_size; ++i) {
            ib >> user_id;
            users.push_back(get_program().get_node_ptr(user_id).get());
        }
    }

    std::vector<uint32_t> loaded_memory_dependencies;
    ib >> loaded_memory_dependencies;
    memory_dependencies = memory_dependency_set(std::move(loaded_memory_dependencies));

    ib >> make_data(&impl_type, sizeof(impl_type));
    ib >> constant;
    ib >> data_flow;
    ib >> in_shape_of_subgraph;
    uint8_t raw_exec_mode = 0;
    ib >> raw_exec_mode;
    optimized.mode = static_cast<exec_mode>(raw_exec_mode);

    ib >> output;
    size_t num_out_ports = 0;
    ib >> num_out_ports;
    output_ports_mask.assign(num_out_ports, false);
    for (size_t i = 0; i < num_out_ports; ++i) {
        uint8_t b = 0;
        ib >> b;
        output_ports_mask[i] = (b != 0);
    }
    ib >> user_mark;
    size_t num_port_specs = 0;
    ib >> num_port_specs;
    port_binding_specs.assign(num_port_specs, port_binding_spec{});
    for (size_t i = 0; i < num_port_specs; ++i) {
        uint8_t c = 0, rel = 0, off = 0, anc = 0;
        ib >> c >> rel >> off >> anc;
        auto& ps = port_binding_specs[i];
        ps.certainty = static_cast<binding_certainty>(c);
        ps.relation = static_cast<alias_relation>(rel);
        ps.off_mode = static_cast<offset_mode>(off);
        ps.anchor = static_cast<provider_anchor>(anc);
        ib >> ps.edge_idx;
        ib >> ps.holder_uid;
        ib >> ps.provider_port;
        ib >> ps.static_byte_offset;
        ib >> ps.allow_empty_noop_view;
    }
    if (port_binding_specs.empty()) {
        port_binding_specs.resize(std::max<size_t>(1, num_outputs));
    }
    ib >> share_buffer;
    ib >> pool_class_root;
    ib >> alias_pool_root_uid;
    for (auto& _support_padding : _support_padding_in_axis) {
        ib >> _support_padding;
    }
    ib >> has_reused_memory;
    ib >> reused_memory_color;

    // fused_prims;
    {
        size_t fused_desc_size;
        ib >> fused_desc_size;
        for (size_t i = 0; i < fused_desc_size; ++i) {
            bool exist_prim;
            ib >> exist_prim;
            std::shared_ptr<const primitive> desc;
            if (exist_prim) {
                primitive_id desc_id;
                ib >> desc_id;
                desc = get_program().get_node_ptr(desc_id)->desc;
            } else {
                ib >> desc;
            }
            auto f_desc = fused_primitive_desc(desc);
            ib >> f_desc.input_layout;
            size_t num_output_layouts;
            ib >> num_output_layouts;
            for (size_t i = 0; i < num_output_layouts; ++i) {
                layout layout;
                ib >> layout;
                f_desc.output_layouts.push_back(layout);
            }

            std::string f_param_type_str;
            ib >> f_param_type_str;
            auto* f_param_type = cldnn::prim_map_storage::instance().get_type_id(f_param_type_str);
            if (f_param_type == activation::type_id()) {
                ib >> exist_prim;
                std::shared_ptr<activation> param_desc;
                if (exist_prim) {
                    primitive_id desc_id;
                    ib >> desc_id;
                    param_desc = std::dynamic_pointer_cast<activation>(get_program().get_node_ptr(desc_id)->desc);
                } else {
                    ib >> param_desc;
                }
                f_desc.f_param = std::make_shared<ActivationFuseParams>(param_desc);
            } else if (f_param_type == reorder::type_id()) {
                layout in, out;
                ib >> in;
                ib >> out;
                f_desc.f_param = std::make_shared<ReorderFuseParams>(in, out);
            } else if (f_param_type == eltwise::type_id()) {
                ib >> exist_prim;
                std::shared_ptr<eltwise> param_desc;
                if (exist_prim) {
                    primitive_id desc_id;
                    ib >> desc_id;
                    param_desc = std::dynamic_pointer_cast<eltwise>(get_program().get_node_ptr(desc_id)->desc);
                } else {
                    ib >> param_desc;
                }
                f_desc.f_param = std::make_shared<EltwiseFuseParams>(param_desc);
            } else if (f_param_type == quantize::type_id()) {
                layout out_layout;
                bool scale_shift_opt;
                bool need_post_scale;
                bool need_post_shift;
                bool need_pre_shift;
                bool need_clamp;
                bool need_min_clamp;
                bool need_max_clamp;
                bool per_tensor_input_range;
                bool per_tensor_input_scale;
                bool per_tensor_input_shift;
                bool per_tensor_output_range;
                bool per_tensor_output_scale;
                bool per_tensor_output_shift;
                float in_lo;
                float in_hi;
                float in_scale;
                float in_shift;
                float out_lo;
                float out_hi;
                float out_scale;
                float out_shift;

                ib >> out_layout;
                ib >> scale_shift_opt;
                ib >> need_post_scale;
                ib >> need_post_shift;
                ib >> need_pre_shift;
                ib >> need_clamp;
                ib >> need_min_clamp;
                ib >> need_max_clamp;
                ib >> per_tensor_input_range;
                ib >> per_tensor_input_scale;
                ib >> per_tensor_input_shift;
                ib >> per_tensor_output_range;
                ib >> per_tensor_output_scale;
                ib >> per_tensor_output_shift;
                ib >> in_lo;
                ib >> in_hi;
                ib >> in_scale;
                ib >> in_shift;
                ib >> out_lo;
                ib >> out_hi;
                ib >> out_scale;
                ib >> out_shift;

                f_desc.f_param = std::make_shared<QuantizeFuseParams>(out_layout,
                                                                      scale_shift_opt,
                                                                      need_post_scale,
                                                                      need_post_shift,
                                                                      need_pre_shift,
                                                                      need_clamp,
                                                                      need_min_clamp,
                                                                      need_max_clamp,
                                                                      per_tensor_input_range,
                                                                      per_tensor_input_scale,
                                                                      per_tensor_input_shift,
                                                                      per_tensor_output_range,
                                                                      per_tensor_output_scale,
                                                                      per_tensor_output_shift,
                                                                      in_lo,
                                                                      in_hi,
                                                                      in_scale,
                                                                      in_shift,
                                                                      out_lo,
                                                                      out_hi,
                                                                      out_scale,
                                                                      out_shift);
            } else if (f_param_type == swiglu::type_id()) {
                ib >> exist_prim;
                std::shared_ptr<swiglu> param_desc;
                if (exist_prim) {
                    primitive_id desc_id;
                    ib >> desc_id;
                    param_desc = std::dynamic_pointer_cast<swiglu>(get_program().get_node_ptr(desc_id)->desc);
                } else {
                    ib >> param_desc;
                }
                f_desc.f_param = std::make_shared<SwigluFuseParams>(param_desc);

            } else if (f_param_type == dynamic_quantize::type_id()) {
                dynamic_quantize::Attributes attrs;
                size_t input_size;
				ib >> make_data(&attrs.quantization_type, sizeof(attrs.quantization_type));
				ib >> make_data(&attrs.quantization_dt, sizeof(attrs.quantization_dt));
				ib >> make_data(&attrs.scale_dt, sizeof(attrs.scale_dt));
				ib >> make_data(&attrs.zp_dt, sizeof(attrs.zp_dt));
				ib >> make_data(&attrs.precomputed_reduction_dt, sizeof(attrs.precomputed_reduction_dt));
				ib >> attrs.precomputed_reduction;
				ib >> attrs.group_sizes;
				ib >> attrs.scales_zp_output_order;
				ib >> make_data(&attrs.output_storage_type, sizeof(attrs.output_storage_type));
                ib >> input_size;
                f_desc.f_param = std::make_shared<DynamicQuantizeFuseParams>(attrs, input_size);
            } else {
                f_desc.f_param = std::make_shared<NodeFuseParams>(f_param_type);
            }

            size_t num_deps;
            primitive_id prim_id;
            size_t idx;
            ib >> num_deps;
            f_desc.deps.clear();
            for (size_t i = 0; i < num_deps; ++i) {
                ib >> prim_id;
                ib >> idx;
                f_desc.deps.emplace_back(std::make_pair(prim_id, idx));
            }
            ib >> num_deps;
            f_desc.fused_deps.clear();
            for (size_t i = 0; i < num_deps; ++i) {
                ib >> prim_id;
                ib >> idx;
                f_desc.fused_deps[prim_id] = idx;
            }
            ib >> f_desc.outer_dep_start_idx;
            ib >> f_desc.total_num_deps;

            size_t num_fused_inputs;
            ib >> num_fused_inputs;
            for (size_t i = 0; i < num_fused_inputs; ++i) {
                int32_t input_type, element_type;
                size_t idx;

                ib >> element_type;
                ib >> input_type;
                ib >> idx;

                auto input_desc =
                    fused_primitive_desc::InputDescriptor{static_cast<FusedInputType>(input_type), idx, static_cast<ov::element::Type_t>(element_type)};
                f_desc.inputs.emplace_back(input_desc);
            }

            fused_prims.emplace_back(f_desc);
        }
    }
#ifdef ENABLE_ONEDNN_FOR_GPU
    size_t num_fused_prims;
    ib >> num_fused_prims;
    fused_prims_onednn.resize(num_fused_prims);
    for (size_t idx = 0; idx < num_fused_prims; ++idx) {
        ib >> make_data(&fused_prims_onednn[idx].op_type, sizeof(onednn_post_op_type));
        ib >> fused_prims_onednn[idx].mem_offset;
        ib >> fused_prims_onednn[idx].mem_dep;
        ib >> make_data(&fused_prims_onednn[idx].tag, sizeof(dnnl::memory::format_tag));
        ib >> fused_prims_onednn[idx].flatten;
        ib >> fused_prims_onednn[idx].dims;
        ib >> make_data(&fused_prims_onednn[idx].dt, sizeof(dnnl::memory::data_type));
    }

    // F5: a placeholder for every node, oneDNN ones included. The frozen list read above and the post-ops of the impl loaded later
    // are the authoritative pair; the lazy init_onednn_primitive_attributes() would re-run the live predicates with the current
    // build and overwrite the deserialized list (cache import must not recompute).
    onednn_attrs = std::make_shared<dnnl::primitive_attr>();
#endif  // ENABLE_ONEDNN_FOR_GPU
}

/* ----------------------------------------- */
/* Onednn fused operations integration logic */
/* ----------------------------------------- */

#ifdef ENABLE_ONEDNN_FOR_GPU

dnnl::post_ops program_node::try_optimize_post_ops(std::vector<fused_primitive_desc_onednn>& cur_post_ops,
                                                   dnnl::post_ops& p_ops,
                                                   const std::shared_ptr<dnnl::primitive_attr>& attr,
                                                   bool& optimization_is_completed) const {
    // Create new dnnl::post_ops object which will be filled inside the optimization process
    dnnl::post_ops optimized_p_ops;

    // Add new post-op into optimized_p_ops structure
    auto add_post_op = [&](onednn_post_op_type type, const dnnl::post_ops& cur_p_ops, dnnl::post_ops& new_p_ops, int idx) {
        GPU_DEBUG_TRACE << "add_post_op: " << type << ", idx: " << idx << ", cur_p_ops: " << cur_p_ops.len() << ", new_p_ops: " << new_p_ops.len() << std::endl;
        switch (type) {
        case onednn_post_op_type::eltwise_act:
        case onednn_post_op_type::eltwise_clip:
        case onednn_post_op_type::eltwise_linear:
        case onednn_post_op_type::eltwise_round:
        case onednn_post_op_type::eltwise_hardsigmoid: {
            dnnl::algorithm alg;
            float alpha, beta;
            cur_p_ops.get_params_eltwise(idx, alg, alpha, beta);
            new_p_ops.append_eltwise(alg, alpha, beta);
            break;
        }

        case onednn_post_op_type::binary_add:
        case onednn_post_op_type::binary_sub:
        case onednn_post_op_type::binary_mul:
        case onednn_post_op_type::binary_mul_inplace:
        case onednn_post_op_type::binary_max:
        case onednn_post_op_type::binary_min:
        case onednn_post_op_type::binary_div: {
            dnnl::algorithm alg;
            dnnl::memory::desc desc;
            cur_p_ops.get_params_binary(idx, alg, desc);
            new_p_ops.append_binary(alg, desc);
            break;
        }

        case onednn_post_op_type::binary_relu: {
            int mask;
            cur_p_ops.get_params_prelu(idx, mask);
            new_p_ops.append_prelu(mask);
            break;
        }

        case onednn_post_op_type::scale: {
            break;
        }

        case onednn_post_op_type::sum: {
            float scale;
            dnnl::memory::data_type data_type;
            cur_p_ops.get_params_sum(idx, scale, data_type);
            // Only conv supports data type specification in append_sum. Other primitives(deconv, fc) do not support it.
            if (is_type<convolution>()) {
                new_p_ops.append_sum(scale, 0 /*zero_point*/, data_type);
            } else {
                new_p_ops.append_sum(scale);
            }
            break;
        }

        case onednn_post_op_type::optimized:
        case onednn_post_op_type::optimized_sum:
        case onednn_post_op_type::optimized_eltwise_act:
        case onednn_post_op_type::optimized_eltwise_linear:
        case onednn_post_op_type::optimized_eltwise_clip:
        case onednn_post_op_type::optimized_eltwise_round: {
            // Current operation already has been optimized => don't need extra actions
            break;
        }

        default:
            throw std::runtime_error("Unsupported onednn post-operation type");
        }
    };

    // Check that post-op type is any optimized
    auto type_is_any_optimized = [](onednn_post_op_type type) -> bool {
        return type == onednn_post_op_type::optimized || type == onednn_post_op_type::optimized_sum || type == onednn_post_op_type::optimized_eltwise_act ||
               type == onednn_post_op_type::optimized_eltwise_linear || type == onednn_post_op_type::optimized_eltwise_clip ||
               type == onednn_post_op_type::optimized_eltwise_round;
    };

    // Check that post-op type is eltwise
    auto type_is_eltwise = [](onednn_post_op_type type) -> bool {
        return type == onednn_post_op_type::eltwise_round || type == onednn_post_op_type::eltwise_linear || type == onednn_post_op_type::eltwise_clip ||
               type == onednn_post_op_type::eltwise_act;
    };

    // Check that post-op type is binary_add or binary_mul
    auto type_is_binary_add_or_mul = [](onednn_post_op_type type) -> bool {
        return type == onednn_post_op_type::binary_add || type == onednn_post_op_type::binary_mul;
    };

    // Simple post-op type checks
    auto type_is_optimized = [](onednn_post_op_type type) -> bool {
        return type == onednn_post_op_type::optimized;
    };
    auto type_is_eltwise_linear = [](onednn_post_op_type type) -> bool {
        return type == onednn_post_op_type::eltwise_linear;
    };
    auto type_is_optimized_eltwise = [](onednn_post_op_type type) -> bool {
        return type == onednn_post_op_type::optimized_eltwise_act || type == onednn_post_op_type::optimized_eltwise_linear ||
               type == onednn_post_op_type::optimized_eltwise_round || type == onednn_post_op_type::optimized_eltwise_clip;
    };
    auto type_is_binary_add = [](onednn_post_op_type type) -> bool {
        return type == onednn_post_op_type::binary_add;
    };
    auto type_is_binary_mul = [](onednn_post_op_type type) -> bool {
        return type == onednn_post_op_type::binary_mul;
    };
    auto type_is_optimized_sum = [](onednn_post_op_type type) -> bool {
        return type == onednn_post_op_type::optimized_sum;
    };
    auto type_is_scale = [](onednn_post_op_type type) -> bool {
        return type == onednn_post_op_type::scale;
    };

    auto get_eltwise_type = [](onednn_post_op_type type) {
        switch (type) {
        case onednn_post_op_type::optimized_eltwise_act:
            return onednn_post_op_type::eltwise_act;
        case onednn_post_op_type::optimized_eltwise_clip:
            return onednn_post_op_type::eltwise_clip;
        case onednn_post_op_type::optimized_eltwise_linear:
            return onednn_post_op_type::eltwise_linear;
        case onednn_post_op_type::optimized_eltwise_round:
            return onednn_post_op_type::eltwise_round;
        default:
            throw std::runtime_error("Unsupported optimized eltwise post-operation type");
            break;
        }
    };

    auto remove_optimized_prefix = [&](std::vector<fused_primitive_desc_onednn>& post_ops) {
        // Check and update post-op map if we already optimized something
        auto iter = post_ops.begin();
        while (iter != post_ops.end()) {
            if (type_is_optimized_sum(iter->op_type)) {
                iter->op_type = onednn_post_op_type::sum;
                ++iter;
            } else if (type_is_optimized_eltwise(iter->op_type)) {
                iter->op_type = get_eltwise_type(iter->op_type);
                ++iter;
            } else if (type_is_optimized(iter->op_type)) {
                iter = post_ops.erase(iter);
            } else {
                ++iter;
            }
        }
    };

    int cur_post_op_idx = 1;
    int prev_post_op_idx = 0;
    bool optimization_done = false;

    GPU_DEBUG_TRACE << "================================================" << std::endl;
    GPU_DEBUG_TRACE << " " << id() << ", num of post_ops " << p_ops.len() << std::endl;
    GPU_DEBUG_TRACE << " * p_ops: " << std::endl;
    for (int i = 0; i < p_ops.len(); i++) {
        GPU_DEBUG_TRACE << "    " << i << ": " << static_cast<int>(p_ops.kind(i)) << std::endl;
    }

    GPU_DEBUG_TRACE << " * cur_post_ops: " << std::endl;
    for (size_t i = 0; i < cur_post_ops.size(); i++) {
        GPU_DEBUG_TRACE << "    " << i << ": " << cur_post_ops[i].op_type << std::endl;
    }

    remove_optimized_prefix(cur_post_ops);

    GPU_DEBUG_TRACE << "remove optimized prefix ------------------------" << std::endl;
    GPU_DEBUG_TRACE << " " << id() << ", num of post_ops " << p_ops.len() << std::endl;
    GPU_DEBUG_TRACE << " * p_ops: " << std::endl;
    for (int i = 0; i < p_ops.len(); i++) {
        GPU_DEBUG_TRACE << "    " << i << ": " << static_cast<int>(p_ops.kind(i)) << std::endl;
    }
    GPU_DEBUG_TRACE << " * cur_post_ops: " << std::endl;
    for (size_t i = 0; i < cur_post_ops.size(); i++) {
        GPU_DEBUG_TRACE << "    " << i << ": " << cur_post_ops[i].op_type << std::endl;
    }
    GPU_DEBUG_TRACE << "----------------------------------->>>>>>>>>>>>>" << std::endl;

    // Get post-ops size for current node
    int post_ops_size = static_cast<int>(cur_post_ops.size());

    auto get_optimized_eltwise_type = [](onednn_post_op_type type) {
        switch (type) {
        case onednn_post_op_type::eltwise_linear:
            return onednn_post_op_type::optimized_eltwise_linear;
        case onednn_post_op_type::eltwise_act:
            return onednn_post_op_type::optimized_eltwise_act;
        case onednn_post_op_type::eltwise_round:
            return onednn_post_op_type::optimized_eltwise_round;
        case onednn_post_op_type::eltwise_clip:
            return onednn_post_op_type::optimized_eltwise_clip;
        default:
            throw std::runtime_error("Unsupported optimized eltwise post-operation type");
            break;
        }
    };

    // Try to combine pairs of arithmetic post-ops (adds and muls) into one operation inside this cycle
    while (!optimization_done) {
        auto cur_type = cur_post_ops[cur_post_op_idx].op_type;
        auto prev_type = cur_post_ops[prev_post_op_idx].op_type;

        GPU_DEBUG_TRACE << "before prev_post_op_idx: " << prev_post_op_idx << ", cur_post_op_idx: " << cur_post_op_idx << std::endl;

        // Ignore optimized operations for "previous" operation in our operation pair
        while (type_is_any_optimized(prev_type) && prev_post_op_idx < post_ops_size - 1) {
            prev_post_op_idx++;
            if (prev_post_op_idx == cur_post_op_idx && cur_post_op_idx < post_ops_size - 1) {
                cur_post_op_idx++;
            }
            prev_type = cur_post_ops[prev_post_op_idx].op_type;
            cur_type = cur_post_ops[cur_post_op_idx].op_type;
        }

        // Ignore optimized operations for "current" operation in our operation pair
        while (type_is_any_optimized(cur_type) && cur_post_op_idx < post_ops_size - 1) {
            cur_post_op_idx++;
            cur_type = cur_post_ops[cur_post_op_idx].op_type;
        }

        GPU_DEBUG_TRACE << "after prev_post_op_idx: " << prev_post_op_idx << ", cur_post_op_idx: " << cur_post_op_idx << std::endl;

        // If prev_post_op_idx and cur_idx are same, add the last post-op to dnnl::post_ops
        if (prev_post_op_idx == post_ops_size - 1 && prev_post_op_idx == cur_post_op_idx && !type_is_any_optimized(prev_type)) {
            add_post_op(prev_type, p_ops, optimized_p_ops, prev_post_op_idx);
            break;
        }

        // If this is the last pair and it's optimized - add the last post-op and go out from the cycle
        if (cur_post_op_idx == post_ops_size - 1 && (type_is_any_optimized(cur_type) || type_is_any_optimized(prev_type))) {
            if (!type_is_any_optimized(prev_type)) {
                add_post_op(prev_type, p_ops, optimized_p_ops, prev_post_op_idx);
            }
            if (!type_is_any_optimized(cur_type)) {
                add_post_op(cur_type, p_ops, optimized_p_ops, cur_post_op_idx);
            }
            break;
        }

        // Post-ops combinations which can be simplified
        auto eltw_and_eltw = type_is_eltwise(cur_type) && type_is_eltwise(prev_type);
        auto bin_and_eltw = type_is_binary_add_or_mul(cur_type) && type_is_eltwise_linear(prev_type);
        auto eltw_and_bin = type_is_eltwise_linear(cur_type) && type_is_binary_add_or_mul(prev_type);
        auto eltw_and_scale = type_is_eltwise_linear(cur_type) && type_is_scale(prev_type);

        auto can_try_optimize = eltw_and_eltw || bin_and_eltw || eltw_and_bin || eltw_and_scale;

        bool cur_ops_pair_is_optimized = false;

        if (can_try_optimize) {
            auto update_buf_inplace = [&](memory::ptr mem_ptr, size_t elem_count, auto fn) {
                auto& stream = mem_ptr->get_engine()->get_service_stream();
                if (mem_ptr->get_allocation_type() != allocation_type::usm_device) {
                    mem_lock<float, mem_lock_type::read_write> lock(mem_ptr, stream);
                    fn(lock.data(), elem_count);
                } else {
                    std::vector<float> host(elem_count);
                    mem_ptr->copy_to(stream, host.data(), true);
                    fn(host.data(), elem_count);
                    mem_ptr->copy_from(stream, host.data(), true);
                }
            };

            if (eltw_and_eltw) {
                dnnl::algorithm cur_alg, prev_alg;
                float cur_alpha, prev_alpha, cur_beta, prev_beta;

                p_ops.get_params_eltwise(prev_post_op_idx, prev_alg, prev_alpha, prev_beta);
                p_ops.get_params_eltwise(cur_post_op_idx, cur_alg, cur_alpha, cur_beta);

                auto eltw_linear_and_eltw_linear = type_is_eltwise_linear(cur_type) && type_is_eltwise_linear(prev_type);

                // eltwise_linear + eltwise_linear combination can be optimized always
                if (eltw_linear_and_eltw_linear) {
                    dnnl::post_ops eltw_p_op;
                    float optimized_alpha = cur_alpha * prev_alpha;
                    float optimized_beta = cur_alpha * prev_beta + cur_beta;
                    eltw_p_op.append_eltwise(cur_alg, optimized_alpha, optimized_beta);

                    // Combine 2 eltwises into one
                    add_post_op(cur_type, eltw_p_op, optimized_p_ops, 0);

                    // Marked current and previous eltwise operations as 'optimized' (they will be ignored on the next iteration of cycle)
                    cur_post_ops[cur_post_op_idx].op_type = onednn_post_op_type::optimized;
                    cur_post_ops[prev_post_op_idx].op_type = get_optimized_eltwise_type(prev_type);

                    // Set the flag if extra optimizations checking is needed
                    if (cur_post_op_idx < post_ops_size - 1) {
                        if (type_is_eltwise_linear(cur_post_ops[cur_post_op_idx + 1].op_type) ||
                            type_is_binary_add_or_mul(cur_post_ops[cur_post_op_idx + 1].op_type) ||
                            type_is_optimized_eltwise(cur_post_ops[cur_post_op_idx + 1].op_type)) {
                            optimization_is_completed = true;
                        }
                    }

                    cur_ops_pair_is_optimized = true;
                }
            } else if (bin_and_eltw) {
                dnnl::algorithm alg;
                dnnl::memory::desc desc;
                float alpha, beta;

                cldnn::program_node& cur_node = get_dependency(cur_post_ops[cur_post_op_idx].mem_dep);

                p_ops.get_params_binary(cur_post_op_idx, alg, desc);
                p_ops.get_params_eltwise(prev_post_op_idx, alg, alpha, beta);

                // Eltwise operations can use runtime non-constant data buffers, so check that memory buffers consist of constant data only
                auto bin_ops_can_be_optimized =
                    cur_node.is_type<data>() && cur_node.is_constant() && cur_node.get_users().size() == 1 && desc.get_data_type() == dnnl_f32;

                auto bin_add_and_eltw = alpha == 1.0F && type_is_binary_add(cur_type) && bin_ops_can_be_optimized;
                auto bin_mul_and_eltw = beta == 0.F && type_is_binary_mul(cur_type) && bin_ops_can_be_optimized;

                if (bin_add_and_eltw || bin_mul_and_eltw) {
                    memory::ptr cur_bin_mem_ptr = cur_node.as<data>().get_attached_memory_ptr();
                    if (cur_bin_mem_ptr == nullptr) {
                        throw std::runtime_error("OneDNN post-ops optimization error: nonexistent "
                                                 "node for bin + eltw");
                    }

                    // Update all binary coefficients
                    if (!get_program().is_loaded_from_cache()) {
                        size_t cur_bin_mem_size = cur_node.get_output_layout().count();
                        update_buf_inplace(cur_bin_mem_ptr, cur_bin_mem_size, [&](float* buf, size_t n) {
                            if (bin_add_and_eltw) {
                                for (size_t data_idx = 0; data_idx < n; data_idx++) {
                                    buf[data_idx] += beta;
                                }
                            } else {
                                for (size_t data_idx = 0; data_idx < n; data_idx++) {
                                    buf[data_idx] *= alpha;
                                }
                            }
                        });
                    }

                    // Marked previous eltwise operation as 'optimized' (it will be ignored on the next iteration of cycle)
                    cur_post_ops[prev_post_op_idx].op_type = onednn_post_op_type::optimized;

                    cur_ops_pair_is_optimized = true;
                }
            } else if (eltw_and_bin) {
                dnnl::algorithm alg;
                dnnl::memory::desc desc;
                float alpha, beta;

                cldnn::program_node& prev_node = get_dependency(cur_post_ops[prev_post_op_idx].mem_dep);

                p_ops.get_params_eltwise(cur_post_op_idx, alg, alpha, beta);
                p_ops.get_params_binary(prev_post_op_idx, alg, desc);

                // Eltwise operations can use runtime non-constant data buffers, so check that memory buffers consist of constant data only
                auto bin_ops_can_be_optimized =
                    prev_node.is_type<data>() && prev_node.is_constant() && prev_node.get_users().size() == 1 && desc.get_data_type() == dnnl_f32;

                auto eltw_and_bin_add = alpha == 1.0F && type_is_binary_add(prev_type) && bin_ops_can_be_optimized;
                auto eltw_and_bin_mul = beta == 0.F && type_is_binary_mul(prev_type) && bin_ops_can_be_optimized;

                if (eltw_and_bin_add || eltw_and_bin_mul) {
                    memory::ptr prev_bin_mem_ptr = prev_node.as<data>().get_attached_memory_ptr();
                    if (prev_bin_mem_ptr == nullptr) {
                        throw std::runtime_error("OneDNN post-ops optimization error: nonexistent "
                                                 "node for eltw + bin");
                    }

                    // Update all binary coefficients
                    if (!get_program().is_loaded_from_cache()) {
                        size_t prev_bin_mem_size = prev_node.get_output_layout().count();
                        update_buf_inplace(prev_bin_mem_ptr, prev_bin_mem_size, [&](float* buf, size_t n) {
                            if (eltw_and_bin_add) {
                                for (size_t data_idx = 0; data_idx < n; data_idx++) {
                                    buf[data_idx] += beta;
                                }
                            } else {
                                for (size_t data_idx = 0; data_idx < n; data_idx++) {
                                    buf[data_idx] *= alpha;
                                }
                            }
                        });
                    }

                    // Marked current eltwise operation as 'optimized' (it will be ignored on the next iteration of cycle)
                    cur_post_ops[cur_post_op_idx].op_type = onednn_post_op_type::optimized;

                    cur_ops_pair_is_optimized = true;
                }
            } else if (eltw_and_scale) {
                dnnl::algorithm alg;
                float alpha, beta;

                cldnn::program_node& prev_node = get_dependency(cur_post_ops[prev_post_op_idx].mem_dep);

                p_ops.get_params_eltwise(cur_post_op_idx, alg, alpha, beta);

                // Eltwise can be inserted into the output_scale if cur_beta is equal to 0.f
                if (beta == 0.F && prev_node.get_output_layout().data_type == data_types::f32) {
                    memory::ptr prev_scale_mem_ptr = prev_node.as<data>().get_attached_memory_ptr();
                    if (prev_scale_mem_ptr == nullptr) {
                        throw std::runtime_error("OneDNN post-ops optimization error: nonexistent "
                                                 "node for eltw + scale");
                    }

                    // Update all scale coefficients
                    if (!get_program().is_loaded_from_cache()) {
                        size_t prev_scale_mem_size = prev_node.get_output_layout().count();
                        update_buf_inplace(prev_scale_mem_ptr, prev_scale_mem_size, [&](float* buf, size_t n) {
                            for (size_t data_idx = 0; data_idx < n; data_idx++) {
                                buf[data_idx] *= alpha;
                            }
                        });
                    }

                    // Marked current eltwise operation as 'optimized' (it will be ignored on the next iteration of cycle)
                    cur_post_ops[cur_post_op_idx].op_type = onednn_post_op_type::optimized;

                    cur_ops_pair_is_optimized = true;
                }
            }
        }

        // If no optimizations have been applied then copy post-op info into the new optimized_p_ops structure
        if (!cur_ops_pair_is_optimized) {
            add_post_op(prev_type, p_ops, optimized_p_ops, prev_post_op_idx);
        }

        if (cur_post_op_idx == post_ops_size - 1 && !cur_ops_pair_is_optimized) {
            add_post_op(cur_type, p_ops, optimized_p_ops, cur_post_op_idx);
            optimization_done = true;
        } else if (cur_post_ops[cur_post_op_idx].op_type != onednn_post_op_type::optimized && cur_post_op_idx < post_ops_size - 1) {
            cur_post_op_idx++;
            prev_post_op_idx++;
        }
    }

    // if optimization_is_completed is true, try to optimize again.
    optimization_is_completed = !optimization_is_completed;
    if (optimization_is_completed) {
        remove_optimized_prefix(cur_post_ops);
    }

    GPU_DEBUG_TRACE << ">>>>>>>>>>>>>-----------------------------------" << std::endl;
    for (size_t i = 0; i < cur_post_ops.size(); i++) {
        GPU_DEBUG_TRACE << "    " << i << ": " << cur_post_ops[i].op_type << std::endl;
    }
    GPU_DEBUG_TRACE << "------------------------------------------------" << std::endl;

    return optimized_p_ops;
}

program_node::onednn_binary_post_op program_node::make_onednn_binary_post_op(layout in, const layout& out) const {
    onednn_binary_post_op res;
    if (is_type<gemm>()) {
        size_t rank = cldnn::format::dimension(in.format);
        auto in_pshape = in.get_partial_shape();
        auto out_pshape = out.get_partial_shape();
        size_t ones_to_add = std::max(out_pshape.size(), static_cast<size_t>(rank)) - in_pshape.size();
        if (ones_to_add > 0) {
            layout new_layout = in;
            ov::PartialShape new_input_pshape;
            std::vector<ov::Dimension> dims(in_pshape.begin(), in_pshape.begin() + in_pshape.size());
            new_input_pshape = ov::PartialShape(dims);
            new_input_pshape.insert(new_input_pshape.begin(), ones_to_add, 1ul);
            new_layout.set_partial_shape(new_input_pshape);
            in = new_layout;
        }
        res.dims = onednn::convert_tensor(in.get_tensor(), rank, false);
        res.dt = onednn::convert_data_type(in.data_type);
        res.tag = onednn::convert_gemm_data_format(res.dims, in.format);
        res.md = dnnl::memory::desc(res.dims, res.dt, res.tag);
    } else if (is_type<fully_connected>()) {
        auto input_size = this->as<fully_connected>().get_primitive()->input_size;
        for (size_t i = 0; i < input_size; i++) {
            res.dims.push_back(in.get_dim(i));
        }
        res.dt = onednn::convert_data_type(in.data_type);
        res.tag = onednn::convert_gemm_data_format(res.dims, in.format);
        res.md = dnnl::memory::desc(res.dims, res.dt, res.tag);
    } else {
        // Binary post-op descriptors must have the same rank as the dst descriptor (see get_conv_memory_descs()).
        bool keep_rank = is_type<reduce>() || cldnn::format::is_blocked(out.format);
        if (is_type<convolution>()) {
            keep_rank |= cldnn::format::is_blocked(get_input_layout(0).format) || cldnn::format::is_grouped(get_input_layout(1).format) ||
                         this->as<convolution>().get_primitive()->grouped_weights_shape;
        } else if (is_type<deconvolution>()) {
            keep_rank |= cldnn::format::is_blocked(get_input_layout(0).format) || cldnn::format::is_grouped(get_input_layout(1).format);
        }
        res.md = keep_rank ? onednn::layout_to_memory_desc_blocked(in, dnnl::memory::format_tag::undef)
                           : onednn::layout_to_memory_desc(in, dnnl::memory::format_tag::undef);
        res.tag = onednn::convert_data_format(in.format);
        res.dims = res.md.get_dims();
        res.dt = res.md.get_data_type();
    }
    return res;
}

namespace {
// Copies the post-op at slot `i` of `src` to the end of `dst`, kind by kind (shared by the sum -> binary_add and the
// binary_mul_inplace -> binary_mul downgrades; same as try_optimize_post_ops: only convolution takes the data type in append_sum).
void append_post_op_copy(const dnnl::post_ops& src, int i, dnnl::post_ops& dst, bool is_conv, const primitive_id& id) {
    switch (src.kind(i)) {
    case dnnl::primitive::kind::sum: {
        float scale;
        dnnl::memory::data_type data_type;
        src.get_params_sum(i, scale, data_type);
        if (is_conv) {
            dst.append_sum(scale, 0 /*zero_point*/, data_type);
        } else {
            dst.append_sum(scale);
        }
        break;
    }
    case dnnl::primitive::kind::eltwise: {
        dnnl::algorithm alg;
        float alpha, beta;
        src.get_params_eltwise(i, alg, alpha, beta);
        dst.append_eltwise(alg, alpha, beta);
        break;
    }
    case dnnl::primitive::kind::binary: {
        dnnl::algorithm alg;
        dnnl::memory::desc desc;
        src.get_params_binary(i, alg, desc);
        dst.append_binary(alg, desc);
        break;
    }
    case dnnl::primitive::kind::prelu: {
        int mask;
        src.get_params_prelu(i, mask);
        dst.append_prelu(mask);
        break;
    }
    case dnnl::primitive::kind::convolution: {
        dnnl::memory::data_type weights_dt, bias_dt, dst_dt;
        dnnl::memory::dim kernel, stride, padding_l;
        src.get_params_dw(i, weights_dt, bias_dt, dst_dt, kernel, stride, padding_l);
        dst.append_dw(weights_dt, bias_dt, dst_dt, kernel, stride, padding_l);
        break;
    }
    default:
        OPENVINO_THROW("[GPU] F5: cannot copy post-op kind ", static_cast<int>(src.kind(i)), " at slot ", i, " of ", id);
    }
}
}  // namespace

bool program_node::relabel_frozen_sum_as_binary_add(size_t mem_dep) {
    for (auto& e : fused_prims_onednn) {
        if ((e.op_type == onednn_post_op_type::sum || e.op_type == onednn_post_op_type::optimized_sum) && e.mem_dep == mem_dep) {
            e.op_type = onednn_post_op_type::binary_add;
            e.flatten = false;
            return true;
        }
    }
    return false;
}

bool program_node::downgrade_onednn_sum_to_binary_add(size_t mem_dep) {
    const auto is_sum_entry = [](const fused_primitive_desc_onednn& e) {
        return e.op_type == onednn_post_op_type::sum || e.op_type == onednn_post_op_type::optimized_sum;
    };
    size_t entry_idx = fused_prims_onednn.size();
    size_t slot = 0;
    for (size_t i = 0; i < fused_prims_onednn.size(); i++) {
        if (is_sum_entry(fused_prims_onednn[i]) && fused_prims_onednn[i].mem_dep == mem_dep) {
            entry_idx = i;
            break;
        }
        if (fused_prims_onednn[i].op_type != onednn_post_op_type::optimized) {
            slot++;  // a compiled post-op slot; `optimized` entries occupy none
        }
    }
    if (entry_idx == fused_prims_onednn.size()) {
        return false;
    }
    OPENVINO_ASSERT(onednn_attrs != nullptr, "[GPU] F5: node ", id(), " has a frozen oneDNN sum but no oneDNN attributes");
    const dnnl::post_ops old_ops = onednn_attrs->get_post_ops();
    OPENVINO_ASSERT(slot < static_cast<size_t>(old_ops.len()) && old_ops.kind(static_cast<int>(slot)) == dnnl::primitive::kind::sum,
                    "[GPU] F5: the compiled post-op chain of ", id(), " does not hold a sum at slot ", slot, " (chain length ", old_ops.len(), ")");

    const auto bin = make_onednn_binary_post_op(get_input_layout(mem_dep), get_output_layout());

    dnnl::post_ops new_ops;
    for (int i = 0; i < old_ops.len(); i++) {
        if (static_cast<size_t>(i) == slot) {
            new_ops.append_binary(dnnl::algorithm::binary_add, bin.md);
            continue;
        }
        append_post_op_copy(old_ops, i, new_ops, is_type<convolution>(), id());
    }

    // A new attribute object, not an in-place edit: the impl of this node (and, for fully_connected, the attrs the impl was created
    // from) shares the old object. Everything else the impl needs (zero points, fpmath, accumulation mode) is re-applied by the impl
    // creation that follows.
    auto new_attrs = std::make_shared<dnnl::primitive_attr>();
    new_attrs->set_scratchpad_mode(dnnl::scratchpad_mode::user);
    new_attrs->set_post_ops(new_ops);

    auto& entry = fused_prims_onednn[entry_idx];
    entry.op_type = onednn_post_op_type::binary_add;
    entry.tag = bin.tag;
    entry.dims = bin.dims;
    entry.dt = bin.dt;
    entry.flatten = false;  // mem_offset / mem_dep stay: the sum already owned a fused-memory slot
    onednn_attrs = new_attrs;
    return true;
}

// 1a-2: the veto of a frozen binary_mul_inplace is the frozen list itself (no new field, nothing to serialize): the entry is relabelled
// binary_mul and the compiled chain gets a plain binary_mul at the same slot. mul_inplace and mul share the md (set_binary_op in
// create_onednn_primitive_attributes uses the same make_onednn_binary_post_op), so the entry keeps tag / dims / dt / flatten / mem_offset /
// mem_dep; only the algorithm (and op_type) differ.
bool program_node::relabel_frozen_mul_inplace_as_binary_mul(size_t mem_dep) {
    for (auto& e : fused_prims_onednn) {
        if (e.op_type == onednn_post_op_type::binary_mul_inplace && e.mem_dep == mem_dep) {
            e.op_type = onednn_post_op_type::binary_mul;
            return true;
        }
    }
    return false;
}

bool program_node::downgrade_onednn_mul_inplace_to_binary_mul(size_t mem_dep) {
    size_t entry_idx = fused_prims_onednn.size();
    size_t slot = 0;
    for (size_t i = 0; i < fused_prims_onednn.size(); i++) {
        if (fused_prims_onednn[i].op_type == onednn_post_op_type::binary_mul_inplace && fused_prims_onednn[i].mem_dep == mem_dep) {
            entry_idx = i;
            break;
        }
        if (fused_prims_onednn[i].op_type != onednn_post_op_type::optimized) {
            slot++;  // a compiled post-op slot; `optimized` entries occupy none
        }
    }
    if (entry_idx == fused_prims_onednn.size()) {
        return false;
    }
    OPENVINO_ASSERT(onednn_attrs != nullptr, "[GPU] 1a: node ", id(), " has a frozen oneDNN binary_mul_inplace but no oneDNN attributes");
    const dnnl::post_ops old_ops = onednn_attrs->get_post_ops();
    OPENVINO_ASSERT(slot < static_cast<size_t>(old_ops.len()) && old_ops.kind(static_cast<int>(slot)) == dnnl::primitive::kind::binary,
                    "[GPU] 1a: the compiled post-op chain of ", id(), " does not hold a binary at slot ", slot, " (chain length ", old_ops.len(), ")");
    dnnl::algorithm old_alg;
    dnnl::memory::desc desc;
    old_ops.get_params_binary(static_cast<int>(slot), old_alg, desc);
    OPENVINO_ASSERT(old_alg == dnnl::algorithm::binary_mul_inplace, "[GPU] 1a: the compiled binary at slot ", slot, " of ", id(), " is not a binary_mul_inplace");

    dnnl::post_ops new_ops;
    for (int i = 0; i < old_ops.len(); i++) {
        if (static_cast<size_t>(i) == slot) {
            new_ops.append_binary(dnnl::algorithm::binary_mul, desc);
            continue;
        }
        append_post_op_copy(old_ops, i, new_ops, is_type<convolution>(), id());
    }

    // A new attribute object, not an in-place edit: the impl of this node shares the old one (see the sum downgrade).
    auto new_attrs = std::make_shared<dnnl::primitive_attr>();
    new_attrs->set_scratchpad_mode(dnnl::scratchpad_mode::user);
    new_attrs->set_post_ops(new_ops);

    fused_prims_onednn[entry_idx].op_type = onednn_post_op_type::binary_mul;
    onednn_attrs = new_attrs;
    return true;
}

void program_node::create_onednn_primitive_attributes(const std::vector<fused_primitive_desc>& cldnn_post_ops,
                                                      std::shared_ptr<dnnl::primitive_attr>& attrs,
                                                      std::vector<fused_primitive_desc_onednn>& fused_ops,
                                                      kernel_impl_params* impl_params = nullptr) const {
    dnnl::post_ops post_ops;
    size_t memory_offset = 0;

    // Added this for debug purposes only
    size_t empty_mem = 0xff;

    // Change scratchpad mode to user
    if (attrs->get_scratchpad_mode() == dnnl::scratchpad_mode::library) {
        attrs->set_scratchpad_mode(dnnl::scratchpad_mode::user);
    }

    const auto& get_input_layout = [&](int32_t idx) -> cldnn::layout {
        if (impl_params != nullptr) {
            return impl_params->get_input_layout(idx);
        }
        return get_dependency(idx).get_output_layout();
    };

    const auto& get_output_layout = [&]() -> cldnn::layout {
        if (impl_params != nullptr) {
            return impl_params->get_output_layout();
        }
        return this->get_output_layout();
    };

    // Add information about post-operation into the list, update indices
    auto update_onednn_post_op_list = [&](onednn_post_op_type type,
                                          size_t m_dep,
                                          dnnl::memory::format_tag tag = dnnl::memory::format_tag::undef,
                                          bool flatten = false,
                                          dnnl::memory::dims dims = {},
                                          dnnl::memory::data_type dt = dnnl::memory::data_type::undef) {
        fused_primitive_desc_onednn cur_op_desc = {type, memory_offset, m_dep, tag, flatten, dims, dt};
        fused_ops.push_back(cur_op_desc);

        auto has_memory_buffers = type == onednn_post_op_type::binary_add || type == onednn_post_op_type::binary_sub ||
                                  type == onednn_post_op_type::binary_mul || type == onednn_post_op_type::binary_mul_inplace ||
                                  type == onednn_post_op_type::binary_max ||
                                  type == onednn_post_op_type::binary_min || type == onednn_post_op_type::binary_relu ||
                                  type == onednn_post_op_type::binary_div || type == onednn_post_op_type::scale || type == onednn_post_op_type::sum;

        if (has_memory_buffers) {
            memory_offset++;
        }
    };

    auto resize_layout_for_fc = [](const program_node* node, layout& in_layout) {
        if (node->is_type<fully_connected>()) {
            auto input_size = node->as<fully_connected>().get_primitive()->input_size;
            auto new_pshape = in_layout.get_partial_shape();
            new_pshape.resize(input_size);
            in_layout.set_partial_shape(new_pshape);
        }
    };

    // Binary post-op descriptors must have the same rank as the dst descriptor (see get_conv_memory_descs()).
    // Lazy: this function also runs from calc_output_layouts(), before the output layout of the node is valid.
    auto keep_dst_rank = [&]() {
        bool keep_rank = is_type<reduce>() || cldnn::format::is_blocked(get_output_layout().format);
        if (is_type<convolution>()) {
            keep_rank |= cldnn::format::is_blocked(get_input_layout(0).format) || cldnn::format::is_grouped(get_input_layout(1).format) ||
                         this->as<convolution>().get_primitive()->grouped_weights_shape;
        } else if (is_type<deconvolution>()) {
            keep_rank |= cldnn::format::is_blocked(get_input_layout(0).format) || cldnn::format::is_grouped(get_input_layout(1).format);
        }
        return keep_rank;
    };

    // F5 runtime gate: a static node that re-creates its attributes at runtime (a shape_of subgraph node goes through update_impl)
    // may only keep the in-place post-ops that the freeze recorded (and the F5 re-freeze did not downgrade). Without it a first sum
    // downgraded to binary_add would leave num_inplace_post_ops == 0 and a later sum/mul could be promoted to in-place, which the
    // dst binding of the network (decided from the frozen list) never set up. Dynamic nodes rebuild from the live predicate by design.
    const bool gate_inplace_to_frozen = impl_params != nullptr && !is_dynamic();
    const bool gate_inplace_to_spec = get_program().has_resolved_inplace_conflicts() || get_program().is_loaded_from_cache();
    auto inplace_post_op_allowed = [&](int32_t dep_idx, eltwise_mode mode) {
        const auto& spec0 = get_port_binding(0);
        if (spec0.anchor == provider_anchor::downstream_holder && spec0.relation == alias_relation::slice_write) {
            return false;  // G-R1: Concat/mutable_data slot must never compile an in-place post-op
        }
        if (gate_inplace_to_spec) {
            const alias_relation want_rel = (mode == eltwise_mode::sum) ? alias_relation::overwrite_mandatory : alias_relation::overwrite_optional;
            return !spec0.is_own_storage() && spec0.relation == want_rel && spec0.anchor == provider_anchor::input_dep && spec0.edge_idx == dep_idx;
        }
        return !gate_inplace_to_frozen || onednn_eltwise_fusing_helpers::is_frozen_inplace_post_op(*this, dep_idx, mode);
    };

    int32_t num_inplace_post_ops = 0;
    for (size_t idx = 0; idx < cldnn_post_ops.size(); idx++) {
        const auto& desc = cldnn_post_ops[idx];
        if (desc.is_type<activation>()) {
            auto fused_desc = desc.typed_desc<activation>();
            if (fused_desc->activation_function == cldnn::activation_func::relu_negative_slope && fused_desc->additional_params_input.is_valid()) {
                auto dep_idx = desc.outer_dep_start_idx;
                auto prelu_mask = onednn::get_prelu_mask_from_layouts(get_output_layout, get_input_layout, dep_idx);
                if (is_type<fully_connected>() && this->as<fully_connected>().get_primitive()->input_size > 2 && prelu_mask == 2) {
                    prelu_mask = 4;  // 3d fc has per_oc mask is 4
                }
                post_ops.append_prelu(prelu_mask);
                update_onednn_post_op_list(onednn_post_op_type::binary_relu, dep_idx);
            } else if (fused_desc->activation_function == cldnn::activation_func::hard_sigmoid) {
                post_ops.append_eltwise(dnnl::algorithm::eltwise_hardsigmoid, fused_desc->additional_params.a, fused_desc->additional_params.b);
                update_onednn_post_op_list(onednn_post_op_type::eltwise_hardsigmoid, empty_mem);
            } else if (fused_desc->activation_function == cldnn::activation_func::hsigmoid) {
                // hard_sigmoid(x,a,b) = clamp(ax+b, 0, 1)
                // hsigmoid(x) = clamp(val+3, 0, 6) / 6 = clamp(val/6+0.5, 0, 1) = hard_sigmoid(val, 1/6, 1/2)
                post_ops.append_eltwise(dnnl::algorithm::eltwise_hardsigmoid, 1.F / 6, 1.F / 2);
                update_onednn_post_op_list(onednn_post_op_type::eltwise_hardsigmoid, empty_mem);
            } else if (fused_desc->activation_function == cldnn::activation_func::negative) {
                post_ops.append_eltwise(dnnl::algorithm::eltwise_linear, -1, 0);
                update_onednn_post_op_list(onednn_post_op_type::eltwise_linear, empty_mem);
            } else {
                dnnl::algorithm alg = onednn::convert_activation_func(fused_desc->activation_function);
                if (alg == dnnl::algorithm::undef) {
                    OPENVINO_THROW("Activations that are undef algorithms must "
                                   "be converted to other activations before "
                                   "pushing to post-op.");
                }
                // Usage of alpha and beta between cldnn::pow and dnnl::eltwise::pow is different : d = pow(src, a) / d = a * pow(src, b)
                if (alg == dnnl::algorithm::eltwise_pow) {
                    post_ops.append_eltwise(alg, 1.0F, fused_desc->additional_params.a);
                } else if (alg == dnnl::algorithm::eltwise_hardswish) {  // mapping val * min(max(0,
                                                                         // val + 3), 6) / 6 to val *
                                                                         // max(min(1, alpha * val +
                                                                         // beta), 0)
                    post_ops.append_eltwise(alg, 1 / 6.F, 0.5F);
                } else {
                    post_ops.append_eltwise(alg, fused_desc->additional_params.a, fused_desc->additional_params.b);
                }

                update_onednn_post_op_list(onednn_post_op_type::eltwise_act, empty_mem);
            }
        } else if (desc.is_type<eltwise>()) {
            auto dep_idx = desc.outer_dep_start_idx;
            auto in = get_input_layout(dep_idx);

            auto set_binary_op = [&](dnnl::algorithm alg, onednn_post_op_type op_type) {
                auto bin = make_onednn_binary_post_op(in, get_output_layout());
                post_ops.append_binary(alg, bin.md);
                update_onednn_post_op_list(op_type, dep_idx, bin.tag, bin.flatten, bin.dims, bin.dt);
            };

            if (desc.typed_desc<eltwise>()->mode == eltwise_mode::sum) {
                auto fusing_type = onednn_eltwise_fusing_helpers::get_add_fusing_type(*this, cldnn_post_ops[idx]);
                if (fusing_type == add_fusing_type::sum && num_inplace_post_ops == 0 && inplace_post_op_allowed(dep_idx, eltwise_mode::sum)) {
                    if (is_type<convolution>()) {
                        post_ops.append_sum(1.0F, 0 /*zero-point*/, onednn::convert_data_type(in.data_type));
                    } else {
                        post_ops.append_sum(1.0F);
                    }
                    update_onednn_post_op_list(onednn_post_op_type::sum, dep_idx);
                    num_inplace_post_ops++;
                } else {
                    set_binary_op(dnnl::algorithm::binary_add, onednn_post_op_type::binary_add);
                }
            } else if (desc.typed_desc<eltwise>()->mode == eltwise_mode::sub) {
                set_binary_op(dnnl::algorithm::binary_sub, onednn_post_op_type::binary_sub);
            } else if (desc.typed_desc<eltwise>()->mode == eltwise_mode::prod) {
                if (onednn_eltwise_fusing_helpers::can_use_mul_inplace(*this, desc) && num_inplace_post_ops == 0 &&
                    inplace_post_op_allowed(dep_idx, eltwise_mode::prod)) {
                    set_binary_op(dnnl::algorithm::binary_mul_inplace, onednn_post_op_type::binary_mul_inplace);
                    num_inplace_post_ops++;
                } else {
                    set_binary_op(dnnl::algorithm::binary_mul, onednn_post_op_type::binary_mul);
                }
            } else if (desc.typed_desc<eltwise>()->mode == eltwise_mode::div) {
                set_binary_op(dnnl::algorithm::binary_div, onednn_post_op_type::binary_div);
            } else {
                std::stringstream error_msg;
                error_msg << "Unsupported eltwise mode: " << static_cast<int>(desc.typed_desc<eltwise>()->mode) << ". ";
                error_msg << desc.desc->id << " is fused node of " + id() + ".";
                OPENVINO_ASSERT(false, error_msg.str());
            }
        } else if (desc.is_type<quantize>()) {
            auto dep_idx = desc.outer_dep_start_idx;

            // ********************************* Common case with output range usage ********************************* //
            const auto& q_param = desc.get_typed_fuse_params<QuantizeFuseParams>();
            if (q_param->_per_tensor_output_range && q_param->_out_lo < q_param->_out_hi) {
                bool is_fc_or_gemm = this->is_type<gemm>() || this->is_type<fully_connected>();
                bool keep_rank = keep_dst_rank();
                // 1. pre-scale & pre-shift
                {
                    if (q_param->_per_tensor_input_scale && q_param->_per_tensor_input_shift) {
                        post_ops.append_eltwise(dnnl::algorithm::eltwise_linear, q_param->_in_scale, q_param->_in_shift);
                        update_onednn_post_op_list(onednn_post_op_type::eltwise_linear, empty_mem);
                    } else {
                        if (q_param->_per_tensor_input_scale) {
                            post_ops.append_eltwise(dnnl::algorithm::eltwise_linear, q_param->_in_scale, 0.0F);
                            update_onednn_post_op_list(onednn_post_op_type::eltwise_linear, empty_mem);
                        } else {
                            auto in_scale = get_input_layout(dep_idx++);
                            resize_layout_for_fc(this, in_scale);

                            dnnl::memory::desc in_scale_desc = onednn::layout_to_memory_desc(in_scale, is_fc_or_gemm, keep_rank);
                            post_ops.append_binary(dnnl::algorithm::binary_mul, in_scale_desc);
                            update_onednn_post_op_list(onednn_post_op_type::binary_mul,
                                                       dep_idx - 1,
                                                       keep_rank ? onednn::convert_data_format(in_scale.format) : onednn::get_default_data_format(in_scale),
                                                       false,
                                                       in_scale_desc.get_dims(),
                                                       in_scale_desc.get_data_type());
                        }

                        if (q_param->_need_pre_shift) {
                            if (q_param->_per_tensor_input_shift) {
                                post_ops.append_eltwise(dnnl::algorithm::eltwise_linear, 1.0F, q_param->_in_shift);
                                update_onednn_post_op_list(onednn_post_op_type::eltwise_linear, empty_mem);
                            } else {
                                auto in_shift = get_input_layout(dep_idx++);
                                resize_layout_for_fc(this, in_shift);

                                dnnl::memory::desc in_shift_desc = onednn::layout_to_memory_desc(in_shift, is_fc_or_gemm, keep_rank);
                                post_ops.append_binary(dnnl::algorithm::binary_add, in_shift_desc);
                                update_onednn_post_op_list(onednn_post_op_type::binary_add,
                                                           dep_idx - 1,
                                                           keep_rank ? onednn::convert_data_format(in_shift.format) : onednn::get_default_data_format(in_shift),
                                                           false,
                                                           in_shift_desc.get_dims(),
                                                           in_shift_desc.get_data_type());
                            }
                        }
                    }
                }

                // 2. round
                auto out_dt = desc.get_output_layout().data_type;
                {
                    bool output_type_is_int8 = out_dt == data_types::u8 || out_dt == data_types::i8;
                    if (!output_type_is_int8) {
                        post_ops.append_eltwise(dnnl::algorithm::eltwise_round, 0.0F, 0.0F);
                        update_onednn_post_op_list(onednn_post_op_type::eltwise_round, empty_mem);
                    }
                }

                // 3. post-scale & post-shift
                {
                    if (q_param->_need_post_scale && q_param->_need_post_shift && q_param->_per_tensor_output_scale && q_param->_per_tensor_output_shift) {
                        post_ops.append_eltwise(dnnl::algorithm::eltwise_linear, q_param->_out_scale, q_param->_out_shift);
                        update_onednn_post_op_list(onednn_post_op_type::eltwise_linear, empty_mem);
                    } else {
                        if (q_param->_need_post_scale) {
                            if (q_param->_per_tensor_output_scale) {
                                post_ops.append_eltwise(dnnl::algorithm::eltwise_linear, q_param->_out_scale, 0.0F);
                                update_onednn_post_op_list(onednn_post_op_type::eltwise_linear, empty_mem);
                            } else {
                                auto out_scale = get_input_layout(dep_idx++);
                                resize_layout_for_fc(this, out_scale);

                                dnnl::memory::desc out_scale_desc = onednn::layout_to_memory_desc(out_scale, is_fc_or_gemm, keep_rank);
                                post_ops.append_binary(dnnl::algorithm::binary_mul, out_scale_desc);
                                update_onednn_post_op_list(
                                    onednn_post_op_type::binary_mul,
                                    dep_idx - 1,
                                    keep_rank ? onednn::convert_data_format(out_scale.format) : onednn::get_default_data_format(out_scale),
                                    false,
                                    out_scale_desc.get_dims(),
                                    out_scale_desc.get_data_type());
                            }
                        }

                        if (q_param->_need_post_shift) {
                            if (q_param->_per_tensor_output_shift) {
                                post_ops.append_eltwise(dnnl::algorithm::eltwise_linear, 1.0F, q_param->_out_shift);
                                update_onednn_post_op_list(onednn_post_op_type::eltwise_linear, empty_mem);
                            } else {
                                auto out_shift = get_input_layout(dep_idx++);
                                resize_layout_for_fc(this, out_shift);
                                dnnl::memory::desc out_shift_desc = onednn::layout_to_memory_desc(out_shift, onednn::get_default_data_format(out_shift));
                                post_ops.append_binary(dnnl::algorithm::binary_add, out_shift_desc);
                                update_onednn_post_op_list(onednn_post_op_type::binary_add,
                                                           dep_idx - 1,
                                                           onednn::get_default_data_format(out_shift),
                                                           false,
                                                           out_shift_desc.get_dims(),
                                                           out_shift_desc.get_data_type());
                            }
                        }
                    }
                }

                // 4. clamp
                {
                    if (q_param->_need_clamp || idx < cldnn_post_ops.size() - 1) {
                        float out_lo = q_param->_need_min_clamp ? q_param->_out_lo : data_type_traits::min<float>(out_dt);
                        float out_hi = q_param->_need_max_clamp ? q_param->_out_hi : data_type_traits::max<float>(out_dt);
                        post_ops.append_eltwise(dnnl::algorithm::eltwise_clip, out_lo, out_hi);
                        update_onednn_post_op_list(onednn_post_op_type::eltwise_clip, empty_mem);
                    }
                }
                // ********************************* Rare case with input range usage ********************************* //
            } else {
                // 1. clamp
                {
                    if (q_param->_need_clamp) {
                        auto in_lo = get_input_layout(dep_idx++);
                        auto in_hi = get_input_layout(dep_idx++);
                        resize_layout_for_fc(this, in_lo);
                        resize_layout_for_fc(this, in_hi);
                        dnnl::algorithm clamp_max = dnnl::algorithm::binary_max;
                        dnnl::algorithm clamp_min = dnnl::algorithm::binary_min;
                        dnnl::memory::desc in_lo_desc = onednn::layout_to_memory_desc(in_lo, onednn::get_default_data_format(in_lo));
                        dnnl::memory::desc in_hi_desc = onednn::layout_to_memory_desc(in_hi, onednn::get_default_data_format(in_hi));

                        post_ops.append_binary(clamp_max, in_lo_desc);
                        update_onednn_post_op_list(onednn_post_op_type::binary_max,
                                                   dep_idx - 2,
                                                   onednn::get_default_data_format(in_lo),
                                                   false,
                                                   in_lo_desc.get_dims(),
                                                   in_lo_desc.get_data_type());
                        post_ops.append_binary(clamp_min, in_hi_desc);
                        update_onednn_post_op_list(onednn_post_op_type::binary_min,
                                                   dep_idx - 1,
                                                   onednn::get_default_data_format(in_hi),
                                                   false,
                                                   in_hi_desc.get_dims(),
                                                   in_hi_desc.get_data_type());
                    }
                }

                // 2. pre-scale & pre-shift
                {
                    if (q_param->_per_tensor_input_scale && q_param->_per_tensor_input_shift) {
                        post_ops.append_eltwise(dnnl::algorithm::eltwise_linear, q_param->_in_scale, q_param->_in_shift);
                        update_onednn_post_op_list(onednn_post_op_type::eltwise_linear, empty_mem);
                    } else {
                        if (q_param->_per_tensor_input_scale) {
                            post_ops.append_eltwise(dnnl::algorithm::eltwise_linear, q_param->_in_scale, 0.0F);
                            update_onednn_post_op_list(onednn_post_op_type::eltwise_linear, empty_mem);
                        } else {
                            auto in_scale = get_input_layout(dep_idx++);
                            resize_layout_for_fc(this, in_scale);
                            dnnl::memory::desc in_scale_desc = onednn::layout_to_memory_desc(in_scale, onednn::get_default_data_format(in_scale));
                            post_ops.append_binary(dnnl::algorithm::binary_mul, in_scale_desc);
                            update_onednn_post_op_list(onednn_post_op_type::binary_mul,
                                                       dep_idx - 1,
                                                       onednn::get_default_data_format(in_scale),
                                                       false,
                                                       in_scale_desc.get_dims(),
                                                       in_scale_desc.get_data_type());
                        }

                        if (q_param->_need_pre_shift) {
                            if (q_param->_per_tensor_input_shift) {
                                post_ops.append_eltwise(dnnl::algorithm::eltwise_linear, 1.0F, q_param->_in_shift);
                                update_onednn_post_op_list(onednn_post_op_type::eltwise_linear, empty_mem);
                            } else {
                                auto in_shift = get_input_layout(dep_idx++);
                                resize_layout_for_fc(this, in_shift);
                                dnnl::memory::desc in_shift_desc = onednn::layout_to_memory_desc(in_shift, onednn::get_default_data_format(in_shift));
                                post_ops.append_binary(dnnl::algorithm::binary_add, in_shift_desc);
                                update_onednn_post_op_list(onednn_post_op_type::binary_add,
                                                           dep_idx - 1,
                                                           onednn::get_default_data_format(in_shift),
                                                           false,
                                                           in_shift_desc.get_dims(),
                                                           in_shift_desc.get_data_type());
                            }
                        }
                    }
                }

                // 3. round
                {
                    post_ops.append_eltwise(dnnl::algorithm::eltwise_round, 0.0F, 0.0F);
                    update_onednn_post_op_list(onednn_post_op_type::eltwise_round, empty_mem);
                }

                // 4. post-scale & post-shift
                {
                    if (q_param->_need_post_scale && q_param->_need_post_shift && q_param->_per_tensor_output_scale && q_param->_per_tensor_output_shift) {
                        post_ops.append_eltwise(dnnl::algorithm::eltwise_linear, q_param->_out_scale, q_param->_out_shift);
                        update_onednn_post_op_list(onednn_post_op_type::eltwise_linear, empty_mem);
                    } else {
                        if (q_param->_need_post_scale) {
                            if (q_param->_per_tensor_output_scale) {
                                post_ops.append_eltwise(dnnl::algorithm::eltwise_linear, q_param->_out_scale, 0.0F);
                                update_onednn_post_op_list(onednn_post_op_type::eltwise_linear, empty_mem);
                            } else {
                                auto out_scale = get_input_layout(dep_idx++);
                                resize_layout_for_fc(this, out_scale);
                                dnnl::memory::desc out_scale_desc = onednn::layout_to_memory_desc(out_scale, onednn::get_default_data_format(out_scale));
                                post_ops.append_binary(dnnl::algorithm::binary_mul, out_scale_desc);
                                update_onednn_post_op_list(onednn_post_op_type::binary_mul,
                                                           dep_idx - 1,
                                                           onednn::get_default_data_format(out_scale),
                                                           false,
                                                           out_scale_desc.get_dims(),
                                                           out_scale_desc.get_data_type());
                            }
                        }

                        if (q_param->_need_post_shift) {
                            if (q_param->_per_tensor_output_shift) {
                                post_ops.append_eltwise(dnnl::algorithm::eltwise_linear, 1.0F, q_param->_out_shift);
                                update_onednn_post_op_list(onednn_post_op_type::eltwise_linear, empty_mem);
                            } else {
                                auto out_shift = get_input_layout(dep_idx++);
                                resize_layout_for_fc(this, out_shift);
                                dnnl::memory::desc out_shift_desc = onednn::layout_to_memory_desc(out_shift, onednn::get_default_data_format(out_shift));
                                post_ops.append_binary(dnnl::algorithm::binary_add, out_shift_desc);
                                update_onednn_post_op_list(onednn_post_op_type::binary_add,
                                                           dep_idx - 1,
                                                           onednn::get_default_data_format(out_shift),
                                                           false,
                                                           out_shift_desc.get_dims(),
                                                           out_shift_desc.get_data_type());
                            }
                        }
                    }
                }
            }
        } else if (desc.is_type<dynamic_quantize>()) {
            continue;
        } else if (desc.is_type<reorder>()) {
            continue;
        } else {
            throw std::runtime_error("Unsupported fused op of " + desc.desc->type_string() + " type for oneDNN primitive");
        }
    }

    // Trying to optimize more than 1 post-ops
    if (fused_ops.size() > 1) {
        dnnl::post_ops optimized_post_ops = post_ops;
        bool optimization_is_finished = false;

        // Trying to combine multiplications and additions which are placed one after another.
        // We do it in the cycle because some optimization cases can be simplified again from time to time
        do {
            GPU_DEBUG_IF(get_config().get_disable_onednn_post_ops_opt())
            break;
            optimized_post_ops = try_optimize_post_ops(fused_ops, optimized_post_ops, attrs, optimization_is_finished);
        } while (!optimization_is_finished);

        attrs->set_post_ops(optimized_post_ops);
    } else {
        // Set post-ops without any optimizations
        attrs->set_post_ops(post_ops);
    }
}

void program_node::init_onednn_primitive_attributes() {
    auto attrs = std::make_shared<dnnl::primitive_attr>();
    // Create onednn post-ops list related to the current node
    std::vector<fused_primitive_desc_onednn> fused_ops;
    // Can't create onednn attirbute on dynamic shape
    if (!is_dynamic()) {
        const std::vector<fused_primitive_desc>& cldnn_post_ops = get_fused_primitives();
        create_onednn_primitive_attributes(cldnn_post_ops, attrs, fused_ops, nullptr);
    }

    add_onednn_fused_primitives(fused_ops);
    add_onednn_attrs(attrs);
}

#endif  // ENABLE_ONEDNN_FOR_GPU
