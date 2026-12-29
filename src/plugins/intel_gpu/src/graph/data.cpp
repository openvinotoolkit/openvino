// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <memory>
#include <mutex>
#include <string>

#include "common_utils/parallel_memcpy.hpp"
#include "data_inst.h"
#include "intel_gpu/runtime/memory.hpp"
#include "json_object.h"
#include "openvino/core/weight_sharing_util.hpp"
#include "openvino/util/parallel_io.hpp"
#include "primitive_type_base.h"

namespace cldnn {
GPU_DEFINE_PRIMITIVE_TYPE_ID(data)

namespace {
memory::ptr attach_or_copy_data(network& network, memory::ptr mem) {
    auto& engine = network.get_engine();
    if (mem->is_allocated_by(engine)) {
        return mem;
    }

    memory::ptr result = engine.allocate_memory(mem->get_layout(), false);
    mem_lock<char, mem_lock_type::read> src(mem, network.get_stream());
    mem_lock<char, mem_lock_type::write> dst(result, network.get_stream());
    ov::intel_gpu::parallel_memcpy(dst.data(), src.data(), src.size());
    return result;
}
}  // namespace

// The node drops its primitive's memory once it is placed, while the caller may build another program from the topology
// that holds dprim, so the node gets its own primitive.
data_node::typed_program_node(const std::shared_ptr<data> dprim, program& prog) : parent(dprim->typed_clone(), prog), mem(dprim->mem) {
    constant = true;
    can_share_buffer(false);
    recalc_output_layout(false);
}

memory::ptr data_node::get_attached_memory_ptr() const {
    std::lock_guard<std::mutex> lock(get_program().get_constant_placement_mutex());
    if (!placed_locked()) {
        const auto source = get_primitive()->attached_constant;
        memory::ptr staging;
        place_memory_locked(staging);
        // The model data is not read again, and this copy is not part of transfer_memory_to_device, which releases
        // the pages of the constants it places
        if (source) {
            ov::weight_sharing::Extension::hint_evict(*source);
        }
    }
    return mem;
}

layout data_node::get_attached_layout() const {
    std::lock_guard<std::mutex> lock(get_program().get_constant_placement_mutex());
    OPENVINO_ASSERT(mem != nullptr, "[GPU] Constant ", id(), " has no memory");
    return mem->get_layout();
}

std::shared_ptr<ov::op::v0::Constant> data_node::get_attached_constant() const {
    std::lock_guard<std::mutex> lock(get_program().get_constant_placement_mutex());
    return get_primitive()->attached_constant;
}

bool data_node::is_memory_placed() const {
    std::lock_guard<std::mutex> lock(get_program().get_constant_placement_mutex());
    return placed_locked();
}

void data_node::place_memory(memory::ptr& staging) const {
    std::lock_guard<std::mutex> lock(get_program().get_constant_placement_mutex());
    place_memory_locked(staging);
}

bool data_node::placed_locked() const {
    return mem == nullptr || mem->is_allocated_by(get_program().get_engine());
}

void data_node::place_memory_locked(memory::ptr& staging) const {
    if (placed_locked()) {
        return;
    }
    auto& engine = get_program().get_engine();
    auto& stream = get_program().get_stream();
    const auto& mem_layout = mem->get_layout();
    const bool is_image = mem_layout.format.is_image_2d();
    const bool on_device = engine.keeps_constants_in_device_memory() && !is_image && !is_shape_infer_dep() && !need_lockable_memory();
    const auto alloc_type = on_device ? allocation_type::usm_device : engine.get_lockable_preferred_memory_allocation_type(is_image);
    auto placed = engine.allocate_memory(mem_layout, alloc_type, false);
    {
        mem_lock<char, mem_lock_type::read> src(mem, stream);
        if (on_device) {
            upload_through_staging(stream, *placed, src.data(), mem_layout.bytes_count(), staging);
        } else {
            mem_lock<char, mem_lock_type::write> dst(placed, stream);
            ov::intel_gpu::parallel_memcpy(dst.data(), src.data(), mem_layout.bytes_count());
        }
    }
    mem = std::move(placed);
    // data::save() serializes the primitive's memory while it is set
    const auto prim = typed_desc();
    prim->mem.reset();
    prim->attached_constant.reset();
}

void data_node::attach_memory(memory::ptr new_mem, bool invalidate_users_if_changed) {
    {
        std::lock_guard<std::mutex> lock(get_program().get_constant_placement_mutex());
        mem = new_mem;
    }
    recalc_output_layout(invalidate_users_if_changed);
}

std::string data_inst::to_string(const data_node& node) {
    auto node_info = node.desc_to_json();

    std::stringstream primitive_description;

    node_info->dump(primitive_description);
    return primitive_description.str();
}

data_inst::typed_primitive_inst(network& network, const data_node& node)
    : parent(network, node, attach_or_copy_data(network, node.get_attached_memory_ptr())) {}

}  // namespace cldnn
