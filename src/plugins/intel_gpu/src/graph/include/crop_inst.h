// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once
#include "intel_gpu/primitives/crop.hpp"
#include "primitive_inst.h"

#include <array>
#include <memory>
#include <string>

namespace cldnn {

template <>
struct typed_program_node<crop> : public typed_program_node_base<crop> {
private:
    using parent = typed_program_node_base<crop>;
    bool _can_runtime_contiguous_subbuffer = false;

public:
    using parent::parent;

    typed_program_node(const std::shared_ptr<crop> prim, program& prog) : parent(prim, prog) {
        support_padding_all(true);
    }
    program_node& input() const { return get_dependency(0); }

    bool can_runtime_contiguous_subbuffer() const {
        return _can_runtime_contiguous_subbuffer;
    }
    void set_runtime_contiguous_subbuffer(bool val) {
        _can_runtime_contiguous_subbuffer = val;
    }

    std::vector<size_t> get_shape_infer_dependencies() const override {
        std::vector<size_t> vec;
        for (size_t i  = 1; i < get_dependencies().size(); i++) {
            vec.push_back(i);
        }
        return vec;
    }

    using parent::get_kernel_impl_params;
    std::unique_ptr<kernel_impl_params> get_kernel_impl_params(const std::vector<layout>& in_layouts, const std::vector<layout>& out_layouts) const override {
        auto params = parent::get_kernel_impl_params(in_layouts, out_layouts);
        params->input_offsets.reserve(1);
        params->input_offsets.push_back(get_primitive()->offsets);
        return params;
    }
};

using crop_node = typed_program_node<crop>;

template <>
class typed_primitive_inst<crop> : public typed_primitive_inst_base<crop> {
    using parent = typed_primitive_inst_base<crop>;
    using parent::parent;

public:
    template<typename ShapeType>
    static std::vector<layout> calc_output_layouts(const crop_node& /*node*/, const kernel_impl_params& impl_param);
    static layout calc_output_layout(crop_node const& node, kernel_impl_params const& impl_param);
    static std::string to_string(crop_node const& node);
    typed_primitive_inst(network& network, crop_node const& node);
    void update_output_memory() override;

    bool is_contiguous_subbuffer_active() const {
        return _is_contiguous_subbuffer_active;
    }
    void bind_contiguous_subbuffer(const memory::ptr& in_mem,
                                   const layout& out_lay,
                                   size_t byte_offset,
                                   bool prev_execution_skipped);
    void deactivate_contiguous_subbuffer();

private:
    static constexpr size_t kContiguousSubbufferCacheCapacity = 4;
    struct ContiguousSubbufferSlot {
        std::weak_ptr<MemoryTracker> tracker;
        const void* parent_ptr = nullptr;
        size_t byte_offset = 0;
        layout out_layout;
        memory::ptr sub_mem = nullptr;
        uint64_t lru_tick = 0;
        bool valid = false;
    };
    std::array<ContiguousSubbufferSlot, kContiguousSubbufferCacheCapacity> _contiguous_subbuffer_lru{};
    uint64_t _contiguous_subbuffer_lru_clock = 0;
    bool _is_contiguous_subbuffer_active = false;

    void on_execute() override;
};

using crop_inst = typed_primitive_inst<crop>;
}  // namespace cldnn
