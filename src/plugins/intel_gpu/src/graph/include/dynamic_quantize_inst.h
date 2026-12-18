// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once
#include "intel_gpu/primitives/dynamic_quantize.hpp"
#include "primitive_inst.h"

#include <optional>
#include <string>

namespace cldnn {

class DynamicQuantizeFuseParams : public NodeFuseParams {
public:
    DynamicQuantizeFuseParams(const dynamic_quantize::Attributes& attrs, size_t input_size)
        : NodeFuseParams(dynamic_quantize::type_id()),
          _attrs(attrs),
          _input_size(input_size) {}

    dynamic_quantize::Attributes _attrs;
    size_t _input_size;
};

template <>
struct typed_program_node<dynamic_quantize> : public typed_program_node_base<dynamic_quantize> {
    using parent = typed_program_node_base<dynamic_quantize>;

public:
    using parent::parent;

    program_node& input(size_t index = 0) const { return get_dependency(index); }
    std::vector<size_t> get_shape_infer_dependencies() const override { return {}; }
    std::shared_ptr<NodeFuseParams> get_fuse_params() const override {
        return std::make_shared<DynamicQuantizeFuseParams>(get_primitive()->attrs, get_primitive()->input_size);
    }
};

using dynamic_quantize_node = typed_program_node<dynamic_quantize>;

template <>
class typed_primitive_inst<dynamic_quantize> : public typed_primitive_inst_base<dynamic_quantize> {
    using parent = typed_primitive_inst_base<dynamic_quantize>;
    using parent::parent;

public:
    bool supports_prepare_skip() const override { return true; }
    // dynamic_quantize is skipped in place in pass-through cases, so can_be_optimized() may flip between prefill and decode
    bool allows_runtime_skippable_prepare_skip() const override { return true; }
    bool can_skip_prepare_op() const override;
    template<typename ShapeType>
    static std::vector<layout> calc_output_layouts(dynamic_quantize_node const& node, const kernel_impl_params& impl_params);
    static layout calc_output_layout(dynamic_quantize_node const& node, kernel_impl_params const& impl_params);

    // Internal function to be used from fakealignment
    template <typename ShapeType>
    static std::vector<layout> __calc_output_layouts(const dynamic_quantize_node& node, const layout& act_layout, const dynamic_quantize::Attributes& attrs);
    static std::string to_string(dynamic_quantize_node const& node);

    typed_primitive_inst(network& network, dynamic_quantize_node const& node);
    void update_output_memory() override;

private:
    void on_execute() override;
};

// Extra output layouts a host node must publish when a dynamic_quantize is fused into it.
std::optional<std::vector<layout>> get_fused_dynamic_quantize_output_layouts(const kernel_impl_params& impl_param,
                                                                            const layout& input_layout);

using dynamic_quantize_inst = typed_primitive_inst<dynamic_quantize>;

}  // namespace cldnn
