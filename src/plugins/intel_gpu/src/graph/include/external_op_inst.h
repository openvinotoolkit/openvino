// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once
#include <memory>
#include <string>
#include <vector>

#include "intel_gpu/primitives/external_op.hpp"
#include "openvino/runtime/extension/gpu_extension_api.hpp"
#include "primitive_inst.h"

namespace cldnn {

template <>
struct typed_program_node<external_op> : public typed_program_node_base<external_op> {
    using parent = typed_program_node_base<external_op>;

public:
    using parent::parent;

    // Runtime extension kernels index their inputs and outputs densely.
    bool requires_dense_io() const override {
        return true;
    }

    std::vector<size_t> get_shape_infer_dependencies() const override {
        const auto& idx = get_primitive()->host_read_inputs;
        return std::vector<size_t>(idx.begin(), idx.end());
    }
};
using external_op_node = typed_program_node<external_op>;

template <>
class typed_primitive_inst<external_op> : public typed_primitive_inst_base<external_op> {
    using parent = typed_primitive_inst_base<external_op>;
    using parent::parent;

public:
    template <typename ShapeType>
    static std::vector<layout> calc_output_layouts(const external_op_node& node, const kernel_impl_params& impl_params);
    static layout calc_output_layout(const external_op_node& node, const kernel_impl_params& impl_params) {
        const auto layouts = calc_output_layouts<ov::PartialShape>(node, impl_params);
        OPENVINO_ASSERT(layouts.size() == 1, "[GPU] external_op ", node.id(), ": expected exactly one output layout, got ", layouts.size());
        return layouts[0];
    }

    static std::string to_string(const external_op_node& node);

    typed_primitive_inst(network& network, const external_op_node& node);

    /// @brief True if the layout is dense, in the default format of its rank, without padding or padding offset.
    /// Runtime extension kernels index their inputs and outputs densely, so any other layout would make them read or
    /// write the wrong elements. Dynamic rank is not dense (the format of the rank is unknown).
    static bool check_dense(const layout& l);

    /// @brief Finds the kernel provider of the primitive in the extension registry of the program config.
    static std::shared_ptr<const ov::intel_gpu::ext::IGpuKernelProvider> get_provider(const kernel_impl_params& params);

    /// @brief Device capabilities exposed to providers.
    static ov::intel_gpu::ext::DeviceCaps get_device_caps(const kernel_impl_params& params);

    /// @brief View with provider id, attributes, input descriptors and device capabilities; `outputs` is left empty.
    /// Used for shape inference, where the output layouts of `params` are not valid yet.
    static ov::intel_gpu::ext::NodeView make_input_view(const kernel_impl_params& params);

    /// @brief Compile time view: make_input_view() plus the output descriptors of `params`.
    /// Dynamic dimensions are reported as -1.
    static ov::intel_gpu::ext::NodeView make_node_view(const kernel_impl_params& params);
};

using external_op_inst = typed_primitive_inst<external_op>;
}  // namespace cldnn
