// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/primitives/external_op.hpp"

#include <algorithm>
#include <set>
#include <unordered_set>

#include "intel_gpu/plugin/common_utils.hpp"
#include "intel_gpu/plugin/program_builder.hpp"
#include "intel_gpu/runtime/extension_registry.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/util/read_value_base.hpp"
#include "openvino/runtime/extension/gpu_extension_api.hpp"
#include "openvino/runtime/extension/op_attributes.hpp"
#include "transformations/rt_info/fused_names_attribute.hpp"

namespace cldnn {
extern bool check_cm_jit_support(cldnn::engine& e, const cldnn::ExecutionConfig& config);
}  // namespace cldnn

namespace ov::intel_gpu {

namespace {

ext::TensorDesc to_tensor_desc(const ov::element::Type& type, const ov::PartialShape& shape) {
    OPENVINO_ASSERT(shape.rank().is_static(), "[GPU] Runtime extension operations do not support dynamic rank");
    std::vector<int64_t> dims;
    dims.reserve(shape.size());
    for (const auto& d : shape) {
        dims.push_back(d.is_static() ? d.get_length() : -1);
    }
    return ext::TensorDesc{type, std::move(dims)};
}

// Input indices that the provider declares as written in place by one of its stages (sorted, unique). The declaration
// is independent of make_stages(), which is only affordable at implementation creation.
std::vector<uint32_t> get_inout_inputs(const ext::IGpuKernelProvider& provider, const ext::NodeView& view) {
    std::set<uint32_t> indices;
    for (const auto idx : provider.inout_inputs(view)) {
        indices.insert(idx);
    }
    return {indices.begin(), indices.end()};
}

bool is_shape_of(const ov::Node* node) {
    return ov::is_type<ov::op::v0::ShapeOf>(node) || ov::is_type<ov::op::v3::ShapeOf>(node);
}

// A kernel writes an INOUT input in place. The write only reaches the caller (and is ordered against the other readers
// of the data) if the input is the memory of a Parameter / ReadValue itself: a Convert or reorder in between would make
// the kernel write a temporary copy. The producer also has to feed exactly one input of the operation, and an INOUT
// input: two inputs bound to the same buffer are one argument for the kernel, so the declared INOUT index and the index
// that is actually written would diverge. Every violation fails the compilation instead of silently losing the write.
void check_inout_inputs(const std::shared_ptr<ov::Node>& op, const std::vector<uint32_t>& inout_inputs) {
    if (inout_inputs.empty()) {
        return;
    }
    const std::string name = op->get_friendly_name();

    // Nodes that run before `op` because of a data dependency. The init subgraph of a ReadValue is not a data
    // dependency of `op`: it is not traversed, so its nodes do not count as ancestors.
    std::unordered_set<const ov::Node*> ancestors;
    std::vector<const ov::Node*> pending{op.get()};
    while (!pending.empty()) {
        const auto* node = pending.back();
        pending.pop_back();
        for (const auto& input : node->input_values()) {
            const auto* producer_node = input.get_node();
            if (ov::is_type<ov::op::util::ReadValueBase>(producer_node)) {
                continue;
            }
            if (ancestors.insert(producer_node).second) {
                pending.push_back(producer_node);
            }
        }
    }

    for (const auto idx : inout_inputs) {
        OPENVINO_ASSERT(idx < op->get_input_size(), "[GPU] ", name, ": INOUT input index ", idx, " is out of range");
        const auto source = op->input_value(idx);
        const auto* producer = source.get_node();
        OPENVINO_ASSERT(ov::is_type<ov::op::v0::Parameter>(producer) || ov::is_type<ov::op::util::ReadValueBase>(producer),
                        "[GPU] ",
                        name,
                        ": input ",
                        idx,
                        " is written in place by the kernel and must be produced directly by a Parameter or a ReadValue, but its producer is ",
                        producer->get_friendly_name(),
                        " (",
                        producer->get_type_name(),
                        ")");
        // One producer, one input index, and that index is the INOUT one: the bound argument of the kernel is a single
        // buffer, so the declared (input, argument) association cannot be resolved otherwise. A second input bound to the
        // same buffer - declared INOUT as well or not - would be written in place behind the back of its own declaration.
        for (size_t i = 0; i < op->get_input_size(); i++) {
            if (i == idx || op->input_value(i) != source) {
                continue;
            }
            OPENVINO_ASSERT(false,
                            "[GPU] ",
                            name,
                            ": input ",
                            idx,
                            " is written in place by the kernel, but input ",
                            i,
                            (std::find(inout_inputs.begin(), inout_inputs.end(), static_cast<uint32_t>(i)) != inout_inputs.end()
                                 ? " is bound to the same buffer"
                                 : " is bound to the same buffer though it is not declared INOUT"),
                            " (produced by ",
                            producer->get_friendly_name(),
                            ", ",
                            producer->get_type_name(),
                            "): the producer of an INOUT input must be bound to that one input only");
        }
        if (ov::is_type<ov::op::util::ReadValueBase>(producer)) {
            // ReadValue is a copy: it degenerates into a temporary buffer as soon as the data also reaches another
            // consumer, and the in-place write would then be lost. ShapeOf only reads the shape, so it is not a problem.
            for (const auto& target : source.get_target_inputs()) {
                const auto* consumer = target.get_node();
                OPENVINO_ASSERT(consumer == op.get() || is_shape_of(consumer),
                                "[GPU] ",
                                name,
                                ": input ",
                                idx,
                                " is written in place by the kernel, but ",
                                consumer->get_friendly_name(),
                                " also reads the variable value ",
                                producer->get_friendly_name(),
                                ": the operation must be the only consumer of a ReadValue (a ShapeOf is allowed)");
            }
        } else {
            for (const auto& target : source.get_target_inputs()) {
                const auto* consumer = target.get_node();
                OPENVINO_ASSERT(consumer == op.get() || ancestors.count(consumer) != 0,
                                "[GPU] ",
                                name,
                                ": input ",
                                idx,
                                " is written in place by the kernel, but ",
                                consumer->get_friendly_name(),
                                " also reads ",
                                producer->get_friendly_name(),
                                " and does not run before the write (it must be an ancestor of the operation)");
            }
        }
    }
}

}  // namespace

// Creates a cldnn::external_op for an operation implemented by a runtime extension kernel provider.
void CreateExternalOp(ProgramBuilder& p, const std::shared_ptr<ov::Node>& op, const std::shared_ptr<const ext::IGpuKernelProvider>& provider) {
    OPENVINO_ASSERT(op->get_output_size() > 0, "[GPU] ", op->get_friendly_name(), ": runtime extension operations must have at least one output");
    auto inputs = p.GetInputInfo(op);
    const std::string layer_name = layer_type_name_ID(op);

    ext::NodeView view;
    view.provider_id = cldnn::derive_provider_id(op->get_type_info());
    view.attrs = ov::read_attributes(*op);
    for (size_t i = 0; i < op->get_input_size(); i++) {
        view.inputs.push_back(to_tensor_desc(op->get_input_element_type(i), op->get_input_partial_shape(i)));
    }
    for (size_t i = 0; i < op->get_output_size(); i++) {
        view.outputs.push_back(to_tensor_desc(op->get_output_element_type(i), op->get_output_partial_shape(i)));
    }
    const bool use_cm = p.get_config().get_use_cm();
    view.device = make_ext_device_caps(p.get_engine().get_device_info(),
                                       use_cm,
                                       use_cm && cldnn::check_cm_jit_support(p.get_engine(), p.get_config()));
    // Rejected here (not only at implementation selection) so that query_model reports the node as unsupported.
    OPENVINO_ASSERT(provider->validate(view),
                    "[GPU] ",
                    op->get_friendly_name(),
                    ": runtime extension kernel provider ",
                    view.provider_id,
                    " does not support this node on the current device");

    auto host_read_inputs = provider->host_read_inputs(view);
    for (auto idx : host_read_inputs) {
        OPENVINO_ASSERT(idx < op->get_input_size(), "[GPU] ", op->get_friendly_name(), ": host read input index ", idx, " is out of range");
    }
    auto inout_inputs = get_inout_inputs(*provider, view);
    OPENVINO_ASSERT(inout_inputs.empty() || !p.is_inner_program(),
                    "[GPU] ",
                    op->get_friendly_name(),
                    ": ArgKind::INOUT inputs are not allowed inside subgraph bodies (If/Loop): the in-place write cannot be bound to the caller's buffer");
    check_inout_inputs(op, inout_inputs);

    std::vector<cldnn::optional_data_type> output_types;
    for (size_t i = 0; i < op->get_output_size(); i++) {
        output_types.emplace_back(cldnn::element_type_to_data_type(op->get_output_element_type(i)));
    }

    cldnn::external_op prim(layer_name,
                            inputs,
                            op->get_type_info(),
                            provider,
                            view.attrs,
                            op->get_output_size(),
                            std::move(output_types),
                            std::move(host_read_inputs),
                            std::move(inout_inputs));
    prim.fused_names = ov::getFusedNamesVector(op);
    p.add_primitive(*op, prim);
}

}  // namespace ov::intel_gpu
