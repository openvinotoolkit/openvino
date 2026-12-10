// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/fp16_compression/increase_sincos_angle_precision.hpp"

#include <algorithm>
#include <map>
#include <utility>

#include "itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/cos.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/sin.hpp"
#include "openvino/op/util/multi_subgraph_base.hpp"
#include "openvino/op/util/variable_extension.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "openvino/util/log.hpp"

namespace ov::pass {

namespace {

// TODO: Reassess the depth limit across other models when generalizing precision handling.
constexpr size_t max_sincos_angle_depth = 50;

std::shared_ptr<ov::Node> find_unique_cos_for_sin(const std::shared_ptr<ov::op::v0::Sin>& sin_node) {
    std::shared_ptr<ov::Node> cos_node;
    size_t sin_count = 0;
    size_t cos_count = 0;
    for (const auto& input : sin_node->input_value(0).get_target_inputs()) {
        const auto consumer = input.get_node()->shared_from_this();
        if (ov::is_type<ov::op::v0::Sin>(consumer)) {
            ++sin_count;
        } else if (ov::is_type<ov::op::v0::Cos>(consumer)) {
            ++cos_count;
            cos_node = consumer;
        }
    }
    return sin_count == 1 && cos_count == 1 ? cos_node : nullptr;
}

bool is_angle_arithmetic(const ov::Node* node, const std::vector<ov::DiscreteTypeInfo>& extra_types) {
    if (ov::is_type_any_of<ov::op::v1::Add, ov::op::v1::Multiply, ov::op::v0::MatMul>(node)) {
        return true;
    }
    const auto& type_info = node->get_type_info();
    return std::any_of(extra_types.begin(), extra_types.end(), [&](const ov::DiscreteTypeInfo& extra) {
        return type_info.is_castable(extra);
    });
}

// Rebuild the floating-point angle path shared by Sin/Cos in FP32.
// Promoting only Sin/Cos inputs cannot recover FP16 rounding that occurred upstream.
//
// Phase 1: inspect floating-point dependencies, leaving integer/bool paths unchanged.
// * Check rewrite eligibility and the depth limit before reconstruction.
// Phase 2: prepare the FP32 path, reusing preserved FP32 Constants and bypassing floating downcasts.
// * Enter FP32 at integer-to-float Converts or FP16 Parameters; lost leaf precision cannot be recovered.
// Phase 3: prepare both Sin/Cos replacements before reconnecting either output.
// * Restore their original output types for downstream users.
bool increase_sincos_angle_precision(const std::shared_ptr<ov::Node>& sin,
                                     const std::shared_ptr<ov::Node>& cos,
                                     const std::vector<ov::DiscreteTypeInfo>& extra_arithmetic_types,
                                     std::unordered_set<const ov::Node*>* constants_to_collect = nullptr,
                                     bool collect_only = false) {
    // Phase 1: inspect the upstream floating-point paths and check rewrite eligibility.
    const ov::OutputVector angle_inputs{sin->input_value(0), cos->input_value(0)};

    // Output keys preserve ports and deduplicate shared paths; only floating-point input ports are recorded.
    std::map<ov::Output<ov::Node>, std::vector<size_t>> floating_input_ports;
    bool has_required_arithmetic = false;
    bool has_fp16_in_angle_path = false;

    // Stack entry: (value, dependencies_processed); record each value after its dependencies.
    std::vector<std::pair<ov::Output<ov::Node>, bool>> traversal_stack;
    ov::OutputVector dependency_order;
    std::map<ov::Output<ov::Node>, size_t> depths;

    for (const auto& input_value : angle_inputs) {
        traversal_stack.emplace_back(input_value, false);
    }

    // Iterative DFS avoids recursion limits and produces dependency-first reconstruction order.
    // Example: A -> B -> Sin, A -> C -> Cos; the actual matcher requires a shared input.
    // Stack top is left; F = inspect, T = record after dependencies.
    //
    // Action           | Stack (top first)       | dependency_order
    // -----------------|-------------------------|-----------------
    // Push B, C        | (C,F), (B,F)            | []
    // Inspect C        | (A,F), (C,T), (B,F)     | []
    // Inspect A        | (A,T), (C,T), (B,F)     | []
    // Record A         | (C,T), (B,F)            | [A]
    // Record C         | (B,F)                   | [A, C]
    // Inspect B        | (A,F), (B,T)            | [A, C]
    // Skip visited A   | (B,T)                   | [A, C]
    // Record B         | []                      | [A, C, B]
    //
    // Dependencies precede consumers; leaves from separate branches need not all come first.
    while (!traversal_stack.empty()) {
        const auto [input_value, dependencies_processed] = traversal_stack.back();
        traversal_stack.pop_back();

        if (dependencies_processed) {
            // Input depths are ready here; leaves have depth 0 and shared paths use their longest dependency.
            size_t depth = 0;
            for (const auto port : floating_input_ports.at(input_value)) {
                const auto input_depth = depths.at(input_value.get_node()->input_value(port));
                OPENVINO_ASSERT(input_depth < dependency_order.size(), "Invalid Sin/Cos angle depth");
                depth = std::max(depth, input_depth + 1);
            }
            depths.emplace(input_value, depth);
            dependency_order.push_back(input_value);
            continue;
        }
        if (floating_input_ports.count(input_value)) {
            continue;
        }

        const auto node = input_value.get_node_shared_ptr();

        // This eligibility check is not a traversal allowlist or proof that the path only computes angles.
        has_required_arithmetic |= is_angle_arithmetic(node.get(), extra_arithmetic_types);

        const auto type = input_value.get_element_type();
        has_fp16_in_angle_path |= type == ov::element::f16;

        // Changing outer inputs alone cannot safely rebuild bodies or state/control dependencies.
        if ((type != ov::element::f16 && type != ov::element::f32) ||
            ov::is_type<ov::op::util::MultiSubGraphOp>(node) ||
            std::dynamic_pointer_cast<ov::op::util::VariableExtension>(node) ||
            !node->get_control_dependencies().empty()) {
            OPENVINO_DEBUG("IncreaseSinCosAnglePrecision: unsupported angle output ",
                           input_value,
                           "; leaving Sin/Cos unchanged");
            return false;
        }

        std::vector<size_t> ports;
        for (size_t i = 0; i < node->get_input_size(); ++i) {
            if (node->get_input_element_type(i).is_real()) {
                ports.push_back(i);
            }
        }

        const bool is_leaf = ov::is_type_any_of<ov::op::v0::Constant, ov::op::v0::Parameter>(node);
        const bool is_convert = ov::is_type<ov::op::v0::Convert>(node);

        // Only an existing integer-to-float Convert may enter from an integer value path.
        if ((!is_leaf && !is_convert && ports.empty()) ||
            (is_convert && ports.empty() && !node->get_input_element_type(0).is_integral_number())) {
            OPENVINO_DEBUG("IncreaseSinCosAnglePrecision: unsupported angle source ",
                           input_value,
                           "; leaving Sin/Cos unchanged");
            return false;
        }

        floating_input_ports.emplace(input_value, ports);
        traversal_stack.emplace_back(input_value, true);
        for (const auto port : ports) {
            traversal_stack.emplace_back(input_value.get_node()->input_value(port), false);
        }
    }

    if (!has_required_arithmetic) {
        OPENVINO_DEBUG("IncreaseSinCosAnglePrecision: no angle arithmetic; leaving Sin/Cos unchanged");
        return false;
    }

    const auto max_depth = std::max(depths.at(angle_inputs[0]), depths.at(angle_inputs[1]));
    if (max_depth > max_sincos_angle_depth) {
        OPENVINO_INFO("Skipping Sin/Cos FP32 precision rewrite: sin=",
                      sin->get_friendly_name(),
                      ",cos=",
                      cos->get_friendly_name(),
                      ",max_depth=",
                      max_depth,
                      ",limit=",
                      max_sincos_angle_depth,
                      ". Retaining the original precision may affect accuracy.");
        return false;
    }

    if (constants_to_collect) {
        for (const auto& value : dependency_order) {
            if (value.get_element_type() == ov::element::f32 &&
                ov::is_type<ov::op::v0::Constant>(value.get_node_shared_ptr())) {
                constants_to_collect->insert(value.get_node());
            }
        }
    }
    if (collect_only) {
        return true;
    }
    if (!has_fp16_in_angle_path) {
        return false;
    }

    // Phase 2: prepare the FP32 path in dependency-first order without changing live edges.
    const auto copy_info = [](const std::shared_ptr<ov::Node>& source, const std::shared_ptr<ov::Node>& replacement) {
        ov::copy_runtime_info(source, replacement);
        replacement->set_friendly_name(source->get_friendly_name() + "/fp32_" + replacement->get_name());
    };

    // Map each original value to its counterpart in the FP32 path, including reused values.
    // Example: A -> B -> Sin.
    // 1. Prepare A's FP32 counterpart and record A -> A_fp32.
    // 2. Look up A_fp32 when rebuilding B and use it as B's input.
    // 3. Record B -> B_fp32, then use B_fp32 as the new Sin input.
    // Shared values are prepared once; existing FP32 values can map to themselves.
    // This prepares the replacement path without rewiring the original graph.
    std::map<ov::Output<ov::Node>, ov::Output<ov::Node>> fp32_path_map;

    for (const auto& original_value : dependency_order) {
        if (fp32_path_map.count(original_value)) {
            continue;
        }

        const auto original_node = original_value.get_node_shared_ptr();
        const auto& original_floating_input_ports = floating_input_ports.at(original_value);

        // Record original_value -> FP32 counterpart in fp32_path_map.
        //
        // Producer / condition               | FP32 counterpart
        // -----------------------------------|--------------------------
        // Constant/Parameter (f32)           | Reuse
        // Constant (f16)                     | Fold its Convert(f32)
        // Parameter (f16)                    | Convert(f32)
        // Convert (Parameter(f16) -> f32)    | Reuse
        // Convert (other floating input)     | Input's FP32 counterpart
        // Convert (integer -> f32)           | Reuse
        // Convert (integer -> f16)           | Convert integer to f32
        if (ov::is_type_any_of<ov::op::v0::Constant, ov::op::v0::Parameter>(original_node)) {
            if (original_value.get_element_type() == ov::element::f32) {
                fp32_path_map.emplace(original_value, original_value);
            } else {
                std::shared_ptr<ov::Node> promoted =
                    std::make_shared<ov::op::v0::Convert>(original_value, ov::element::f32);
                if (ov::is_type<ov::op::v0::Constant>(original_node)) {
                    promoted = ov::util::get_constant_from_source(promoted);
                    OPENVINO_ASSERT(promoted, "Could not promote Sin/Cos angle Constant to FP32");
                }

                copy_info(original_node, promoted);
                fp32_path_map.emplace(original_value, promoted->output(0));
            }
        } else if (ov::is_type<ov::op::v0::Convert>(original_node)) {
            if (!original_floating_input_ports.empty()) {
                const auto input = original_node->input_value(0);
                if (original_value.get_element_type() == ov::element::f32 &&
                    input.get_element_type() == ov::element::f16 &&
                    ov::is_type<ov::op::v0::Parameter>(input.get_node())) {
                    // This is an irreducible input boundary, not recoverable FP16 arithmetic.
                    fp32_path_map.emplace(original_value, original_value);
                } else {
                    fp32_path_map.emplace(original_value, fp32_path_map.at(input));
                }
            } else if (original_value.get_element_type() == ov::element::f32) {
                fp32_path_map.emplace(original_value, original_value);
            } else {
                // Keep coordinate generation integer and enter FP32 at the existing Convert boundary.
                auto converted = std::make_shared<ov::op::v0::Convert>(original_node->input_value(0), ov::element::f32);
                copy_info(original_node, converted);
                fp32_path_map.emplace(original_value, converted->output(0));
            }
        } else {
            auto inputs = original_node->input_values();
            for (const auto port : original_floating_input_ports) {
                inputs[port] = fp32_path_map.at(inputs[port]);
            }

            if (original_value.get_element_type() == ov::element::f32 && inputs == original_node->input_values()) {
                for (size_t i = 0; i < original_node->get_output_size(); ++i) {
                    fp32_path_map.emplace(original_node->output(i), original_node->output(i));
                }
            } else {
                // Example: original A(FP32) -> Convert(FP16) -> C; new path A(FP32) -> C_fp32.
                // Clone C with remapped FP32 inputs, leaving the original node and its edges unchanged.
                const auto rebuilt = original_node->clone_with_new_inputs(inputs);
                copy_info(original_node, rebuilt);

                // Verify every sibling before recording any output of this shared clone.
                for (size_t i = 0; i < original_node->get_output_size(); ++i) {
                    const auto expected = original_node->get_output_element_type(i).is_real()
                                              ? ov::element::f32
                                              : original_node->get_output_element_type(i);
                    if (rebuilt->get_output_element_type(i) != expected) {
                        OPENVINO_DEBUG("IncreaseSinCosAnglePrecision: incompatible rebuilt output ",
                                       rebuilt->output(i),
                                       "; leaving Sin/Cos unchanged");
                        return false;
                    }
                }

                for (size_t i = 0; i < original_node->get_output_size(); ++i) {
                    fp32_path_map.emplace(original_node->output(i), rebuilt->output(i));
                }
            }
        }
    }

    if (fp32_path_map.at(angle_inputs[0]) == angle_inputs[0] && fp32_path_map.at(angle_inputs[1]) == angle_inputs[1]) {
        return false;
    }

    // Phase 3: prepare both Sin/Cos replacements before reconnecting either output.
    // Unrelated angle users keep their original edges.
    ov::NodeVector replacement_nodes;
    for (const auto& node : {sin, cos}) {
        auto rebuilt = node->clone_with_new_inputs({fp32_path_map.at(node->input_value(0))});
        copy_info(node, rebuilt);

        if (node->get_output_element_type(0) != ov::element::f32) {
            // Restore precision after Sin/Cos so downstream table and Concat inputs keep matching types.
            auto boundary = std::make_shared<ov::op::v0::Convert>(rebuilt, node->get_output_element_type(0));
            ov::copy_runtime_info(node, boundary);
            rebuilt = boundary;
        }

        rebuilt->set_friendly_name(node->get_friendly_name());
        replacement_nodes.push_back(rebuilt);
    }

    ov::replace_node(sin, replacement_nodes[0]);
    ov::replace_node(cos, replacement_nodes[1]);
    return true;
}

}  // namespace

CollectSinCosAngleConstants::CollectSinCosAngleConstants(const std::shared_ptr<ConstantSet>& constants,
                                                         std::vector<ov::DiscreteTypeInfo> extra_arithmetic_types)
    : m_constants(constants),
      m_extra_arithmetic_types(std::move(extra_arithmetic_types)) {
    OPENVINO_ASSERT(m_constants, "CollectSinCosAngleConstants requires a shared Constant set");
}

bool CollectSinCosAngleConstants::run_on_model(const std::shared_ptr<ov::Model>& model) {
    RUN_ON_MODEL_SCOPE(CollectSinCosAngleConstants);
    m_constants->clear();
    for (const auto& node : model->get_ordered_ops()) {
        const auto sin = ov::as_type_ptr<ov::op::v0::Sin>(node);
        if (!sin) {
            continue;
        }
        const auto cos = find_unique_cos_for_sin(sin);
        if (cos) {
            increase_sincos_angle_precision(sin, cos, m_extra_arithmetic_types, m_constants.get(), true);
        }
    }

    return false;
}

IncreaseSinCosAnglePrecision::IncreaseSinCosAnglePrecision(std::vector<ov::DiscreteTypeInfo> extra_arithmetic_types) {
    MATCHER_SCOPE(IncreaseSinCosAnglePrecision);
    using namespace ov::pass::pattern;
    // Sin owns the rewrite; Cos is discovered from the exact same angle output.
    auto sin = wrap_type<ov::op::v0::Sin>({any_input()});

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](Matcher& m) {
        const auto sin_node = ov::as_type_ptr<ov::op::v0::Sin>(m.get_match_root());
        // TODO: Consider Sin/Cos branches with intervening nodes when generalizing precision handling.
        // In the models checked so far, Sin and Cos directly share the same input.
        const auto cos_node = find_unique_cos_for_sin(sin_node);
        if (!cos_node) {
            OPENVINO_DEBUG("IncreaseSinCosAnglePrecision: missing or ambiguous Sin/Cos pair at ",
                           sin_node->input_value(0),
                           "; leaving graph unchanged");
            return false;
        }
        // With no RoPE requirement, opt-out is evaluated on both actual trigonometric roots.
        if (transformation_callback(sin_node) || transformation_callback(cos_node)) {
            return false;
        }
        return increase_sincos_angle_precision(sin_node, cos_node, extra_arithmetic_types);
    };

    auto m = std::make_shared<Matcher>(sin, matcher_name);
    register_matcher(m, callback);
}

}  // namespace ov::pass
