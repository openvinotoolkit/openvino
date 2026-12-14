// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/fp16_compression/align_mixed_fp32_fp16_types.hpp"

#include "itt.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/util/precision_sensitive_attribute.hpp"
#include "openvino/pass/constant_folding.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

using namespace ov;

namespace v0 = ov::op::v0;

namespace {

// Same check as the ConvertPrecision node filter: true for both the 2-arg (dynamic, f16) and the (f32, f16) mark.
bool is_kept_in_f32(const std::shared_ptr<const Node>& node) {
    return is_conversion_disabled(node, element::f32, element::f16);
}

// A Convert of the form this pass inserts: Convert(x, x.type) with constant folding disabled, as created below.
// Kept in f32, it is the Convert before a kept node; not kept, the Convert after one. Either is already the f32/f16
// boundary, so a later run must not insert another Convert next to it (keeps the pass idempotent). The same type and
// the disabled folding restrict this to such Converts, so the first run is unchanged: a real conversion after a kept
// node (e.g. f32 -> i32) still reads it through a boundary Convert.
bool is_inserted_convert(const std::shared_ptr<Node>& node) {
    return ov::is_type<v0::Convert>(node) && node->get_input_element_type(0) == node->get_output_element_type(0) &&
           pass::constant_folding_is_disabled(node);
}

}  // namespace

bool ov::pass::AlignMixedFP32FP16Types::run_on_model(const std::shared_ptr<ov::Model>& model) {
    RUN_ON_MODEL_SCOPE(AlignMixedFP32FP16Types);
    std::unordered_set<std::string> new_friendly_names;

    auto generate_uniq_name = [&new_friendly_names](const std::string& initial_name) {
        int idx = 0;
        auto cur_name = initial_name;
        while (new_friendly_names.find(cur_name) != new_friendly_names.end()) {
            cur_name = initial_name + ":" + std::to_string(idx++);
        }
        new_friendly_names.insert(cur_name);
        return cur_name;
    };

    std::function<bool(const std::shared_ptr<Node>&)> insert_converts_before_if_needed =
        [&](const std::shared_ptr<Node>& node) {
            if (is_inserted_convert(node))
                return false;
            bool is_changed = false;
            for (const auto& input : node->inputs()) {
                const auto& incoming_output = input.get_source_output();
                const auto& incoming_node = incoming_output.get_node_shared_ptr();

                if (is_kept_in_f32(incoming_node))
                    continue;  // we are in the middle

                if (!incoming_output.get_element_type().is_real())
                    continue;

                auto convert = std::make_shared<v0::Convert>(incoming_output, incoming_output.get_element_type());
                auto init_name = incoming_node->get_friendly_name() + "_decompressed_to_f32";
                convert->set_friendly_name(generate_uniq_name(init_name));
                copy_runtime_info(incoming_node, convert);
                input.replace_source_output(convert);
                // Mirror the mark form of the fed node: only the 2-arg form is propagated by
                // MarkSugraphsToKeepInMixedPrecision, so a Convert feeding a (f32, f16) node must not seed it.
                if (is_conversion_disabled(node, element::f16)) {
                    disable_conversion(convert, element::f16);
                } else {
                    disable_conversion(convert, element::f32, element::f16);
                }
                pass::disable_constant_folding(convert);
                is_changed = true;
            }
            return is_changed;
        };

    std::function<bool(const std::shared_ptr<Node>&)> insert_converts_after_if_needed =
        [&](const std::shared_ptr<Node>& node) {
            bool is_changed = false;
            for (const auto& output : node->outputs()) {
                for (const auto& out_inputs : output.get_target_inputs()) {
                    auto out_node = out_inputs.get_node()->shared_from_this();
                    // DisableFP16CompForRopeAngles restates this condition (is_converted_to_f16): keep the two in sync
                    if (is_kept_in_f32(out_node) || is_precision_sensitive(out_inputs))
                        continue;
                    if (!out_inputs.get_element_type().is_real() || is_inserted_convert(out_node))
                        continue;

                    // element_type of this convert will be changed automatically to f16 after
                    // ConvertPrecision(f32 -> f16). It's kept here f32 to keep ov::Model validatable
                    auto convert = std::make_shared<v0::Convert>(output, out_inputs.get_element_type());
                    copy_runtime_info(node, convert);
                    auto init_name = node->get_friendly_name() + "_compressed_to_f16";
                    convert->set_friendly_name(generate_uniq_name(init_name));
                    out_inputs.replace_source_output(convert);
                    pass::disable_constant_folding(convert);
                    is_changed = true;
                }
            }
            return is_changed;
        };

    bool is_changed = false;
    for (auto& node : model->get_ordered_ops()) {
        if (!is_kept_in_f32(node))
            continue;

        is_changed = insert_converts_before_if_needed(node) || is_changed;
        is_changed = insert_converts_after_if_needed(node) || is_changed;
    }

    return is_changed;
}
