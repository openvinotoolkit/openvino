// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "keep_moe_3gemm_const_precision.hpp"

#include <initializer_list>
#include <memory>

#include "openvino/core/node.hpp"
#include "openvino/core/node_output.hpp"
#include "openvino/core/node_vector.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/moe.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/label.hpp"
#include "openvino/pass/pattern/op/op.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "ov_ops/moe_compressed.hpp"
#include "transformations/rt_info/keep_const_precision.hpp"
#include "transformations/utils/utils.hpp"

namespace ov::intel_gpu {
using namespace ov::pass::pattern;

KeepMOE3GemmConstPrecision::KeepMOE3GemmConstPrecision() {
    // Any weight type: the routed and the shared experts may differ (e.g. u3 or 8-bit routed next to a 4-bit shared expert).
    auto wei_0_m = wrap_type<ov::op::v0::Constant>();
    auto wei_1_m = wrap_type<ov::op::v0::Constant>();
    auto wei_2_m = wrap_type<ov::op::v0::Constant>();
    // Zero points may be wider than the weights (u8 for GGUF Q4_1/Q4_K) or a dynamic placeholder when symmetric.
    auto zp_0_m = wrap_type<ov::op::v0::Constant>();
    auto zp_1_m = wrap_type<ov::op::v0::Constant>();
    auto zp_2_m = wrap_type<ov::op::v0::Constant>();

    // Shared expert weights
    auto sh_gate_wei_m = wrap_type<ov::op::v0::Constant>();
    auto sh_gate_zp_m = wrap_type<ov::op::v0::Constant>();
    auto sh_up_wei_m = wrap_type<ov::op::v0::Constant>();
    auto sh_up_zp_m = wrap_type<ov::op::v0::Constant>();
    auto sh_down_wei_m = wrap_type<ov::op::v0::Constant>();
    auto sh_down_zp_m = wrap_type<ov::op::v0::Constant>();

    // Without shared expert: 12 inputs [hs, routing, topk, w0, s0, zp0, w1, s1, zp1, w2, s2, zp2]
    auto moe_no_shared_m = wrap_type<ov::op::internal::MOECompressed>(
        {any_input(), any_input(), any_input(), wei_0_m, any_input(), zp_0_m, wei_1_m, any_input(), zp_1_m, wei_2_m, any_input(), zp_2_m});

    // With shared expert: 22 inputs
    auto moe_shared_m = wrap_type<ov::op::internal::MOECompressed>(
        {any_input(), any_input(), any_input(), wei_0_m, any_input(), zp_0_m, wei_1_m, any_input(), zp_1_m, wei_2_m, any_input(),
         zp_2_m, sh_gate_wei_m, any_input(), sh_gate_zp_m, sh_up_wei_m, any_input(), sh_up_zp_m, sh_down_wei_m, any_input(), sh_down_zp_m, any_input()});

    auto moe_compressed_m = std::make_shared<ov::pass::pattern::op::Or>(
        OutputVector{moe_no_shared_m, moe_shared_m});

    ov::matcher_pass_callback callback = [=, this](ov::pass::pattern::Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        auto moe_compressed = ov::as_type_ptr<ov::op::internal::MOECompressed>(m.get_match_root());
        if (!moe_compressed || transformation_callback(moe_compressed)) {
            return false;
        }
        // Only apply to GEMM3_SWIGLU (the 3-GEMM fused path)
        if (moe_compressed->get_config().expert_type != ov::op::internal::MOE::Expert_type::GEMM3_SWIGLU) {
            return false;
        }

        // The GPU ConvertPrecision converts i4/u4 constants to 8 bits (int_convert_precision_map): of the weight and zero
        // point types, only these need protection, not u3 or the 8-bit ones.
        const auto enable_if_4bit = [](const std::shared_ptr<Node>& node) {
            const auto et = node->get_output_element_type(0);
            if (et == ov::element::u4 || et == ov::element::i4) {
                ov::enable_keep_const_precision(node);
            }
        };

        // The routed experts' constants are in both branches of the pattern, the shared expert's only in the 22-input one
        for (const auto& pattern_node : {wei_0_m, zp_0_m, wei_1_m, zp_1_m, wei_2_m, zp_2_m}) {
            enable_if_4bit(pattern_map.at(pattern_node).get_node_shared_ptr());
        }
        if (pattern_map.count(sh_gate_wei_m)) {
            for (const auto& pattern_node : {sh_gate_wei_m, sh_gate_zp_m, sh_up_wei_m, sh_up_zp_m, sh_down_wei_m, sh_down_zp_m}) {
                enable_if_4bit(pattern_map.at(pattern_node).get_node_shared_ptr());
            }
        }
        // Only rt_info is set: the graph is unchanged
        return false;
    };

    auto m = std::make_shared<ov::pass::pattern::Matcher>(moe_compressed_m, "KeepMOE3GemmConstPrecision");
    this->register_matcher(m, callback);
}

}  // namespace ov::intel_gpu