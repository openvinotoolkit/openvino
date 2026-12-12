// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "disable_fp16_comp_sdpa.hpp"

#include <memory>

#include "openvino/cc/pass/itt.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/pass/matcher_pass.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "openvino/util/pp.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

namespace ov::intel_cpu {

DisableFP16CompSDPA::DisableFP16CompSDPA() {
    MATCHER_SCOPE(DisableFP16CompSDPA);
    auto sdpa_m = ov::pass::pattern::wrap_type<ov::op::v13::ScaledDotProductAttention>();

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](ov::pass::pattern::Matcher& m) {
        const auto sdpa = m.get_match_root();
        if (transformation_callback(sdpa)) {
            return false;
        }
        ov::disable_conversion(sdpa, ov::element::f16);
        return false;  // only the runtime info changes, not the graph
    };

    auto m = std::make_shared<ov::pass::pattern::Matcher>(sdpa_m, matcher_name);
    this->register_matcher(m, callback);
}

}  // namespace ov::intel_cpu
