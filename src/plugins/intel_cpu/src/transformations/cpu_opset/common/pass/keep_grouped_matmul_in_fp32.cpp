// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "keep_grouped_matmul_in_fp32.hpp"

#include <memory>

#include "openvino/cc/pass/itt.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/grouped_matmul.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "openvino/util/pp.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

namespace ov::intel_cpu {

KeepGroupedMatMulInFP32::KeepGroupedMatMulInFP32() {
    MATCHER_SCOPE(KeepGroupedMatMulInFP32);
    auto grouped_matmul_m = ov::pass::pattern::wrap_type<ov::op::v17::GroupedMatMul>();

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](ov::pass::pattern::Matcher& m) {
        const auto node = m.get_match_root();
        if (transformation_callback(node)) {
            return false;
        }
        // There is no f16 GatherMatmul kernel on ARM, so keep this op in fp32 rather than
        // let ConvertPrecision downcast it and leave the executor factory with no match.
        ov::disable_conversion(node, ov::element::f16);
        return false;
    };

    auto m = std::make_shared<ov::pass::pattern::Matcher>(grouped_matmul_m, matcher_name);
    this->register_matcher(m, callback);
}

}  // namespace ov::intel_cpu
