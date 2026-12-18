// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/fp16_compression/mark_sum_div_count.hpp"

#include <cmath>

#include "itt.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/predicate.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"
#include "transformations/utils/utils.hpp"

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;

namespace ov::pass {

MarkSumDivCount::MarkSumDivCount() {
    MATCHER_SCOPE(MarkSumDivCount);

    // f32 only, as MarkSugraphsToKeepInMixedPrecision and AlignMixedFP32FP16Types skip models without f32: a marked
    // bf16 sum (GPU also maps bf16 -> f16) would keep bf16 with no Converts around it
    auto sum = pattern::wrap_type<v1::ReduceSum>({pattern::any_input(), pattern::any_input()},
                                                 pattern::type_matches(element::f32));
    // a count summed in f32, e.g. of an f32 0/1 mask: a count above 2048 is not exact in fp16
    auto count_sum = pattern::wrap_type<v1::ReduceSum>({pattern::any_input(), pattern::any_input()});
    auto count_convert = pattern::optional<v0::Convert>(pattern::any_input());
    // An optional guard against a zero count, bounded by constants: PyTorch clamp(min=1) -> Maximum, ONNX Clip <= 10
    // -> Clamp, ONNX Clip-11 and TF clip_by_value -> Minimum(Maximum) (fused into Clamp only by MOC). Marking the
    // guard alone would leave the count it reads in f16, so inside it the count is a ReduceSum or a real Convert (e.g.
    // of an integer ReduceSum): optional<Convert>(any_input()) would match any node. A bound must be a Constant: a
    // computed one would stay f16 and be the divisor whenever above the count. Maximum and Minimum are commutative,
    // so both input orders match.
    auto guarded_convert = pattern::wrap_type<v0::Convert>();
    auto guarded_count = count_sum | guarded_convert;
    auto lower = pattern::wrap_type<v0::Constant>();
    auto lower_convert = pattern::optional<v0::Convert>(lower);
    auto guard_max = pattern::wrap_type<v1::Maximum>({guarded_count, lower_convert});
    auto upper = pattern::wrap_type<v0::Constant>();
    auto upper_convert = pattern::optional<v0::Convert>(upper);
    auto guard_min = pattern::wrap_type<v1::Minimum>({guard_max, upper_convert});
    auto guard_clamp = pattern::wrap_type<v0::Clamp>({guarded_count});
    auto divide =
        pattern::wrap_type<v1::Divide>({sum, guard_min | guard_max | guard_clamp | count_sum | count_convert});

    // The type filter keeps float factors (1 / L) only: get_single_value also accepts integers, throws for types such
    // as boolean, u1 or f8, dereferences the first element (hence the empty check), and accepts only a Constant whose
    // values are all equal. |c| < 1: with a factor of magnitude 1 or more the product overflows whenever the sum does.
    const auto inv_length_value = pattern::op::Predicate(
        [](const Output<Node>& output) -> bool {
            float value = 0.f;
            return shape_size(output.get_shape()) > 0 &&
                   op::util::get_single_value(as_type_ptr<v0::Constant>(output.get_node_shared_ptr()), value) &&
                   std::fabs(value) < 1.f;
        },
        "inv_length_value");
    auto inv_length = pattern::wrap_type<v0::Constant>(
        pattern::type_matches_any({element::f32, element::f16, element::bf16, element::f64}) && inv_length_value);
    auto inv_length_convert = pattern::optional<v0::Convert>(inv_length);
    auto scale = pattern::wrap_type<v1::Multiply>({sum, inv_length_convert});

    matcher_pass_callback callback = [=](pattern::Matcher& m) {
        const auto& pm = m.get_pattern_map();
        for (const auto& label : {sum,
                                  count_sum,
                                  count_convert,
                                  guarded_convert,
                                  lower,
                                  lower_convert,
                                  guard_max,
                                  upper,
                                  upper_convert,
                                  guard_min,
                                  guard_clamp,
                                  inv_length,
                                  inv_length_convert,
                                  divide,
                                  scale}) {
            if (pm.count(label))
                disable_conversion(pm.at(label), element::f16);
        }
        return false;  // only rt_info is changed
    };
    register_matcher(std::make_shared<pattern::Matcher>(divide | scale, matcher_name), callback);
}

}  // namespace ov::pass
