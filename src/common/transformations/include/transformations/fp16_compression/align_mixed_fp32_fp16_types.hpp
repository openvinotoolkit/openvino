// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"
#include "transformations_visibility.hpp"

namespace ov {
namespace pass {

class TRANSFORMATIONS_API AlignMixedFP32FP16Types;

}  // namespace pass
}  // namespace ov

/**
 * @ingroup ov_transformation_common_api
 * @brief AlignMixedFP32FP16Types adds Converts to keep mixed FP16/FP32 graph type consistent
 *
 * Nodes kept in f32 are those with conversion to f16 disabled in either form, the same set ConvertPrecision skips:
 * - disable_conversion(node, f16): set and propagated by MarkSugraphsToKeepInMixedPrecision;
 * - disable_conversion(node, f32, f16): honored here and by ConvertPrecision, never propagated by
 *   MarkSugraphsToKeepInMixedPrecision.
 * A Convert inserted before a kept node gets the same mark form as that node; one inserted after it is unmarked.
 * A Convert of these forms is recognized as a boundary on a later run, so running the pass again changes nothing.
 */
class ov::pass::AlignMixedFP32FP16Types : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("AlignMixedFP32FP16Types");
    bool run_on_model(const std::shared_ptr<ov::Model>& m) override;
};
