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
 * @brief AlignMixedFP32FP16Types keeps mixed FP16/FP32 graph types consistent.
 *
 * When an FP32 Constant feeds both FP32 and FP16 consumers, the FP16 consumers
 * share a copy that ConvertPrecision can compress with clamping.
 * @code
 * Before: Constant -> FP32 consumer, FP16 consumer
 * After:  Constant -> FP32 consumer
 *         Constant copy -> FP16 consumer
 * @endcode
 */
class ov::pass::AlignMixedFP32FP16Types : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("AlignMixedFP32FP16Types");
    bool run_on_model(const std::shared_ptr<ov::Model>& m) override;
};
