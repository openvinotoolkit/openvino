// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/backward_graph_rewrite.hpp"
#include "transformations_visibility.hpp"

namespace ov {
namespace pass {

namespace detail {
TRANSFORMATIONS_API void mark_stop_propagate_up(ov::Input<ov::Node> input);
TRANSFORMATIONS_API bool is_stop_propagate_up(const ov::Input<ov::Node>& input);
TRANSFORMATIONS_API void erase_stop_propagate_up(ov::Input<ov::Node> input);
}  // namespace detail

class TRANSFORMATIONS_API MarkSugraphsToKeepInMixedPrecision;

constexpr auto float16_min_normalized = float16::from_bits(0x0400);

}  // namespace pass
}  // namespace ov

/*
 * @ingroup ov_transformation_common_api
 * @brief: MarkSugraphsToKeepInMixedPrecision container for marking passes which marks subgraphs
 * to be kept in f32 for mixed precision inference. Includes passes for the following patterns:
 * L2Normalize, MVN, ShapeOf subgraphs, Exp in ReduceOp paths, Division with small eps values,
 * and f32 Multiply nodes whose inputs are the same output (x * x). Squaring values above
 * sqrt(65504) exceeds the finite f16 range; marking is conservative because runtime input ranges are unknown.
 */
class ov::pass::MarkSugraphsToKeepInMixedPrecision : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("MarkSugraphsToKeepInMixedPrecision");
    bool run_on_model(const std::shared_ptr<ov::Model>& m) override;
};
