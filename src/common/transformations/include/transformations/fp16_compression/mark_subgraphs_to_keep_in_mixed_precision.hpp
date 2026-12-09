// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/backward_graph_rewrite.hpp"
#include "transformations_visibility.hpp"

namespace ov {
namespace pass {

class TRANSFORMATIONS_API MarkSugraphsToKeepInMixedPrecision;

constexpr auto float16_min_normalized = float16::from_bits(0x0400);

}  // namespace pass
}  // namespace ov

/*
 * @ingroup ov_transformation_common_api
 * @brief: MarkSugraphsToKeepInMixedPrecision container for marking passes which marks subgraphs
 * to be kept in f32 for mixed precision inference. Includes passes for the following patterns:
 * L2Normalize, MVN, ShapeOf subgraphs, Exp in ReduceOp paths, Division with small eps values and means computed as
 * a sum divided by a count or a length. These means are marked in the nodes of the given model only, not in the bodies
 * of its If/Loop/TensorIterator nodes: ConvertPrecision runs this pass on each body. A node of such a mean other than
 * its root (e.g. a masked product also read elsewhere), an operation computing its weights, or a floating-point
 * Constant, that also feeds other nodes is copied for the mean: the other nodes keep their fp16 computation (a copied
 * Constant shares its data).
 */
class ov::pass::MarkSugraphsToKeepInMixedPrecision : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("MarkSugraphsToKeepInMixedPrecision");
    bool run_on_model(const std::shared_ptr<ov::Model>& m) override;
};
