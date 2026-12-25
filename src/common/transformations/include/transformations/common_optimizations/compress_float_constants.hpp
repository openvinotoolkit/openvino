// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/graph_rewrite.hpp"
#include "openvino/pass/pass.hpp"
#include "transformations_visibility.hpp"

namespace ov {
namespace pass {

class TRANSFORMATIONS_API MarkTrigInputConstants;
class TRANSFORMATIONS_API CompressFloatConstantsImpl;
class TRANSFORMATIONS_API CompressFloatConstants;

void TRANSFORMATIONS_API compress_model_to_f16(const std::shared_ptr<Model>& model, bool postponed = false);
bool TRANSFORMATIONS_API is_model_optimized(const std::shared_ptr<ov::Model>& model);

}  // namespace pass
}  // namespace ov

/**
 * @ingroup ov_transformation_common_api
 * @brief MarkTrigInputConstants marks floating-point Constants feeding Sin/Cos angle
 *        computations (such as RoPE inverse-frequency vectors and precomputed 2D/3D
 *        Gather angle tables) with DisablePrecisionConversion(element::f16) so that
 *        CompressFloatConstants keeps them in FP32/FP64.
 *
 * Quantizing frequency or angle tables to FP16 introduces rounding error that causes
 * phase drift inside Sin/Cos. This pass traces backward from every v0::Sin and v0::Cos
 * along real-valued edges through whitelisted angle-forming arithmetic and layout ops,
 * outer-product v0::MatMul (contraction dimension K == 1), v1::ConvertLike data input
 * (port 0 only), Gather/GatherND/GatherElements data input (port 0 only), and
 * MultiSubGraphOp boundaries (including MergedInputDescription back-edges).
 *
 * Reachable v0::Constant nodes with element type f32/f64 are marked with
 * DisablePrecisionConversion(element::f16) (which also persists in serialized IR) when:
 *   - on non-Gather paths: 0 < elements <= 4096 and at most 1 non-unit dimension (dim > 1);
 *   - on Gather data-input (port 0) paths: 0 < elements <= 2 * 1024 * 1024 and at most 3
 *     non-unit dimensions (e.g., 2D vision RoPE angle tables such as [12100, 64] or 3D
 *     spatial angle grids [H, W, D]).
 *
 * Subgraph examples:
 * @code
 *   Constant (inv_freq, f32/f64, 1D/scalar, <= 4096 elems) -> [angle ops / outer-product MatMul] -> Sin / Cos
 *   Constant (angle_table, f32/f64, <= 3 non-unit dims, <= 2M elems) -> Gather (port 0) -> [angle ops] -> Sin / Cos
 * @endcode
 */
class ov::pass::MarkTrigInputConstants : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("MarkTrigInputConstants");
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;
};

/**
 * @ingroup ov_transformation_common_api
 * @brief CompressFloatConstantsImpl transformation replaces FP32/FP64 Constants with FP16 ones.
 */
class ov::pass::CompressFloatConstantsImpl : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("CompressFloatConstantsImpl");
    /// @brief Transformation constructor
    /// @param postponed If true then the transformation won't compress the constants
    ///                  keeping them in the original type but still will insert Converts. This is
    ///                  a special mode of operation that requires another transformation to
    ///                  apply a real compression on constants. Constants eligible for
    ///                  postponed compression are marked with a special rt_info tag.
    CompressFloatConstantsImpl(bool postponed = false);
};

/**
 * @ingroup ov_transformation_common_api
 * @brief CompressFloatConstants transformation replaces FP32/FP64 Constants with FP16 ones.
 */
class ov::pass::CompressFloatConstants : public ov::pass::GraphRewrite {
public:
    OPENVINO_GRAPH_REWRITE_RTTI("CompressFloatConstants");
    /// @brief Transformation constructor
    /// @param postponed Postponed compression, see ov::pass::CompressFloatConstantsImpl for details.
    CompressFloatConstants(bool postponed = false) {
        add_matcher<ov::pass::CompressFloatConstantsImpl>(postponed);
    }
};
