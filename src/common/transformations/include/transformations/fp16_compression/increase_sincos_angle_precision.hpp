// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <unordered_set>
#include <vector>

#include "openvino/pass/matcher_pass.hpp"
#include "openvino/pass/pass.hpp"
#include "transformations_visibility.hpp"

namespace ov {
namespace pass {

/**
 * @ingroup ov_transformation_common_api
 * @brief Collects the f32 Constants on the angle paths that IncreaseSinCosAnglePrecision rebuilds, so a plugin can
 * keep their precision through ConvertPrecision (e.g. via the KeepConstantsPrecisionAndAddConverts callback).
 */
class TRANSFORMATIONS_API CollectSinCosAngleConstants : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("CollectSinCosAngleConstants");
    using ConstantSet = std::unordered_set<const ov::Node*>;
    explicit CollectSinCosAngleConstants(const std::shared_ptr<ConstantSet>& constants,
                                         std::vector<ov::DiscreteTypeInfo> extra_arithmetic_types = {});
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;

private:
    std::shared_ptr<ConstantSet> m_constants;
    std::vector<ov::DiscreteTypeInfo> m_extra_arithmetic_types;
};

/**
 * @ingroup ov_transformation_common_api
 * @brief Rebuilds the floating-point angle path shared by a Sin/Cos pair in f32 after f16 conversion.
 *
 * Runtime-computed position tables (e.g. LTX-Video RoPE) feed Sin/Cos angles of up to ~1.6e4 rad, which f16
 * quantizes in steps larger than 2*pi. Promoting only the Sin/Cos inputs cannot recover rounding that happened
 * upstream, so the whole path is rebuilt in f32, reusing Constants preserved by CollectSinCosAngleConstants.
 *
 * @param extra_arithmetic_types plugin-specific operations treated like MatMul when checking that the path
 * computes angles.
 */
class TRANSFORMATIONS_API IncreaseSinCosAnglePrecision : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("IncreaseSinCosAnglePrecision");
    explicit IncreaseSinCosAnglePrecision(std::vector<ov::DiscreteTypeInfo> extra_arithmetic_types = {});
};

}  // namespace pass
}  // namespace ov
