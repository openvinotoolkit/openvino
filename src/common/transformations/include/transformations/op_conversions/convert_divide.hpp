// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <vector>

#include "openvino/pass/matcher_pass.hpp"
#include "transformations_visibility.hpp"

namespace ov {
namespace pass {

class TRANSFORMATIONS_API ConvertDivide;
class TRANSFORMATIONS_API ConvertDivideWithConstant;

}  // namespace pass
}  // namespace ov

/// Rewrites floating-point Divide as multiplication by a reciprocal, except when the result feeds
/// rounding or non-floating-point conversion directly, the reciprocal of a nonzero constant divisor
/// overflows to infinity, or the Divide is marked nonconvertible.
class ov::pass::ConvertDivide : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("ConvertDivide");
    ConvertDivide();
};

/// Applies the same rewrite as ConvertDivide only to divisions by a constant.
class ov::pass::ConvertDivideWithConstant : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("ConvertDivideWithConstant");
    ConvertDivideWithConstant();
};
