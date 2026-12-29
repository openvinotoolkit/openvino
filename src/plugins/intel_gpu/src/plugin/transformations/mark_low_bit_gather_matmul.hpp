// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>

#include "openvino/pass/pass.hpp"
#include "ov_ops/gather_matmul_compressed.hpp"

namespace ov::intel_gpu {

/// Select the binary or ternary GPU kernel for each eligible GatherMatmulCompressed.
/// The conversion pass checks the same predicate before removing the decompression subgraph.
/// Only FP16 inference may accept FP32 or BF16 scales pending precision conversion.
class MarkLowBitGatherMatmul : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("MarkLowBitGatherMatmul");
    explicit MarkLowBitGatherMatmul(bool convert_to_f16) : m_convert_to_f16(convert_to_f16) {}

    static bool supports(const ov::op::internal::GatherMatmulCompressed& op, bool convert_to_f16);
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;

private:
    bool m_convert_to_f16;
};

}  // namespace ov::intel_gpu
