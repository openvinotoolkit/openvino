// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "compiler_option_support_helper.hpp"
#include "hsm_format/isection_instance_evaluator.hpp"
#include "intel_npu/common/npu.hpp"
#include "openvino/runtime/so_ptr.hpp"

namespace intel_npu {

/**
 * @brief Evaluator used to "teach" the CRE how to evaluate section instances corresponding to compiler schedules
 * (ELF_MAIN_SCHEDULE_X & DYNAMIC_SCHEDULE_Y).
 * @details Evaluation is performed by sending a compatibility string to the compiler and querying the evaluation
 * result.
 */
class CompilerScheduleInstanceEvaluator : public ISectionInstanceEvaluator {
public:
    CompilerScheduleInstanceEvaluator(const ov::SoPtr<intel_npu::IEngineBackend>& backend,
                                      const std::shared_ptr<CompilerOptionSupportHelper>& option_support_helper);

    /**
     * @brief Evaluate by sending a compatibility string to the compiler and querying the evaluation
     * result.
     * @return "NOT_APPLICABLE" if the string is empty (older software versions do not have this feature implemented, so
     * they don't attach such string to the blob) or the method failed to query the compiler. "SUPPORTED" or
     * "UNSUPPORTED" if the compiler was queried successfully, depending on its answer.
     */
    ov::CompatibilityCheck evaluate(std::string_view runtime_requirements) const override;

private:
    ov::SoPtr<intel_npu::IEngineBackend> m_backend;
    std::shared_ptr<CompilerOptionSupportHelper> m_option_support_helper;
};

}  // namespace intel_npu
