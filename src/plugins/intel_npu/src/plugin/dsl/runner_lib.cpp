// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "dsl/runner_lib.hpp"

#include <filesystem>

namespace intel_npu::dsl {

namespace {

// A package directory: model.json beside the kernels and the weights. (Bundles are not read by this runner.)
int modelOpen(const char* path, const char* /*package*/, npudsl_model** out, char* err, std::size_t errSize) {
    const auto manifest = (std::filesystem::path(path) / "model.json").string();
    return npudsl_model_load(manifest.c_str(), out, err, errSize);
}

}  // namespace

RunnerLib::RunnerLib()
    : m_api{&modelOpen,
            &npudsl_model_get_info,
            &npudsl_model_free,
            &npudsl_runner_create,
            &npudsl_runner_free,
            &npudsl_runner_error,
            &npudsl_runner_load_package,
            &npudsl_runner_prepare,
            &npudsl_runner_position,
            &npudsl_runner_can_rewind_to,
            &npudsl_runner_seek,
            &npudsl_runner_fill,
            &npudsl_runner_eval,
            &npudsl_runner_reset} {}

std::shared_ptr<const RunnerLib> RunnerLib::load() {
    static const std::shared_ptr<const RunnerLib> lib(new RunnerLib());
    return lib;
}

}  // namespace intel_npu::dsl
