// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "dsl/runner_lib.hpp"

#include <cstddef>

#include "openvino/core/except.hpp"
#include "openvino/util/file_util.hpp"
#include "openvino/util/shared_object.hpp"

namespace intel_npu::dsl {

std::shared_ptr<const RunnerLib> RunnerLib::load() {
    const auto libPath = ov::util::make_plugin_library_name(ov::util::get_ov_lib_path(), "npudsl");
    std::shared_ptr<RunnerLib> lib(new RunnerLib());
    try {
        lib->m_lib = ov::util::load_shared_object(libPath);
        const auto getApi = reinterpret_cast<npudsl_get_runner_api_fn>(
            ov::util::get_symbol(lib->m_lib, NPUDSL_GET_RUNNER_API_SYMBOL));
        lib->m_api = getApi();
    } catch (const std::exception& e) {
        OPENVINO_THROW("DSL: cannot load the model runner library ", libPath.string(), ": ", e.what());
    }
    const auto& api = *lib->m_api;
    // model_open (API 7), sessions and the device table (the library was built with NPUDSL_RUNNER_DEVICE_OPS) are what the plugin uses
    constexpr std::size_t needed = offsetof(npudsl_runner_api, model_open) + sizeof(npudsl_runner_api::model_open);
    OPENVINO_ASSERT(api.version >= 1 && api.struct_size >= needed,
                    "DSL: ",
                    libPath.string(),
                    " has an older runner table than the plugin uses");
    OPENVINO_ASSERT(api.runner_version >= 7, "DSL: ", libPath.string(), " is runner API ", api.runner_version, ", the plugin needs 7");
    OPENVINO_ASSERT((api.flags & NPUDSL_RUNNER_API_DEVICE_OPS) != 0,
                    "DSL: ",
                    libPath.string(),
                    " was not built with NPUDSL_RUNNER_DEVICE_OPS: it opens the NPU itself instead of using the plugin's");
    return lib;
}

}  // namespace intel_npu::dsl
