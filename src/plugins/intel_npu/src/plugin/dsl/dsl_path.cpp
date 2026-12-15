// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "dsl/dsl_path.hpp"

#include "dsl/compiled_model.hpp"

namespace intel_npu::dsl {

bool requested(const ov::AnyMap& properties) {
    return properties.count(package_key) != 0;
}

std::shared_ptr<ov::ICompiledModel> compile(const std::shared_ptr<const ov::Model>& model,
                                            const std::shared_ptr<const ov::IPlugin>& plugin,
                                            const ov::AnyMap& properties) {
    return std::make_shared<CompiledModel>(model, plugin, properties);
}

}  // namespace intel_npu::dsl
