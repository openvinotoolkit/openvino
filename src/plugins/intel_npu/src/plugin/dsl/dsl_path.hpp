// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>

#include "openvino/core/model.hpp"
#include "openvino/runtime/iplugin.hpp"

namespace intel_npu::dsl {

// The DSL path of the NPU plugin: a model package (model.json, kernel ELFs and blobs, weights) of the npu_dsl compiler, as a directory or an NPUDSL
// bundle, run by the model runner library (npudsl) on the plugin's own device, as an alternative to NPUW and the NPU compiler. It is selected only
// by the DSL_PACKAGE property; DSL_MODEL names the package of a bundle that holds several.
constexpr const char* package_key = "DSL_PACKAGE";

bool requested(const ov::AnyMap& properties);

std::shared_ptr<ov::ICompiledModel> compile(const std::shared_ptr<const ov::Model>& model,
                                            const std::shared_ptr<const ov::IPlugin>& plugin,
                                            const ov::AnyMap& properties);

}  // namespace intel_npu::dsl
