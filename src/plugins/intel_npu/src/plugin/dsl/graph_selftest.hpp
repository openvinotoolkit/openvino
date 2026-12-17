// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

// clang-format off
// iplugin.hpp before icore.hpp: the two include each other and ov::ICore is declared on iplugin's path
#include "openvino/runtime/iplugin.hpp"
#include "openvino/runtime/icore.hpp"
// clang-format on

namespace intel_npu::dsl {

// Spike only (DSL_GRAPH_SELFTEST): launches the generic_compute smoke probe kernel through the graph launch and checks
// its output. Throws "DSL selftest done" when it passes, so compile_model needs no model to return.
void graphSelfTest(ov::ICore* core, const ov::AnyMap& properties);

}  // namespace intel_npu::dsl
