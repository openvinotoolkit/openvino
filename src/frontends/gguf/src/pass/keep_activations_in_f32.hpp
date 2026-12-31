// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/pass.hpp"

namespace ov::frontend::gguf::pass {

// Keeps every floating-point node that depends on a model input out of f16 inference precision,
// for a projector whose `gguf_mmproj` config declares `vision.activation_precision` = `f32`.
// Weight subgraphs are left to the plugin.
class KeepActivationsInF32 : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("ov::frontend::gguf::pass::KeepActivationsInF32");
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;

    static bool requested(const std::shared_ptr<ov::Model>& model);
    static void mark(const std::shared_ptr<ov::Model>& model);
};

}  // namespace ov::frontend::gguf::pass
