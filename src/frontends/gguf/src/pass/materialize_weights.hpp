// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <functional>
#include <vector>

#include "openvino/pass/pass.hpp"
#include "quant/gguf.hpp"

namespace ov::frontend::gguf::pass {

/**
 * @brief Preserves eligible GGUF weights in their original packed format so
 * decoding can be deferred until backend compilation.
 *
 * Before: GGUFConstant -> [weight-only views or concatenation] -> consumers.
 * After: typed GGUF block Constant fragments -> GGUFFileWeight -> consumers.
 * Defers native sources with a supported GGUF block type and quantization
 * layout, a one-dimensional u8 payload, and a rank 1-4 logical shape with no
 * zero extents. Compatible matrix row views and column selections that cover
 * complete aligned quantization groups can be folded into the deferred weight.
 * Concatenated fragments must have the same quantization type and feature width.
 * Ineligible sources materialize eagerly; views that cannot be folded remain
 * ordinary graph operations. The pass also recurses into nested subgraphs.
 */
class PreserveGGUFFileWeights : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("ov::frontend::gguf::pass::PreserveGGUFFileWeights");
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;
};

class MaterializeGGUFWeights : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("ov::frontend::gguf::pass::MaterializeGGUFWeights");
    struct SourceRows {
        GgufWeight source;
        size_t first;
        size_t count;
    };
    using Materializer = std::function<std::shared_ptr<ov::Node>(const std::shared_ptr<ov::Node>&,
                                                                 const std::vector<SourceRows>&,
                                                                 const std::vector<int64_t>&)>;

    explicit MaterializeGGUFWeights(Materializer materializer = {}) : m_materializer(std::move(materializer)) {}
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;

private:
    Materializer m_materializer;
};

}  // namespace ov::frontend::gguf::pass
