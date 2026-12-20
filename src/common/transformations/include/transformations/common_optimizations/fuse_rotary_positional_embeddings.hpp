// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <vector>

#include "openvino/pass/graph_rewrite.hpp"
#include "openvino/pass/matcher_pass.hpp"
#include "openvino/pass/pass.hpp"
#include "transformations_visibility.hpp"

namespace ov {
class Node;

namespace pass {

class TRANSFORMATIONS_API RoPEFusion;
class TRANSFORMATIONS_API RoPEFusionGPTNEOX;
class TRANSFORMATIONS_API RoPEFusionFlux;
class TRANSFORMATIONS_API RoPEFusionGPTJ;
class TRANSFORMATIONS_API RoPEFusionChatGLM;
class TRANSFORMATIONS_API RoPEFusionChatGLMHF;
class TRANSFORMATIONS_API RoPEFusionQwen;
class TRANSFORMATIONS_API RoPEFusionIOSlicing;
class TRANSFORMATIONS_API RoPEFusionPreprocess;
class TRANSFORMATIONS_API RoPEFusionCosSinPreprocess;
class TRANSFORMATIONS_API RoPEShareCosSin;
class TRANSFORMATIONS_API RoPEFusionGPTOSS;
class TRANSFORMATIONS_API RoPEFusionLtxVideo;
class TRANSFORMATIONS_API RoPEFusionCohere;
class TRANSFORMATIONS_API RoPEFusionSliceAssign;
class TRANSFORMATIONS_API RoPEFusionInterleavedGather;

}  // namespace pass
}  // namespace ov

class ov::pass::RoPEFusionGPTNEOX : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("RoPEFusionGPTNEOX");
    RoPEFusionGPTNEOX(int rank);
};

class ov::pass::RoPEFusionFlux : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("RoPEFusionFlux");
    RoPEFusionFlux(bool num_heads_transposed = true);
};

class ov::pass::RoPEFusionGPTJ : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("RoPEFusionGPTJ");
    RoPEFusionGPTJ();
};

class ov::pass::RoPEFusionChatGLM : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("RoPEFusionChatGLM");
    RoPEFusionChatGLM(const bool support_2d_rope = false);
};

class ov::pass::RoPEFusionChatGLMHF : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("RoPEFusionChatGLMHF");
    RoPEFusionChatGLMHF();
};

class ov::pass::RoPEFusionQwen : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("RoPEFusionQwen");
    RoPEFusionQwen();
};

class ov::pass::RoPEFusionIOSlicing : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("RoPEFusionIOSlicing");
    RoPEFusionIOSlicing();
};

class ov::pass::RoPEFusionPreprocess : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("RoPEFusionPreprocess");
    RoPEFusionPreprocess();
};

class ov::pass::RoPEFusionCosSinPreprocess : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("RoPEFusionCosSinPreprocess");
    RoPEFusionCosSinPreprocess();
};

class ov::pass::RoPEShareCosSin : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("RoPEShareCosSin");
    RoPEShareCosSin();

private:
    std::shared_ptr<ov::Node> m_inv_freq;
    std::shared_ptr<ov::Node> m_shared_cos0;
    std::shared_ptr<ov::Node> m_shared_sin0;
    std::vector<std::shared_ptr<ov::Node>> m_shared_inputs{2, nullptr};
};

class ov::pass::RoPEFusionGPTOSS : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("RoPEFusionGPTOSS");
    RoPEFusionGPTOSS();
};

class ov::pass::RoPEFusionLtxVideo : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("RoPEFusionLtxVideo");
    RoPEFusionLtxVideo();
};

class ov::pass::RoPEFusionCohere : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("RoPEFusionCohere");
    RoPEFusionCohere();
};

class ov::pass::RoPEFusionSliceAssign : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("RoPEFusionSliceAssign");
    RoPEFusionSliceAssign();
};

/**
 * @ingroup ov_transformation_common_api
 * @brief Fuses interleaved RoPE whose element pairs are read with Gather:
 *   pairs = Reshape(x, [B, H, L, D/2, 2]), x0 = Gather(pairs, 0, -1), x1 = Gather(pairs, 1, -1)
 *   y0 = x0 * A0 + x1 * A1, y1 = x0 * B0 + x1 * B1 (Add or Subtract, optional scalar factors)
 *   y = Reshape(Concat(Unsqueeze(y0, -1), Unsqueeze(y1, -1)), [B, H, L, D])
 * into RoPE(x, cos, sin) with is_interleaved = true, cos = interleave(A0, B1) and sin = interleave(-A1, B0).
 * RoPEs that use the same tables in one model share the new cos/sin tables.
 */
class ov::pass::RoPEFusionInterleavedGather : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("RoPEFusionInterleavedGather");
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;
};

/**
 * @ingroup ov_transformation_common_api
 * @brief Fuses special sub-graph into an internal Rotary Positional Embedding operation
 */
class ov::pass::RoPEFusion : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("RoPEFusion");
    RoPEFusion(bool support_2d_rope = false);
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;

private:
    bool m_support_2d_rope;
};
