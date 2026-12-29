// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>

namespace cldnn {
class engine;
}

namespace ov {
class Model;

namespace intel_gpu {

enum class GgufWeightEligibility { NoWeights, Compatibility, NativeCandidate };
inline constexpr char gguf_shuffle_pending[] = "intel_gpu_gguf_shuffle_pending";

GgufWeightEligibility get_gguf_weight_eligibility(const Model& model);
bool has_gguf_moe_candidate(const Model& model);
bool can_execute_native_gguf_weights(const Model& model, bool opencl_fp16, bool required_subgroup_size);
bool lower_native_gguf_weights(const std::shared_ptr<Model>& model,
							   bool shuffle_decode_weights = false,
							   const cldnn::engine* fp16_prefill_engine = nullptr,
							   bool allow_flattened_prefill = false);
void prepare_gguf_weights(const std::shared_ptr<Model>& model);

}  // namespace intel_gpu
}  // namespace ov