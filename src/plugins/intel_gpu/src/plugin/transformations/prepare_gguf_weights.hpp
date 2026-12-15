#pragma once

#include <memory>

namespace ov {
class Model;

namespace intel_gpu {

enum class GgufWeightEligibility { NoWeights, Compatibility, NativeCandidate };

GgufWeightEligibility get_gguf_weight_eligibility(const Model& model);
bool lower_native_gguf_weights(const std::shared_ptr<Model>& model);
void prepare_gguf_weights(const std::shared_ptr<Model>& model);

}  // namespace intel_gpu
}  // namespace ov