#pragma once

#include <memory>

namespace ov {
class Model;
namespace intel_gpu {
void prepare_gguf_weights(const std::shared_ptr<Model>& model, bool native_ocl);
}  // namespace intel_gpu
}  // namespace ov