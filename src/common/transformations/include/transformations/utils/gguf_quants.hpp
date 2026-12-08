#pragma once

#include <cstddef>
#include <cstdint>

#include "openvino/core/type/float16.hpp"
#include "openvino/runtime/tensor.hpp"

namespace ov::frontend::gguf {

enum GgufTensorType {
    GGUF_TYPE_F32 = 0,
    GGUF_TYPE_F16 = 1,
    GGUF_TYPE_Q4_0 = 2,
    GGUF_TYPE_Q4_1 = 3,
    GGUF_TYPE_Q5_0 = 6,
    GGUF_TYPE_Q5_1 = 7,
    GGUF_TYPE_Q8_0 = 8,
    GGUF_TYPE_Q8_1 = 9,
    GGUF_TYPE_Q2_K = 10,
    GGUF_TYPE_Q3_K = 11,
    GGUF_TYPE_Q4_K = 12,
    GGUF_TYPE_Q5_K = 13,
    GGUF_TYPE_Q6_K = 14,
    GGUF_TYPE_Q8_K = 15,
    GGUF_TYPE_IQ2_XS = 17,
    GGUF_TYPE_IQ3_XXS = 18,
    GGUF_TYPE_IQ3_S = 21,
    GGUF_TYPE_IQ2_S = 22,
    GGUF_TYPE_I8 = 24,
    GGUF_TYPE_I16 = 25,
    GGUF_TYPE_I32 = 26,
    GGUF_TYPE_I64 = 27,
    GGUF_TYPE_F64 = 28,
    GGUF_TYPE_BF16 = 30,
    GGUF_TYPE_MXFP4 = 39,
    GGUF_TYPE_Q1_0 = 41,
    GGUF_TYPE_Q2_0 = 42,
    GGUF_TYPE_PQ2_0 = 142,
    GGUF_TYPE_PTQ1_0 = 143,
    GGUF_TYPE_COUNT,
};

inline element::Type native_file_type(int64_t type) {
    switch (type) {
    case GGUF_TYPE_Q4_K: return element::gguf_q4_k;
    case GGUF_TYPE_Q5_K: return element::gguf_q5_k;
    case GGUF_TYPE_Q6_K: return element::gguf_q6_k;
    case GGUF_TYPE_Q8_0: return element::gguf_q8_0;
    default: return element::dynamic;
    }
}

struct GgufTensor {
    const char* name = nullptr;
    size_t namelen = 0;
    uint32_t type = 0;
    uint32_t ndim = 0;
    uint64_t dim[4] = {1, 1, 1, 1};
    uint64_t offset = 0;
    uint64_t bsize = 0;
    uint64_t num_weights = 0;
    const uint8_t* weights_data = nullptr;
};

enum class LossyWeightApproximation { Q8_0_C_REQUANT, Q4_REQUANT, Q5_K_REQUANT, Q5_K_SYMMETRIC_REQUANT, EXPERT_Q8_0_REQUANT };
struct TypeTraits {
    uint32_t items_per_block;
    uint32_t bytes_per_block;
};
OPENVINO_API TypeTraits type_traits(uint32_t type);
OPENVINO_API void notify_lossy_weight_approximation(LossyWeightApproximation kind);

OPENVINO_API void gguf_fill_sym(const GgufTensor& tensor, Tensor& weights, Tensor& scales);
OPENVINO_API void gguf_fill_asym(const GgufTensor& tensor, Tensor& weights, Tensor& scales, Tensor& zp);
OPENVINO_API void gguf_fill_mxfp4(const GgufTensor& tensor, Tensor& weights, Tensor& scales);
OPENVINO_API void gguf_fill_q2_0(const GgufTensor& tensor, Tensor& weights, Tensor& scales, Tensor& zp);
OPENVINO_API void gguf_fill_q5_k_i8(const GgufTensor& tensor, Tensor& weights, Tensor& scales);
OPENVINO_API void quantize_row_q8_0_c(const float* values, size_t cols, int8_t* weights, float16& scale);
OPENVINO_API bool requantize_q8_0_channelwise_faithful(const GgufTensor& tensor, size_t rows, size_t cols,
                                                       GgufTensorType type, int8_t* weights, float16* scales);
OPENVINO_API void dequant_row_q4_k_f32_for_test(const uint8_t* row, size_t cols, float* values);
OPENVINO_API void dequant_row_q5_k_f32_for_test(const uint8_t* row, size_t cols, float* values);
OPENVINO_API void dequant_row_q6_k_f32_for_test(const uint8_t* row, size_t cols, float* values);

}  // namespace ov::frontend::gguf