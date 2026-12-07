// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <iostream>
#include <numeric>
#include <optional>
#include "test_utils.h"
#include "random_generator.hpp"

#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/reorder.hpp>
#include <intel_gpu/primitives/moe_gemm.hpp>
#include <intel_gpu/primitives/moe_3gemm_fused_compressed.hpp>
#include <intel_gpu/primitives/moe_router_fused.hpp>
#include <intel_gpu/primitives/fully_connected.hpp>
#include "intel_gpu/runtime/internal_properties.hpp"
#include "ov_ops/moe_compressed.hpp"

using namespace cldnn;
using namespace ov::intel_gpu;
using namespace ::tests;

enum class PHASE { PREFILL, UP, DOWN };
struct moe_gemm_test_params {
    PHASE phase;
    size_t num_tokens;
    size_t num_total_experts;
    size_t num_experts_per_token;
    size_t num_actually_used_experts;
    size_t hidden_size;
    size_t out_N;
    bool has_bias;
    cldnn::data_types input_dt = cldnn::data_types::f16;
    cldnn::data_types weight_dt = cldnn::data_types::f16;
    cldnn::data_types scale_dt = cldnn::data_types::f16;
    int32_t scale_group_size;
    bool weight_symmetric_quant;
    bool is_pa;
    bool is_caching_test;
    std::optional<bool> has_batch_dim_override = std::nullopt;
};

template <typename T>
void get_reference(const std::vector<ov::float16>& input,
                   const std::vector<T>& weight,
                   std::vector<ov::float16>& ref_out,
                   const std::vector<int32_t>& experts_ids,
                   const std::vector<int32_t>& input_offset_per_expert,
                   const std::vector<int32_t>& input_tokens_lens,
                   int32_t N,
                   int32_t K,
                   const std::vector<ov::float16>& weight_scale,
                   const std::vector<ov::float16>& weight_zp,
                   int32_t group_size,
                   bool is_weight_compressed,
                   bool is_weight_symmetric_quant,
                   cldnn::data_types weight_dt,
                   const std::vector<ov::float16>& bias) {
    size_t elements_per_byte = (ov::element::Type(weight_dt).bitwidth() == 4) ? 2 : 1;
    auto ld_w = K / elements_per_byte;
    auto ld_in = K;
    auto ld_out = N;
    auto batch = input_offset_per_expert.size();
    auto expert_stride = ld_w * N;
    for (size_t b = 0; b < batch; b++) {
        int32_t expert_id = experts_ids[b];
        auto weight_ptr = &weight[expert_id * expert_stride];
        auto input_ptr = &input[input_offset_per_expert[b] * ld_in];
        auto ref_out_ptr = &ref_out[input_offset_per_expert[b] * ld_out];
        auto cur_m = input_tokens_lens[b];
        for (int j = 0; j < cur_m; j++) {
            for (int n = 0; n < N; n++) {
                auto weight_r = weight_ptr + n * ld_w;
                auto input_r = input_ptr + j * ld_in;
                float acc = 0.0f;
                for (int32_t k = 0; k < K; ++k) {
                    acc += static_cast<float>(weight_r[k]) * static_cast<float>(input_r[k]);
                }
                ref_out_ptr[j * ld_out + n] = static_cast<ov::float16>(acc);
            }
        }
    }
}
template <>
void get_reference(const std::vector<ov::float16>& input,
                   const std::vector<uint8_t>& weight,
                   std::vector<ov::float16>& ref_out,
                   const std::vector<int32_t>& experts_ids,
                   const std::vector<int32_t>& input_offset_per_expert,
                   const std::vector<int32_t>& input_tokens_lens,
                   int32_t N,
                   int32_t K,
                   const std::vector<ov::float16>& weight_scale,
                   const std::vector<ov::float16>& weight_zp,
                   int32_t group_size,
                   bool is_weight_compressed,
                   bool is_weight_symmetric_quant,
                   cldnn::data_types weight_dt,
                   const std::vector<ov::float16>& bias) {
    size_t elements_per_byte = (ov::element::Type(weight_dt).bitwidth() == 4) ? 2 : 1;
    auto ld_w = K / elements_per_byte;
    auto ld_in = K;
    auto ld_out = N;
    auto batch = input_offset_per_expert.size();
    auto expert_stride = ld_w * N;
    int num_scale_groups = K / group_size;
    bool has_bias = bias.size() > 0;
    for (size_t b = 0; b < batch; b++) {
        int32_t expert_id = experts_ids[b];
        auto weight_ptr = &weight[expert_id * expert_stride];
        auto input_ptr = &input[input_offset_per_expert[b] * ld_in];
        auto ref_out_ptr = &ref_out[input_offset_per_expert[b] * ld_out];
        auto cur_m = input_tokens_lens[b];
        for (int j = 0; j < cur_m; j++) {
            for (int n = 0; n < N; n++) {
                auto weight_r = weight_ptr + n * ld_w;
                auto input_r = input_ptr + j * ld_in;
                float acc = 0.0f;
                int scale_group = 0;
                auto bias_val = has_bias ? bias[expert_id * N + n] : ov::float16(0.0f);
                if (is_weight_compressed) {
                    for (size_t k = 0; k < ld_w; k += (group_size / elements_per_byte)) {
                        for (size_t ki = k; ki < k + (group_size / elements_per_byte); ++ki) {
                            // decompress i4
                            if (weight_dt == cldnn::data_types::i4 && is_weight_symmetric_quant) {
                                int8_t q0 = static_cast<int8_t>(weight_r[ki] & 0x0F);
                                int8_t q1 = static_cast<int8_t>(weight_r[ki] >> 4) & 0x0F;
                                if (q0 > 7)
                                    q0 -= 16;
                                if (q1 > 7)
                                    q1 -= 16;
                                float scale = float(weight_scale[expert_id * N * num_scale_groups + n * num_scale_groups + scale_group]);
                                ov::float16 fa0 = ov::float16((float)q0 * (float)scale);
                                ov::float16 fa1 = ov::float16((float)q1 * (float)scale);
                                acc += (float)fa0 * input_r[2 * ki];
                                acc += (float)fa1 * input_r[2 * ki + 1];
                            } else if (weight_dt == cldnn::data_types::u4 && !is_weight_symmetric_quant) {
                                uint8_t q0 = (static_cast<uint8_t>(weight_r[ki]) & 0x0F);
                                uint8_t q1 = (static_cast<uint8_t>(weight_r[ki]) >> 4) & 0x0F;
                                float scale = float(weight_scale[expert_id * N * num_scale_groups + n * num_scale_groups + scale_group]);
                                float zp = float(weight_zp[expert_id * N * num_scale_groups + n * num_scale_groups + scale_group]);
                                float fa0 = (float(q0) - zp) * scale;
                                float fa1 = (float(q1) - zp) * scale;
                                acc += fa0 * input_r[2 * ki];
                                acc += fa1 * input_r[2 * ki + 1];
                            } else {
                                OPENVINO_THROW("Not implemented dt");
                            }
                        }
                        scale_group++;
                    }
                } else {
                    for (int32_t k = 0; k < K; ++k) {
                        acc += static_cast<float>(weight_r[k]) * static_cast<float>(input_r[k]);
                    }
                }
                ref_out_ptr[j * ld_out + n] = static_cast<ov::float16>(acc + bias_val);
            }
        }
    }
}

template <typename T>
struct MoEGemmTest : public ::testing::TestWithParam<T> {
    public:
    random_generator rg;
    cldnn::engine& engine = get_test_engine();

    void SetUp() override {
        rg.set_seed(GET_SUITE_NAME);
    }


    void quantize_4bit(std::vector<ov::float16>& weight_fp,
                       std::vector<uint8_t>& weight_quantized,
                       cldnn::data_types q_dt,
                       size_t B,
                       size_t N,
                       size_t K,
                       int32_t group_size,
                       bool is_symmetric,
                       std::vector<ov::float16>& weight_scale,
                       std::vector<ov::float16>& weight_zp_f16,
                       std::vector<uint8_t>& weight_zp) {
        const size_t K_q = K / 2;
        const size_t num_elements_per_byte = 2;
        const size_t num_scale_groups = K / group_size;

        for (size_t b = 0; b < B; b++) {
            for (size_t n = 0; n < N; n++) {
                size_t group_iter = 0;
                while (group_iter * group_size < K) {
                    ov::float16 amax = std::numeric_limits<ov::float16>::lowest();
                    ov::float16 amin = std::numeric_limits<ov::float16>::max();
                    for (int32_t ki = 0; ki < group_size; ki++) {
                        ov::float16 v = weight_fp[b * N * K + n * K + group_iter * group_size + ki];
                        amax = std::max(amax, v);
                        amin = std::min(amin, v);
                    }
                    if (q_dt == cldnn::data_types::u4) {
                        OPENVINO_ASSERT(!is_symmetric);
                        const uint8_t q_max = 15;
                        const uint8_t q_min = 0;
                        float famax = (float)amax;
                        float famin = (float)amin;
                        float range = famax - famin;
                        if (range <= 1e-5f)
                            range = 1e-2f;
                        float inv_scale = (q_max - q_min) / range;
                        float zp_tmp = (float) (q_min - famin * inv_scale);
                        zp_tmp = std::min(std::max(zp_tmp, float(q_min)), float(q_max));
                        uint8_t q_zp = static_cast<uint8_t>(std::round(zp_tmp));
                        zp_tmp = q_zp; // ensure zp is in valid range after rounding
                        ov::float16 zp = zp_tmp;
                        // quantize asym u4
                        for (size_t ki = 0; ki < group_size / num_elements_per_byte; ki++)  {
                            ov::float16 v0 = weight_fp[(b * N * K) + (n * K) + (group_iter * group_size) + num_elements_per_byte * ki];
                            ov::float16 v1 = weight_fp[(b * N * K) + (n * K) + (group_iter * group_size) + num_elements_per_byte * ki + 1];
                            uint8_t q0 = std::min(std::max((uint8_t)(float(v0) * inv_scale + (float)zp), (uint8_t)0), q_max); // u4
                            uint8_t q1 = std::min(std::max((uint8_t)(float(v1) * inv_scale + (float)zp), (uint8_t)0), q_max); // u4
            
                            uint8_t q0q1 = (q1 << 4) | (q0 & 0x0F);
                            weight_quantized[(b * N * K_q) + (n * K_q) + (group_iter * group_size / num_elements_per_byte) + ki] = uint8_t(q0q1);
                        }
                        ov::float16 scale = 1 / inv_scale;
                        weight_scale[b * N + n * num_scale_groups + group_iter ] = scale;
                        weight_zp_f16[b * N + n * num_scale_groups + group_iter] = zp;
                    } else if (q_dt == cldnn::data_types::i4) {
                        OPENVINO_ASSERT(is_symmetric);
                        const int8_t q_max = 7;
                        const int8_t q_min = -8;
                        float abs_max = std::max(std::abs(float(amax)), std::abs(float(amin)));
                        float inv_scale = (float)q_max / abs_max;
                        // quantize sym i4
                        for (size_t ki = 0; ki < group_size / num_elements_per_byte; ki++) {
                            ov::float16 v0 = weight_fp[(b * N * K) + (n * K) + (group_iter * group_size) + num_elements_per_byte * ki];
                            ov::float16 v1 = weight_fp[(b * N * K) + (n * K) + (group_iter * group_size) + num_elements_per_byte * ki + 1];
                            int8_t q0 = std::min(std::max((int8_t)(std::round(float(v0) * inv_scale)), q_min), q_max);  // u4
                            int8_t q1 = std::min(std::max((int8_t)(std::round(float(v1) * inv_scale)), q_min), q_max);  // u4
                            uint8_t q0q1 = ((uint8_t)q1 << 4) | ((uint8_t)q0 & 0x0F);
                            weight_quantized[b * N * K_q + (n * K_q) + (group_iter * group_size / num_elements_per_byte) + ki] = q0q1;
                        }
                        ov::float16 scale = 1 / inv_scale;
                        weight_scale[b * N * num_scale_groups + n * num_scale_groups + group_iter] = scale;
                    }
                    group_iter++;
                }
            }
        }

        if (q_dt == cldnn::data_types::u4) {
            for (size_t b = 0; b < B; b++) {
                for (size_t g = 0; g < num_scale_groups; g++) {
                    for (size_t n = 0; n < N; n += 2) {
                        size_t idx0 = b * N * num_scale_groups + n * num_scale_groups + g;
                        size_t idx1 = b * N * num_scale_groups + (n + 1) * num_scale_groups + g;
                        uint8_t zp0 = static_cast<uint8_t>(std::round(float(weight_zp_f16[idx0])));
                        uint8_t zp1 = static_cast<uint8_t>(std::round(float(weight_zp_f16[idx1])));
                        uint8_t z0z1 = (zp1 << 4) | (zp0 & 0x0F);
                        weight_zp[(b * N * num_scale_groups + g * N + n) / 2] = uint8_t(z0z1);
                    }
                }
            }
        }
    }

    void transpose_weight_scales(const std::vector<ov::float16>& scales_data, std::vector<ov::float16>& scales_data_transposed, size_t num_total_experts, size_t num_scale_groups, size_t N) {
        for (size_t e = 0; e < num_total_experts; e++) {
            for (size_t n = 0; n < N; n++) {
                for (size_t g = 0; g < num_scale_groups; g++) {
                    scales_data_transposed[e * N * num_scale_groups + g * N + n] = scales_data[e * N * num_scale_groups + n * num_scale_groups + g];
                }
            }
        }
    }

    void create_weight_data_and_topology(T& p, topology& topo, std::vector<ov::float16>& experts_data_f16, std::vector<uint8_t>& experts_data_quant,
                         std::vector<ov::float16>& scales_data, std::vector<ov::float16>& zp_data_f16, std::vector<uint8_t>& zp_data, bool is_weight_compressed) {
        ov::op::internal::MOECompressed::Config moe_config;
        moe_config.top_k = p.num_experts_per_token;
        moe_config.num_expert = p.num_total_experts;
        moe_config.has_batch_dim = p.has_batch_dim_override.value_or(!p.is_pa);
        moe_config.hidden_size = p.hidden_size;
        moe_config.inter_size = p.out_N;
        auto num_scale_groups = p.hidden_size / p.scale_group_size;
        auto input_shape = ov::PartialShape{ov::Dimension::dynamic(), ov::Dimension::dynamic(), ov::Dimension(p.hidden_size)};
        auto input_act_layout = layout{input_shape, p.input_dt, format::bfyx};

        auto experts_shape = num_scale_groups > 1
                                 ? ov::PartialShape{ov::Dimension(p.num_total_experts), ov::Dimension(p.out_N), ov::Dimension(num_scale_groups), ov::Dimension(p.scale_group_size)}
                                 : ov::PartialShape{ov::Dimension(p.num_total_experts), ov::Dimension(p.out_N), ov::Dimension(p.hidden_size)};
        auto experts_f16_layout = layout{experts_shape, data_types::f16, format::bfyx};

        auto experts_ids_shape = ov::PartialShape{ov::Dimension::dynamic()};
        auto experts_ids_layout = layout{experts_ids_shape, data_types::i32, format::bfyx};
   
        auto input_offset_per_expert_shape = ov::PartialShape{ov::Dimension::dynamic()};
        auto input_offset_per_expert_layout = layout{input_offset_per_expert_shape, data_types::i32, format::bfyx};

        auto input_tokens_lens_shape = ov::PartialShape{ov::Dimension::dynamic()};
        auto input_tokens_lens_layout = layout{input_tokens_lens_shape, data_types::i32, format::bfyx};

        auto input_prim = input_layout("input", input_act_layout);
        auto experts_ids_prim = input_layout("experts_ids", experts_ids_layout);
        auto input_offset_per_expert_prim = input_layout("input_offset_per_expert", input_offset_per_expert_layout);
        auto input_tokens_lens_prim = input_layout("input_tokens_lens", input_tokens_lens_layout);

        topo.add(input_prim);
        topo.add(experts_ids_prim);
        topo.add(input_offset_per_expert_prim);
        topo.add(input_tokens_lens_prim);
        // prepare experts weights
        layout experts_layout;
        if (is_weight_compressed) {
            experts_layout = layout{experts_shape, p.weight_dt, format::bfyx};
        } else {
            experts_layout = experts_f16_layout;
        }
        auto experts_mem = engine.allocate_memory(experts_layout);
        experts_data_f16.resize(p.num_total_experts * p.out_N * p.hidden_size);
        auto gen_f16_weight = [&](size_t num_total_experts, size_t expert_out_N, size_t hidden_size) {
            for (size_t e = 0; e < num_total_experts; ++e) {
                for (size_t n = 0; n < expert_out_N; ++n) {
                    for (size_t h = 0; h < hidden_size; ++h) {
                        size_t idx = e * expert_out_N * hidden_size + n * hidden_size + h;
                        experts_data_f16[idx] = static_cast<ov::float16>((e + (n % 3) + (h % 5) + 1) / 10.0f);
                    }
                }
            }
        };
        gen_f16_weight(p.num_total_experts, p.out_N, p.hidden_size);

        if (is_weight_compressed) {
            experts_data_quant.resize(p.num_total_experts * p.hidden_size * p.out_N / 2);
            scales_data.resize(p.num_total_experts * p.out_N * num_scale_groups);
            if (!p.weight_symmetric_quant) {
                zp_data_f16.resize(p.num_total_experts * p.out_N * num_scale_groups);
                zp_data.resize(p.num_total_experts * p.out_N * num_scale_groups / 2);
            }
            quantize_4bit(experts_data_f16, experts_data_quant, p.weight_dt, p.num_total_experts, p.out_N, p.hidden_size, p.scale_group_size, p.weight_symmetric_quant, scales_data, zp_data_f16, zp_data);
            set_values(experts_mem, experts_data_quant);
            // Logical [E, N, G]; physical E×G×N from transpose_weight_scales matches byfx.
            auto scale_shape = num_scale_groups > 1 ? ov::PartialShape{ov::Dimension(p.num_total_experts), ov::Dimension(p.out_N), ov::Dimension(num_scale_groups), ov::Dimension(1)} :
                                                    ov::PartialShape{ov::Dimension(p.num_total_experts), ov::Dimension(p.out_N), ov::Dimension(1)};
            auto scale_format = num_scale_groups > 1 ? format::byfx : format::bfyx;
            auto scale_layout = layout{scale_shape, data_types::f16, scale_format};
            auto scale_mem = engine.allocate_memory(scale_layout);
            std::vector<ov::float16> scales_data_transposed(scales_data.size());
            transpose_weight_scales(scales_data, scales_data_transposed, p.num_total_experts, num_scale_groups, p.out_N);
            set_values(scale_mem, scales_data_transposed);

            auto moe_experts_prim = data("moe_experts", experts_mem);
            auto moe_experts_scale_prim = data("moe_experts_scale", scale_mem);
            topo.add(moe_experts_prim);
            topo.add(moe_experts_scale_prim);
            if (!p.weight_symmetric_quant) {
                // Match scale layout convention: [E, N, G, 1] byfx for grouped quantization.
                auto zp_shape = num_scale_groups > 1 ? ov::PartialShape{ov::Dimension(p.num_total_experts), ov::Dimension(p.out_N), ov::Dimension(num_scale_groups), ov::Dimension(1)} :
                                                       ov::PartialShape{ov::Dimension(p.num_total_experts), ov::Dimension(p.out_N), ov::Dimension(1)};
                auto zp_format = num_scale_groups > 1 ? format::byfx : format::bfyx;
                auto zp_layout = layout{zp_shape, p.weight_dt, zp_format};
                auto zp_mem = engine.allocate_memory(zp_layout);
                set_values(zp_mem, zp_data);
                auto moe_experts_zp_prim = data("moe_experts_zp", zp_mem);
                topo.add(moe_experts_zp_prim);
                std::vector<input_info> inputs = {
                    input_info("input"),
                    input_info("moe_experts"),
                    input_info("experts_ids"),
                    input_info("input_offset_per_expert"),
                    input_info("input_tokens_lens"),
                    input_info("moe_experts_scale"),
                    input_info("moe_experts_zp"),
                };
                auto moe_gemm_prim = moe_gemm("moe_gemm", inputs, moe_config);
                moe_gemm_prim.has_bias = false;
                topo.add(moe_gemm_prim);
            } else {
                std::vector<input_info> inputs = {
                    input_info("input"),
                    input_info("moe_experts"),
                    input_info("experts_ids"),
                    input_info("input_offset_per_expert"),
                    input_info("input_tokens_lens"),
                    input_info("moe_experts_scale"),
                };

                auto moe_gemm_prim = moe_gemm("moe_gemm", inputs, moe_config);
                topo.add(moe_gemm_prim);
            }
        } else {
            set_values(experts_mem, experts_data_f16);
            auto moe_experts_prim = data("moe_experts", experts_mem);
            topo.add(moe_experts_prim);
            std::vector<input_info> inputs = {input_info("input"),
                                              input_info("moe_experts"),
                                              input_info("experts_ids"),
                                              input_info("input_offset_per_expert"),
                                              input_info("input_tokens_lens")};
            auto moe_gemm_prim = moe_gemm("moe_gemm", inputs, moe_config);
            topo.add(moe_gemm_prim);
        }
    }

    void execute(T& p) {
        topology topo;
        std::vector<ov::float16> experts_data_f16;
        std::vector<uint8_t> experts_data_q4;
        std::vector<ov::float16> scales_data;
        std::vector<ov::float16> zp_data_f16;
        std::vector<uint8_t> zp_data;
        std::vector<cldnn::data_types> quant_types = {data_types::i4, data_types::u4, data_types::i8, data_types::u8};
        if (!engine.get_device_info().supports_immad)
            GTEST_SKIP() << "MoE GEMM requires a GPU with IMMAD support";

        bool is_weight_compressed = std::any_of(quant_types.begin(), quant_types.end(), [=](const cldnn::data_types& t) -> bool {
            return t == p.weight_dt;
        });
        create_weight_data_and_topology(p, topo, experts_data_f16, experts_data_q4, scales_data, zp_data_f16, zp_data, is_weight_compressed);
        auto config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        config.set_property(ov::intel_gpu::optimize_data(true));
        cldnn::network::ptr network = get_network(engine, topo, config, get_test_stream_ptr(), p.is_caching_test);
        OPENVINO_ASSERT(network != nullptr, "Failed to create network");

        auto get_input_data = [] (size_t M, size_t K, random_generator& rg) {
            std::vector<ov::float16> input_data(M * K);
            for (size_t m = 0; m < M; ++m) {
                for (size_t k = 0; k < K; ++k) {
                    input_data[m * K + k] = static_cast<ov::float16>((k % 20 + 1.0f) / 10);
                }
            }
            return input_data;
        };

        const auto M = p.phase == PHASE::UP ? p.num_tokens : p.num_tokens * p.num_experts_per_token;
        auto input_data = get_input_data(M, p.hidden_size, rg);
        auto input_data_shape = p.is_pa ? ov::PartialShape{ov::Dimension(M), ov::Dimension(1), ov::Dimension(p.hidden_size)}
                                        : ov::PartialShape{ov::Dimension(1), ov::Dimension(M), ov::Dimension(p.hidden_size)};
        auto input_data_layout = layout{input_data_shape, data_types::f16, format::bfyx};
        auto input_mem = engine.allocate_memory(input_data_layout);
        set_values(input_mem, input_data);

        std::vector<int32_t> experts_ids_data(p.num_actually_used_experts);
        const auto step = p.num_total_experts / p.num_actually_used_experts;
        for (size_t e = 0; e < p.num_actually_used_experts; e++) {
            experts_ids_data[e] = static_cast<int32_t>(e * step);
        }
        auto experts_ids_data_shape = ov::PartialShape{ov::Dimension(static_cast<int64_t>(p.num_actually_used_experts))};
        auto experts_ids_data_layout = layout{experts_ids_data_shape, data_types::i32, format::bfyx};
        auto experts_ids_mem = engine.allocate_memory(experts_ids_data_layout);
        set_values(experts_ids_mem, experts_ids_data);

        std::vector<int32_t> input_offset_per_expert_data_ref(p.num_actually_used_experts);
        std::vector<int32_t> input_offset_per_expert_data(p.num_total_experts);
        std::vector<int32_t> input_tokens_lens(p.num_actually_used_experts);
        const auto avg_len = (M / p.num_actually_used_experts);
        for (size_t e = 0; e < p.num_actually_used_experts; e++) {
            size_t len = (e == p.num_actually_used_experts -1) ? M - (avg_len * e) : avg_len;
            input_tokens_lens[e] = static_cast<int32_t>(len);
            input_offset_per_expert_data_ref[e] = static_cast<int32_t>(e * avg_len);
        }
        std::vector<int32_t> tokens_per_expert(p.num_total_experts, 0);
        for (size_t i = 0; i < p.num_actually_used_experts; i++) {
            tokens_per_expert[experts_ids_data[i]] = input_tokens_lens[i];
        }
        input_offset_per_expert_data[0] = tokens_per_expert[0];
        for (size_t e = 1; e < p.num_total_experts; e++) {
            input_offset_per_expert_data[e] = input_offset_per_expert_data[e - 1] + tokens_per_expert[e];
        }
        auto input_tokens_lens_data_shape = ov::PartialShape{ov::Dimension(static_cast<int64_t>(p.num_actually_used_experts))};
        auto input_tokens_lens_data_layout = layout{input_tokens_lens_data_shape, data_types::i32, format::bfyx};
        auto input_tokens_lens_mem = engine.allocate_memory(input_tokens_lens_data_layout);
        set_values(input_tokens_lens_mem, input_tokens_lens);

        auto input_offset_per_expert_data_shape = ov::PartialShape{ov::Dimension(static_cast<int64_t>(p.num_total_experts))};
        auto input_offset_per_expert_data_layout = layout{input_offset_per_expert_data_shape, data_types::i32, format::bfyx};
        auto input_offset_per_expert_mem = engine.allocate_memory(input_offset_per_expert_data_layout);
        set_values(input_offset_per_expert_mem, input_offset_per_expert_data);

        network->set_input_data("input", input_mem);
        network->set_input_data("experts_ids", experts_ids_mem);
        network->set_input_data("input_offset_per_expert", input_offset_per_expert_mem);
        network->set_input_data("input_tokens_lens", input_tokens_lens_mem);
        auto outputs = network->execute();
        auto output = outputs.at("moe_gemm").get_memory();
        const bool batch_out = (M == 1) ? p.has_batch_dim_override.value_or(!p.is_pa) : !p.is_pa;
        const size_t out_rows = (M == 1) ? p.num_experts_per_token : M;
        const auto expected_out_shape = batch_out
            ? ov::PartialShape{ov::Dimension(1), ov::Dimension(static_cast<int64_t>(out_rows)), ov::Dimension(static_cast<int64_t>(p.out_N))}
            : ov::PartialShape{ov::Dimension(static_cast<int64_t>(out_rows)), ov::Dimension(1), ov::Dimension(static_cast<int64_t>(p.out_N))};
        ASSERT_EQ(output->get_layout().get_partial_shape(), expected_out_shape);
        cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output, get_test_stream());

        std::vector<ov::float16> output_ref(M * p.out_N, 0.0f);
        if (is_weight_compressed) {
            get_reference<uint8_t>(input_data,
                                   experts_data_q4,
                                   output_ref,
                                   experts_ids_data,
                                   input_offset_per_expert_data_ref,
                                   input_tokens_lens,
                                   static_cast<int32_t>(p.out_N),
                                   static_cast<int32_t>(p.hidden_size),
                                   scales_data,
                                   zp_data_f16,
                                   p.scale_group_size,
                                   is_weight_compressed,
                                   p.weight_symmetric_quant,
                                   p.weight_dt,
                                   {});
        } else {
            get_reference<ov::float16>(input_data,
                                   experts_data_f16,
                                   output_ref,
                                   experts_ids_data,
                                   input_offset_per_expert_data_ref,
                                   input_tokens_lens,
                                   static_cast<int32_t>(p.out_N),
                                   static_cast<int32_t>(p.hidden_size),
                                   scales_data,
                                   zp_data_f16,
                                   p.scale_group_size,
                                   is_weight_compressed,
                                   p.weight_symmetric_quant,
                                   p.weight_dt,
                                   {});
        }

        for (size_t i = 0; i < M * p.out_N; i++) {
            auto tolerance = std::max(std::abs(output_ref[i] * 0.01f), 0.1f);
            ASSERT_NEAR(output_ptr[i], output_ref[i], tolerance);
        }
    }
};




class moe_gemm_test : public MoEGemmTest<moe_gemm_test_params> {};
TEST_P(moe_gemm_test, basic) {
    auto p = GetParam();
    execute(p);
}

INSTANTIATE_TEST_SUITE_P(smoke_moe_gemm_token_axis_mismatch,
                         moe_gemm_test,
                         ::testing::Values(
                             moe_gemm_test_params{
                                 PHASE::PREFILL,
                                 static_cast<size_t>(30),
                                 static_cast<size_t>(32),
                                 static_cast<size_t>(2),
                                 static_cast<size_t>(3),
                                 static_cast<size_t>(128),
                                 static_cast<size_t>(64),
                                 false,
                                 cldnn::data_types::f16,
                                 cldnn::data_types::f16,
                                 cldnn::data_types::f16,
                                 -1,
                                 false,
                                 true,
                                 false,
                                 true
                             },
                             moe_gemm_test_params{
                                 PHASE::PREFILL,
                                 static_cast<size_t>(30),
                                 static_cast<size_t>(32),
                                 static_cast<size_t>(2),
                                 static_cast<size_t>(3),
                                 static_cast<size_t>(128),
                                 static_cast<size_t>(64),
                                 false,
                                 cldnn::data_types::f16,
                                 cldnn::data_types::f16,
                                 cldnn::data_types::f16,
                                 -1,
                                 false,
                                 false,
                                 false,
                                 false
                             }));

INSTANTIATE_TEST_SUITE_P(smoke_moe_gemm,
                         moe_gemm_test,
                         ::testing::ValuesIn(std::vector<moe_gemm_test_params>{// f16 / prefill
                                                                               moe_gemm_test_params{
                                                                                   PHASE::PREFILL /*phase*/,
                                                                                   static_cast<size_t>(30),  /*num_tokens*/
                                                                                   static_cast<size_t>(32),  /*num_total_experts*/
                                                                                   static_cast<size_t>(2),   /*num_experts_per_token*/
                                                                                   static_cast<size_t>(3),   /*num_actually_used_experts*/
                                                                                   static_cast<size_t>(128), /*hidden_size*/
                                                                                   static_cast<size_t>(64),  /*out_N*/
                                                                                   false,                    /*has_bias*/
                                                                                   cldnn::data_types::f16,   /*input_dt*/
                                                                                   cldnn::data_types::f16,   /*weight_dt*/
                                                                                   cldnn::data_types::f16,   /*scale_dt*/
                                                                                   -1,                       /*scale_group_size*/
                                                                                   false,                    /*weight_symmetric_quant*/
                                                                                   false,                    /*is_pa*/
                                                                                   true                      /*is_caching_test*/
                                                                               },
                                                                               // f16 / up
                                                                               moe_gemm_test_params{
                                                                                   PHASE::UP /*phase*/,
                                                                                   static_cast<size_t>(1),   /*num_tokens*/
                                                                                   static_cast<size_t>(32),  /*num_total_experts*/
                                                                                   static_cast<size_t>(4),   /*num_experts_per_token*/
                                                                                   static_cast<size_t>(4),   /*num_actually_used_experts*/
                                                                                   static_cast<size_t>(128), /*hidden_size*/
                                                                                   static_cast<size_t>(64),  /*out_N*/
                                                                                   false,                    /*has_bias*/
                                                                                   cldnn::data_types::f16,   /*input_dt*/
                                                                                   cldnn::data_types::f16,   /*weight_dt*/
                                                                                   cldnn::data_types::f16,   /*scale_dt*/
                                                                                   -1,                       /*scale_group_size*/
                                                                                   false,                    /*weight_symmetric_quant*/
                                                                                   false,                    /*is_pa*/
                                                                                   false                     /*is_caching_test*/
                                                                               },
                                                                               // f16 / down
                                                                               moe_gemm_test_params{
                                                                                   PHASE::UP,                /*phase*/
                                                                                   static_cast<size_t>(1),   /*num_tokens*/
                                                                                   static_cast<size_t>(32),  /*num_total_experts*/
                                                                                   static_cast<size_t>(4),   /*num_experts_per_token*/
                                                                                   static_cast<size_t>(4),   /*num_actually_used_experts*/
                                                                                   static_cast<size_t>(128), /*hidden_size*/
                                                                                   static_cast<size_t>(64),  /*out_N*/
                                                                                   false,                    /*has_bias*/
                                                                                   cldnn::data_types::f16,   /*input_dt*/
                                                                                   cldnn::data_types::f16,   /*weight_dt*/
                                                                                   cldnn::data_types::f16,   /*scale_dt*/
                                                                                   -1,                       /*scale_group_size*/
                                                                                   false,                    /*weight_symmetric_quant*/
                                                                                   false,                    /*is_pa*/
                                                                                   true                      /*is_caching_test*/
                                                                               },
                                                                               // i4 / symmetric/ group size 32 / prefill
                                                                               moe_gemm_test_params{
                                                                                   PHASE::PREFILL,           /*phase*/
                                                                                   static_cast<size_t>(32),  /*num_tokens*/
                                                                                   static_cast<size_t>(32),  /*num_total_experts*/
                                                                                   static_cast<size_t>(4),   /*num_experts_per_token*/
                                                                                   static_cast<size_t>(32),   /*num_actually_used_experts*/
                                                                                   static_cast<size_t>(2880), /*hidden_size*/
                                                                                   static_cast<size_t>(2880),  /*out_N*/
                                                                                   false,                    /*has_bias*/
                                                                                   cldnn::data_types::f16,   /*input_dt*/
                                                                                   cldnn::data_types::i4,    /*weight_dt*/
                                                                                   cldnn::data_types::f16,   /*scale_dt*/
                                                                                   32,                       /*scale_group_size*/
                                                                                   true,                     /*weight_symmetric_quant*/
                                                                                   false,                    /*is_pa*/
                                                                                   false,                    /*is_caching_test*/
                                                                               },
                                                                               // i4 / symmetric/ group size 32 / up
                                                                               moe_gemm_test_params{
                                                                                   PHASE::UP,                /*phase*/
                                                                                   static_cast<size_t>(1),   /*num_tokens*/
                                                                                   static_cast<size_t>(32),  /*num_total_experts*/
                                                                                   static_cast<size_t>(4),   /*num_experts_per_token*/
                                                                                   static_cast<size_t>(4),   /*num_actually_used_experts*/
                                                                                   static_cast<size_t>(128), /*hidden_size*/
                                                                                   static_cast<size_t>(64),  /*out_N*/
                                                                                   false,                    /*has_bias*/
                                                                                   cldnn::data_types::f16,   /*input_dt*/
                                                                                   cldnn::data_types::i4,    /*weight_dt*/
                                                                                   cldnn::data_types::f16,   /*scale_dt*/
                                                                                   32,                       /*scale_group_size*/
                                                                                   true,                     /*weight_symmetric_quant*/
                                                                                   false,                    /*is_pa*/
                                                                                   true                      /*is_caching_test*/
                                                                               },
                                                                               // i4 / symmetric/ group size 32 / down
                                                                               moe_gemm_test_params{
                                                                                   PHASE::DOWN,               /*phase*/
                                                                                   static_cast<size_t>(1),    /*num_tokens*/
                                                                                   static_cast<size_t>(32),   /*num_total_experts*/
                                                                                   static_cast<size_t>(4),    /*num_experts_per_token*/
                                                                                   static_cast<size_t>(4),    /*num_actually_used_experts*/
                                                                                   static_cast<size_t>(1280), /*hidden_size*/
                                                                                   static_cast<size_t>(64),   /*out_N*/
                                                                                   false,                     /*has_bias*/
                                                                                   cldnn::data_types::f16,    /*input_dt*/
                                                                                   cldnn::data_types::i4,     /*weight_dt*/
                                                                                   cldnn::data_types::f16,    /*scale_dt*/
                                                                                   32,                        /*scale_group_size*/
                                                                                   true,                      /*weight_symmetric_quant*/
                                                                                   false,                     /*is_pa*/
                                                                                   false                      /*is_caching_test*/
                                                                               },
                                                                               // u4 / asymmetric/ per_token / prefill
                                                                               moe_gemm_test_params{
                                                                                   PHASE::PREFILL,            /*phase*/
                                                                                   static_cast<size_t>(1),    /*num_tokens*/
                                                                                   static_cast<size_t>(32),   /*num_total_experts*/
                                                                                   static_cast<size_t>(4),    /*num_experts_per_token*/
                                                                                   static_cast<size_t>(4),    /*num_actually_used_experts*/
                                                                                   static_cast<size_t>(2880), /*hidden_size*/
                                                                                   static_cast<size_t>(5760), /*out_N*/
                                                                                   false,                     /*has_bias*/
                                                                                   cldnn::data_types::f16,    /*input_dt*/
                                                                                   cldnn::data_types::u4,     /*weight_dt*/
                                                                                   cldnn::data_types::f16,    /*scale_dt*/
                                                                                   2880,                      /*scale_group_size*/
                                                                                   false,                     /*weight_symmetric_quant*/
                                                                                   false,                     /*is_pa*/
                                                                                   true                       /*is_caching_test*/
                                                                               },
                                                                               // u4 / asymmetric/ group size 32 / prefill
                                                                               moe_gemm_test_params{
                                                                                   PHASE::PREFILL,           /*phase*/
                                                                                   static_cast<size_t>(50),  /*num_tokens*/
                                                                                   static_cast<size_t>(32),  /*num_total_experts*/
                                                                                   static_cast<size_t>(2),   /*num_experts_per_token*/
                                                                                   static_cast<size_t>(15),  /*num_actually_used_experts*/
                                                                                   static_cast<size_t>(128), /*hidden_size*/
                                                                                   static_cast<size_t>(64),  /*out_N*/
                                                                                   false,                    /*has_bias*/
                                                                                   cldnn::data_types::f16,   /*input_dt*/
                                                                                   cldnn::data_types::u4,    /*weight_dt*/
                                                                                   cldnn::data_types::f32,   /*scale_dt*/
                                                                                   32,                       /*scale_group_size*/
                                                                                   false,                    /*weight_symmetric_quant*/
                                                                                   false,                    /*is_pa*/
                                                                                   false                     /*is_caching_test*/
                                                                               },
                                                                               // u4 / asymmetric/ group size 32 / up
                                                                               moe_gemm_test_params{
                                                                                   PHASE::UP,                /*phase*/
                                                                                   static_cast<size_t>(1),   /*num_tokens*/
                                                                                   static_cast<size_t>(32),  /*num_total_experts*/
                                                                                   static_cast<size_t>(4),   /*num_experts_per_token*/
                                                                                   static_cast<size_t>(4),   /*num_actually_used_experts*/
                                                                                   static_cast<size_t>(128), /*hidden_size*/
                                                                                   static_cast<size_t>(64),  /*out_N*/
                                                                                   false,                    /*has_bias*/
                                                                                   cldnn::data_types::f16,   /*input_dt*/
                                                                                   cldnn::data_types::u4,    /*weight_dt*/
                                                                                   cldnn::data_types::f32,   /*scale_dt*/
                                                                                   32,                       /*scale_group_size*/
                                                                                   false,                    /*weight_symmetric_quant*/
                                                                                   false,                    /*is_pa*/
                                                                                   true                      /*is_caching_test*/
                                                                               },
                                                                               // u4 / asymmetric/ group size 32 / down
                                                                               moe_gemm_test_params{
                                                                                   PHASE::DOWN,              /*phase*/
                                                                                   static_cast<size_t>(1),   /*num_tokens*/
                                                                                   static_cast<size_t>(32),  /*num_total_experts*/
                                                                                   static_cast<size_t>(4),   /*num_experts_per_token*/
                                                                                   static_cast<size_t>(4),   /*num_actually_used_experts*/
                                                                                   static_cast<size_t>(128), /*hidden_size*/
                                                                                   static_cast<size_t>(64),  /*out_N*/
                                                                                   false,                    /*has_bias*/
                                                                                   cldnn::data_types::f16,   /*input_dt*/
                                                                                   cldnn::data_types::u4,    /*weight_dt*/
                                                                                   cldnn::data_types::f32,   /*scale_dt*/
                                                                                   32,                       /*scale_group_size*/
                                                                                   false,                    /*weight_symmetric_quant*/
                                                                                   false,                    /*is_pa*/
                                                                                   false                     /*is_caching_test*/
                                                                               }}));

// Validates moe_3gemm_fused_compressed grouped_gemm multi-WG GPU routing + push-gather + row_lut scatter_reduce
// against the per_expert_onednn reference across decode <-> prefill dynamic transitions and model caching.
static void run_moe_3gemm_grouped_gpu_routing_check(size_t num_experts,
                                                    size_t top_k,
                                                    size_t hidden_size,
                                                    size_t inter_size,
                                                    size_t group_size,
                                                    bool is_caching_test) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "MoE 3GEMM requires a GPU with IMMAD support";
    }

    const int64_t E = static_cast<int64_t>(num_experts);
    const int64_t H = static_cast<int64_t>(hidden_size);
    const int64_t I = static_cast<int64_t>(inter_size);
    const int64_t G_gu = static_cast<int64_t>(hidden_size / group_size);
    const int64_t G_d = static_cast<int64_t>(inter_size / group_size);
    const int64_t GS = static_cast<int64_t>(group_size);

    auto make_u4_wei = [&](int64_t ofm, int64_t groups, uint8_t seed_bias) {
        auto mem = engine.allocate_memory({data_types::u4, format::bfyx, {E, ofm, GS, groups}});
        std::vector<uint8_t> packed(mem->get_layout().bytes_count());
        for (size_t idx = 0; idx < packed.size(); ++idx) {
            const uint8_t lo = static_cast<uint8_t>((idx + seed_bias) % 7 + 1);
            const uint8_t hi = static_cast<uint8_t>((idx * 3 + seed_bias) % 7 + 1);
            packed[idx] = static_cast<uint8_t>((hi << 4) | (lo & 0x0F));
        }
        set_values(mem, packed);
        get_test_stream().finish();
        return mem;
    };

    auto make_scale = [&](int64_t ofm, int64_t groups, float base_scale) {
        const auto fmt = groups > 1 ? format::byfx : format::bfyx;
        const auto shape = groups > 1 ? ov::PartialShape{E, ofm, groups, 1} : ov::PartialShape{E, ofm, 1};
        auto mem = engine.allocate_memory(layout{shape, data_types::f16, fmt});
        std::vector<ov::float16> vals(static_cast<size_t>(E * ofm * groups));
        for (size_t idx = 0; idx < vals.size(); ++idx) {
            vals[idx] = ov::float16(base_scale * (1.0f + static_cast<float>(idx % 5) * 0.1f));
        }
        set_values(mem, vals);
        get_test_stream().finish();
        return mem;
    };

    auto make_zp = [&](int64_t ofm, int64_t groups) {
        const auto fmt = groups > 1 ? format::byfx : format::bfyx;
        const auto shape = groups > 1 ? ov::PartialShape{E, ofm, groups, 1} : ov::PartialShape{E, ofm, 1};
        auto mem = engine.allocate_memory(layout{shape, data_types::u4, fmt});
        std::vector<uint8_t> vals(mem->get_layout().bytes_count(), 0x44);
        set_values(mem, vals);
        get_test_stream().finish();
        return mem;
    };

    auto build_topo = [&]() {
        auto w0 = make_u4_wei(I, G_gu, 1);
        auto s0 = make_scale(I, G_gu, 0.005f);
        auto z0 = make_zp(I, G_gu);
        auto w1 = make_u4_wei(I, G_gu, 3);
        auto s1 = make_scale(I, G_gu, 0.006f);
        auto z1 = make_zp(I, G_gu);
        auto w2 = make_u4_wei(H, G_d, 5);
        auto s2 = make_scale(H, G_d, 0.004f);
        auto z2 = make_zp(H, G_d);

        topology topo;
        topo.add(input_layout("hidden_states", layout{ov::PartialShape{1, ov::Dimension::dynamic(), H}, data_types::f16, format::bfyx}));
        topo.add(input_layout("routing_weights", layout{ov::PartialShape{1, ov::Dimension::dynamic(), E}, data_types::f16, format::bfyx}));
        topo.add(data("w0", w0), data("s0", s0), data("z0", z0));
        topo.add(data("w1", w1), data("s1", s1), data("z1", z1));
        topo.add(data("w2", w2), data("s2", s2), data("z2", z2));

        MoERouterFused::Config router_cfg;
        router_cfg.num_expert = num_experts;
        router_cfg.top_k = top_k;
        router_cfg.routing_type = MoERouterFused::RoutingType::SOFTMAX;
        topo.add(moe_router_fused("router", {input_info("routing_weights")}, router_cfg));

        MOECompressed::Config moe_cfg;
        moe_cfg.hidden_size = hidden_size;
        moe_cfg.inter_size = inter_size;
        moe_cfg.num_expert = num_experts;
        moe_cfg.top_k = top_k;
        moe_cfg.group_size = group_size;
        moe_cfg.has_batch_dim = true;
        moe_cfg.out_type = data_types::f16;
        moe_cfg.has_zp = true;

        topo.add(moe_3gemm_fused_compressed("moe",
                                            {input_info("hidden_states"),
                                             input_info("router", 0),
                                             input_info("router", 1),
                                             input_info("w0"),
                                             input_info("s0"),
                                             input_info("z0"),
                                             input_info("w1"),
                                             input_info("s1"),
                                             input_info("z1"),
                                             input_info("w2"),
                                             input_info("s2"),
                                             input_info("z2")},
                                            moe_cfg));
        return topo;
    };

    auto cfg_grouped = get_test_default_config(engine);
    cfg_grouped.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    cfg_grouped.set_property(ov::intel_gpu::moe_use_grouped_gemm_prefill(true));

    auto cfg_ref = get_test_default_config(engine);
    cfg_ref.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    cfg_ref.set_property(ov::intel_gpu::moe_use_grouped_gemm_prefill(false));

    auto topo_grouped = build_topo();
    auto topo_ref = build_topo();
    auto net_grouped = get_network(engine, topo_grouped, cfg_grouped, get_test_stream_ptr(), is_caching_test);
    auto net_ref = get_network(engine, topo_ref, cfg_ref, get_test_stream_ptr(), false);

    for (size_t tokens : std::vector<size_t>{1, 130, 1, 290}) {
        std::vector<ov::float16> hs_vals(tokens * hidden_size);
        for (size_t idx = 0; idx < hs_vals.size(); ++idx) {
            hs_vals[idx] = ov::float16(static_cast<float>(static_cast<int>(idx % 31) - 15) * 0.04f);
        }
        std::vector<ov::float16> rw_vals(tokens * num_experts);
        for (size_t t = 0; t < tokens; ++t) {
            for (size_t e = 0; e < num_experts; ++e) {
                // Distinct logits in [0.05, 0.95] so half-precision softmax_topk stays well-conditioned
                // while top_k selection is deterministic without ties (gcd(13, 2^k) == 1).
                const size_t perm = (t * 7 + e * 13) % num_experts;
                const float score = 0.05f + 0.9f * static_cast<float>(perm) / static_cast<float>(num_experts);
                rw_vals[t * num_experts + e] = ov::float16(score);
            }
        }

        const layout hs_layout{ov::PartialShape{1, static_cast<int64_t>(tokens), H}, data_types::f16, format::bfyx};
        const layout rw_layout{ov::PartialShape{1, static_cast<int64_t>(tokens), E}, data_types::f16, format::bfyx};
        auto hs_mem = engine.allocate_memory(hs_layout);
        auto rw_mem = engine.allocate_memory(rw_layout);
        set_values(hs_mem, hs_vals);
        set_values(rw_mem, rw_vals);
        get_test_stream().finish();

        net_grouped->set_input_data("hidden_states", hs_mem);
        net_grouped->set_input_data("routing_weights", rw_mem);
        auto res_grouped = net_grouped->execute().at("moe");
        auto out_grouped = res_grouped.get_memory();

        net_ref->set_input_data("hidden_states", hs_mem);
        net_ref->set_input_data("routing_weights", rw_mem);
        auto res_ref = net_ref->execute().at("moe");
        auto out_ref = res_ref.get_memory();

        cldnn::mem_lock<ov::float16, mem_lock_type::read> ptr_grouped(out_grouped, get_test_stream());
        cldnn::mem_lock<ov::float16, mem_lock_type::read> ptr_ref(out_ref, get_test_stream());
        const size_t elem_count = res_grouped.get_layout().count();
        ASSERT_EQ(elem_count, tokens * hidden_size);
        ASSERT_EQ(res_ref.get_layout().count(), elem_count);
        bool any_nonzero = false;
        for (size_t idx = 0; idx < elem_count; ++idx) {
            const float gv = static_cast<float>(ptr_grouped[idx]);
            const float rv = static_cast<float>(ptr_ref[idx]);
            ASSERT_FALSE(std::isnan(gv)) << "tokens=" << tokens << " idx=" << idx;
            ASSERT_FALSE(std::isnan(rv)) << "tokens=" << tokens << " idx=" << idx;
            ASSERT_FALSE(std::isinf(gv)) << "tokens=" << tokens << " idx=" << idx;
            ASSERT_FALSE(std::isinf(rv)) << "tokens=" << tokens << " idx=" << idx;
            if (gv != 0.0f) {
                any_nonzero = true;
            }
            const float tol = std::max(0.05f, std::abs(rv) * 0.02f);
            ASSERT_NEAR(gv, rv, tol) << "tokens=" << tokens << " idx=" << idx;
        }
        ASSERT_TRUE(any_nonzero) << "tokens=" << tokens;
    }
}

TEST(moe_gemm_3gemm_routing, grouped_gpu_routing_128e_top8_prefill_decode_prefill) {
    run_moe_3gemm_grouped_gpu_routing_check(128, 8, 256, 128, 64, false);
}

TEST(moe_gemm_3gemm_routing, grouped_gpu_routing_gemma4_dims_2816_704_cached) {
    run_moe_3gemm_grouped_gpu_routing_check(16, 8, 2816, 704, 64, true);
}
