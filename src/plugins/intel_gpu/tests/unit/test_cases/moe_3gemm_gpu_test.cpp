// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/fully_connected.hpp>
#include <intel_gpu/primitives/moe_3gemm_fused_compressed.hpp>
#include <intel_gpu/primitives/moe_router_fused.hpp>
#include <intel_gpu/primitives/reorder.hpp>
#include <intel_gpu/runtime/engine.hpp>
#include <intel_gpu/runtime/kernel_builder.hpp>
#include <intel_gpu/runtime/layout.hpp>
#include <intel_gpu/runtime/memory.hpp>
#ifdef OV_GPU_WITH_OCL_RT
#    include "runtime/ocl/ocl_kernel.hpp"
#endif
#include <iostream>
#include <numeric>
#include <openvino/op/constant.hpp>
#include <openvino/op/gather.hpp>
#include <openvino/op/multiply.hpp>
#include <openvino/op/parameter.hpp>
#include <openvino/op/result.hpp>
#include <openvino/runtime/core.hpp>

#include "../../common/random_generator.hpp"
#include "../test_utils/test_utils.h"
#include "common_test_utils/common_utils.hpp"
#include "moe_3gemm_fused_inst.h"
#include "moe_3gemm_test_data.h"
#include "common_test_utils/common_utils.hpp"
#include "common_test_utils/test_assertions.hpp"

using namespace cldnn;
using namespace ::tests;

// tokens, u4 weights, shared expert, offloaded expert slots (0: resident)
using moe_3gemm_offload_params = std::tuple<size_t, bool, bool, size_t>;

class moe_3gemm_offload_fallback : public ::testing::TestWithParam<moe_3gemm_offload_params> {
protected:
    static constexpr size_t hidden = 128;
    static constexpr size_t experts = 4;
    static constexpr size_t top_k = 2;
    std::filesystem::path weights_path;

    void TearDown() override {
        if (!weights_path.empty()) {
            std::error_code error;
            std::filesystem::remove(weights_path, error);
            EXPECT_FALSE(error) << error.message();
        }
    }

    // Distinct per expert so that a scale or zero point read for another expert changes the result
    static float routed_scale(size_t expert) {
        return static_cast<float>(ov::float16(0.01f * (1.0f + 0.25f * static_cast<float>(expert))));
    }
    static uint8_t routed_zp(size_t expert) {
        return static_cast<uint8_t>(expert % 2);
    }
    static uint8_t routed_weight(size_t expert, size_t projection) {
        return static_cast<uint8_t>(expert + projection + 1);
    }

    // Only the routed weights are streamed from the weights file (partially uploaded constants), scales and zero points stay resident
    topology build_topology(size_t tokens, bool is_u4, bool shared, size_t capacity) {
        auto& engine = get_test_engine();
        auto& stream = get_test_stream();
        const auto weight_type = is_u4 ? data_types::u4 : data_types::u8;
        topology topo;
        topo.add(input_layout("hidden", layout{ov::Shape{1, tokens, hidden}, data_types::f16, format::bfyx}));
        topo.add(input_layout("routing", layout{ov::Shape{1, tokens, top_k}, data_types::f16, format::bfyx}));
        topo.add(input_layout("indices", layout{ov::Shape{1, tokens, top_k}, data_types::i32, format::bfyx}));
        std::vector<input_info> inputs{input_info("hidden"), input_info("routing"), input_info("indices")};

        weights_path = std::filesystem::temp_directory_path() / (ov::test::utils::generateTestFilePrefix() + ".bin");
        std::ofstream file(weights_path, std::ios::binary);
        OPENVINO_ASSERT(file.is_open());
        std::vector<size_t> offsets(moe_3gemm_fused_compressed::serialized_weight_offset_count);
        size_t file_offset = 0;
        const auto pack = [is_u4](uint8_t value) {
            return is_u4 ? static_cast<uint8_t>(value | (value << 4)) : value;
        };
        for (size_t part = 0; part < (shared ? 2U : 1U); ++part) {
            const bool routed = part == 0;
            const size_t count = routed ? experts : 1;
            for (size_t projection = 0; projection < 3; ++projection) {
                for (size_t kind = 0; kind < 3; ++kind) {
                    const auto type = kind == 1 ? data_types::f16 : weight_type;
                    const ov::Shape shape = kind == 0 ? ov::Shape{count, hidden, 1, hidden} : ov::Shape{count, hidden, 1};
                    const layout full_layout{shape, type, format::bfyx};
                    auto full = engine.allocate_memory(full_layout);
                    if (kind == 1) {
                        std::vector<ov::float16> scales(count * hidden);
                        for (size_t e = 0; e < count; ++e) {
                            std::fill_n(scales.begin() + e * hidden, hidden, ov::float16(routed ? routed_scale(e) : 0.01f));
                        }
                        set_values(full, scales);
                    } else {
                        std::vector<uint8_t> bytes(full_layout.bytes_count(), 0);
                        const size_t expert_bytes = bytes.size() / count;
                        for (size_t e = 0; e < count; ++e) {
                            const uint8_t value = kind == 0 ? (routed ? routed_weight(e, projection) : 2) : (routed ? routed_zp(e) : 0);
                            std::fill_n(bytes.begin() + e * expert_bytes, expert_bytes, pack(value));
                        }
                        set_values(full, bytes);
                    }
                    stream.finish();
                    const std::string name = "weight_" + std::to_string(part) + "_" + std::to_string(projection) + "_" + std::to_string(kind);
                    if (routed && kind == 0 && capacity > 0) {
                        offsets[projection] = file_offset;
                        mem_lock<uint8_t, mem_lock_type::read> bytes(full, stream);
                        file.write(reinterpret_cast<const char*>(bytes.data()), full_layout.bytes_count());
                        OPENVINO_ASSERT(file.good());
                        file_offset += full_layout.bytes_count();
                        auto slot_shape = shape;
                        slot_shape[0] = capacity;
                        auto slot = engine.allocate_memory(layout{slot_shape, type, format::bfyx}, engine.get_preferred_memory_allocation_type(), false);
                        topo.add(data(name, engine.reinterpret_buffer(*slot, full_layout), true));
                    } else {
                        topo.add(data(name, full));
                    }
                    inputs.emplace_back(name);
                }
            }
        }
        file.close();
        OPENVINO_ASSERT(!file.fail());
        if (shared) {
            auto scalar = engine.allocate_memory(layout{ov::PartialShape{1, hidden}, data_types::f16, format::bfyx});
            set_values(scalar, std::vector<ov::float16>(hidden, ov::float16(0)));
            topo.add(data("shared_scalar", scalar));
            inputs.emplace_back("shared_scalar");
        }

        MOECompressed::Config config{};
        config.hidden_size = hidden;
        config.inter_size = hidden;
        config.num_expert = experts;
        config.top_k = top_k;
        config.group_size = hidden;
        config.num_shared_expert = shared ? 1 : 0;
        config.has_zp = true;
        config.out_type = data_types::f16;
        topo.add(moe_3gemm_fused_compressed("moe", inputs, config, offsets, weights_path, capacity));
        return topo;
    }

    static ExecutionConfig get_config() {
        auto config = get_test_default_config(get_test_engine());
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        return config;
    }

    // Runs `iterations` steps with experts {0, 1} or {2, 3}, so the slots are reloaded, and checks the outputs
    static void run_and_check(network& net, size_t tokens, bool shared, size_t iterations) {
        auto& engine = get_test_engine();
        auto& stream = net.get_stream();
        auto input = engine.allocate_memory(layout{ov::Shape{1, tokens, hidden}, data_types::f16, format::bfyx});
        auto routing = engine.allocate_memory(layout{ov::Shape{1, tokens, top_k}, data_types::f16, format::bfyx});
        auto indices = engine.allocate_memory(layout{ov::Shape{1, tokens, top_k}, data_types::i32, format::bfyx});
        net.set_input_data("hidden", input);
        net.set_input_data("routing", routing);
        net.set_input_data("indices", indices);
        for (size_t iteration = 0; iteration < iterations; ++iteration) {
            SCOPED_TRACE(iteration);
            const size_t first_expert = iteration % 2 == 1 ? 2 : 0;
            const ov::float16 x(0.1f * static_cast<float>(iteration % 3 + 1));
            set_values(input, std::vector<ov::float16>(tokens * hidden, x));
            std::vector<int32_t> ids(tokens * top_k);
            std::vector<ov::float16> routes(tokens * top_k);
            for (size_t t = 0; t < tokens; ++t) {
                ids[t * top_k] = static_cast<int32_t>(first_expert);
                ids[t * top_k + 1] = static_cast<int32_t>(first_expert + 1);
                routes[t * top_k] = ov::float16(0.25f);
                routes[t * top_k + 1] = ov::float16(0.75f);
            }
            set_values(indices, ids);
            set_values(routing, routes);
            stream.finish();
            const auto outputs = net.execute();
            auto output = outputs.at("moe").get_memory();
            mem_lock<ov::float16, mem_lock_type::read> result(output, stream);
            auto expert_output = [&](float gate_weight, float up_weight, float down_weight, float scale) {
                const float gate = hidden * static_cast<float>(x) * gate_weight * scale;
                const float up = hidden * static_cast<float>(x) * up_weight * scale;
                return hidden * (gate / (1.0f + std::exp(-gate))) * up * down_weight * scale;
            };
            auto routed_output = [&](size_t e) {
                const auto w = [&](size_t projection) {
                    return static_cast<float>(routed_weight(e, projection)) - static_cast<float>(routed_zp(e));
                };
                return expert_output(w(0), w(1), w(2), routed_scale(e));
            };
            float expected = 0.25f * routed_output(first_expert) + 0.75f * routed_output(first_expert + 1);
            if (shared) {
                expected += 0.5f * expert_output(2, 2, 2, static_cast<float>(ov::float16(0.01f)));
            }
            ASSERT_EQ(output->get_layout().count(), tokens * hidden);
            for (size_t i = 0; i < tokens * hidden; ++i) {
                ASSERT_NEAR(static_cast<float>(result[i]), expected, std::abs(expected) * 0.01f + 0.002f) << i;
            }
            mem_lock<ov::float16, mem_lock_type::read> routing_result(routing, stream);
            for (size_t i = 0; i < routes.size(); ++i) {
                EXPECT_EQ(routing_result[i], routes[i]);
            }
        }
    }
};

TEST_P(moe_3gemm_offload_fallback, one_slot_matches_reference) {
    const auto [tokens, is_u4, shared, capacity] = GetParam();
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "No immad support";
    }
    network net(engine, build_topology(tokens, is_u4, shared, capacity), get_config());
    const auto moe_inst = net.get_primitive("moe");
    std::vector<memory::ptr> constant_inputs;
    for (size_t i = 3; i < moe_inst->dependencies().size(); ++i) {
        constant_inputs.push_back(moe_inst->input_memory_ptr(i));
    }

    run_and_check(net, tokens, shared, 3);

    for (size_t i = 3; i < moe_inst->dependencies().size(); ++i) {
        EXPECT_EQ(moe_inst->input_memory_ptr(i), constant_inputs[i - 3]) << "input " << i << " was replaced";
    }
}

class moe_3gemm_offload_streams : public moe_3gemm_offload_fallback {};

// The expert slots are bound to the first network that executes; another network of the program fails explicitly
TEST_F(moe_3gemm_offload_streams, second_network_is_rejected) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "No immad support";
    }
    constexpr size_t tokens = 1;
    auto prog = program::build_program(engine, build_topology(tokens, false, false, 2), get_config());
    network first(prog, 0);
    network second(prog, 1);
    run_and_check(first, tokens, false, 2);
    OV_EXPECT_THROW(run_and_check(second, tokens, false, 1), ov::Exception, ::testing::HasSubstr("supports a single stream only"));
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         moe_3gemm_offload_fallback,
                         ::testing::Combine(::testing::Values(size_t{1}, size_t{2}, size_t{16}, size_t{33}),
                                            ::testing::Bool(),
                                            ::testing::Bool(),
                                            ::testing::Values(size_t{0}, size_t{1}, size_t{2})));

struct Moe3GemmConfig {
    size_t batch_size;
    size_t seq_len;
    size_t hidden_size;
    size_t inter_size;
    size_t num_experts;
    size_t top_k;
    size_t group_size;
    bool is_u4;
    bool is_signed = false;
    bool has_shared_expert = false;
    ov::op::internal::MOE::Activation_type activation_type = ov::op::internal::MOE::Activation_type::SWIGLU;
};

struct Moe3GemmReference {
    Moe3GemmConfig config;
    tests::random_generator& rg;

    Moe3GemmReference(Moe3GemmConfig config, tests::random_generator& rg) : config(config), rg(rg) {}

    std::vector<uint8_t> pack(const std::vector<uint8_t>& unpacked) {
        if (!config.is_u4)
            return unpacked;

        std::vector<uint8_t> packed;
        packed.reserve((unpacked.size() + 1) / 2);
        for (size_t i = 0; i < unpacked.size(); i += 2) {
            uint8_t val1 = unpacked[i] & 0xF;
            uint8_t val2 = (i + 1 < unpacked.size()) ? (unpacked[i + 1] & 0xF) : 0;
            packed.push_back(val1 | (val2 << 4));
        }
        return packed;
    }

    std::tuple<std::vector<uint8_t>, std::vector<ov::float16>, std::vector<uint8_t>> quantize(const std::vector<float>& data,
                                                                                              size_t expert_num,
                                                                                              size_t rows,
                                                                                              size_t cols,
                                                                                              size_t group_size) {
        std::vector<uint8_t> q_data(expert_num * rows * cols);
        std::vector<ov::float16> scales;
        std::vector<uint8_t> zps;

        size_t num_groups_per_row = rows / group_size;
        size_t num_groups = cols * num_groups_per_row;
        float max_range = config.is_u4 ? 7.0f : 255.0f;
        float zp_max_range = config.is_u4 ? 127.0f : 255.0f;

        scales.resize(expert_num * num_groups);
        zps.resize(expert_num * num_groups);

        for (size_t e = 0; e < expert_num; ++e) {
            size_t offset = e * rows * cols;
            for (size_t c = 0; c < cols; ++c) {
                for (size_t g = 0; g < num_groups_per_row; ++g) {
                    float min_val = std::numeric_limits<float>::max();
                    float max_val = std::numeric_limits<float>::lowest();

                    size_t group_start = g * group_size;
                    for (size_t i = 0; i < group_size; ++i) {
                        float val = data[offset + (group_start + i) * cols + c];
                        if (val < min_val)
                            min_val = val;
                        if (val > max_val)
                            max_val = val;
                    }

                    float scale = (max_val - min_val) / max_range;
                    if (scale < 1e-5f)
                        scale = 1e-5f;
                    float zp = -min_val / scale;

                    uint8_t zp_val = static_cast<uint8_t>(std::round(std::max(0.0f, std::min(zp_max_range, zp))));

                    // Scales: [expert_num, num_groups_per_row, cols](Row-Major)
                    scales[e * num_groups + g * cols + c] = static_cast<ov::float16>(scale);
                    // ZPs: [expert_num, num_groups_per_row, cols](Row-Major)
                    zps[e * num_groups + g * cols + c] = zp_val;

                    for (size_t i = 0; i < group_size; ++i) {
                        float val = data[offset + (group_start + i) * cols + c];
                        float q_val = val / scale + zp_val;
                        uint8_t q = static_cast<uint8_t>(std::round(std::max(0.0f, std::min(max_range, q_val))));

                        // Store at [expert_num, cols, row] (Cols-Major)
                        size_t r = group_start + i;
                        q_data[offset + c * rows + r] = q;
                    }
                }
            }
        }
        return {q_data, scales, zps};
    }

    // Quantized-then-dequantized weights differ from the original ones by ~7% RMS for u4 (~0.3% for u8),
    // enough to exceed the tolerance on its own.
    std::vector<float> dequantize(const std::vector<uint8_t>& q_data,
                                  const std::vector<ov::float16>& scales,
                                  const std::vector<uint8_t>& zps,
                                  size_t expert_num,
                                  size_t rows,
                                  size_t cols,
                                  size_t group_size) {
        std::vector<float> out(expert_num * rows * cols);
        size_t num_groups_per_row = rows / group_size;
        size_t num_groups = cols * num_groups_per_row;
        for (size_t e = 0; e < expert_num; ++e) {
            size_t offset = e * rows * cols;
            for (size_t c = 0; c < cols; ++c) {
                for (size_t r = 0; r < rows; ++r) {
                    size_t g = r / group_size;
                    float s = static_cast<float>(scales[e * num_groups + g * cols + c]);
                    float z = static_cast<float>(zps[e * num_groups + g * cols + c]);
                    out[offset + r * cols + c] = (static_cast<float>(q_data[offset + c * rows + r]) - z) * s;
                }
            }
        }
        return out;
    }

    std::tuple<std::vector<uint8_t>, std::vector<ov::float16>> quantize_symmetric(const std::vector<float>& data,
                                                                                  size_t expert_num,
                                                                                  size_t rows,
                                                                                  size_t cols,
                                                                                  size_t group_size) {
        std::vector<uint8_t> q_data(expert_num * rows * cols);
        std::vector<ov::float16> scales;

        size_t num_groups_per_row = rows / group_size;
        size_t num_groups = cols * num_groups_per_row;
        int max_range = config.is_u4 ? 7 : 127;
        int min_range = config.is_u4 ? -8 : -128;

        scales.resize(expert_num * num_groups);

        for (size_t e = 0; e < expert_num; ++e) {
            size_t offset = e * rows * cols;
            for (size_t c = 0; c < cols; ++c) {
                for (size_t g = 0; g < num_groups_per_row; ++g) {
                    float max_abs = 0.0f;
                    size_t group_start = g * group_size;

                    for (size_t i = 0; i < group_size; ++i) {
                        float val = std::abs(data[offset + (group_start + i) * cols + c]);
                        if (val > max_abs)
                            max_abs = val;
                    }

                    float scale = max_abs / static_cast<float>(max_range);
                    if (scale < 1e-5f)
                        scale = 1e-5f;

                    // Scales: [expert_num, num_groups_per_row, cols](Row-Major)
                    scales[e * num_groups + g * cols + c] = static_cast<ov::float16>(scale);

                    for (size_t i = 0; i < group_size; ++i) {
                        float val = data[offset + (group_start + i) * cols + c];
                        float q_val = val / scale;
                        int q = static_cast<int>(std::round(std::max(static_cast<float>(min_range), std::min(static_cast<float>(max_range), q_val))));

                        // Store at [expert_num, cols, row] (Cols-Major) as two's complement
                        size_t r = group_start + i;
                        q_data[offset + c * rows + r] = static_cast<uint8_t>(static_cast<int8_t>(q));
                    }
                }
            }
        }
        return {q_data, scales};
    }

    std::vector<ov::float16> run_reference_softmax(const std::vector<ov::float16>& hidden_states,
                                                   const std::vector<ov::float16>& routing_weights,
                                                   const std::vector<float>& w0_data,
                                                   const std::vector<float>& w1_data,
                                                   const std::vector<float>& w2_data,
                                                   const std::vector<float>& s_gate_data = {},
                                                   const std::vector<float>& s_up_data = {},
                                                   const std::vector<float>& s_down_data = {},
                                                   const std::vector<float>& s_gate_scalar_data = {}) {
        size_t batch_size = config.batch_size;
        size_t seq_len = config.seq_len;
        size_t hidden_size = config.hidden_size;
        size_t inter_size = config.inter_size;
        size_t num_experts = config.num_experts;
        size_t top_k = config.top_k;

        std::vector<ov::float16> output(batch_size * seq_len * hidden_size, 0);

        for (size_t b = 0; b < batch_size; ++b) {
            for (size_t s = 0; s < seq_len; ++s) {
                // Do softmax for routing weights
                std::vector<float> logits(num_experts);
                float max_val = std::numeric_limits<float>::lowest();
                for (size_t e = 0; e < num_experts; ++e) {
                    logits[e] = static_cast<float>(routing_weights[b * seq_len * num_experts + s * num_experts + e]);
                    if (logits[e] > max_val)
                        max_val = logits[e];
                }

                float sum_exp = 0.0f;
                for (size_t e = 0; e < num_experts; ++e) {
                    logits[e] = std::exp(logits[e] - max_val);
                    sum_exp += logits[e];
                }

                // Get routing weights and top-k
                std::vector<std::pair<float, size_t>> expert_weights;
                for (size_t e = 0; e < num_experts; ++e) {
                    expert_weights.push_back({logits[e] / sum_exp, e});
                }
                // Sort descending (tie-break by smaller expert index)
                std::partial_sort(expert_weights.begin(),
                                  expert_weights.begin() + top_k,
                                  expert_weights.end(),
                                  [](const std::pair<float, size_t>& a, const std::pair<float, size_t>& b) {
                                      return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                                  });

                // Normalize top-k weights
                float sum_weights = 0.0f;
                for (size_t k = 0; k < top_k; ++k)
                    sum_weights += expert_weights[k].first;

                std::vector<std::pair<float, size_t>> top_k_normalized(top_k);
                for (size_t k = 0; k < top_k; ++k)
                    top_k_normalized[k] = {expert_weights[k].first / sum_weights, expert_weights[k].second};
                apply_top_k_experts(b, s, hidden_states, w0_data, w1_data, w2_data, top_k_normalized, output);

                // Shared Expert
                if (config.has_shared_expert) {
                    std::vector<float> shared_gate(inter_size);
                    std::vector<float> shared_up(inter_size);
                    float shared_scalar_gate = 0.0f;

                    // Compute scalar gate
                    for (size_t j = 0; j < hidden_size; ++j) {
                        float x = static_cast<float>(hidden_states[b * seq_len * hidden_size + s * hidden_size + j]);
                        shared_scalar_gate += x * s_gate_scalar_data[j];
                    }
                    shared_scalar_gate = 1.0f / (1.0f + std::exp(-shared_scalar_gate));

                    // Compute gate and up
                    for (size_t i = 0; i < inter_size; ++i) {
                        float gate_val = 0.0f;
                        float up_val = 0.0f;
                        for (size_t j = 0; j < hidden_size; ++j) {
                            float x_val = static_cast<float>(hidden_states[b * seq_len * hidden_size + s * hidden_size + j]);
                            gate_val += x_val * s_gate_data[j * inter_size + i];
                            up_val += x_val * s_up_data[j * inter_size + i];
                        }
                        shared_gate[i] = gate_val;
                        shared_up[i] = up_val;
                    }

                    std::vector<float> shared_act(inter_size);
                    for (size_t i = 0; i < inter_size; ++i) {
                        shared_act[i] = eval_gate_act(shared_gate[i]) * shared_up[i];
                    }

                    // Compute out = act @ s_down * scalar_gate
                    for (size_t j = 0; j < hidden_size; ++j) {
                        float out_val = 0.0f;
                        for (size_t i = 0; i < inter_size; ++i) {
                            out_val += shared_act[i] * s_down_data[i * hidden_size + j];
                        }
                        output[b * seq_len * hidden_size + s * hidden_size + j] += static_cast<ov::float16>(out_val * shared_scalar_gate);
                    }
                }
            }
        }
        return output;
    }

    std::vector<ov::float16> run_reference_sigmoid(const std::vector<ov::float16>& hidden_states,
                                                   const std::vector<ov::float16>& routing_logits,
                                                   const std::vector<ov::float16>& routing_bias,
                                                   ov::float16 epsilon,
                                                   const std::vector<float>& w0_data,
                                                   const std::vector<float>& w1_data,
                                                   const std::vector<float>& w2_data) {
        size_t batch_size = config.batch_size;
        size_t seq_len = config.seq_len;
        size_t num_experts = config.num_experts;
        size_t top_k = config.top_k;

        std::vector<ov::float16> output(batch_size * seq_len * config.hidden_size, 0);

        for (size_t b = 0; b < batch_size; ++b) {
            for (size_t s = 0; s < seq_len; ++s) {
                // Apply sigmoid to logits
                std::vector<float> sigmoid_scores(num_experts);
                for (size_t e = 0; e < num_experts; ++e) {
                    float logit = static_cast<float>(routing_logits[b * seq_len * num_experts + s * num_experts + e]);
                    sigmoid_scores[e] = 1.0f / (1.0f + std::exp(-logit));
                }

                // Add bias and select top-k by (sigmoid + bias)
                std::vector<std::pair<float, size_t>> expert_weights;
                for (size_t e = 0; e < num_experts; ++e) {
                    float score = sigmoid_scores[e] + static_cast<float>(routing_bias[e]);
                    expert_weights.push_back({score, e});
                }
                std::partial_sort(expert_weights.begin(),
                                  expert_weights.begin() + top_k,
                                  expert_weights.end(),
                                  [](const std::pair<float, size_t>& a, const std::pair<float, size_t>& b) {
                                      return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                                  });

                // Gather sigmoid scores at top-k indices and normalize
                float sum_weights = 0.0f;
                for (size_t k = 0; k < top_k; ++k)
                    sum_weights += sigmoid_scores[expert_weights[k].second];
                sum_weights += static_cast<float>(epsilon);

                std::vector<std::pair<float, size_t>> top_k_normalized(top_k);
                for (size_t k = 0; k < top_k; ++k)
                    top_k_normalized[k] = {sigmoid_scores[expert_weights[k].second] / sum_weights, expert_weights[k].second};
                apply_top_k_experts(b, s, hidden_states, w0_data, w1_data, w2_data, top_k_normalized, output);
            }
        }
        return output;
    }

private:
    float eval_gate_act(float x) const {
        if (config.activation_type == ov::op::internal::MOE::Activation_type::GEGLU_TANH) {
            return 0.5f * x * (1.0f + std::tanh(0.79788458347320556640625f * x * (1.0f + 0.044715f * x * x)));
        }
        return x / (1.0f + std::exp(-x));
    }

    void apply_top_k_experts(size_t b,
                             size_t s,
                             const std::vector<ov::float16>& hidden_states,
                             const std::vector<float>& w0_data,
                             const std::vector<float>& w1_data,
                             const std::vector<float>& w2_data,
                             const std::vector<std::pair<float, size_t>>& top_k_normalized,
                             std::vector<ov::float16>& output) {
        const size_t hidden_size = config.hidden_size;
        const size_t inter_size = config.inter_size;

        for (const auto& [weight, expert_idx] : top_k_normalized) {
            std::vector<float> gate(inter_size);
            std::vector<float> up(inter_size);

            // Compute gate and up
            for (size_t i = 0; i < inter_size; ++i) {
                float gate_val = 0.0f;
                float up_val = 0.0f;
                for (size_t j = 0; j < hidden_size; ++j) {
                    float x_val = static_cast<float>(hidden_states[b * config.seq_len * hidden_size + s * hidden_size + j]);

                    // w0_data is Row-Major: [num_experts, hidden_size, inter_size]
                    size_t w0_cols = inter_size;
                    size_t w0_r = expert_idx * hidden_size + j;
                    float w0_val = w0_data[w0_r * w0_cols + i];
                    gate_val += x_val * w0_val;

                    // w1_data is Row-Major: [num_experts, hidden_size, inter_size]
                    size_t w1_cols = inter_size;
                    size_t w1_r = expert_idx * hidden_size + j;
                    float w1_val = w1_data[w1_r * w1_cols + i];
                    up_val += x_val * w1_val;
                }
                gate[i] = gate_val;
                up[i] = up_val;
            }

            // Gate activation * up
            std::vector<float> act(inter_size);
            for (size_t i = 0; i < inter_size; ++i) {
                act[i] = eval_gate_act(gate[i]) * up[i];
            }

            // Compute out = act @ w2
            for (size_t j = 0; j < hidden_size; ++j) {
                float out_val = 0.0f;
                for (size_t i = 0; i < inter_size; ++i) {
                    // w2_data is Row-Major: [num_experts, inter_size, hidden_size]
                    size_t w2_cols = hidden_size;
                    size_t w2_r = expert_idx * inter_size + i;
                    float w2_val = w2_data[w2_r * w2_cols + j];
                    out_val += act[i] * w2_val;
                }
                output[b * config.seq_len * hidden_size + s * hidden_size + j] += static_cast<ov::float16>(out_val * weight);
            }
        }
    }
};

struct Moe3GemmTestParams {
    size_t seq_len;
    bool is_u4;
    size_t hidden_size;
    size_t inter_size;
    size_t num_experts;
    size_t top_k;
    size_t group_size;
    bool is_signed = false;
    size_t lru_expert_num = 0;  // > 0: expert weights are offloaded to disk (OFFLOAD_RATIO path)
    size_t executions = 1;      // > 1: execute() again on new inputs of the same shape
};

class moe_3gemm_compressed_gpu_random : public ::testing::TestWithParam<std::tuple<cldnn::MoERouterFused::RoutingType, Moe3GemmTestParams>> {};

TEST_P(moe_3gemm_compressed_gpu_random, moe_accuracy_test_random) {
    const auto& [routing_type, param] = GetParam();
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "No immad support";
    }

    tests::random_generator rg(GET_SUITE_NAME);
    Moe3GemmConfig config;
    config.batch_size = 1;
    config.seq_len = param.seq_len;
    config.hidden_size = param.hidden_size;
    config.inter_size = param.inter_size;
    config.num_experts = param.num_experts;
    config.top_k = param.top_k;
    config.group_size = param.group_size;
    config.is_u4 = param.is_u4;

    Moe3GemmReference ref(config, rg);

    // Generate random data
    auto hidden_states = rg.generate_random_1d<ov::float16>(config.batch_size * config.seq_len * config.hidden_size, -1.0f, 1.0f, 1000);
    auto routing_weights = rg.generate_random_1d<ov::float16>(config.batch_size * config.seq_len * config.num_experts, 0.0f, 1.0f, 1000);

    auto w0_data = rg.generate_random_1d<float>(config.num_experts * config.hidden_size * config.inter_size, -1.0f, 0.0f, 1000);
    auto w1_data = rg.generate_random_1d<float>(config.num_experts * config.hidden_size * config.inter_size, -1.0f, 0.0f, 1000);
    auto w2_data = rg.generate_random_1d<float>(config.num_experts * config.inter_size * config.hidden_size, -1.0f, 0.0f, 1000);
    for (size_t i = 0; i < config.num_experts * config.hidden_size * config.inter_size; ++i) {
        w0_data[i] /= 7.0f;
        w1_data[i] /= 11.0f;
        w2_data[i] /= 7.0f;
    }
    auto [w0_q, w0_scale, w0_zp] = ref.quantize(w0_data, config.num_experts, config.hidden_size, config.inter_size, config.group_size);
    auto [w1_q, w1_scale, w1_zp] = ref.quantize(w1_data, config.num_experts, config.hidden_size, config.inter_size, config.group_size);
    auto [w2_q, w2_scale, w2_zp] = ref.quantize(w2_data, config.num_experts, config.inter_size, config.hidden_size, config.group_size);

    auto w0_qdq = ref.dequantize(w0_q, w0_scale, w0_zp, config.num_experts, config.hidden_size, config.inter_size, config.group_size);
    auto w1_qdq = ref.dequantize(w1_q, w1_scale, w1_zp, config.num_experts, config.hidden_size, config.inter_size, config.group_size);
    auto w2_qdq = ref.dequantize(w2_q, w2_scale, w2_zp, config.num_experts, config.inter_size, config.hidden_size, config.group_size);

    auto w0_q_packed = ref.pack(w0_q);
    auto w0_zp_packed = ref.pack(w0_zp);
    auto w1_q_packed = ref.pack(w1_q);
    auto w1_zp_packed = ref.pack(w1_zp);
    auto w2_q_packed = ref.pack(w2_q);
    auto w2_zp_packed = ref.pack(w2_zp);

    // Create tensors
    auto create_weight_tensor = [&](const std::vector<uint8_t>& values, int64_t b, int64_t f, int64_t y, int64_t x) {
        auto dt = config.is_u4 ? data_types::u4 : data_types::u8;
        auto mem = engine.allocate_memory({dt, format::bfyx, {b, f, y, x}});
        set_values(mem, values);
        get_test_stream().finish();
        return mem;
    };


    auto create_f16_tensor = [&](const std::vector<ov::float16>& values, int64_t b, int64_t f, int64_t y, int64_t x) {
        auto mem = engine.allocate_memory({data_types::f16, format::bfyx, {b, f, y, x}});
        set_values(mem, values);
        get_test_stream().finish();
        return mem;
    };

    auto create_f16_tensor_3d = [&](const std::vector<ov::float16>& values, int64_t d0, int64_t d1, int64_t d2) {
        auto mem = engine.allocate_memory(layout{ov::PartialShape{d0, d1, d2}, data_types::f16, format::bfyx});
        set_values(mem, values);
        get_test_stream().finish();
        return mem;
    };

    auto hidden_states_mem = create_f16_tensor_3d(hidden_states, config.batch_size, config.seq_len, config.hidden_size);
    auto routing_weights_mem = create_f16_tensor_3d(routing_weights, config.batch_size, config.seq_len, config.num_experts);
    auto routing_bias_data = rg.generate_random_1d<ov::float16>(config.num_experts, -0.5f, 0.5f, 1000);
    auto routing_bias_mem = create_f16_tensor(routing_bias_data, 1, 1, 1, config.num_experts);
    ov::float16 routing_eps_val = ov::float16(1e-6f);

    size_t group_num = config.hidden_size / config.group_size;
    size_t group_num2 = config.inter_size / config.group_size;

    // Logical [E, ofm, G]; physical [E, G, ofm] via byfx for G>1, plain bfyx for per-channel.
    auto make_scale = [&](const std::vector<ov::float16>& v, int64_t E, int64_t ofm, int64_t G) {
        auto fmt = G > 1 ? format::byfx : format::bfyx;
        auto shape = G > 1 ? ov::PartialShape{E, ofm, G, 1} : ov::PartialShape{E, ofm, 1};
        auto mem = engine.allocate_memory(layout{shape, data_types::f16, fmt});
        set_values(mem, v);
        get_test_stream().finish();
        return mem;
    };
    auto make_zp = [&](const std::vector<uint8_t>& v, int64_t E, int64_t ofm, int64_t G) {
        auto dt = config.is_u4 ? data_types::u4 : data_types::u8;
        auto fmt = G > 1 ? format::byfx : format::bfyx;
        auto shape = G > 1 ? ov::PartialShape{E, ofm, G, 1} : ov::PartialShape{E, ofm, 1};
        auto mem = engine.allocate_memory(layout{shape, dt, fmt});
        set_values(mem, v);
        get_test_stream().finish();
        return mem;
    };

    auto w0_weight_mem = create_weight_tensor(w0_q_packed, config.num_experts, config.inter_size, config.group_size, group_num);
    auto w0_scale_mem = make_scale(w0_scale, config.num_experts, config.inter_size, group_num);
    auto w0_zp_mem = make_zp(w0_zp_packed, config.num_experts, config.inter_size, group_num);

    auto w1_weight_mem = create_weight_tensor(w1_q_packed, config.num_experts, config.inter_size, config.group_size, group_num);
    auto w1_scale_mem = make_scale(w1_scale, config.num_experts, config.inter_size, group_num);
    auto w1_zp_mem = make_zp(w1_zp_packed, config.num_experts, config.inter_size, group_num);

    auto w2_weight_mem = create_weight_tensor(w2_q_packed, config.num_experts, config.hidden_size, config.group_size, group_num2);
    auto w2_scale_mem = make_scale(w2_scale, config.num_experts, config.hidden_size, group_num2);
    auto w2_zp_mem = make_zp(w2_zp_packed, config.num_experts, config.hidden_size, group_num2);

    // Build topology
    topology topology;
    topology.add(input_layout("hidden_states", hidden_states_mem->get_layout()));
    topology.add(input_layout("routing_weights", routing_weights_mem->get_layout()));
    topology.add(data("w0_weight", w0_weight_mem));
    topology.add(data("w0_scale", w0_scale_mem));
    topology.add(data("w0_zp", w0_zp_mem));
    topology.add(data("w1_weight", w1_weight_mem));
    topology.add(data("w1_scale", w1_scale_mem));
    topology.add(data("w1_zp", w1_zp_mem));
    topology.add(data("w2_weight", w2_weight_mem));
    topology.add(data("w2_scale", w2_scale_mem));
    topology.add(data("w2_zp", w2_zp_mem));

    // Create MoERouterFused primitive
    MoERouterFused::Config router_config;
    router_config.num_expert = config.num_experts;
    router_config.top_k = config.top_k;
    std::vector<input_info> router_inputs{input_info("routing_weights")};
    if (routing_type == cldnn::MoERouterFused::RoutingType::SIGMOID_BIAS) {
        router_config.routing_type = MoERouterFused::RoutingType::SIGMOID_BIAS;
        topology.add(data("routing_bias", routing_bias_mem));
        auto routing_eps_mem = engine.allocate_memory({data_types::f16, format::bfyx, {1, 1, 1, 1}});
        set_values(routing_eps_mem, {routing_eps_val});
        get_test_stream().finish();
        topology.add(data("routing_eps", routing_eps_mem));
        router_inputs.push_back(input_info("routing_bias"));
        router_inputs.push_back(input_info("routing_eps"));
    }
    topology.add(moe_router_fused("router", router_inputs, router_config));

    // Create MOE3GemmFusedCompressed primitive
    cldnn::MOECompressed::Config moe_config;
    moe_config.hidden_size = config.hidden_size;
    moe_config.inter_size = config.inter_size;
    moe_config.num_expert = config.num_experts;
    moe_config.top_k = config.top_k;
    moe_config.group_size = config.group_size;
    moe_config.out_type = data_types::f16;
    moe_config.has_zp = true;

    std::vector<input_info> moe_inputs{input_info("hidden_states"),
                                       input_info("router", 0),  // topk_weights
                                       input_info("router", 1),  // topk_indices
                                       input_info("w0_weight"),
                                       input_info("w0_scale"),
                                       input_info("w0_zp"),
                                       input_info("w1_weight"),
                                       input_info("w1_scale"),
                                       input_info("w1_zp"),
                                       input_info("w2_weight"),
                                       input_info("w2_scale"),
                                       input_info("w2_zp")};

    // Offload: resident slots are refilled from a weights file holding the routed weights (gate/up/down) in plugin order.
    // Scales and zero points are not streamed: they stay resident and the slot copies are made from them.
    // One quantization group per row keeps the file layout identical to the device layout.
    std::vector<size_t> weight_bin_offsets;
    // One file per test process: parallel test runners execute these cases at the same time.
    auto weights_path = std::filesystem::temp_directory_path() / (ov::test::utils::generateTestFilePrefix() + "_moe_3gemm_otd_weights.bin");
    // Declared before the network so it runs after the network has closed the file.
    struct remove_file_on_exit {
        std::filesystem::path path;
        ~remove_file_on_exit() {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    } weights_file_cleanup{param.lru_expert_num > 0 ? weights_path : std::filesystem::path{}};
    if (param.lru_expert_num > 0) {
        ASSERT_TRUE(group_num == 1 && group_num2 == 1);
        std::ofstream ofs(weights_path, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(ofs.is_open()) << "Cannot create temp file: " << weights_path;
        auto append = [&](const void* data, size_t bytes) {
            weight_bin_offsets.push_back(static_cast<size_t>(ofs.tellp()));
            ofs.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
        };
        append(w0_q_packed.data(), w0_q_packed.size());
        append(w1_q_packed.data(), w1_q_packed.size());
        append(w2_q_packed.data(), w2_q_packed.size());
    }

    topology.add(moe_3gemm_fused_compressed("moe_3gemm_fused_compressed",
                                            moe_inputs,
                                            moe_config,
                                            weight_bin_offsets,
                                            param.lru_expert_num > 0 ? weights_path : std::filesystem::path{},
                                            param.lru_expert_num));

    auto net_config = get_test_default_config(engine);
    net_config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network network(engine, topology, net_config);
    network.set_input_data("hidden_states", hidden_states_mem);
    network.set_input_data("routing_weights", routing_weights_mem);

    // When all routed experts fit in the resident slots, the batched GEMV kernels (seq_len <= 32)
    // read remapped slot ids from a host buffer. They may still be running when
    // execute() returns, so the buffer must stay alive. A later call of the same size reuses it.
    const size_t slot_id_bytes = config.seq_len * config.top_k * sizeof(uint32_t);
    const bool fits_resident_slots = config.seq_len * config.top_k <= param.lru_expert_num;
    const bool reads_slot_ids = config.seq_len <= 32;
    const bool checks_slot_ids = param.lru_expert_num > 0 && fits_resident_slots && reads_slot_ids;
    // SigmoidBias routing performs all routing math (sigmoid, bias, normalization) in f16 on the kernel side,
    // while the reference uses f32, leading to slightly larger numerical divergence than Softmax.
    const float base_tolerance = routing_type == cldnn::MoERouterFused::RoutingType::SIGMOID_BIAS ? 0.3f : 0.15f;
    const float tolerance = base_tolerance * (config.hidden_size / 128);

    // Inputs of every call are allocated before the host USM baseline: on an iGPU they are host USM themselves.
    std::vector<std::vector<ov::float16>> run_hidden{hidden_states};
    std::vector<std::vector<ov::float16>> run_routing{routing_weights};
    std::vector<memory::ptr> run_inputs;
    for (size_t run = 1; run < param.executions; ++run) {
        run_hidden.push_back(rg.generate_random_1d<ov::float16>(config.batch_size * config.seq_len * config.hidden_size, -1.0f, 1.0f, 1000));
        run_routing.push_back(rg.generate_random_1d<ov::float16>(config.batch_size * config.seq_len * config.num_experts, 0.0f, 1.0f, 1000));
        run_inputs.push_back(create_f16_tensor_3d(run_hidden.back(), config.batch_size, config.seq_len, config.hidden_size));
        run_inputs.push_back(create_f16_tensor_3d(run_routing.back(), config.batch_size, config.seq_len, config.num_experts));
    }

    const auto usm_host_before = engine.get_used_device_memory(allocation_type::usm_host);
    uint64_t usm_host_after_first = 0;
    for (size_t run = 0; run < param.executions; ++run) {
        if (run > 0) {
            network.set_input_data("hidden_states", run_inputs[2 * (run - 1)]);
            network.set_input_data("routing_weights", run_inputs[2 * (run - 1) + 1]);
        }
        auto outputs = network.execute();
        auto output_prim = outputs.begin()->second.get_memory();
        get_test_stream().flush();
        cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output_prim, get_test_stream());

        if (checks_slot_ids) {
            const auto usm_host_after = engine.get_used_device_memory(allocation_type::usm_host);
            ASSERT_GE(usm_host_after, usm_host_before + slot_id_bytes) << "execute() #" << run + 1;
            if (run == 0) {
                usm_host_after_first = usm_host_after;
            } else {
                ASSERT_EQ(usm_host_after, usm_host_after_first) << "execute() #" << run + 1 << " grew host USM";
            }
        }

        auto ref_output = routing_type == cldnn::MoERouterFused::RoutingType::SIGMOID_BIAS
                              ? ref.run_reference_sigmoid(run_hidden[run], run_routing[run], routing_bias_data, routing_eps_val, w0_qdq, w1_qdq, w2_qdq)
                              : ref.run_reference_softmax(run_hidden[run], run_routing[run], w0_qdq, w1_qdq, w2_qdq);
        for (size_t i = 0; i < ref_output.size(); ++i) {
            ASSERT_NEAR(static_cast<float>(output_ptr[i]), static_cast<float>(ref_output[i]), tolerance) << "execute() #" << run + 1;
        }
    }
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         moe_3gemm_compressed_gpu_random,
                         ::testing::Combine(::testing::Values(cldnn::MoERouterFused::RoutingType::SOFTMAX,
                                                              cldnn::MoERouterFused::RoutingType::SIGMOID_BIAS),
                                            ::testing::Values(Moe3GemmTestParams{1, true, 128, 256, 4, 2, 128},
                                                              Moe3GemmTestParams{16, true, 128, 256, 4, 2, 128},
                                                              Moe3GemmTestParams{1, false, 128, 256, 4, 2, 128},
                                                              Moe3GemmTestParams{16, false, 128, 256, 4, 2, 128},
                                                              Moe3GemmTestParams{1, true, 256, 512, 4, 2, 256},
                                                              Moe3GemmTestParams{1, false, 256, 512, 4, 2, 256},
                                                              Moe3GemmTestParams{1, true, 512, 512, 4, 2, 512},
                                                              Moe3GemmTestParams{1, false, 512, 512, 4, 2, 512},
                                                              Moe3GemmTestParams{33, true, 128, 256, 4, 2, 128},
                                                              Moe3GemmTestParams{33, false, 128, 256, 4, 2, 128},
                                                              Moe3GemmTestParams{48, true, 128, 256, 4, 2, 128},
                                                              Moe3GemmTestParams{48, false, 128, 256, 4, 2, 128})));

// Sub-128 weight quantization group size (e.g. trinity-mini afmoe uses group_size=64
// with SIGMOID_BIAS routing). Limited to SIGMOID_BIAS to mirror real model usage and
// to avoid known accuracy noise of the SOFTMAX path on some platforms.
INSTANTIATE_TEST_SUITE_P(smoke_sub128_group_size,
                         moe_3gemm_compressed_gpu_random,
                         ::testing::Combine(::testing::Values(cldnn::MoERouterFused::RoutingType::SIGMOID_BIAS),
                                            ::testing::Values(Moe3GemmTestParams{1, true, 128, 256, 4, 2, 64},
                                                              Moe3GemmTestParams{16, true, 128, 256, 4, 2, 64},
                                                              Moe3GemmTestParams{1, false, 128, 256, 4, 2, 64},
                                                              Moe3GemmTestParams{1, true, 256, 512, 4, 2, 64},
                                                              Moe3GemmTestParams{1, false, 256, 512, 4, 2, 64})));

// Batched GEMV: MTP/speculative decoding scenarios where token_num is 2-16.
// These small batch sizes exercise the batched GEMV path (exec_batched_gemv)
// which avoids gather/scatter/CPU-sync overhead of the prefill GEMM path.
INSTANTIATE_TEST_SUITE_P(smoke_batched_gemv_mtp,
                         moe_3gemm_compressed_gpu_random,
                         ::testing::Combine(::testing::Values(cldnn::MoERouterFused::RoutingType::SOFTMAX,
                                                              cldnn::MoERouterFused::RoutingType::SIGMOID_BIAS),
                                            ::testing::Values(Moe3GemmTestParams{2, true, 128, 256, 4, 2, 128},
                                                              Moe3GemmTestParams{4, true, 128, 256, 4, 2, 128},
                                                              Moe3GemmTestParams{8, true, 128, 256, 4, 2, 128},
                                                              Moe3GemmTestParams{2, false, 128, 256, 4, 2, 128},
                                                              Moe3GemmTestParams{4, false, 128, 256, 4, 2, 128},
                                                              Moe3GemmTestParams{8, false, 128, 256, 4, 2, 128},
                                                              Moe3GemmTestParams{2, true, 256, 512, 4, 2, 256},
                                                              Moe3GemmTestParams{4, true, 256, 512, 4, 2, 256},
                                                              Moe3GemmTestParams{2, false, 256, 512, 4, 2, 256},
                                                              Moe3GemmTestParams{4, false, 256, 512, 4, 2, 256},
                                                              // Sub-128 group_size batched GEMV coverage.
                                                              Moe3GemmTestParams{2, true, 128, 256, 4, 2, 64},
                                                              Moe3GemmTestParams{2, false, 128, 256, 4, 2, 64})));

// Batched GEMV with a hidden_size that is not a multiple of 1024 (Gemma-4-26B-A4B: 2816).
// The mlp_reduce local size must divide hidden_size; some drivers reject non-uniform work-groups.
INSTANTIATE_TEST_SUITE_P(smoke_batched_gemv_hidden_not_multiple_of_1024,
                         moe_3gemm_compressed_gpu_random,
                         ::testing::Combine(::testing::Values(cldnn::MoERouterFused::RoutingType::SOFTMAX,
                                                              cldnn::MoERouterFused::RoutingType::SIGMOID_BIAS),
                                            ::testing::Values(Moe3GemmTestParams{1, true, 2816, 512, 4, 2, 128},
                                                              Moe3GemmTestParams{2, true, 2816, 512, 4, 2, 128})));

// Expert weights offloaded to disk (OFFLOAD_RATIO) with 4 of 8 experts resident. Two tokens with top-2 routing
// always fit the resident slots, so the batched GEMV kernels run on remapped slot ids; eight tokens can exceed
// them and fall back to the per-expert loop. The fourth case calls execute() twice with new inputs of the same size,
// so the second call's kernels read the slot-id buffer the first call allocated.
INSTANTIATE_TEST_SUITE_P(smoke_batched_gemv_offload,
                         moe_3gemm_compressed_gpu_random,
                         ::testing::Combine(::testing::Values(cldnn::MoERouterFused::RoutingType::SOFTMAX),
                                            ::testing::Values(Moe3GemmTestParams{2, false, 256, 256, 8, 2, 256, false, 4},
                                                              Moe3GemmTestParams{2, true, 256, 256, 8, 2, 256, false, 4},
                                                              Moe3GemmTestParams{8, false, 256, 256, 8, 2, 256, false, 4},
                                                              Moe3GemmTestParams{2, true, 256, 256, 8, 2, 256, false, 4, 2})));

class moe_3gemm_compressed_gpu_u4 : public ::testing::TestWithParam<cldnn::MoERouterFused::RoutingType> {};

class moe_3gemm_compressed_gpu_shared_random : public ::testing::TestWithParam<Moe3GemmTestParams> {};

TEST_P(moe_3gemm_compressed_gpu_shared_random, moe_accuracy_test_shared_expert_random) {
    auto param = GetParam();
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        return;
    }

    tests::random_generator rg(GET_SUITE_NAME);
    Moe3GemmConfig config;
    config.batch_size = 1;
    config.seq_len = param.seq_len;
    config.hidden_size = param.hidden_size;
    config.inter_size = param.inter_size;
    config.num_experts = param.num_experts;
    config.top_k = param.top_k;
    config.group_size = param.group_size;
    config.is_u4 = param.is_u4;
    config.has_shared_expert = true;

    Moe3GemmReference ref(config, rg);

    // Generate random data
    auto hidden_states = rg.generate_random_1d<ov::float16>(config.batch_size * config.seq_len * config.hidden_size, -1.0f, 1.0f, 1000);
    auto routing_weights = rg.generate_random_1d<ov::float16>(config.batch_size * config.seq_len * config.num_experts, 0.0f, 1.0f, 1000);

    auto w0_data = rg.generate_random_1d<float>(config.num_experts * config.hidden_size * config.inter_size, -1.0f, 0.0f, 1000);
    auto w1_data = rg.generate_random_1d<float>(config.num_experts * config.hidden_size * config.inter_size, -1.0f, 0.0f, 1000);
    auto w2_data = rg.generate_random_1d<float>(config.num_experts * config.inter_size * config.hidden_size, -1.0f, 0.0f, 1000);

    // Shared Expert Data
    auto s_gate_data = rg.generate_random_1d<float>(config.hidden_size * config.inter_size, -1.0f, 0.0f, 1000);
    auto s_up_data = rg.generate_random_1d<float>(config.hidden_size * config.inter_size, -1.0f, 0.0f, 1000);    // [hidden, inter]
    auto s_down_data = rg.generate_random_1d<float>(config.inter_size * config.hidden_size, -1.0f, 0.0f, 1000);  // [inter, hidden]
    auto s_gate_scalar_data = rg.generate_random_1d<float>(config.hidden_size, -1.0f, 0.0f, 1000);

    for (size_t i = 0; i < config.num_experts * config.hidden_size * config.inter_size; ++i) {
        w0_data[i] /= 7.0f;
        w1_data[i] /= 11.0f;
        w2_data[i] /= 7.0f;
        if (i < config.hidden_size * config.inter_size) {
            s_gate_data[i] /= 7.0f;
            s_up_data[i] /= 11.0f;
            s_down_data[i] /= 7.0f;
        }
    }

    // Quantize Experts
    auto [w0_q, w0_scale, w0_zp] = ref.quantize(w0_data, config.num_experts, config.hidden_size, config.inter_size, config.group_size);
    auto [w1_q, w1_scale, w1_zp] = ref.quantize(w1_data, config.num_experts, config.hidden_size, config.inter_size, config.group_size);
    auto [w2_q, w2_scale, w2_zp] = ref.quantize(w2_data, config.num_experts, config.inter_size, config.hidden_size, config.group_size);

    // Quantize Shared Experts (Treat as 1 expert)
    auto [s_gate_q, s_gate_scale, s_gate_zp] = ref.quantize(s_gate_data, 1, config.hidden_size, config.inter_size, config.group_size);
    auto [s_up_q, s_up_scale, s_up_zp] = ref.quantize(s_up_data, 1, config.hidden_size, config.inter_size, config.group_size);
    auto [s_down_q, s_down_scale, s_down_zp] = ref.quantize(s_down_data, 1, config.inter_size, config.hidden_size, config.group_size);

    auto w0_q_packed = ref.pack(w0_q);
    auto w0_zp_packed = ref.pack(w0_zp);
    auto w1_q_packed = ref.pack(w1_q);
    auto w1_zp_packed = ref.pack(w1_zp);
    auto w2_q_packed = ref.pack(w2_q);
    auto w2_zp_packed = ref.pack(w2_zp);

    auto s_gate_q_packed = ref.pack(s_gate_q);
    auto s_gate_zp_packed = ref.pack(s_gate_zp);
    auto s_up_q_packed = ref.pack(s_up_q);
    auto s_up_zp_packed = ref.pack(s_up_zp);
    auto s_down_q_packed = ref.pack(s_down_q);
    auto s_down_zp_packed = ref.pack(s_down_zp);

    // Create tensors
    auto create_weight_tensor = [&](const std::vector<uint8_t>& values, int64_t b, int64_t f, int64_t y, int64_t x) {
        auto dt = config.is_u4 ? data_types::u4 : data_types::u8;
        auto mem = engine.allocate_memory({dt, format::bfyx, {b, f, y, x}});
        set_values(mem, values);
        get_test_stream().finish();
        return mem;
    };


    auto create_f16_tensor = [&](const std::vector<ov::float16>& values, int64_t b, int64_t f, int64_t y, int64_t x) {
        auto mem = engine.allocate_memory({data_types::f16, format::bfyx, {b, f, y, x}});
        set_values(mem, values);
        get_test_stream().finish();
        return mem;
    };

    // For Scalar Gate Weights - assuming 1D tensor [hidden_size]
    auto create_scalar_gate_tensor = [&](const std::vector<float>& values) {
        std::vector<ov::float16> fp16_values;
        for (float v : values)
            fp16_values.push_back(static_cast<ov::float16>(v));
        // Shape: [hidden_size]
        auto mem = engine.allocate_memory({data_types::f16, format::bfyx, {1, 1, 1, static_cast<int64_t>(values.size())}});
        set_values(mem, fp16_values);
        get_test_stream().finish();
        return mem;
    };

    auto hidden_states_mem = create_f16_tensor(hidden_states, config.batch_size, config.seq_len, config.hidden_size, 1);
    auto routing_weights_mem = create_f16_tensor(routing_weights, config.batch_size, config.seq_len, config.num_experts, 1);

    size_t group_num = config.hidden_size / config.group_size;
    size_t group_num2 = config.inter_size / config.group_size;

    // Expert Weights
    // Logical [E, ofm, G]; physical [E, G, ofm] via byfx for G>1, plain bfyx for per-channel.
    auto make_scale = [&](const std::vector<ov::float16>& v, int64_t E, int64_t ofm, int64_t G) {
        auto fmt = G > 1 ? format::byfx : format::bfyx;
        auto shape = G > 1 ? ov::PartialShape{E, ofm, G, 1} : ov::PartialShape{E, ofm, 1};
        auto mem = engine.allocate_memory(layout{shape, data_types::f16, fmt});
        set_values(mem, v);
        get_test_stream().finish();
        return mem;
    };
    auto make_zp = [&](const std::vector<uint8_t>& v, int64_t E, int64_t ofm, int64_t G) {
        auto dt = config.is_u4 ? data_types::u4 : data_types::u8;
        auto fmt = G > 1 ? format::byfx : format::bfyx;
        auto shape = G > 1 ? ov::PartialShape{E, ofm, G, 1} : ov::PartialShape{E, ofm, 1};
        auto mem = engine.allocate_memory(layout{shape, dt, fmt});
        set_values(mem, v);
        get_test_stream().finish();
        return mem;
    };

    auto w0_weight_mem = create_weight_tensor(w0_q_packed, config.num_experts, config.inter_size, config.group_size, group_num);
    auto w0_scale_mem = make_scale(w0_scale, config.num_experts, config.inter_size, group_num);
    auto w0_zp_mem = make_zp(w0_zp_packed, config.num_experts, config.inter_size, group_num);

    auto w1_weight_mem = create_weight_tensor(w1_q_packed, config.num_experts, config.inter_size, config.group_size, group_num);
    auto w1_scale_mem = make_scale(w1_scale, config.num_experts, config.inter_size, group_num);
    auto w1_zp_mem = make_zp(w1_zp_packed, config.num_experts, config.inter_size, group_num);

    auto w2_weight_mem = create_weight_tensor(w2_q_packed, config.num_experts, config.hidden_size, config.group_size, group_num2);
    auto w2_scale_mem = make_scale(w2_scale, config.num_experts, config.hidden_size, group_num2);
    auto w2_zp_mem = make_zp(w2_zp_packed, config.num_experts, config.hidden_size, group_num2);

    // Shared Expert Weights (num_experts = 1)
    auto s_gate_weight_mem = create_weight_tensor(s_gate_q_packed, 1, config.inter_size, config.group_size, group_num);
    auto s_gate_scale_mem = make_scale(s_gate_scale, 1, config.inter_size, group_num);
    auto s_gate_zp_mem = make_zp(s_gate_zp_packed, 1, config.inter_size, group_num);

    auto s_up_weight_mem = create_weight_tensor(s_up_q_packed, 1, config.inter_size, config.group_size, group_num);
    auto s_up_scale_mem = make_scale(s_up_scale, 1, config.inter_size, group_num);
    auto s_up_zp_mem = make_zp(s_up_zp_packed, 1, config.inter_size, group_num);

    auto s_down_weight_mem = create_weight_tensor(s_down_q_packed, 1, config.hidden_size, config.group_size, group_num2);
    auto s_down_scale_mem = make_scale(s_down_scale, 1, config.hidden_size, group_num2);
    auto s_down_zp_mem = make_zp(s_down_zp_packed, 1, config.hidden_size, group_num2);

    auto s_gate_scalar_mem = create_scalar_gate_tensor(s_gate_scalar_data);

    // Build topology
    topology topology;
    topology.add(input_layout("hidden_states", hidden_states_mem->get_layout()));
    topology.add(input_layout("routing_weights", routing_weights_mem->get_layout()));

    topology.add(data("w0_weight", w0_weight_mem));
    topology.add(data("w0_scale", w0_scale_mem));
    topology.add(data("w0_zp", w0_zp_mem));
    topology.add(data("w1_weight", w1_weight_mem));
    topology.add(data("w1_scale", w1_scale_mem));
    topology.add(data("w1_zp", w1_zp_mem));
    topology.add(data("w2_weight", w2_weight_mem));
    topology.add(data("w2_scale", w2_scale_mem));
    topology.add(data("w2_zp", w2_zp_mem));

    // Add shared inputs
    topology.add(data("s_gate_weight", s_gate_weight_mem));
    topology.add(data("s_gate_scale", s_gate_scale_mem));
    topology.add(data("s_gate_zp", s_gate_zp_mem));
    topology.add(data("s_up_weight", s_up_weight_mem));
    topology.add(data("s_up_scale", s_up_scale_mem));
    topology.add(data("s_up_zp", s_up_zp_mem));
    topology.add(data("s_down_weight", s_down_weight_mem));
    topology.add(data("s_down_scale", s_down_scale_mem));
    topology.add(data("s_down_zp", s_down_zp_mem));
    topology.add(data("s_gate_scalar", s_gate_scalar_mem));

    // Create MoERouterFused primitive (softmax for shared expert tests)
    MoERouterFused::Config router_config;
    router_config.num_expert = config.num_experts;
    router_config.top_k = config.top_k;
    router_config.routing_type = MoERouterFused::RoutingType::SOFTMAX;
    topology.add(moe_router_fused("router", {input_info("routing_weights")}, router_config));

    cldnn::MOECompressed::Config moe_config;
    moe_config.hidden_size = config.hidden_size;
    moe_config.inter_size = config.inter_size;
    moe_config.num_expert = config.num_experts;
    moe_config.top_k = config.top_k;
    moe_config.group_size = config.group_size;
    moe_config.out_type = data_types::f16;
    moe_config.num_shared_expert = 1;
    moe_config.has_zp = true;

    // Create Primitive with new input layout
    topology.add(moe_3gemm_fused_compressed("moe_3gemm_fused_compressed",
                                            {input_info("hidden_states"),
                                             input_info("router", 0),  // topk_weights
                                             input_info("router", 1),  // topk_indices
                                             input_info("w0_weight"),
                                             input_info("w0_scale"),
                                             input_info("w0_zp"),
                                             input_info("w1_weight"),
                                             input_info("w1_scale"),
                                             input_info("w1_zp"),
                                             input_info("w2_weight"),
                                             input_info("w2_scale"),
                                             input_info("w2_zp"),
                                             // Shared Expert Inputs (indices 12-21)
                                             input_info("s_gate_weight"),
                                             input_info("s_gate_scale"),
                                             input_info("s_gate_zp"),
                                             input_info("s_up_weight"),
                                             input_info("s_up_scale"),
                                             input_info("s_up_zp"),
                                             input_info("s_down_weight"),
                                             input_info("s_down_scale"),
                                             input_info("s_down_zp"),
                                             input_info("s_gate_scalar")},
                                            moe_config));

    auto net_config = get_test_default_config(engine);
    net_config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network network(engine, topology, net_config);
    network.set_input_data("hidden_states", hidden_states_mem);
    network.set_input_data("routing_weights", routing_weights_mem);

    auto outputs = network.execute();
    auto output_prim = outputs.begin()->second.get_memory();
    get_test_stream().flush();
    cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output_prim, get_test_stream());

    auto ref_output =
        ref.run_reference_softmax(hidden_states, routing_weights, w0_data, w1_data, w2_data, s_gate_data, s_up_data, s_down_data, s_gate_scalar_data);

    // Check accuracy
    const float tolerance = 0.5f * (config.hidden_size / 128);
    for (size_t i = 0; i < ref_output.size(); ++i) {
        EXPECT_NEAR(static_cast<float>(output_ptr[i]), static_cast<float>(ref_output[i]), tolerance);
    }
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         moe_3gemm_compressed_gpu_shared_random,
                         ::testing::Values(Moe3GemmTestParams{1, true, 128, 256, 4, 2, 128},
                                           Moe3GemmTestParams{16, true, 128, 256, 4, 2, 128},
                                           Moe3GemmTestParams{1, false, 128, 256, 4, 2, 128},
                                           Moe3GemmTestParams{16, false, 128, 256, 4, 2, 128},
                                           Moe3GemmTestParams{1, true, 256, 512, 4, 2, 256},
                                           Moe3GemmTestParams{1, false, 256, 512, 4, 2, 256},
                                           Moe3GemmTestParams{1, true, 512, 512, 4, 2, 512},
                                           Moe3GemmTestParams{1, false, 512, 512, 4, 2, 512},
                                           // Sub-128 group_size (trinity-mini afmoe shape).
                                           Moe3GemmTestParams{1, true, 128, 256, 4, 2, 64},
                                           Moe3GemmTestParams{1, false, 128, 256, 4, 2, 64},
                                           Moe3GemmTestParams{1, true, 256, 512, 4, 2, 64}));

// Batched GEMV with shared expert: MTP/speculative decoding scenarios with shared expert enabled.
// Exercises the batched GEMV path with EXPERTS_PER_TOKEN = MAX_TOPK + 1.
INSTANTIATE_TEST_SUITE_P(smoke_batched_gemv_mtp_shared,
                         moe_3gemm_compressed_gpu_shared_random,
                         ::testing::Values(Moe3GemmTestParams{2, true, 128, 256, 4, 2, 128},
                                           Moe3GemmTestParams{4, true, 128, 256, 4, 2, 128},
                                           Moe3GemmTestParams{8, true, 128, 256, 4, 2, 128},
                                           Moe3GemmTestParams{2, false, 128, 256, 4, 2, 128},
                                           Moe3GemmTestParams{4, false, 128, 256, 4, 2, 128},
                                           Moe3GemmTestParams{8, false, 128, 256, 4, 2, 128},
                                           Moe3GemmTestParams{2, true, 256, 512, 4, 2, 256},
                                           Moe3GemmTestParams{4, true, 256, 512, 4, 2, 256},
                                           Moe3GemmTestParams{2, false, 256, 512, 4, 2, 256},
                                           Moe3GemmTestParams{4, false, 256, 512, 4, 2, 256},
                                           // Sub-128 group_size batched GEMV coverage.
                                           Moe3GemmTestParams{2, true, 128, 256, 4, 2, 64},
                                           Moe3GemmTestParams{2, false, 128, 256, 4, 2, 64}));

// Shared-expert variant of smoke_batched_gemv_hidden_not_multiple_of_1024 (REDUCE_COUNT = MAX_TOPK + 1).
INSTANTIATE_TEST_SUITE_P(smoke_batched_gemv_hidden_not_multiple_of_1024_shared,
                         moe_3gemm_compressed_gpu_shared_random,
                         ::testing::Values(Moe3GemmTestParams{1, true, 2816, 512, 4, 2, 128},
                                           Moe3GemmTestParams{2, true, 2816, 512, 4, 2, 128}));

TEST_P(moe_3gemm_compressed_gpu_u4, moe_accuracy_test_u4) {
    auto routing_type = GetParam();
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "No immad support";
    }

    const size_t batch_size = 1;
    const size_t seq_len = 1;
    const size_t hidden_size = 128;
    const size_t inter_size = 128;
    const size_t num_experts = 4;
    const size_t top_k = 2;
    const size_t group_size = 128;
    const size_t group_num = hidden_size / group_size;
    const size_t group_num2 = inter_size / group_size;

    auto create_u4_tensor = [&](const std::vector<uint8_t>& values, int64_t b, int64_t f, int64_t y, int64_t x) {
        auto mem = engine.allocate_memory({data_types::u4, format::bfyx, {b, f, y, x}});
        set_values(mem, values);
        get_test_stream().finish();
        return mem;
    };

    auto create_f16_tensor = [&](const std::vector<ov::float16>& values, int64_t b, int64_t f, int64_t y, int64_t x) {
        auto mem = engine.allocate_memory({data_types::f16, format::bfyx, {b, f, y, x}});
        set_values(mem, values);
        get_test_stream().finish();
        return mem;
    };

    auto create_f16_tensor_3d = [&](const std::vector<ov::float16>& values, int64_t d0, int64_t d1, int64_t d2) {
        auto mem = engine.allocate_memory(layout{ov::PartialShape{d0, d1, d2}, data_types::f16, format::bfyx});
        set_values(mem, values);
        get_test_stream().finish();
        return mem;
    };

    auto hidden_states = create_f16_tensor_3d(hidden_states_data, batch_size, seq_len, hidden_size);

    // Input 1: routing_weights [batch_size, seq_len, num_experts]
    auto routing_weights = create_f16_tensor_3d(router_weights_data, batch_size, seq_len, num_experts);
    auto routing_bias = create_f16_tensor(routing_bias_data, 1, 1, 1, num_experts);

    // Input 3: w0_weight [num_experts, inter_size, group_num, group_size]
    auto w0_weight = create_u4_tensor(w0_weights_data, num_experts, inter_size, group_num, group_size);

    // Input 4: w0_scale [num_experts, inter_size, group_num, 1]
    auto w0_scale = create_f16_tensor(w0_scale_data, num_experts, inter_size, group_num, 1);

    // Input 5: w0_zp [num_experts, inter_size, group_num, 1]
    auto w0_zp = create_u4_tensor(w0_zp_data, num_experts, inter_size, group_num, 1);

    // Input 6: w1_weight [num_experts, inter_size, group_num, group_size]
    auto w1_weight = create_u4_tensor(w1_weights_data, num_experts, inter_size, group_num, group_size);

    // Input 7: w1_scale [num_experts, inter_size, group_num, 1]
    auto w1_scale = create_f16_tensor(w1_scale_data, num_experts, inter_size, group_num, 1);
    // Input 8: w1_zp [num_experts, inter_size, group_num, 1]
    auto w1_zp = create_u4_tensor(w1_zp_data, num_experts, inter_size, group_num, 1);

    // Input 9: w2_weight [num_experts, hidden_size, group_num, group_size]
    auto w2_weight = create_u4_tensor(w2_weights_data, num_experts, hidden_size, group_num2, group_size);

    // Input 10: w2_scale [num_experts, hidden_size, group_num, 1]
    auto w2_scale = create_f16_tensor(w2_scale_data, num_experts, hidden_size, group_num2, 1);
    // Input 11: w2_zp [num_experts, hidden_size, group_num, 1]
    auto w2_zp = create_u4_tensor(w2_zp_data, num_experts, hidden_size, group_num2, 1);

    // Build topology
    topology topology;

    // Add input layouts
    topology.add(input_layout("hidden_states", hidden_states->get_layout()));
    topology.add(input_layout("routing_weights", routing_weights->get_layout()));

    // Add weight data
    topology.add(data("w0_weight", w0_weight));
    topology.add(data("w0_scale", w0_scale));
    topology.add(data("w0_zp", w0_zp));
    topology.add(data("w1_weight", w1_weight));
    topology.add(data("w1_scale", w1_scale));
    topology.add(data("w1_zp", w1_zp));
    topology.add(data("w2_weight", w2_weight));
    topology.add(data("w2_scale", w2_scale));
    topology.add(data("w2_zp", w2_zp));

    // Create MOE3GemmFusedCompressed config
    cldnn::MOECompressed::Config config;
    config.hidden_size = hidden_size;
    config.inter_size = inter_size;
    config.num_expert = num_experts;
    config.top_k = top_k;
    config.group_size = group_size;
    config.out_type = data_types::f16;
    config.has_zp = true;

    // Create MoERouterFused primitive
    MoERouterFused::Config router_config;
    router_config.num_expert = num_experts;
    router_config.top_k = top_k;
    std::vector<input_info> router_inputs{input_info("routing_weights")};
    if (routing_type == cldnn::MoERouterFused::RoutingType::SIGMOID_BIAS) {
        router_config.routing_type = MoERouterFused::RoutingType::SIGMOID_BIAS;
        topology.add(data("routing_bias", routing_bias));
        auto routing_eps_mem = engine.allocate_memory({data_types::f16, format::bfyx, {1, 1, 1, 1}});
        set_values(routing_eps_mem, {ov::float16(1e-6f)});
        get_test_stream().finish();
        topology.add(data("routing_eps", routing_eps_mem));
        router_inputs.push_back(input_info("routing_bias"));
        router_inputs.push_back(input_info("routing_eps"));
    }
    topology.add(moe_router_fused("router", router_inputs, router_config));

    std::vector<input_info> moe_inputs{input_info("hidden_states"),
                                       input_info("router", 0),  // topk_weights
                                       input_info("router", 1),  // topk_indices
                                       input_info("w0_weight"),
                                       input_info("w0_scale"),
                                       input_info("w0_zp"),
                                       input_info("w1_weight"),
                                       input_info("w1_scale"),
                                       input_info("w1_zp"),
                                       input_info("w2_weight"),
                                       input_info("w2_scale"),
                                       input_info("w2_zp")};

    // Create MOECompressed primitive
    topology.add(moe_3gemm_fused_compressed("moe_3gemm_fused_compressed", moe_inputs, config));

    // Create and execute network
    auto net_config = get_test_default_config(engine);
    net_config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network network(engine, topology, net_config);
    network.set_input_data("hidden_states", hidden_states);
    network.set_input_data("routing_weights", routing_weights);

    // Verify output shape should be [batch_size, seq_len, hidden_size]
    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "moe_3gemm_fused_compressed");

    auto output_prim = outputs.begin()->second.get_memory();
    get_test_stream().flush();
    cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output_prim, get_test_stream());

    auto output_layout = output_prim->get_layout();
    EXPECT_EQ(output_layout.batch(), batch_size);
    EXPECT_EQ(output_layout.feature(), seq_len);

    const auto& output_reference = routing_type == cldnn::MoERouterFused::RoutingType::SIGMOID_BIAS ? output_ref_sigmoid_bias : output_ref_softmax;
    for (size_t i = 0; i < batch_size * seq_len * hidden_size; ++i) {
        EXPECT_NEAR(static_cast<float>(output_ptr[i]), static_cast<float>(output_reference[i]), 1e-3f);
    }
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         moe_3gemm_compressed_gpu_u4,
                         ::testing::Values(cldnn::MoERouterFused::RoutingType::SOFTMAX, cldnn::MoERouterFused::RoutingType::SIGMOID_BIAS));

// Symmetric quantization tests (i4/i8 weights, no zero points)
class moe_3gemm_compressed_gpu_symmetric_random : public ::testing::TestWithParam<std::tuple<cldnn::MoERouterFused::RoutingType, Moe3GemmTestParams>> {
};

TEST_P(moe_3gemm_compressed_gpu_symmetric_random, moe_accuracy_test_symmetric) {
    const auto& [routing_type, param] = GetParam();
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "No immad support";
    }

    tests::random_generator rg(GET_SUITE_NAME);
    Moe3GemmConfig config;
    config.batch_size = 1;
    config.seq_len = param.seq_len;
    config.hidden_size = param.hidden_size;
    config.inter_size = param.inter_size;
    config.num_experts = param.num_experts;
    config.top_k = param.top_k;
    config.group_size = param.group_size;
    config.is_u4 = param.is_u4;
    config.is_signed = true;

    Moe3GemmReference ref(config, rg);

    // Generate random data
    auto hidden_states = rg.generate_random_1d<ov::float16>(config.batch_size * config.seq_len * config.hidden_size, -1.0f, 1.0f, 1000);
    auto routing_weights = rg.generate_random_1d<ov::float16>(config.batch_size * config.seq_len * config.num_experts, 0.0f, 1.0f, 1000);

    auto w0_data = rg.generate_random_1d<float>(config.num_experts * config.hidden_size * config.inter_size, -1.0f, 0.0f, 1000);
    auto w1_data = rg.generate_random_1d<float>(config.num_experts * config.hidden_size * config.inter_size, -1.0f, 0.0f, 1000);
    auto w2_data = rg.generate_random_1d<float>(config.num_experts * config.inter_size * config.hidden_size, -1.0f, 0.0f, 1000);
    for (size_t i = 0; i < config.num_experts * config.hidden_size * config.inter_size; ++i) {
        w0_data[i] /= 7.0f;
        w1_data[i] /= 11.0f;
        w2_data[i] /= 7.0f;
    }

    // Quantize symmetrically (no zero points)
    auto [w0_q, w0_scale] = ref.quantize_symmetric(w0_data, config.num_experts, config.hidden_size, config.inter_size, config.group_size);
    auto [w1_q, w1_scale] = ref.quantize_symmetric(w1_data, config.num_experts, config.hidden_size, config.inter_size, config.group_size);
    auto [w2_q, w2_scale] = ref.quantize_symmetric(w2_data, config.num_experts, config.inter_size, config.hidden_size, config.group_size);

    auto w0_q_packed = ref.pack(w0_q);
    auto w1_q_packed = ref.pack(w1_q);
    auto w2_q_packed = ref.pack(w2_q);

    // Create tensors
    auto weight_dt = config.is_u4 ? data_types::i4 : data_types::i8;

    auto create_weight_tensor = [&](const std::vector<uint8_t>& values, int64_t b, int64_t f, int64_t y, int64_t x) {
        auto mem = engine.allocate_memory({weight_dt, format::bfyx, {b, f, y, x}});
        set_values(mem, values);
        get_test_stream().finish();
        return mem;
    };

    // Symmetric: ZP is element::dynamic placeholder (matches real model where the transformation
    // creates Constant(element::dynamic, Shape{0}) for absent ZP in symmetric quantization).
    auto create_dynamic_zp_placeholder = [&]() {
        auto one_byte_mem = engine.allocate_memory(cldnn::layout(ov::PartialShape{1}, data_types::u8, format::bfyx), false);
        return engine.reinterpret_buffer(*one_byte_mem, cldnn::layout(ov::PartialShape{0}, data_types::dynamic, format::bfyx));
    };
    auto make_scale_sym = [&](const std::vector<ov::float16>& v, int64_t E, int64_t ofm, int64_t G) {
        auto fmt = G > 1 ? format::byfx : format::bfyx;
        auto shape = G > 1 ? ov::PartialShape{E, ofm, G, 1} : ov::PartialShape{E, ofm, 1};
        auto mem = engine.allocate_memory(layout{shape, data_types::f16, fmt});
        set_values(mem, v);
        get_test_stream().finish();
        return mem;
    };

    auto create_f16_tensor = [&](const std::vector<ov::float16>& values, int64_t b, int64_t f, int64_t y, int64_t x) {
        auto mem = engine.allocate_memory({data_types::f16, format::bfyx, {b, f, y, x}});
        set_values(mem, values);
        get_test_stream().finish();
        return mem;
    };

    auto create_f16_tensor_3d = [&](const std::vector<ov::float16>& values, int64_t d0, int64_t d1, int64_t d2) {
        auto mem = engine.allocate_memory(layout{ov::PartialShape{d0, d1, d2}, data_types::f16, format::bfyx});
        set_values(mem, values);
        get_test_stream().finish();
        return mem;
    };

    auto hidden_states_mem = create_f16_tensor_3d(hidden_states, config.batch_size, config.seq_len, config.hidden_size);
    auto routing_weights_mem = create_f16_tensor_3d(routing_weights, config.batch_size, config.seq_len, config.num_experts);
    auto routing_bias_data = rg.generate_random_1d<ov::float16>(config.num_experts, -0.5f, 0.5f, 1000);
    auto routing_bias_mem = create_f16_tensor(routing_bias_data, 1, 1, 1, config.num_experts);
    ov::float16 routing_eps_val = ov::float16(1e-6f);

    size_t group_num = config.hidden_size / config.group_size;
    size_t group_num2 = config.inter_size / config.group_size;

    auto w0_weight_mem = create_weight_tensor(w0_q_packed, config.num_experts, config.inter_size, config.group_size, group_num);
    auto w0_scale_mem = make_scale_sym(w0_scale, config.num_experts, config.inter_size, group_num);
    auto w0_zp_mem = create_dynamic_zp_placeholder();

    auto w1_weight_mem = create_weight_tensor(w1_q_packed, config.num_experts, config.inter_size, config.group_size, group_num);
    auto w1_scale_mem = make_scale_sym(w1_scale, config.num_experts, config.inter_size, group_num);
    auto w1_zp_mem = create_dynamic_zp_placeholder();

    auto w2_weight_mem = create_weight_tensor(w2_q_packed, config.num_experts, config.hidden_size, config.group_size, group_num2);
    auto w2_scale_mem = make_scale_sym(w2_scale, config.num_experts, config.hidden_size, group_num2);
    auto w2_zp_mem = create_dynamic_zp_placeholder();

    // Build topology
    topology topology;
    topology.add(input_layout("hidden_states", hidden_states_mem->get_layout()));
    topology.add(input_layout("routing_weights", routing_weights_mem->get_layout()));
    topology.add(data("w0_weight", w0_weight_mem));
    topology.add(data("w0_scale", w0_scale_mem));
    topology.add(data("w0_zp", w0_zp_mem));
    topology.add(data("w1_weight", w1_weight_mem));
    topology.add(data("w1_scale", w1_scale_mem));
    topology.add(data("w1_zp", w1_zp_mem));
    topology.add(data("w2_weight", w2_weight_mem));
    topology.add(data("w2_scale", w2_scale_mem));
    topology.add(data("w2_zp", w2_zp_mem));

    // Create MoERouterFused primitive
    MoERouterFused::Config router_config;
    router_config.num_expert = config.num_experts;
    router_config.top_k = config.top_k;
    std::vector<input_info> router_inputs{input_info("routing_weights")};
    if (routing_type == cldnn::MoERouterFused::RoutingType::SIGMOID_BIAS) {
        router_config.routing_type = MoERouterFused::RoutingType::SIGMOID_BIAS;
        topology.add(data("routing_bias", routing_bias_mem));
        auto routing_eps_mem = engine.allocate_memory({data_types::f16, format::bfyx, {1, 1, 1, 1}});
        set_values(routing_eps_mem, {routing_eps_val});
        get_test_stream().finish();
        topology.add(data("routing_eps", routing_eps_mem));
        router_inputs.push_back(input_info("routing_bias"));
        router_inputs.push_back(input_info("routing_eps"));
    }
    topology.add(moe_router_fused("router", router_inputs, router_config));

    cldnn::MOECompressed::Config moe_config;
    moe_config.hidden_size = config.hidden_size;
    moe_config.inter_size = config.inter_size;
    moe_config.num_expert = config.num_experts;
    moe_config.top_k = config.top_k;
    moe_config.group_size = config.group_size;
    moe_config.out_type = data_types::f16;
    moe_config.has_zp = false;

    std::vector<input_info> moe_inputs{input_info("hidden_states"),
                                       input_info("router", 0),  // topk_weights
                                       input_info("router", 1),  // topk_indices
                                       input_info("w0_weight"),
                                       input_info("w0_scale"),
                                       input_info("w0_zp"),
                                       input_info("w1_weight"),
                                       input_info("w1_scale"),
                                       input_info("w1_zp"),
                                       input_info("w2_weight"),
                                       input_info("w2_scale"),
                                       input_info("w2_zp")};

    topology.add(moe_3gemm_fused_compressed("moe_3gemm_fused_compressed", moe_inputs, moe_config));

    auto net_config = get_test_default_config(engine);
    net_config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network network(engine, topology, net_config);
    network.set_input_data("hidden_states", hidden_states_mem);
    network.set_input_data("routing_weights", routing_weights_mem);

    auto outputs = network.execute();
    auto output_prim = outputs.begin()->second.get_memory();
    get_test_stream().flush();
    cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output_prim, get_test_stream());

    auto ref_output = routing_type == cldnn::MoERouterFused::RoutingType::SIGMOID_BIAS
                          ? ref.run_reference_sigmoid(hidden_states, routing_weights, routing_bias_data, routing_eps_val, w0_data, w1_data, w2_data)
                          : ref.run_reference_softmax(hidden_states, routing_weights, w0_data, w1_data, w2_data);

    const float base_tolerance = routing_type == cldnn::MoERouterFused::RoutingType::SIGMOID_BIAS ? 0.25f : 0.15f;
    const float tolerance = base_tolerance * std::max(1, static_cast<int>(config.hidden_size / 128));
    for (size_t i = 0; i < ref_output.size(); ++i) {
        ASSERT_NEAR(static_cast<float>(output_ptr[i]), static_cast<float>(ref_output[i]), tolerance);
    }
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         moe_3gemm_compressed_gpu_symmetric_random,
                         ::testing::Combine(::testing::Values(cldnn::MoERouterFused::RoutingType::SOFTMAX,
                                                              cldnn::MoERouterFused::RoutingType::SIGMOID_BIAS),
                                            ::testing::Values(Moe3GemmTestParams{1, true, 128, 256, 4, 2, 128, true},
                                                              Moe3GemmTestParams{16, true, 128, 256, 4, 2, 128, true},
                                                              Moe3GemmTestParams{1, false, 128, 256, 4, 2, 128, true},
                                                              Moe3GemmTestParams{16, false, 128, 256, 4, 2, 128, true},
                                                              Moe3GemmTestParams{1, true, 256, 512, 4, 2, 256, true},
                                                              Moe3GemmTestParams{1, false, 256, 512, 4, 2, 256, true},
                                                              Moe3GemmTestParams{1, true, 512, 512, 4, 2, 512, true},
                                                              Moe3GemmTestParams{1, false, 512, 512, 4, 2, 512, true},
                                                              // Sub-128 group_size for symmetric quantization.
                                                              Moe3GemmTestParams{1, true, 128, 256, 4, 2, 64, true},
                                                              Moe3GemmTestParams{1, false, 128, 256, 4, 2, 64, true})));

// Symmetric quantization test with shared expert
class moe_3gemm_compressed_gpu_shared_symmetric_random : public ::testing::TestWithParam<Moe3GemmTestParams> {};

TEST_P(moe_3gemm_compressed_gpu_shared_symmetric_random, moe_accuracy_test_shared_expert_symmetric) {
    auto param = GetParam();
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        return;
    }

    tests::random_generator rg(GET_SUITE_NAME);
    Moe3GemmConfig config;
    config.batch_size = 1;
    config.seq_len = param.seq_len;
    config.hidden_size = param.hidden_size;
    config.inter_size = param.inter_size;
    config.num_experts = param.num_experts;
    config.top_k = param.top_k;
    config.group_size = param.group_size;
    config.is_u4 = param.is_u4;
    config.is_signed = true;
    config.has_shared_expert = true;

    Moe3GemmReference ref(config, rg);

    // Generate random data
    auto hidden_states = rg.generate_random_1d<ov::float16>(config.batch_size * config.seq_len * config.hidden_size, -1.0f, 1.0f, 1000);
    auto routing_weights = rg.generate_random_1d<ov::float16>(config.batch_size * config.seq_len * config.num_experts, 0.0f, 1.0f, 1000);

    auto w0_data = rg.generate_random_1d<float>(config.num_experts * config.hidden_size * config.inter_size, -1.0f, 0.0f, 1000);
    auto w1_data = rg.generate_random_1d<float>(config.num_experts * config.hidden_size * config.inter_size, -1.0f, 0.0f, 1000);
    auto w2_data = rg.generate_random_1d<float>(config.num_experts * config.inter_size * config.hidden_size, -1.0f, 0.0f, 1000);

    // Shared Expert Data
    auto s_gate_data = rg.generate_random_1d<float>(config.hidden_size * config.inter_size, -1.0f, 0.0f, 1000);
    auto s_up_data = rg.generate_random_1d<float>(config.hidden_size * config.inter_size, -1.0f, 0.0f, 1000);
    auto s_down_data = rg.generate_random_1d<float>(config.inter_size * config.hidden_size, -1.0f, 0.0f, 1000);
    auto s_gate_scalar_data = rg.generate_random_1d<float>(config.hidden_size, -1.0f, 0.0f, 1000);

    for (size_t i = 0; i < config.num_experts * config.hidden_size * config.inter_size; ++i) {
        w0_data[i] /= 7.0f;
        w1_data[i] /= 11.0f;
        w2_data[i] /= 7.0f;
        if (i < config.hidden_size * config.inter_size) {
            s_gate_data[i] /= 7.0f;
            s_up_data[i] /= 11.0f;
            s_down_data[i] /= 7.0f;
        }
    }

    // Quantize symmetrically (no zero points)
    auto [w0_q, w0_scale] = ref.quantize_symmetric(w0_data, config.num_experts, config.hidden_size, config.inter_size, config.group_size);
    auto [w1_q, w1_scale] = ref.quantize_symmetric(w1_data, config.num_experts, config.hidden_size, config.inter_size, config.group_size);
    auto [w2_q, w2_scale] = ref.quantize_symmetric(w2_data, config.num_experts, config.inter_size, config.hidden_size, config.group_size);

    auto [s_gate_q, s_gate_scale] = ref.quantize_symmetric(s_gate_data, 1, config.hidden_size, config.inter_size, config.group_size);
    auto [s_up_q, s_up_scale] = ref.quantize_symmetric(s_up_data, 1, config.hidden_size, config.inter_size, config.group_size);
    auto [s_down_q, s_down_scale] = ref.quantize_symmetric(s_down_data, 1, config.inter_size, config.hidden_size, config.group_size);

    auto w0_q_packed = ref.pack(w0_q);
    auto w1_q_packed = ref.pack(w1_q);
    auto w2_q_packed = ref.pack(w2_q);
    auto s_gate_q_packed = ref.pack(s_gate_q);
    auto s_up_q_packed = ref.pack(s_up_q);
    auto s_down_q_packed = ref.pack(s_down_q);

    // Create tensors with signed weight types
    auto weight_dt = config.is_u4 ? data_types::i4 : data_types::i8;

    auto create_weight_tensor = [&](const std::vector<uint8_t>& values, int64_t b, int64_t f, int64_t y, int64_t x) {
        auto mem = engine.allocate_memory({weight_dt, format::bfyx, {b, f, y, x}});
        set_values(mem, values);
        get_test_stream().finish();
        return mem;
    };

    // Symmetric: ZP is element::dynamic placeholder (matches real model).
    auto create_dynamic_zp_placeholder = [&]() {
        auto one_byte_mem = engine.allocate_memory(cldnn::layout(ov::PartialShape{1}, data_types::u8, format::bfyx), false);
        return engine.reinterpret_buffer(*one_byte_mem, cldnn::layout(ov::PartialShape{0}, data_types::dynamic, format::bfyx));
    };
    auto make_scale_sym = [&](const std::vector<ov::float16>& v, int64_t E, int64_t ofm, int64_t G) {
        auto fmt = G > 1 ? format::byfx : format::bfyx;
        auto shape = G > 1 ? ov::PartialShape{E, ofm, G, 1} : ov::PartialShape{E, ofm, 1};
        auto mem = engine.allocate_memory(layout{shape, data_types::f16, fmt});
        set_values(mem, v);
        get_test_stream().finish();
        return mem;
    };

    auto create_f16_tensor = [&](const std::vector<ov::float16>& values, int64_t b, int64_t f, int64_t y, int64_t x) {
        auto mem = engine.allocate_memory({data_types::f16, format::bfyx, {b, f, y, x}});
        set_values(mem, values);
        get_test_stream().finish();
        return mem;
    };

    auto create_scalar_gate_tensor = [&](const std::vector<float>& values) {
        std::vector<ov::float16> fp16_values;
        for (float v : values)
            fp16_values.push_back(static_cast<ov::float16>(v));
        auto mem = engine.allocate_memory({data_types::f16, format::bfyx, {1, 1, 1, static_cast<int64_t>(values.size())}});
        set_values(mem, fp16_values);
        get_test_stream().finish();
        return mem;
    };

    auto hidden_states_mem = create_f16_tensor(hidden_states, config.batch_size, config.seq_len, config.hidden_size, 1);
    auto routing_weights_mem = create_f16_tensor(routing_weights, config.batch_size, config.seq_len, config.num_experts, 1);

    size_t group_num = config.hidden_size / config.group_size;
    size_t group_num2 = config.inter_size / config.group_size;

    // Expert Weights
    auto w0_weight_mem = create_weight_tensor(w0_q_packed, config.num_experts, config.inter_size, config.group_size, group_num);
    auto w0_scale_mem = make_scale_sym(w0_scale, config.num_experts, config.inter_size, group_num);
    auto w0_zp_mem = create_dynamic_zp_placeholder();

    auto w1_weight_mem = create_weight_tensor(w1_q_packed, config.num_experts, config.inter_size, config.group_size, group_num);
    auto w1_scale_mem = make_scale_sym(w1_scale, config.num_experts, config.inter_size, group_num);
    auto w1_zp_mem = create_dynamic_zp_placeholder();

    auto w2_weight_mem = create_weight_tensor(w2_q_packed, config.num_experts, config.hidden_size, config.group_size, group_num2);
    auto w2_scale_mem = make_scale_sym(w2_scale, config.num_experts, config.hidden_size, group_num2);
    auto w2_zp_mem = create_dynamic_zp_placeholder();

    // Shared Expert Weights
    auto s_gate_weight_mem = create_weight_tensor(s_gate_q_packed, 1, config.inter_size, config.group_size, group_num);
    auto s_gate_scale_mem = make_scale_sym(s_gate_scale, 1, config.inter_size, group_num);
    auto s_gate_zp_mem = create_dynamic_zp_placeholder();

    auto s_up_weight_mem = create_weight_tensor(s_up_q_packed, 1, config.inter_size, config.group_size, group_num);
    auto s_up_scale_mem = make_scale_sym(s_up_scale, 1, config.inter_size, group_num);
    auto s_up_zp_mem = create_dynamic_zp_placeholder();

    auto s_down_weight_mem = create_weight_tensor(s_down_q_packed, 1, config.hidden_size, config.group_size, group_num2);
    auto s_down_scale_mem = make_scale_sym(s_down_scale, 1, config.hidden_size, group_num2);
    auto s_down_zp_mem = create_dynamic_zp_placeholder();

    auto s_gate_scalar_mem = create_scalar_gate_tensor(s_gate_scalar_data);

    // Build topology
    topology topology;
    topology.add(input_layout("hidden_states", hidden_states_mem->get_layout()));
    topology.add(input_layout("routing_weights", routing_weights_mem->get_layout()));

    topology.add(data("w0_weight", w0_weight_mem));
    topology.add(data("w0_scale", w0_scale_mem));
    topology.add(data("w0_zp", w0_zp_mem));
    topology.add(data("w1_weight", w1_weight_mem));
    topology.add(data("w1_scale", w1_scale_mem));
    topology.add(data("w1_zp", w1_zp_mem));
    topology.add(data("w2_weight", w2_weight_mem));
    topology.add(data("w2_scale", w2_scale_mem));
    topology.add(data("w2_zp", w2_zp_mem));

    topology.add(data("s_gate_weight", s_gate_weight_mem));
    topology.add(data("s_gate_scale", s_gate_scale_mem));
    topology.add(data("s_gate_zp", s_gate_zp_mem));
    topology.add(data("s_up_weight", s_up_weight_mem));
    topology.add(data("s_up_scale", s_up_scale_mem));
    topology.add(data("s_up_zp", s_up_zp_mem));
    topology.add(data("s_down_weight", s_down_weight_mem));
    topology.add(data("s_down_scale", s_down_scale_mem));
    topology.add(data("s_down_zp", s_down_zp_mem));
    topology.add(data("s_gate_scalar", s_gate_scalar_mem));

    // Create MoERouterFused primitive (softmax for shared expert tests)
    MoERouterFused::Config router_config;
    router_config.num_expert = config.num_experts;
    router_config.top_k = config.top_k;
    router_config.routing_type = MoERouterFused::RoutingType::SOFTMAX;
    topology.add(moe_router_fused("router", {input_info("routing_weights")}, router_config));

    cldnn::MOECompressed::Config moe_config;
    moe_config.hidden_size = config.hidden_size;
    moe_config.inter_size = config.inter_size;
    moe_config.num_expert = config.num_experts;
    moe_config.top_k = config.top_k;
    moe_config.group_size = config.group_size;
    moe_config.out_type = data_types::f16;
    moe_config.num_shared_expert = 1;
    moe_config.has_zp = false;

    topology.add(moe_3gemm_fused_compressed("moe_3gemm_fused_compressed",
                                            {input_info("hidden_states"),
                                             input_info("router", 0),  // topk_weights
                                             input_info("router", 1),  // topk_indices
                                             input_info("w0_weight"),
                                             input_info("w0_scale"),
                                             input_info("w0_zp"),
                                             input_info("w1_weight"),
                                             input_info("w1_scale"),
                                             input_info("w1_zp"),
                                             input_info("w2_weight"),
                                             input_info("w2_scale"),
                                             input_info("w2_zp"),
                                             // Shared Expert Inputs (indices 12-21)
                                             input_info("s_gate_weight"),
                                             input_info("s_gate_scale"),
                                             input_info("s_gate_zp"),
                                             input_info("s_up_weight"),
                                             input_info("s_up_scale"),
                                             input_info("s_up_zp"),
                                             input_info("s_down_weight"),
                                             input_info("s_down_scale"),
                                             input_info("s_down_zp"),
                                             input_info("s_gate_scalar")},
                                            moe_config));

    auto net_config = get_test_default_config(engine);
    net_config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network network(engine, topology, net_config);
    network.set_input_data("hidden_states", hidden_states_mem);
    network.set_input_data("routing_weights", routing_weights_mem);

    auto outputs = network.execute();
    auto output_prim = outputs.begin()->second.get_memory();
    get_test_stream().flush();
    cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output_prim, get_test_stream());

    auto ref_output =
        ref.run_reference_softmax(hidden_states, routing_weights, w0_data, w1_data, w2_data, s_gate_data, s_up_data, s_down_data, s_gate_scalar_data);

    const float tolerance = 0.5f * (config.hidden_size / 128);
    for (size_t i = 0; i < ref_output.size(); ++i) {
        EXPECT_NEAR(static_cast<float>(output_ptr[i]), static_cast<float>(ref_output[i]), tolerance);
    }
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         moe_3gemm_compressed_gpu_shared_symmetric_random,
                         ::testing::Values(Moe3GemmTestParams{1, true, 128, 256, 4, 2, 128, true},
                                           Moe3GemmTestParams{16, true, 128, 256, 4, 2, 128, true},
                                           Moe3GemmTestParams{1, false, 128, 256, 4, 2, 128, true},
                                           Moe3GemmTestParams{16, false, 128, 256, 4, 2, 128, true},
                                           Moe3GemmTestParams{1, true, 256, 512, 4, 2, 256, true},
                                           Moe3GemmTestParams{1, false, 256, 512, 4, 2, 256, true},
                                           Moe3GemmTestParams{1, true, 512, 512, 4, 2, 512, true},
                                           Moe3GemmTestParams{1, false, 512, 512, 4, 2, 512, true},
                                           // Sub-128 group_size for symmetric shared expert.
                                           Moe3GemmTestParams{1, true, 128, 256, 4, 2, 64, true},
                                           Moe3GemmTestParams{1, false, 128, 256, 4, 2, 64, true},
                                           Moe3GemmTestParams{1, true, 256, 512, 4, 2, 64, true}));

// ----- get_expert_mask_from_gpu buffer overflow regression test -----
// Reproduces the bug where shape predictor flattens topk_id layout [N, top_k] → [N*top_k*1.1]
// and shape[0] is incorrectly used as token count, causing N*top_k*1.1 * top_k read overflow.
namespace {
struct expert_mask_test_result {
    std::vector<int8_t> pred_flag;
    std::vector<std::vector<int>> batch;
    std::vector<std::vector<int>> topk;
};

void build_expert_mask_cpu(const int32_t* topk_id_buf, int max_tokens, int max_topk, int max_expert_num,
                           expert_mask_test_result& result) {
    result.pred_flag.assign(max_expert_num, 0);
    result.batch.assign(max_expert_num, {});
    result.topk.assign(max_expert_num, {});
    for (int b = 0; b < max_tokens; b++) {
        auto* tok_p = &topk_id_buf[b * max_topk];
        for (int t = 0; t < max_topk; t++) {
            auto expert_no = tok_p[t];
            OPENVINO_ASSERT(expert_no >= 0 && expert_no < max_expert_num);
            result.batch[expert_no].push_back(b);
            result.topk[expert_no].push_back(t + b * max_topk);
            result.pred_flag[expert_no] = 1;
        }
    }
}
}  // namespace

TEST(moe_3gemm_expert_mask, shape_predictor_overflow_regression) {
    // Simulates Gemma4-26b MoE: 128 experts, top_k=8, 274 tokens in prefill
    constexpr int num_experts = 128;
    constexpr int top_k = 8;
    constexpr int actual_tokens = 274;
    // Shape predictor flattens [274,8]=2192 elements, applies ratio 1.1: 2411
    constexpr int predictor_shape0 = static_cast<int>(274 * 8 * 1.1);  // 2411

    // Buffer allocated by predictor: 2411 int32 elements (not 2411*8)
    std::vector<int32_t> buffer(predictor_shape0, 0);
    for (int i = 0; i < actual_tokens * top_k; i++) {
        buffer[i] = (i * 7) % num_experts;
    }

    // BUG: using predictor_shape0 as token count: reads 2411*8=19288 > buffer size 2411
    size_t buggy_read = static_cast<size_t>(predictor_shape0) * top_k;
    ASSERT_GT(buggy_read, buffer.size());

    // FIX: using actual_token_num from hidden_states: reads 274*8=2192 ≤ buffer size 2411
    size_t correct_read = static_cast<size_t>(actual_tokens) * top_k;
    ASSERT_LE(correct_read, buffer.size());

    expert_mask_test_result result;
    ASSERT_NO_THROW(build_expert_mask_cpu(buffer.data(), actual_tokens, top_k, num_experts, result));

    int total = 0;
    for (int e = 0; e < num_experts; e++)
        total += static_cast<int>(result.batch[e].size());
    ASSERT_EQ(total, actual_tokens * top_k);
}

// ============================================================================
// Mixed weight dtypes across the three expert GEMMs.
//
// Each GEMM must be decoded with its own dtype. gate and up still have to agree on whether they are
// u4, because they read one SLM copy of the activations whose layout the gate dtype picks; down
// stages its own copy and is free.
//
// The reference uses the exact dequantized weights, so the tolerance only has to absorb f16
// accumulation, and a GEMM decoded with the other dtype's stride is far outside it.
// ============================================================================

struct MoeMixedDtypeParams {
    size_t seq_len;
    bool gate_up_u4;
    bool down_u4;
};

class moe_3gemm_compressed_gpu_mixed_dtype : public ::testing::TestWithParam<MoeMixedDtypeParams> {
public:
    static std::string GetTestCaseName(const testing::TestParamInfo<MoeMixedDtypeParams>& obj) {
        const auto& p = obj.param;
        return std::string(p.gate_up_u4 ? "gate_up_u4" : "gate_up_u8") + (p.down_u4 ? "_down_u4" : "_down_u8") + "_seq" +
               std::to_string(p.seq_len);
    }
};

TEST_P(moe_3gemm_compressed_gpu_mixed_dtype, per_gemm_decode_accuracy) {
    const auto& param = GetParam();
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "No immad support";
    }

    tests::random_generator rg(GET_SUITE_NAME);
    Moe3GemmConfig config;
    config.batch_size = 1;
    config.seq_len = param.seq_len;
    config.hidden_size = 128;
    config.inter_size = 256;
    config.num_experts = 4;
    config.top_k = 2;
    config.group_size = 128;
    // quantize(), pack() and dequantize() all key on config.is_u4, so each dtype gets its own reference.
    config.is_u4 = param.gate_up_u4;
    Moe3GemmReference gate_up_ref(config, rg);
    config.is_u4 = param.down_u4;
    Moe3GemmReference down_ref(config, rg);

    auto hidden_states = rg.generate_random_1d<ov::float16>(config.batch_size * config.seq_len * config.hidden_size, -1.0f, 1.0f, 1000);
    auto routing_weights = rg.generate_random_1d<ov::float16>(config.batch_size * config.seq_len * config.num_experts, 0.0f, 1.0f, 1000);

    auto w0_data = rg.generate_random_1d<float>(config.num_experts * config.hidden_size * config.inter_size, -1.0f, 0.0f, 1000);
    auto w1_data = rg.generate_random_1d<float>(config.num_experts * config.hidden_size * config.inter_size, -1.0f, 0.0f, 1000);
    auto w2_data = rg.generate_random_1d<float>(config.num_experts * config.inter_size * config.hidden_size, -1.0f, 0.0f, 1000);
    for (size_t i = 0; i < config.num_experts * config.hidden_size * config.inter_size; ++i) {
        w0_data[i] /= 7.0f;
        w1_data[i] /= 11.0f;
        w2_data[i] /= 7.0f;
    }
    auto [w0_q, w0_scale, w0_zp] = gate_up_ref.quantize(w0_data, config.num_experts, config.hidden_size, config.inter_size, config.group_size);
    auto [w1_q, w1_scale, w1_zp] = gate_up_ref.quantize(w1_data, config.num_experts, config.hidden_size, config.inter_size, config.group_size);
    auto [w2_q, w2_scale, w2_zp] = down_ref.quantize(w2_data, config.num_experts, config.inter_size, config.hidden_size, config.group_size);
    auto w0_qdq = gate_up_ref.dequantize(w0_q, w0_scale, w0_zp, config.num_experts, config.hidden_size, config.inter_size, config.group_size);
    auto w1_qdq = gate_up_ref.dequantize(w1_q, w1_scale, w1_zp, config.num_experts, config.hidden_size, config.inter_size, config.group_size);
    auto w2_qdq = down_ref.dequantize(w2_q, w2_scale, w2_zp, config.num_experts, config.inter_size, config.hidden_size, config.group_size);

    const int64_t E = static_cast<int64_t>(config.num_experts);
    const int64_t group_num = static_cast<int64_t>(config.hidden_size / config.group_size);
    const int64_t group_num2 = static_cast<int64_t>(config.inter_size / config.group_size);

    auto make_weight = [&](Moe3GemmReference& r, const std::vector<uint8_t>& q, int64_t ofm, int64_t G) {
        auto dt = r.config.is_u4 ? data_types::u4 : data_types::u8;
        auto mem = engine.allocate_memory({dt, format::bfyx, {E, ofm, static_cast<int64_t>(config.group_size), G}});
        set_values(mem, r.pack(q));
        get_test_stream().finish();
        return mem;
    };
    // Logical [E, ofm, G]; physical [E, G, ofm] via byfx for G>1, plain bfyx for per-channel.
    auto make_scale = [&](const std::vector<ov::float16>& v, int64_t ofm, int64_t G) {
        auto fmt = G > 1 ? format::byfx : format::bfyx;
        auto shape = G > 1 ? ov::PartialShape{E, ofm, G, 1} : ov::PartialShape{E, ofm, 1};
        auto mem = engine.allocate_memory(layout{shape, data_types::f16, fmt});
        set_values(mem, v);
        get_test_stream().finish();
        return mem;
    };
    auto make_zp = [&](Moe3GemmReference& r, const std::vector<uint8_t>& v, int64_t ofm, int64_t G) {
        auto dt = r.config.is_u4 ? data_types::u4 : data_types::u8;
        auto fmt = G > 1 ? format::byfx : format::bfyx;
        auto shape = G > 1 ? ov::PartialShape{E, ofm, G, 1} : ov::PartialShape{E, ofm, 1};
        auto mem = engine.allocate_memory(layout{shape, dt, fmt});
        set_values(mem, r.pack(v));
        get_test_stream().finish();
        return mem;
    };
    auto create_f16_tensor_3d = [&](const std::vector<ov::float16>& values, int64_t d0, int64_t d1, int64_t d2) {
        auto mem = engine.allocate_memory(layout{ov::PartialShape{d0, d1, d2}, data_types::f16, format::bfyx});
        set_values(mem, values);
        get_test_stream().finish();
        return mem;
    };

    auto hidden_states_mem = create_f16_tensor_3d(hidden_states, config.batch_size, config.seq_len, config.hidden_size);
    auto routing_weights_mem = create_f16_tensor_3d(routing_weights, config.batch_size, config.seq_len, config.num_experts);

    const int64_t inter = static_cast<int64_t>(config.inter_size);
    const int64_t hidden = static_cast<int64_t>(config.hidden_size);

    topology topology;
    topology.add(input_layout("hidden_states", hidden_states_mem->get_layout()));
    topology.add(input_layout("routing_weights", routing_weights_mem->get_layout()));
    topology.add(data("w0_weight", make_weight(gate_up_ref, w0_q, inter, group_num)));
    topology.add(data("w0_scale", make_scale(w0_scale, inter, group_num)));
    topology.add(data("w0_zp", make_zp(gate_up_ref, w0_zp, inter, group_num)));
    topology.add(data("w1_weight", make_weight(gate_up_ref, w1_q, inter, group_num)));
    topology.add(data("w1_scale", make_scale(w1_scale, inter, group_num)));
    topology.add(data("w1_zp", make_zp(gate_up_ref, w1_zp, inter, group_num)));
    topology.add(data("w2_weight", make_weight(down_ref, w2_q, hidden, group_num2)));
    topology.add(data("w2_scale", make_scale(w2_scale, hidden, group_num2)));
    topology.add(data("w2_zp", make_zp(down_ref, w2_zp, hidden, group_num2)));

    MoERouterFused::Config router_config;
    router_config.num_expert = config.num_experts;
    router_config.top_k = config.top_k;
    router_config.routing_type = MoERouterFused::RoutingType::SOFTMAX;
    topology.add(moe_router_fused("router", std::vector<input_info>{input_info("routing_weights")}, router_config));

    cldnn::MOECompressed::Config moe_config;
    moe_config.hidden_size = config.hidden_size;
    moe_config.inter_size = config.inter_size;
    moe_config.num_expert = config.num_experts;
    moe_config.top_k = config.top_k;
    moe_config.group_size = config.group_size;
    moe_config.out_type = data_types::f16;
    moe_config.has_zp = true;

    std::vector<input_info> moe_inputs{input_info("hidden_states"),
                                       input_info("router", 0),
                                       input_info("router", 1),
                                       input_info("w0_weight"),
                                       input_info("w0_scale"),
                                       input_info("w0_zp"),
                                       input_info("w1_weight"),
                                       input_info("w1_scale"),
                                       input_info("w1_zp"),
                                       input_info("w2_weight"),
                                       input_info("w2_scale"),
                                       input_info("w2_zp")};
    topology.add(moe_3gemm_fused_compressed("moe", moe_inputs, moe_config));

    auto net_config = get_test_default_config(engine);
    net_config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network network(engine, topology, net_config);
    network.set_input_data("hidden_states", hidden_states_mem);
    network.set_input_data("routing_weights", routing_weights_mem);

    auto outputs = network.execute();
    auto output_prim = outputs.begin()->second.get_memory();
    get_test_stream().flush();
    cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output_prim, get_test_stream());

    auto ref_output = gate_up_ref.run_reference_softmax(hidden_states, routing_weights, w0_qdq, w1_qdq, w2_qdq);
    const float tolerance = 0.15f;
    bool all_zero = true;
    for (size_t i = 0; i < ref_output.size(); ++i) {
        if (static_cast<float>(output_ptr[i]) != 0.0f)
            all_zero = false;
        ASSERT_NEAR(static_cast<float>(output_ptr[i]), static_cast<float>(ref_output[i]), tolerance) << "i = " << i;
    }
    ASSERT_FALSE(all_zero) << "output is all zeros - the MoE stage was silently skipped";
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         moe_3gemm_compressed_gpu_mixed_dtype,
                         ::testing::Values(
                             // Decode GEMV, single token.
                             MoeMixedDtypeParams{1, false, true},
                             MoeMixedDtypeParams{1, true, false},
                             // Batched GEMV (MTP-style token counts).
                             MoeMixedDtypeParams{4, false, true},
                             MoeMixedDtypeParams{16, true, false},
                             // Just above the 32-token batched-GEMV threshold: the prefill GEMM path.
                             MoeMixedDtypeParams{33, false, true},
                             MoeMixedDtypeParams{33, true, false}),
                         moe_3gemm_compressed_gpu_mixed_dtype::GetTestCaseName);

// u3 experts: decode on the moe_3gemm_int3 batched GEMV, prefill on OneDNN grouped GEMM
struct Moe3GemmU3TestParams {
    size_t seq_len;
    size_t hidden_size;
    size_t inter_size;
    size_t num_experts;
    size_t top_k;
    size_t group_size;
    size_t batched_gemv_threshold = 32;
    bool has_zp = true;
    bool is_caching_test = false;
    bool has_shared_expert = false;
};

class moe_3gemm_compressed_gpu_u3 : public ::testing::TestWithParam<Moe3GemmU3TestParams> {};

// LSB-first bit stream: value i occupies bits [3i, 3i + 3)
static std::vector<uint8_t> pack_u3(const std::vector<uint8_t>& values) {
    std::vector<uint8_t> packed((values.size() * 3 + 7) / 8, 0);
    for (size_t i = 0; i < values.size(); ++i) {
        const size_t bit = 3 * i;
        const uint32_t v = static_cast<uint32_t>(values[i] & 7u) << (bit % 8);
        packed[bit / 8] |= static_cast<uint8_t>(v);
        if (v > 0xFF) {
            packed[bit / 8 + 1] |= static_cast<uint8_t>(v >> 8);
        }
    }
    return packed;
}

TEST_P(moe_3gemm_compressed_gpu_u3, moe_accuracy_test_u3) {
    const auto& param = GetParam();
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "No immad support";
    }

    tests::random_generator rg(GET_SUITE_NAME);
    Moe3GemmConfig config;
    config.batch_size = 1;
    config.seq_len = param.seq_len;
    config.hidden_size = param.hidden_size;
    config.inter_size = param.inter_size;
    config.num_experts = param.num_experts;
    config.top_k = param.top_k;
    config.group_size = param.group_size;
    config.is_u4 = true;  // quantizes to [0, 7], the u3 range
    config.has_shared_expert = param.has_shared_expert;
    Moe3GemmReference ref(config, rg);

    auto hidden_states = rg.generate_random_1d<ov::float16>(config.seq_len * config.hidden_size, -1.0f, 1.0f, 1000);
    auto routing_weights = rg.generate_random_1d<ov::float16>(config.seq_len * config.num_experts, 0.0f, 1.0f, 1000);

    const auto hidden = static_cast<int64_t>(config.hidden_size);
    const auto gs = static_cast<int64_t>(config.group_size);
    topology topology;
    std::vector<input_info> moe_inputs{input_info("hidden_states"), input_info("router", 0), input_info("router", 1)};
    // Gate, up and down of `experts` experts, quantized to u3 and added to the topology. Returns their dequantized
    // values for the reference.
    auto add_experts = [&](const std::string& prefix, size_t experts) {
        const auto E = static_cast<int64_t>(experts);
        // Weights [E, N, K] as a u3 stream; scales and zero points logically [E, N, G], physically [E, G, N]
        auto make_weight = [&](const std::vector<uint8_t>& values, int64_t n, int64_t groups) {
            auto mem = engine.allocate_memory({data_types::u3, format::bfyx, {E, n, gs, groups}});
            set_values(mem, pack_u3(values));
            return mem;
        };
        auto make_scale = [&](const std::vector<ov::float16>& v, int64_t n, int64_t groups) {
            auto mem = engine.allocate_memory(layout{ov::PartialShape{E, n, groups, 1}, data_types::f16, format::byfx});
            set_values(mem, v);
            return mem;
        };
        auto make_zp = [&](const std::vector<uint8_t>& v, int64_t n, int64_t groups) {
            if (!param.has_zp) {
                auto one_byte_mem = engine.allocate_memory(cldnn::layout(ov::PartialShape{1}, data_types::u8, format::bfyx), false);
                return engine.reinterpret_buffer(*one_byte_mem, cldnn::layout(ov::PartialShape{0}, data_types::dynamic, format::bfyx));
            }
            auto mem = engine.allocate_memory(layout{ov::PartialShape{E, n, groups, 1}, data_types::u8, format::byfx});
            set_values(mem, v);
            return mem;
        };
        std::array<std::vector<float>, 3> qdq;
        for (size_t i = 0; i < 3; ++i) {
            const bool down = i == 2;
            const size_t k = down ? config.inter_size : config.hidden_size;
            const size_t n = down ? config.hidden_size : config.inter_size;
            const auto groups = static_cast<int64_t>(k / config.group_size);
            auto values = rg.generate_random_1d<float>(experts * k * n, -1.0f, 1.0f, 1000);
            for (auto& v : values) {
                v /= i == 1 ? 11.0f : 7.0f;
            }
            auto [q, scale, zp] = ref.quantize(values, experts, k, n, config.group_size);
            // Without a zero point the weights dequantize as q * scale
            if (!param.has_zp) {
                std::fill(zp.begin(), zp.end(), uint8_t{0});
            }
            qdq[i] = ref.dequantize(q, scale, zp, experts, k, n, config.group_size);
            const std::string name = prefix + std::to_string(i);
            topology.add(data(name + "_weight", make_weight(q, static_cast<int64_t>(n), groups)));
            topology.add(data(name + "_scale", make_scale(scale, static_cast<int64_t>(n), groups)));
            topology.add(data(name + "_zp", make_zp(zp, static_cast<int64_t>(n), groups)));
            moe_inputs.insert(moe_inputs.end(), {input_info(name + "_weight"), input_info(name + "_scale"), input_info(name + "_zp")});
        }
        return qdq;
    };
    const auto w_qdq = add_experts("w", config.num_experts);
    std::array<std::vector<float>, 3> s_qdq;
    std::vector<float> s_gate_scalar;
    if (param.has_shared_expert) {
        s_qdq = add_experts("s", 1);
        auto s_gate_scalar_f16 = rg.generate_random_1d<ov::float16>(config.hidden_size, -0.1f, 0.1f, 1000);
        s_gate_scalar.assign(s_gate_scalar_f16.begin(), s_gate_scalar_f16.end());
        auto mem = engine.allocate_memory({data_types::f16, format::bfyx, {1, 1, 1, hidden}});
        set_values(mem, s_gate_scalar_f16);
        topology.add(data("s_gate_scalar", mem));
        moe_inputs.push_back(input_info("s_gate_scalar"));
    }

    auto hidden_states_mem = engine.allocate_memory(layout{ov::PartialShape{1, static_cast<int64_t>(config.seq_len), hidden}, data_types::f16, format::bfyx});
    set_values(hidden_states_mem, hidden_states);
    auto routing_weights_mem = engine.allocate_memory(
        layout{ov::PartialShape{1, static_cast<int64_t>(config.seq_len), static_cast<int64_t>(config.num_experts)}, data_types::f16, format::bfyx});
    set_values(routing_weights_mem, routing_weights);
    get_test_stream().finish();

    topology.add(input_layout("hidden_states", hidden_states_mem->get_layout()));
    topology.add(input_layout("routing_weights", routing_weights_mem->get_layout()));

    MoERouterFused::Config router_config;
    router_config.num_expert = config.num_experts;
    router_config.top_k = config.top_k;
    topology.add(moe_router_fused("router", {input_info("routing_weights")}, router_config));

    cldnn::MOECompressed::Config moe_config;
    moe_config.hidden_size = config.hidden_size;
    moe_config.inter_size = config.inter_size;
    moe_config.num_expert = config.num_experts;
    moe_config.top_k = config.top_k;
    moe_config.group_size = config.group_size;
    moe_config.out_type = data_types::f16;
    moe_config.has_zp = param.has_zp;
    moe_config.num_shared_expert = param.has_shared_expert ? 1 : 0;
    topology.add(moe_3gemm_fused_compressed("moe", moe_inputs, moe_config));

    auto net_config = get_test_default_config(engine);
    net_config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    net_config.set_property(ov::intel_gpu::moe_batched_gemv_threshold(param.batched_gemv_threshold));
    auto network = get_network(engine, topology, net_config, get_test_stream_ptr(), param.is_caching_test);
    network->set_input_data("hidden_states", hidden_states_mem);
    network->set_input_data("routing_weights", routing_weights_mem);
    auto outputs = network->execute();
    auto output_mem = outputs.at("moe").get_memory();

    const auto moe_inst = network->get_primitive("moe");
    const auto executed_kernels = moe_inst->get_impl()->get_kernels_dump_info(*moe_inst->get_impl_params()).get_entries();
    // Threshold 0 selects the per-device default, which is at least 2 tokens
    const size_t threshold = param.batched_gemv_threshold != 0 ? param.batched_gemv_threshold : 2;
    const bool expect_gemv = param.seq_len <= threshold;
    for (const char* kernel_name : {"moe_3gemm_int3_gemv_gate_up", "moe_3gemm_int3_gemv_down"}) {
        ASSERT_EQ(executed_kernels.find(kernel_name) != std::string::npos, expect_gemv) << kernel_name << ", executed kernels: " << executed_kernels;
    }

    auto ref_output = ref.run_reference_softmax(hidden_states, routing_weights, w_qdq[0], w_qdq[1], w_qdq[2], s_qdq[0], s_qdq[1], s_qdq[2], s_gate_scalar);
    cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output_mem, get_test_stream());
    ASSERT_EQ(output_ptr.size(), ref_output.size());
    // The batched GEMV and OneDNN compute on f16 activations and stay within ~0.2% of the output range
    float ref_max = 0.0f;
    for (const auto& v : ref_output) {
        ref_max = std::max(ref_max, std::abs(static_cast<float>(v)));
    }
    const float tolerance = 0.005f * ref_max + 0.01f;
    for (size_t i = 0; i < ref_output.size(); ++i) {
        ASSERT_NEAR(static_cast<float>(output_ptr[i]), static_cast<float>(ref_output[i]), tolerance) << "i = " << i;
    }
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         moe_3gemm_compressed_gpu_u3,
                         ::testing::Values(
                             // decode: batched GEMV, one and several tokens
                             Moe3GemmU3TestParams{1, 512, 512, 8, 2, 128},
                             Moe3GemmU3TestParams{8, 512, 512, 8, 2, 128},
                             // prefill past the threshold: OneDNN grouped GEMM
                             Moe3GemmU3TestParams{4, 512, 512, 8, 2, 128, 1},
                             Moe3GemmU3TestParams{40, 512, 512, 4, 2, 128},
                             // 64- and 32-value weight groups, and per-channel scales and zero points
                             Moe3GemmU3TestParams{1, 512, 512, 8, 2, 64},
                             Moe3GemmU3TestParams{4, 512, 512, 8, 2, 32},
                             Moe3GemmU3TestParams{2, 512, 512, 8, 2, 512},
                             // no zero point
                             Moe3GemmU3TestParams{1, 512, 512, 8, 2, 128, 32, false},
                             Moe3GemmU3TestParams{8, 512, 512, 8, 2, 64, 32, false},
                             // default threshold (per device)
                             Moe3GemmU3TestParams{2, 512, 512, 8, 2, 128, 0},
                             // model cache; the threshold must survive the import
                             Moe3GemmU3TestParams{1, 512, 512, 8, 2, 128, 32, true, true},
                             Moe3GemmU3TestParams{4, 512, 512, 8, 2, 128, 1, true, true},
                             Moe3GemmU3TestParams{40, 512, 512, 4, 2, 128, 32, true, true},
                             // u3 shared expert: an extra GEMV slot per token (decode), OneDNN (prefill)
                             Moe3GemmU3TestParams{1, 512, 512, 8, 2, 128, 32, true, false, true},
                             Moe3GemmU3TestParams{8, 512, 512, 8, 2, 128, 32, true, false, true},
                             Moe3GemmU3TestParams{4, 512, 512, 8, 2, 64, 32, false, false, true},
                             Moe3GemmU3TestParams{40, 512, 512, 4, 2, 128, 32, true, false, true},
                             Moe3GemmU3TestParams{1, 512, 512, 8, 2, 128, 32, true, true, true}));

// The batched GEMV kernels walk K in chunks of min(group sizes, 128) and run N in blocks of N_BLOCK * SUBGROUP_NUM (32).
// Per-channel quantization makes the group size equal to K, so an unaligned hidden_size or inter_size has no correct
// kernel path and would also enqueue a non-uniform mlp_gate_up / mlp_down work-group. Such shapes must fail to compile.
class moe_3gemm_unsupported_gemv_shape : public ::testing::TestWithParam<std::tuple<size_t, size_t, bool>> {};

TEST_P(moe_3gemm_unsupported_gemv_shape, per_channel_throws) {
    const auto [hidden_size, inter_size, is_dynamic] = GetParam();
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "No immad support";
    }
    const int64_t e = 4, h = static_cast<int64_t>(hidden_size), in = static_cast<int64_t>(inter_size), tokens = 4;
    auto make_data = [&](data_types dt, ov::PartialShape shape) {
        return engine.allocate_memory(layout{shape, dt, format::bfyx});
    };

    topology topology;
    const auto token_dim = is_dynamic ? ov::Dimension::dynamic() : ov::Dimension(tokens);
    topology.add(input_layout("hidden_states", layout{ov::PartialShape{1, token_dim, h}, data_types::f16, format::bfyx}));
    topology.add(input_layout("routing_weights", layout{ov::PartialShape{1, token_dim, e}, data_types::f16, format::bfyx}));
    topology.add(data("w0_weight", make_data(data_types::u8, {e, in, h, 1})));
    topology.add(data("w0_scale", make_data(data_types::f16, {e, in, 1})));
    topology.add(data("w0_zp", make_data(data_types::u8, {e, in, 1})));
    topology.add(data("w1_weight", make_data(data_types::u8, {e, in, h, 1})));
    topology.add(data("w1_scale", make_data(data_types::f16, {e, in, 1})));
    topology.add(data("w1_zp", make_data(data_types::u8, {e, in, 1})));
    topology.add(data("w2_weight", make_data(data_types::u8, {e, h, in, 1})));
    topology.add(data("w2_scale", make_data(data_types::f16, {e, h, 1})));
    topology.add(data("w2_zp", make_data(data_types::u8, {e, h, 1})));

    MoERouterFused::Config router_config;
    router_config.num_expert = e;
    router_config.top_k = 2;
    topology.add(moe_router_fused("router", {input_info("routing_weights")}, router_config));

    cldnn::MOECompressed::Config moe_config;
    moe_config.hidden_size = hidden_size;
    moe_config.inter_size = inter_size;
    moe_config.num_expert = e;
    moe_config.top_k = 2;
    moe_config.group_size = std::numeric_limits<size_t>::max();  // per-channel
    moe_config.out_type = data_types::f16;
    moe_config.has_zp = true;
    topology.add(moe_3gemm_fused_compressed("moe",
                                            {input_info("hidden_states"),
                                             input_info("router", 0),
                                             input_info("router", 1),
                                             input_info("w0_weight"),
                                             input_info("w0_scale"),
                                             input_info("w0_zp"),
                                             input_info("w1_weight"),
                                             input_info("w1_scale"),
                                             input_info("w1_zp"),
                                             input_info("w2_weight"),
                                             input_info("w2_scale"),
                                             input_info("w2_zp")},
                                            moe_config));

    auto net_config = get_test_default_config(engine);
    net_config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    if (is_dynamic) {
        // The model build succeeds for the dynamic shape case, even though there is no corresponding impl.
        network net(engine, topology, net_config);
        auto hidden_states_mem = make_data(data_types::f16, {1, tokens, h});
        auto routing_weights_mem = make_data(data_types::f16, {1, tokens, e});
        set_values(hidden_states_mem, std::vector<ov::float16>(tokens * h, ov::float16(0.1f)));
        std::vector<ov::float16> routing_weights(tokens * e);
        for (size_t i = 0; i < routing_weights.size(); ++i) {
            routing_weights[i] = ov::float16(static_cast<float>(i % e));
        }
        set_values(routing_weights_mem, routing_weights);
        net.set_input_data("hidden_states", hidden_states_mem);
        net.set_input_data("routing_weights", routing_weights_mem);
        // Must throw an explicit compile failure instead of a silent segfault for unsupported shapes.
        OV_EXPECT_THROW(net.execute(), ov::Exception, ::testing::HasSubstr("MoE GEMV kernel"));
    } else {
        OV_EXPECT_THROW(network net(engine, topology, net_config), ov::Exception, ::testing::HasSubstr("MoE GEMV kernel"));
    }
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         moe_3gemm_unsupported_gemv_shape,
                         ::testing::Values(std::make_tuple(size_t{128}, size_t{1000}, false),   // mlp_gate_up N = inter_size
                                           std::make_tuple(size_t{128}, size_t{1000}, true),    // dynamic tokens
                                           std::make_tuple(size_t{1000}, size_t{128}, false),   // mlp_down N = hidden_size
                                           std::make_tuple(size_t{1000}, size_t{128}, true)));  // dynamic tokens


// Stage 3 coverage: gemma-4 (H=2816, I=704 non-multiple-of-256, gs=64, GEGLU_TANH & SWIGLU) and
// qwen3.6 (H=2048, I=512, gs=64, SWIGLU) shapes across T=1 & T=4 batched GEMV (with and without shared expert)
// and OneDNN grouped GEMM prefill (prefill_gather + prefill_scatter_reduce_row_lut on H=2816).
struct Moe3GemmStage3Params {
    size_t seq_len;
    size_t hidden_size;
    size_t inter_size;
    size_t num_experts;
    size_t top_k;
    size_t group_size;
    ov::op::internal::MOE::Activation_type activation_type;
    bool has_shared_expert = false;
    size_t batched_gemv_threshold = 32;
};

class moe_3gemm_compressed_gpu_stage3_shapes : public ::testing::TestWithParam<Moe3GemmStage3Params> {};

TEST_P(moe_3gemm_compressed_gpu_stage3_shapes, accuracy_and_dispatch) {
    const auto& param = GetParam();
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "No immad support";
    }

    tests::random_generator rg(GET_SUITE_NAME);
    Moe3GemmConfig config;
    config.batch_size = 1;
    config.seq_len = param.seq_len;
    config.hidden_size = param.hidden_size;
    config.inter_size = param.inter_size;
    config.num_experts = param.num_experts;
    config.top_k = param.top_k;
    config.group_size = param.group_size;
    config.is_u4 = true;
    config.has_shared_expert = param.has_shared_expert;
    config.activation_type = param.activation_type;
    Moe3GemmReference ref(config, rg);

    auto hidden_states = rg.generate_random_1d<ov::float16>(config.seq_len * config.hidden_size, -0.5f, 0.5f, 1000);
    auto routing_weights = rg.generate_random_1d<ov::float16>(config.seq_len * config.num_experts, -1.0f, 1.0f, 1000);

    const auto hidden = static_cast<int64_t>(config.hidden_size);
    const auto gs = static_cast<int64_t>(config.group_size);
    topology topology;
    std::vector<input_info> moe_inputs{input_info("hidden_states"), input_info("router", 0), input_info("router", 1)};

    auto add_u4_experts = [&](const std::string& prefix, size_t experts) {
        const auto E = static_cast<int64_t>(experts);
        std::array<std::vector<float>, 3> qdq;
        for (size_t i = 0; i < 3; ++i) {
            const bool down = i == 2;
            const size_t k = down ? config.inter_size : config.hidden_size;
            const size_t n = down ? config.hidden_size : config.inter_size;
            const auto groups = static_cast<int64_t>(k / config.group_size);
            auto values = rg.generate_random_1d<float>(experts * k * n, -0.5f, 0.5f, 1000);
            for (auto& v : values) {
                v /= i == 1 ? 11.0f : 7.0f;
            }
            auto [q, scale, zp] = ref.quantize(values, experts, k, n, config.group_size);
            qdq[i] = ref.dequantize(q, scale, zp, experts, k, n, config.group_size);

            auto w_mem = engine.allocate_memory({data_types::u4, format::bfyx, {E, static_cast<int64_t>(n), gs, groups}});
            set_values(w_mem, ref.pack(q));
            auto s_mem = engine.allocate_memory(layout{ov::PartialShape{E, static_cast<int64_t>(n), groups, 1}, data_types::f16, format::byfx});
            set_values(s_mem, scale);
            auto z_mem = engine.allocate_memory(layout{ov::PartialShape{E, static_cast<int64_t>(n), groups, 1}, data_types::u4, format::byfx});
            set_values(z_mem, ref.pack(zp));

            const std::string name = prefix + std::to_string(i);
            topology.add(data(name + "_weight", w_mem));
            topology.add(data(name + "_scale", s_mem));
            topology.add(data(name + "_zp", z_mem));
            moe_inputs.insert(moe_inputs.end(), {input_info(name + "_weight"), input_info(name + "_scale"), input_info(name + "_zp")});
        }
        return qdq;
    };

    const auto w_qdq = add_u4_experts("w", config.num_experts);
    std::array<std::vector<float>, 3> s_qdq;
    std::vector<float> s_gate_scalar;
    if (param.has_shared_expert) {
        s_qdq = add_u4_experts("s", 1);
        auto s_gate_scalar_f16 = rg.generate_random_1d<ov::float16>(config.hidden_size, -0.1f, 0.1f, 1000);
        s_gate_scalar.assign(s_gate_scalar_f16.begin(), s_gate_scalar_f16.end());
        auto mem = engine.allocate_memory({data_types::f16, format::bfyx, {1, 1, 1, hidden}});
        set_values(mem, s_gate_scalar_f16);
        topology.add(data("s_gate_scalar", mem));
        moe_inputs.push_back(input_info("s_gate_scalar"));
    }

    auto hidden_states_mem = engine.allocate_memory(layout{ov::PartialShape{1, static_cast<int64_t>(config.seq_len), hidden}, data_types::f16, format::bfyx});
    set_values(hidden_states_mem, hidden_states);
    auto routing_weights_mem = engine.allocate_memory(
        layout{ov::PartialShape{1, static_cast<int64_t>(config.seq_len), static_cast<int64_t>(config.num_experts)}, data_types::f16, format::bfyx});
    set_values(routing_weights_mem, routing_weights);
    get_test_stream().finish();

    topology.add(input_layout("hidden_states", hidden_states_mem->get_layout()));
    topology.add(input_layout("routing_weights", routing_weights_mem->get_layout()));

    MoERouterFused::Config router_config;
    router_config.num_expert = config.num_experts;
    router_config.top_k = config.top_k;
    topology.add(moe_router_fused("router", {input_info("routing_weights")}, router_config));

    cldnn::MOECompressed::Config moe_config;
    moe_config.hidden_size = config.hidden_size;
    moe_config.inter_size = config.inter_size;
    moe_config.num_expert = config.num_experts;
    moe_config.top_k = config.top_k;
    moe_config.group_size = config.group_size;
    moe_config.out_type = data_types::f16;
    moe_config.has_zp = true;
    moe_config.num_shared_expert = param.has_shared_expert ? 1 : 0;
    moe_config.activation_type = param.activation_type;
    topology.add(moe_3gemm_fused_compressed("moe", moe_inputs, moe_config));

    auto net_config = get_test_default_config(engine);
    net_config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    net_config.set_property(ov::intel_gpu::moe_batched_gemv_threshold(param.batched_gemv_threshold));
    network net(engine, topology, net_config);
    net.set_input_data("hidden_states", hidden_states_mem);
    net.set_input_data("routing_weights", routing_weights_mem);

    for (int exec_iter = 0; exec_iter < 2; ++exec_iter) {
        if (exec_iter > 0) {
            hidden_states = rg.generate_random_1d<ov::float16>(config.seq_len * config.hidden_size, -0.5f, 0.5f, 1000);
            routing_weights = rg.generate_random_1d<ov::float16>(config.seq_len * config.num_experts, -1.0f, 1.0f, 1000);
            set_values(hidden_states_mem, hidden_states);
            set_values(routing_weights_mem, routing_weights);
            get_test_stream().finish();
        }

        auto outputs = net.execute();
        auto output_mem = outputs.at("moe").get_memory();

        const auto moe_inst = net.get_primitive("moe");
        const auto executed_kernels = moe_inst->get_impl()->get_kernels_dump_info(*moe_inst->get_impl_params()).get_entries();
        const bool expect_gemv = param.seq_len <= param.batched_gemv_threshold;
        ASSERT_EQ(executed_kernels.find("moe_3gemm_swiglu_mlp_gate_up") != std::string::npos, expect_gemv) << executed_kernels;
        if (!expect_gemv) {
            ASSERT_NE(executed_kernels.find("moe_gather_ref_prefill_gather"), std::string::npos) << executed_kernels;
            ASSERT_NE(executed_kernels.find("moe_scatter_reduction_row_lut_prefill_scatter_reduce"), std::string::npos) << executed_kernels;
        }

        auto ref_output = ref.run_reference_softmax(hidden_states, routing_weights, w_qdq[0], w_qdq[1], w_qdq[2], s_qdq[0], s_qdq[1], s_qdq[2], s_gate_scalar);
        cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output_mem, get_test_stream());
        ASSERT_EQ(output_ptr.size(), ref_output.size());
        float ref_max = 0.0f;
        for (const auto& v : ref_output) {
            ref_max = std::max(ref_max, std::abs(static_cast<float>(v)));
        }
        const float tolerance = 0.01f * ref_max + 0.02f;
        for (size_t i = 0; i < ref_output.size(); ++i) {
            ASSERT_NEAR(static_cast<float>(output_ptr[i]), static_cast<float>(ref_output[i]), tolerance)
                << "exec_iter = " << exec_iter << ", i = " << i;
        }
    }
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         moe_3gemm_compressed_gpu_stage3_shapes,
                         ::testing::Values(
                             // gemma-4 shape (H=2816, I=704 non-multiple-of-256, gs=64): SWIGLU & GEGLU_TANH, T=1 & T=4
                             Moe3GemmStage3Params{1, 2816, 704, 8, 8, 64, ov::op::internal::MOE::Activation_type::SWIGLU, false, 32},
                             Moe3GemmStage3Params{4, 2816, 704, 8, 8, 64, ov::op::internal::MOE::Activation_type::SWIGLU, false, 32},
                             Moe3GemmStage3Params{1, 2816, 704, 8, 8, 64, ov::op::internal::MOE::Activation_type::GEGLU_TANH, false, 32},
                             Moe3GemmStage3Params{4, 2816, 704, 8, 8, 64, ov::op::internal::MOE::Activation_type::GEGLU_TANH, false, 32},
                             // Shared expert with gemma-4 shape (T=1 & T=4)
                             Moe3GemmStage3Params{1, 2816, 704, 8, 4, 64, ov::op::internal::MOE::Activation_type::GEGLU_TANH, true, 32},
                             Moe3GemmStage3Params{4, 2816, 704, 8, 4, 64, ov::op::internal::MOE::Activation_type::SWIGLU, true, 32},
                             // qwen3.6 shape (H=2048, I=512, gs=64, top_k=8)
                             Moe3GemmStage3Params{1, 2048, 512, 8, 8, 64, ov::op::internal::MOE::Activation_type::SWIGLU, false, 32},
                             Moe3GemmStage3Params{4, 2048, 512, 8, 8, 64, ov::op::internal::MOE::Activation_type::SWIGLU, false, 32},
                             // Grouped GEMM prefill (multicast row_lut gather + 512B block_read4/write4 scatter_reduce) on H=2816, I=704 & H=2048, I=512
                             Moe3GemmStage3Params{4, 2816, 704, 8, 8, 64, ov::op::internal::MOE::Activation_type::GEGLU_TANH, false, 1},
                             Moe3GemmStage3Params{17, 2816, 704, 8, 8, 64, ov::op::internal::MOE::Activation_type::GEGLU_TANH, false, 1},
                             Moe3GemmStage3Params{17, 2048, 512, 8, 8, 64, ov::op::internal::MOE::Activation_type::SWIGLU, false, 1},
                             // Double-pumped I >= 1024 mlp_down (I=1408 = 1024 + 384) & block_read2 fallbacks (H % 256 != 0 and H > 4096)
                             Moe3GemmStage3Params{1, 2048, 1408, 8, 4, 64, ov::op::internal::MOE::Activation_type::SWIGLU, false, 32},
                             Moe3GemmStage3Params{9, 384, 256, 8, 4, 64, ov::op::internal::MOE::Activation_type::SWIGLU, false, 1},
                             Moe3GemmStage3Params{5, 4608, 512, 8, 4, 128, ov::op::internal::MOE::Activation_type::SWIGLU, false, 1}));

#ifdef OV_GPU_WITH_OCL_RT
TEST(moe_3gemm_ocl_kernel_shadow_cache, usm_scalar_local_and_clone_semantics) {
    auto& engine = get_test_engine();
    if (engine.runtime_type() != runtime_types::ocl || !engine.use_unified_shared_memory()) {
        GTEST_SKIP() << "Requires OpenCL runtime with USM support";
    }
    auto& stream = get_test_stream();

    const std::string src =
        "__kernel void shadow_arg_test(const __global float* in, __global float* out, "
        "__local float* lmem, const int scale, const float bias) {\n"
        "    const uint lid = get_local_id(0);\n"
        "    lmem[lid] = in[lid] * (float)scale;\n"
        "    barrier(CLK_LOCAL_MEM_FENCE);\n"
        "    out[lid] = copysign(1.0f, bias) * 0.0f + lmem[lid] + bias;\n"
        "}\n";

    std::vector<kernel::ptr> built_kernels;
    engine.create_kernel_builder()->build_kernels(src.data(), src.size(), KernelFormat::SOURCE, "", built_kernels);
    ASSERT_EQ(built_kernels.size(), 1U);

    auto k_orig = built_kernels[0];
    auto k_shared = k_orig->clone(true);
    auto k_indep = k_orig->clone(false);

    auto& ocl_orig = downcast<ocl::ocl_kernel>(*k_orig);
    auto& ocl_shared = downcast<ocl::ocl_kernel>(*k_shared);
    auto& ocl_indep = downcast<ocl::ocl_kernel>(*k_indep);

    // Shared cl_kernel handle must share shadow cache; cloned cl_kernel handle must start empty.
    ASSERT_EQ(&ocl_orig.get_bound_args(), &ocl_shared.get_bound_args());
    ASSERT_NE(&ocl_orig.get_bound_args(), &ocl_indep.get_bound_args());
    ASSERT_TRUE(ocl_indep.get_bound_args().empty());

    const layout buf_layout{ov::PartialShape{16}, data_types::f32, format::bfyx};
    auto in_a = engine.allocate_memory(buf_layout, allocation_type::usm_host, false);
    auto in_b = engine.allocate_memory(buf_layout, allocation_type::usm_host, false);
    auto out_usm = engine.allocate_memory(buf_layout, allocation_type::usm_device, false);
    auto out_clmem = engine.allocate_memory(buf_layout, allocation_type::cl_mem, false);

    set_values<float>(in_a, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16});
    set_values<float>(in_b, {10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160});

    auto make_desc = [](int32_t scale, float bias, size_t lmem_bytes, kernel_arguments_desc& desc) {
        desc = kernel_arguments_desc{};
        desc.workGroups.global = {16, 1, 1};
        desc.workGroups.local = {16, 1, 1};
        desc.arguments = {
            {argument_desc::Types::INPUT, 0},
            {argument_desc::Types::OUTPUT, 0},
            {argument_desc::Types::LOCAL_MEMORY_SIZE, 0},
            {argument_desc::Types::SCALAR, 0},
            {argument_desc::Types::SCALAR, 1},
        };
        scalar_desc s0{};
        s0.t = scalar_desc::Types::INT32;
        s0.v.s32 = scale;
        scalar_desc s1{};
        s1.t = scalar_desc::Types::FLOAT32;
        s1.v.f32 = bias;
        desc.scalars = {s0, s1};
        desc.local_memory_args = {lmem_bytes};
    };

    auto run_and_check = [&](kernel& kern, const memory::ptr& in_mem, const memory::ptr& out_mem, int32_t scale, float bias) {
        kernel_arguments_desc desc;
        make_desc(scale, bias, 16 * sizeof(float), desc);
        kernel_arguments_data args;
        args.inputs = {in_mem};
        args.outputs = {out_mem};
        args.scalars = &desc.scalars;
        args.local_memory_args = &desc.local_memory_args;
        stream.set_arguments(kern, desc, args);
        auto ev = stream.enqueue_kernel(kern, desc, args, {}, true);
        stream.wait_for_events({ev});

        cldnn::mem_lock<float, mem_lock_type::read> in_lock(in_mem, stream);
        cldnn::mem_lock<float, mem_lock_type::read> out_lock(out_mem, stream);
        for (size_t i = 0; i < 16; ++i) {
            ASSERT_NEAR(out_lock[i], in_lock[i] * static_cast<float>(scale) + bias, 1e-4f) << "i=" << i;
        }
    };

    // 1. Initial bind populates USM_PTR (with non-zero alloc_id), LOCAL_SIZE, and SCALAR entries.
    run_and_check(*k_orig, in_a, out_usm, 2, 1.5f);
    ASSERT_EQ(ocl_orig.get_bound_args().size(), 5U);
    EXPECT_EQ(ocl_orig.get_bound_args()[0].kind, ocl::ocl_kernel::BoundArg::Kind::USM_PTR);
    EXPECT_NE(ocl_orig.get_bound_args()[0].alloc_id, 0U);
    EXPECT_EQ(ocl_orig.get_bound_args()[1].kind, ocl::ocl_kernel::BoundArg::Kind::USM_PTR);
    EXPECT_EQ(ocl_orig.get_bound_args()[2].kind, ocl::ocl_kernel::BoundArg::Kind::LOCAL_SIZE);
    EXPECT_EQ(ocl_orig.get_bound_args()[3].kind, ocl::ocl_kernel::BoundArg::Kind::SCALAR);
    EXPECT_EQ(ocl_orig.get_bound_args()[4].kind, ocl::ocl_kernel::BoundArg::Kind::SCALAR);

    // 2. Repeated call with identical pointers/scalars (shadow hit) after in-place usm_host data update.
    static_cast<float*>(in_a->buffer_ptr())[0] = 42.0f;
    run_and_check(*k_orig, in_a, out_usm, 2, 1.5f);

    // 3. Mutate scalars only (including +0.0f vs -0.0f bitwise distinction).
    run_and_check(*k_orig, in_a, out_usm, 3, 0.0f);
    const uint64_t pos_zero_bits = ocl_orig.get_bound_args()[4].bits;
    run_and_check(*k_orig, in_a, out_usm, 3, -0.0f);
    EXPECT_NE(ocl_orig.get_bound_args()[4].bits, pos_zero_bits);

    // 4. Shared handle wrapper sees updated USM pointer; independent clone binds cleanly from empty cache.
    run_and_check(*k_shared, in_b, out_usm, 4, -2.0f);
    ASSERT_TRUE(ocl_indep.get_bound_args().empty());
    run_and_check(*k_indep, in_a, out_usm, 5, 0.25f);

    // 5. Non-USM cl_mem output must never be shadowed (Kind::NONE).
    run_and_check(*k_orig, in_b, out_clmem, 2, 3.0f);
    EXPECT_EQ(ocl_orig.get_bound_args()[1].kind, ocl::ocl_kernel::BoundArg::Kind::NONE);
}
#endif

TEST(moe_3gemm_dynamic_transition, prefill_to_decode_matches_reference) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "Requires OneDNN microkernels (supports_immad)";
    }

    tests::random_generator rg(GET_SUITE_NAME);
    Moe3GemmConfig config{};
    config.batch_size = 1;
    config.seq_len = 17;
    config.hidden_size = 2816;
    config.inter_size = 704;
    config.num_experts = 8;
    config.top_k = 8;
    config.group_size = 64;
    config.is_u4 = true;
    config.has_shared_expert = false;
    config.activation_type = ov::op::internal::MOE::Activation_type::GEGLU_TANH;
    Moe3GemmReference ref(config, rg);

    const auto hidden = static_cast<int64_t>(config.hidden_size);
    const auto gs = static_cast<int64_t>(config.group_size);
    topology topo;
    topo.add(input_layout("hidden_states", layout{ov::PartialShape{1, -1, hidden}, data_types::f16, format::bfyx}));
    topo.add(input_layout("routing_weights",
                          layout{ov::PartialShape{1, -1, static_cast<int64_t>(config.num_experts)}, data_types::f16, format::bfyx}));

    MoERouterFused::Config router_config;
    router_config.num_expert = config.num_experts;
    router_config.top_k = config.top_k;
    topo.add(moe_router_fused("router", {input_info("routing_weights")}, router_config));

    std::vector<input_info> moe_inputs{input_info("hidden_states"), input_info("router", 0), input_info("router", 1)};
    std::array<std::vector<float>, 3> w_qdq;
    for (size_t i = 0; i < 3; ++i) {
        const bool down = i == 2;
        const size_t k = down ? config.inter_size : config.hidden_size;
        const size_t n = down ? config.hidden_size : config.inter_size;
        const auto groups = static_cast<int64_t>(k / config.group_size);
        auto values = rg.generate_random_1d<float>(config.num_experts * k * n, -0.5f, 0.5f, 1000);
        for (auto& v : values) {
            v /= i == 1 ? 11.0f : 7.0f;
        }
        auto [q, scale, zp] = ref.quantize(values, config.num_experts, k, n, config.group_size);
        w_qdq[i] = ref.dequantize(q, scale, zp, config.num_experts, k, n, config.group_size);

        const auto E = static_cast<int64_t>(config.num_experts);
        auto w_mem = engine.allocate_memory({data_types::u4, format::bfyx, {E, static_cast<int64_t>(n), gs, groups}});
        set_values(w_mem, ref.pack(q));
        auto s_mem = engine.allocate_memory(layout{ov::PartialShape{E, static_cast<int64_t>(n), groups, 1}, data_types::f16, format::byfx});
        set_values(s_mem, scale);
        auto z_mem = engine.allocate_memory(layout{ov::PartialShape{E, static_cast<int64_t>(n), groups, 1}, data_types::u4, format::byfx});
        set_values(z_mem, ref.pack(zp));

        const std::string name = "w" + std::to_string(i);
        topo.add(data(name + "_weight", w_mem));
        topo.add(data(name + "_scale", s_mem));
        topo.add(data(name + "_zp", z_mem));
        moe_inputs.insert(moe_inputs.end(), {input_info(name + "_weight"), input_info(name + "_scale"), input_info(name + "_zp")});
    }

    cldnn::MOECompressed::Config moe_config;
    moe_config.hidden_size = config.hidden_size;
    moe_config.inter_size = config.inter_size;
    moe_config.num_expert = config.num_experts;
    moe_config.top_k = config.top_k;
    moe_config.group_size = config.group_size;
    moe_config.out_type = data_types::f16;
    moe_config.has_zp = true;
    moe_config.activation_type = config.activation_type;
    topo.add(moe_3gemm_fused_compressed("moe", moe_inputs, moe_config));

    auto net_config = get_test_default_config(engine);
    net_config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    net_config.set_property(ov::intel_gpu::moe_batched_gemv_threshold(1));
    net_config.set_property(ov::intel_gpu::hint::enable_kernels_reuse(true));
    network net(engine, topo, net_config);

    // Prefill (T=17) -> Decode step 1 (T=1) -> Decode step 2 (T=1 steady-state)
    for (size_t seq_len : {size_t{17}, size_t{1}, size_t{1}}) {
        config.seq_len = seq_len;
        Moe3GemmReference step_ref(config, rg);
        auto hs = rg.generate_random_1d<ov::float16>(seq_len * config.hidden_size, -0.5f, 0.5f, 1000);
        auto rw = rg.generate_random_1d<ov::float16>(seq_len * config.num_experts, -1.0f, 1.0f, 1000);

        auto hs_mem = engine.allocate_memory(layout{ov::PartialShape{1, static_cast<int64_t>(seq_len), hidden}, data_types::f16, format::bfyx});
        auto rw_mem = engine.allocate_memory(
            layout{ov::PartialShape{1, static_cast<int64_t>(seq_len), static_cast<int64_t>(config.num_experts)}, data_types::f16, format::bfyx});
        set_values(hs_mem, hs);
        set_values(rw_mem, rw);
        get_test_stream().finish();

        net.set_input_data("hidden_states", hs_mem);
        net.set_input_data("routing_weights", rw_mem);
        auto outputs = net.execute();
        auto out_mem = outputs.at("moe").get_memory();

        auto expected = step_ref.run_reference_softmax(hs, rw, w_qdq[0], w_qdq[1], w_qdq[2], {}, {}, {}, {});
        cldnn::mem_lock<ov::float16, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
        ASSERT_EQ(out_ptr.size(), expected.size());
        float ref_max = 0.0f;
        for (const auto& v : expected) {
            ref_max = std::max(ref_max, std::abs(static_cast<float>(v)));
        }
        const float tolerance = 0.01f * ref_max + 0.02f;
        for (size_t i = 0; i < expected.size(); ++i) {
            ASSERT_NEAR(static_cast<float>(out_ptr[i]), static_cast<float>(expected[i]), tolerance)
                << "seq_len=" << seq_len << " i=" << i;
        }
    }
}

TEST(moe_3gemm_sync_infer_request, metadata_htod_dedup_and_mutation_tracking) {
    ov::Core core;
    std::string device_name;
    try {
        const auto available = core.get_available_devices();
        const bool has_gpu = std::any_of(available.begin(), available.end(), [](const std::string& d) {
            return d.find("GPU") == 0;
        });
        if (!has_gpu) {
            GTEST_SKIP() << "GPU plugin not available in ov::Core";
        }
        device_name = get_engine_gpu_device_name();
    } catch (...) {
        GTEST_SKIP() << "GPU plugin discovery unavailable";
    }

    auto table = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{8, 16});
    auto indices = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{-1});
    auto scale = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 16});
    auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
    auto gathered = std::make_shared<ov::op::v8::Gather>(table, indices, axis);
    auto scaled = std::make_shared<ov::op::v1::Multiply>(gathered, scale);
    auto model = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(scaled)},
                                             ov::ParameterVector{table, indices, scale});

    auto compiled = core.compile_model(model, device_name);
    auto req = compiled.create_infer_request();

    auto table_tensor = req.get_tensor(table);
    float* table_ptr = table_tensor.data<float>();
    for (size_t r = 0; r < 8; ++r) {
        for (size_t c = 0; c < 16; ++c) {
            table_ptr[r * 16 + c] = static_cast<float>((r + 1) * 10 + c);
        }
    }

    auto verify_run = [&](const std::vector<int32_t>& idx_vals, float scale_val) {
        auto idx_tensor = req.get_tensor(indices);
        idx_tensor.set_shape({idx_vals.size()});
        std::copy(idx_vals.begin(), idx_vals.end(), idx_tensor.data<int32_t>());

        auto scale_tensor = req.get_tensor(scale);
        std::fill_n(scale_tensor.data<float>(), 16, scale_val);

        req.infer();
        auto out = req.get_output_tensor(0);
        ASSERT_EQ(out.get_shape(), (ov::Shape{idx_vals.size(), 16}));
        const float* out_ptr = out.data<const float>();
        for (size_t r = 0; r < idx_vals.size(); ++r) {
            for (size_t c = 0; c < 16; ++c) {
                const float expected = table_ptr[static_cast<size_t>(idx_vals[r]) * 16 + c] * scale_val;
                ASSERT_NEAR(out_ptr[r * 16 + c], expected, 1e-2f) << "r=" << r << " c=" << c;
            }
        }
    };

    // 1. Initial upload (<= 256 B)
    verify_run({0, 2, 4, 6}, 1.0f);
    // 2. Unchanged i32 metadata (exercises HtoD deduplication skip while scale changes)
    verify_run({0, 2, 4, 6}, 2.0f);
    // 3. In-place i32 metadata mutation at same shape/address
    verify_run({7, 5, 3, 1}, 1.5f);
    // 4. Grow > 256 B (128 ints = 512 B, invalidates cache), then shrink back to {7, 5, 3, 1}
    std::vector<int32_t> large_idx(128);
    for (size_t i = 0; i < large_idx.size(); ++i) {
        large_idx[i] = static_cast<int32_t>(i % 8);
    }
    verify_run(large_idx, 0.5f);
    verify_run({7, 5, 3, 1}, 1.0f);

    // 5. Rebind via set_tensor with new host buffer
    ov::Tensor ext_idx(ov::element::i32, ov::Shape{3});
    ext_idx.data<int32_t>()[0] = 6;
    ext_idx.data<int32_t>()[1] = 1;
    ext_idx.data<int32_t>()[2] = 4;
    req.set_tensor(indices, ext_idx);
    req.infer();
    auto out = req.get_output_tensor(0);
    ASSERT_EQ(out.get_shape(), (ov::Shape{3, 16}));
    ASSERT_NEAR(out.data<const float>()[0], table_ptr[6 * 16], 1e-2f);
}

// ============================================================================
// Stage 4: GEMM2_BIAS_SWIGLU_CLAMP (gpt-oss-20b architecture)
// Covers interleaved [E, 2*inter, K] gate_up + bias_up + clamped SwiGLU +
// down + bias_down + topk_weight reduction across:
//   - seq_len = 1 & 4 (batched_gemv, i4 symmetric gs=32/64 & u4 asymmetric, gate_idx = 0 & 1)
//   - seq_len = 40 (OneDNN grouped GEMM with bias + SIMD32 swiglu_gemm2_clamp)
// ============================================================================
struct MoeGemm2ClampTestParams {
    size_t seq_len;
    size_t hidden_size;
    size_t single_inter;
    size_t num_experts;
    size_t top_k;
    size_t group_size;
    int32_t gate_idx;
    bool has_zp;
};

class moe_3gemm_gemm2_bias_swiglu_clamp : public ::testing::TestWithParam<MoeGemm2ClampTestParams> {
public:
    static std::string GetTestCaseName(const testing::TestParamInfo<MoeGemm2ClampTestParams>& obj) {
        const auto& p = obj.param;
        return "seq" + std::to_string(p.seq_len) + "_H" + std::to_string(p.hidden_size) + "_I" +
               std::to_string(p.single_inter) + "_gs" + std::to_string(p.group_size) + "_gateIdx" +
               std::to_string(p.gate_idx) + (p.has_zp ? "_u4asym" : "_i4sym");
    }
};

TEST_P(moe_3gemm_gemm2_bias_swiglu_clamp, accuracy_and_dispatch) {
    const auto& p = GetParam();
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "No immad support";
    }

    tests::random_generator rg(GET_SUITE_NAME);
    const size_t E = p.num_experts;
    const size_t H = p.hidden_size;
    const size_t I = p.single_inter;
    const size_t I2 = 2 * I;
    const size_t gs = p.group_size;
    constexpr float alpha = 7.0f;
    constexpr float beta = 1.702f;

    Moe3GemmConfig cfg{};
    cfg.batch_size = 1;
    cfg.seq_len = p.seq_len;
    cfg.hidden_size = H;
    cfg.inter_size = I;
    cfg.num_experts = E;
    cfg.top_k = p.top_k;
    cfg.group_size = gs;
    cfg.is_u4 = true;
    cfg.is_signed = !p.has_zp;
    Moe3GemmReference ref(cfg, rg);

    auto hidden_states = rg.generate_random_1d<ov::float16>(p.seq_len * H, -0.8f, 0.8f, 1000);
    auto routing_logits = rg.generate_random_1d<ov::float16>(p.seq_len * E, -1.5f, 1.5f, 1000);
    auto bias_up = rg.generate_random_1d<ov::float16>(E * I2, -0.5f, 0.5f, 1000);
    auto bias_down = rg.generate_random_1d<ov::float16>(E * H, -0.25f, 0.25f, 1000);

    auto gu_f32 = rg.generate_random_1d<float>(E * H * I2, -0.4f, 0.4f, 1000);
    auto dn_f32 = rg.generate_random_1d<float>(E * I * H, -0.3f, 0.3f, 1000);

    auto dequant_sym = [](const std::vector<uint8_t>& q_data,
                          const std::vector<ov::float16>& scales,
                          size_t experts,
                          size_t rows,
                          size_t cols,
                          size_t gsize) {
        std::vector<float> out(experts * rows * cols);
        const size_t G = rows / gsize;
        const size_t num_groups = cols * G;
        for (size_t e = 0; e < experts; ++e) {
            const size_t off = e * rows * cols;
            for (size_t c = 0; c < cols; ++c) {
                for (size_t r = 0; r < rows; ++r) {
                    const float s = static_cast<float>(scales[e * num_groups + (r / gsize) * cols + c]);
                    const float q = static_cast<float>(static_cast<int8_t>(q_data[off + c * rows + r]));
                    out[off + r * cols + c] = q * s;
                }
            }
        }
        return out;
    };

    std::vector<uint8_t> gu_packed, dn_packed, gu_zp_packed, dn_zp_packed;
    std::vector<ov::float16> gu_scale, dn_scale;
    std::vector<float> gu_qdq, dn_qdq;
    if (p.has_zp) {
        auto [gu_q, gu_s, gu_z] = ref.quantize(gu_f32, E, H, I2, gs);
        auto [dn_q, dn_s, dn_z] = ref.quantize(dn_f32, E, I, H, gs);
        gu_qdq = ref.dequantize(gu_q, gu_s, gu_z, E, H, I2, gs);
        dn_qdq = ref.dequantize(dn_q, dn_s, dn_z, E, I, H, gs);
        gu_packed = ref.pack(gu_q);
        dn_packed = ref.pack(dn_q);
        gu_zp_packed = ref.pack(gu_z);
        dn_zp_packed = ref.pack(dn_z);
        gu_scale = std::move(gu_s);
        dn_scale = std::move(dn_s);
    } else {
        auto [gu_q, gu_s] = ref.quantize_symmetric(gu_f32, E, H, I2, gs);
        auto [dn_q, dn_s] = ref.quantize_symmetric(dn_f32, E, I, H, gs);
        gu_qdq = dequant_sym(gu_q, gu_s, E, H, I2, gs);
        dn_qdq = dequant_sym(dn_q, dn_s, E, I, H, gs);
        gu_packed = ref.pack(gu_q);
        dn_packed = ref.pack(dn_q);
        gu_scale = std::move(gu_s);
        dn_scale = std::move(dn_s);
    }

    const auto w_dt = p.has_zp ? data_types::u4 : data_types::i4;
    const int64_t G_gu = static_cast<int64_t>(H / gs);
    const int64_t G_dn = static_cast<int64_t>(I / gs);

    auto make_w = [&](const std::vector<uint8_t>& bytes, int64_t ofm, int64_t G) {
        auto mem = engine.allocate_memory({w_dt, format::bfyx, {static_cast<int64_t>(E), ofm, static_cast<int64_t>(gs), G}});
        set_values(mem, bytes);
        return mem;
    };
    auto make_s = [&](const std::vector<ov::float16>& vals, int64_t ofm, int64_t G) {
        auto fmt = G > 1 ? format::byfx : format::bfyx;
        auto shape = G > 1 ? ov::PartialShape{static_cast<int64_t>(E), ofm, G, 1}
                           : ov::PartialShape{static_cast<int64_t>(E), ofm, 1};
        auto mem = engine.allocate_memory(layout{shape, data_types::f16, fmt});
        set_values(mem, vals);
        return mem;
    };
    auto make_zp = [&](const std::vector<uint8_t>& vals, int64_t ofm, int64_t G) {
        if (!p.has_zp) {
            auto one_byte = engine.allocate_memory(layout{ov::PartialShape{1}, data_types::u8, format::bfyx}, false);
            return engine.reinterpret_buffer(*one_byte, layout{ov::PartialShape{0}, data_types::dynamic, format::bfyx});
        }
        auto fmt = G > 1 ? format::byfx : format::bfyx;
        auto shape = G > 1 ? ov::PartialShape{static_cast<int64_t>(E), ofm, G, 1}
                           : ov::PartialShape{static_cast<int64_t>(E), ofm, 1};
        auto mem = engine.allocate_memory(layout{shape, data_types::u4, fmt});
        set_values(mem, vals);
        return mem;
    };
    auto make_bias = [&](const std::vector<ov::float16>& vals, int64_t ofm) {
        auto mem = engine.allocate_memory(layout{ov::PartialShape{static_cast<int64_t>(E), 1, ofm}, data_types::f16, format::bfyx});
        set_values(mem, vals);
        return mem;
    };

    auto hs_mem = engine.allocate_memory(
        layout{ov::PartialShape{1, static_cast<int64_t>(p.seq_len), static_cast<int64_t>(H)}, data_types::f16, format::bfyx});
    auto rw_mem = engine.allocate_memory(
        layout{ov::PartialShape{1, static_cast<int64_t>(p.seq_len), static_cast<int64_t>(E)}, data_types::f16, format::bfyx});
    set_values(hs_mem, hidden_states);
    set_values(rw_mem, routing_logits);

    topology topo;
    topo.add(input_layout("hidden_states", hs_mem->get_layout()));
    topo.add(input_layout("routing_logits", rw_mem->get_layout()));
    topo.add(data("gu_w", make_w(gu_packed, static_cast<int64_t>(I2), G_gu)));
    topo.add(data("gu_s", make_s(gu_scale, static_cast<int64_t>(I2), G_gu)));
    topo.add(data("gu_z", make_zp(gu_zp_packed, static_cast<int64_t>(I2), G_gu)));
    topo.add(data("bias_up", make_bias(bias_up, static_cast<int64_t>(I2))));
    topo.add(data("bias_down", make_bias(bias_down, static_cast<int64_t>(H))));
    topo.add(data("unused_zp1", make_zp({}, 1, 1)));
    topo.add(data("dn_w", make_w(dn_packed, static_cast<int64_t>(H), G_dn)));
    topo.add(data("dn_s", make_s(dn_scale, static_cast<int64_t>(H), G_dn)));
    topo.add(data("dn_z", make_zp(dn_zp_packed, static_cast<int64_t>(H), G_dn)));
    get_test_stream().finish();

    MoERouterFused::Config router_cfg;
    router_cfg.num_expert = E;
    router_cfg.top_k = p.top_k;
    router_cfg.routing_type = MoERouterFused::RoutingType::SOFTMAX;
    topo.add(moe_router_fused("router", {input_info("routing_logits")}, router_cfg));

    cldnn::MOECompressed::Config moe_cfg;
    moe_cfg.hidden_size = H;
    moe_cfg.inter_size = I;
    moe_cfg.num_expert = E;
    moe_cfg.top_k = p.top_k;
    moe_cfg.group_size = gs;
    moe_cfg.out_type = data_types::f16;
    moe_cfg.has_zp = p.has_zp;
    moe_cfg.expert_type = ov::op::internal::MOE::Expert_type::GEMM2_BIAS_SWIGLU_CLAMP;
    moe_cfg.expert_alpha = alpha;
    moe_cfg.expert_beta = beta;
    moe_cfg.gate_idx = p.gate_idx;

    cldnn::moe_3gemm_fused_compressed moe_prim("moe",
                                               {input_info("hidden_states"),
                                                input_info("router", 0),
                                                input_info("router", 1),
                                                input_info("gu_w"),
                                                input_info("gu_s"),
                                                input_info("gu_z"),
                                                input_info("bias_up"),
                                                input_info("bias_down"),
                                                input_info("unused_zp1"),
                                                input_info("dn_w"),
                                                input_info("dn_s"),
                                                input_info("dn_z")},
                                               moe_cfg);
    moe_prim._is_gemm2_bias_swiglu_clamp = true;
    topo.add(moe_prim);

    auto net_cfg = get_test_default_config(engine);
    net_cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network net(engine, topo, net_cfg);
    net.set_input_data("hidden_states", hs_mem);
    net.set_input_data("routing_logits", rw_mem);

    auto outputs = net.execute();
    auto out_mem = outputs.at("moe").get_memory();

    const auto moe_inst = net.get_primitive("moe");
    const auto executed = moe_inst->get_impl()->get_kernels_dump_info(*moe_inst->get_impl_params()).get_entries();
    const bool expect_gemv = p.seq_len <= 32;
    ASSERT_EQ(executed.find("moe_3gemm_swiglu_mlp_gate_up") != std::string::npos, expect_gemv) << executed;
    ASSERT_EQ(executed.find("moe_3gemm_swiglu_mlp_down") != std::string::npos, expect_gemv) << executed;
    if (!expect_gemv) {
        ASSERT_NE(executed.find("moe_3gemm_swiglu_fuse_prefill_swiglu"), std::string::npos) << executed;
        ASSERT_NE(executed.find("moe_scatter_reduction_row_lut_prefill_scatter_reduce"), std::string::npos) << executed;
    }

    // Exact FP32 reference for GEMM2_BIAS_SWIGLU_CLAMP
    std::vector<float> expected(p.seq_len * H, 0.0f);
    for (size_t t = 0; t < p.seq_len; ++t) {
        // Softmax top-k routing
        std::vector<std::pair<float, size_t>> scores(E);
        for (size_t e = 0; e < E; ++e) {
            scores[e] = {static_cast<float>(routing_logits[t * E + e]), e};
        }
        std::partial_sort(scores.begin(),
                          scores.begin() + static_cast<ptrdiff_t>(p.top_k),
                          scores.end(),
                          [](const auto& a, const auto& b) {
                              return a.first != b.first ? a.first > b.first : a.second < b.second;
                          });
        float max_l = scores[0].first;
        float sum_exp = 0.0f;
        std::vector<float> top_w(p.top_k);
        for (size_t k = 0; k < p.top_k; ++k) {
            top_w[k] = std::exp(scores[k].first - max_l);
            sum_exp += top_w[k];
        }
        for (size_t k = 0; k < p.top_k; ++k) {
            top_w[k] /= sum_exp;
        }

        for (size_t k = 0; k < p.top_k; ++k) {
            const size_t e = scores[k].second;
            const float rw = top_w[k];
            std::vector<float> act(I);
            for (size_t n = 0; n < I; ++n) {
                float even = static_cast<float>(bias_up[e * I2 + 2 * n]);
                float odd = static_cast<float>(bias_up[e * I2 + 2 * n + 1]);
                for (size_t r = 0; r < H; ++r) {
                    const float x = static_cast<float>(hidden_states[t * H + r]);
                    even += x * gu_qdq[e * H * I2 + r * I2 + 2 * n];
                    odd += x * gu_qdq[e * H * I2 + r * I2 + 2 * n + 1];
                }
                float gate = (p.gate_idx == 0) ? even : odd;
                float up = (p.gate_idx == 0) ? odd : even;
                gate = std::min(gate, alpha);
                up = std::min(alpha, std::max(-alpha, up));
                const float g_sw = gate / (1.0f + std::exp(-beta * gate));
                act[n] = static_cast<float>(ov::float16((up + 1.0f) * g_sw));
            }
            for (size_t d = 0; d < H; ++d) {
                float acc = static_cast<float>(bias_down[e * H + d]);
                for (size_t n = 0; n < I; ++n) {
                    acc += act[n] * dn_qdq[e * I * H + n * H + d];
                }
                expected[t * H + d] += acc * rw;
            }
        }
    }

    cldnn::mem_lock<ov::float16, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
    ASSERT_EQ(out_ptr.size(), expected.size());
    float ref_max = 0.0f;
    for (float v : expected) {
        ref_max = std::max(ref_max, std::abs(v));
    }
    const float tol = 0.015f * ref_max + 0.03f;
    for (size_t i = 0; i < expected.size(); ++i) {
        ASSERT_NEAR(static_cast<float>(out_ptr[i]), expected[i], tol) << "i=" << i;
    }
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         moe_3gemm_gemm2_bias_swiglu_clamp,
                         ::testing::Values(
                             // Decode GEMV: i4 symmetric gs=32 (gpt-oss-20b quantization group size), gate_idx = 0 & 1
                             MoeGemm2ClampTestParams{1, 256, 256, 8, 4, 32, 0, false},
                             MoeGemm2ClampTestParams{1, 256, 256, 8, 4, 32, 1, false},
                             // {N_BLOCK=2, SUBGROUP_NUM=8} tiling + % 128 == 64 tail (2048 gs=64, 2112 & gpt-oss-20b 2880 gs=32) on discrete Xe2+
                             MoeGemm2ClampTestParams{1, 2048, 2048, 4, 2, 64, 0, false},
                             MoeGemm2ClampTestParams{1, 2112, 2112, 4, 2, 32, 0, false},
                             MoeGemm2ClampTestParams{2, 2880, 2880, 4, 4, 32, 1, false},
                             // Multi-token GEMV: i4 symmetric gs=64 & u4 asymmetric gs=32
                             MoeGemm2ClampTestParams{4, 256, 256, 8, 4, 64, 0, false},
                             MoeGemm2ClampTestParams{1, 256, 256, 8, 4, 32, 0, true},
                             // Prefill OneDNN grouped GEMM + SIMD32 swiglu_gemm2_clamp: i4 symmetric & u4 asymmetric
                             MoeGemm2ClampTestParams{40, 256, 256, 8, 4, 32, 0, false},
                             MoeGemm2ClampTestParams{40, 256, 256, 8, 4, 32, 1, false},
                             MoeGemm2ClampTestParams{40, 256, 256, 8, 4, 64, 0, true}),
                         moe_3gemm_gemm2_bias_swiglu_clamp::GetTestCaseName);
