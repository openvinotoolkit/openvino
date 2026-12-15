// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/fully_connected.hpp>
#include <intel_gpu/primitives/moe_3gemm_fused_compressed.hpp>
#include <intel_gpu/primitives/moe_router_fused.hpp>
#include <intel_gpu/primitives/reorder.hpp>
#include <intel_gpu/runtime/engine.hpp>
#include <intel_gpu/runtime/layout.hpp>
#include <intel_gpu/runtime/memory.hpp>
#include <iostream>
#include <numeric>
#include <sstream>

#include "../../common/random_generator.hpp"
#include "../test_utils/test_utils.h"
#include "common_test_utils/common_utils.hpp"
#include "moe_3gemm_fused_inst.h"
#include "moe_3gemm_test_data.h"
#include "common_test_utils/common_utils.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "primitive_inst.h"
#ifdef OV_GPU_WITH_OCL_RT
#    include "ocl_v2/moe/residency/moe_lookahead_registry.hpp"
#endif
#include "intel_gpu/graph/serialization/binary_buffer.hpp"
#include "ocl/kernels_cache.hpp"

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
        const ov::Dimension sequence = tokens ? ov::Dimension(tokens) : ov::Dimension::dynamic();
        topo.add(input_layout("hidden", layout{ov::PartialShape{1, sequence, hidden}, data_types::f16, format::bfyx}));
        topo.add(input_layout("routing", layout{ov::PartialShape{1, sequence, top_k}, data_types::f16, format::bfyx}));
        topo.add(input_layout("indices", layout{ov::PartialShape{1, sequence, top_k}, data_types::i32, format::bfyx}));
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

    run_and_check(net, tokens ? tokens : 33, shared, 3);
    if (!tokens) {
        run_and_check(net, 1, shared, 3);
        run_and_check(net, 2, shared, 3);
    }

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
                         ::testing::Combine(::testing::Values(size_t{1}, size_t{2}, size_t{16}, size_t{33}, size_t{0}),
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
                    const auto raw = q_data[offset + c * rows + r];
                    const float q = config.is_signed ? static_cast<float>(static_cast<int8_t>(raw)) : static_cast<float>(raw);
                    const float z = zps.empty() ? 0.0f : static_cast<float>(zps[e * num_groups + g * cols + c]);
                    out[offset + r * cols + c] = (q - z) * s;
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
                // Sort descending
                std::partial_sort(expert_weights.begin(),
                                  expert_weights.begin() + top_k,
                                  expert_weights.end(),
                                  [](const std::pair<float, size_t>& a, const std::pair<float, size_t>& b) {
                                      // Ties go to the lower expert index, as in moe_router_fused
                                      return a.first > b.first || (a.first == b.first && a.second < b.second);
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
                        float silu = shared_gate[i] / (1.0f + std::exp(-shared_gate[i]));
                        shared_act[i] = silu * shared_up[i];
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
                                      // Ties go to the lower expert index, as in moe_router_fused
                                      return a.first > b.first || (a.first == b.first && a.second < b.second);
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

            // SwiGLU
            std::vector<float> act(inter_size);
            for (size_t i = 0; i < inter_size; ++i) {
                float silu = gate[i] / (1.0f + std::exp(-gate[i]));
                act[i] = silu * up[i];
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

// Whether the expert GEMMs run on dynamically quantized activations for these DYNAMIC_QUANTIZATION_GROUP_SIZE(_MAX)
// values: the activation groups are 128 or 64 values that divide the weight groups
static bool expects_moe_dyn_quan(uint64_t dq_group_size, uint64_t dq_group_size_max, size_t weight_group_size) {
    if (dq_group_size == 0 || dq_group_size > dq_group_size_max) {
        return false;
    }
    for (uint64_t act_group_size : {128, 64}) {
        if (act_group_size <= dq_group_size && weight_group_size % act_group_size == 0) {
            return true;
        }
    }
    return false;
}

struct Moe3GemmTestParams {
    size_t seq_len;
    bool is_u4;
    size_t hidden_size;
    size_t inter_size;
    size_t num_experts;
    size_t top_k;
    size_t group_size;
    bool is_signed = false;
    size_t lru_expert_num = 0;        // > 0: expert weights are offloaded to disk (OFFLOAD_RATIO path)
    bool per_expert_prefill = false;  // true: disable grouped GEMM for prefill
    size_t routed_experts = 0;        // > 0: tokens are routed only to the first routed_experts experts
    size_t executions = 1;            // > 1: execute() again on new inputs of the same shape
    bool enable_les = false;
    bool profiling = false;
    bool exhaustive_masks = false;
    bool proxy_router = false;
    bool proxy_fc_bias = false;
    bool proxy_perfect_recall = false;
    bool proxy_prefetch = false;
    bool proxy_compressed = false;
    bool proxy_runtime_kernels = false;
    bool proxy_decode_first = false;
    uint64_t dq_group_size = UINT64_MAX;
    uint64_t dq_group_size_max = UINT64_MAX;
    size_t dq_threshold = 32;  // GPU_MOE_DYNAMIC_QUANTIZATION_THRESHOLD
};

static Moe3GemmTestParams with_dynamic_quantization(Moe3GemmTestParams params,
                                                    uint64_t group_size,
                                                    uint64_t max_group_size = UINT64_MAX,
                                                    size_t threshold = 32) {
    params.dq_group_size = group_size;
    params.dq_group_size_max = max_group_size;
    params.dq_threshold = threshold;
    return params;
}

class scoped_moe_env {
public:
    scoped_moe_env(const char* name, const char* value) : _name(name) {
        if (const auto* previous = std::getenv(name)) {
            _had_previous = true;
            _previous = previous;
        }
#ifdef _WIN32
        _putenv_s(name, value);
#else
        ::setenv(name, value, 1);
#endif
    }
    ~scoped_moe_env() {
#ifdef _WIN32
        _putenv_s(_name.c_str(), _had_previous ? _previous.c_str() : "");
#else
        if (_had_previous) {
            ::setenv(_name.c_str(), _previous.c_str(), 1);
        } else {
            ::unsetenv(_name.c_str());
        }
#endif
    }
    scoped_moe_env(const scoped_moe_env&) = delete;
    scoped_moe_env& operator=(const scoped_moe_env&) = delete;

private:
    std::string _name;
    std::string _previous;
    bool _had_previous = false;
};

class moe_3gemm_compressed_gpu_random : public ::testing::TestWithParam<std::tuple<cldnn::MoERouterFused::RoutingType, Moe3GemmTestParams>> {
protected:
    std::filesystem::path offload_weights_path;
    void TearDown() override {
        if (!offload_weights_path.empty()) {
            std::error_code error;
            std::filesystem::remove(offload_weights_path, error);
            EXPECT_FALSE(error) << error.message();
        }
    }
};

TEST_P(moe_3gemm_compressed_gpu_random, moe_accuracy_test_random) {
    const auto& [routing_type, param] = GetParam();
    auto& engine = get_test_engine();
    if (param.proxy_router && engine.type() != engine_types::ocl) {
        GTEST_SKIP() << "LES proxy routing requires the OpenCL runtime";
    }
#ifndef ENABLE_ONEDNN_FOR_GPU
    if (param.proxy_router) {
        GTEST_SKIP() << "LES proxy routing requires oneDNN";
    }
#endif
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
    auto hidden_layout = hidden_states_mem->get_layout();
    auto routing_layout = routing_weights_mem->get_layout();
    if (param.proxy_decode_first) {
        hidden_layout.set_partial_shape({1, ov::Dimension::dynamic(), static_cast<int64_t>(config.hidden_size)});
        routing_layout.set_partial_shape({1, ov::Dimension::dynamic(), static_cast<int64_t>(config.num_experts)});
    }
    topology.add(input_layout("hidden_states", hidden_layout));
    topology.add(input_layout("routing_weights", routing_layout));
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

    if (param.proxy_router) {
        const auto compressed_type = param.is_u4 ? data_types::u4 : data_types::u8;
        auto router_weight_memory =
            engine.allocate_memory(layout{ov::PartialShape{static_cast<int64_t>(config.num_experts), static_cast<int64_t>(config.hidden_size)},
                                          param.proxy_compressed ? compressed_type : data_types::f16,
                                          format::bfyx});
        auto router_weights = param.proxy_perfect_recall ? std::vector<ov::float16>(config.num_experts * config.hidden_size, ov::float16(0.0F))
                                                         : rg.generate_random_1d<ov::float16>(config.num_experts * config.hidden_size, -0.25F, 0.25F, 1000);
        if (param.proxy_compressed) {
            auto quantized = rg.generate_random_1d<uint8_t>(router_weights.size(), 0, 15);
            if (param.proxy_perfect_recall) {
                std::fill(quantized.begin(), quantized.end(), 8);
            }
            set_values(router_weight_memory, ref.pack(quantized));
            const size_t groups = config.hidden_size / 64;
            auto scales = engine.allocate_memory(
                layout{ov::PartialShape{static_cast<int64_t>(config.num_experts), static_cast<int64_t>(groups)}, data_types::f16, format::fbyx});
            set_values(scales, rg.generate_random_1d<ov::float16>(config.num_experts * groups, 0.01F, 0.1F, 1000));
            auto zeros = engine.allocate_memory(
                layout{ov::PartialShape{static_cast<int64_t>(config.num_experts), static_cast<int64_t>(groups)}, data_types::u8, format::fbyx});
            set_values(zeros, std::vector<uint8_t>(config.num_experts * groups, 8));
            topology.add(data("proxy_router_scales", scales), data("proxy_router_zeros", zeros));
        } else {
            set_values(router_weight_memory, router_weights);
        }
        get_test_stream().finish();
        topology.add(data("proxy_router_weights", router_weight_memory));
        std::string proxy_projection_bias_id;
        if (param.proxy_fc_bias) {
            proxy_projection_bias_id = "proxy_router_projection_bias";
            auto projection_bias = engine.allocate_memory(layout{ov::PartialShape{static_cast<int64_t>(config.num_experts)}, data_types::f16, format::bfyx});
            set_values(projection_bias, rg.generate_random_1d<ov::float16>(config.num_experts, -0.1F, 0.1F, 1000));
            get_test_stream().finish();
            topology.add(data(proxy_projection_bias_id, projection_bias));
        }
        if (param.proxy_compressed) {
            topology.add(fully_connected("proxy_router_projection",
                                         input_info("moe_3gemm_fused_compressed"),
                                         "proxy_router_weights",
                                         proxy_projection_bias_id,
                                         "proxy_router_scales",
                                         "proxy_router_zeros",
                                         data_types::f16,
                                         3));
        } else {
            topology.add(
                fully_connected("proxy_router_projection", input_info("moe_3gemm_fused_compressed"), "proxy_router_weights", proxy_projection_bias_id, 3));
        }
        MoERouterFused::Config proxy_router_config;
        proxy_router_config.num_expert = config.num_experts;
        proxy_router_config.top_k = config.top_k;
        proxy_router_config.routing_type = routing_type;
        std::vector<input_info> proxy_router_inputs{input_info("proxy_router_projection")};
        if (routing_type == MoERouterFused::RoutingType::SIGMOID_BIAS) {
            auto proxy_routing_bias = engine.allocate_memory(layout{ov::PartialShape{static_cast<int64_t>(config.num_experts)}, data_types::f16, format::bfyx});
            set_values(proxy_routing_bias, routing_bias_data);
            get_test_stream().finish();
            topology.add(data("proxy_routing_bias", proxy_routing_bias));
            auto proxy_routing_eps = engine.allocate_memory(layout{ov::PartialShape{1}, data_types::f16, format::bfyx});
            set_values(proxy_routing_eps, {routing_eps_val});
            get_test_stream().finish();
            topology.add(data("proxy_routing_eps", proxy_routing_eps));
            proxy_router_inputs.emplace_back("proxy_routing_bias");
            proxy_router_inputs.emplace_back("proxy_routing_eps");
        }
        topology.add(moe_router_fused("proxy_router", proxy_router_inputs, proxy_router_config));
        auto proxy_target_inputs = moe_inputs;
        proxy_target_inputs[0] = input_info("moe_3gemm_fused_compressed");
        proxy_target_inputs[1] = input_info("proxy_router", 0);
        proxy_target_inputs[2] = input_info("proxy_router", 1);
        ASSERT_EQ(group_num, 1U);
        ASSERT_EQ(group_num2, 1U);
        offload_weights_path =
            std::filesystem::temp_directory_path() / ("moe_proxy_les_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".bin");
        std::ofstream file(offload_weights_path, std::ios::binary);
        ASSERT_TRUE(file.is_open());
        std::vector<size_t> offsets;
        for (const auto& memory : std::vector<memory::ptr>{w0_weight_mem, w1_weight_mem, w2_weight_mem}) {
            offsets.push_back(static_cast<size_t>(file.tellp()));
            std::vector<uint8_t> bytes(memory->size());
            memory->copy_to(get_test_stream(), bytes.data(), 0, 0, bytes.size(), true);
            file.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        }
        file.close();
        ASSERT_TRUE(file.good());
        const std::vector<memory::ptr>
            target_weights{w0_weight_mem, w0_scale_mem, w0_zp_mem, w1_weight_mem, w1_scale_mem, w1_zp_mem, w2_weight_mem, w2_scale_mem, w2_zp_mem};
        for (size_t index = 0; index < target_weights.size(); index += 3) {
            auto full_layout = target_weights[index]->get_layout();
            auto partial_shape = full_layout.get_partial_shape();
            partial_shape[0] = param.lru_expert_num;
            auto partial_layout = full_layout;
            partial_layout.set_partial_shape(partial_shape);
            auto backing = engine.allocate_memory(partial_layout, engine.get_preferred_memory_allocation_type(), false);
            const auto id = "proxy_partial_" + std::to_string(index);
            topology.add(data(id, engine.reinterpret_buffer(*backing, full_layout), true, partial_layout.bytes_count()));
            proxy_target_inputs[3 + index] = input_info(id);
        }
        auto target = moe_3gemm_fused_compressed("proxy_target", proxy_target_inputs, moe_config);
        target._otd.lru_expert_num = param.lru_expert_num;
        target._otd.weight_bin_offsets = offsets;
        target._otd.weights_path = offload_weights_path;
        topology.add(target);
    }

    auto net_config = get_test_default_config(engine);
    net_config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    if (param.per_expert_prefill) {
        net_config.set_property(ov::intel_gpu::moe_use_grouped_gemm_prefill(false));
    }
    if (param.enable_les) {
        net_config.set_property({ov::intel_gpu::moe_lookahead_prefetch(true),
                                 ov::enable_profiling(param.profiling),
                                 ov::intel_gpu::offload_ratio(param.proxy_router ? 50 : 0),
                                 ov::num_streams(1)});
    }
    std::unique_ptr<scoped_moe_env> prediction_compare_env;
    std::unique_ptr<scoped_moe_env> prediction_perf_env;
    if (param.proxy_router) {
        net_config.set_property(
            ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"proxy_router_projection", {format::bfyx, "", impl_types::onednn}}}));
        net_config.set_property(ov::weights_path(offload_weights_path.string()));
        prediction_compare_env = std::make_unique<scoped_moe_env>("OV_GPU_LES_PREDICT_COMPARE", "1");
        prediction_perf_env = std::make_unique<scoped_moe_env>("MOE_OTD_PERF_LOG", "1");
    }
    cldnn::topology baseline_topology;
    if (param.proxy_router) {
        for (const auto& entry : topology.get_primitives()) {
            baseline_topology.add_primitive(entry.second->clone());
        }
    }
    net_config.set_user_property(ov::hint::dynamic_quantization_group_size(param.dq_group_size));
    net_config.set_user_property(ov::intel_gpu::hint::dynamic_quantization_group_size_max(param.dq_group_size_max));
    net_config.set_property(ov::intel_gpu::moe_dynamic_quantization_threshold(param.dq_threshold));
    network network(engine, topology, net_config);
#ifdef OV_GPU_WITH_OCL_RT
    auto lookahead = ov::intel_gpu::ocl::moe::LookaheadRegistry::acquire(network);
    if (!param.proxy_router) {
        EXPECT_EQ(lookahead, nullptr);
    }
#endif
    network.set_input_data("hidden_states", hidden_states_mem);
    network.set_input_data("routing_weights", routing_weights_mem);

    // When all routed experts fit in the resident slots, the batched GEMV kernels (seq_len <= 32)
    // read remapped slot ids from a host buffer. They may still be running when
    // execute() returns, so the buffer must stay alive. A later call of the same size reuses it.
    const size_t slot_id_bytes = config.seq_len * config.top_k * sizeof(uint32_t);
    const bool fits_resident_slots = config.seq_len * config.top_k <= param.lru_expert_num;
    const bool reads_slot_ids = config.seq_len <= 32;
    const bool checks_slot_ids = param.lru_expert_num > 0 && fits_resident_slots && reads_slot_ids;
#ifdef OV_GPU_WITH_OCL_RT
    if (param.proxy_router) {
        ASSERT_NE(lookahead, nullptr);
        auto links = lookahead->links();
        ASSERT_EQ(links.size(), 2U);
        EXPECT_EQ(links.back().status, program::les_router_status::supported);
        EXPECT_EQ(links.back().chain.source_moe, "moe_3gemm_fused_compressed");
        EXPECT_EQ(links.back().chain.target_moe, "proxy_target");
        EXPECT_EQ(links.back().router, "proxy_router");
        const auto* projection = network.get_primitive(links.back().projection).get();
        if (param.proxy_decode_first) {
            ASSERT_EQ(config.seq_len, 1U);
            ASSERT_TRUE(network.get_primitive(links.back().projection)->is_dynamic());
            ASSERT_TRUE(network.get_primitive(links.back().router)->is_dynamic());

            auto outputs = network.execute();
            auto baseline_config = net_config.clone();
            baseline_config.set_property(ov::intel_gpu::moe_lookahead_prefetch(false));
            cldnn::network baseline(engine, baseline_topology, baseline_config);
            baseline.set_input_data("hidden_states", hidden_states_mem);
            baseline.set_input_data("routing_weights", routing_weights_mem);
            auto baseline_outputs = baseline.execute();
            mem_lock<ov::float16, mem_lock_type::read> values(outputs.at("proxy_target").get_memory(), network.get_stream());
            mem_lock<ov::float16, mem_lock_type::read> reference(baseline_outputs.at("proxy_target").get_memory(), baseline.get_stream());
            for (size_t index = 0; index < config.hidden_size; ++index) {
                EXPECT_EQ(std::memcmp(&values[index], &reference[index], sizeof(ov::float16)), 0) << index;
            }
            return;
        }
        ASSERT_TRUE(projection->get_impl() && projection->get_impl()->is_onednn());
        const auto* next_layer = lookahead->get_next_layer(network.get_primitive("moe_3gemm_fused_compressed").get());
        ASSERT_NE(next_layer, nullptr);
        EXPECT_TRUE(next_layer->is_supported);
        EXPECT_EQ(next_layer->moe_inst, network.get_primitive("proxy_target").get());
        EXPECT_EQ(next_layer->router_fc_inst, projection);
        EXPECT_EQ(next_layer->weight_mem, network.get_primitive(links.back().weights)->output_memory_ptr());
        EXPECT_EQ(lookahead->get_next_layer(network.get_primitive("proxy_target").get()), nullptr);
        EXPECT_EQ(lookahead->get_next_layer(nullptr), nullptr);
        EXPECT_TRUE(network.get_config().get_moe_lookahead_prefetch());
        if (param.proxy_runtime_kernels) {
            auto router = network.get_primitive("proxy_router");
            auto binaries = router->get_impl()->get_kernels();
            cldnn::kernels_cache::compiled_kernels compiled;
            auto& kernels = compiled[*router->get_impl_params()];
            for (size_t index = 0; index < binaries.size(); ++index) {
                kernels.emplace_back(binaries[index], index);
            }
            router->get_impl()->set_kernels(std::move(compiled));
        }
        auto predicted_outputs = network.execute();
        const auto state = lookahead->prediction("proxy_target");
        ASSERT_NE(state.hidden, nullptr);
        ASSERT_NE(state.hidden_ready, nullptr);
        ASSERT_NE(state.prediction_ready, nullptr);
        ASSERT_NE(state.predicted_indices, nullptr);
        EXPECT_TRUE(engine.is_the_same_buffer(*state.hidden, *network.get_primitive("moe_3gemm_fused_compressed")->input_memory_ptr(0)));
        state.prediction_ready->wait();
        auto actual_indices = network.get_primitive("proxy_router")->output_memory_ptr(1);
        EXPECT_FALSE(engine.is_the_same_buffer(*state.predicted_indices, *actual_indices));
        mem_lock<uint32_t, mem_lock_type::read> predicted_ids(state.predicted_indices, network.get_stream());
        mem_lock<uint32_t, mem_lock_type::read> actual_ids(actual_indices, network.get_stream());
        size_t prediction_matches = 0;
        for (size_t index = 0; index < config.top_k; ++index) {
            EXPECT_LT(predicted_ids[index], config.num_experts) << index;
            EXPECT_LT(actual_ids[index], config.num_experts) << index;
            if (predicted_ids[index] == actual_ids[index]) {
                ++prediction_matches;
            }
        }
        EXPECT_LE(prediction_matches, config.top_k);
        if (param.proxy_perfect_recall) {
            EXPECT_EQ(prediction_matches, config.top_k);
        }
        std::vector<ov::float16> prior_source_output(config.hidden_size);
        network.get_primitive("moe_3gemm_fused_compressed")
            ->output_memory_ptr()
            ->copy_to(network.get_stream(), prior_source_output.data(), 0, 0, prior_source_output.size() * sizeof(ov::float16), true);

        auto baseline_config = net_config.clone();
        baseline_config.set_property(ov::intel_gpu::moe_lookahead_prefetch(false));
        cldnn::network baseline(engine, baseline_topology, baseline_config);
        baseline.set_input_data("hidden_states", hidden_states_mem);
        baseline.set_input_data("routing_weights", routing_weights_mem);
        auto baseline_outputs = baseline.execute();
        auto baseline_result = baseline_outputs.begin()->second.get_memory();
        auto predicted_result = predicted_outputs.begin()->second.get_memory();
        mem_lock<ov::float16, mem_lock_type::read> baseline_values(baseline_result, baseline.get_stream());
        mem_lock<ov::float16, mem_lock_type::read> predicted_values(predicted_result, network.get_stream());
        for (size_t index = 0; index < config.hidden_size; ++index) {
            EXPECT_EQ(std::memcmp(&baseline_values[index], &predicted_values[index], sizeof(ov::float16)), 0) << index;
        }

        if (param.proxy_prefetch) {
            std::stringstream serialized;
            BinaryOutputBuffer output_buffer(serialized);
            output_buffer.set_stream(network.get_stream_ptr().get());
            network.get_program()->save(output_buffer);
            serialized.seekg(0);
            BinaryInputBuffer input_buffer(serialized, engine);
            auto imported_program = std::make_shared<program>(engine, net_config);
            imported_program->load(input_buffer);
            cldnn::network imported(imported_program);
            auto imported_lookahead = ov::intel_gpu::ocl::moe::LookaheadRegistry::acquire(imported);
            ASSERT_NE(imported_lookahead, nullptr);
            auto imported_links = imported_lookahead->links();
            ASSERT_EQ(imported_links.size(), 2U);
            EXPECT_EQ(imported_links.back().status, program::les_router_status::supported);
            imported.set_input_data("hidden_states", hidden_states_mem);
            imported.set_input_data("routing_weights", routing_weights_mem);
            auto imported_outputs = imported.execute();
            const auto imported_state = imported_lookahead->prediction("proxy_target");
            ASSERT_NE(imported_state.prediction_ready, nullptr);
            imported_state.prediction_ready->wait();
            auto imported_result = imported_outputs.begin()->second.get_memory();
            mem_lock<ov::float16, mem_lock_type::read> imported_values(imported_result, imported.get_stream());
            for (size_t index = 0; index < config.hidden_size; ++index) {
                EXPECT_EQ(std::memcmp(&baseline_values[index], &imported_values[index], sizeof(ov::float16)), 0) << "Imported proxy output mismatch " << index;
            }
        }

        auto prior_snapshot = state.hidden;
        auto prior_prediction = state.prediction_ready;
        std::vector<uint32_t> prior_proxy_ids(config.top_k);
        std::vector<uint32_t> prior_router_ids(config.top_k);
        state.prediction_ready->wait();
        state.predicted_indices->copy_to(network.get_stream(), prior_proxy_ids.data(), 0, 0, prior_proxy_ids.size() * sizeof(uint32_t), true);
        network.get_primitive("proxy_router")
            ->output_memory_ptr(1)
            ->copy_to(network.get_stream(), prior_router_ids.data(), 0, 0, prior_router_ids.size() * sizeof(uint32_t), true);
        lookahead->prefetcher().drain();
        ASSERT_TRUE(state.consumed->load(std::memory_order_acquire));
        auto next_outputs = network.execute();
        auto next_state = lookahead->prediction("proxy_target");
        ASSERT_NE(next_state.hidden, nullptr);
        ASSERT_NE(next_state.prediction_ready, nullptr);
        EXPECT_TRUE(engine.is_the_same_buffer(*next_state.hidden, *prior_snapshot));
        EXPECT_NE(next_state.prediction_ready, prior_prediction);
        next_state.prediction_ready->wait();
        std::vector<uint32_t> next_proxy_ids(config.top_k);
        std::vector<uint32_t> next_router_ids(config.top_k);
        next_state.predicted_indices->copy_to(network.get_stream(), next_proxy_ids.data(), 0, 0, next_proxy_ids.size() * sizeof(uint32_t), true);
        network.get_primitive("proxy_router")
            ->output_memory_ptr(1)
            ->copy_to(network.get_stream(), next_router_ids.data(), 0, 0, next_router_ids.size() * sizeof(uint32_t), true);
        EXPECT_EQ(next_proxy_ids, prior_proxy_ids);
        EXPECT_EQ(next_router_ids, prior_router_ids);
        auto next_result = next_outputs.begin()->second.get_memory();
        mem_lock<ov::float16, mem_lock_type::read> next_values(next_result, network.get_stream());
        for (size_t index = 0; index < config.hidden_size; ++index) {
            EXPECT_EQ(std::memcmp(&baseline_values[index], &next_values[index], sizeof(ov::float16)), 0) << "Repeated proxy output mismatch " << index;
        }
        return;
    }

#endif
    auto les_links = network.get_program()->get_les_moe_links();
    if (param.enable_les) {
        ASSERT_EQ(les_links.size(), 1U);
        EXPECT_EQ(les_links.front().target_moe, "moe_3gemm_fused_compressed");
        EXPECT_EQ(les_links.front().status, cldnn::program::les_link_status::no_predecessor);
        EXPECT_FALSE(les_links.front().target_hidden.empty());
        EXPECT_TRUE(les_links.front().source_moe.empty());
    } else {
        EXPECT_TRUE(les_links.empty());
    }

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

    // Resident prefill on the OneDNN grouped GEMM quantizes the activations for u4 weights; u8 ones have a zero point
    const bool dyn_quan = net_config.get_moe_use_grouped_gemm_prefill() && param.lru_expert_num == 0 && config.seq_len > 32 &&
                          config.seq_len > param.dq_threshold && engine.get_device_info().arch >= gpu_arch::xe2 && param.is_u4 &&
                          expects_moe_dyn_quan(param.dq_group_size, param.dq_group_size_max, config.group_size);
    const auto moe_inst = network.get_primitive("moe_3gemm_fused_compressed");
    const auto executed_kernels = moe_inst->get_impl()->get_kernels_dump_info(*moe_inst->get_impl_params()).get_entries();
    for (const char* kernel_name : {"moe_3gemm_dyn_quan_quantize_gate_up", "moe_3gemm_dyn_quan_quantize_down", "moe_gather_ref_prefill_gather_i8"}) {
        ASSERT_EQ(executed_kernels.find(kernel_name) != std::string::npos, dyn_quan) << kernel_name << ", executed kernels: " << executed_kernels;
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
                                                              Moe3GemmTestParams{48, false, 128, 256, 4, 2, 128},
                                                              // u4 prefill on f16 activations
                                                              Moe3GemmTestParams{48, true, 128, 256, 4, 2, 128, false, 0, 1, 0})));

INSTANTIATE_TEST_SUITE_P(smoke_les_p4_proxy,
                         moe_3gemm_compressed_gpu_random,
                         ::testing::Combine(::testing::Values(cldnn::MoERouterFused::RoutingType::SOFTMAX, cldnn::MoERouterFused::RoutingType::SIGMOID_BIAS),
                                            ::testing::ValuesIn([] {
                                                std::vector<Moe3GemmTestParams> parameters;
                                                for (size_t variant = 0; variant < 4; ++variant) {
                                                    Moe3GemmTestParams parameter{1, true, 128, 128, 16, 8, 128};
                                                    parameter.enable_les = true;
                                                    parameter.lru_expert_num = parameter.top_k + 1;
                                                    parameter.proxy_router = true;
                                                    parameter.proxy_fc_bias = variant == 1;
                                                    parameter.proxy_perfect_recall = variant >= 2;
                                                    parameter.proxy_prefetch = variant == 3;
                                                    parameters.push_back(parameter);
                                                }
                                                return parameters;
                                            }())));

INSTANTIATE_TEST_SUITE_P(smoke_les_resident,
                         moe_3gemm_compressed_gpu_random,
                         ::testing::Combine(::testing::Values(cldnn::MoERouterFused::RoutingType::SOFTMAX, cldnn::MoERouterFused::RoutingType::SIGMOID_BIAS),
                                            ::testing::ValuesIn([] {
                                                std::vector<Moe3GemmTestParams> parameters;
                                                for (size_t tokens : {size_t{1}, size_t{4}}) {
                                                    Moe3GemmTestParams parameter{tokens, true, 256, 256, 4, 2, 128};
                                                    parameter.enable_les = true;
                                                    parameters.push_back(parameter);
                                                }
                                                return parameters;
                                            }())));

INSTANTIATE_TEST_SUITE_P(smoke_les_p4_compressed_proxy,
                         moe_3gemm_compressed_gpu_random,
                         ::testing::Combine(::testing::Values(cldnn::MoERouterFused::RoutingType::SOFTMAX, cldnn::MoERouterFused::RoutingType::SIGMOID_BIAS),
                                            ::testing::ValuesIn([] {
                                                std::vector<Moe3GemmTestParams> parameters;
                                                for (bool u4 : {false, true}) {
                                                    for (bool perfect : {false, true}) {
                                                        Moe3GemmTestParams parameter{1, u4, 128, 128, 16, 8, 128};
                                                        parameter.enable_les = true;
                                                        parameter.lru_expert_num = parameter.top_k + 1;
                                                        parameter.proxy_router = true;
                                                        parameter.proxy_compressed = true;
                                                        parameter.proxy_runtime_kernels = true;
                                                        parameter.proxy_perfect_recall = perfect;
                                                        parameters.push_back(parameter);
                                                    }
                                                }
                                                return parameters;
                                            }())));

INSTANTIATE_TEST_SUITE_P(smoke_les_p4_runtime_proxy,
                         moe_3gemm_compressed_gpu_random,
                         ::testing::Combine(::testing::Values(cldnn::MoERouterFused::RoutingType::SOFTMAX, cldnn::MoERouterFused::RoutingType::SIGMOID_BIAS),
                                            ::testing::ValuesIn([] {
                                                std::vector<Moe3GemmTestParams> parameters;
                                                for (bool bias : {false, true}) {
                                                    Moe3GemmTestParams parameter{1, true, 128, 128, 16, 8, 128};
                                                    parameter.enable_les = true;
                                                    parameter.lru_expert_num = parameter.top_k + 1;
                                                    parameter.proxy_router = true;
                                                    parameter.proxy_fc_bias = bias;
                                                    parameter.proxy_runtime_kernels = true;
                                                    parameters.push_back(parameter);
                                                }
                                                Moe3GemmTestParams small_case{1, true, 128, 128, 4, 2, 128};
                                                small_case.enable_les = true;
                                                small_case.profiling = true;
                                                small_case.lru_expert_num = small_case.top_k + 1;
                                                small_case.proxy_router = true;
                                                small_case.proxy_runtime_kernels = true;
                                                parameters.push_back(small_case);
                                                return parameters;
                                            }())));

#if defined(OV_GPU_WITH_OCL_RT) && defined(ENABLE_ONEDNN_FOR_GPU)
INSTANTIATE_TEST_SUITE_P(smoke_les_proxy_decode_first,
                         moe_3gemm_compressed_gpu_random,
                         ::testing::Combine(::testing::Values(cldnn::MoERouterFused::RoutingType::SOFTMAX), ::testing::Values([] {
                                                Moe3GemmTestParams parameter{1, true, 128, 128, 16, 8, 128};
                                                parameter.enable_les = true;
                                                parameter.lru_expert_num = 8;
                                                parameter.proxy_router = true;
                                                parameter.proxy_decode_first = true;
                                                return parameter;
                                            }())));
#endif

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
                                                              Moe3GemmTestParams{1, false, 256, 512, 4, 2, 64},
                                                              // GGUF 32-weight groups: inside one GEMV iteration on 32-wide subgroups.
                                                              // An inter_size of 192 is no multiple of 4 * 32: 2 elements per lane there.
                                                              Moe3GemmTestParams{1, true, 128, 192, 4, 2, 32},
                                                              Moe3GemmTestParams{1, false, 128, 192, 4, 2, 32},
                                                              Moe3GemmTestParams{1, true, 128, 256, 4, 2, 32},
                                                              Moe3GemmTestParams{1, false, 128, 256, 4, 2, 32},
                                                              Moe3GemmTestParams{48, true, 128, 256, 4, 2, 32})));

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
                                                              Moe3GemmTestParams{2, true, 256, 256, 8, 2, 256, false, 4, false, 0, 2},
                                                              Moe3GemmTestParams{1, true, 256, 256, 8, 2, 256, false, 1})));

class moe_3gemm_compressed_gpu_u4 : public ::testing::TestWithParam<cldnn::MoERouterFused::RoutingType> {};

class moe_3gemm_compressed_gpu_shared_random : public ::testing::TestWithParam<Moe3GemmTestParams> {
protected:
    std::filesystem::path offload_weights_path;
    void TearDown() override {
        if (!offload_weights_path.empty()) {
            std::error_code error;
            std::filesystem::remove(offload_weights_path, error);
            EXPECT_FALSE(error) << error.message();
        }
    }
};

TEST_P(moe_3gemm_compressed_gpu_shared_random, moe_accuracy_test_shared_expert_random) {
    auto param = GetParam();
    auto& engine = get_test_engine();
    if (param.lru_expert_num > 0 && engine.type() != engine_types::ocl) {
        GTEST_SKIP() << "Shared expert offload tests require the OpenCL runtime";
    }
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
    routing_weights_mem = engine.reinterpret_buffer(
        *routing_weights_mem,
        layout{ov::PartialShape{static_cast<int64_t>(config.batch_size), static_cast<int64_t>(config.seq_len), static_cast<int64_t>(config.num_experts)},
               data_types::f16,
               format::bfyx});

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
    cldnn::topology offload_topology;
    if (param.lru_expert_num > 0) {
        for (const auto& entry : topology.get_primitives()) {
            offload_topology.add_primitive(entry.second->clone());
        }
    }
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
    if (param.lru_expert_num > 0) {
        offload_weights_path =
            std::filesystem::temp_directory_path() / ("moe_shared_les_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".bin");
        std::ofstream file(offload_weights_path, std::ios::binary);
        ASSERT_TRUE(file.is_open());
        std::vector<size_t> offsets;
        const std::vector<memory::ptr> routed_weights{w0_weight_mem, w1_weight_mem, w2_weight_mem};
        for (const auto& memory : routed_weights) {
            offsets.push_back(static_cast<size_t>(file.tellp()));
            std::vector<uint8_t> bytes(memory->size());
            memory->copy_to(get_test_stream(), bytes.data(), 0, 0, bytes.size(), true);
            if (memory->get_layout().format == format::byfx) {
                const auto shape = memory->get_layout().get_shape();
                const size_t channels = shape[1];
                const size_t groups = shape[2];
                const size_t bits = ov::element::Type(memory->get_layout().data_type).bitwidth();
                const auto grouped = bytes;
                for (size_t expert = 0; expert < config.num_experts; ++expert) {
                    for (size_t channel = 0; channel < channels; ++channel) {
                        for (size_t group = 0; group < groups; ++group) {
                            const size_t source = (expert * groups + group) * channels + channel;
                            const size_t destination = (expert * channels + channel) * groups + group;
                            if (bits == 4) {
                                const uint8_t value = (grouped[source / 2] >> ((source % 2) * 4)) & 0x0f;
                                const size_t shift = (destination % 2) * 4;
                                bytes[destination / 2] = static_cast<uint8_t>((bytes[destination / 2] & ~(0x0f << shift)) | (value << shift));
                            } else {
                                std::memcpy(bytes.data() + destination * (bits / 8), grouped.data() + source * (bits / 8), bits / 8);
                            }
                        }
                    }
                }
            }
            file.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        }
        file.close();
        ASSERT_TRUE(file.good());
        auto offloaded = *std::static_pointer_cast<moe_3gemm_fused_compressed>(offload_topology.at("moe_3gemm_fused_compressed"));
        offloaded._otd.lru_expert_num = param.lru_expert_num;
        offloaded._otd.weight_bin_offsets = offsets;
        offloaded._otd.weights_path = offload_weights_path;
        cldnn::topology split_topology;
        std::set<primitive_id> partial_ids;
        for (size_t index = 0; index < routed_weights.size(); ++index) {
            const auto id = offloaded.input[3 + 3 * index].pid;
            auto full_layout = routed_weights[index]->get_layout();
            auto partial_layout = full_layout;
            auto partial_shape = full_layout.get_partial_shape();
            partial_shape[0] = param.lru_expert_num;
            partial_layout.set_partial_shape(partial_shape);
            auto backing = engine.allocate_memory(partial_layout, engine.get_preferred_memory_allocation_type(), false);
            split_topology.add(data(id, engine.reinterpret_buffer(*backing, full_layout), true, partial_layout.bytes_count()));
            partial_ids.insert(id);
        }
        for (const auto& entry : offload_topology.get_primitives()) {
            if (entry.first != offloaded.id && !partial_ids.count(entry.first)) {
                split_topology.add_primitive(entry.second);
            }
        }
        split_topology.add(offloaded);
        auto split_config = net_config.clone();
        split_config.set_property(
            {ov::intel_gpu::moe_lookahead_prefetch(param.enable_les), ov::intel_gpu::offload_ratio(50),
             ov::enable_profiling(param.profiling), ov::num_streams(1)});
        if (param.hidden_size == 2048) {
            split_config.set_property(ov::intel_gpu::queue_type(QueueTypes::out_of_order), ov::intel_gpu::use_onednn(false));
        }
        const auto* wave_env = std::getenv("MOE_SLOTS_SPLIT_WAVE");
        const bool split_wave = wave_env == nullptr || std::strcmp(wave_env, "0") != 0;
        const bool compare_resident = param.enable_les &&
                                      (param.lru_expert_num >= param.num_experts || (param.seq_len == 1 && split_wave));
        std::vector<ov::float16> expected_values;
        if (compare_resident) {
            expected_values.assign(output_ptr.data(), output_ptr.data() + ref_output.size());
        }
        if (param.enable_les && param.seq_len > 1 && !split_wave) {
            expected_values.resize(ref_output.size());
            cldnn::topology control_topology;
            for (const auto& entry : split_topology.get_primitives()) {
                control_topology.add_primitive(entry.second->clone());
            }
            auto control_config = split_config.clone();
            control_config.set_property(ov::intel_gpu::moe_lookahead_prefetch(false));
            cldnn::network control(engine, control_topology, control_config);
            control.set_input_data("hidden_states", hidden_states_mem);
            control.set_input_data("routing_weights", routing_weights_mem);
            auto result = control.execute().begin()->second.get_memory();
            result->copy_to(control.get_stream(), expected_values.data(), 0, 0, expected_values.size() * sizeof(ov::float16), true);
            for (size_t index = 0; index < ref_output.size(); ++index) {
                EXPECT_NEAR(static_cast<float>(expected_values[index]), static_cast<float>(ref_output[index]), tolerance);
            }
        }
        cldnn::network split(engine, split_topology, split_config);
        split.set_input_data("hidden_states", hidden_states_mem);
        split.set_input_data("routing_weights", routing_weights_mem);
        for (size_t iteration = 0; iteration < 3; ++iteration) {
            auto result = split.execute().begin()->second.get_memory();
            cldnn::mem_lock<ov::float16, mem_lock_type::read> values(result, split.get_stream());
            if (!param.enable_les) {
                const auto inst = split.get_primitive(offloaded.id);
                const auto kernels = inst->get_impl()->get_kernels_dump_info(*inst->get_impl_params()).get_entries();
                EXPECT_EQ(kernels.find("mlp_gate_up") != std::string::npos, split_wave) << kernels;
                EXPECT_EQ(kernels.find("mlp_down") != std::string::npos, split_wave) << kernels;
            }
            if (expected_values.empty()) {
                for (size_t index = 0; index < ref_output.size(); ++index) {
                    ASSERT_NEAR(static_cast<float>(values[index]), static_cast<float>(ref_output[index]), tolerance);
                }
                expected_values.assign(values.data(), values.data() + ref_output.size());
            }
            for (size_t index = 0; index < ref_output.size(); ++index) {
                ASSERT_EQ(std::memcmp(&values[index], &expected_values[index], sizeof(ov::float16)), 0)
                    << "Shared split mismatch " << index << ", iteration " << iteration;
            }
        }
    }
}

INSTANTIATE_TEST_SUITE_P(smoke_batched_gemv_offload_shared,
                         moe_3gemm_compressed_gpu_shared_random,
                         ::testing::Values(Moe3GemmTestParams{1, true, 128, 128, 4, 2, 128, false, 1},
                                           Moe3GemmTestParams{4, true, 128, 128, 4, 2, 128, false, 1}));

INSTANTIATE_TEST_SUITE_P(smoke_les_p3_shared, moe_3gemm_compressed_gpu_shared_random, ::testing::ValuesIn([] {
                             std::vector<Moe3GemmTestParams> parameters;
                             for (bool u4 : {false, true}) {
                                 for (size_t tokens : {1U, 4U}) {
                                     for (size_t capacity : {1U, 4U}) {
                                         for (bool profiling : {false, true}) {
                                             Moe3GemmTestParams params{tokens, u4, 128, 128, 4, 2, 128};
                                             params.enable_les = true;
                                             params.profiling = profiling;
                                             params.lru_expert_num = capacity;
                                             parameters.push_back(params);
                                         }
                                     }
                                 }
                             }
                             for (bool profiling : {false, true}) {
                                 Moe3GemmTestParams params{1, true, 2048, 512, 16, 8, 128};
                                 params.enable_les = true;
                                 params.profiling = profiling;
                                 params.lru_expert_num = params.top_k;
                                 parameters.push_back(params);
                             }
                             return parameters;
                         }()));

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
    net_config.set_user_property(ov::hint::dynamic_quantization_group_size(param.dq_group_size));
    net_config.set_user_property(ov::intel_gpu::hint::dynamic_quantization_group_size_max(param.dq_group_size_max));
    net_config.set_property(ov::intel_gpu::moe_dynamic_quantization_threshold(param.dq_threshold));
    network network(engine, topology, net_config);
    network.set_input_data("hidden_states", hidden_states_mem);
    network.set_input_data("routing_weights", routing_weights_mem);

    auto outputs = network.execute();
    auto output_prim = outputs.begin()->second.get_memory();
    get_test_stream().flush();
    cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output_prim, get_test_stream());

    // Prefill (above the batched GEMV threshold, 32) runs the OneDNN grouped GEMM, on quantized activations above
    // dq_threshold tokens
    const bool prefill = config.seq_len > 32;
    const bool dyn_quan = prefill && config.seq_len > param.dq_threshold && engine.get_device_info().arch >= gpu_arch::xe2 &&
                          expects_moe_dyn_quan(param.dq_group_size, param.dq_group_size_max, config.group_size);
    const auto moe_inst = network.get_primitive("moe_3gemm_fused_compressed");
    const auto executed_kernels = moe_inst->get_impl()->get_kernels_dump_info(*moe_inst->get_impl_params()).get_entries();
    for (const char* kernel_name : {"moe_3gemm_dyn_quan_quantize_gate_up", "moe_3gemm_dyn_quan_quantize_down", "moe_gather_ref_prefill_gather_i8"}) {
        ASSERT_EQ(executed_kernels.find(kernel_name) != std::string::npos, dyn_quan) << kernel_name << ", executed kernels: " << executed_kernels;
    }

    auto ref_output = routing_type == cldnn::MoERouterFused::RoutingType::SIGMOID_BIAS
                          ? ref.run_reference_sigmoid(hidden_states, routing_weights, routing_bias_data, routing_eps_val, w0_data, w1_data, w2_data)
                          : ref.run_reference_softmax(hidden_states, routing_weights, w0_data, w1_data, w2_data);

    const float base_tolerance = routing_type == cldnn::MoERouterFused::RoutingType::SIGMOID_BIAS ? 0.25f : 0.15f;
    const float tolerance = base_tolerance * std::max(1, static_cast<int>(config.hidden_size / 128));
    // The prefill cases reach outputs of tens, where the f16 grouped GEMM alone is ~1% off the f32 reference
    const float rel_tolerance = prefill ? 0.02f : 0.0f;
    for (size_t i = 0; i < ref_output.size(); ++i) {
        const float ref_value = static_cast<float>(ref_output[i]);
        ASSERT_NEAR(static_cast<float>(output_ptr[i]), ref_value, tolerance + rel_tolerance * std::abs(ref_value));
    }
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         moe_3gemm_compressed_gpu_symmetric_random,
                         ::testing::Combine(::testing::Values(cldnn::MoERouterFused::RoutingType::SOFTMAX, cldnn::MoERouterFused::RoutingType::SIGMOID_BIAS),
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
                                                              Moe3GemmTestParams{1, false, 128, 256, 4, 2, 64, true},
                                                              // Prefill (grouped GEMM) on dynamically quantized activations: per token,
                                                              // 256-, 128- and 64-value groups; and on f16 ones: 32-value groups (none
                                                              // supported), turned off, above the max, at most dq_threshold tokens
                                                              Moe3GemmTestParams{40, true, 128, 256, 4, 2, 128, true},
                                                              with_dynamic_quantization({40, false, 128, 256, 4, 2, 128, true}, 128),
                                                              with_dynamic_quantization({200, true, 256, 512, 4, 2, 128, true}, 256),
                                                              with_dynamic_quantization({200, false, 256, 512, 4, 2, 128, true}, 128),
                                                              with_dynamic_quantization({40, true, 128, 256, 4, 2, 64, true}, 64),
                                                              with_dynamic_quantization({40, true, 512, 512, 4, 2, 512, true}, 128),
                                                              with_dynamic_quantization({40, true, 128, 256, 4, 2, 128, true}, 32),
                                                              with_dynamic_quantization({40, true, 128, 256, 4, 2, 128, true}, 0),
                                                              with_dynamic_quantization({40, true, 128, 256, 4, 2, 128, true}, 128, 64),
                                                              with_dynamic_quantization({40, true, 128, 256, 4, 2, 128, true}, UINT64_MAX, UINT64_MAX, 40))));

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
    // Down symmetric (signed weights, no zero point) next to asymmetric gate/up, as GGUF Q8_0 / Q6_K down with Q4_K gate/up
    bool down_symmetric = false;
    size_t group_size = 128;
};

class moe_3gemm_compressed_gpu_mixed_dtype : public ::testing::TestWithParam<MoeMixedDtypeParams> {
public:
    static std::string GetTestCaseName(const testing::TestParamInfo<MoeMixedDtypeParams>& obj) {
        const auto& p = obj.param;
        return std::string(p.gate_up_u4 ? "gate_up_u4" : "gate_up_u8") + (p.down_u4 ? "_down_u4" : "_down_u8") + (p.down_symmetric ? "_sym" : "") + "_g" +
               std::to_string(p.group_size) + "_seq" + std::to_string(p.seq_len);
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
    config.group_size = param.group_size;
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
    std::vector<uint8_t> w2_q, w2_zp;
    std::vector<ov::float16> w2_scale;
    down_ref.config.is_signed = param.down_symmetric;
    if (param.down_symmetric) {
        std::tie(w2_q, w2_scale) = down_ref.quantize_symmetric(w2_data, config.num_experts, config.inter_size, config.hidden_size, config.group_size);
    } else {
        std::tie(w2_q, w2_scale, w2_zp) = down_ref.quantize(w2_data, config.num_experts, config.inter_size, config.hidden_size, config.group_size);
    }
    auto w2_qdq = down_ref.dequantize(w2_q, w2_scale, w2_zp, config.num_experts, config.inter_size, config.hidden_size, config.group_size);
    auto w0_qdq = gate_up_ref.dequantize(w0_q, w0_scale, w0_zp, config.num_experts, config.hidden_size, config.inter_size, config.group_size);
    auto w1_qdq = gate_up_ref.dequantize(w1_q, w1_scale, w1_zp, config.num_experts, config.hidden_size, config.inter_size, config.group_size);

    const int64_t E = static_cast<int64_t>(config.num_experts);
    const int64_t group_num = static_cast<int64_t>(config.hidden_size / config.group_size);
    const int64_t group_num2 = static_cast<int64_t>(config.inter_size / config.group_size);

    auto make_weight = [&](Moe3GemmReference& r, const std::vector<uint8_t>& q, int64_t ofm, int64_t G) {
        const bool is_signed = r.config.is_signed;
        auto dt = r.config.is_u4 ? (is_signed ? data_types::i4 : data_types::u4) : (is_signed ? data_types::i8 : data_types::u8);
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
    if (param.down_symmetric) {
        auto one_byte_mem = engine.allocate_memory(layout(ov::PartialShape{1}, data_types::u8, format::bfyx), false);
        topology.add(data("w2_zp", engine.reinterpret_buffer(*one_byte_mem, layout(ov::PartialShape{0}, data_types::dynamic, format::bfyx))));
    } else {
        topology.add(data("w2_zp", make_zp(down_ref, w2_zp, hidden, group_num2)));
    }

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
                             MoeMixedDtypeParams{33, true, false},
                             // GGUF Q4_K gate/up next to a Q8_0 (symmetric i8) down, 32-weight groups: decode and prefill.
                             MoeMixedDtypeParams{1, true, false, true, 32},
                             MoeMixedDtypeParams{33, true, false, true, 32}),
                         moe_3gemm_compressed_gpu_mixed_dtype::GetTestCaseName);

// u3 experts: decode on the moe_3gemm_int3 batched GEMV, prefill on the moe_3gemm_int3_gemm int8 GEMMs where dynamic
// quantization applies, on OneDNN grouped GEMM otherwise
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
    uint64_t dq_group_size = UINT64_MAX;
    uint64_t dq_group_size_max = UINT64_MAX;
    size_t dq_threshold = 0;  // GPU_MOE_DYNAMIC_QUANTIZATION_THRESHOLD, 0: quantize at every token count
    bool gpu_mask_gen_prefill = false;
    data_types zp_type = data_types::u8;
    bool zp_scalar = false;                 // one zero point for all the experts, channels and groups
    bool misaligned_hidden_states = false;  // hidden states in a USM view 2 bytes into its allocation

    Moe3GemmU3TestParams with_zp(data_types type, bool scalar) const {
        auto p = *this;
        p.zp_type = type;
        p.zp_scalar = scalar;
        return p;
    }
    Moe3GemmU3TestParams with_misaligned_hidden_states() const {
        auto p = *this;
        p.misaligned_hidden_states = true;
        return p;
    }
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
            const auto shape = param.zp_scalar ? ov::PartialShape{1} : ov::PartialShape{E, n, groups, 1};
            auto mem = engine.allocate_memory(layout{shape, param.zp_type, param.zp_scalar ? format::bfyx : format::byfx});
            // Zero points are in [0, 7], so their u8 and i8 bytes are the same
            set_values(mem, param.zp_scalar ? std::vector<uint8_t>{v[0]} : v);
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
            } else if (param.zp_scalar) {
                std::fill(zp.begin(), zp.end(), uint8_t{4});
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

    const layout hidden_states_layout{ov::PartialShape{1, static_cast<int64_t>(config.seq_len), hidden}, data_types::f16, format::bfyx};
    memory::ptr hidden_states_mem;
    memory::ptr hidden_states_parent;  // keeps the misaligned view's allocation alive
    if (param.misaligned_hidden_states) {
        if (!engine.supports_allocation(allocation_type::usm_device)) {
            GTEST_SKIP() << "No USM support";
        }
        const size_t offset = sizeof(ov::float16);
        hidden_states_parent = engine.allocate_memory({ov::PartialShape{static_cast<int64_t>(hidden_states.size() + 1)}, data_types::f16, format::bfyx});
        hidden_states_mem = engine.create_subbuffer(*hidden_states_parent, hidden_states_layout, offset);
        ASSERT_NE(reinterpret_cast<uintptr_t>(hidden_states_mem->buffer_ptr()) % 16, 0u);
    } else {
        hidden_states_mem = engine.allocate_memory(hidden_states_layout);
    }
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
    net_config.set_user_property(ov::hint::dynamic_quantization_group_size(param.dq_group_size));
    net_config.set_user_property(ov::intel_gpu::hint::dynamic_quantization_group_size_max(param.dq_group_size_max));
    net_config.set_property(ov::intel_gpu::moe_dynamic_quantization_threshold(param.dq_threshold));
    net_config.set_property(ov::intel_gpu::moe_use_gpu_mask_gen_prefill(param.gpu_mask_gen_prefill));
    auto network = get_network(engine, topology, net_config, get_test_stream_ptr(), param.is_caching_test);
    network->set_input_data("hidden_states", hidden_states_mem);
    network->set_input_data("routing_weights", routing_weights_mem);
    auto outputs = network->execute();
    auto output_mem = outputs.at("moe").get_memory();

    const auto moe_inst = network->get_primitive("moe");
    const auto executed_kernels = moe_inst->get_impl()->get_kernels_dump_info(*moe_inst->get_impl_params()).get_entries();
    // Threshold 0 selects the per-device default, which is at least 2 tokens
    const size_t threshold = param.batched_gemv_threshold != 0 ? param.batched_gemv_threshold : 2;
    // The batched GEMV takes K of a multiple of 512 values; otherwise decode runs the prefill kernels
    const bool expect_gemv = param.seq_len <= threshold && param.hidden_size % 512 == 0 && param.inter_size % 512 == 0;
    for (const char* kernel_name : {"moe_3gemm_int3_gemv_gate_up", "moe_3gemm_int3_gemv_down"}) {
        ASSERT_EQ(executed_kernels.find(kernel_name) != std::string::npos, expect_gemv) << kernel_name << ", executed kernels: " << executed_kernels;
    }
    // The int8 GEMMs need Xe2+, a zero point and dynamic quantization, and more than dq_threshold tokens
    const bool int8_gemm = !expect_gemv && engine.get_device_info().arch >= gpu_arch::xe2 && param.has_zp && param.seq_len > param.dq_threshold &&
                           expects_moe_dyn_quan(param.dq_group_size, param.dq_group_size_max, param.group_size);
    for (const char* kernel_name : {"moe_3gemm_dyn_quan_quantize_gate_up", "moe_3gemm_dyn_quan_quantize_down", "moe_gather_ref_prefill_gather_i8", "moe_3gemm_int3_gemm_gate"}) {
        ASSERT_EQ(executed_kernels.find(kernel_name) != std::string::npos, int8_gemm) << kernel_name << ", executed kernels: " << executed_kernels;
    }
    // Single-token decode on the grouped GEMM path builds the routing masks, and the row tiles of the int8 GEMMs, on the GPU
    const bool gpu_mask_gen = !expect_gemv && (param.seq_len == 1 || param.gpu_mask_gen_prefill);
    ASSERT_EQ(executed_kernels.find("moe_mask_gen_grouped_mask_gen") != std::string::npos, gpu_mask_gen) << "executed kernels: " << executed_kernels;

    auto ref_output = ref.run_reference_softmax(hidden_states, routing_weights, w_qdq[0], w_qdq[1], w_qdq[2], s_qdq[0], s_qdq[1], s_qdq[2], s_gate_scalar);
    cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output_mem, get_test_stream());
    ASSERT_EQ(output_ptr.size(), ref_output.size());
    // The int8 activations of the prefill GEMMs add an error of up to ~1.5% of the output range; the batched GEMV
    // and OneDNN compute on f16 activations and stay within ~0.2%.
    float ref_max = 0.0f;
    for (const auto& v : ref_output) {
        ref_max = std::max(ref_max, std::abs(static_cast<float>(v)));
    }
    const float tolerance = (int8_gemm ? 0.03f : 0.005f) * ref_max + 0.01f;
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
                             // a few rows per expert, and single-token decode on the int8 GEMMs (K = 576: no batched GEMV)
                             Moe3GemmU3TestParams{4, 512, 512, 8, 2, 128, 1},
                             Moe3GemmU3TestParams{1, 576, 512, 8, 2, 64},
                             // prefill: tiled int8 GEMM with one partial tile per expert, and with several tiles
                             Moe3GemmU3TestParams{40, 512, 512, 4, 2, 128},
                             Moe3GemmU3TestParams{200, 512, 1024, 4, 2, 128},
                             // 64- and 32-value weight groups (OneDNN prefill for 32), and per-channel scales and zero points
                             Moe3GemmU3TestParams{1, 512, 512, 8, 2, 64},
                             Moe3GemmU3TestParams{40, 512, 512, 4, 2, 64},
                             Moe3GemmU3TestParams{4, 512, 512, 8, 2, 32},
                             Moe3GemmU3TestParams{40, 512, 512, 4, 2, 32},
                             Moe3GemmU3TestParams{2, 512, 512, 8, 2, 512},
                             Moe3GemmU3TestParams{40, 512, 512, 4, 2, 512},
                             // 256-, 128- and 64-value activation groups; 32-value ones (none supported), turned off and
                             // above the max run OneDNN prefill
                             Moe3GemmU3TestParams{40, 512, 512, 4, 2, 128, 32, true, false, false, 256},
                             Moe3GemmU3TestParams{40, 512, 512, 4, 2, 128, 32, true, false, false, 128},
                             Moe3GemmU3TestParams{40, 512, 512, 4, 2, 128, 32, true, false, false, 64},
                             Moe3GemmU3TestParams{40, 512, 512, 4, 2, 128, 32, true, false, false, 32},
                             Moe3GemmU3TestParams{40, 512, 512, 4, 2, 128, 32, true, false, false, 0},
                             Moe3GemmU3TestParams{1, 512, 512, 8, 2, 128, 32, true, false, false, 0},
                             Moe3GemmU3TestParams{40, 512, 512, 4, 2, 128, 32, true, false, false, 128, 64},
                             Moe3GemmU3TestParams{40, 512, 512, 4, 2, 128, 32, true, true, false, 0},
                             // at most dq_threshold tokens: OneDNN on f16 activations, for prefill and single-token decode
                             // (K = 576), and just above it
                             Moe3GemmU3TestParams{40, 512, 512, 4, 2, 128, 32, true, false, false, UINT64_MAX, UINT64_MAX, 40},
                             Moe3GemmU3TestParams{1, 576, 512, 8, 2, 64, 32, true, false, false, UINT64_MAX, UINT64_MAX, 1},
                             Moe3GemmU3TestParams{40, 512, 512, 4, 2, 128, 32, true, false, false, UINT64_MAX, UINT64_MAX, 39},
                             // prefill with the routing masks and the row tiles built on the GPU: several tiles per expert
                             // and a padded tile list
                             Moe3GemmU3TestParams{200, 512, 1024, 4, 2, 128, 32, true, false, false, UINT64_MAX, UINT64_MAX, 0, true},
                             // prefill with a scalar zero point (ZP_SCALAR) and with an i8 zero point (ZP_TYPE char),
                             // per group and scalar
                             Moe3GemmU3TestParams{40, 512, 512, 4, 2, 128}.with_zp(data_types::u8, true),
                             Moe3GemmU3TestParams{200, 512, 1024, 4, 2, 128}.with_zp(data_types::i8, false),
                             Moe3GemmU3TestParams{40, 512, 512, 4, 2, 64}.with_zp(data_types::i8, false),
                             Moe3GemmU3TestParams{40, 512, 512, 4, 2, 128}.with_zp(data_types::i8, true),
                             // hidden states not aligned to the vector size: the f16 gather (dynamic quantization off)
                             // and the quantization read them with element alignment
                             Moe3GemmU3TestParams{40, 512, 512, 4, 2, 128, 32, true, false, false, 0}.with_misaligned_hidden_states(),
                             Moe3GemmU3TestParams{40, 512, 512, 4, 2, 128}.with_misaligned_hidden_states(),
                             // no zero point (OneDNN prefill)
                             Moe3GemmU3TestParams{1, 512, 512, 8, 2, 128, 32, false},
                             Moe3GemmU3TestParams{8, 512, 512, 8, 2, 64, 32, false},
                             Moe3GemmU3TestParams{40, 512, 512, 4, 2, 128, 32, false},
                             // default threshold (per device)
                             Moe3GemmU3TestParams{2, 512, 512, 8, 2, 128, 0},
                             // model cache; the threshold must survive the import
                             Moe3GemmU3TestParams{1, 512, 512, 8, 2, 128, 32, true, true},
                             Moe3GemmU3TestParams{4, 512, 512, 8, 2, 128, 1, true, true},
                             Moe3GemmU3TestParams{40, 512, 512, 4, 2, 128, 32, true, true},
                             // u3 shared expert: an extra GEMV slot per token (decode), OneDNN next to the routed int8 GEMMs (prefill)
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
