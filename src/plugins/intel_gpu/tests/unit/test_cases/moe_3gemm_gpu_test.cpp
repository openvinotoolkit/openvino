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
#include <intel_gpu/runtime/layout.hpp>
#include <intel_gpu/runtime/memory.hpp>
#include <iostream>
#include <numeric>
#include <optional>

#include "../../common/random_generator.hpp"
#include "../test_utils/test_utils.h"
#include "common_test_utils/common_utils.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "moe_3gemm_fused_inst.h"
#include "moe_3gemm_test_data.h"
#include "registry/implementation_manager.hpp"

using namespace cldnn;
using namespace ::tests;

namespace {

struct MoeGemvSchemeParams {
    size_t tokens;
    data_types zp_type;
    data_types gate_up_type = data_types::u4;
    data_types down_type = data_types::u4;
    bool cached = false;
    // A shared expert compressed as the routed ones, computed in the routed GEMV dispatches as one more expert slot
    bool shared = false;
    size_t top_k = 8;
};

class moe_3gemm_gemv_scheme : public ::testing::TestWithParam<MoeGemvSchemeParams> {
protected:
    // A full-size MoE shape: the gate_up K of 2048 takes a full 32-group scale/zp load (4 batches of 8 groups), the down K of
    // 512 one batch, and all 256 experts can be routed
    static constexpr size_t hidden = 2048;
    static constexpr size_t intermediate = 512;
    static constexpr size_t experts = 256;
    static constexpr size_t group = 64;
    // Expert index of the shared expert in the value generators, distinct from the routed ones
    static constexpr size_t shared_expert = experts;

    static uint8_t quantized(size_t p, size_t e, size_t n, size_t k) {
        // Distinguish adjacent nibbles, rows, 8-group batches, and experts (including 0 and 255).
        return static_cast<uint8_t>((13 * p + 11 * e + e / 7 + 3 * n + n / 16 + 5 * k + k / 2 + 7 * (k / group)) % 16);
    }

    static float scale(size_t p, size_t e, size_t n, size_t g, data_types type) {
        return static_cast<float>(1 + (p + e + 3 * n + 5 * g) % 4) / (type == data_types::u8 ? 16384.0f : 1024.0f);
    }

    static uint8_t zero_point(size_t p, size_t e, size_t n, size_t g) {
        return static_cast<uint8_t>(3 + (p + e / 3 + n + 3 * g) % 9);
    }

    static int weight_value(uint8_t q, data_types type) {
        if (type == data_types::u8) {
            return 17 + 11 * q;  // Exercise both halves of the byte range, not just 4-bit values in u8 storage.
        }
        return type == data_types::i4 && q >= 8 ? static_cast<int>(q) - 16 : q;
    }

    // Scalar dequantized matvec, independent of subgroup reads, tiling and kernel accumulation order.
    static double dot(size_t p, size_t e, size_t n, const std::vector<ov::float16>& x, data_types type, bool has_zp) {
        double result = 0;
        for (size_t g = 0; g < x.size() / group; ++g) {
            double sum = 0;
            const int zp = has_zp ? zero_point(p, e, n, g) : 0;
            for (size_t k = g * group; k < (g + 1) * group; ++k) {
                sum += static_cast<float>(x[k]) * (weight_value(quantized(p, e, n, k), type) - zp);
            }
            result += sum * scale(p, e, n, g, type);
        }
        return result;
    }

    // Weights of the shared expert's scalar gate: sigmoid(x . g) scales its output
    static float shared_gate_weight(size_t k) {
        return static_cast<float>(static_cast<int>((5 * k) % 17) - 8) / 256.0f;
    }

    topology make_topology(const MoeGemvSchemeParams& param) {
        auto& engine = get_test_engine();
        const auto tokens = static_cast<int64_t>(param.tokens);
        const auto topk_dim = static_cast<int64_t>(param.top_k);
        topology topo;
        topo.add(input_layout("hidden", layout{ov::PartialShape{1, tokens, hidden}, data_types::f16, format::bfyx}));
        topo.add(input_layout("routing", layout{ov::PartialShape{1, tokens, topk_dim}, data_types::f16, format::bfyx}));
        topo.add(input_layout("indices", layout{ov::PartialShape{1, tokens, topk_dim}, data_types::i32, format::bfyx}));
        std::vector<input_info> inputs{input_info("hidden"), input_info("routing"), input_info("indices")};
        // The routed experts, then the shared expert (one expert of the same compression)
        for (size_t part = 0; part < (param.shared ? 2U : 1U); ++part) {
            const size_t count = part == 0 ? experts : 1;
            const size_t first = part == 0 ? 0 : shared_expert;
            for (size_t p = 0; p < 3; ++p) {
                const size_t n_size = p == 2 ? hidden : intermediate;
                const size_t k_size = p == 2 ? intermediate : hidden;
                const size_t groups = k_size / group;
                const auto type = p == 2 ? param.down_type : param.gate_up_type;
                const bool packed = type == data_types::u4 || type == data_types::i4;
                auto weights = engine.allocate_memory(layout{ov::Shape{count, n_size, group, groups}, type, format::bfyx});
                {
                    // Generate packed constants directly; never allocate full float/qdq expert banks.
                    mem_lock<uint8_t, mem_lock_type::write> bytes(weights, get_test_stream());
                    for (size_t i = 0; i < count; ++i) {
                        const size_t e = first + i;
                        for (size_t n = 0; n < n_size; ++n) {
                            for (size_t k = 0; k < k_size; k += packed ? 2 : 1) {
                                const auto q = quantized(p, e, n, k);
                                const size_t offset = (i * n_size + n) * k_size + k;
                                bytes[packed ? offset / 2 : offset] = packed ? q | (quantized(p, e, n, k + 1) << 4) : weight_value(q, type);
                            }
                        }
                    }
                }
                const ov::Shape metadata_shape{count, n_size, groups, 1};
                auto scales = engine.allocate_memory(layout{metadata_shape, data_types::f16, format::byfx});
                std::vector<ov::float16> scale_values(count * groups * n_size);
                std::vector<uint8_t> zp_values(scale_values.size());
                for (size_t i = 0; i < count; ++i) {
                    const size_t e = first + i;
                    for (size_t g = 0; g < groups; ++g) {
                        for (size_t n = 0; n < n_size; ++n) {
                            const size_t offset = (i * groups + g) * n_size + n;
                            scale_values[offset] = ov::float16(scale(p, e, n, g, type));
                            zp_values[offset] = zero_point(p, e, n, g);
                        }
                    }
                }
                set_values(scales, scale_values);
                memory::ptr zps;
                if (param.zp_type == data_types::dynamic) {
                    auto storage = engine.allocate_memory(layout{ov::Shape{1}, data_types::u8, format::bfyx}, false);
                    zps = engine.reinterpret_buffer(*storage, layout{ov::Shape{0}, data_types::dynamic, format::bfyx});
                } else {
                    zps = engine.allocate_memory(layout{metadata_shape, param.zp_type, format::byfx});
                    if (param.zp_type == data_types::u4) {
                        for (size_t i = 0; i < zp_values.size() / 2; ++i) {
                            zp_values[i] = zp_values[2 * i] | (zp_values[2 * i + 1] << 4);
                        }
                        zp_values.resize(zp_values.size() / 2);
                    }
                    set_values(zps, zp_values);
                }
                const auto prefix = (part == 0 ? "w" : "s") + std::to_string(p);
                topo.add(data(prefix, weights));
                topo.add(data(prefix + "_scale", scales));
                topo.add(data(prefix + "_zp", zps));
                inputs.insert(inputs.end(), {input_info(prefix), input_info(prefix + "_scale"), input_info(prefix + "_zp")});
            }
        }
        if (param.shared) {
            std::vector<ov::float16> gate_values(hidden);
            for (size_t k = 0; k < hidden; ++k) {
                gate_values[k] = ov::float16(shared_gate_weight(k));
            }
            auto gate = engine.allocate_memory(layout{ov::Shape{1, hidden}, data_types::f16, format::bfyx});
            set_values(gate, gate_values);
            topo.add(data("s_gate_scalar", gate));
            inputs.emplace_back("s_gate_scalar");
        }
        MOECompressed::Config config{};
        config.hidden_size = hidden;
        config.inter_size = intermediate;
        config.num_expert = experts;
        config.top_k = param.top_k;
        config.group_size = group;
        config.num_shared_expert = param.shared ? 1 : 0;
        config.out_type = data_types::f16;
        config.has_zp = param.zp_type != data_types::dynamic;
        topo.add(moe_3gemm_fused_compressed("moe", inputs, config));
        get_test_stream().finish();
        return topo;
    }
};

TEST_P(moe_3gemm_gemv_scheme, accuracy_and_selected_path) {
#ifndef ENABLE_ONEDNN_FOR_GPU
    GTEST_SKIP() << "The fused MoE implementation requires a oneDNN-enabled GPU build";
#endif
    auto& engine = get_test_engine();
    if (engine.get_device_info().arch < gpu_arch::xe2) {
        GTEST_SKIP() << "U4_GROUP_LOAD8 requires 32-wide subgroups (Xe2 or newer; IMMAD is not required)";
    }
    const auto param = GetParam();
    const size_t top_k = param.top_k;
    auto topo = make_topology(param);
    auto cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    // The default threshold is 5 for 4-bit weights on Xe2+ (the grouped GEMM above it): force the GEMV for all the token counts
    cfg.set_property(ov::intel_gpu::moe_batched_gemv_threshold(32));
    auto net = get_network(engine, topo, cfg, get_test_stream_ptr(), param.cached);
    const auto inst = net->get_primitive("moe");
    ASSERT_NE(inst->get_impl()->m_manager, nullptr);
    // Compiled networks discard source. Regenerate it with the selected manager and the actual
    // node/params, including after cache import, to catch a silent fallback from U4_GROUP_LOAD8.
    auto generated = inst->get_impl()->m_manager->create_impl(inst->get_node(), *inst->get_impl_params());
    size_t checked = 0;
    // U4_GROUP_LOAD8 where one token's top_k * intermediate / 16 subgroups cover all the hardware threads (known ones only)
    const auto& info = engine.get_device_info();
    const size_t threads = static_cast<size_t>(info.execution_units_count) * info.num_threads_per_eu;
    const bool load8 = param.gate_up_type == data_types::u4 && param.down_type == data_types::u4 && threads != 0 && top_k * intermediate / 16 >= threads;
    for (const auto& source : generated->get_kernels_source()) {
        if (source->entry_point.find("moe_3gemm_swiglu_mlp_gate_up") == std::string::npos &&
            source->entry_point.find("moe_3gemm_swiglu_mlp_down") == std::string::npos) {
            continue;
        }
        // The other configurations keep the tile of the default selection (MOE_WIDE for 4-bit weights on GPUs the load8
        // dispatch does not fill and for the signed ones)
        EXPECT_EQ(source->str.find("#define N_BLOCK 16\n") != std::string::npos, load8);
        if (load8) {
            EXPECT_NE(source->str.find("#define MOE_WIDE 0\n"), std::string::npos);
        }
        EXPECT_NE(source->str.find(std::string("#define U4_GROUP_LOAD8 ") + (load8 ? "1\n" : "0\n")), std::string::npos);
        EXPECT_NE(source->str.find(std::string("#define SHARED_EXPERT_ENABLE ") + (param.shared ? "1\n" : "0\n")), std::string::npos);
        ++checked;
    }
    ASSERT_EQ(checked, 2u);
    generated.reset();

    const auto tokens = static_cast<int64_t>(param.tokens);
    const auto topk_dim = static_cast<int64_t>(top_k);
    auto hidden_mem = engine.allocate_memory(layout{ov::PartialShape{1, tokens, hidden}, data_types::f16, format::bfyx});
    auto routing_mem = engine.allocate_memory(layout{ov::PartialShape{1, tokens, topk_dim}, data_types::f16, format::bfyx});
    auto indices_mem = engine.allocate_memory(layout{ov::PartialShape{1, tokens, topk_dim}, data_types::i32, format::bfyx});
    net->set_input_data("hidden", hidden_mem);
    net->set_input_data("routing", routing_mem);
    net->set_input_data("indices", indices_mem);
    // Reuse the same network with different tokens/expert IDs and a zero-input pass. Stale or
    // skipped stage output cannot satisfy both nonzero CPU references and the zero reference.
    for (size_t run = 0; run < 3; ++run) {
        SCOPED_TRACE("run=" + std::to_string(run));
        std::vector<ov::float16> hidden_values(param.tokens * hidden);
        std::vector<ov::float16> routing(param.tokens * top_k);
        std::vector<int32_t> indices(param.tokens * top_k);
        for (size_t t = 0; t < param.tokens; ++t) {
            for (size_t k = 0; k < hidden; ++k) {
                hidden_values[t * hidden + k] = ov::float16(run == 2 ? 0.0f : static_cast<float>(1 + (7 * k + 11 * t + 13 * run) % 31) / 256.0f);
            }
            for (size_t j = 0; j < top_k; ++j) {
                indices[t * top_k + j] = static_cast<int32_t>((255 + 37 * j + 17 * t + run) % experts);
                routing[t * top_k + j] = ov::float16(static_cast<float>(j + 1) / 36.0f);
            }
        }
        set_values(hidden_mem, hidden_values);
        set_values(routing_mem, routing);
        set_values(indices_mem, indices);
        auto outputs = net->execute();
        const auto executed = inst->get_impl()->get_kernels_dump_info(*inst->get_impl_params()).get_entries();
        for (const char* name : {"moe_3gemm_swiglu_mlp_gate_up", "moe_3gemm_swiglu_mlp_down", "moe_3gemm_swiglu_mlp_reduce"}) {
            ASSERT_NE(executed.find(name), std::string::npos) << executed;
        }
        // The shared expert takes a slot of the routed dispatches, not dispatches of its own
        ASSERT_EQ(executed.find("moe_3gemm_swiglu_mlp_shared_"), std::string::npos) << executed;
        std::vector<float> reference(param.tokens * hidden, 0.0f);
        if (run != 2) {
            const bool has_zp = param.zp_type != data_types::dynamic;
            for (size_t t = 0; t < param.tokens; ++t) {
                const std::vector<ov::float16> x(hidden_values.begin() + t * hidden, hidden_values.begin() + (t + 1) * hidden);
                // Routed experts with their routing weights, then the shared expert with its scalar gate
                std::vector<std::pair<size_t, ov::float16>> slots;
                for (size_t j = 0; j < top_k; ++j) {
                    slots.emplace_back(static_cast<size_t>(indices[t * top_k + j]), routing[t * top_k + j]);
                }
                if (param.shared) {
                    double gate_dot = 0;
                    for (size_t k = 0; k < hidden; ++k) {
                        gate_dot += static_cast<float>(x[k]) * static_cast<float>(ov::float16(shared_gate_weight(k)));
                    }
                    slots.emplace_back(shared_expert, ov::float16(1.0 / (1.0 + std::exp(-gate_dot))));
                }
                for (const auto& [e, weight] : slots) {
                    std::vector<ov::float16> activated(intermediate);
                    for (size_t n = 0; n < intermediate; ++n) {
                        const auto gate = dot(0, e, n, x, param.gate_up_type, has_zp);
                        const auto up = ov::float16(dot(1, e, n, x, param.gate_up_type, has_zp));
                        activated[n] = ov::float16(static_cast<float>(up) * gate / (1.0 + std::exp(-gate)));
                    }
                    for (size_t n = 0; n < hidden; ++n) {
                        const auto down = dot(2, e, n, activated, param.down_type, has_zp);
                        reference[t * hidden + n] += static_cast<float>(ov::float16(down * static_cast<float>(weight)));
                    }
                }
            }
        }
        mem_lock<ov::float16, mem_lock_type::read> actual(outputs.at("moe").get_memory(), get_test_stream());
        ASSERT_EQ(actual.size(), reference.size());
        float max_reference = 0.0f;
        for (const auto value : reference) {
            max_reference = std::max(max_reference, std::abs(value));
        }
        if (run != 2) {
            ASSERT_GT(max_reference, 1e-4f);
        }
        // Account for f16 products/intermediate stores, not agreement between GEMV schemes.
        const float tolerance = run == 2 ? 0.0f : 0.005f * max_reference + 5e-5f;
        for (size_t i = 0; i < reference.size(); ++i) {
            ASSERT_TRUE(std::isfinite(static_cast<float>(actual[i]))) << i;
            ASSERT_NEAR(static_cast<float>(actual[i]), static_cast<float>(ov::float16(reference[i])), tolerance) << i;
        }
    }
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         moe_3gemm_gemv_scheme,
                         ::testing::Values(MoeGemvSchemeParams{1, data_types::u4},
                                           MoeGemvSchemeParams{32, data_types::u4},
                                           MoeGemvSchemeParams{1, data_types::u8},
                                           MoeGemvSchemeParams{2, data_types::u8},
                                           MoeGemvSchemeParams{1, data_types::dynamic},
                                           MoeGemvSchemeParams{2, data_types::dynamic},
                                           MoeGemvSchemeParams{2, data_types::u4, data_types::u4, data_types::u4, true},
                                           // Signed, byte and mixed weights keep the default tile with load8 off.
                                           MoeGemvSchemeParams{1, data_types::dynamic, data_types::i4, data_types::i4},
                                           MoeGemvSchemeParams{2, data_types::u8, data_types::u8, data_types::u8},
                                           MoeGemvSchemeParams{1, data_types::u8, data_types::u4, data_types::u8},
                                           // A shared expert in the routed dispatches follows the routed scheme: load8 with all-u4 weights only.
                                           MoeGemvSchemeParams{1, data_types::u4, data_types::u4, data_types::u4, false, true},
                                           MoeGemvSchemeParams{32, data_types::u4, data_types::u4, data_types::u4, false, true},
                                           MoeGemvSchemeParams{2, data_types::dynamic, data_types::u4, data_types::u4, true, true},
                                           MoeGemvSchemeParams{1, data_types::u8, data_types::u4, data_types::u8, false, true},
                                           // top_k 16: 512 subgroups per token, load8 up to 512 threads: GPUs with 513 to 1024 threads check that
                                           // it stays off
                                           MoeGemvSchemeParams{1, data_types::u4, data_types::u4, data_types::u4, false, false, 16},
                                           // top_k 32: 1024 subgroups per token, so dGPUs up to 1024 threads (e.g. CI B50) take load8 too
                                           MoeGemvSchemeParams{1, data_types::u4, data_types::u4, data_types::u4, false, false, 32},
                                           MoeGemvSchemeParams{2, data_types::u4, data_types::u4, data_types::u4, true, false, 32},
                                           MoeGemvSchemeParams{2, data_types::u8, data_types::u4, data_types::u4, false, true, 32}));

}  // namespace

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

        // mlp_reduce accumulates the per-expert f16 values in float and rounds once. Keep the reference's
        // accumulation in float as well instead of introducing an extra f16 rounding after every expert.
        std::vector<float> output(batch_size * seq_len * hidden_size, 0);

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
                        shared_act[i] = eval_gate_act(shared_gate[i]) * shared_up[i];
                    }

                    // Compute out = act @ s_down * scalar_gate
                    for (size_t j = 0; j < hidden_size; ++j) {
                        float out_val = 0.0f;
                        for (size_t i = 0; i < inter_size; ++i) {
                            out_val += shared_act[i] * s_down_data[i * hidden_size + j];
                        }
                        output[b * seq_len * hidden_size + s * hidden_size + j] += static_cast<float>(static_cast<ov::float16>(out_val * shared_scalar_gate));
                    }
                }
            }
        }
        std::vector<ov::float16> result(output.size());
        for (size_t i = 0; i < output.size(); ++i)
            result[i] = static_cast<ov::float16>(output[i]);
        return result;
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
    float eval_gate_act(float x) const {
        if (config.activation_type == ov::op::internal::MOE::Activation_type::GEGLU_TANH) {
            return 0.5f * x * (1.0f + std::tanh(0.79788458347320556640625f * x * (1.0f + 0.044715f * x * x)));
        }
        return x / (1.0f + std::exp(-x));
    }

    template <typename T>
    void apply_top_k_experts(size_t b,
                             size_t s,
                             const std::vector<ov::float16>& hidden_states,
                             const std::vector<float>& w0_data,
                             const std::vector<float>& w1_data,
                             const std::vector<float>& w2_data,
                             const std::vector<std::pair<float, size_t>>& top_k_normalized,
                             std::vector<T>& output) {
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
                output[b * config.seq_len * hidden_size + s * hidden_size + j] += static_cast<T>(static_cast<ov::float16>(out_val * weight));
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

// The zero point of a symmetric GEMM: an empty dynamic-typed placeholder, as the transformations make it
static memory::ptr make_symmetric_zp_placeholder(engine& engine) {
    auto one_byte_mem = engine.allocate_memory(layout(ov::PartialShape{1}, data_types::u8, format::bfyx), false);
    return engine.reinterpret_buffer(*one_byte_mem, layout(ov::PartialShape{0}, data_types::dynamic, format::bfyx));
}

// A compressed GEMM of the experts, packed: weights [E, N, groups, group_size], scale and zero point [E, N, groups, 1]
// (physically [E, groups, N] for several groups). A dynamic zp_type marks a symmetric GEMM, a scalar zero point is one
// for all the experts, channels and groups.
struct CompressedGemm {
    data_types weight_type;
    std::vector<uint8_t> weights;
    std::vector<ov::float16> scale;
    data_types zp_type = data_types::dynamic;
    std::vector<uint8_t> zp;
    bool zp_scalar = false;
};

// Group size of a GEMM of K inputs: 0 for the routed group size, SIZE_MAX for per channel
static size_t resolve_group_size(size_t group_size, size_t routed_group_size, size_t k) {
    if (group_size == SIZE_MAX) {
        return k;
    }
    return group_size == 0 ? routed_group_size : group_size;
}

// Adds the weight, scale and zero point data nodes of a GEMM of `experts` experts, [K, N] each, and returns them as inputs
static std::vector<input_info> add_compressed_gemm(topology& topology,
                                                   engine& engine,
                                                   const std::string& name,
                                                   const CompressedGemm& gemm,
                                                   int64_t experts,
                                                   int64_t k,
                                                   int64_t n,
                                                   int64_t group_size) {
    const int64_t groups = k / group_size;
    auto weights = engine.allocate_memory({gemm.weight_type, format::bfyx, {experts, n, group_size, groups}});
    set_values(weights, gemm.weights);
    const auto fmt = groups > 1 ? format::byfx : format::bfyx;
    const ov::PartialShape shape{experts, n, groups, 1};
    auto scale = engine.allocate_memory(layout{shape, data_types::f16, fmt});
    set_values(scale, gemm.scale);
    memory::ptr zp;
    if (gemm.zp_type == data_types::dynamic) {
        zp = make_symmetric_zp_placeholder(engine);
    } else {
        zp = engine.allocate_memory(gemm.zp_scalar ? layout{ov::PartialShape{1}, gemm.zp_type, format::bfyx} : layout{shape, gemm.zp_type, fmt});
        set_values(zp, gemm.zp);
    }
    get_test_stream().finish();
    topology.add(data(name + "_weight", weights));
    topology.add(data(name + "_scale", scale));
    topology.add(data(name + "_zp", zp));
    return {input_info(name + "_weight"), input_info(name + "_scale"), input_info(name + "_zp")};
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
    size_t lru_expert_num = 0;  // > 0: expert weights are offloaded to disk (OFFLOAD_RATIO path)
    size_t executions = 1;      // > 1: execute() again on new inputs of the same shape
    uint64_t dq_group_size = UINT64_MAX;
    uint64_t dq_group_size_max = UINT64_MAX;
    size_t dq_threshold = 32;           // GPU_MOE_DYNAMIC_QUANTIZATION_THRESHOLD
    size_t batched_gemv_threshold = 0;  // GPU_MOE_BATCHED_GEMV_THRESHOLD (0: device/impl default)
    bool is_caching_test = false;

    Moe3GemmTestParams with_gemv_threshold(size_t threshold) const {
        auto copy = *this;
        copy.batched_gemv_threshold = threshold;
        return copy;
    }
    Moe3GemmTestParams with_caching() const {
        auto copy = *this;
        copy.is_caching_test = true;
        return copy;
    }
};

static size_t effective_moe_batched_gemv_threshold(const cldnn::engine& engine,
                                                   size_t num_experts,
                                                   size_t lru_expert_num,
                                                   size_t configured_threshold,
                                                   bool is_4bit = true) {
    if (configured_threshold != 0) {
        return configured_threshold;
    }
    const auto& info = engine.get_device_info();
    const bool multi_token_gpu_mask_gen = is_4bit && lru_expert_num == 0 && num_experts <= info.max_work_group_size && info.arch >= gpu_arch::xe2;
    return multi_token_gpu_mask_gen ? 5 : 32;
}

static bool expects_moe_gpu_mask_gen(const cldnn::engine& engine,
                                     size_t seq_len,
                                     size_t num_experts,
                                     size_t lru_expert_num,
                                     bool expect_gemv,
                                     bool uses_int3_gemm = false,
                                     bool force_gpu_mask_gen_prefill = false) {
    const auto& info = engine.get_device_info();
    if (lru_expert_num > 0 || num_experts > info.max_work_group_size || expect_gemv) {
        return false;
    }
    const size_t max_gpu_mask_tokens = (!uses_int3_gemm && info.arch >= gpu_arch::xe2) ? 16 : 1;
    return force_gpu_mask_gen_prefill || seq_len <= max_gpu_mask_tokens;
}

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
    net_config.set_user_property(ov::hint::dynamic_quantization_group_size(param.dq_group_size));
    net_config.set_user_property(ov::intel_gpu::hint::dynamic_quantization_group_size_max(param.dq_group_size_max));
    net_config.set_property(ov::intel_gpu::moe_dynamic_quantization_threshold(param.dq_threshold));
    if (param.batched_gemv_threshold != 0) {
        net_config.set_property(ov::intel_gpu::moe_batched_gemv_threshold(param.batched_gemv_threshold));
    }
    auto network = get_network(engine, topology, net_config, get_test_stream_ptr(), param.is_caching_test);
    network->set_input_data("hidden_states", hidden_states_mem);
    network->set_input_data("routing_weights", routing_weights_mem);

    const size_t eff_threshold =
        effective_moe_batched_gemv_threshold(engine, config.num_experts, param.lru_expert_num, param.batched_gemv_threshold, config.is_u4);

    // When all routed experts fit in the resident slots, the batched GEMV kernels (seq_len <= eff_threshold)
    // read remapped slot ids from a host buffer. They may still be running when
    // execute() returns, so the buffer must stay alive. A later call of the same size reuses it.
    const size_t slot_id_bytes = config.seq_len * config.top_k * sizeof(uint32_t);
    const bool fits_resident_slots = config.seq_len * config.top_k <= param.lru_expert_num;
    const bool reads_slot_ids = config.seq_len <= eff_threshold;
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
            network->set_input_data("hidden_states", run_inputs[2 * (run - 1)]);
            network->set_input_data("routing_weights", run_inputs[2 * (run - 1) + 1]);
        }
        auto outputs = network->execute();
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
    const bool dyn_quan = param.lru_expert_num == 0 && config.seq_len > eff_threshold && config.seq_len > param.dq_threshold &&
                          engine.get_device_info().arch >= gpu_arch::xe2 && param.is_u4 &&
                          expects_moe_dyn_quan(param.dq_group_size, param.dq_group_size_max, config.group_size);
    const auto moe_inst = network->get_primitive("moe_3gemm_fused_compressed");
    const auto executed_kernels = moe_inst->get_impl()->get_kernels_dump_info(*moe_inst->get_impl_params()).get_entries();
    for (const char* kernel_name : {"moe_3gemm_dyn_quan_quantize_gate_up", "moe_3gemm_dyn_quan_quantize_down", "moe_gather_ref_prefill_gather_i8"}) {
        ASSERT_EQ(executed_kernels.find(kernel_name) != std::string::npos, dyn_quan) << kernel_name << ", executed kernels: " << executed_kernels;
    }
    if (param.lru_expert_num == 0) {
        const bool expect_gemv = config.seq_len <= eff_threshold;
        const bool expect_gpu_mask = expects_moe_gpu_mask_gen(engine, config.seq_len, config.num_experts, param.lru_expert_num, expect_gemv);
        ASSERT_EQ(executed_kernels.find("moe_3gemm_swiglu_mlp_gate_up") != std::string::npos, expect_gemv) << "executed kernels: " << executed_kernels;
        ASSERT_EQ(executed_kernels.find("moe_mask_gen_grouped_mask_gen") != std::string::npos, expect_gpu_mask) << "executed kernels: " << executed_kernels;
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
                                                              // Default threshold boundary (5 vs 6..16 for u4; u8 stays on 32 by default) + model caching
                                                              Moe3GemmTestParams{5, true, 256, 256, 16, 4, 64},
                                                              Moe3GemmTestParams{6, true, 256, 256, 16, 4, 64}.with_caching(),
                                                              Moe3GemmTestParams{8, false, 256, 256, 16, 4, 128},
                                                              Moe3GemmTestParams{8, false, 256, 256, 16, 4, 128}.with_gemv_threshold(5).with_caching(),
                                                              // u4 prefill on f16 activations
                                                              Moe3GemmTestParams{48, true, 128, 256, 4, 2, 128, false, 0, 1, 0})));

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
                                                              Moe3GemmTestParams{48, true, 128, 256, 4, 2, 32},
                                                              // u4 groups of 64 and sizes of whole 8-group loads: U4_GROUP_LOAD8 where one token's
                                                              // top_k * inter / 16 subgroups cover all the hardware threads (256 for up to 256
                                                              // threads, 1024 for up to 1024), with fewer experts and other top_k than
                                                              // moe_3gemm_gemv_scheme
                                                              Moe3GemmTestParams{1, true, 512, 2048, 4, 2, 64},
                                                              Moe3GemmTestParams{2, true, 512, 2048, 4, 2, 64},
                                                              Moe3GemmTestParams{1, true, 512, 2048, 8, 8, 64})));

// Batched GEMV: MTP/speculative decoding scenarios where token_num is 2-8.
// Explicit threshold=32 on seq_len=8 keeps exercising exec_batched_gemv above the Xe2+ default threshold (5).
INSTANTIATE_TEST_SUITE_P(smoke_batched_gemv_mtp,
                         moe_3gemm_compressed_gpu_random,
                         ::testing::Combine(::testing::Values(cldnn::MoERouterFused::RoutingType::SOFTMAX,
                                                              cldnn::MoERouterFused::RoutingType::SIGMOID_BIAS),
                                            ::testing::Values(Moe3GemmTestParams{2, true, 128, 256, 4, 2, 128},
                                                              Moe3GemmTestParams{4, true, 128, 256, 4, 2, 128},
                                                              Moe3GemmTestParams{8, true, 128, 256, 4, 2, 128}.with_gemv_threshold(32),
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
// so the second call's kernels read the slot-id buffer the first call allocated. The last four take U4_GROUP_LOAD8 on GPUs with
// up to 256 or 1024 hardware threads (u4 groups of 64, sizes of whole 8-group loads, 256 or 1024 subgroups per token).
INSTANTIATE_TEST_SUITE_P(smoke_batched_gemv_offload,
                         moe_3gemm_compressed_gpu_random,
                         ::testing::Combine(::testing::Values(cldnn::MoERouterFused::RoutingType::SOFTMAX),
                                            ::testing::Values(Moe3GemmTestParams{2, false, 256, 256, 8, 2, 256, false, 4},
                                                              Moe3GemmTestParams{2, true, 256, 256, 8, 2, 256, false, 4},
                                                              Moe3GemmTestParams{8, false, 256, 256, 8, 2, 256, false, 4},
                                                              Moe3GemmTestParams{2, true, 256, 256, 8, 2, 256, false, 4, 2},
                                                              Moe3GemmTestParams{1, true, 512, 2048, 8, 2, 64, false, 4},
                                                              Moe3GemmTestParams{2, true, 512, 2048, 8, 2, 64, false, 4},
                                                              Moe3GemmTestParams{1, true, 512, 4096, 16, 4, 64, false, 8},
                                                              Moe3GemmTestParams{2, true, 512, 4096, 16, 4, 64, false, 8})));

class moe_3gemm_compressed_gpu_u4 : public ::testing::TestWithParam<cldnn::MoERouterFused::RoutingType> {};

namespace {

struct SharedExpertTestGraph {
    Moe3GemmConfig config;
    Moe3GemmReference ref;
    topology topo;
    std::vector<float> w0_qdq, w1_qdq, w2_qdq;
    std::vector<float> sg_qdq, su_qdq, sd_qdq;
    std::vector<float> s_scalar;

    static Moe3GemmConfig default_config(ov::Dimension seq_dim) {
        return Moe3GemmConfig{1, seq_dim.is_static() ? static_cast<size_t>(seq_dim.get_length()) : size_t{1}, 256, 256, 16, 4, 64, true, false, true};
    }

    SharedExpertTestGraph(cldnn::engine& engine, tests::random_generator& rg, ov::Dimension seq_dim)
        : SharedExpertTestGraph(engine, rg, default_config(seq_dim), seq_dim) {}

    SharedExpertTestGraph(cldnn::engine& engine, tests::random_generator& rg, Moe3GemmConfig cfg, ov::Dimension seq_dim)
        : config(cfg),
          ref(config, rg) {
        config.has_shared_expert = true;
        ref.config.has_shared_expert = true;

        auto gen_scaled = [&](size_t count, float div) {
            auto d = rg.generate_random_1d<float>(count, -1.0f, 1.0f, 1000);
            for (auto& v : d) {
                v /= div;
            }
            return d;
        };
        const auto weight_dt = config.is_u4 ? data_types::u4 : data_types::u8;
        auto make_weight = [&](const std::vector<uint8_t>& q, int64_t E, int64_t ofm, int64_t G) {
            auto mem = engine.allocate_memory({weight_dt, format::bfyx, {E, ofm, static_cast<int64_t>(config.group_size), G}});
            set_values(mem, ref.pack(q));
            return mem;
        };
        // Logical [E, ofm, G]; physical [E, G, ofm] via byfx for G>1, plain bfyx for per-channel.
        auto make_scale = [&](const std::vector<ov::float16>& s, int64_t E, int64_t ofm, int64_t G) {
            auto fmt = G > 1 ? format::byfx : format::bfyx;
            auto shape = G > 1 ? ov::PartialShape{E, ofm, G, 1} : ov::PartialShape{E, ofm, 1};
            auto mem = engine.allocate_memory(layout{shape, data_types::f16, fmt});
            set_values(mem, s);
            return mem;
        };
        auto make_zp = [&](const std::vector<uint8_t>& z, int64_t E, int64_t ofm, int64_t G) {
            auto fmt = G > 1 ? format::byfx : format::bfyx;
            auto shape = G > 1 ? ov::PartialShape{E, ofm, G, 1} : ov::PartialShape{E, ofm, 1};
            auto mem = engine.allocate_memory(layout{shape, weight_dt, fmt});
            set_values(mem, ref.pack(z));
            return mem;
        };

        const int64_t E = static_cast<int64_t>(config.num_experts);
        const int64_t h = static_cast<int64_t>(config.hidden_size);
        const int64_t in = static_cast<int64_t>(config.inter_size);
        const int64_t g_gu = h / static_cast<int64_t>(config.group_size);
        const int64_t g_dn = in / static_cast<int64_t>(config.group_size);

        topo.add(input_layout("hidden_states", layout{ov::PartialShape{1, seq_dim, h}, data_types::f16, format::bfyx}));
        topo.add(input_layout("routing_weights", layout{ov::PartialShape{1, seq_dim, E}, data_types::f16, format::bfyx}));

        auto add_q_proj = [&](const std::string& prefix, size_t n_exp, size_t ic, size_t oc, int64_t g, float div) {
            auto [q, s, z] = ref.quantize(gen_scaled(n_exp * ic * oc, div), n_exp, ic, oc, config.group_size);
            topo.add(data(prefix + "_weight", make_weight(q, static_cast<int64_t>(n_exp), static_cast<int64_t>(oc), g)));
            topo.add(data(prefix + "_scale", make_scale(s, static_cast<int64_t>(n_exp), static_cast<int64_t>(oc), g)));
            topo.add(data(prefix + "_zp", make_zp(z, static_cast<int64_t>(n_exp), static_cast<int64_t>(oc), g)));
            return ref.dequantize(q, s, z, n_exp, ic, oc, config.group_size);
        };
        w0_qdq = add_q_proj("w0", config.num_experts, config.hidden_size, config.inter_size, g_gu, 7.0f);
        w1_qdq = add_q_proj("w1", config.num_experts, config.hidden_size, config.inter_size, g_gu, 11.0f);
        w2_qdq = add_q_proj("w2", config.num_experts, config.inter_size, config.hidden_size, g_dn, 7.0f);
        sg_qdq = add_q_proj("sg", 1, config.hidden_size, config.inter_size, g_gu, 7.0f);
        su_qdq = add_q_proj("su", 1, config.hidden_size, config.inter_size, g_gu, 11.0f);
        sd_qdq = add_q_proj("sd", 1, config.inter_size, config.hidden_size, g_dn, 7.0f);

        auto s_scalar_f16 = rg.generate_random_1d<ov::float16>(config.hidden_size, -0.1f, 0.1f, 1000);
        s_scalar.assign(s_scalar_f16.begin(), s_scalar_f16.end());
        auto sc_mem = engine.allocate_memory({data_types::f16, format::bfyx, {1, 1, 1, h}});
        set_values(sc_mem, s_scalar_f16);
        get_test_stream().finish();
        topo.add(data("s_scalar", sc_mem));

        MoERouterFused::Config router_config;
        router_config.num_expert = config.num_experts;
        router_config.top_k = config.top_k;
        router_config.routing_type = MoERouterFused::RoutingType::SOFTMAX;
        topo.add(moe_router_fused("router", {input_info("routing_weights")}, router_config));

        cldnn::MOECompressed::Config moe_config;
        moe_config.hidden_size = config.hidden_size;
        moe_config.inter_size = config.inter_size;
        moe_config.num_expert = config.num_experts;
        moe_config.top_k = config.top_k;
        moe_config.group_size = config.group_size;
        moe_config.out_type = data_types::f16;
        moe_config.has_zp = true;
        moe_config.num_shared_expert = 1;
        topo.add(moe_3gemm_fused_compressed("moe_3gemm_fused_compressed",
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
                                             input_info("w2_zp"),
                                             input_info("sg_weight"),
                                             input_info("sg_scale"),
                                             input_info("sg_zp"),
                                             input_info("su_weight"),
                                             input_info("su_scale"),
                                             input_info("su_zp"),
                                             input_info("sd_weight"),
                                             input_info("sd_scale"),
                                             input_info("sd_zp"),
                                             input_info("s_scalar")},
                                            moe_config));
    }

    std::vector<ov::float16> make_overlapping_routing(size_t seq_len) const {
        // Overlapping top-k experts across triplets of tokens to exercise multi-token expert batching.
        std::vector<ov::float16> routing_weights(seq_len * config.num_experts, ov::float16(-2.0f));
        for (size_t t = 0; t < seq_len; ++t) {
            for (size_t k = 0; k < config.top_k; ++k) {
                const size_t exp = ((t / 3) * 2 + k) % config.num_experts;
                routing_weights[t * config.num_experts + exp] = ov::float16(2.0f + 0.2f * static_cast<float>(config.top_k - k));
            }
        }
        return routing_weights;
    }
};

}  // namespace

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

    SharedExpertTestGraph g(engine, rg, config, static_cast<int64_t>(config.seq_len));

    auto hidden_states = rg.generate_random_1d<ov::float16>(config.batch_size * config.seq_len * config.hidden_size, -1.0f, 1.0f, 1000);
    auto routing_weights = rg.generate_random_1d<ov::float16>(config.batch_size * config.seq_len * config.num_experts, 0.0f, 1.0f, 1000);

    auto create_f16_tensor_3d = [&](const std::vector<ov::float16>& values, int64_t d0, int64_t d1, int64_t d2) {
        auto mem = engine.allocate_memory(layout{ov::PartialShape{d0, d1, d2}, data_types::f16, format::bfyx});
        set_values(mem, values);
        get_test_stream().finish();
        return mem;
    };
    auto hidden_states_mem = create_f16_tensor_3d(hidden_states, config.batch_size, config.seq_len, config.hidden_size);
    auto routing_weights_mem = create_f16_tensor_3d(routing_weights, config.batch_size, config.seq_len, config.num_experts);

    auto net_config = get_test_default_config(engine);
    net_config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    net_config.set_property(ov::intel_gpu::moe_dynamic_quantization_threshold(param.dq_threshold));
    if (param.batched_gemv_threshold != 0) {
        net_config.set_property(ov::intel_gpu::moe_batched_gemv_threshold(param.batched_gemv_threshold));
    }
    auto network = get_network(engine, g.topo, net_config, get_test_stream_ptr(), param.is_caching_test);
    network->set_input_data("hidden_states", hidden_states_mem);
    network->set_input_data("routing_weights", routing_weights_mem);

    auto outputs = network->execute();
    auto output_prim = outputs.begin()->second.get_memory();
    get_test_stream().flush();
    cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output_prim, get_test_stream());

    const size_t eff_threshold =
        effective_moe_batched_gemv_threshold(engine, config.num_experts, param.lru_expert_num, param.batched_gemv_threshold, config.is_u4);
    const auto moe_inst = network->get_primitive("moe_3gemm_fused_compressed");
    const auto executed_kernels = moe_inst->get_impl()->get_kernels_dump_info(*moe_inst->get_impl_params()).get_entries();
    const bool expect_gemv = config.seq_len <= eff_threshold;
    const bool expect_gpu_mask = expects_moe_gpu_mask_gen(engine, config.seq_len, config.num_experts, param.lru_expert_num, expect_gemv);
    ASSERT_EQ(executed_kernels.find("moe_3gemm_swiglu_mlp_gate_up") != std::string::npos, expect_gemv) << "executed kernels: " << executed_kernels;
    ASSERT_EQ(executed_kernels.find("moe_mask_gen_grouped_mask_gen") != std::string::npos, expect_gpu_mask) << "executed kernels: " << executed_kernels;

    auto ref_output =
        g.ref.run_reference_softmax(hidden_states, routing_weights, g.w0_qdq, g.w1_qdq, g.w2_qdq, g.sg_qdq, g.su_qdq, g.sd_qdq, g.s_scalar);

    // Check accuracy against exact dequantized weights
    const float tolerance = 0.15f * (config.hidden_size / 128);
    for (size_t i = 0; i < ref_output.size(); ++i) {
        ASSERT_NEAR(static_cast<float>(output_ptr[i]), static_cast<float>(ref_output[i]), tolerance) << "i = " << i;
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
                                           Moe3GemmTestParams{1, true, 256, 512, 4, 2, 64},
                                           // Default threshold boundary (5 vs 6..16 for u4; u8 stays on 32 by default), caching, and >16 CPU mask gen
                                           Moe3GemmTestParams{5, true, 256, 256, 16, 4, 64},
                                           Moe3GemmTestParams{6, true, 256, 256, 16, 4, 64},
                                           Moe3GemmTestParams{8, true, 256, 256, 16, 4, 64}.with_caching(),
                                           Moe3GemmTestParams{8, false, 256, 256, 16, 4, 128},
                                           Moe3GemmTestParams{8, false, 256, 256, 16, 4, 128}.with_gemv_threshold(5),
                                           Moe3GemmTestParams{33, true, 256, 256, 16, 4, 128}));

// Batched GEMV with shared expert: MTP/speculative decoding scenarios with shared expert enabled.
// Exercises the batched GEMV path with EXPERTS_PER_TOKEN = MAX_TOPK + 1 (explicit threshold=32 on u4 seq_len=8).
INSTANTIATE_TEST_SUITE_P(smoke_batched_gemv_mtp_shared,
                         moe_3gemm_compressed_gpu_shared_random,
                         ::testing::Values(Moe3GemmTestParams{2, true, 128, 256, 4, 2, 128},
                                           Moe3GemmTestParams{4, true, 128, 256, 4, 2, 128},
                                           Moe3GemmTestParams{8, true, 128, 256, 4, 2, 128}.with_gemv_threshold(32),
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
    auto w0_zp_mem = make_symmetric_zp_placeholder(engine);

    auto w1_weight_mem = create_weight_tensor(w1_q_packed, config.num_experts, config.inter_size, config.group_size, group_num);
    auto w1_scale_mem = make_scale_sym(w1_scale, config.num_experts, config.inter_size, group_num);
    auto w1_zp_mem = make_symmetric_zp_placeholder(engine);

    auto w2_weight_mem = create_weight_tensor(w2_q_packed, config.num_experts, config.hidden_size, config.group_size, group_num2);
    auto w2_scale_mem = make_scale_sym(w2_scale, config.num_experts, config.hidden_size, group_num2);
    auto w2_zp_mem = make_symmetric_zp_placeholder(engine);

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
    if (param.batched_gemv_threshold != 0) {
        net_config.set_property(ov::intel_gpu::moe_batched_gemv_threshold(param.batched_gemv_threshold));
    }
    network network(engine, topology, net_config);
    network.set_input_data("hidden_states", hidden_states_mem);
    network.set_input_data("routing_weights", routing_weights_mem);

    auto outputs = network.execute();
    auto output_prim = outputs.begin()->second.get_memory();
    get_test_stream().flush();
    cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output_prim, get_test_stream());

    // Above the effective batched GEMV threshold runs the OneDNN grouped GEMM, on quantized activations above dq_threshold tokens
    const size_t eff_threshold =
        effective_moe_batched_gemv_threshold(engine, config.num_experts, param.lru_expert_num, param.batched_gemv_threshold, config.is_u4);
    const bool prefill = config.seq_len > eff_threshold;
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
                                                              Moe3GemmTestParams{40, false, 128, 256, 4, 2, 128, true, 0, 1, 128},
                                                              Moe3GemmTestParams{200, true, 256, 512, 4, 2, 128, true, 0, 1, 256},
                                                              Moe3GemmTestParams{200, false, 256, 512, 4, 2, 128, true, 0, 1, 128},
                                                              Moe3GemmTestParams{40, true, 128, 256, 4, 2, 64, true, 0, 1, 64},
                                                              Moe3GemmTestParams{40, true, 512, 512, 4, 2, 512, true, 0, 1, 128},
                                                              Moe3GemmTestParams{40, true, 128, 256, 4, 2, 128, true, 0, 1, 32},
                                                              Moe3GemmTestParams{40, true, 128, 256, 4, 2, 128, true, 0, 1, 0},
                                                              Moe3GemmTestParams{40, true, 128, 256, 4, 2, 128, true, 0, 1, 128, 64},
                                                              Moe3GemmTestParams{40, true, 128, 256, 4, 2, 128, true, 0, 1, UINT64_MAX, UINT64_MAX,
                                                                                 40})));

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
    auto make_scale_sym = [&](const std::vector<ov::float16>& v, int64_t E, int64_t ofm, int64_t G) {
        auto fmt = G > 1 ? format::byfx : format::bfyx;
        auto shape = G > 1 ? ov::PartialShape{E, ofm, G, 1} : ov::PartialShape{E, ofm, 1};
        auto mem = engine.allocate_memory(layout{shape, data_types::f16, fmt});
        set_values(mem, v);
        get_test_stream().finish();
        return mem;
    };

    auto create_f16_tensor_3d = [&](const std::vector<ov::float16>& values, int64_t d0, int64_t d1, int64_t d2) {
        auto mem = engine.allocate_memory(layout{ov::PartialShape{d0, d1, d2}, data_types::f16, format::bfyx});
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

    auto hidden_states_mem = create_f16_tensor_3d(hidden_states, config.batch_size, config.seq_len, config.hidden_size);
    auto routing_weights_mem = create_f16_tensor_3d(routing_weights, config.batch_size, config.seq_len, config.num_experts);

    size_t group_num = config.hidden_size / config.group_size;
    size_t group_num2 = config.inter_size / config.group_size;

    // Expert Weights
    auto w0_weight_mem = create_weight_tensor(w0_q_packed, config.num_experts, config.inter_size, config.group_size, group_num);
    auto w0_scale_mem = make_scale_sym(w0_scale, config.num_experts, config.inter_size, group_num);
    auto w0_zp_mem = make_symmetric_zp_placeholder(engine);

    auto w1_weight_mem = create_weight_tensor(w1_q_packed, config.num_experts, config.inter_size, config.group_size, group_num);
    auto w1_scale_mem = make_scale_sym(w1_scale, config.num_experts, config.inter_size, group_num);
    auto w1_zp_mem = make_symmetric_zp_placeholder(engine);

    auto w2_weight_mem = create_weight_tensor(w2_q_packed, config.num_experts, config.hidden_size, config.group_size, group_num2);
    auto w2_scale_mem = make_scale_sym(w2_scale, config.num_experts, config.hidden_size, group_num2);
    auto w2_zp_mem = make_symmetric_zp_placeholder(engine);

    // Shared Expert Weights
    auto s_gate_weight_mem = create_weight_tensor(s_gate_q_packed, 1, config.inter_size, config.group_size, group_num);
    auto s_gate_scale_mem = make_scale_sym(s_gate_scale, 1, config.inter_size, group_num);
    auto s_gate_zp_mem = make_symmetric_zp_placeholder(engine);

    auto s_up_weight_mem = create_weight_tensor(s_up_q_packed, 1, config.inter_size, config.group_size, group_num);
    auto s_up_scale_mem = make_scale_sym(s_up_scale, 1, config.inter_size, group_num);
    auto s_up_zp_mem = make_symmetric_zp_placeholder(engine);

    auto s_down_weight_mem = create_weight_tensor(s_down_q_packed, 1, config.hidden_size, config.group_size, group_num2);
    auto s_down_scale_mem = make_scale_sym(s_down_scale, 1, config.hidden_size, group_num2);
    auto s_down_zp_mem = make_symmetric_zp_placeholder(engine);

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
// Mixed weight dtypes across the three expert GEMMs, and a shared expert compressed otherwise than the routed experts.
//
// Each GEMM must be decoded with its own dtype. gate and up still have to agree on whether they are
// u4, because they read one SLM copy of the activations whose layout the gate dtype picks; down
// stages its own copy and is free. A shared expert of another weight width, signedness, zero point form or group size
// decodes on batched GEMV dispatches of its own (the routed experts' kernels would decode its weights with their own
// compression), and runs on OneDNN for prefill with its own group sizes.
//
// The reference uses the exact dequantized weights, so the tolerance only has to absorb f16
// accumulation, and a GEMM decoded with the other dtype's stride is far outside it.
// ============================================================================

// Compression of GEMMs: 4 or 8-bit weights; symmetric ones are signed without zero points, the others unsigned with zero
// points of the weight type.
struct MoeGemmDtype {
    bool is_u4 = true;
    bool symmetric = false;
    // Asymmetric with signed weights and zero points (i4/i8 both): the u-quantized values shifted by 8 / 128, so the zero
    // points are negative
    bool signed_zp = false;

    data_types weight_type() const {
        if (is_u4) {
            return symmetric || signed_zp ? data_types::i4 : data_types::u4;
        }
        return symmetric || signed_zp ? data_types::i8 : data_types::u8;
    }
};

// Where the batched GEMV decode computes a shared expert compressed otherwise than the routed experts: in an extra slot of
// the routed experts' dispatches (SHARED_MIXED), or on dispatches of its own
enum class MoeSharedRoute : uint8_t {
    unchecked,
    routed_slot,
    own_gemv,
};

struct MoeMixedDtypeParams {
    size_t seq_len;
    MoeGemmDtype gate_up;
    // Down may be symmetric next to asymmetric gate/up, as GGUF Q8_0 / Q6_K down with Q4_K gate/up
    MoeGemmDtype down;
    size_t group_size = 128;
    // A shared expert compressed alike in its GEMMs, and its group size (0: the routed one, SIZE_MAX: per channel)
    std::optional<MoeGemmDtype> shared;
    size_t shared_group_size = 0;
    size_t batched_gemv_threshold = 0;
    // The hidden size (0: 256 with a shared expert, 128 otherwise) and the inter size (0: twice the hidden size)
    size_t hidden_size = 0;
    size_t inter_size = 0;
    // The shared expert's decode route with 32-wide subgroups (gpu_arch::xe2 and later), from the case's sizes and
    // compression; not checked with 16-wide subgroups, whose GEMV iterations differ, nor for prefill
    MoeSharedRoute shared_route = MoeSharedRoute::unchecked;

    MoeMixedDtypeParams with_shared(MoeGemmDtype dtype, size_t group_size) const {
        auto p = *this;
        p.shared = dtype;
        p.shared_group_size = group_size;
        return p;
    }
    MoeMixedDtypeParams with_threshold(size_t threshold) const {
        auto p = *this;
        p.batched_gemv_threshold = threshold;
        return p;
    }
    MoeMixedDtypeParams with_sizes(size_t hidden, size_t inter = 0) const {
        auto p = *this;
        p.hidden_size = hidden;
        p.inter_size = inter;
        return p;
    }
    MoeMixedDtypeParams in_routed_slot() const {
        auto p = *this;
        p.shared_route = MoeSharedRoute::routed_slot;
        return p;
    }
    MoeMixedDtypeParams on_own_gemv() const {
        auto p = *this;
        p.shared_route = MoeSharedRoute::own_gemv;
        return p;
    }
};

class moe_3gemm_compressed_gpu_mixed_dtype : public ::testing::TestWithParam<MoeMixedDtypeParams> {
public:
    static std::string GetTestCaseName(const testing::TestParamInfo<MoeMixedDtypeParams>& obj) {
        const auto& p = obj.param;
        const auto type_name = [](const MoeGemmDtype& dtype) {
            return std::string(ov::element::Type(dtype.weight_type()).get_type_name()) + (dtype.signed_zp ? "_zp" : "");
        };
        std::string name = "gate_up_" + type_name(p.gate_up) + "_down_" + type_name(p.down) + "_g" + std::to_string(p.group_size);
        if (p.shared) {
            const size_t shared_group_size = p.shared_group_size == 0 ? p.group_size : p.shared_group_size;
            name += "_shared_" + type_name(*p.shared) + (shared_group_size == SIZE_MAX ? "_per_channel" : "_g" + std::to_string(shared_group_size));
        }
        if (p.hidden_size != 0) {
            name += "_hidden" + std::to_string(p.hidden_size);
        }
        if (p.inter_size != 0) {
            name += "_inter" + std::to_string(p.inter_size);
        }
        name += "_seq" + std::to_string(p.seq_len);
        if (p.batched_gemv_threshold != 0) {
            name += "_thr" + std::to_string(p.batched_gemv_threshold);
        }
        return name;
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
    // With a shared expert, K spans 2 routed groups, so a per-channel shared expert is compressed otherwise in every GEMM
    size_t default_hidden = 128;
    if (param.shared) {
        default_hidden = 256;
    }
    config.hidden_size = param.hidden_size != 0 ? param.hidden_size : default_hidden;
    config.inter_size = param.inter_size != 0 ? param.inter_size : 2 * config.hidden_size;
    config.num_experts = 4;
    config.top_k = 2;
    config.group_size = param.group_size;
    config.is_u4 = param.gate_up.is_u4;
    config.has_shared_expert = param.shared.has_value();

    auto hidden_states = rg.generate_random_1d<ov::float16>(config.batch_size * config.seq_len * config.hidden_size, -1.0f, 1.0f, 1000);
    auto routing_weights = rg.generate_random_1d<ov::float16>(config.batch_size * config.seq_len * config.num_experts, 0.0f, 1.0f, 1000);

    topology topology;
    std::vector<input_info> moe_inputs{input_info("hidden_states"), input_info("router", 0), input_info("router", 1)};
    // A GEMM of `experts` experts, [K, N] each, quantized as dtype and added to the topology. Returns its dequantized
    // weights for the reference.
    const auto add_gemm = [&](const std::string& name, const MoeGemmDtype& dtype, size_t experts, size_t k, size_t n, size_t group_size, float divisor) {
        // quantize(), pack() and dequantize() key on is_u4 and is_signed, so each dtype gets its own reference.
        Moe3GemmConfig gemm_config = config;
        gemm_config.is_u4 = dtype.is_u4;
        gemm_config.is_signed = dtype.symmetric;
        Moe3GemmReference ref(gemm_config, rg);
        // Positive values quantize with zero points near 0, which the signed shift makes the most negative ones
        auto values = rg.generate_random_1d<float>(experts * k * n, dtype.signed_zp ? 0.0F : -1.0F, dtype.signed_zp ? 1.0F : 0.0F, 1000);
        for (auto& value : values) {
            value /= divisor;
        }
        CompressedGemm gemm{dtype.weight_type()};
        std::vector<uint8_t> q;
        std::vector<uint8_t> zp;
        std::vector<float> qdq;
        if (dtype.symmetric) {
            std::tie(q, gemm.scale) = ref.quantize_symmetric(values, experts, k, n, group_size);
        } else {
            std::tie(q, gemm.scale, zp) = ref.quantize(values, experts, k, n, group_size);
            // The zero point has the weight type (u4 / u8, or i4 / i8 with signed_zp)
            gemm.zp_type = dtype.weight_type();
            if (dtype.signed_zp) {
                // (q - b) - (zp - b) = q - zp: the reference of the unsigned values stays exact
                qdq = ref.dequantize(q, gemm.scale, zp, experts, k, n, group_size);
                const int bias = dtype.is_u4 ? 8 : 128;
                const auto shift = [&](std::vector<uint8_t>& v) {
                    for (auto& x : v) {
                        x = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(x) - bias));
                    }
                };
                shift(q);
                shift(zp);
            }
            gemm.zp = ref.pack(zp);
        }
        gemm.weights = ref.pack(q);
        const auto inputs = add_compressed_gemm(topology,
                                                engine,
                                                name,
                                                gemm,
                                                static_cast<int64_t>(experts),
                                                static_cast<int64_t>(k),
                                                static_cast<int64_t>(n),
                                                static_cast<int64_t>(group_size));
        moe_inputs.insert(moe_inputs.end(), inputs.begin(), inputs.end());
        return dtype.signed_zp ? qdq : ref.dequantize(q, gemm.scale, zp, experts, k, n, group_size);
    };
    const size_t hidden = config.hidden_size;
    const size_t inter = config.inter_size;
    const auto w0_qdq = add_gemm("w0", param.gate_up, config.num_experts, hidden, inter, config.group_size, 7.0F);
    const auto w1_qdq = add_gemm("w1", param.gate_up, config.num_experts, hidden, inter, config.group_size, 11.0F);
    const auto w2_qdq = add_gemm("w2", param.down, config.num_experts, inter, hidden, config.group_size, 7.0F);
    std::array<std::vector<float>, 3> s_qdq;
    std::vector<float> gate_gate;
    if (param.shared) {
        const auto shared_group_size = [&](size_t k) {
            return resolve_group_size(param.shared_group_size, config.group_size, k);
        };
        s_qdq[0] = add_gemm("s0", *param.shared, 1, hidden, inter, shared_group_size(hidden), 7.0F);
        s_qdq[1] = add_gemm("s1", *param.shared, 1, hidden, inter, shared_group_size(hidden), 11.0F);
        s_qdq[2] = add_gemm("s2", *param.shared, 1, inter, hidden, shared_group_size(inter), 7.0F);
        std::vector<ov::float16> gate_gate_f16(hidden);
        for (size_t i = 0; i < hidden; ++i) {
            gate_gate_f16[i] = ov::float16(-static_cast<float>(i % 7) / 64.0F);
            gate_gate.push_back(static_cast<float>(gate_gate_f16[i]));
        }
        auto gate_gate_mem = engine.allocate_memory({data_types::f16, format::bfyx, {1, 1, 1, static_cast<int64_t>(hidden)}});
        set_values(gate_gate_mem, gate_gate_f16);
        topology.add(data("gate_gate", gate_gate_mem));
        moe_inputs.push_back(input_info("gate_gate"));
    }

    auto create_f16_tensor_3d = [&](const std::vector<ov::float16>& values, int64_t d0, int64_t d1, int64_t d2) {
        auto mem = engine.allocate_memory(layout{ov::PartialShape{d0, d1, d2}, data_types::f16, format::bfyx});
        set_values(mem, values);
        get_test_stream().finish();
        return mem;
    };

    auto hidden_states_mem = create_f16_tensor_3d(hidden_states, config.batch_size, config.seq_len, config.hidden_size);
    auto routing_weights_mem = create_f16_tensor_3d(routing_weights, config.batch_size, config.seq_len, config.num_experts);
    topology.add(input_layout("hidden_states", hidden_states_mem->get_layout()));
    topology.add(input_layout("routing_weights", routing_weights_mem->get_layout()));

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
    moe_config.num_shared_expert = param.shared ? 1 : 0;
    moe_config.has_zp = !param.gate_up.symmetric || !param.down.symmetric || (param.shared && !param.shared->symmetric);
    topology.add(moe_3gemm_fused_compressed("moe", moe_inputs, moe_config));

    auto net_config = get_test_default_config(engine);
    net_config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    if (param.batched_gemv_threshold != 0) {
        net_config.set_property(ov::intel_gpu::moe_batched_gemv_threshold(param.batched_gemv_threshold));
    }
    network network(engine, topology, net_config);
    network.set_input_data("hidden_states", hidden_states_mem);
    network.set_input_data("routing_weights", routing_weights_mem);

    auto outputs = network.execute();
    auto output_prim = outputs.begin()->second.get_memory();
    get_test_stream().flush();
    cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output_prim, get_test_stream());

    if (param.shared_route != MoeSharedRoute::unchecked && engine.get_device_info().arch >= gpu_arch::xe2) {
        const auto moe_inst = network.get_primitive("moe");
        const auto executed_kernels = moe_inst->get_impl()->get_kernels_dump_info(*moe_inst->get_impl_params()).get_entries();
        // The routed experts decode on the batched GEMV either way (not on OneDNN). Their stage names are no substrings of the
        // shared expert's ("moe_3gemm_swiglu_mlp_shared_gate_up").
        for (const char* kernel_name : {"moe_3gemm_swiglu_mlp_gate_up", "moe_3gemm_swiglu_mlp_down"}) {
            ASSERT_NE(executed_kernels.find(kernel_name), std::string::npos) << kernel_name << ", executed kernels: " << executed_kernels;
        }
        const bool own_gemv = param.shared_route == MoeSharedRoute::own_gemv;
        for (const char* kernel_name : {"moe_3gemm_swiglu_mlp_shared_gate_up", "moe_3gemm_swiglu_mlp_shared_down"}) {
            ASSERT_EQ(executed_kernels.find(kernel_name) != std::string::npos, own_gemv) << kernel_name << ", executed kernels: " << executed_kernels;
        }
    }

    Moe3GemmReference ref(config, rg);
    auto ref_output = ref.run_reference_softmax(hidden_states, routing_weights, w0_qdq, w1_qdq, w2_qdq, s_qdq[0], s_qdq[1], s_qdq[2], gate_gate);
    const float tolerance = param.shared ? 0.25F : 0.15F;
    bool all_zero = true;
    for (size_t i = 0; i < ref_output.size(); ++i) {
        if (static_cast<float>(output_ptr[i]) != 0.0f)
            all_zero = false;
        const float ref_value = static_cast<float>(ref_output[i]);
        // Plus one f16 ULP of the output (at most |x| / 1024), which large K sizes reach
        ASSERT_NEAR(static_cast<float>(output_ptr[i]), ref_value, tolerance + std::abs(ref_value) / 1024.0F) << "i = " << i;
    }
    ASSERT_FALSE(all_zero) << "output is all zeros - the MoE stage was silently skipped";
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         moe_3gemm_compressed_gpu_mixed_dtype,
                         ::testing::Values(
                             // Decode GEMV, single token.
                             MoeMixedDtypeParams{1, {false}, {true}},
                             MoeMixedDtypeParams{1, {true}, {false}},
                             // Batched GEMV (seq_len=4 and mixed u4/u8 seq_len=16 default) and multi-token grouped GEMM (explicit threshold=5).
                             MoeMixedDtypeParams{4, {false}, {true}},
                             MoeMixedDtypeParams{16, {true}, {false}},
                             MoeMixedDtypeParams{16, {true}, {false}}.with_threshold(5),
                             // Prefill GEMM path with CPU mask gen (> 16 tokens).
                             MoeMixedDtypeParams{33, {false}, {true}},
                             MoeMixedDtypeParams{33, {true}, {false}},
                             // GGUF Q4_K gate/up next to a Q8_0 (symmetric i8) down, 32-weight groups: decode and prefill.
                             MoeMixedDtypeParams{1, {true}, {false, true}, 32},
                             MoeMixedDtypeParams{33, {true}, {false, true}, 32},
                             // Shared expert compressed otherwise. Decode (up to 32 tokens) checks the shared expert's route with
                             // 32-wide subgroups, prefill (33 tokens) runs it on OneDNN.
                             // 8-bit shared expert next to 4-bit routed experts, groups of whole GEMV iterations (128 values): the
                             // routed experts' dispatches compute it as their extra slot (SHARED_MIXED)
                             MoeMixedDtypeParams{1, {true}, {true}}.with_shared({false}, SIZE_MAX).in_routed_slot(),
                             // hidden 384 is not a multiple of the 256 K-elements of a MOE_WIDE step with 32-wide subgroups: the same
                             // slot, on the plain SHARED_MIXED code (shared_u8_rows2) instead of the wide one (moe_w_rows8)
                             MoeMixedDtypeParams{1, {true}, {true}}.with_shared({false}, SIZE_MAX).with_sizes(384).in_routed_slot(),
                             MoeMixedDtypeParams{1, {true}, {true}}.with_shared({false}, 0).with_sizes(384).in_routed_slot(),
                             // inter 768 on the wide path: the down K steps of one dword per lane (768 is no multiple of 512), which
                             // the 8-bit shared rows then follow too
                             MoeMixedDtypeParams{1, {true}, {true}}.with_shared({false}, SIZE_MAX).with_sizes(256, 768).in_routed_slot(),
                             MoeMixedDtypeParams{4, {true}, {true}}.with_shared({false}, SIZE_MAX).in_routed_slot(),
                             MoeMixedDtypeParams{33, {true}, {true}}.with_shared({false}, SIZE_MAX),
                             MoeMixedDtypeParams{1, {true, true}, {true, true}}.with_shared({false, true}, SIZE_MAX).in_routed_slot(),
                             MoeMixedDtypeParams{33, {true, true}, {true, true}}.with_shared({false, true}, SIZE_MAX),
                             MoeMixedDtypeParams{1, {true}, {true}}.with_shared({false}, 0).in_routed_slot(),
                             MoeMixedDtypeParams{33, {true}, {true}}.with_shared({false}, 0),
                             // 64-value groups: an iteration of the shared expert's own, smaller than the routed one, which SHARED_MIXED
                             // can't take (nor 4-bit shared experts): its own GEMV dispatches
                             MoeMixedDtypeParams{1, {true}, {true}}.with_shared({false}, 64).on_own_gemv(),
                             MoeMixedDtypeParams{4, {true}, {true}}.with_shared({false}, 64).on_own_gemv(),
                             MoeMixedDtypeParams{33, {true}, {true}}.with_shared({false}, 64),
                             MoeMixedDtypeParams{1, {true}, {true}}.with_shared({true}, 64).on_own_gemv(),
                             MoeMixedDtypeParams{1, {true, true}, {true, true}}.with_shared({true, true}, 64).on_own_gemv(),
                             // 4-bit per-channel shared expert next to group-compressed 4-bit routed experts: other scale counts, and
                             // SHARED_MIXED takes 8-bit shared experts only, so its own GEMV dispatches
                             MoeMixedDtypeParams{1, {true}, {true}}.with_shared({true}, SIZE_MAX).on_own_gemv(),
                             MoeMixedDtypeParams{33, {true}, {true}}.with_shared({true}, SIZE_MAX),
                             MoeMixedDtypeParams{1, {true, true}, {true, true}}.with_shared({true, true}, SIZE_MAX).on_own_gemv(),
                             MoeMixedDtypeParams{33, {true, true}, {true, true}}.with_shared({true, true}, SIZE_MAX),
                             // 4-bit shared expert next to 8-bit routed experts: SHARED_MIXED needs 4-bit routed experts, so its own
                             // GEMV dispatches
                             MoeMixedDtypeParams{1, {false}, {false}}.with_shared({true}, SIZE_MAX).on_own_gemv(),
                             MoeMixedDtypeParams{1, {false}, {false}}.with_shared({true}, 0).on_own_gemv(),
                             MoeMixedDtypeParams{1, {false, true}, {false, true}}.with_shared({true, true}, SIZE_MAX).on_own_gemv(),
                             // Other signedness and zero point form: asymmetric shared expert next to symmetric routed
                             // experts, and the other way round. 8-bit next to 4-bit with whole-iteration groups: the routed slot.
                             MoeMixedDtypeParams{1, {true, true}, {true, true}}.with_shared({false}, 0).in_routed_slot(),
                             MoeMixedDtypeParams{33, {true, true}, {true, true}}.with_shared({false}, 0),
                             MoeMixedDtypeParams{1, {true}, {true}}.with_shared({false, true}, SIZE_MAX).in_routed_slot(),
                             MoeMixedDtypeParams{33, {true}, {true}}.with_shared({false, true}, SIZE_MAX),
                             // Signed (i4 / i8) zero points, negative after the shift: the decode GEMVs and the prefill GEMMs decode them
                             // with their sign. Routed experts alone, mixed per GEMM, and with a shared expert of each route.
                             MoeMixedDtypeParams{1, {true, false, true}, {true, false, true}},
                             MoeMixedDtypeParams{4, {true, false, true}, {true, false, true}},
                             MoeMixedDtypeParams{33, {true, false, true}, {true, false, true}},
                             MoeMixedDtypeParams{1, {false, false, true}, {false, false, true}},
                             MoeMixedDtypeParams{4, {false, false, true}, {false, false, true}},
                             MoeMixedDtypeParams{33, {false, false, true}, {false, false, true}},
                             MoeMixedDtypeParams{1, {true, false, true}, {false, false, true}, 32},
                             MoeMixedDtypeParams{1, {true}, {true}}.with_shared({false, false, true}, SIZE_MAX).in_routed_slot(),
                             MoeMixedDtypeParams{1, {true}, {true}}.with_shared({false, false, true}, 0).in_routed_slot(),
                             MoeMixedDtypeParams{1, {true, false, true}, {true, false, true}}.with_shared({false, false, true}, SIZE_MAX).in_routed_slot(),
                             MoeMixedDtypeParams{1, {true}, {true}}.with_shared({false, false, true}, 64).on_own_gemv(),
                             MoeMixedDtypeParams{1, {true}, {true}}.with_shared({true, false, true}, 64).on_own_gemv(),
                             MoeMixedDtypeParams{1, {true, false, true}, {true, false, true}}.with_shared({true, false, true}, 64).on_own_gemv(),
                             MoeMixedDtypeParams{33, {true, false, true}, {true, false, true}}.with_shared({false, false, true}, SIZE_MAX),
                             // Per-GEMM routed dtypes next to a shared expert of its own: SHARED_MIXED needs 4-bit routed experts with
                             // groups of whole GEMV iterations, here an 8-bit down and 32-value groups
                             MoeMixedDtypeParams{1, {true}, {false, true}, 32}.with_shared({false}, SIZE_MAX).on_own_gemv(),
                             // u4 groups of 64, sizes of whole 8-group loads, 256 subgroups per token (U4_GROUP_LOAD8 on GPUs with up
                             // to 256 hardware threads): the SHARED_MIXED slot, and the shared expert's own GEMV on load8 (its N_BLOCK 16
                             // dispatch) with routed u8 experts. The 8192 inter size gives the slot 1024 subgroups, up to 1024 threads.
                             MoeMixedDtypeParams{1, {true}, {true}, 64}.with_shared({false}, SIZE_MAX).with_sizes(512, 2048).in_routed_slot(),
                             MoeMixedDtypeParams{4, {true}, {true}, 64}.with_shared({false}, SIZE_MAX).with_sizes(512, 2048).in_routed_slot(),
                             MoeMixedDtypeParams{4, {false}, {false}, 64}.with_shared({true}, 0).with_sizes(512, 4096).on_own_gemv(),
                             MoeMixedDtypeParams{1, {true}, {true}, 64}.with_shared({false}, SIZE_MAX).with_sizes(512, 8192).in_routed_slot()),
                         moe_3gemm_compressed_gpu_mixed_dtype::GetTestCaseName);

// u3 experts: decode on the moe_3gemm_int3 batched GEMV, prefill on the moe_3gemm_int3_gemm int8 GEMMs where dynamic
// quantization applies, on OneDNN grouped GEMM otherwise
// Zero point form of u3 experts: which of gate, up and down have one (the others are symmetric), its type, and whether it is
// one for all the experts, channels and groups
struct U3ZeroPoints {
    std::array<bool, 3> gemms{true, true, true};
    data_types type = data_types::u8;
    bool scalar = false;

    bool operator==(const U3ZeroPoints& other) const {
        return gemms == other.gemms && type == other.type && scalar == other.scalar;
    }
    static U3ZeroPoints scalar_u8() {
        U3ZeroPoints zero_points;
        zero_points.scalar = true;
        return zero_points;
    }
    static U3ZeroPoints symmetric_down() {
        U3ZeroPoints zero_points;
        zero_points.gemms[2] = false;
        return zero_points;
    }
};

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
    // The shared expert's weight type and group size (0: the routed one, SIZE_MAX: per channel). Signed weights are
    // symmetric; unsigned ones have zero points of their type, u8 for u3. shared_on_gemv: whether a GEMV kernel takes it
    // for decode, otherwise it runs on OneDNN.
    data_types shared_type = data_types::u3;
    // The routed down projection's weight type: u3 next to u3 gate and up by default. Another type takes neither u3 kernel, so
    // decode and prefill run on the OneDNN grouped GEMM, which sets up each GEMM from its own weight type.
    data_types routed_down_type = data_types::u3;
    size_t shared_group_size = 0;
    bool shared_on_gemv = true;
    // The routed experts' GEMMs with a zero point (when has_zp), and the zero point form of a u3 shared expert: the routed
    // one by default
    std::array<bool, 3> zp_gemms{true, true, true};
    std::optional<U3ZeroPoints> shared_zp;

    U3ZeroPoints routed_zero_points() const {
        return {has_zp ? zp_gemms : std::array<bool, 3>{false, false, false}, zp_type, zp_scalar};
    }
    U3ZeroPoints shared_zero_points() const {
        return shared_zp.value_or(routed_zero_points());
    }

    Moe3GemmU3TestParams with_shared(data_types type, size_t group_size, bool on_gemv = true) const {
        auto p = *this;
        p.has_shared_expert = true;
        p.shared_type = type;
        p.shared_group_size = group_size;
        p.shared_on_gemv = on_gemv;
        return p;
    }
    Moe3GemmU3TestParams with_zp(data_types type, bool scalar) const {
        auto p = *this;
        p.zp_type = type;
        p.zp_scalar = scalar;
        return p;
    }
    Moe3GemmU3TestParams with_routed_down(data_types type) const {
        auto p = *this;
        p.routed_down_type = type;
        return p;
    }
    // A symmetric down projection next to asymmetric gate and up, for the routed experts (and the shared one by default)
    Moe3GemmU3TestParams with_symmetric_down() const {
        auto p = *this;
        p.zp_gemms[2] = false;
        return p;
    }
    Moe3GemmU3TestParams with_shared_zp(const U3ZeroPoints& zero_points) const {
        auto p = *this;
        p.shared_zp = zero_points;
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
    topology topology;
    std::vector<input_info> moe_inputs{input_info("hidden_states"), input_info("router", 0), input_info("router", 1)};
    // Whether any GEMM has a zero point, which the primitive's config has to tell
    bool any_zp = false;
    // Gate, up and down of `experts` experts of this weight type and group size (0: the routed one, SIZE_MAX: per
    // channel), quantized and added to the topology. Signed weights are symmetric; u3 ones take the zero point form
    // zero_points, the others have zero points of their type. Returns their dequantized values for the reference.
    auto add_experts = [&](const std::string& prefix,
                           size_t experts,
                           data_types gate_up_type,
                           size_t group_size,
                           const U3ZeroPoints& zero_points,
                           data_types down_type) {
        std::array<std::vector<float>, 3> qdq;
        for (size_t i = 0; i < 3; ++i) {
            const data_types weight_type = i == 2 ? down_type : gate_up_type;
            const bool u3 = weight_type == data_types::u3;
            Moe3GemmConfig expert_config = config;
            // u3 quantizes to [0, 7], the u4 range
            expert_config.is_u4 = weight_type != data_types::u8 && weight_type != data_types::i8;
            expert_config.is_signed = weight_type == data_types::i4 || weight_type == data_types::i8;
            Moe3GemmReference expert_ref(expert_config, rg);
            const bool symmetric = expert_config.is_signed || (u3 && !zero_points.gemms[i]);
            any_zp = any_zp || !symmetric;
            const bool down = i == 2;
            const size_t k = down ? config.inter_size : config.hidden_size;
            const size_t n = down ? config.hidden_size : config.inter_size;
            const size_t gemm_group_size = resolve_group_size(group_size, config.group_size, k);
            auto values = rg.generate_random_1d<float>(experts * k * n, -1.0f, 1.0f, 1000);
            for (auto& v : values) {
                v /= i == 1 ? 11.0f : 7.0f;
            }
            CompressedGemm gemm{weight_type};
            std::vector<uint8_t> q;
            std::vector<uint8_t> zp;
            if (expert_config.is_signed) {
                std::tie(q, gemm.scale) = expert_ref.quantize_symmetric(values, experts, k, n, gemm_group_size);
            } else {
                std::tie(q, gemm.scale, zp) = expert_ref.quantize(values, experts, k, n, gemm_group_size);
            }
            // Without a zero point the weights dequantize as q * scale
            if (u3 && symmetric) {
                std::fill(zp.begin(), zp.end(), uint8_t{0});
            } else if (u3 && zero_points.scalar) {
                std::fill(zp.begin(), zp.end(), uint8_t{4});
            }
            qdq[i] = expert_ref.dequantize(q, gemm.scale, zp, experts, k, n, gemm_group_size);
            gemm.weights = u3 ? pack_u3(q) : expert_ref.pack(q);
            if (!symmetric) {
                // u3 zero points are in [0, 7], so their u8 and i8 bytes are the same
                gemm.zp_type = u3 ? zero_points.type : weight_type;
                gemm.zp_scalar = u3 && zero_points.scalar;
                if (gemm.zp_scalar) {
                    gemm.zp = {zp[0]};
                } else {
                    gemm.zp = u3 ? zp : expert_ref.pack(zp);
                }
            }
            const auto inputs = add_compressed_gemm(topology,
                                                    engine,
                                                    prefix + std::to_string(i),
                                                    gemm,
                                                    static_cast<int64_t>(experts),
                                                    static_cast<int64_t>(k),
                                                    static_cast<int64_t>(n),
                                                    static_cast<int64_t>(gemm_group_size));
            moe_inputs.insert(moe_inputs.end(), inputs.begin(), inputs.end());
        }
        return qdq;
    };
    // A u3 shared expert of the routed group size and zero point form takes the routed GEMV slots
    const bool shared_alike = param.shared_type == data_types::u3 && param.shared_group_size == 0 && param.shared_zero_points() == param.routed_zero_points();
    const auto w_qdq = add_experts("w", config.num_experts, data_types::u3, 0, param.routed_zero_points(), param.routed_down_type);
    std::array<std::vector<float>, 3> s_qdq;
    std::vector<float> s_gate_scalar;
    if (param.has_shared_expert) {
        s_qdq = add_experts("s", 1, param.shared_type, param.shared_group_size, param.shared_zero_points(), param.shared_type);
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
    moe_config.has_zp = any_zp;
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
    const bool routed_all_u3 = param.routed_down_type == data_types::u3;
    const bool expect_gemv = routed_all_u3 && param.seq_len <= threshold && param.hidden_size % 512 == 0 && param.inter_size % 512 == 0;
    for (const char* kernel_name : {"moe_3gemm_int3_gemv_gate_up", "moe_3gemm_int3_gemv_down"}) {
        ASSERT_EQ(executed_kernels.find(kernel_name) != std::string::npos, expect_gemv) << kernel_name << ", executed kernels: " << executed_kernels;
    }
    // A shared expert compressed otherwise decodes on GEMV kernels of its own: the u3 ones, or the batched GEMV. If none
    // takes it, on OneDNN.
    const bool shared_own_gemv = expect_gemv && param.has_shared_expert && !shared_alike && param.shared_on_gemv;
    const bool shared_u3 = param.shared_type == data_types::u3;
    for (const char* kernel_name : {"moe_3gemm_int3_shared_gemv_gate_up", "moe_3gemm_int3_shared_gemv_down"}) {
        ASSERT_EQ(executed_kernels.find(kernel_name) != std::string::npos, shared_own_gemv && shared_u3)
            << kernel_name << ", executed kernels: " << executed_kernels;
    }
    for (const char* kernel_name : {"moe_3gemm_swiglu_mlp_shared_gate_up", "moe_3gemm_swiglu_mlp_shared_down"}) {
        ASSERT_EQ(executed_kernels.find(kernel_name) != std::string::npos, shared_own_gemv && !shared_u3)
            << kernel_name << ", executed kernels: " << executed_kernels;
    }
    // The int8 GEMMs need Xe2+, a zero point in every routed GEMM and dynamic quantization, and more than dq_threshold tokens
    const auto routed_zp = param.routed_zero_points().gemms;
    const bool routed_all_zp = std::all_of(routed_zp.begin(), routed_zp.end(), [](bool zp) {
        return zp;
    });
    const bool uses_int3_gemm = routed_all_u3 && engine.get_device_info().arch >= gpu_arch::xe2 && routed_all_zp &&
                                expects_moe_dyn_quan(param.dq_group_size, param.dq_group_size_max, param.group_size);
    const bool int8_gemm = !expect_gemv && uses_int3_gemm && param.seq_len > param.dq_threshold;
    for (const char* kernel_name : {"moe_3gemm_dyn_quan_quantize_gate_up", "moe_3gemm_dyn_quan_quantize_down", "moe_gather_ref_prefill_gather_i8", "moe_3gemm_int3_gemm_gate"}) {
        ASSERT_EQ(executed_kernels.find(kernel_name) != std::string::npos, int8_gemm) << kernel_name << ", executed kernels: " << executed_kernels;
    }
    // GPU mask gen is exact for single-token int3_grouped_gemm and runs up to 16 tokens on Xe2+ OneDNN grouped_gemm
    const bool gpu_mask_gen = expects_moe_gpu_mask_gen(engine,
                                                       param.seq_len,
                                                       param.num_experts,
                                                       0,
                                                       expect_gemv,
                                                       uses_int3_gemm,
                                                       param.gpu_mask_gen_prefill);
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
                             // no zero point (OneDNN prefill; threshold=1 on seq_len=8 exercises multi-token GPU mask gen)
                             Moe3GemmU3TestParams{1, 512, 512, 8, 2, 128, 32, false},
                             Moe3GemmU3TestParams{8, 512, 512, 8, 2, 64, 32, false},
                             Moe3GemmU3TestParams{8, 512, 512, 8, 2, 64, 1, false},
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
                             Moe3GemmU3TestParams{1, 512, 512, 8, 2, 128, 32, true, true, true},
                             // u3 experts with a scalar zero point, the shared one too: in the routed GEMV slots or GEMV
                             // dispatches of its own (decode), OneDNN with a common zero point (prefill)
                             Moe3GemmU3TestParams{1, 512, 512, 8, 2, 128, 32, true, false, true}.with_zp(data_types::u8, true),
                             Moe3GemmU3TestParams{40, 512, 512, 4, 2, 128, 32, true, false, true}.with_zp(data_types::u8, true),
                             Moe3GemmU3TestParams{1, 512, 512, 8, 2, 128}.with_shared(data_types::u3, 64).with_zp(data_types::u8, true),
                             Moe3GemmU3TestParams{40, 512, 512, 4, 2, 128}.with_shared(data_types::u3, 64).with_zp(data_types::u8, true),
                             // a u3 shared expert of another zero point form leaves the routed GEMV slots for its own u3 GEMV
                             // (decode); prefill runs it on OneDNN next to the routed int8 GEMMs: a scalar zero point next to
                             // per-group routed ones, the other way round, and a symmetric down
                             Moe3GemmU3TestParams{1, 512, 512, 8, 2, 128}.with_shared(data_types::u3, 0).with_shared_zp(U3ZeroPoints::scalar_u8()),
                             Moe3GemmU3TestParams{40, 512, 512, 4, 2, 128}.with_shared(data_types::u3, 0).with_shared_zp(U3ZeroPoints::scalar_u8()),
                             Moe3GemmU3TestParams{1, 512, 512, 8, 2, 128}.with_zp(data_types::u8, true).with_shared(data_types::u3, 0).with_shared_zp({}),
                             Moe3GemmU3TestParams{40, 512, 512, 4, 2, 128}.with_zp(data_types::u8, true).with_shared(data_types::u3, 0).with_shared_zp({}),
                             Moe3GemmU3TestParams{1, 512, 512, 8, 2, 128}.with_shared(data_types::u3, 0).with_shared_zp(U3ZeroPoints::symmetric_down()),
                             // a symmetric down next to asymmetric gate and up: the u3 GEMV takes the zero point per projection
                             // (decode, the shared expert in the routed slots too); prefill runs OneDNN, as the int8 GEMMs need
                             // a zero point in every GEMM
                             Moe3GemmU3TestParams{1, 512, 512, 8, 2, 128}.with_symmetric_down(),
                             Moe3GemmU3TestParams{8, 512, 512, 8, 2, 128}.with_shared(data_types::u3, 0).with_symmetric_down(),
                             Moe3GemmU3TestParams{40, 512, 512, 4, 2, 128}.with_shared(data_types::u3, 0).with_symmetric_down(),
                             // u3 gate and up next to a u4 or u8 down (e.g. int3/int4 mixed precision, one group size): neither u3
                             // kernel takes them, so decode and prefill run on the OneDNN grouped GEMM
                             Moe3GemmU3TestParams{1, 512, 512, 8, 2, 128}.with_routed_down(data_types::u4),
                             Moe3GemmU3TestParams{8, 512, 512, 8, 2, 128}.with_routed_down(data_types::u4),
                             Moe3GemmU3TestParams{40, 512, 512, 4, 2, 128}.with_routed_down(data_types::u4),
                             Moe3GemmU3TestParams{1, 512, 512, 8, 2, 128}.with_routed_down(data_types::u8),
                             Moe3GemmU3TestParams{40, 512, 512, 4, 2, 128}.with_routed_down(data_types::u8),
                             // shared expert compressed otherwise: its own u3 GEMV (another group size, per channel) or batched
                             // GEMV (4 and 8-bit) for decode, OneDNN for prefill
                             Moe3GemmU3TestParams{1, 512, 512, 8, 2, 128}.with_shared(data_types::u3, 64),
                             Moe3GemmU3TestParams{4, 512, 512, 8, 2, 128}.with_shared(data_types::u3, 64),
                             Moe3GemmU3TestParams{1, 512, 512, 8, 2, 128}.with_shared(data_types::u3, SIZE_MAX),
                             Moe3GemmU3TestParams{40, 512, 512, 4, 2, 128}.with_shared(data_types::u3, 64),
                             Moe3GemmU3TestParams{1, 512, 512, 8, 2, 128}.with_shared(data_types::u4, 0),
                             // the standalone shared GEMV is compiled with the shared-slot N_BLOCK, which its dispatch must divide by too
                             Moe3GemmU3TestParams{4, 512, 512, 8, 2, 128}.with_shared(data_types::u4, 0),
                             Moe3GemmU3TestParams{1, 512, 512, 8, 2, 128}.with_shared(data_types::i4, 0),
                             Moe3GemmU3TestParams{1, 512, 512, 8, 2, 128}.with_shared(data_types::u8, SIZE_MAX),
                             Moe3GemmU3TestParams{1, 512, 512, 8, 2, 128}.with_shared(data_types::i8, SIZE_MAX),
                             Moe3GemmU3TestParams{40, 512, 512, 4, 2, 128}.with_shared(data_types::u8, SIZE_MAX),
                             // groups of 96 values: no GEMV kernel takes them (an iteration of 3 or 6 lanes' worth for the
                             // batched GEMV, u3 only for the other), so the shared expert decodes on OneDNN
                             Moe3GemmU3TestParams{1, 1536, 1536, 4, 2, 128}.with_shared(data_types::u8, 96, false)));

// The batched GEMV kernels walk K in chunks of min(group sizes, 128) and run N in blocks of N_BLOCK * SUBGROUP_NUM (32).
// Per-channel quantization makes the group size equal to K. A size of 96 is a group size the OneDNN path takes, so the
// primitive accepts it, but a chunk of 96 values is 3 (or 6) per lane, which no GEMV kernel has, and N = 96 would enqueue a
// non-uniform mlp_gate_up / mlp_down work-group. Such shapes must fail to compile.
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
        set_values(hidden_states_mem, std::vector<ov::float16>(tokens * h, ov::float16(0.1F)));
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
                         ::testing::Values(std::make_tuple(size_t{128}, size_t{96}, false),   // mlp_gate_up N = inter_size
                                           std::make_tuple(size_t{128}, size_t{96}, true),    // dynamic tokens
                                           std::make_tuple(size_t{96}, size_t{128}, false),   // mlp_down N = hidden_size
                                           std::make_tuple(size_t{96}, size_t{128}, true)));  // dynamic tokens

// Dynamic seq_len with shared expert: one compiled network steps across CPU mask gen (33), GPU mask gen (16, 8),
// batched GEMV (5, 1), and back to 16 with freshly allocated input buffers to exercise _shared_kernels LRU hit/miss,
// mem_key dnnl::memory re-wrapping, and internal scratch reallocation across dispatch transitions.
TEST(moe_3gemm_compressed_gpu_dynamic_shared, multi_step_dispatch_and_cache) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "No immad support";
    }

    tests::random_generator rg(GET_SUITE_NAME);
    SharedExpertTestGraph g(engine, rg, ov::Dimension::dynamic());
    const int64_t E = static_cast<int64_t>(g.config.num_experts);
    const int64_t h = static_cast<int64_t>(g.config.hidden_size);

    auto net_config = get_test_default_config(engine);
    net_config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network net(engine, g.topo, net_config);
    const size_t eff_threshold = effective_moe_batched_gemv_threshold(engine, g.config.num_experts, 0, 0);

    // Keep prior step buffers alive so step 6 (16, false) gets distinct USM addresses (mem_key != key refresh),
    // then step 7 (16, true) overwrites the same buffers in place to cover steady-state mem_key == key reuse.
    std::vector<memory::ptr> kept_buffers;
    memory::ptr hidden_mem, route_mem;
    for (auto [seq_len, reuse_buffers] : {std::pair{size_t{33}, false},
                                          {size_t{16}, false},
                                          {size_t{8}, false},
                                          {size_t{5}, false},
                                          {size_t{1}, false},
                                          {size_t{16}, false},
                                          {size_t{16}, true}}) {
        g.config.seq_len = seq_len;
        g.ref.config.seq_len = seq_len;
        auto hidden_states = rg.generate_random_1d<ov::float16>(seq_len * g.config.hidden_size, -1.0f, 1.0f, 1000);
        auto routing_weights = g.make_overlapping_routing(seq_len);
        if (!reuse_buffers) {
            hidden_mem = engine.allocate_memory(layout{ov::PartialShape{1, static_cast<int64_t>(seq_len), h}, data_types::f16, format::bfyx});
            route_mem = engine.allocate_memory(layout{ov::PartialShape{1, static_cast<int64_t>(seq_len), E}, data_types::f16, format::bfyx});
            kept_buffers.push_back(hidden_mem);
            kept_buffers.push_back(route_mem);
            net.set_input_data("hidden_states", hidden_mem);
            net.set_input_data("routing_weights", route_mem);
        }
        set_values(hidden_mem, hidden_states);
        set_values(route_mem, routing_weights);
        get_test_stream().finish();

        auto out_mem = net.execute().at("moe_3gemm_fused_compressed").get_memory();

        const auto moe_inst = net.get_primitive("moe_3gemm_fused_compressed");
        const auto executed = moe_inst->get_impl()->get_kernels_dump_info(*moe_inst->get_impl_params()).get_entries();
        const bool expect_gemv = seq_len <= eff_threshold;
        const bool expect_gpu_mask = expects_moe_gpu_mask_gen(engine, seq_len, g.config.num_experts, 0, expect_gemv);
        ASSERT_EQ(executed.find("moe_3gemm_swiglu_mlp_gate_up") != std::string::npos, expect_gemv) << "seq_len=" << seq_len << ": " << executed;
        ASSERT_EQ(executed.find("moe_mask_gen_grouped_mask_gen") != std::string::npos, expect_gpu_mask) << "seq_len=" << seq_len << ": " << executed;

        auto ref_output = g.ref.run_reference_softmax(hidden_states, routing_weights, g.w0_qdq, g.w1_qdq, g.w2_qdq, g.sg_qdq, g.su_qdq, g.sd_qdq, g.s_scalar);
        cldnn::mem_lock<ov::float16, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
        float ref_max = 0.0f;
        for (const auto& v : ref_output) {
            ref_max = std::max(ref_max, std::abs(static_cast<float>(v)));
        }
        const float tol = 0.005f * ref_max + 0.01f;
        for (size_t i = 0; i < ref_output.size(); ++i) {
            ASSERT_NEAR(static_cast<float>(out_ptr[i]), static_cast<float>(ref_output[i]), tol) << "seq_len=" << seq_len << ", i=" << i;
        }
    }
}

// Verify the MoE completion event covers the shared expert on the multi-token GPU mask gen path without calling
// stream.finish() (neither via get_memory(true) nor via a blocking mem_lock copy on usm_device/cl_mem).
TEST(moe_3gemm_compressed_gpu_dynamic_shared, completion_event_without_stream_sync) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "No immad support";
    }
    if (!engine.supports_allocation(allocation_type::usm_host)) {
        GTEST_SKIP() << "usm_host allocation required to read output without stream sync";
    }

    constexpr size_t seq_len = 8;
    const auto cfg = SharedExpertTestGraph::default_config(static_cast<int64_t>(seq_len));
    const size_t eff_threshold = effective_moe_batched_gemv_threshold(engine, cfg.num_experts, 0, 0);
    if (!expects_moe_gpu_mask_gen(engine, seq_len, cfg.num_experts, 0, seq_len <= eff_threshold)) {
        GTEST_SKIP() << "Multi-token GPU mask gen is not active by default on this device";
    }

    tests::random_generator rg(GET_SUITE_NAME);
    SharedExpertTestGraph g(engine, rg, cfg, static_cast<int64_t>(seq_len));
    const int64_t E = static_cast<int64_t>(g.config.num_experts);
    const int64_t h = static_cast<int64_t>(g.config.hidden_size);

    auto net_config = get_test_default_config(engine);
    net_config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network net(engine, g.topo, net_config);

    auto hidden_mem = engine.allocate_memory(layout{ov::PartialShape{1, static_cast<int64_t>(seq_len), h}, data_types::f16, format::bfyx});
    auto route_mem = engine.allocate_memory(layout{ov::PartialShape{1, static_cast<int64_t>(seq_len), E}, data_types::f16, format::bfyx});
    auto host_out =
        engine.allocate_memory(layout{ov::PartialShape{1, static_cast<int64_t>(seq_len), h}, data_types::f16, format::bfyx}, allocation_type::usm_host, false);
    net.set_input_data("hidden_states", hidden_mem);
    net.set_input_data("routing_weights", route_mem);
    net.set_output_memory("moe_3gemm_fused_compressed", host_out);

    auto routing_weights = g.make_overlapping_routing(seq_len);

    for (size_t iter = 0; iter < 4; ++iter) {
        auto hidden_states = rg.generate_random_1d<ov::float16>(seq_len * g.config.hidden_size, -1.0f, 1.0f, 1000);
        set_values(hidden_mem, hidden_states);
        set_values(route_mem, routing_weights);
        get_test_stream().finish();

        // Clear output directly from host memory before launch so no stream operation follows execute().
        auto* raw_out = static_cast<ov::float16*>(host_out->buffer_ptr());
        std::fill_n(raw_out, seq_len * g.config.hidden_size, ov::float16(0.0f));

        auto outputs = net.execute();
        auto ev = net.get_primitive_event("moe_3gemm_fused_compressed");
        ASSERT_NE(ev, nullptr) << "iter=" << iter;
        ev->wait();

        auto out_mem = outputs.at("moe_3gemm_fused_compressed").get_memory(false);
        ASSERT_TRUE(engine.is_the_same_buffer(*host_out, *out_mem));

        const auto moe_inst = net.get_primitive("moe_3gemm_fused_compressed");
        const auto executed = moe_inst->get_impl()->get_kernels_dump_info(*moe_inst->get_impl_params()).get_entries();
        ASSERT_NE(executed.find("moe_mask_gen_grouped_mask_gen"), std::string::npos) << "iter=" << iter << ": " << executed;

        auto ref_full = g.ref.run_reference_softmax(hidden_states, routing_weights, g.w0_qdq, g.w1_qdq, g.w2_qdq, g.sg_qdq, g.su_qdq, g.sd_qdq, g.s_scalar);
        Moe3GemmConfig routed_cfg = g.config;
        routed_cfg.has_shared_expert = false;
        Moe3GemmReference routed_ref(routed_cfg, rg);
        auto ref_routed = routed_ref.run_reference_softmax(hidden_states, routing_weights, g.w0_qdq, g.w1_qdq, g.w2_qdq);

        float ref_max = 0.0f;
        float shared_delta_max = 0.0f;
        for (size_t i = 0; i < ref_full.size(); ++i) {
            ref_max = std::max(ref_max, std::abs(static_cast<float>(ref_full[i])));
            shared_delta_max = std::max(shared_delta_max, std::abs(static_cast<float>(ref_full[i]) - static_cast<float>(ref_routed[i])));
        }
        const float tol = 0.005f * ref_max + 0.01f;
        ASSERT_GT(shared_delta_max, 5.0f * tol) << "Shared expert contribution too small to distinguish from routed-only output";
        for (size_t i = 0; i < ref_full.size(); ++i) {
            ASSERT_NEAR(static_cast<float>(raw_out[i]), static_cast<float>(ref_full[i]), tol) << "iter=" << iter << ", i=" << i;
        }
    }
}

// Regular MoE coverage: gemma-4 (H=2816, I=704 non-multiple-of-256, gs=64, GEGLU_TANH & SWIGLU) and
// qwen3.6 (H=2048, I=512, gs=64, SWIGLU) shapes across T=1 & T=4 batched GEMV (u4 asym & i4 sym, with and without
// shared expert) and OneDNN grouped GEMM prefill (f16 multicast row_lut gather, dyn_quan int8 gather, misaligned
// hidden_states view, and 512B/256B block_read/write scatter_reduce).
struct Moe3GemmShapeParams {
    size_t seq_len;
    size_t hidden_size;
    size_t inter_size;
    size_t num_experts;
    size_t top_k;
    size_t group_size;
    ov::op::internal::MOE::Activation_type activation_type;
    bool has_shared_expert = false;
    size_t batched_gemv_threshold = 32;
    bool symmetric_i4 = false;
    uint64_t dq_group_size = 0;  // 0: f16 prefill gather; >0: allow MoE3GemmDynQuan above dq_threshold
    size_t dq_threshold = 256;
    bool misaligned_hidden_states = false;
};

class moe_3gemm_compressed_gpu_more_shapes : public ::testing::TestWithParam<Moe3GemmShapeParams> {};

TEST_P(moe_3gemm_compressed_gpu_more_shapes, accuracy_and_dispatch) {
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
    config.is_signed = param.symmetric_i4;
    config.has_shared_expert = param.has_shared_expert;
    config.activation_type = param.activation_type;
    Moe3GemmReference ref(config, rg);

    auto hidden_states = rg.generate_random_1d<ov::float16>(config.seq_len * config.hidden_size, -0.5f, 0.5f, 1000);
    auto routing_weights = rg.generate_random_1d<ov::float16>(config.seq_len * config.num_experts, -1.0f, 1.0f, 1000);

    const auto hidden = static_cast<int64_t>(config.hidden_size);
    const auto gs = static_cast<int64_t>(config.group_size);
    topology topology;
    std::vector<input_info> moe_inputs{input_info("hidden_states"), input_info("router", 0), input_info("router", 1)};

    auto make_empty_zp = [&]() {
        auto one_byte = engine.allocate_memory(layout{ov::PartialShape{1}, data_types::u8, format::bfyx}, false);
        return engine.reinterpret_buffer(*one_byte, layout{ov::PartialShape{0}, data_types::dynamic, format::bfyx});
    };

    auto add_4bit_experts = [&](const std::string& prefix, size_t experts) {
        const auto E = static_cast<int64_t>(experts);
        const auto w_dt = param.symmetric_i4 ? data_types::i4 : data_types::u4;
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
            std::vector<uint8_t> q, zp;
            std::vector<ov::float16> scale;
            if (param.symmetric_i4) {
                std::tie(q, scale) = ref.quantize_symmetric(values, experts, k, n, config.group_size);
            } else {
                std::tie(q, scale, zp) = ref.quantize(values, experts, k, n, config.group_size);
            }
            qdq[i] = ref.dequantize(q, scale, zp, experts, k, n, config.group_size);

            auto w_mem = engine.allocate_memory({w_dt, format::bfyx, {E, static_cast<int64_t>(n), gs, groups}});
            set_values(w_mem, ref.pack(q));
            auto s_fmt = groups > 1 ? format::byfx : format::bfyx;
            auto s_shape = groups > 1 ? ov::PartialShape{E, static_cast<int64_t>(n), groups, 1} : ov::PartialShape{E, static_cast<int64_t>(n), 1};
            auto s_mem = engine.allocate_memory(layout{s_shape, data_types::f16, s_fmt});
            set_values(s_mem, scale);
            memory::ptr z_mem;
            if (param.symmetric_i4) {
                z_mem = make_empty_zp();
            } else {
                z_mem = engine.allocate_memory(layout{s_shape, data_types::u4, s_fmt});
                set_values(z_mem, ref.pack(zp));
            }

            const std::string name = prefix + std::to_string(i);
            topology.add(data(name + "_weight", w_mem));
            topology.add(data(name + "_scale", s_mem));
            topology.add(data(name + "_zp", z_mem));
            moe_inputs.insert(moe_inputs.end(), {input_info(name + "_weight"), input_info(name + "_scale"), input_info(name + "_zp")});
        }
        return qdq;
    };

    const auto w_qdq = add_4bit_experts("w", config.num_experts);
    std::array<std::vector<float>, 3> s_qdq;
    std::vector<float> s_gate_scalar;
    if (param.has_shared_expert) {
        s_qdq = add_4bit_experts("s", 1);
        auto s_gate_scalar_f16 = rg.generate_random_1d<ov::float16>(config.hidden_size, -0.1f, 0.1f, 1000);
        s_gate_scalar.assign(s_gate_scalar_f16.begin(), s_gate_scalar_f16.end());
        auto mem = engine.allocate_memory({data_types::f16, format::bfyx, {1, 1, 1, hidden}});
        set_values(mem, s_gate_scalar_f16);
        topology.add(data("s_gate_scalar", mem));
        moe_inputs.push_back(input_info("s_gate_scalar"));
    }

    const layout hs_layout{ov::PartialShape{1, static_cast<int64_t>(config.seq_len), hidden}, data_types::f16, format::bfyx};
    memory::ptr hidden_states_parent;
    memory::ptr hidden_states_mem;
    if (param.misaligned_hidden_states) {
        if (!engine.supports_allocation(allocation_type::usm_device)) {
            GTEST_SKIP() << "Requires USM subbuffer support";
        }
        hidden_states_parent = engine.allocate_memory({ov::PartialShape{static_cast<int64_t>(hidden_states.size() + 1)}, data_types::f16, format::bfyx});
        hidden_states_mem = engine.create_subbuffer(*hidden_states_parent, hs_layout, sizeof(ov::float16));
        ASSERT_NE(reinterpret_cast<uintptr_t>(hidden_states_mem->buffer_ptr()) % 16, 0u);
    } else {
        hidden_states_mem = engine.allocate_memory(hs_layout);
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
    moe_config.has_zp = !param.symmetric_i4;
    moe_config.num_shared_expert = param.has_shared_expert ? 1 : 0;
    moe_config.activation_type = param.activation_type;
    topology.add(moe_3gemm_fused_compressed("moe", moe_inputs, moe_config));

    auto net_config = get_test_default_config(engine);
    net_config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    net_config.set_property(ov::intel_gpu::moe_batched_gemv_threshold(param.batched_gemv_threshold));
    net_config.set_user_property(ov::hint::dynamic_quantization_group_size(param.dq_group_size));
    net_config.set_property(ov::intel_gpu::moe_dynamic_quantization_threshold(param.dq_threshold));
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
        const bool expect_dyn_quan = !expect_gemv && engine.get_device_info().arch >= gpu_arch::xe2 && param.seq_len > param.dq_threshold &&
                                     expects_moe_dyn_quan(param.dq_group_size, UINT64_MAX, param.group_size);
        ASSERT_EQ(executed_kernels.find("moe_3gemm_swiglu_mlp_gate_up") != std::string::npos, expect_gemv) << executed_kernels;
        if (!expect_gemv) {
            ASSERT_NE(executed_kernels.find("moe_gather_ref_prefill_gather"), std::string::npos) << executed_kernels;
            ASSERT_EQ(executed_kernels.find("moe_gather_ref_prefill_gather_i8") != std::string::npos, expect_dyn_quan) << executed_kernels;
            ASSERT_NE(executed_kernels.find("moe_scatter_reduction_row_lut_prefill_scatter_reduce"), std::string::npos) << executed_kernels;
        }

        auto ref_output = ref.run_reference_softmax(hidden_states, routing_weights, w_qdq[0], w_qdq[1], w_qdq[2], s_qdq[0], s_qdq[1], s_qdq[2], s_gate_scalar);
        cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output_mem, get_test_stream());
        ASSERT_EQ(output_ptr.size(), ref_output.size());
        float ref_max = 0.0f;
        for (const auto& v : ref_output) {
            ref_max = std::max(ref_max, std::abs(static_cast<float>(v)));
        }
        const float relative_tolerance = expect_dyn_quan ? 0.03f : (param.has_shared_expert && !expect_gemv ? 0.20f : 0.01f);
        const float tolerance = relative_tolerance * ref_max + 0.02f;
        for (size_t i = 0; i < ref_output.size(); ++i) {
            ASSERT_NEAR(static_cast<float>(output_ptr[i]), static_cast<float>(ref_output[i]), tolerance) << "exec_iter = " << exec_iter << ", i = " << i;
        }
    }
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         moe_3gemm_compressed_gpu_more_shapes,
                         ::testing::Values(
                             // gemma-4 shape (H=2816, I=704 non-multiple-of-256, gs=64): SWIGLU & GEGLU_TANH, u4 asym & i4 sym
                             Moe3GemmShapeParams{1, 2816, 704, 8, 8, 64, ov::op::internal::MOE::Activation_type::SWIGLU, false, 32},
                             Moe3GemmShapeParams{4, 2816, 704, 8, 8, 64, ov::op::internal::MOE::Activation_type::SWIGLU, false, 32},
                             Moe3GemmShapeParams{1, 2816, 704, 8, 8, 64, ov::op::internal::MOE::Activation_type::GEGLU_TANH, false, 32},
                             Moe3GemmShapeParams{4, 2816, 704, 8, 8, 64, ov::op::internal::MOE::Activation_type::GEGLU_TANH, false, 32, true},
                             // Shared expert with gemma-4 shape (u4 asym & i4 sym, T=1, T=4 & T=9 grouped prefill)
                             Moe3GemmShapeParams{1, 2816, 704, 8, 4, 64, ov::op::internal::MOE::Activation_type::GEGLU_TANH, true, 32},
                             Moe3GemmShapeParams{4, 2816, 704, 8, 4, 64, ov::op::internal::MOE::Activation_type::SWIGLU, true, 32, true},
                             Moe3GemmShapeParams{9, 2816, 704, 8, 4, 64, ov::op::internal::MOE::Activation_type::SWIGLU, true, 1},
                             Moe3GemmShapeParams{9, 2816, 704, 8, 4, 64, ov::op::internal::MOE::Activation_type::SWIGLU, false, 1},
                             // qwen3.6 shape (H=2048, I=512, gs=64, top_k=8)
                             Moe3GemmShapeParams{1, 2048, 512, 8, 8, 64, ov::op::internal::MOE::Activation_type::SWIGLU, false, 32},
                             Moe3GemmShapeParams{4, 2048, 512, 8, 8, 64, ov::op::internal::MOE::Activation_type::SWIGLU, false, 32, true},
                             // Grouped GEMM prefill: f16 multicast row_lut gather, dyn_quan int8 gather, misaligned view, and 512B/256B scatter
                             Moe3GemmShapeParams{4, 2816, 704, 8, 8, 64, ov::op::internal::MOE::Activation_type::GEGLU_TANH, false, 1},
                             Moe3GemmShapeParams{17, 2816, 704, 8, 8, 64, ov::op::internal::MOE::Activation_type::GEGLU_TANH, false, 1},
                             Moe3GemmShapeParams{17, 2048, 512, 8, 8, 64, ov::op::internal::MOE::Activation_type::SWIGLU, false, 1},
                             Moe3GemmShapeParams{17, 2048, 512, 8, 8, 64, ov::op::internal::MOE::Activation_type::SWIGLU, false, 1, false, 64, 1},
                             Moe3GemmShapeParams{9, 2048, 512, 8, 4, 64, ov::op::internal::MOE::Activation_type::SWIGLU, false, 1, false, 0, 256, true},
                             // Double-pumped I >= 1024 mlp_down (I=1408 = 1024 + 384) & block_read2 fallbacks (H % 256 != 0 and H > 4096)
                             Moe3GemmShapeParams{1, 2048, 1408, 8, 4, 64, ov::op::internal::MOE::Activation_type::SWIGLU, false, 32},
                             Moe3GemmShapeParams{9, 384, 256, 8, 4, 64, ov::op::internal::MOE::Activation_type::SWIGLU, false, 1},
                             Moe3GemmShapeParams{5, 4608, 512, 8, 4, 128, ov::op::internal::MOE::Activation_type::SWIGLU, false, 1}));

// Xe3p u4/i4 selectors & zero-point combinations:
// - Per-channel u4/i4 on I % 128 == 64 (e.g., H=256, I=192, group_size=SIZE_MAX)
// - Non-power-of-2 32-aligned group_size=96 and N % 8 == 0 && N % 32 != 0 (I=136) on Xe3p {N_BLOCK=2, SUBGROUP_NUM=4}
// - 4-bit weights paired with u8 and signed i4 zero points, plus mixed u4 asym gate/up + i4 sym down
struct MoeU4I4SelectorParams {
    size_t seq_len;
    size_t hidden_size;
    size_t inter_size;
    size_t group_size;  // SIZE_MAX: per-channel
    data_types gate_up_w_dt;
    data_types gate_up_zp_dt;  // dynamic: symmetric (no ZP)
    data_types down_w_dt;
    data_types down_zp_dt;  // dynamic: symmetric (no ZP)
    bool has_shared_expert = false;
    bool xe3p_only = false;
};

class moe_3gemm_u4_i4_selectors : public ::testing::TestWithParam<MoeU4I4SelectorParams> {};

TEST_P(moe_3gemm_u4_i4_selectors, accuracy) {
    const auto& p = GetParam();
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "No immad support";
    }
    if (p.xe3p_only && engine.get_device_info().arch < gpu_arch::xe3p) {
        GTEST_SKIP() << "Requires Xe3p fast SIMD32 u4/i4 GEMV selector";
    }

    tests::random_generator rg(GET_SUITE_NAME);
    constexpr size_t E = 4;
    constexpr size_t top_k = 2;
    const size_t H = p.hidden_size;
    const size_t I = p.inter_size;
    const size_t gu_gs = (p.group_size == std::numeric_limits<size_t>::max()) ? H : p.group_size;
    const size_t dn_gs = (p.group_size == std::numeric_limits<size_t>::max()) ? I : p.group_size;

    auto pack_4bit = [](const std::vector<uint8_t>& vals) {
        std::vector<uint8_t> out((vals.size() + 1) / 2, 0);
        for (size_t i = 0; i < vals.size(); i += 2) {
            const uint8_t lo = vals[i] & 0xFu;
            const uint8_t hi = (i + 1 < vals.size()) ? (vals[i + 1] & 0xFu) : 0u;
            out[i / 2] = static_cast<uint8_t>(lo | (hi << 4));
        }
        return out;
    };

    auto make_empty_zp = [&]() {
        auto one_byte = engine.allocate_memory(layout{ov::PartialShape{1}, data_types::u8, format::bfyx}, false);
        return engine.reinterpret_buffer(*one_byte, layout{ov::PartialShape{0}, data_types::dynamic, format::bfyx});
    };

    auto build_proj = [&](const std::string& name,
                          size_t experts,
                          size_t k,
                          size_t n,
                          size_t gs,
                          data_types w_dt,
                          data_types zp_dt,
                          topology& topo,
                          std::vector<input_info>& inputs) -> std::vector<float> {
        const bool w_signed = (w_dt == data_types::i4);
        const bool has_zp = (zp_dt != data_types::dynamic);
        const bool zp_int4 = (zp_dt == data_types::u4 || zp_dt == data_types::i4);
        const bool zp_signed = (zp_dt == data_types::i4 || zp_dt == data_types::i8);
        const size_t G = k / gs;

        std::vector<uint8_t> q_raw(experts * n * k);
        std::vector<ov::float16> scales(experts * G * n);
        std::vector<uint8_t> zp_raw(experts * G * n, 0);
        std::vector<float> qdq(experts * k * n, 0.0f);

        auto rnd = rg.generate_random_1d<float>(experts * k * n, -0.4f, 0.4f, 1000);
        for (size_t e = 0; e < experts; ++e) {
            for (size_t c = 0; c < n; ++c) {
                for (size_t g = 0; g < G; ++g) {
                    const ov::float16 s_h(0.02f + 0.005f * static_cast<float>((e + c + g) % 5));
                    const float s = static_cast<float>(s_h);
                    scales[(e * G + g) * n + c] = s_h;
                    int z_int = 0;
                    if (has_zp) {
                        if (zp_signed) {
                            z_int = static_cast<int>((e + c + g) % 5) - 2;  // [-2, 2] fits both i4 and i8
                        } else {
                            z_int = static_cast<int>((e + c + g) % 5) + 1;  // [1, 5] fits both u4 and u8
                        }
                        zp_raw[(e * G + g) * n + c] = static_cast<uint8_t>(static_cast<int8_t>(z_int));
                    }
                    for (size_t r = g * gs; r < (g + 1) * gs; ++r) {
                        const float target = rnd[(e * k + r) * n + c];
                        int q_int = static_cast<int>(std::round(target / s)) + z_int;
                        q_int = w_signed ? std::clamp(q_int, -8, 7) : std::clamp(q_int, 0, 15);
                        q_raw[(e * n + c) * k + r] = static_cast<uint8_t>(static_cast<int8_t>(q_int));
                        qdq[(e * k + r) * n + c] = static_cast<float>(q_int - z_int) * s;
                    }
                }
            }
        }

        const auto E_i64 = static_cast<int64_t>(experts);
        const auto n_i64 = static_cast<int64_t>(n);
        const auto gs_i64 = static_cast<int64_t>(gs);
        const auto G_i64 = static_cast<int64_t>(G);

        auto w_mem = engine.allocate_memory({w_dt, format::bfyx, {E_i64, n_i64, gs_i64, G_i64}});
        set_values(w_mem, pack_4bit(q_raw));

        const auto s_fmt = G > 1 ? format::byfx : format::bfyx;
        const auto s_shape = G > 1 ? ov::PartialShape{E_i64, n_i64, G_i64, 1} : ov::PartialShape{E_i64, n_i64, 1};
        auto s_mem = engine.allocate_memory(layout{s_shape, data_types::f16, s_fmt});
        set_values(s_mem, scales);

        memory::ptr z_mem;
        if (!has_zp) {
            z_mem = make_empty_zp();
        } else {
            z_mem = engine.allocate_memory(layout{s_shape, zp_dt, s_fmt});
            set_values(z_mem, zp_int4 ? pack_4bit(zp_raw) : zp_raw);
        }

        topo.add(data(name + "_w", w_mem));
        topo.add(data(name + "_s", s_mem));
        topo.add(data(name + "_z", z_mem));
        inputs.insert(inputs.end(), {input_info(name + "_w"), input_info(name + "_s"), input_info(name + "_z")});
        return qdq;
    };

    Moe3GemmConfig ref_cfg{};
    ref_cfg.batch_size = 1;
    ref_cfg.seq_len = p.seq_len;
    ref_cfg.hidden_size = H;
    ref_cfg.inter_size = I;
    ref_cfg.num_experts = E;
    ref_cfg.top_k = top_k;
    ref_cfg.group_size = gu_gs;
    ref_cfg.is_u4 = true;
    ref_cfg.has_shared_expert = p.has_shared_expert;
    Moe3GemmReference ref(ref_cfg, rg);

    auto hidden_states = rg.generate_random_1d<ov::float16>(p.seq_len * H, -0.5f, 0.5f, 1000);
    auto routing_weights = rg.generate_random_1d<ov::float16>(p.seq_len * E, -1.0f, 1.0f, 1000);
    auto hs_mem = engine.allocate_memory(layout{ov::PartialShape{1, static_cast<int64_t>(p.seq_len), static_cast<int64_t>(H)}, data_types::f16, format::bfyx});
    auto rw_mem = engine.allocate_memory(layout{ov::PartialShape{1, static_cast<int64_t>(p.seq_len), static_cast<int64_t>(E)}, data_types::f16, format::bfyx});
    set_values(hs_mem, hidden_states);
    set_values(rw_mem, routing_weights);

    topology topo;
    topo.add(input_layout("hidden_states", hs_mem->get_layout()));
    topo.add(input_layout("routing_weights", rw_mem->get_layout()));

    MoERouterFused::Config router_cfg;
    router_cfg.num_expert = E;
    router_cfg.top_k = top_k;
    topo.add(moe_router_fused("router", {input_info("routing_weights")}, router_cfg));

    std::vector<input_info> moe_inputs{input_info("hidden_states"), input_info("router", 0), input_info("router", 1)};
    auto w0_qdq = build_proj("w0", E, H, I, gu_gs, p.gate_up_w_dt, p.gate_up_zp_dt, topo, moe_inputs);
    auto w1_qdq = build_proj("w1", E, H, I, gu_gs, p.gate_up_w_dt, p.gate_up_zp_dt, topo, moe_inputs);
    auto w2_qdq = build_proj("w2", E, I, H, dn_gs, p.down_w_dt, p.down_zp_dt, topo, moe_inputs);

    std::vector<float> sg_qdq, su_qdq, sd_qdq, s_scalar;
    if (p.has_shared_expert) {
        sg_qdq = build_proj("sg", 1, H, I, gu_gs, p.gate_up_w_dt, p.gate_up_zp_dt, topo, moe_inputs);
        su_qdq = build_proj("su", 1, H, I, gu_gs, p.gate_up_w_dt, p.gate_up_zp_dt, topo, moe_inputs);
        sd_qdq = build_proj("sd", 1, I, H, dn_gs, p.down_w_dt, p.down_zp_dt, topo, moe_inputs);
        auto sc_f16 = rg.generate_random_1d<ov::float16>(H, -0.1f, 0.1f, 1000);
        s_scalar.assign(sc_f16.begin(), sc_f16.end());
        auto sc_mem = engine.allocate_memory({data_types::f16, format::bfyx, {1, 1, 1, static_cast<int64_t>(H)}});
        set_values(sc_mem, sc_f16);
        topo.add(data("s_scalar", sc_mem));
        moe_inputs.push_back(input_info("s_scalar"));
    }
    get_test_stream().finish();

    cldnn::MOECompressed::Config moe_cfg;
    moe_cfg.hidden_size = H;
    moe_cfg.inter_size = I;
    moe_cfg.num_expert = E;
    moe_cfg.top_k = top_k;
    moe_cfg.group_size = p.group_size;
    moe_cfg.out_type = data_types::f16;
    moe_cfg.has_zp = (p.gate_up_zp_dt != data_types::dynamic || p.down_zp_dt != data_types::dynamic);
    moe_cfg.num_shared_expert = p.has_shared_expert ? 1 : 0;
    topo.add(moe_3gemm_fused_compressed("moe", moe_inputs, moe_cfg));

    auto net_cfg = get_test_default_config(engine);
    net_cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network net(engine, topo, net_cfg);
    net.set_input_data("hidden_states", hs_mem);
    net.set_input_data("routing_weights", rw_mem);

    auto out_mem = net.execute().at("moe").get_memory();
    const auto moe_inst = net.get_primitive("moe");
    const auto executed = moe_inst->get_impl()->get_kernels_dump_info(*moe_inst->get_impl_params()).get_entries();
    ASSERT_NE(executed.find("moe_3gemm_swiglu_mlp_gate_up"), std::string::npos) << executed;
    ASSERT_NE(executed.find("moe_3gemm_swiglu_mlp_down"), std::string::npos) << executed;

    auto expected = ref.run_reference_softmax(hidden_states, routing_weights, w0_qdq, w1_qdq, w2_qdq, sg_qdq, su_qdq, sd_qdq, s_scalar);
    cldnn::mem_lock<ov::float16, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
    ASSERT_EQ(out_ptr.size(), expected.size());
    float ref_max = 0.0f;
    for (const auto& v : expected) {
        ref_max = std::max(ref_max, std::abs(static_cast<float>(v)));
    }
    const float tol = 0.015f * ref_max + 0.025f;
    for (size_t i = 0; i < expected.size(); ++i) {
        ASSERT_NEAR(static_cast<float>(out_ptr[i]), static_cast<float>(expected[i]), tol) << "i=" << i;
    }
}

INSTANTIATE_TEST_SUITE_P(
    smoke,
    moe_3gemm_u4_i4_selectors,
    ::testing::Values(
        // Per-channel (group_size=SIZE_MAX) on I % 128 == 64 (newly admitted on Xe3p)
        MoeU4I4SelectorParams{1,
                              256,
                              192,
                              std::numeric_limits<size_t>::max(),
                              data_types::i4,
                              data_types::dynamic,
                              data_types::i4,
                              data_types::dynamic,
                              false,
                              true},
        MoeU4I4SelectorParams{2, 256, 192, std::numeric_limits<size_t>::max(), data_types::u4, data_types::u4, data_types::u4, data_types::u4, true, true},
        // group_size=96 (96 % 32 == 0, 96 % 64 != 0) & per-channel gemma-4 (2816, 704, I % 128 == 64) on Xe3p
        MoeU4I4SelectorParams{1, 192, 192, 96, data_types::u4, data_types::u4, data_types::u4, data_types::u4, false, true},
        MoeU4I4SelectorParams{1,
                              2816,
                              704,
                              std::numeric_limits<size_t>::max(),
                              data_types::i4,
                              data_types::dynamic,
                              data_types::i4,
                              data_types::dynamic,
                              false,
                              true},
        // u4/i4 weights paired with u8 and signed i4 zero points
        MoeU4I4SelectorParams{1, 128, 256, 64, data_types::u4, data_types::u8, data_types::u4, data_types::u8, false, false},
        MoeU4I4SelectorParams{2, 128, 256, 64, data_types::i4, data_types::i4, data_types::i4, data_types::i4, false, false},
        // Mixed u4 asym gate/up + i4 sym down (gs=32 and gs=64, with shared expert)
        MoeU4I4SelectorParams{1, 128, 256, 32, data_types::u4, data_types::u8, data_types::i4, data_types::dynamic, false, false},
        MoeU4I4SelectorParams{2, 256, 512, 64, data_types::u4, data_types::u4, data_types::i4, data_types::dynamic, true, false}));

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
    topo.add(input_layout("routing_weights", layout{ov::PartialShape{1, -1, static_cast<int64_t>(config.num_experts)}, data_types::f16, format::bfyx}));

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
            ASSERT_NEAR(static_cast<float>(out_ptr[i]), static_cast<float>(expected[i]), tolerance) << "seq_len=" << seq_len << " i=" << i;
        }
    }
}

struct MoeGemm2ClampParams {
    size_t seq_len;
    size_t gate_idx;
};

class moe_3gemm_gemm2_clamp : public ::testing::TestWithParam<MoeGemm2ClampParams> {};

TEST_P(moe_3gemm_gemm2_clamp, fused_decode_and_prefill) {
    const auto& param = GetParam();
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "No immad support";
    }

    constexpr size_t hidden_size = 128;
    constexpr size_t inter_size = 64;
    constexpr size_t num_experts = 8;
    constexpr size_t top_k = 4;
    constexpr size_t group_size = 32;
    constexpr size_t groups_gate_up = hidden_size / group_size;
    constexpr size_t groups_down = inter_size / group_size;
    constexpr float clamp_min = -7.0f;
    constexpr float clamp_max = 7.0f;
    constexpr float swish_beta = 1.702f;

    tests::random_generator rg(GET_SUITE_NAME);
    Moe3GemmConfig ref_config{1, param.seq_len, hidden_size, inter_size, num_experts, top_k, group_size, true, true};
    Moe3GemmReference ref(ref_config, rg);

    auto hidden = rg.generate_random_1d<ov::float16>(param.seq_len * hidden_size, -0.5f, 0.5f, 1024);
    auto gate_values = rg.generate_random_1d<float>(num_experts * hidden_size * inter_size, -0.05f, 0.05f, 1024);
    auto up_values = rg.generate_random_1d<float>(num_experts * hidden_size * inter_size, -0.05f, 0.05f, 1024);
    auto down_values = rg.generate_random_1d<float>(num_experts * inter_size * hidden_size, -0.05f, 0.05f, 1024);
    auto bias_up = rg.generate_random_1d<ov::float16>(num_experts * 2 * inter_size, -0.1f, 0.1f, 1024);
    auto bias_down = rg.generate_random_1d<ov::float16>(num_experts * hidden_size, -0.1f, 0.1f, 1024);

    auto [gate_q, gate_scale] = ref.quantize_symmetric(gate_values, num_experts, hidden_size, inter_size, group_size);
    auto [up_q, up_scale] = ref.quantize_symmetric(up_values, num_experts, hidden_size, inter_size, group_size);
    auto [down_q, down_scale] = ref.quantize_symmetric(down_values, num_experts, inter_size, hidden_size, group_size);
    const auto gate_qdq = ref.dequantize(gate_q, gate_scale, {}, num_experts, hidden_size, inter_size, group_size);
    const auto up_qdq = ref.dequantize(up_q, up_scale, {}, num_experts, hidden_size, inter_size, group_size);
    const auto down_qdq = ref.dequantize(down_q, down_scale, {}, num_experts, inter_size, hidden_size, group_size);

    std::vector<uint8_t> gate_up_q(num_experts * 2 * inter_size * hidden_size);
    std::vector<ov::float16> gate_up_scale(num_experts * 2 * inter_size * groups_gate_up);
    std::vector<ov::float16> ordered_bias_up(num_experts * 2 * inter_size);
    for (size_t expert = 0; expert < num_experts; ++expert) {
        for (size_t group = 0; group < groups_gate_up; ++group) {
            for (size_t column = 0; column < inter_size; ++column) {
                const size_t gate_col = 2 * column + param.gate_idx;
                const size_t up_col = 2 * column + (1 - param.gate_idx);
                const size_t scale_dst_gate = expert * (2 * inter_size * groups_gate_up) + group * 2 * inter_size + gate_col;
                const size_t scale_dst_up = expert * (2 * inter_size * groups_gate_up) + group * 2 * inter_size + up_col;
                const size_t scale_src = expert * (inter_size * groups_gate_up) + group * inter_size + column;
                gate_up_scale[scale_dst_gate] = gate_scale[scale_src];
                gate_up_scale[scale_dst_up] = up_scale[scale_src];
            }
        }
        for (size_t column = 0; column < inter_size; ++column) {
            const size_t gate_col = 2 * column + param.gate_idx;
            const size_t up_col = 2 * column + (1 - param.gate_idx);
            const size_t gate_src = expert * inter_size * hidden_size + column * hidden_size;
            const size_t up_src = gate_src;
            const size_t gate_dst = expert * (2 * inter_size * hidden_size) + gate_col * hidden_size;
            const size_t up_dst = expert * (2 * inter_size * hidden_size) + up_col * hidden_size;
            for (size_t row = 0; row < hidden_size; ++row) {
                gate_up_q[gate_dst + row] = gate_q[gate_src + row];
                gate_up_q[up_dst + row] = up_q[up_src + row];
            }
            ordered_bias_up[expert * 2 * inter_size + gate_col] = bias_up[expert * 2 * inter_size + 2 * column];
            ordered_bias_up[expert * 2 * inter_size + up_col] = bias_up[expert * 2 * inter_size + 2 * column + 1];
        }
    }

    std::vector<ov::float16> topk_weights(param.seq_len * top_k);
    std::vector<int32_t> topk_ids(param.seq_len * top_k);
    constexpr std::array<float, top_k> route_values{0.4f, 0.3f, 0.2f, 0.1f};
    for (size_t token = 0; token < param.seq_len; ++token) {
        for (size_t slot = 0; slot < top_k; ++slot) {
            topk_weights[token * top_k + slot] = ov::float16(route_values[slot]);
            topk_ids[token * top_k + slot] = static_cast<int32_t>((token + slot * 2) % num_experts);
        }
    }

    const auto seq_len_dim = static_cast<int64_t>(param.seq_len);
    const auto hidden_size_dim = static_cast<int64_t>(hidden_size);
    const auto inter_size_dim = static_cast<int64_t>(inter_size);
    const auto num_experts_dim = static_cast<int64_t>(num_experts);
    const auto top_k_dim = static_cast<int64_t>(top_k);
    const auto group_size_dim = static_cast<int64_t>(group_size);
    topology topology(input_layout("hidden_states", layout{{seq_len_dim, hidden_size_dim}, data_types::f16, format::bfyx}),
                      input_layout("topk_weights", layout{{seq_len_dim, top_k_dim}, data_types::f16, format::bfyx}),
                      input_layout("topk_ids", layout{{seq_len_dim, top_k_dim}, data_types::i32, format::bfyx}));

    auto make_weight_mem = [&](const std::vector<uint8_t>& packed, int64_t output_size, int64_t groups) {
        auto mem = engine.allocate_memory(layout{{num_experts_dim, output_size, group_size_dim, groups}, data_types::i4, format::bfyx});
        set_values(mem, ref.pack(packed));
        return mem;
    };
    auto make_scale_mem = [&](const std::vector<ov::float16>& values, int64_t output_size, int64_t groups) {
        auto mem = engine.allocate_memory(layout{ov::PartialShape{num_experts, output_size, groups, 1}, data_types::f16, format::byfx});
        set_values(mem, values);
        return mem;
    };

    auto gu_weight_mem = make_weight_mem(gate_up_q, 2 * inter_size_dim, static_cast<int64_t>(groups_gate_up));
    auto gu_scale_mem = make_scale_mem(gate_up_scale, 2 * inter_size_dim, static_cast<int64_t>(groups_gate_up));
    auto down_weight_mem = make_weight_mem(down_q, hidden_size_dim, static_cast<int64_t>(groups_down));
    auto down_scale_mem = make_scale_mem(down_scale, hidden_size_dim, static_cast<int64_t>(groups_down));
    auto gu_bias_mem = engine.allocate_memory(layout{{num_experts_dim, 1, 2 * inter_size_dim}, data_types::f16, format::bfyx});
    auto down_bias_mem = engine.allocate_memory(layout{{num_experts_dim, 1, hidden_size_dim}, data_types::f16, format::bfyx});
    set_values(gu_bias_mem, ordered_bias_up);
    set_values(down_bias_mem, bias_down);

    topology.add(data("gu_weight", gu_weight_mem));
    topology.add(data("gu_scale", gu_scale_mem));
    topology.add(data("gu_bias", gu_bias_mem));
    topology.add(data("down_weight", down_weight_mem));
    topology.add(data("down_scale", down_scale_mem));
    topology.add(data("down_bias", down_bias_mem));

    cldnn::MOECompressed::Config moe_config;
    moe_config.expert_type = ov::op::internal::MOE::Expert_type::GEMM2_BIAS_SWIGLU_CLAMP;
    moe_config.hidden_size = hidden_size;
    moe_config.inter_size = inter_size;
    moe_config.num_expert = num_experts;
    moe_config.top_k = top_k;
    moe_config.group_size = group_size;
    moe_config.has_zp = false;
    moe_config.out_type = data_types::f16;
    moe_config.activation_type = ov::op::internal::MOE::Activation_type::SWIGLU;
    moe_config.gate_idx = param.gate_idx;
    moe_config.expert_alpha = clamp_max;
    moe_config.expert_beta = swish_beta;

    topology.add(moe_3gemm_fused_compressed("moe",
                                            {input_info("hidden_states"),
                                             input_info("topk_weights"),
                                             input_info("topk_ids"),
                                             input_info("gu_weight"),
                                             input_info("gu_scale"),
                                             input_info("gu_bias"),
                                             input_info("gu_bias"),
                                             input_info("down_bias"),
                                             input_info("down_bias"),
                                             input_info("down_weight"),
                                             input_info("down_scale"),
                                             input_info("down_bias")},
                                            moe_config,
                                            {},
                                            {},
                                            0,
                                            true));

    auto net_config = get_test_default_config(engine);
    net_config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    net_config.set_property(ov::intel_gpu::moe_batched_gemv_threshold(param.seq_len == 1 ? 32 : 1));
    network net(engine, topology, net_config);
    auto hidden_mem = engine.allocate_memory(layout{{seq_len_dim, hidden_size_dim}, data_types::f16, format::bfyx});
    auto topk_weight_mem = engine.allocate_memory(layout{{seq_len_dim, top_k_dim}, data_types::f16, format::bfyx});
    auto topk_id_mem = engine.allocate_memory(layout{{seq_len_dim, top_k_dim}, data_types::i32, format::bfyx});
    set_values(hidden_mem, hidden);
    set_values(topk_weight_mem, topk_weights);
    set_values(topk_id_mem, topk_ids);
    net.set_input_data("hidden_states", hidden_mem);
    net.set_input_data("topk_weights", topk_weight_mem);
    net.set_input_data("topk_ids", topk_id_mem);
    auto output = net.execute().at("moe").get_memory();

    std::vector<float> expected(param.seq_len * hidden_size, 0.0f);
    for (size_t token = 0; token < param.seq_len; ++token) {
        for (size_t slot = 0; slot < top_k; ++slot) {
            const size_t expert = static_cast<size_t>(topk_ids[token * top_k + slot]);
            const float route_weight = static_cast<float>(topk_weights[token * top_k + slot]);
            std::vector<float> activation(inter_size);
            for (size_t column = 0; column < inter_size; ++column) {
                float gate_value = 0.0f;
                float up_value = 0.0f;
                for (size_t row = 0; row < hidden_size; ++row) {
                    const float input = static_cast<float>(hidden[token * hidden_size + row]);
                    gate_value += input * gate_qdq[(expert * hidden_size + row) * inter_size + column];
                    up_value += input * up_qdq[(expert * hidden_size + row) * inter_size + column];
                }
                gate_value += static_cast<float>(bias_up[expert * 2 * inter_size + 2 * column]);
                up_value += static_cast<float>(bias_up[expert * 2 * inter_size + 2 * column + 1]);
                gate_value = std::clamp(gate_value, clamp_min, clamp_max);
                up_value = std::clamp(up_value, clamp_min, clamp_max) + 1.0f;
                activation[column] = (gate_value / (1.0f + std::exp(-swish_beta * gate_value))) * up_value;
            }
            for (size_t column = 0; column < hidden_size; ++column) {
                float value = 0.0f;
                for (size_t row = 0; row < inter_size; ++row) {
                    value += activation[row] * down_qdq[(expert * inter_size + row) * hidden_size + column];
                }
                value += static_cast<float>(bias_down[expert * hidden_size + column]);
                expected[token * hidden_size + column] += route_weight * value;
            }
        }
    }

    const auto moe_inst = net.get_primitive("moe");
    const auto kernels = moe_inst->get_impl()->get_kernels_dump_info(*moe_inst->get_impl_params()).get_entries();
    ASSERT_EQ(kernels.find("moe_3gemm_swiglu_mlp_gate_up") != std::string::npos, param.seq_len == 1) << kernels;
    ASSERT_EQ(kernels.find("moe_3gemm_swiglu_mlp_down") != std::string::npos, param.seq_len == 1) << kernels;
    ASSERT_EQ(kernels.find("moe_3gemm_swiglu_fuse_prefill_swiglu") != std::string::npos, param.seq_len > 1) << kernels;

    cldnn::mem_lock<ov::float16, mem_lock_type::read> out_lock(output, get_test_stream());
    float ref_max = 0.0f;
    for (const float value : expected) {
        ref_max = std::max(ref_max, std::abs(value));
    }
    const float tolerance = 0.03f * ref_max + 0.02f;
    for (size_t i = 0; i < expected.size(); ++i) {
        ASSERT_NEAR(static_cast<float>(out_lock[i]), expected[i], tolerance) << "i=" << i;
    }
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         moe_3gemm_gemm2_clamp,
                         ::testing::Values(MoeGemm2ClampParams{1, 0}, MoeGemm2ClampParams{1, 1}, MoeGemm2ClampParams{9, 0}, MoeGemm2ClampParams{9, 1}));
