// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Copyright (C) 2026 FUJITSU LIMITED
//

#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/lora.hpp>
#include <numeric>
#include <string>
#include <vector>

#include "primitive_inst_test_helper.h"
#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;

namespace {

// One nonzero per row of A makes each rank contribute exactly +/-1/16 in f16.
float test_value(size_t i, size_t salt) {
    return (i * 7 + salt * 3) % 13 < 7 ? 0.5f : -0.5f;
}

layout f16_layout(const ov::PartialShape& shape) {
    return layout{shape, data_types::f16, format::bfyx};
}

std::vector<input_info> lora_inputs() {
    return {input_info("main_input"), input_info("lora_input"), input_info("state_a"), input_info("state_alpha"), input_info("state_b")};
}

// Runs a lora primitive on one token of 16 inputs with one LoRA of rank `rank` per entry of `outs`, its output width
// (several LoRAs make it horizontally fused), and checks the result against a host reference.
void run_lora_test(size_t rank, const std::vector<size_t>& outs) {
    auto& engine = get_test_engine();
    const size_t k = 16;
    const size_t out_total = std::accumulate(outs.begin(), outs.end(), size_t{0});

    auto lora_input = engine.allocate_memory({ov::PartialShape{1, 1, static_cast<int64_t>(k)}, data_types::f16, format::bfyx});
    auto main_input = engine.allocate_memory({ov::PartialShape{1, 1, static_cast<int64_t>(out_total)}, data_types::f16, format::bfyx});
    std::vector<ov::float16> x(k), main_values(out_total);
    for (size_t i = 0; i < k; ++i) {
        x[i] = test_value(i, 1);
    }
    for (size_t n = 0; n < out_total; ++n) {
        main_values[n] = test_value(n, 2);
    }
    set_values(lora_input, x);
    set_values(main_input, main_values);
    std::vector<float> expected(main_values.begin(), main_values.end());

    topology topology(input_layout("main_input", main_input->get_layout()), input_layout("lora_input", lora_input->get_layout()));
    std::vector<input_info> inputs = {input_info("main_input"), input_info("lora_input")};
    size_t out_offset = 0;
    for (size_t i = 0; i < outs.size(); ++i) {
        // A is [rank, k], alpha [1, rank] and B [out, rank], their memory in the order the kernels read: A as [k][rank]
        // and B as [rank][out], as a stateful LoRA's states hold them once transposed.
        const size_t out = outs[i];
        std::vector<ov::float16> a(k * rank, 0.f), alpha(rank), b(rank * out);
        for (size_t r = 0; r < rank; ++r) {
            a[(r % k) * rank + r] = test_value(r, i);
            alpha[r] = test_value(r, i + 3);
            for (size_t n = 0; n < out; ++n) {
                b[r * out + n] = test_value(n * rank + r, i + 6);
            }
        }
        auto a_mem = engine.allocate_memory({ov::PartialShape{static_cast<int64_t>(rank), static_cast<int64_t>(k)}, data_types::f16, format::bfyx});
        auto alpha_mem = engine.allocate_memory({ov::PartialShape{1, static_cast<int64_t>(rank)}, data_types::f16, format::bfyx});
        auto b_mem = engine.allocate_memory({ov::PartialShape{static_cast<int64_t>(out), static_cast<int64_t>(rank)}, data_types::f16, format::bfyx});
        set_values(a_mem, a);
        set_values(alpha_mem, alpha);
        set_values(b_mem, b);
        const std::string suffix = std::to_string(i);
        topology.add(data("state_a_" + suffix, a_mem), data("state_alpha_" + suffix, alpha_mem), data("state_b_" + suffix, b_mem));
        inputs.insert(inputs.end(), {input_info("state_a_" + suffix), input_info("state_alpha_" + suffix), input_info("state_b_" + suffix)});

        for (size_t r = 0; r < rank; ++r) {
            float t = 0.0f;
            for (size_t kk = 0; kk < k; ++kk) {
                t += static_cast<float>(x[kk]) * static_cast<float>(a[kk * rank + r]);
            }
            t *= alpha[r];
            for (size_t n = 0; n < out; ++n) {
                expected[out_offset + n] += t * static_cast<float>(b[r * out + n]);
            }
        }
        out_offset += out;
    }
    topology.add(lora("lora", inputs, true));

    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("main_input", main_input);
    network.set_input_data("lora_input", lora_input);
    auto outputs = network.execute();

    auto output = outputs.at("lora").get_memory();
    cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output, get_test_stream());
    ASSERT_EQ(output_ptr.size(), out_total);
    for (size_t n = 0; n < out_total; ++n) {
        ASSERT_EQ(static_cast<float>(output_ptr[n]), expected[n]) << "at " << n;
    }
}

}  // namespace

// One LoRA of rank max_work_group_size - 1, the largest odd rank the reference kernels can run (as a work-group of rank
// work-items), far above 256, the rank the optimized kernels size their buffers by. Odd, so no multiple of a sub-group
// size, and the reference kernels run on every device. They keep one value per work-item in local memory, which has to
// hold every rank the device can launch.
TEST(lora_gpu, rank_beyond_256) {
    const size_t rank = static_cast<size_t>(get_test_engine().get_device_info().max_work_group_size) - 1;
    if (rank <= 256) {
        GTEST_SKIP() << "the device cannot launch a work-group of more than 256 work-items";
    }
    run_lora_test(rank, {64});
}

// Three horizontally fused LoRAs decoding one token, with a rank the reference kernels can run (at most
// max_work_group_size, their work-group size along dim 1) but whose total over the three exceeds max_work_group_size,
// which leaves no room for the work-group shape of the optimized kernels: e.g. three rank-512 LoRAs on NVIDIA, which
// runs the reference kernels only. The rank is max_work_group_size / 2 + 1, odd, so no multiple of a sub-group size,
// and the reference kernels run on every device. The internal buffers the optimized kernels use must not keep such a
// LoRA from running.
TEST(lora_gpu, horizontally_fused_decode_with_rank_beyond_work_group_size) {
    run_lora_test(static_cast<size_t>(get_test_engine().get_device_info().max_work_group_size) / 2 + 1, {64, 32, 32});
}

// A dynamic LoRA runs with an adapter and then, on the same network, with empty states, as after the adapter is
// removed. The empty run skips it: lora_inst::update_output_memory() hands the output buffer of the first run back to
// the memory pool and makes the main input the output.
TEST(lora_gpu, empty_adapters_after_non_empty_ones) {
    auto& engine = get_test_engine();
    const int64_t k = 16;
    const int64_t n = 32;
    const int64_t rank = 16;

    topology topology(input_layout("main_input", f16_layout({1, -1, n})),
                      input_layout("lora_input", f16_layout({1, -1, k})),
                      input_layout("state_a", f16_layout({-1, k})),
                      input_layout("state_alpha", f16_layout({1, -1})),
                      input_layout("state_b", f16_layout({n, -1})),
                      lora("lora", lora_inputs(), true),
                      reorder("output", input_info("lora"), format::bfyx, data_types::f32));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network network(engine, topology, config);

    auto main_input = engine.allocate_memory(f16_layout({1, 1, n}));
    auto lora_input = engine.allocate_memory(f16_layout({1, 1, k}));
    std::vector<ov::float16> main_values(static_cast<size_t>(n));
    for (size_t i = 0; i < main_values.size(); ++i) {
        main_values[i] = test_value(i, 2);
    }
    set_values(main_input, main_values);
    set_values(lora_input, std::vector<ov::float16>(static_cast<size_t>(k), 0.5f));
    network.set_input_data("main_input", main_input);
    network.set_input_data("lora_input", lora_input);

    // Each rank adds 16 * 0.5 * (1/16) to every output, exactly in f16.
    auto set_states = [&](int64_t r) {
        auto a = engine.allocate_memory(f16_layout({r, k}));
        auto alpha = engine.allocate_memory(f16_layout({1, r}));
        auto b = engine.allocate_memory(f16_layout({n, r}));
        if (r > 0) {
            set_values(a, std::vector<ov::float16>(static_cast<size_t>(r * k), 0.0625f));
            set_values(alpha, std::vector<ov::float16>(static_cast<size_t>(r), 1.f));
            set_values(b, std::vector<ov::float16>(static_cast<size_t>(n * r), 1.f));
        }
        network.set_input_data("state_a", a);
        network.set_input_data("state_alpha", alpha);
        network.set_input_data("state_b", b);
    };
    auto run_and_check = [&](float lora_term) {
        auto outputs = network.execute();
        cldnn::mem_lock<float, mem_lock_type::read> output_ptr(outputs.at("output").get_memory(), get_test_stream());
        ASSERT_EQ(output_ptr.size(), main_values.size());
        for (size_t i = 0; i < main_values.size(); ++i) {
            ASSERT_EQ(output_ptr[i], static_cast<float>(main_values[i]) + lora_term) << "at " << i;
        }
    };
    auto lora_inst = network.get_primitive("lora");

    set_states(rank);
    ASSERT_NO_FATAL_FAILURE(run_and_check(static_cast<float>(rank) * 0.5f));
    ASSERT_FALSE(lora_inst->can_be_optimized());
    ASSERT_FALSE(engine.is_the_same_buffer(lora_inst->dep_memory(0), lora_inst->output_memory(0)));
    const size_t pool_size = network.get_memory_pool().get_non_padded_pool_size();

    set_states(0);
    ASSERT_NO_FATAL_FAILURE(run_and_check(0.f));
    ASSERT_TRUE(lora_inst->can_be_optimized());
    ASSERT_TRUE(engine.is_the_same_buffer(lora_inst->dep_memory(0), lora_inst->output_memory(0)));
    ASSERT_EQ(network.get_memory_pool().get_non_padded_pool_size(), pool_size - 1);
}

// lora_inst::update_output_memory() reads the program node of the instance to hand the output of an empty LoRA back to
// the memory pool. Every instance is built from one, but one without it must raise an error there instead of
// dereferencing a null pointer.
TEST(lora_gpu, empty_adapters_without_program_node) {
    auto& engine = get_test_engine();
    const int64_t k = 16;
    const int64_t n = 32;

    topology topology(input_layout("main_input", f16_layout({1, 1, n})),
                      input_layout("lora_input", f16_layout({1, 1, k})),
                      data("state_a", engine.allocate_memory(f16_layout({0, k}))),
                      data("state_alpha", engine.allocate_memory(f16_layout({1, 0}))),
                      data("state_b", engine.allocate_memory(f16_layout({n, 0}))),
                      lora("lora", lora_inputs(), true),
                      reorder("output", input_info("lora"), format::bfyx, data_types::f32));

    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("main_input", engine.allocate_memory(f16_layout({1, 1, n})));
    network.set_input_data("lora_input", engine.allocate_memory(f16_layout({1, 1, k})));

    // A static LoRA gets its output buffer with the network, so the empty one has a buffer to release.
    auto lora_inst = network.get_primitive("lora");
    ASSERT_FALSE(engine.is_the_same_buffer(lora_inst->dep_memory(0), lora_inst->output_memory(0)));

    const auto* node = &lora_inst->get_node();
    PrimitiveInstTestHelper::set_node(lora_inst, nullptr);
    EXPECT_THROW(lora_inst->update_output_memory(), ov::AssertFailure);
    PrimitiveInstTestHelper::set_node(lora_inst, node);
}

// The sequence lengths alternate, so the dispatch data of an earlier length is restored from the cache.
TEST(lora_gpu, alternating_sequence_lengths_restore_cached_dispatch) {
    auto& engine = get_test_engine();
    constexpr size_t k = 16, rank = 8, out = 64;

    std::vector<ov::float16> a(k * rank), alpha(rank), b(rank * out);
    for (size_t i = 0; i < a.size(); ++i) {
        a[i] = i % 17 == 0 ? 0.5f : 0.f;
    }
    for (size_t r = 0; r < rank; ++r) {
        alpha[r] = test_value(r, 3);
    }
    for (size_t i = 0; i < b.size(); ++i) {
        b[i] = test_value(i, 6);
    }
    auto a_mem = engine.allocate_memory({ov::PartialShape{rank, k}, data_types::f16, format::bfyx});
    auto alpha_mem = engine.allocate_memory({ov::PartialShape{1, rank}, data_types::f16, format::bfyx});
    auto b_mem = engine.allocate_memory({ov::PartialShape{out, rank}, data_types::f16, format::bfyx});
    set_values(a_mem, a);
    set_values(alpha_mem, alpha);
    set_values(b_mem, b);

    topology topology(input_layout("main_input", layout{ov::PartialShape{1, -1, out}, data_types::f16, format::bfyx}),
                      input_layout("lora_input", layout{ov::PartialShape{1, -1, k}, data_types::f16, format::bfyx}));
    topology.add(data("state_a", a_mem), data("state_alpha", alpha_mem), data("state_b", b_mem));
    topology.add(lora("lora",
                      {input_info("main_input"), input_info("lora_input"), input_info("state_a"), input_info("state_alpha"), input_info("state_b")},
                      true));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network network(engine, topology, config);

    size_t step = 0;
    for (const size_t tokens : {1, 5, 1, 1, 5, 1}) {
        ++step;
        std::vector<ov::float16> x(tokens * k), main_values(tokens * out);
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] = test_value(i, step);
        }
        for (size_t i = 0; i < main_values.size(); ++i) {
            main_values[i] = test_value(i, step + 2);
        }
        auto lora_input = engine.allocate_memory({ov::PartialShape{1, static_cast<int64_t>(tokens), k}, data_types::f16, format::bfyx});
        auto main_input = engine.allocate_memory({ov::PartialShape{1, static_cast<int64_t>(tokens), out}, data_types::f16, format::bfyx});
        set_values(lora_input, x);
        set_values(main_input, main_values);
        network.set_input_data("main_input", main_input);
        network.set_input_data("lora_input", lora_input);
        const auto outputs = network.execute();

        cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(outputs.at("lora").get_memory(), get_test_stream());
        ASSERT_EQ(output_ptr.size(), tokens * out) << "step " << step;
        for (size_t t = 0; t < tokens; ++t) {
            std::vector<float> expected(main_values.begin() + t * out, main_values.begin() + (t + 1) * out);
            for (size_t r = 0; r < rank; ++r) {
                float projected = 0.f;
                for (size_t kk = 0; kk < k; ++kk) {
                    projected += static_cast<float>(x[t * k + kk]) * static_cast<float>(a[kk * rank + r]);
                }
                for (size_t n = 0; n < out; ++n) {
                    expected[n] += projected * static_cast<float>(alpha[r]) * static_cast<float>(b[r * out + n]);
                }
            }
            for (size_t n = 0; n < out; ++n) {
                ASSERT_NEAR(static_cast<float>(output_ptr[t * out + n]), expected[n], 1e-3f) << "step " << step << " token " << t << " at " << n;
            }
        }
    }
}
