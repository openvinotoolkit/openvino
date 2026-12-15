// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Copyright (C) 2026 FUJITSU LIMITED
//

#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/lora.hpp>

#include <cmath>
#include <numeric>
#include <string>
#include <vector>

#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;

namespace {

// Multiples of 1/8 in [-0.5, 0.5], so that the products and sums the test compares stay exact in f32.
float test_value(size_t i, size_t salt) {
    return static_cast<float>(static_cast<int>((i * 7 + salt * 3) % 9) - 4) / 8.0f;
}

// Runs a lora primitive on one token of 16 inputs with one LoRA of rank `rank` per entry of `outs`, its output width
// (several LoRAs make it horizontally fused), and checks the result against a host reference.
void run_lora_test(size_t rank, const std::vector<size_t>& outs) {
    auto& engine = get_test_engine();
    const size_t k = 16;
    const size_t out_total = std::accumulate(outs.begin(), outs.end(), size_t{0});

    auto lora_input = engine.allocate_memory({ov::PartialShape{1, 1, static_cast<int64_t>(k)}, data_types::f32,
                                              format::bfyx});
    auto main_input = engine.allocate_memory({ov::PartialShape{1, 1, static_cast<int64_t>(out_total)}, data_types::f32,
                                              format::bfyx});
    std::vector<float> x(k), expected(out_total);
    for (size_t i = 0; i < k; ++i) {
        x[i] = test_value(i, 1);
    }
    for (size_t n = 0; n < out_total; ++n) {
        expected[n] = test_value(n, 2);
    }
    set_values(lora_input, x);
    set_values(main_input, expected);

    topology topology(input_layout("main_input", main_input->get_layout()),
                      input_layout("lora_input", lora_input->get_layout()));
    std::vector<input_info> inputs = {input_info("main_input"), input_info("lora_input")};
    size_t out_offset = 0;
    for (size_t i = 0; i < outs.size(); ++i) {
        // A is [rank, k], alpha [1, rank] and B [out, rank], their memory in the order the kernels read: A as [k][rank]
        // and B as [rank][out], as a stateful LoRA's states hold them once transposed.
        const size_t out = outs[i];
        std::vector<float> a(k * rank), alpha(rank), b(rank * out);
        for (size_t r = 0; r < rank; ++r) {
            for (size_t kk = 0; kk < k; ++kk) {
                a[kk * rank + r] = test_value(r * k + kk, i);
            }
            alpha[r] = test_value(r, i + 3);
            for (size_t n = 0; n < out; ++n) {
                b[r * out + n] = test_value(n * rank + r, i + 6);
            }
        }
        auto a_mem = engine.allocate_memory({ov::PartialShape{static_cast<int64_t>(rank), static_cast<int64_t>(k)},
                                             data_types::f32, format::bfyx});
        auto alpha_mem = engine.allocate_memory({ov::PartialShape{1, static_cast<int64_t>(rank)}, data_types::f32,
                                                 format::bfyx});
        auto b_mem = engine.allocate_memory({ov::PartialShape{static_cast<int64_t>(out), static_cast<int64_t>(rank)},
                                             data_types::f32, format::bfyx});
        set_values(a_mem, a);
        set_values(alpha_mem, alpha);
        set_values(b_mem, b);
        const std::string suffix = std::to_string(i);
        topology.add(data("state_a_" + suffix, a_mem), data("state_alpha_" + suffix, alpha_mem),
                     data("state_b_" + suffix, b_mem));
        inputs.insert(inputs.end(), {input_info("state_a_" + suffix), input_info("state_alpha_" + suffix),
                                     input_info("state_b_" + suffix)});

        for (size_t r = 0; r < rank; ++r) {
            float t = 0.0f;
            for (size_t kk = 0; kk < k; ++kk) {
                t += x[kk] * a[kk * rank + r];
            }
            t *= alpha[r];
            for (size_t n = 0; n < out; ++n) {
                expected[out_offset + n] += t * b[r * out + n];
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
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());
    ASSERT_EQ(output_ptr.size(), out_total);
    for (size_t n = 0; n < out_total; ++n) {
        ASSERT_NEAR(output_ptr[n], expected[n], 1e-3f * (1.0f + std::fabs(expected[n]))) << "at " << n;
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
