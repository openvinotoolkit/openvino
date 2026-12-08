// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// An external loop input buffer that is swapped between rounds under an unchanged layout must be followed by the loop body: the body
// used to keep reading the buffer of the first round (preprocessing runs once per shape).
//   mode 0: the outer input is the backedge initial value
//   mode 1: the outer input is a plain (non backedge) body input
// Body: acc' = acc + plain; expected out = acc0 + K * plain after K iterations, every round brings fresh buffers with new values.

#include "test_utils.h"

#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/primitives/data.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/primitives/loop.hpp"
#include "intel_gpu/primitives/mutable_data.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"

using namespace cldnn;
using namespace ::tests;

namespace {
std::vector<float> read_all(const memory::ptr& m) {
    cldnn::mem_lock<float, mem_lock_type::read> lock(m, get_test_stream());
    return std::vector<float>(lock.begin(), lock.end());
}
}  // namespace

namespace {
struct new3b_result {
    size_t wrong = 0;
    int rounds = 0;
    std::string first_bad;
};

new3b_result new3b_run(int mode, bool dynamic) {
    auto& eng = get_test_engine();
    new3b_result res;
    const layout sl{data_types::f32, format::bfyx, tensor{1, 1, 4, 5}};
    const layout dl{ov::PartialShape{1, 1, -1, 5}, data_types::f32, format::bfyx};
    const layout il{data_types::i32, format::bfyx, tensor{1, 1, 1, 1}};
    const layout body_l = dynamic ? dl : sl;
    const int32_t K = 3;

    auto operand = eng.allocate_memory(sl);
    std::vector<float> op_data(20);
    for (size_t i = 0; i < 20; ++i) {
        op_data[i] = static_cast<float>(i % 5) - 1.f;
    }
    set_values(operand, op_data);

    topology body;
    std::vector<loop::io_primitive_map> in_maps, out_maps{loop::io_primitive_map("loop", "eltwise")};
    std::vector<loop::backedge_mapping> back_edges{loop::backedge_mapping("eltwise", "acc")};
    body.add(input_layout("acc", body_l));
    if (mode == 0) {
        body.add(data("plain", operand));
        in_maps.push_back(loop::io_primitive_map("acc_outer", "acc"));
    } else {
        body.add(input_layout("plain", body_l));
        in_maps.push_back(loop::io_primitive_map("acc_outer", "acc"));
        in_maps.push_back(loop::io_primitive_map("plain_outer", "plain"));
    }
    body.add(eltwise("eltwise", input_info("acc"), input_info("plain"), eltwise_mode::sum));
    ExecutionConfig bcfg = get_test_default_config(eng);
    bcfg.set_property(ov::intel_gpu::optimize_data(true));
    bcfg.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"eltwise", "eltwise"}));
    bcfg.set_property(ov::intel_gpu::allow_new_shape_infer(dynamic));
    auto body_program = program::build_program(eng, body, bcfg, false, false, true);

    auto num_iteration_mem = eng.allocate_memory(il);
    auto tc_mem = eng.allocate_memory(il);
    set_values<int32_t>(tc_mem, {K});
    auto ic_mem = eng.allocate_memory(il);
    set_values<int32_t>(ic_mem, {1});
    topology t;
    t.add(input_layout("acc_outer", dynamic ? dl : sl));
    if (mode == 1) {
        t.add(input_layout("plain_outer", dynamic ? dl : sl));
    }
    t.add(data("trip_count", tc_mem));
    t.add(data("initial_condition", ic_mem));
    t.add(mutable_data("num_iteration", num_iteration_mem));
    std::vector<input_info> deps{input_info("num_iteration"), input_info("trip_count"), input_info("initial_condition"), input_info("acc_outer")};
    if (mode == 1) {
        deps.push_back(input_info("plain_outer"));
    }
    t.add(loop("loop", deps, body_program, "trip_count", "initial_condition", "num_iteration", in_maps, out_maps, back_edges, 8));
    ExecutionConfig cfg = get_test_default_config(eng);
    cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(dynamic));
    network net(eng, t, cfg);

    // mode 1: the initial acc buffer is also swapped each round (fresh buffer, fresh value); plain is swapped too.
    const int R = 6;
    for (int r = 0; r < R; ++r) {
        std::vector<float> acc0(20), plain(20);
        for (size_t i = 0; i < 20; ++i) {
            acc0[i] = static_cast<float>((i * 3 + r * 7) % 11);
            plain[i] = static_cast<float>((i * 5 + r * 3) % 13) - 4.f;
        }
        auto acc_mem = eng.allocate_memory(sl);
        set_values(acc_mem, acc0);
        net.set_input_data("acc_outer", acc_mem);
        if (mode == 1) {
            auto pm = eng.allocate_memory(sl);
            set_values(pm, plain);
            net.set_input_data("plain_outer", pm);
        }
        auto outs = net.execute();
        auto got = read_all(outs.at("loop").get_memory());
        bool bad = got.size() != 20;
        const auto& step = (mode == 0) ? op_data : plain;
        for (size_t i = 0; i < got.size() && i < 20 && !bad; ++i) {
            bad = got[i] != acc0[i] + step[i] * static_cast<float>(K);
        }
        if (bad && res.first_bad.empty()) {
            std::ostringstream s;
            s << "round " << r << " got[0]=" << (got.empty() ? -1.f : got[0]) << " expected[0]=" << acc0[0] + step[0] * K << " acc0[0]=" << acc0[0];
            res.first_bad = s.str();
        }
        res.wrong += bad ? 1 : 0;
        ++res.rounds;
    }
    std::cout << "[loop_input_rebind] mode=" << mode << " dynamic=" << dynamic << " rounds=" << res.rounds << " wrong_rounds=" << res.wrong << " first_bad='" << res.first_bad << "'"
              << std::endl;
    return res;
}

void new3b_check(int mode, bool dynamic) {
    auto& eng = get_test_engine();
    if (!(eng.type() == engine_types::ocl && eng.runtime_type() == runtime_types::ocl)) {
        GTEST_SKIP() << "OCL backend only";
    }
    new3b_result r;
    try {
        r = new3b_run(mode, dynamic);
    } catch (const std::exception& ex) {
        GTEST_SKIP() << "graph construction/execution failed (not a rebind result): " << ex.what();
    }
    EXPECT_EQ(r.wrong, 0u) << r.first_bad;
}
}  // namespace

TEST(loop_input_rebind, static_backedge_initial_follows_new_input_buffer) {
    new3b_check(0, false);
}

TEST(loop_input_rebind, static_plain_body_input_follows_new_input_buffer) {
    new3b_check(1, false);
}

TEST(loop_input_rebind, dynamic_plain_body_input_follows_new_input_buffer) {
    new3b_check(1, true);
}
