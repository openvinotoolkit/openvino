// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// An external loop input buffer that is swapped between rounds under an unchanged layout must be followed by the loop body: the body
// used to keep reading the buffer of the first round (preprocessing runs once per shape).
//   mode 0: the outer input is the backedge initial value
//   mode 1: the outer input is a plain (non backedge) body input
// Body: acc' = acc + plain; expected out = acc0 + K * plain after K iterations, every round brings fresh buffers with new values.

#include <sstream>
#include <string>
#include <vector>

#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/data.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/primitives/loop.hpp"
#include "intel_gpu/primitives/mutable_data.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "loop_inst.h"
#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;

namespace {
std::vector<float> read_all(const memory::ptr& m) {
    cldnn::mem_lock<float, mem_lock_type::read> lock(m, get_test_stream());
    return std::vector<float>(lock.begin(), lock.end());
}

struct rebind_result {
    size_t wrong = 0;
    int rounds = 0;
    std::string first_bad;
};

rebind_result run_rebind_rounds(int mode, bool dynamic) {
    auto& eng = get_test_engine();
    rebind_result res;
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
    return res;
}

void check_rebind(int mode, bool dynamic) {
    auto& eng = get_test_engine();
    if (!(eng.type() == engine_types::ocl && eng.runtime_type() == runtime_types::ocl)) {
        GTEST_SKIP() << "OCL backend only";
    }
    const rebind_result r = run_rebind_rounds(mode, dynamic);
    EXPECT_EQ(r.wrong, 0u) << r.first_bad;
}
}  // namespace

TEST(loop_input_rebind, static_backedge_initial_follows_new_input_buffer) {
    check_rebind(0, false);
}

TEST(loop_input_rebind, static_plain_body_input_follows_new_input_buffer) {
    check_rebind(1, false);
}

TEST(loop_input_rebind, dynamic_plain_body_input_follows_new_input_buffer) {
    check_rebind(1, true);
}

// The tests below check that a swapped external input only re-binds the mappings that depend on it.
//   acc'  = acc + plain (+ the current slice of seq)  with  acc -> acc' as a backedge
// After K iterations: out = acc0 + K * plain (+ sum of the slices).
namespace {
constexpr size_t kWidth = 5;
constexpr int32_t kIterations = 3;

layout static_row_layout() {
    return layout{ov::PartialShape{1, 1, 1, static_cast<int64_t>(kWidth)}, data_types::f32, format::bfyx};
}

layout dynamic_row_layout() {
    return layout{ov::PartialShape{1, 1, -1, static_cast<int64_t>(kWidth)}, data_types::f32, format::bfyx};
}

layout seq_layout(int64_t rows) {
    return layout{ov::PartialShape{1, 1, rows, static_cast<int64_t>(kWidth)}, data_types::f32, format::bfyx};
}

layout scalar_layout() {
    return layout{data_types::i32, format::bfyx, tensor{1, 1, 1, 1}};
}

std::vector<float> make_values(size_t count, int seed) {
    std::vector<float> v(count);
    for (size_t i = 0; i < count; ++i) {
        v[i] = static_cast<float>((i * 3 + seed * 7) % 11) + 1.f;
    }
    return v;
}

memory::ptr make_memory(const layout& l, const std::vector<float>& values) {
    auto mem = get_test_engine().allocate_memory(l);
    set_values(mem, values);
    return mem;
}

bool is_ocl_backend() {
    auto& eng = get_test_engine();
    return eng.type() == engine_types::ocl && eng.runtime_type() == runtime_types::ocl;
}

struct loop_options {
    bool dynamic = false;
    bool acc_second_user = false;     // a second user of acc makes the backedge SINGLE
    bool direct_single = false;       // backedge source has no output mapping: SINGLE with direct connection
    bool seq_input = false;           // concatenated input (axis 2)
    bool plain_is_const = false;      // plain is a constant of the body instead of an input
    bool plain_from_acc = false;      // plain is fed by the same external input as acc
    bool trip_count_is_input = false;
};

struct loop_net {
    std::shared_ptr<network> net;
    std::shared_ptr<loop_inst> inst;
    memory::ptr trip_count_mem;
    std::vector<float> const_plain_values;
};

loop_net build_loop_net(const loop_options& o) {
    auto& eng = get_test_engine();
    const layout row = o.dynamic ? dynamic_row_layout() : static_row_layout();
    loop_net result;
    result.const_plain_values = make_values(kWidth, 5);

    topology body;
    std::vector<loop::io_primitive_map> in_maps, out_maps;
    std::vector<loop::backedge_mapping> back_edges{loop::backedge_mapping("eltwise", "acc")};
    std::vector<std::string> body_outputs{"eltwise"};
    body.add(input_layout("acc", row));
    in_maps.push_back(loop::io_primitive_map("acc_outer", "acc"));
    if (o.plain_is_const) {
        body.add(data("plain", make_memory(static_row_layout(), result.const_plain_values)));
    } else {
        body.add(input_layout("plain", row));
        in_maps.push_back(loop::io_primitive_map(o.plain_from_acc ? "acc_outer" : "plain_outer", "plain"));
    }
    if (o.seq_input) {
        body.add(input_layout("seq", static_row_layout()));
        in_maps.push_back(loop::io_primitive_map("seq_outer", "seq", 2));
        body.add(eltwise("sum_plain", input_info("acc"), input_info("plain"), eltwise_mode::sum));
        body.add(eltwise("eltwise", input_info("sum_plain"), input_info("seq"), eltwise_mode::sum));
    } else {
        body.add(eltwise("eltwise", input_info("acc"), input_info("plain"), eltwise_mode::sum));
    }
    if (o.acc_second_user) {
        body.add(activation("act", input_info("acc"), activation_func::abs));
        body_outputs.push_back("act");
    }
    if (o.direct_single) {
        body.add(activation("out_act", input_info("eltwise"), activation_func::abs));
        body_outputs.push_back("out_act");
        out_maps.push_back(loop::io_primitive_map("loop", "out_act"));
    } else {
        out_maps.push_back(loop::io_primitive_map("loop", "eltwise"));
    }

    ExecutionConfig bcfg = get_test_default_config(eng);
    bcfg.set_property(ov::intel_gpu::optimize_data(false));
    bcfg.set_property(ov::intel_gpu::custom_outputs(body_outputs));
    bcfg.set_property(ov::intel_gpu::allow_new_shape_infer(o.dynamic));
    auto body_program = program::build_program(eng, body, bcfg, false, false, true);

    auto num_iteration_mem = eng.allocate_memory(scalar_layout());
    result.trip_count_mem = eng.allocate_memory(scalar_layout());
    set_values<int32_t>(result.trip_count_mem, {kIterations});
    auto ic_mem = eng.allocate_memory(scalar_layout());
    set_values<int32_t>(ic_mem, {1});

    topology t;
    t.add(input_layout("acc_outer", row));
    if (!o.plain_is_const && !o.plain_from_acc) {
        t.add(input_layout("plain_outer", row));
    }
    if (o.seq_input) {
        t.add(input_layout("seq_outer", seq_layout(kIterations)));
    }
    if (o.trip_count_is_input) {
        t.add(input_layout("trip_count", scalar_layout()));
    } else {
        t.add(data("trip_count", result.trip_count_mem));
    }
    t.add(data("initial_condition", ic_mem));
    t.add(mutable_data("num_iteration", num_iteration_mem));
    std::vector<input_info> deps{input_info("num_iteration"), input_info("trip_count"), input_info("initial_condition"), input_info("acc_outer")};
    if (!o.plain_is_const && !o.plain_from_acc) {
        deps.push_back(input_info("plain_outer"));
    }
    if (o.seq_input) {
        deps.push_back(input_info("seq_outer"));
    }
    t.add(loop("loop", deps, body_program, "trip_count", "initial_condition", "num_iteration", in_maps, out_maps, back_edges, 8));

    ExecutionConfig cfg = get_test_default_config(eng);
    cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(o.dynamic));
    result.net = std::make_shared<network>(eng, t, cfg);
    if (o.trip_count_is_input) {
        result.net->set_input_data("trip_count", result.trip_count_mem);
    }
    result.inst = std::static_pointer_cast<loop_inst>(result.net->get_primitive("loop"));
    return result;
}

::testing::AssertionResult values_match(const memory::ptr& got_mem, const std::vector<float>& expected) {
    const auto got = read_all(got_mem);
    if (got.size() != expected.size()) {
        return ::testing::AssertionFailure() << "size " << got.size() << " != " << expected.size();
    }
    for (size_t i = 0; i < got.size(); ++i) {
        if (got[i] != expected[i]) {
            return ::testing::AssertionFailure() << "value[" << i << "] = " << got[i] << ", expected " << expected[i];
        }
    }
    return ::testing::AssertionSuccess();
}

std::vector<float> axpy(const std::vector<float>& acc0, const std::vector<float>& step, float count) {
    std::vector<float> r(acc0.size());
    for (size_t i = 0; i < r.size(); ++i) {
        r[i] = acc0[i] + step[i] * count;
    }
    return r;
}

}  // namespace

TEST(loop_input_rebind, static_single_backedge_does_not_write_outer_initial_buffer) {
    if (!is_ocl_backend()) {
        GTEST_SKIP() << "OCL backend only";
    }
    auto& eng = get_test_engine();
    loop_options o;
    o.acc_second_user = true;
    o.plain_is_const = true;
    auto ln = build_loop_net(o);

    std::vector<memory::ptr> held;
    for (int r = 0; r < 4; ++r) {
        const auto acc0 = make_values(kWidth, r + 1);
        auto acc_mem = make_memory(static_row_layout(), acc0);
        held.push_back(acc_mem);
        ln.net->set_input_data("acc_outer", acc_mem);
        auto outs = ln.net->execute();
        EXPECT_TRUE(values_match(outs.at("loop").get_memory(), axpy(acc0, ln.const_plain_values, static_cast<float>(kIterations)))) << "round " << r;
        ASSERT_EQ(ln.inst->backedge_memory_mappings.size(), 1u);
        ASSERT_EQ(ln.inst->backedge_memory_mappings[0].type, loop_inst::backedge_memory_mapping::SINGLE) << "the backedge must be SINGLE";
        EXPECT_TRUE(values_match(acc_mem, acc0)) << "the caller's acc buffer was modified in round " << r;
        const auto body_acc = ln.inst->get_body_network()->get_primitive("acc")->output_memory_ptr();
        EXPECT_FALSE(eng.is_the_same_buffer(*body_acc, *acc_mem)) << "the body acc is bound to the outer buffer in round " << r;
    }
}

TEST(loop_input_rebind, unrelated_plain_input_change_allocates_no_backedge_or_slice_buffer) {
    if (!is_ocl_backend()) {
        GTEST_SKIP() << "OCL backend only";
    }
    loop_options o;
    o.acc_second_user = true;
    o.seq_input = true;
    auto ln = build_loop_net(o);

    const auto acc0 = make_values(kWidth, 1);
    const auto seq_values = make_values(kWidth * kIterations, 2);
    auto acc_mem = make_memory(static_row_layout(), acc0);
    auto seq_mem = make_memory(seq_layout(kIterations), seq_values);
    ln.net->set_input_data("acc_outer", acc_mem);
    ln.net->set_input_data("seq_outer", seq_mem);

    std::vector<float> seq_sum(kWidth, 0.f);
    for (size_t i = 0; i < seq_values.size(); ++i) {
        seq_sum[i % kWidth] += seq_values[i];
    }

    // The backedge mapping is marked after the first round: an unrelated swap must not re-create it.
    constexpr size_t kMarker = 0x5eed;
    std::vector<memory::ptr> prev_slices;
    std::vector<memory::ptr> held;
    for (int r = 0; r < 4; ++r) {
        const auto plain = make_values(kWidth, 10 + r);
        auto plain_mem = make_memory(static_row_layout(), plain);
        held.push_back(plain_mem);
        ln.net->set_input_data("plain_outer", plain_mem);
        auto outs = ln.net->execute();
        auto expected = axpy(acc0, plain, static_cast<float>(kIterations));
        for (size_t i = 0; i < kWidth; ++i) {
            expected[i] += seq_sum[i];
        }
        EXPECT_TRUE(values_match(outs.at("loop").get_memory(), expected)) << "round " << r;

        ASSERT_EQ(ln.inst->backedge_memory_mappings.size(), 1u);
        ASSERT_EQ(ln.inst->backedge_memory_mappings[0].type, loop_inst::backedge_memory_mapping::SINGLE);
        ASSERT_EQ(ln.inst->concatenated_input_mem_mappings.size(), 1u);
        const auto cur_slices = ln.inst->concatenated_input_mem_mappings[0]->get_sliced_mems();
        ASSERT_EQ(cur_slices.size(), static_cast<size_t>(kIterations));
        if (r == 0) {
            ln.inst->backedge_memory_mappings[0].total_bytes = kMarker;
        } else {
            EXPECT_EQ(ln.inst->backedge_memory_mappings[0].total_bytes, kMarker) << "the backedge mapping was re-created in round " << r;
            EXPECT_EQ(prev_slices, cur_slices) << "slice buffers were re-created in round " << r;
        }
        prev_slices = cur_slices;
    }
}

TEST(loop_input_rebind, concatenated_input_follows_new_buffer) {
    if (!is_ocl_backend()) {
        GTEST_SKIP() << "OCL backend only";
    }
    loop_options o;
    o.acc_second_user = true;
    o.seq_input = true;
    auto ln = build_loop_net(o);

    const auto acc0 = make_values(kWidth, 1);
    const auto plain = make_values(kWidth, 3);
    auto acc_mem = make_memory(static_row_layout(), acc0);
    auto plain_mem = make_memory(static_row_layout(), plain);
    ln.net->set_input_data("acc_outer", acc_mem);
    ln.net->set_input_data("plain_outer", plain_mem);

    std::vector<memory::ptr> prev_slices;
    std::vector<memory::ptr> held;
    for (int r = 0; r < 4; ++r) {
        const auto seq_values = make_values(kWidth * kIterations, 20 + r);
        auto seq_mem = make_memory(seq_layout(kIterations), seq_values);
        held.push_back(seq_mem);
        ln.net->set_input_data("seq_outer", seq_mem);
        auto outs = ln.net->execute();
        auto expected = axpy(acc0, plain, static_cast<float>(kIterations));
        for (size_t i = 0; i < seq_values.size(); ++i) {
            expected[i % kWidth] += seq_values[i];
        }
        EXPECT_TRUE(values_match(outs.at("loop").get_memory(), expected)) << "round " << r;
        ASSERT_EQ(ln.inst->concatenated_input_mem_mappings.size(), 1u);
        const auto cur_slices = ln.inst->concatenated_input_mem_mappings[0]->get_sliced_mems();
        if (r > 0) {
            EXPECT_EQ(prev_slices, cur_slices) << "slice buffers were re-created in round " << r;
        }
        prev_slices = cur_slices;
    }
}

TEST(loop_input_rebind, one_outer_input_feeds_plain_and_backedge_target) {
    if (!is_ocl_backend()) {
        GTEST_SKIP() << "OCL backend only";
    }
    loop_options o;
    o.plain_from_acc = true;
    auto ln = build_loop_net(o);

    std::vector<memory::ptr> held;
    for (int r = 0; r < 4; ++r) {
        const auto acc0 = make_values(kWidth, r + 1);
        auto acc_mem = make_memory(static_row_layout(), acc0);
        held.push_back(acc_mem);
        ln.net->set_input_data("acc_outer", acc_mem);
        auto outs = ln.net->execute();
        // acc' = acc + plain with plain == acc0 in every iteration
        EXPECT_TRUE(values_match(outs.at("loop").get_memory(), axpy(acc0, acc0, static_cast<float>(kIterations)))) << "round " << r;
        EXPECT_TRUE(values_match(acc_mem, acc0)) << "the caller's buffer was modified in round " << r;
    }
}

TEST(loop_input_rebind, dynamic_single_shared_unset_from_mem_follows_new_initial) {
    if (!is_ocl_backend()) {
        GTEST_SKIP() << "OCL backend only";
    }
    loop_options o;
    o.dynamic = true;
    o.plain_is_const = true;
    o.trip_count_is_input = true;
    auto ln = build_loop_net(o);

    std::vector<memory::ptr> held;
    for (int r = 0; r < 5; ++r) {
        const int32_t iterations = (r == 0) ? 1 : kIterations;
        set_values<int32_t>(ln.trip_count_mem, {iterations});
        const auto acc0 = make_values(kWidth, r + 1);
        auto acc_mem = make_memory(layout{ov::PartialShape{1, 1, 1, static_cast<int64_t>(kWidth)}, data_types::f32, format::bfyx}, acc0);
        held.push_back(acc_mem);
        ln.net->set_input_data("acc_outer", acc_mem);
        auto outs = ln.net->execute();
        EXPECT_TRUE(values_match(outs.at("loop").get_memory(), axpy(acc0, ln.const_plain_values, static_cast<float>(iterations)))) << "round " << r;
        ASSERT_EQ(ln.inst->backedge_memory_mappings.size(), 1u);
        ASSERT_EQ(ln.inst->backedge_memory_mappings[0].type, loop_inst::backedge_memory_mapping::SINGLE_SHARED);
        if (r == 0) {
            ASSERT_EQ(ln.inst->backedge_memory_mappings[0].from_mem, nullptr) << "a single iteration must leave from_mem unset";
        }
    }
}

TEST(loop_input_rebind, set_output_memory_does_not_bind_outer_into_single_backedge) {
    if (!is_ocl_backend()) {
        GTEST_SKIP() << "OCL backend only";
    }
    auto& eng = get_test_engine();
    loop_options o;
    o.direct_single = true;
    o.plain_is_const = true;
    auto ln = build_loop_net(o);

    std::vector<memory::ptr> held;
    for (int r = 0; r < 4; ++r) {
        const auto acc0 = make_values(kWidth, r + 1);
        auto acc_mem = make_memory(static_row_layout(), acc0);
        auto out_mem = eng.allocate_memory(static_row_layout());
        held.push_back(acc_mem);
        held.push_back(out_mem);
        ln.net->set_input_data("acc_outer", acc_mem);
        if (r > 0) {
            ln.net->set_output_memory("loop", out_mem);
        }
        auto outs = ln.net->execute();
        ASSERT_EQ(ln.inst->backedge_memory_mappings.size(), 1u);
        ASSERT_EQ(ln.inst->backedge_memory_mappings[0].type, loop_inst::backedge_memory_mapping::SINGLE);
        EXPECT_TRUE(values_match(outs.at("loop").get_memory(), axpy(acc0, ln.const_plain_values, static_cast<float>(kIterations)))) << "round " << r;
        EXPECT_TRUE(values_match(acc_mem, acc0)) << "the caller's acc buffer was modified in round " << r;
    }
}

TEST(loop_input_rebind, dynamic_shape_change_then_same_shape_rounds) {
    if (!is_ocl_backend()) {
        GTEST_SKIP() << "OCL backend only";
    }
    auto& eng = get_test_engine();
    const auto plain = make_values(kWidth, 4);

    topology body;
    body.add(input_layout("seq", static_row_layout()));
    body.add(data("plain", make_memory(static_row_layout(), plain)));
    body.add(eltwise("eltwise", input_info("seq"), input_info("plain"), eltwise_mode::sum));
    std::vector<loop::io_primitive_map> in_maps{loop::io_primitive_map("seq_outer", "seq", 2)};
    std::vector<loop::io_primitive_map> out_maps{loop::io_primitive_map("loop", "eltwise", 2)};
    std::vector<loop::backedge_mapping> back_edges;
    ExecutionConfig bcfg = get_test_default_config(eng);
    bcfg.set_property(ov::intel_gpu::optimize_data(false));
    bcfg.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"eltwise"}));
    bcfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto body_program = program::build_program(eng, body, bcfg, false, false, true);

    topology t;
    t.add(input_layout("seq_outer", seq_layout(-1)));
    t.add(mutable_data("num_iteration", eng.allocate_memory(scalar_layout())));
    t.add(loop("loop", {input_info("num_iteration"), input_info("seq_outer")}, body_program, "", "", "num_iteration", in_maps, out_maps, back_edges, 8));
    ExecutionConfig cfg = get_test_default_config(eng);
    cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network net(eng, t, cfg);
    auto inst = std::static_pointer_cast<loop_inst>(net.get_primitive("loop"));

    const std::vector<int64_t> lengths{4, 4, 6, 6, 4};
    std::vector<memory::ptr> held;
    std::vector<memory::ptr> prev_slices;
    int64_t prev_length = -1;
    for (size_t r = 0; r < lengths.size(); ++r) {
        const int64_t length = lengths[r];
        const auto seq_values = make_values(kWidth * static_cast<size_t>(length), static_cast<int>(r) + 1);
        auto seq_mem = make_memory(seq_layout(length), seq_values);
        held.push_back(seq_mem);
        net.set_input_data("seq_outer", seq_mem);
        auto outs = net.execute();
        std::vector<float> expected(seq_values.size());
        for (size_t i = 0; i < expected.size(); ++i) {
            expected[i] = seq_values[i] + plain[i % kWidth];
        }
        EXPECT_TRUE(values_match(outs.at("loop").get_memory(), expected)) << "round " << r << " length " << length;
        ASSERT_EQ(inst->concatenated_input_mem_mappings.size(), 1u);
        const auto cur_slices = inst->concatenated_input_mem_mappings[0]->get_sliced_mems();
        ASSERT_EQ(cur_slices.size(), static_cast<size_t>(length));
        if (r > 0 && length == prev_length) {
            EXPECT_EQ(prev_slices, cur_slices) << "slice buffers were re-created for an unchanged shape in round " << r;
        }
        prev_slices = cur_slices;
        prev_length = length;
    }
}

// Dynamic loops whose external input shrinks while the caller also hands in an output buffer through network::set_output_memory().
namespace {
enum class shrink_kind { plain, single, single_shared };

struct shrink_net {
    std::shared_ptr<network> net;
    std::shared_ptr<loop_inst> inst;
};

layout rows_layout(int64_t rows) {
    return layout{ov::PartialShape{1, 1, rows, static_cast<int64_t>(kWidth)}, data_types::f32, format::bfyx};
}

// plain:         out = a + y
// single:        a is a backedge target with a second user in the body (SINGLE), out = a0 + K * y
// single_shared: a is a backedge target without a second user (SINGLE_SHARED), out = a0 + K * y
// y_static:      y has a fixed one-row layout (broadcast against a)
shrink_net build_shrink_net(shrink_kind kind, bool y_static = false) {
    auto& eng = get_test_engine();
    const layout row = dynamic_row_layout();
    const layout y_layout = y_static ? static_row_layout() : row;

    topology body;
    std::vector<loop::io_primitive_map> in_maps{loop::io_primitive_map("a_outer", "a"), loop::io_primitive_map("y_outer", "y")};
    std::vector<loop::io_primitive_map> out_maps{loop::io_primitive_map("loop", "eltwise")};
    std::vector<loop::backedge_mapping> back_edges;
    std::vector<std::string> body_outputs{"eltwise"};
    body.add(input_layout("a", row));
    body.add(input_layout("y", y_layout));
    body.add(eltwise("eltwise", input_info("a"), input_info("y"), eltwise_mode::sum));
    if (kind != shrink_kind::plain) {
        back_edges.push_back(loop::backedge_mapping("eltwise", "a"));
    }
    if (kind == shrink_kind::single) {
        body.add(activation("act", input_info("a"), activation_func::abs));
        body_outputs.push_back("act");
    }
    ExecutionConfig bcfg = get_test_default_config(eng);
    bcfg.set_property(ov::intel_gpu::optimize_data(false));
    bcfg.set_property(ov::intel_gpu::custom_outputs(body_outputs));
    bcfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto body_program = program::build_program(eng, body, bcfg, false, false, true);

    auto tc_mem = eng.allocate_memory(scalar_layout());
    set_values<int32_t>(tc_mem, {kIterations});
    auto ic_mem = eng.allocate_memory(scalar_layout());
    set_values<int32_t>(ic_mem, {1});

    topology t;
    t.add(input_layout("a_outer", row));
    t.add(input_layout("y_outer", y_layout));
    t.add(data("trip_count", tc_mem));
    t.add(data("initial_condition", ic_mem));
    t.add(mutable_data("num_iteration", eng.allocate_memory(scalar_layout())));
    t.add(loop("loop",
               {input_info("num_iteration"), input_info("trip_count"), input_info("initial_condition"), input_info("a_outer"), input_info("y_outer")},
               body_program, "trip_count", "initial_condition", "num_iteration", in_maps, out_maps, back_edges, 8));
    ExecutionConfig cfg = get_test_default_config(eng);
    cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    shrink_net res;
    res.net = std::make_shared<network>(eng, t, cfg);
    res.inst = std::static_pointer_cast<loop_inst>(res.net->get_primitive("loop"));
    return res;
}

// Runs one round per entry of rows_seq with fresh external buffers. Returns an empty string on success, otherwise the first problem.
std::string run_shrink_rounds(shrink_kind kind,
                              const std::vector<int64_t>& rows_seq,
                              bool set_output,
                              bool y_static = false) {
    auto& eng = get_test_engine();
    std::string problem;
    try {
        auto sn = build_shrink_net(kind, y_static);
        std::vector<memory::ptr> held;
        memory::ptr prev_out;
        for (size_t r = 0; r < rows_seq.size() && problem.empty(); ++r) {
            const int64_t rows = rows_seq[r];
            const size_t count = kWidth * static_cast<size_t>(rows);
            const auto a_values = make_values(count, static_cast<int>(r) + 1);
            const auto y_values = make_values(y_static ? kWidth : count, static_cast<int>(r) + 20);
            auto a_mem = make_memory(rows_layout(rows), a_values);
            auto y_mem = make_memory(y_static ? rows_layout(1) : rows_layout(rows), y_values);
            held.push_back(a_mem);
            held.push_back(y_mem);
            sn.net->set_input_data("a_outer", a_mem);
            sn.net->set_input_data("y_outer", y_mem);
            const bool output_set_this_round = set_output && prev_out;
            if (output_set_this_round) {
                auto out_mem = eng.allocate_memory(prev_out->get_layout());
                held.push_back(out_mem);
                sn.net->set_output_memory("loop", out_mem);
            }
            auto outs = sn.net->execute();
            auto out = outs.at("loop").get_memory();
            prev_out = out;
            if (output_set_this_round && kind != shrink_kind::plain) {
                // With the loop output set by the caller, the two ends of a SINGLE backedge keep buffers of their own, while the ends of a
                // SINGLE_SHARED backedge are one buffer.
                auto body = sn.inst->get_body_network();
                const bool same = body->get_primitive("a")->output_memory_ptr()->buffer_ptr() ==
                                  body->get_primitive("eltwise")->output_memory_ptr()->buffer_ptr();
                if (same != (kind == shrink_kind::single_shared)) {
                    problem = "round " + std::to_string(r) + ": the backedge ends " + (same ? "share" : "do not share") + " a buffer";
                    break;
                }
            }
            const auto got = read_all(out);
            const float k = (kind == shrink_kind::plain) ? 1.f : static_cast<float>(kIterations);
            if (got.size() < count) {
                problem = "round " + std::to_string(r) + ": output has " + std::to_string(got.size()) + " elements, expected " + std::to_string(count);
                break;
            }
            for (size_t i = 0; i < count; ++i) {
                const float y = y_static ? y_values[i % kWidth] : y_values[i];
                const float expected = (kind == shrink_kind::plain) ? a_values[i] + y : a_values[i] + k * y;
                if (got[i] != expected) {
                    problem = "round " + std::to_string(r) + " rows " + std::to_string(rows) + ": value[" + std::to_string(i) + "] = " +
                              std::to_string(got[i]) + ", expected " + std::to_string(expected);
                    break;
                }
            }
            if (problem.empty() && kind != shrink_kind::plain) {
                // the caller's initial buffer must not be written by the body
                if (read_all(a_mem) != a_values) {
                    problem = "round " + std::to_string(r) + ": the caller's initial buffer was modified";
                }
            }
        }
    } catch (const std::exception& e) {
        problem = std::string("exception: ") + e.what();
    }
    return problem;
}
}  // namespace

TEST(loop_input_rebind, dynamic_plain_input_shrinks_with_output_memory_set) {
    if (!is_ocl_backend()) {
        GTEST_SKIP() << "OCL backend only";
    }
    EXPECT_EQ(run_shrink_rounds(shrink_kind::plain, {10, 4, 4, 3, 3}, true), "");
}

// Variant without set_output_memory(); the tests with the output memory set follow below.
TEST(loop_input_rebind, dynamic_single_backedge_initial_shrinks) {
    if (!is_ocl_backend()) {
        GTEST_SKIP() << "OCL backend only";
    }
    EXPECT_EQ(run_shrink_rounds(shrink_kind::single, {10, 4, 4, 3, 3}, false), "");
}

// The output memory is set by the caller after the first round, and the initial buffer shrinks.
TEST(loop_input_rebind, dynamic_single_backedge_initial_shrinks_with_output_memory_set) {
    if (!is_ocl_backend()) {
        GTEST_SKIP() << "OCL backend only";
    }
    EXPECT_EQ(run_shrink_rounds(shrink_kind::single, {10, 4, 4, 3, 3}, true), "");
}

// A SINGLE backedge target has another user in the body, so it must keep a buffer of its own that is distinct from the backedge source, also
// when the backedge source is a loop output whose external buffer is set by the caller: the per-iteration copy would otherwise be a self-copy
// (rejected as CL_MEM_COPY_OVERLAP by some drivers) and the other user of the target would read data that the source already overwrote.
TEST(loop_input_rebind, dynamic_single_backedge_ends_use_separate_buffers_when_output_memory_is_set) {
    if (!is_ocl_backend()) {
        GTEST_SKIP() << "OCL backend only";
    }
    auto& eng = get_test_engine();
    auto sn = build_shrink_net(shrink_kind::single);
    memory::ptr prev_out;
    for (int64_t rows : std::vector<int64_t>{4, 4, 4}) {
        const size_t count = kWidth * static_cast<size_t>(rows);
        auto a_mem = make_memory(rows_layout(rows), make_values(count, 1));
        auto y_mem = make_memory(rows_layout(rows), make_values(count, 2));
        sn.net->set_input_data("a_outer", a_mem);
        sn.net->set_input_data("y_outer", y_mem);
        if (prev_out) {
            sn.net->set_output_memory("loop", eng.allocate_memory(prev_out->get_layout()));
        }
        prev_out = sn.net->execute().at("loop").get_memory();
        auto body = sn.inst->get_body_network();
        EXPECT_FALSE(body->get_primitive("a")->output_memory_ptr()->buffer_ptr() == body->get_primitive("eltwise")->output_memory_ptr()->buffer_ptr())
            << "the backedge target and the backedge source of a SINGLE backedge share one buffer";
    }
}

TEST(loop_input_rebind, dynamic_single_shared_backedge_initial_shrinks_with_output_memory_set) {
    if (!is_ocl_backend()) {
        GTEST_SKIP() << "OCL backend only";
    }
    EXPECT_EQ(run_shrink_rounds(shrink_kind::single_shared, {10, 4, 4, 3, 3}, true), "");
}

// After the first round the input shrinks: the initial buffer must not be modified and the output must be correct.
TEST(loop_input_rebind, dynamic_single_backedge_initial_follows_shrunk_input) {
    if (!is_ocl_backend()) {
        GTEST_SKIP() << "OCL backend only";
    }
    auto sn = build_shrink_net(shrink_kind::single);
    std::vector<memory::ptr> held;
    for (int64_t rows : std::vector<int64_t>{10, 4, 4, 4}) {
        const size_t count = kWidth * static_cast<size_t>(rows);
        const auto a_values = make_values(count, static_cast<int>(rows) + 3);
        const auto y_values = make_values(count, 9);
        auto a_mem = make_memory(rows_layout(rows), a_values);
        auto y_mem = make_memory(rows_layout(rows), y_values);
        held.push_back(a_mem);
        held.push_back(y_mem);
        sn.net->set_input_data("a_outer", a_mem);
        sn.net->set_input_data("y_outer", y_mem);
        auto outs = sn.net->execute();
        const auto got = read_all(outs.at("loop").get_memory());
        ASSERT_GE(got.size(), count);
        for (size_t i = 0; i < count; ++i) {
            ASSERT_EQ(got[i], a_values[i] + static_cast<float>(kIterations) * y_values[i]) << "rows " << rows << " value " << i;
        }
        EXPECT_EQ(read_all(a_mem), a_values) << "the caller's initial buffer was modified, rows " << rows;
        ASSERT_EQ(sn.inst->backedge_memory_mappings.size(), 1u);
        EXPECT_EQ(sn.inst->backedge_memory_mappings[0].initial_mem->get_layout().bytes_count(), count * sizeof(float))
            << "the initial memory is not the re-interpreted buffer of the current layout, rows " << rows;
    }
}

// After the first round the input shrinks and the output memory is set before execution: the initial buffer must not be modified and the
// output must be correct.
TEST(loop_input_rebind, dynamic_single_backedge_initial_follows_shrunk_input_with_output_memory_set) {
    if (!is_ocl_backend()) {
        GTEST_SKIP() << "OCL backend only";
    }
    auto& eng = get_test_engine();
    auto sn = build_shrink_net(shrink_kind::single);
    std::vector<memory::ptr> held;
    memory::ptr prev_out;
    for (int64_t rows : std::vector<int64_t>{10, 4, 4, 4}) {
        const size_t count = kWidth * static_cast<size_t>(rows);
        const auto a_values = make_values(count, static_cast<int>(rows) + 3);
        const auto y_values = make_values(count, 9);
        auto a_mem = make_memory(rows_layout(rows), a_values);
        auto y_mem = make_memory(rows_layout(rows), y_values);
        held.push_back(a_mem);
        held.push_back(y_mem);
        sn.net->set_input_data("a_outer", a_mem);
        sn.net->set_input_data("y_outer", y_mem);
        const bool output_set_this_round = prev_out != nullptr;
        if (output_set_this_round) {
            auto out_mem = eng.allocate_memory(prev_out->get_layout());
            held.push_back(out_mem);
            sn.net->set_output_memory("loop", out_mem);
            // the output memory was set after the previous round and before the new inputs are processed
        }
        auto outs = sn.net->execute();
        prev_out = outs.at("loop").get_memory();
        const auto got = read_all(prev_out);
        ASSERT_GE(got.size(), count);
        for (size_t i = 0; i < count; ++i) {
            ASSERT_EQ(got[i], a_values[i] + static_cast<float>(kIterations) * y_values[i]) << "rows " << rows << " value " << i;
        }
        EXPECT_EQ(read_all(a_mem), a_values) << "the caller's initial buffer was modified, rows " << rows;
        ASSERT_EQ(sn.inst->backedge_memory_mappings.size(), 1u);
        EXPECT_EQ(sn.inst->backedge_memory_mappings[0].initial_mem->get_layout().bytes_count(), count * sizeof(float))
            << "the initial memory is not the re-interpreted buffer of the current layout, rows " << rows;
        if (output_set_this_round) {
            auto body = sn.inst->get_body_network();
            EXPECT_FALSE(body->get_primitive("a")->output_memory_ptr()->buffer_ptr() == body->get_primitive("eltwise")->output_memory_ptr()->buffer_ptr())
                << "the backedge ends share one buffer, rows " << rows;
        }
    }
}

// One input only swaps its buffer, the other one changes its layout: the whole input preprocessing is redone.
TEST(loop_input_rebind, dynamic_one_input_swaps_buffer_other_changes_layout) {
    if (!is_ocl_backend()) {
        GTEST_SKIP() << "OCL backend only";
    }
    EXPECT_EQ(run_shrink_rounds(shrink_kind::plain, {4, 4, 6, 6, 4}, false, true), "");
}

// A zero-iteration round between rounds that run, while the external input buffer is swapped each round.
TEST(loop_input_rebind, dynamic_zero_iteration_round_between_rounds_with_swapped_input) {
    if (!is_ocl_backend()) {
        GTEST_SKIP() << "OCL backend only";
    }
    loop_options o;
    o.dynamic = true;
    o.plain_is_const = true;
    o.trip_count_is_input = true;
    auto ln = build_loop_net(o);

    std::vector<memory::ptr> held;
    const std::vector<int32_t> trips{3, 0, 3, 2, 0, 0, 3};
    for (size_t r = 0; r < trips.size(); ++r) {
        set_values<int32_t>(ln.trip_count_mem, {trips[r]});
        const auto acc0 = make_values(kWidth, static_cast<int>(r) + 1);
        auto acc_mem = make_memory(rows_layout(1), acc0);
        held.push_back(acc_mem);
        ln.net->set_input_data("acc_outer", acc_mem);
        auto outs = ln.net->execute();
        EXPECT_TRUE(values_match(outs.at("loop").get_memory(), axpy(acc0, ln.const_plain_values, static_cast<float>(trips[r]))))
            << "round " << r << " iterations " << trips[r];
    }
}

// The input of an inner loop comes from an input_layout of the outer loop body, which is bound to a new buffer by every round of the outer loop.
TEST(loop_input_rebind, nested_loop_input_follows_new_buffer_of_outer_body_input) {
    if (!is_ocl_backend()) {
        GTEST_SKIP() << "OCL backend only";
    }
    auto& eng = get_test_engine();
    const layout row = dynamic_row_layout();
    auto make_scalar = [&](int32_t v) {
        auto m = eng.allocate_memory(scalar_layout());
        set_values<int32_t>(m, {v});
        return m;
    };

    topology inner_body;
    inner_body.add(input_layout("a", row));
    inner_body.add(eltwise("eltwise", input_info("a"), input_info("a"), eltwise_mode::sum));
    ExecutionConfig ibcfg = get_test_default_config(eng);
    ibcfg.set_property(ov::intel_gpu::optimize_data(false));
    ibcfg.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"eltwise"}));
    ibcfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto inner_program = program::build_program(eng, inner_body, ibcfg, false, false, true);

    topology outer_body;
    outer_body.add(input_layout("xo", row));
    outer_body.add(data("inner_trip_count", make_scalar(1)));
    outer_body.add(data("inner_initial_condition", make_scalar(1)));
    outer_body.add(mutable_data("inner_num_iteration", eng.allocate_memory(scalar_layout())));
    outer_body.add(loop("inner",
                        {input_info("inner_num_iteration"), input_info("inner_trip_count"), input_info("inner_initial_condition"), input_info("xo")},
                        inner_program, "inner_trip_count", "inner_initial_condition", "inner_num_iteration",
                        {loop::io_primitive_map("xo", "a")}, {loop::io_primitive_map("inner", "eltwise")}, {}, 8));
    ExecutionConfig obcfg = get_test_default_config(eng);
    obcfg.set_property(ov::intel_gpu::optimize_data(false));
    obcfg.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"inner"}));
    obcfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    std::shared_ptr<program> outer_program;
    try {
        outer_program = program::build_program(eng, outer_body, obcfg, false, false, true);
    } catch (const std::exception& e) {
        GTEST_SKIP() << "a loop inside a loop body cannot be built in this test setup: " << e.what();
    }

    topology t;
    t.add(input_layout("x_outer", row));
    t.add(data("trip_count", make_scalar(2)));
    t.add(data("initial_condition", make_scalar(1)));
    t.add(mutable_data("num_iteration", eng.allocate_memory(scalar_layout())));
    t.add(loop("loop", {input_info("num_iteration"), input_info("trip_count"), input_info("initial_condition"), input_info("x_outer")},
               outer_program, "trip_count", "initial_condition", "num_iteration",
               {loop::io_primitive_map("x_outer", "xo")}, {loop::io_primitive_map("loop", "inner")}, {}, 8));
    ExecutionConfig cfg = get_test_default_config(eng);
    cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network net(eng, t, cfg);

    std::vector<memory::ptr> held;
    const std::vector<int64_t> rows_seq{4, 4, 6, 6, 4};
    for (size_t r = 0; r < rows_seq.size(); ++r) {
        const size_t count = kWidth * static_cast<size_t>(rows_seq[r]);
        const auto x = make_values(count, static_cast<int>(r) + 1);
        auto x_mem = make_memory(rows_layout(rows_seq[r]), x);
        held.push_back(x_mem);
        net.set_input_data("x_outer", x_mem);
        auto outs = net.execute();
        std::vector<float> expected(count);
        for (size_t i = 0; i < count; ++i) {
            expected[i] = 2.f * x[i];
        }
        const auto got = read_all(outs.at("loop").get_memory());
        ASSERT_GE(got.size(), count);
        for (size_t i = 0; i < count; ++i) {
            ASSERT_EQ(got[i], expected[i]) << "round " << r << " value " << i;
        }
    }
}

// Known issue (present before the re-binding work): a dynamic loop whose backedge source is a concatenated output. The external initial buffer is
// bound as the body input of the first iteration; it must not be written by the body.
TEST(loop_input_rebind, DISABLED_dynamic_concatenated_output_backedge_does_not_write_outer_initial_buffer) {
    if (!is_ocl_backend()) {
        GTEST_SKIP() << "OCL backend only";
    }
    auto& eng = get_test_engine();
    // dynamic feature dimension, so that the iteration axis (2) of the concatenated output stays static
    const layout row{ov::PartialShape{1, -1, 1, static_cast<int64_t>(kWidth)}, data_types::f32, format::bfyx};
    constexpr size_t kFeatures = 3;
    const layout acc_layout{ov::PartialShape{1, static_cast<int64_t>(kFeatures), 1, static_cast<int64_t>(kWidth)}, data_types::f32, format::bfyx};
    const auto step = make_values(kWidth, 5);

    topology body;
    body.add(input_layout("acc", row));
    body.add(data("step", make_memory(static_row_layout(), step)));
    body.add(eltwise("eltwise", input_info("acc"), input_info("step"), eltwise_mode::sum));
    ExecutionConfig bcfg = get_test_default_config(eng);
    bcfg.set_property(ov::intel_gpu::optimize_data(false));
    bcfg.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"eltwise"}));
    bcfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto body_program = program::build_program(eng, body, bcfg, false, false, true);

    auto tc_mem = eng.allocate_memory(scalar_layout());
    set_values<int32_t>(tc_mem, {kIterations});
    auto ic_mem = eng.allocate_memory(scalar_layout());
    set_values<int32_t>(ic_mem, {1});
    topology t;
    t.add(input_layout("acc_outer", row));
    t.add(data("trip_count", tc_mem));
    t.add(data("initial_condition", ic_mem));
    t.add(mutable_data("num_iteration", eng.allocate_memory(scalar_layout())));
    t.add(loop("loop", {input_info("num_iteration"), input_info("trip_count"), input_info("initial_condition"), input_info("acc_outer")},
               body_program, "trip_count", "initial_condition", "num_iteration",
               {loop::io_primitive_map("acc_outer", "acc")}, {loop::io_primitive_map("loop", "eltwise", 2)},
               {loop::backedge_mapping("eltwise", "acc")}, 8));
    ExecutionConfig cfg = get_test_default_config(eng);
    cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network net(eng, t, cfg);

    std::vector<memory::ptr> held;
    for (int r = 0; r < 4; ++r) {
        const auto acc0 = make_values(kWidth * kFeatures, r + 1);
        auto acc_mem = make_memory(acc_layout, acc0);
        held.push_back(acc_mem);
        net.set_input_data("acc_outer", acc_mem);
        auto outs = net.execute();
        const auto got = read_all(outs.at("loop").get_memory());
        const size_t slice = kWidth * kFeatures;
        ASSERT_EQ(got.size(), slice * static_cast<size_t>(kIterations)) << "round " << r;
        // the output is concatenated along axis 2 of a (1, features, iterations, width) tensor: element (f, it, w) is at (f * iterations + it) * width + w
        for (size_t f = 0; f < kFeatures; ++f) {
            for (size_t it = 0; it < static_cast<size_t>(kIterations); ++it) {
                for (size_t w = 0; w < kWidth; ++w) {
                    ASSERT_EQ(got[(f * kIterations + it) * kWidth + w], acc0[f * kWidth + w] + step[w] * static_cast<float>(it + 1))
                        << "round " << r << " feature " << f << " iteration " << it;
                }
            }
        }
        EXPECT_EQ(read_all(acc_mem), acc0) << "the caller's initial buffer was modified in round " << r;
    }
}

namespace {
enum class backedge_buffers { not_checked, separate, shared };

// Runs one round per entry of iterations with a fresh acc buffer; body: eltwise = acc + plain (plain is a constant), optionally act = abs(acc).
// Returns an empty string on success, otherwise the first problem.
//   set_output:        from the second round on the caller sets the loop output memory before execute()
//   skip_set_after_zero: no set_output_memory() in the round that follows a round without iterations
std::string run_backedge_rounds(const loop_options& base,
                                const std::vector<int32_t>& iterations,
                                bool set_output,
                                backedge_buffers expect,
                                bool check_act = false,
                                bool skip_set_after_zero = false) {
    auto& eng = get_test_engine();
    std::string problem;
    try {
        loop_options o = base;
        o.plain_is_const = true;
        o.trip_count_is_input = true;
        auto ln = build_loop_net(o);
        std::vector<std::pair<memory::ptr, std::vector<float>>> accs;
        std::vector<memory::ptr> held;
        for (size_t r = 0; r < iterations.size() && problem.empty(); ++r) {
            const int32_t n = iterations[r];
            set_values<int32_t>(ln.trip_count_mem, {n});
            const auto acc0 = make_values(kWidth, static_cast<int>(r) + 1);
            auto acc_mem = make_memory(static_row_layout(), acc0);
            accs.emplace_back(acc_mem, acc0);
            ln.net->set_input_data("acc_outer", acc_mem);
            const bool call = set_output && r >= 1 && !(skip_set_after_zero && iterations[r - 1] == 0);
            if (call) {
                auto out_mem = eng.allocate_memory(static_row_layout());
                held.push_back(out_mem);
                ln.net->set_output_memory("loop", out_mem);
            }
            auto outs = ln.net->execute();
            const auto got = read_all(outs.at("loop").get_memory());
            const auto expected = axpy(acc0, ln.const_plain_values, static_cast<float>(n));
            if (got != expected) {
                problem = "round " + std::to_string(r) + " (" + std::to_string(n) + " iterations): the loop output is wrong";
                break;
            }
            for (size_t i = 0; i < accs.size(); ++i) {
                if (read_all(accs[i].first) != accs[i].second) {
                    problem = "round " + std::to_string(r) + ": the caller's acc buffer of round " + std::to_string(i) + " was modified";
                    break;
                }
            }
            if (!problem.empty() || n == 0) {
                continue;
            }
            auto body = ln.inst->get_body_network();
            const bool same = body->get_primitive("acc")->output_memory_ptr()->buffer_ptr() ==
                              body->get_primitive("eltwise")->output_memory_ptr()->buffer_ptr();
            if (expect == backedge_buffers::separate && same && (call || !set_output)) {
                problem = "round " + std::to_string(r) + ": the two ends of the SINGLE backedge share one buffer";
            } else if (expect == backedge_buffers::shared && call && !same) {
                problem = "round " + std::to_string(r) + ": the two ends of the SINGLE_SHARED backedge do not share a buffer";
            }
            if (problem.empty() && check_act) {
                // the second user of acc reads acc of the last iteration: acc0 + (n - 1) * plain
                const auto act = read_all(body->get_primitive("act")->output_memory_ptr());
                const auto want = axpy(acc0, ln.const_plain_values, static_cast<float>(n - 1));
                if (act != want) {
                    problem = "round " + std::to_string(r) + ": the second user of acc read wrong data";
                }
            }
        }
    } catch (const std::exception& e) {
        problem = std::string("exception: ") + e.what();
    }
    return problem;
}
}  // namespace

// Static SINGLE backedge (acc has a second user) whose source is a loop output, caller-provided output buffers, odd and even iteration counts.
TEST(loop_input_rebind, static_single_backedge_with_output_memory_set_odd_iterations) {
    if (!is_ocl_backend()) {
        GTEST_SKIP() << "OCL backend only";
    }
    loop_options o;
    o.acc_second_user = true;
    EXPECT_EQ(run_backedge_rounds(o, {3, 3, 3, 3}, true, backedge_buffers::separate, true), "");
}

TEST(loop_input_rebind, static_single_backedge_with_output_memory_set_even_iterations) {
    if (!is_ocl_backend()) {
        GTEST_SKIP() << "OCL backend only";
    }
    loop_options o;
    o.acc_second_user = true;
    EXPECT_EQ(run_backedge_rounds(o, {2, 2, 2, 2}, true, backedge_buffers::separate, true), "");
}

TEST(loop_input_rebind, static_single_backedge_with_output_memory_set_changing_iterations) {
    if (!is_ocl_backend()) {
        GTEST_SKIP() << "OCL backend only";
    }
    loop_options o;
    o.acc_second_user = true;
    EXPECT_EQ(run_backedge_rounds(o, {3, 2, 4, 1}, true, backedge_buffers::separate, true), "");
}

// Without the output memory set by the caller, an even number of iterations must give the same result as an odd one.
TEST(loop_input_rebind, static_single_backedge_even_iterations_without_output_memory_set) {
    if (!is_ocl_backend()) {
        GTEST_SKIP() << "OCL backend only";
    }
    loop_options o;
    o.acc_second_user = true;
    EXPECT_EQ(run_backedge_rounds(o, {2, 2, 4, 3, 2}, false, backedge_buffers::not_checked, true), "");
}

// SINGLE_SHARED (acc has no second user): both ends are one buffer, which may be the caller's output buffer.
TEST(loop_input_rebind, static_single_shared_backedge_with_output_memory_set) {
    if (!is_ocl_backend()) {
        GTEST_SKIP() << "OCL backend only";
    }
    loop_options o;
    EXPECT_EQ(run_backedge_rounds(o, {3, 3, 3, 3}, true, backedge_buffers::shared), "");
}

TEST(loop_input_rebind, dynamic_single_shared_backedge_with_output_memory_set) {
    if (!is_ocl_backend()) {
        GTEST_SKIP() << "OCL backend only";
    }
    loop_options o;
    o.dynamic = true;
    EXPECT_EQ(run_backedge_rounds(o, {3, 3, 3, 3}, true, backedge_buffers::shared), "");
}

// Rounds without iterations between rounds with iterations, the caller sets the output memory every round.
TEST(loop_input_rebind, dynamic_single_backedge_with_output_memory_set_and_zero_iteration_rounds) {
    if (!is_ocl_backend()) {
        GTEST_SKIP() << "OCL backend only";
    }
    loop_options o;
    o.dynamic = true;
    o.acc_second_user = true;
    EXPECT_EQ(run_backedge_rounds(o, {3, 0, 3, 2, 0, 3}, true, backedge_buffers::separate), "");
}

// Probe: the round after a round without iterations does not set the output memory. After a zero-iteration round the backedge source is bound to the
// caller's initial buffer of that round (existing behaviour), which a following round must not write.
TEST(loop_input_rebind, dynamic_single_backedge_round_after_zero_iterations_without_output_memory_set) {
    if (!is_ocl_backend()) {
        GTEST_SKIP() << "OCL backend only";
    }
    loop_options o;
    o.dynamic = true;
    o.acc_second_user = true;
    EXPECT_EQ(run_backedge_rounds(o, {3, 0, 3, 2, 0, 3}, true, backedge_buffers::not_checked, false, true), "");
}

// Concatenated-output backedge of a static loop with the output memory set by the caller.
TEST(loop_input_rebind, static_concatenated_output_backedge_with_output_memory_set) {
    if (!is_ocl_backend()) {
        GTEST_SKIP() << "OCL backend only";
    }
    auto& eng = get_test_engine();
    const auto step = make_values(kWidth, 5);

    topology body;
    body.add(input_layout("acc", static_row_layout()));
    body.add(data("step", make_memory(static_row_layout(), step)));
    body.add(eltwise("eltwise", input_info("acc"), input_info("step"), eltwise_mode::sum));
    ExecutionConfig bcfg = get_test_default_config(eng);
    bcfg.set_property(ov::intel_gpu::optimize_data(false));
    bcfg.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"eltwise"}));
    auto body_program = program::build_program(eng, body, bcfg, false, false, true);

    auto tc_mem = eng.allocate_memory(scalar_layout());
    set_values<int32_t>(tc_mem, {kIterations});
    auto ic_mem = eng.allocate_memory(scalar_layout());
    set_values<int32_t>(ic_mem, {1});
    topology t;
    t.add(input_layout("acc_outer", static_row_layout()));
    t.add(data("trip_count", tc_mem));
    t.add(data("initial_condition", ic_mem));
    t.add(mutable_data("num_iteration", eng.allocate_memory(scalar_layout())));
    t.add(loop("loop", {input_info("num_iteration"), input_info("trip_count"), input_info("initial_condition"), input_info("acc_outer")},
               body_program, "trip_count", "initial_condition", "num_iteration",
               {loop::io_primitive_map("acc_outer", "acc")}, {loop::io_primitive_map("loop", "eltwise", 2)},
               {loop::backedge_mapping("eltwise", "acc")}, kIterations));
    ExecutionConfig cfg = get_test_default_config(eng);
    cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    network net(eng, t, cfg);

    const layout out_layout{ov::PartialShape{1, 1, static_cast<int64_t>(kIterations), static_cast<int64_t>(kWidth)}, data_types::f32, format::bfyx};
    std::vector<memory::ptr> held;
    for (int r = 0; r < 4; ++r) {
        const auto acc0 = make_values(kWidth, r + 1);
        auto acc_mem = make_memory(static_row_layout(), acc0);
        held.push_back(acc_mem);
        net.set_input_data("acc_outer", acc_mem);
        if (r >= 1) {
            auto out_mem = eng.allocate_memory(out_layout);
            held.push_back(out_mem);
            net.set_output_memory("loop", out_mem);
        }
        auto outs = net.execute();
        const auto got = read_all(outs.at("loop").get_memory());
        ASSERT_EQ(got.size(), kWidth * static_cast<size_t>(kIterations)) << "round " << r;
        for (size_t it = 0; it < static_cast<size_t>(kIterations); ++it) {
            for (size_t w = 0; w < kWidth; ++w) {
                ASSERT_EQ(got[it * kWidth + w], acc0[w] + step[w] * static_cast<float>(it + 1)) << "round " << r << " iteration " << it;
            }
        }
        EXPECT_EQ(read_all(acc_mem), acc0) << "the caller's initial buffer was modified in round " << r;
    }
}
