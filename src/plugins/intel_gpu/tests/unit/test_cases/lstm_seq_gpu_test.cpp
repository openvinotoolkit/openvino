// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Tests of ocl::lstm_seq::opt (impls/ocl_v2/lstm_seq_opt.*), the lstm_seq implementation that only Xe-LP selects:
// which shapes select it, how it handles sequence lengths that the plugin never passes to it, and the model cache.
// The topology is the one ProgramBuilder creates from LSTMSequence (plugin/ops/rnn.cpp): x [batch, seq_length,
// input_size], initial states [batch, 1, hidden_size], W [1, 4 * hidden_size, input_size],
// R [1, 4 * hidden_size, hidden_size], B [1, 4 * hidden_size] in fizo order, sequence lengths [batch] and 3 outputs.

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

#include "impls/ocl_v2/lstm_seq_opt.hpp"
#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/primitives/data.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/primitives/reorder.hpp"
#include "intel_gpu/primitives/rnn.hpp"
#include "lstm_seq_inst.h"
#include "random_generator.hpp"
#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;

namespace {

using ov::intel_gpu::ocl::LSTMSeqOpt;

struct lstm_seq_dims {
    int64_t batch;
    int64_t seq_length;
    int64_t input_size;
    int64_t hidden_size;
};

// Multiply-adds of one time step, the quantity that LSTMSeqOpt::min_macs_per_step bounds.
int64_t get_macs_per_step(const lstm_seq_dims& d) {
    return d.batch * 4 * d.hidden_size * (d.input_size + d.hidden_size);
}

struct lstm_seq_weights {
    memory::ptr W;
    memory::ptr R;
    memory::ptr B;
};

lstm_seq_weights allocate_weights(engine& engine, const lstm_seq_dims& d, data_types dt) {
    const auto gates = 4 * d.hidden_size;
    return {engine.allocate_memory({ov::PartialShape{1, gates, d.input_size}, dt, format::bfyx}),
            engine.allocate_memory({ov::PartialShape{1, gates, d.hidden_size}, dt, format::bfyx}),
            engine.allocate_memory({ov::PartialShape{1, gates}, dt, format::bfyx})};
}

// x, the initial states and the sequence lengths are inputs, so building the program allocates only W, R and B.
// The outputs are reordered to f32 for the comparisons.
topology make_lstm_seq_topology(const lstm_seq_dims& d,
                                data_types dt,
                                data_types lengths_dt,
                                const lstm_seq_weights& weights,
                                ov::op::RecurrentSequenceDirection direction) {
    topology topology;
    topology.add(input_layout("x", layout{ov::PartialShape{d.batch, d.seq_length, d.input_size}, dt, format::bfyx}));
    topology.add(input_layout("h0", layout{ov::PartialShape{d.batch, 1, d.hidden_size}, dt, format::bfyx}));
    topology.add(input_layout("c0", layout{ov::PartialShape{d.batch, 1, d.hidden_size}, dt, format::bfyx}));
    topology.add(data("W", weights.W));
    topology.add(data("R", weights.R));
    topology.add(data("B", weights.B));
    topology.add(input_layout("seq_lengths", layout{ov::PartialShape{d.batch}, lengths_dt, format::bfyx}));
    lstm_seq prim("lstm",
                  input_info("x"),
                  input_info("h0"),
                  input_info("c0"),
                  input_info("W"),
                  input_info("R"),
                  input_info("B"),
                  input_info("seq_lengths"),
                  0.f,
                  false,
                  {activation_func::logistic, activation_func::hyperbolic_tan, activation_func::hyperbolic_tan},
                  {},
                  lstm_weights_order::fizo,
                  direction,
                  3);
    prim.output_data_types = {dt, dt, dt};
    topology.add(prim);
    topology.add(reorder("Y", input_info("lstm", 0), format::bfyx, data_types::f32));
    topology.add(reorder("Ho", input_info("lstm", 1), format::bfyx, data_types::f32));
    topology.add(reorder("Co", input_info("lstm", 2), format::bfyx, data_types::f32));
    return topology;
}

ExecutionConfig get_lstm_seq_config(engine& engine) {
    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    // The plugin runs LSTMSequence on Xe-LP with an in-order queue, which oneDNN needs.
    config.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    return config;
}

bool is_opt_impl(const primitive_impl* impl) {
    return impl != nullptr && impl->m_manager != nullptr && impl->m_manager->get_type_info() == LSTMSeqOpt::get_type_info_static();
}

std::string get_opt_impl_name() {
    return LSTMSeqOpt::get_type_info_static().name;
}

// Name of the impl that the program selects for lstm_seq: the opt impl, or else the oneDNN impl, or the legacy
// ocl::lstm_seq when oneDNN is not used, as in these tests. Builds the program only: the network would allocate the
// outputs and the internal buffers of the selected impl.
std::string get_selected_impl_name(engine& engine, const lstm_seq_dims& d) {
    const auto weights = allocate_weights(engine, d, data_types::f16);
    auto topology = make_lstm_seq_topology(d, data_types::f16, data_types::i32, weights, ov::op::RecurrentSequenceDirection::FORWARD);
    auto prog = program::build_program(engine, topology, get_lstm_seq_config(engine));
    const auto* impl = prog->get_node("lstm").get_selected_impl();
    OPENVINO_ASSERT(impl != nullptr && impl->m_manager != nullptr, "lstm_seq has no implementation");
    return impl->m_manager->get_type_info().name;
}

// The impl is used on Xe-LP only. Builds without oneDNN report the arch as unknown and never select it.
bool is_xe_lp(engine& engine) {
    return engine.get_device_info().arch == gpu_arch::xe_lp;
}

struct lstm_seq_selection_params {
    lstm_seq_dims dims;
    bool selects_opt;
};

class lstm_seq_opt_selection_gpu : public ::testing::TestWithParam<lstm_seq_selection_params> {
public:
    static std::string get_test_case_name(const ::testing::TestParamInfo<lstm_seq_selection_params>& info) {
        const auto& d = info.param.dims;
        return "b" + std::to_string(d.batch) + "_s" + std::to_string(d.seq_length) + "_i" + std::to_string(d.input_size) + "_h" +
               std::to_string(d.hidden_size);
    }
};

// The opt impl launches its recurrence kernel once per time step, so with less work per time step than
// LSTMSeqOpt::min_macs_per_step it is slower than oneDNN and must not be selected.
TEST_P(lstm_seq_opt_selection_gpu, min_macs_per_step) {
    auto& engine = get_test_engine();
    if (!is_xe_lp(engine))
        GTEST_SKIP() << "ocl::lstm_seq::opt is used on Xe-LP only";
    const auto& p = GetParam();
    const auto impl_name = get_selected_impl_name(engine, p.dims);
    EXPECT_EQ(impl_name == get_opt_impl_name(), p.selects_opt) << get_macs_per_step(p.dims) << " multiply-adds per time step select " << impl_name;
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         lstm_seq_opt_selection_gpu,
                         ::testing::Values(
                             // 131072, exactly LSTMSeqOpt::min_macs_per_step
                             lstm_seq_selection_params{{4, 2, 64, 64}, true},
                             // 122880, the next smaller count with this batch and hidden size
                             lstm_seq_selection_params{{4, 2, 56, 64}, false},
                             // 512: here the opt impl took 16.6 ms and oneDNN 4.3 ms on a UHD 750
                             lstm_seq_selection_params{{1, 1000, 8, 8}, false}),
                         lstm_seq_opt_selection_gpu::get_test_case_name);

// The opt impl keeps the f32 gates of all time steps, 16 * batch * seq_length * hidden_size bytes, in one internal
// buffer, which engine::check_allocatable refuses above max_alloc_mem_size. Such LSTMs must fall back to another impl
// instead of failing at network creation. The sequence length is derived from the device's limit: batch 1, input 8
// and hidden 1024 have 4.2M multiply-adds per time step, far above the threshold.
// 4 gates in f32 per batch, time step and hidden unit
constexpr int64_t gates_bytes_per_hidden_unit = 4 * sizeof(float);
constexpr lstm_seq_dims long_lstm_base{1, 0, 8, 1024};

int64_t get_max_seq_length_for_gates_buffer(engine& engine) {
    const auto max_alloc = static_cast<int64_t>(engine.get_device_info().max_alloc_mem_size);
    return max_alloc / (gates_bytes_per_hidden_unit * long_lstm_base.batch * long_lstm_base.hidden_size);
}

TEST(lstm_seq_opt_max_alloc_gpu, gates_buffer_within_max_alloc_selects_opt) {
    auto& engine = get_test_engine();
    if (!is_xe_lp(engine))
        GTEST_SKIP() << "ocl::lstm_seq::opt is used on Xe-LP only";
    auto d = long_lstm_base;
    d.seq_length = get_max_seq_length_for_gates_buffer(engine);
    EXPECT_EQ(get_selected_impl_name(engine, d), get_opt_impl_name()) << "seq_length " << d.seq_length;
}

TEST(lstm_seq_opt_max_alloc_gpu, gates_buffer_above_max_alloc_falls_back) {
    auto& engine = get_test_engine();
    if (!is_xe_lp(engine))
        GTEST_SKIP() << "ocl::lstm_seq::opt is used on Xe-LP only";
    auto d = long_lstm_base;
    d.seq_length = get_max_seq_length_for_gates_buffer(engine) + 1;
    EXPECT_NE(get_selected_impl_name(engine, d), get_opt_impl_name()) << "seq_length " << d.seq_length;
}

void fill_random(memory::ptr mem, random_generator& rg, float min, float max, stream& stream) {
    const auto values = rg.generate_random_1d<float>(mem->count(), min, max, 1024);
    if (mem->get_layout().data_type == data_types::f16) {
        mem_lock<ov::float16, mem_lock_type::write> ptr(mem, stream);
        std::transform(values.begin(), values.end(), ptr.begin(), [](float v) {
            return ov::float16(v);
        });
    } else {
        mem_lock<float, mem_lock_type::write> ptr(mem, stream);
        std::copy(values.begin(), values.end(), ptr.begin());
    }
}

// x, the initial states and the weights of an LSTM, filled with random values.
struct lstm_seq_data {
    lstm_seq_weights weights;
    memory::ptr x;
    memory::ptr h0;
    memory::ptr c0;
};

lstm_seq_data generate_lstm_seq_data(engine& engine, const lstm_seq_dims& d, data_types dt) {
    random_generator rg(GET_SUITE_NAME);
    auto& stream = get_test_stream();
    lstm_seq_data data{allocate_weights(engine, d, dt),
                       engine.allocate_memory({ov::PartialShape{d.batch, d.seq_length, d.input_size}, dt, format::bfyx}),
                       engine.allocate_memory({ov::PartialShape{d.batch, 1, d.hidden_size}, dt, format::bfyx}),
                       engine.allocate_memory({ov::PartialShape{d.batch, 1, d.hidden_size}, dt, format::bfyx})};
    fill_random(data.weights.W, rg, -0.1f, 0.1f, stream);
    fill_random(data.weights.R, rg, -0.1f, 0.1f, stream);
    fill_random(data.weights.B, rg, -0.1f, 0.1f, stream);
    fill_random(data.x, rg, -1.f, 1.f, stream);
    fill_random(data.h0, rg, -1.f, 1.f, stream);
    fill_random(data.c0, rg, -1.f, 1.f, stream);
    return data;
}

const std::vector<std::string> lstm_seq_output_ids{"Y", "Ho", "Co"};

// Runs the network of make_lstm_seq_topology and returns its outputs Y, Ho and Co.
template <typename T>
std::vector<std::vector<float>> run_lstm_seq(network& network, const lstm_seq_data& data, data_types lengths_dt, const std::vector<T>& lengths) {
    auto& engine = network.get_engine();
    auto lengths_mem = engine.allocate_memory({ov::PartialShape{static_cast<int64_t>(lengths.size())}, lengths_dt, format::bfyx});
    set_values(lengths_mem, lengths);
    network.set_input_data("x", data.x);
    network.set_input_data("h0", data.h0);
    network.set_input_data("c0", data.c0);
    network.set_input_data("seq_lengths", lengths_mem);
    auto outputs = network.execute();
    std::vector<std::vector<float>> results;
    for (const auto& id : lstm_seq_output_ids) {
        mem_lock<float, mem_lock_type::read> ptr(outputs.at(id).get_memory(), network.get_stream());
        results.emplace_back(ptr.begin(), ptr.end());
    }
    return results;
}

// For outputs of the same kernels on the same data, which must be identical.
void expect_identical_outputs(const std::vector<std::vector<float>>& actual, const std::vector<std::vector<float>>& expected) {
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t o = 0; o < expected.size(); ++o) {
        ASSERT_EQ(actual[o].size(), expected[o].size());
        for (size_t i = 0; i < expected[o].size(); ++i) {
            ASSERT_EQ(actual[o][i], expected[o][i]) << lstm_seq_output_ids[o] << " at " << i;
        }
    }
}

// 393216 multiply-adds per time step
constexpr lstm_seq_dims opt_lstm_dims{4, 5, 64, 128};

using lstm_seq_opt_params = std::tuple<ov::op::RecurrentSequenceDirection, data_types>;

class lstm_seq_opt_gpu : public ::testing::TestWithParam<lstm_seq_opt_params> {
public:
    static std::string get_test_case_name(const ::testing::TestParamInfo<lstm_seq_opt_params>& info) {
        const auto& [direction, dt] = info.param;
        return std::string(direction == ov::op::RecurrentSequenceDirection::REVERSE ? "reverse_" : "forward_") + ov::element::Type(dt).get_type_name();
    }
};

// Sequence lengths above seq_length run all seq_length time steps. An i64 length above INT32_MAX must be clamped in
// its own type: cast to int first, 2^32 + 3 would become 3, and 2^31 and INT64_MAX would become negative, that is 0.
// The plugin passes only lengths equal to seq_length to lstm_seq, so this is reachable only at primitive level.
TEST_P(lstm_seq_opt_gpu, i64_lengths_above_int32_max_run_all_steps) {
    auto& engine = get_test_engine();
    if (!is_xe_lp(engine))
        GTEST_SKIP() << "ocl::lstm_seq::opt is used on Xe-LP only";
    const auto [direction, dt] = GetParam();
    const auto& d = opt_lstm_dims;
    const auto data = generate_lstm_seq_data(engine, d, dt);

    auto topology = make_lstm_seq_topology(d, dt, data_types::i64, data.weights, direction);
    network network(engine, topology, get_lstm_seq_config(engine));
    ASSERT_TRUE(is_opt_impl(network.get_primitive("lstm")->get_impl()));

    const auto expected = run_lstm_seq(network, data, data_types::i64, std::vector<int64_t>(d.batch, d.seq_length));
    ASSERT_TRUE(std::any_of(expected[1].begin(), expected[1].end(), [](float v) {
        return v != 0.f;
    })) << "the last hidden state must not be all zeros";
    const std::vector<int64_t> lengths{(int64_t{1} << 32) + 3, d.seq_length, int64_t{1} << 31, std::numeric_limits<int64_t>::max()};
    expect_identical_outputs(run_lstm_seq(network, data, data_types::i64, lengths), expected);
}

// The impl has its own serialization and its execute() sets the time step argument of the recurrence stage, so a
// network imported from the model cache must select it again and give the outputs of a freshly built network.
TEST_P(lstm_seq_opt_gpu, export_import_cached) {
    auto& engine = get_test_engine();
    if (!is_xe_lp(engine))
        GTEST_SKIP() << "ocl::lstm_seq::opt is used on Xe-LP only";
    const auto [direction, dt] = GetParam();
    const auto& d = opt_lstm_dims;
    const auto data = generate_lstm_seq_data(engine, d, dt);
    const std::vector<int32_t> lengths(d.batch, static_cast<int32_t>(d.seq_length));

    auto topology = make_lstm_seq_topology(d, dt, data_types::i32, data.weights, direction);
    const auto config = get_lstm_seq_config(engine);
    auto built = get_network(engine, topology, config, get_test_stream_ptr(), false);
    auto imported = get_network(engine, topology, config, get_test_stream_ptr(), true);
    ASSERT_TRUE(is_opt_impl(built->get_primitive("lstm")->get_impl()));
    ASSERT_TRUE(is_opt_impl(imported->get_primitive("lstm")->get_impl()));

    const auto expected = run_lstm_seq(*built, data, data_types::i32, lengths);
    ASSERT_TRUE(std::any_of(expected[1].begin(), expected[1].end(), [](float v) {
        return v != 0.f;
    })) << "the last hidden state must not be all zeros";
    expect_identical_outputs(run_lstm_seq(*imported, data, data_types::i32, lengths), expected);
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         lstm_seq_opt_gpu,
                         ::testing::Combine(::testing::Values(ov::op::RecurrentSequenceDirection::FORWARD,
                                                              ov::op::RecurrentSequenceDirection::REVERSE),
                                            ::testing::Values(data_types::f16, data_types::f32)),
                         lstm_seq_opt_gpu::get_test_case_name);

}  // namespace
