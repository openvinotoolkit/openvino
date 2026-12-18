// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "test_utils.h"

#include <intel_gpu/primitives/activation.hpp>
#include <intel_gpu/primitives/assign.hpp>
#include <intel_gpu/primitives/concatenation.hpp>
#include <intel_gpu/primitives/crop.hpp>
#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/dynamic_quantize.hpp>
#include <intel_gpu/primitives/eltwise.hpp>
#include <intel_gpu/primitives/fully_connected.hpp>
#include <intel_gpu/primitives/gated_residual.hpp>
#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/istft.hpp>
#include <intel_gpu/primitives/kv_cache.hpp>
#include <intel_gpu/primitives/moe_router_fused.hpp>
#include <intel_gpu/primitives/read_value.hpp>
#include <intel_gpu/primitives/reorder.hpp>
#include <intel_gpu/primitives/reshape.hpp>
#include <intel_gpu/primitives/softmax.hpp>
#include <intel_gpu/primitives/strided_slice.hpp>
#include <intel_gpu/primitives/stateless_kv.hpp>

#include "intel_gpu/plugin/output_memory_block.hpp"
#include "intel_gpu/plugin/remote_context.hpp"
#include "intel_gpu/plugin/variable_state.hpp"
#include "intel_gpu/primitives/gated_residual_caps.hpp"
#include "primitive_inst.h"
#include "primitive_inst_test_helper.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

using namespace cldnn;
using namespace ::tests;

namespace {

// Frozen prepare-skip keeps the prepared execution context of every executed node until its inputs change.
// These tests pin the expected behaviour: steady state skips prepare and stays bitwise equal to an eager
// (OV_GPU_DISABLE_FROZEN_PREPARE=1) reference network, while shape / buffer / variable changes re-prepare.
constexpr const char* disable_env = "OV_GPU_DISABLE_FROZEN_PREPARE";
constexpr const char* verify_env = "OV_GPU_FROZEN_VERIFY";

void set_env_var(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value)
        ::setenv(name, value, 1);
    else
        ::unsetenv(name);
#endif
}

// Sets an environment variable for the lifetime of the guard and restores the previous value afterwards.
// The variables are read in the network constructor, so the guard has to cover network construction.
class ScopedEnvVar {
public:
    ScopedEnvVar(const std::string& name, const char* value) : m_name(name) {
        if (const char* prev = std::getenv(m_name.c_str())) {
            m_prev = prev;
            m_had_prev = true;
        }
        set_env_var(m_name.c_str(), value);
    }

    ~ScopedEnvVar() { set_env_var(m_name.c_str(), m_had_prev ? m_prev.c_str() : nullptr); }

    ScopedEnvVar(const ScopedEnvVar&) = delete;
    ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;

private:
    std::string m_name;
    std::string m_prev;
    bool m_had_prev = false;
};

// Dump options disable the Frozen path, so the assertions below cannot be observed with them enabled.
bool has_debug_dump_env() {
    const auto getenv_flag = [](const char* name) {
        const char* value = std::getenv(name);
        return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
    };
    return getenv_flag("OV_GPU_DUMP_GRAPHS") ||
           getenv_flag("OV_GPU_DUMP_SOURCES") ||
           getenv_flag("OV_GPU_DUMP_RAW_KERNELS") ||
           getenv_flag("OV_GPU_DUMP_PROFILING_DATA_PATH") ||
           getenv_flag("OV_GPU_GRAPH_DUMP_PATH") ||
           getenv_flag("OV_GPU_DUMP_LAYER") ||
           getenv_flag("OV_GPU_AVERAGE_COUNTERS");
}

ExecutionConfig prepare_skip_config(QueueTypes queue_type = QueueTypes::in_order, bool enable_profiling = false) {
    auto config = get_test_default_config(get_test_engine());
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    if (queue_type == QueueTypes::out_of_order) {
        // oneDNN forces QueueTypes::in_order on IMMAD/XMX GPUs; it must be user-set to stay disabled.
        config.set_user_property(ov::intel_gpu::use_onednn(false));
    }
    config.set_property(ov::intel_gpu::queue_type(queue_type));
    config.set_property(ov::enable_profiling(enable_profiling));
    return config;
}

std::vector<float> make_values(size_t count, size_t iteration) {
    std::vector<float> values(count);
    for (size_t i = 0; i < count; ++i) {
        const float quantized = static_cast<float>((i + iteration * 37) % 101) * 0.5f - 25.f;
        values[i] = quantized + static_cast<float>(iteration) * 0.125f;
    }
    return values;
}

std::vector<float> read_output(network& net, const primitive_id& id) {
    net.get_stream().finish();
    auto output = net.get_output_memory(id);
    mem_lock<float, mem_lock_type::read> lock(output, net.get_stream());
    return std::vector<float>(lock.begin(), lock.end());
}

std::vector<float> read_output_f16(network& net, const primitive_id& id) {
    net.get_stream().finish();
    auto output = net.get_output_memory(id);
    mem_lock<ov::float16, mem_lock_type::read> lock(output, net.get_stream());
    std::vector<float> values(lock.size());
    for (size_t i = 0; i < values.size(); ++i)
        values[i] = static_cast<float>(lock[i]);
    return values;
}

void expect_bitwise_equal(const std::vector<float>& actual,
                          const std::vector<float>& expected,
                          const std::string& step) {
    ASSERT_EQ(actual.size(), expected.size()) << step;
    if (std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)) != 0) {
        size_t first_diff = 0;
        while (first_diff < actual.size() && std::memcmp(&actual[first_diff], &expected[first_diff], sizeof(float)) == 0) {
            ++first_diff;
        }
        FAIL() << "Frozen prepare-skip output is not bitwise equal to the eager reference: " << step
               << " (first diff at idx " << first_diff << ": actual=" << actual[first_diff]
               << " expected=" << expected[first_diff] << ")";
    }
}

// Copies new values into the buffer the network already holds, so the input buffer is kept and an
// unchanged shape can take the Frozen path.
void refill_input(network& net, const primitive_id& id, const std::vector<float>& values) {
    auto mem = net.get_primitive(id)->output_memory_ptr();
    ASSERT_NE(mem, nullptr);
    ASSERT_EQ(mem->get_layout().count(), values.size());
    mem_lock<float, mem_lock_type::write> lock(mem, net.get_stream());
    std::copy(values.begin(), values.end(), lock.begin());
}

// ---------------------------------------------------------------------------------------------------
// Steady state topology: input_layout -> fully_connected -> eltwise(bias) -> activation
// ---------------------------------------------------------------------------------------------------
constexpr int64_t hidden = 32;

topology make_static_fc_topology(float bias_value) {
    auto& engine = get_test_engine();
    auto weights_mem = engine.allocate_memory({{hidden, hidden}, data_types::f32, format::bfyx});
    std::vector<float> weights(weights_mem->get_layout().count());
    for (size_t i = 0; i < weights.size(); ++i)
        weights[i] = static_cast<float>((i % 17) + 1) * 0.01f;
    set_values(weights_mem, weights);

    auto bias_mem = engine.allocate_memory({{hidden}, data_types::f32, format::bfyx});
    set_values(bias_mem, std::vector<float>(hidden, bias_value));

    return topology(input_layout("input", layout{ov::PartialShape{-1, hidden}, data_types::f32, format::bfyx}),
                    data("weight", weights_mem),
                    data("bias_const", bias_mem),
                    fully_connected("fc", input_info("input"), "weight", "", 2),
                    eltwise("add_bias", input_info("fc"), input_info("bias_const"), eltwise_mode::sum),
                    activation("act", input_info("add_bias"), activation_func::relu));
}

// input_layout(dynamic rows) -> fully_connected(f32, non-compressed) -> activation.
// The f32 FC keeps primitive_inst::use_async_compilation() true, so switching to a shape it has not seen yet compiles the static impl in
// the background while the shape-agnostic one runs; activation(relu) is Frozen throughout.
topology make_async_compilation_fc_topology() {
    auto& engine = get_test_engine();
    auto weights_mem = engine.allocate_memory({{hidden, hidden}, data_types::f32, format::bfyx});
    std::vector<float> weights(weights_mem->get_layout().count());
    for (size_t i = 0; i < weights.size(); ++i)
        weights[i] = static_cast<float>((i % 13) + 1) * 0.01f;
    set_values(weights_mem, weights);

    return topology(input_layout("input", layout{ov::PartialShape{-1, hidden}, data_types::f32, format::bfyx}),
                    data("weight", weights_mem),
                    fully_connected("fc", input_info("input"), "weight", "", 2),
                    activation("act", input_info("fc"), activation_func::relu));
}

// input_layout(static shape) -> fully_connected -> eltwise(bias) -> eltwise(scale) -> activation.
// 'fc' consumes the network input and so is Live by construction, while 'add_bias' neither consumes the input
// directly nor produces a network output, so it is a Frozen node unrelated to the input rebind.
topology make_static_input_topology(float bias_value) {
    auto& engine = get_test_engine();
    auto weights_mem = engine.allocate_memory({{hidden, hidden}, data_types::f32, format::bfyx});
    std::vector<float> weights(weights_mem->get_layout().count());
    for (size_t i = 0; i < weights.size(); ++i)
        weights[i] = static_cast<float>((i % 17) + 1) * 0.01f;
    set_values(weights_mem, weights);

    auto bias_mem = engine.allocate_memory({{hidden}, data_types::f32, format::bfyx});
    set_values(bias_mem, std::vector<float>(hidden, bias_value));

    auto scale_mem = engine.allocate_memory({{hidden}, data_types::f32, format::bfyx});
    std::vector<float> scale(hidden);
    for (size_t i = 0; i < scale.size(); ++i)
        scale[i] = 1.f + static_cast<float>(i % 3) * 0.5f;
    set_values(scale_mem, scale);

    return topology(input_layout("input", layout{{1, hidden}, data_types::f32, format::bfyx}),
                    data("weight", weights_mem),
                    data("bias_const", bias_mem),
                    data("scale_const", scale_mem),
                    fully_connected("fc", input_info("input"), "weight", "", 2),
                    eltwise("add_bias", input_info("fc"), input_info("bias_const"), eltwise_mode::sum),
                    eltwise("scale", input_info("add_bias"), input_info("scale_const"), eltwise_mode::prod),
                    activation("act", input_info("scale"), activation_func::relu));
}

// input_layout -> fully_connected -> eltwise(bias) -> activation, with a dynamic feature dimension so that a
// Prefill (N x H) <-> Decode (1 x H) switch changes the shape of the whole cone.
topology make_dynamic_fc_topology() {
    auto& engine = get_test_engine();
    auto weights_mem = engine.allocate_memory({{hidden, hidden}, data_types::f32, format::bfyx});
    std::vector<float> weights(weights_mem->get_layout().count());
    for (size_t i = 0; i < weights.size(); ++i)
        weights[i] = (static_cast<float>(i * 37 % 23) / 23.f - 0.5f) * 0.02f;
    set_values(weights_mem, weights);

    auto bias_mem = engine.allocate_memory({{hidden}, data_types::f32, format::bfyx});
    set_values(bias_mem, std::vector<float>(hidden, 0.125f));

    return topology(input_layout("input", layout{ov::PartialShape{-1, -1}, data_types::f32, format::bfyx}),
                    data("weight", weights_mem),
                    data("bias_const", bias_mem),
                    fully_connected("fc", input_info("input"), "weight", "", 2),
                    eltwise("add_bias", input_info("fc"), input_info("bias_const"), eltwise_mode::sum),
                    activation("act", input_info("add_bias"), activation_func::relu));
}

// input_layout -> eltwise -> reshape(constant target shape) -> eltwise -> activation
// The constant-shape reshape aliases its input buffer (cbo) across dynamic batch shapes.
topology make_cbo_alias_topology() {
    auto& engine = get_test_engine();

    auto scale_mem = engine.allocate_memory({{1, 1, hidden}, data_types::f32, format::bfyx});
    std::vector<float> scale(hidden);
    for (size_t i = 0; i < scale.size(); ++i)
        scale[i] = 1.f + static_cast<float>(i % 5) * 0.25f;
    set_values(scale_mem, scale);

    auto shift_mem = engine.allocate_memory({{1, hidden}, data_types::f32, format::bfyx});
    set_values(shift_mem, std::vector<float>(hidden, 1.5f));

    return topology(input_layout("input", layout{ov::PartialShape{-1, 4, hidden}, data_types::f32, format::bfyx}),
                    data("scale_const", scale_mem),
                    data("shift_const", shift_mem),
                    eltwise("scale", input_info("input"), input_info("scale_const"), eltwise_mode::prod),
                    reshape("reshape", input_info("scale"), true, {-1, hidden}, ov::PartialShape{-1, hidden}),
                    eltwise("shift", input_info("reshape"), input_info("shift_const"), eltwise_mode::sum),
                    activation("act", input_info("shift"), activation_func::relu));
}

// read_value -> eltwise(+ input) -> eltwise(+ bias) -> activation -> assign & output.
// Each inference accumulates the input into the variable state and exposes the result.
const std::string state_var_id = "frozen_prepare_skip_state";

topology make_stateful_topology() {
    auto& engine = get_test_engine();
    const auto var_layout = layout{{1, hidden}, data_types::f32, format::bfyx};

    auto bias_mem = engine.allocate_memory({{1, hidden}, data_types::f32, format::bfyx});
    set_values(bias_mem, std::vector<float>(hidden, 0.25f));

    return topology(input_layout("input", var_layout),
                    input_layout("init", var_layout),
                    data("bias_const", bias_mem),
                    read_value("state", {input_info("init")}, state_var_id, {var_layout}),
                    eltwise("add_in", input_info("state"), input_info("input"), eltwise_mode::sum),
                    eltwise("add", input_info("add_in"), input_info("bias_const"), eltwise_mode::sum),
                    activation("act", input_info("add"), activation_func::relu),
                    assign("assign_state", {input_info("act")}, state_var_id, var_layout),
                    reorder("output", input_info("act"), format::bfyx, data_types::f32));
}

// ---------------------------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------------------------
TEST(frozen_prepare_skip_test, steady_state_skips_prepare_and_matches_eager_bitwise) {
    if (has_debug_dump_env())
        GTEST_SKIP() << "Dump options disable the Frozen prepare-skip path";

    auto& engine = get_test_engine();
    network::ptr eager;
    network::ptr frozen;
    {
        ScopedEnvVar disable(disable_env, "1");
        eager = std::make_shared<network>(engine, make_static_fc_topology(0.5f), prepare_skip_config());
    }
    {
        ScopedEnvVar disable(disable_env, "0");
        frozen = std::make_shared<network>(engine, make_static_fc_topology(0.5f), prepare_skip_config());
    }

    auto input_mem = engine.allocate_memory({{hidden, hidden}, data_types::f32, format::bfyx});
    set_values(input_mem, make_values(static_cast<size_t>(hidden) * hidden, 0));
    eager->set_input_data("input", input_mem);
    frozen->set_input_data("input", input_mem);

    constexpr size_t iterations = 4;
    for (size_t iter = 0; iter < iterations; ++iter) {
        if (iter > 0) {
            // Same buffer, new content: the input stays in place, so the Frozen path can be taken.
            const auto values = make_values(static_cast<size_t>(hidden) * hidden, iter);
            refill_input(*frozen, "input", values);
            refill_input(*eager, "input", values);
        }

        std::map<primitive_id, network_output> outputs;
        OV_ASSERT_NO_THROW(outputs = frozen->execute());
        OV_ASSERT_NO_THROW(eager->execute());

        expect_bitwise_equal(read_output(*frozen, "act"),
                             read_output(*eager, "act"),
                             "iteration " + std::to_string(iter));

        const std::string step = "iteration " + std::to_string(iter);
        if (iter == 0)
            EXPECT_EQ(frozen->get_last_frozen_prepare_skips(), 0u) << step << ": initial full prepare";
        else
            EXPECT_GT(frozen->get_last_frozen_prepare_skips(), 0u) << step;
        // The eager reference never takes the Frozen path.
        EXPECT_EQ(eager->get_last_frozen_prepare_skips(), 0u) << step;
    }
}

// The network starts without an input buffer. The first set_input_data() therefore rebinds the initial set_arguments() that could not
// bind the consumers, and the Frozen path must stay off for one execution: the consumers' argument state was never prepared.
TEST(frozen_prepare_skip_test, first_set_input_data_rebinds_and_disables_frozen) {
    if (has_debug_dump_env())
        GTEST_SKIP() << "Dump options disable the Frozen prepare-skip path";

    auto& engine = get_test_engine();
    network::ptr eager;
    network::ptr frozen;
    {
        ScopedEnvVar disable(disable_env, "1");
        eager = std::make_shared<network>(engine, make_static_fc_topology(0.5f), prepare_skip_config());
    }
    {
        ScopedEnvVar disable(disable_env, "0");
        frozen = std::make_shared<network>(engine, make_static_fc_topology(0.5f), prepare_skip_config());
    }
    // Nothing is bound yet, which is what makes was_unallocated true below.
    ASSERT_EQ(frozen->get_primitive("input")->output_memory_ptr(), nullptr);

    constexpr size_t input_count = static_cast<size_t>(hidden) * hidden;
    for (size_t iter = 0; iter < 3; ++iter) {
        const auto values = make_values(input_count, iter);
        if (iter == 0) {
            // A null -> non-null transition for both networks.
            ASSERT_EQ(eager->get_primitive("input")->output_memory_ptr(), nullptr);
            for (auto* net : {eager.get(), frozen.get()}) {
                auto mem = engine.allocate_memory({{hidden, hidden}, data_types::f32, format::bfyx});
                set_values(mem, values);
                net->set_input_data("input", mem);
            }
        } else {
            refill_input(*frozen, "input", values);
            refill_input(*eager, "input", values);
        }

        OV_ASSERT_NO_THROW(frozen->execute());
        OV_ASSERT_NO_THROW(eager->execute());
        expect_bitwise_equal(read_output(*frozen, "act"), read_output(*eager, "act"), "iteration " + std::to_string(iter));

        if (iter == 0) {
            // _reset_arguments and _force_full_prepare are both set by the first set_input_data().
            EXPECT_EQ(frozen->get_last_frozen_prepare_skips(), 0u) << "iteration 0: the first binding needs the full prepare";
        } else {
            EXPECT_GT(frozen->get_last_frozen_prepare_skips(), 0u) << "iteration " << iter << ": steady state skips prepare";
        }
        EXPECT_EQ(eager->get_last_frozen_prepare_skips(), 0u) << "iteration " << iter;
    }
}

// While use_async_compilation() is true the impl of the node may be swapped to the static one that the background compilation produced,
// so its prepared state is not stable across steady-state iterations and the node must never be Frozen. A new shape in the steady
// state exercises that path: the static impl still compiles in the background, so the dynamic one keeps running.
TEST(frozen_prepare_skip_test, async_compilation_node_is_not_frozen) {
    if (has_debug_dump_env())
        GTEST_SKIP() << "Dump options disable the Frozen prepare-skip path";

    auto& engine = get_test_engine();
    auto make_net = [&](bool eager) {
        network::ptr net;
        ScopedEnvVar disable(disable_env, eager ? "1" : "0");
        net = std::make_shared<network>(engine, make_async_compilation_fc_topology(), prepare_skip_config());
        return net;
    };
    auto frozen = make_net(false);
    auto eager = make_net(true);

    // Two iterations per row count: the first one takes a new shape (2, 3, 4 rows) and is bitwise compared against the eager reference,
    // the second one repeats that shape. Only at the repeated shape is the graph state steady, i.e. the activation behind the FC can be
    // Frozen at all: the new shape propagates a SHAPE_CHANGED input to it in the first iteration.
    constexpr size_t row_variants = 3;
    constexpr size_t iterations = row_variants * 2;
    for (size_t iter = 0; iter < iterations; ++iter) {
        const bool steady_state = (iter % 2) == 1;
        const int64_t rows = static_cast<int64_t>(2 + iter / 2);
        const size_t count = static_cast<size_t>(rows) * hidden;
        const auto values = make_values(count, iter);
        for (auto* net : {frozen.get(), eager.get()}) {
            auto existing = net->get_primitive("input")->output_memory_ptr();
            if (existing && existing->get_layout().count() == count) {
                refill_input(*net, "input", values);
            } else {
                auto mem = engine.allocate_memory({{rows, hidden}, data_types::f32, format::bfyx});
                set_values(mem, values);
                net->set_input_data("input", mem);
            }
        }

        // The async-compilation branch is what this test pins: skip it on any engine where the FC does not take it.
        if (!PrimitiveInstTestHelper::use_async_compilation(frozen->get_primitive("fc"))) {
            GTEST_SKIP() << "fully_connected does not use async compilation on this device/driver";
        }

        OV_ASSERT_NO_THROW(frozen->execute());
        OV_ASSERT_NO_THROW(eager->execute());
        const std::string step = "row count " + std::to_string(rows) + (steady_state ? ", steady state" : ", new shape");
        expect_bitwise_equal(read_output(*frozen, "act"), read_output(*eager, "act"), step);

        // The FC compiles its static impl in the background, so it must stay Live.
        EXPECT_FALSE(PrimitiveInstTestHelper::can_skip_prepare(frozen->get_primitive("fc")))
            << step << ": an async-compiled node must not be Frozen";
        EXPECT_EQ(eager->get_last_frozen_prepare_skips(), 0u) << step;
    }
}

TEST(frozen_prepare_skip_test, shape_change_invalidates_and_self_heals) {
    if (has_debug_dump_env())
        GTEST_SKIP() << "Dump options disable the Frozen prepare-skip path";

    auto& engine = get_test_engine();
    const auto make_net = [&](bool eager) {
        network::ptr net;
        ScopedEnvVar disable(disable_env, eager ? "1" : "0");
        net = std::make_shared<network>(engine, make_dynamic_fc_topology(), prepare_skip_config());
        return net;
    };
    auto frozen = make_net(false);
    auto eager = make_net(true);

    struct step_desc {
        int64_t len;  // sequence length: shape A = Prefill, shape B = Decode
        bool expect_skips;
        const char* name;
    };
    const std::vector<step_desc> steps = {
        {8, false, "step 0: shape A, initial full prepare"},
        {8, true, "step 1: shape A, steady state"},
        {1, false, "step 2: shape B invalidates the frozen cone"},
        {1, true, "step 3: shape B self-heals back to Frozen"},
        {8, false, "step 4: shape A invalidates again"},
        {8, true, "step 5: shape A self-heals back to Frozen"},
    };

    for (size_t step = 0; step < steps.size(); ++step) {
        const auto& desc = steps[step];
        const auto values = make_values(static_cast<size_t>(desc.len) * hidden, step);
        const bool same_shape_as_prev = step > 0 && steps[step - 1].len == desc.len;
        if (same_shape_as_prev) {
            refill_input(*frozen, "input", values);
            refill_input(*eager, "input", values);
        } else {
            for (auto* net : {frozen.get(), eager.get()}) {
                auto mem = engine.allocate_memory({{desc.len, hidden}, data_types::f32, format::bfyx});
                set_values(mem, values);
                net->set_input_data("input", mem);
            }
        }

        OV_ASSERT_NO_THROW(frozen->execute());
        OV_ASSERT_NO_THROW(eager->execute());

        const auto frozen_out = read_output(*frozen, "act");
        expect_bitwise_equal(frozen_out, read_output(*eager, "act"), desc.name);
        EXPECT_EQ(frozen_out.size(), static_cast<size_t>(desc.len) * hidden) << desc.name;

        if (desc.expect_skips)
            EXPECT_GT(frozen->get_last_frozen_prepare_skips(), 0u) << desc.name;
        else
            EXPECT_EQ(frozen->get_last_frozen_prepare_skips(), 0u) << desc.name;
        EXPECT_EQ(eager->get_last_frozen_prepare_skips(), 0u) << desc.name;
    }
}

TEST(frozen_prepare_skip_test, cbo_alias_chain_and_reshape_self_heals) {
    if (has_debug_dump_env())
        GTEST_SKIP() << "Dump options disable the Frozen prepare-skip path";

    ScopedEnvVar verify(verify_env, "1");

    auto& engine = get_test_engine();
    const auto make_net = [&](bool eager) {
        network::ptr net;
        ScopedEnvVar disable(disable_env, eager ? "1" : "0");
        net = std::make_shared<network>(engine, make_cbo_alias_topology(), prepare_skip_config());
        return net;
    };
    auto frozen = make_net(false);
    auto eager = make_net(true);

    const int64_t inner = 4 * hidden;
    struct step_desc {
        int64_t len;
        bool expect_skips;
        const char* name;
    };
    const std::vector<step_desc> steps = {
        {4, false, "shape A full prepare"},
        {4, true, "shape A steady state over the aliased reshape"},
        {1, false, "shape B invalidates reshape chain"},
        {1, true, "shape B steady state"},
        {4, false, "shape A again"},
        {4, true, "shape A steady state again"},
    };

    for (size_t step = 0; step < steps.size(); ++step) {
        const auto& desc = steps[step];
        const auto values = make_values(static_cast<size_t>(desc.len) * inner, step + 3);
        const bool same_shape_as_prev = step > 0 && steps[step - 1].len == desc.len;
        if (same_shape_as_prev) {
            refill_input(*frozen, "input", values);
            refill_input(*eager, "input", values);
        } else {
            for (auto* net : {frozen.get(), eager.get()}) {
                auto mem = engine.allocate_memory({{desc.len, 4, hidden}, data_types::f32, format::bfyx});
                set_values(mem, values);
                net->set_input_data("input", mem);
            }
        }

        OV_ASSERT_NO_THROW(frozen->execute());
        OV_ASSERT_NO_THROW(eager->execute());

        const auto frozen_out = read_output(*frozen, "act");
        expect_bitwise_equal(frozen_out, read_output(*eager, "act"), desc.name);
        EXPECT_EQ(frozen_out.size(), static_cast<size_t>(desc.len) * inner) << desc.name;

        if (desc.expect_skips)
            EXPECT_GT(frozen->get_last_frozen_prepare_skips(), 0u) << desc.name;
        else
            EXPECT_EQ(frozen->get_last_frozen_prepare_skips(), 0u) << desc.name;
    }
}

TEST(frozen_prepare_skip_test, frozen_verify_mode_zero_diff) {
    if (has_debug_dump_env())
        GTEST_SKIP() << "Dump options disable the Frozen prepare-skip path";

    ScopedEnvVar verify(verify_env, "1");

    auto& engine = get_test_engine();
    const auto make_net = [&](bool eager, bool profiling) {
        network::ptr net;
        ScopedEnvVar disable(disable_env, eager ? "1" : "0");
        net = std::make_shared<network>(engine, make_dynamic_fc_topology(), prepare_skip_config(QueueTypes::in_order, profiling));
        return net;
    };
    auto frozen = make_net(false, false);
    auto eager = make_net(true, false);
    // Cross-check against an eager network with a different execution path (profiling events).
    auto eager_profiling = make_net(true, true);

    const auto set_new_input = [&](network& net, int64_t len, const std::vector<float>& values) {
        auto mem = engine.allocate_memory({{len, hidden}, data_types::f32, format::bfyx});
        set_values(mem, values);
        net.set_input_data("input", mem);
    };

    const auto run_all = [&](const std::string& step) {
        OV_ASSERT_NO_THROW(frozen->execute());
        OV_ASSERT_NO_THROW(eager->execute());
        OV_ASSERT_NO_THROW(eager_profiling->execute());
        const auto reference = read_output(*eager, "act");
        expect_bitwise_equal(read_output(*frozen, "act"), reference, step);
        // Profiling only adds events, the numbers must not change.
        expect_bitwise_equal(read_output(*eager_profiling, "act"), reference, step);
    };

    // Step 0: shape A, initial full prepare.
    const auto values_a = make_values(static_cast<size_t>(hidden) * hidden, 11);
    for (auto* net : {frozen.get(), eager.get(), eager_profiling.get()})
        set_new_input(*net, hidden, values_a);
    run_all("initial full prepare");
    EXPECT_EQ(frozen->get_last_frozen_prepare_skips(), 0u);

    // Step 1: steady state on the same buffer.
    for (auto* net : {frozen.get(), eager.get(), eager_profiling.get()})
        refill_input(*net, "input", make_values(static_cast<size_t>(hidden) * hidden, 12));
    run_all("steady state after initial prepare");
    EXPECT_GT(frozen->get_last_frozen_prepare_skips(), 0u);

    // Step 2: shape switch.
    for (auto* net : {frozen.get(), eager.get(), eager_profiling.get()})
        set_new_input(*net, 1, make_values(hidden, 13));
    run_all("shape switch");
    EXPECT_EQ(frozen->get_last_frozen_prepare_skips(), 0u);

    // Step 3: external buffer rebind with the same shape - localized MEMORY_CHANGED only re-prepares
    // the direct consumer ('fc'), while downstream nodes ('add_bias') whose own input buffer/shape
    // did not change remain Frozen under OV_GPU_FROZEN_VERIFY=1.
    for (auto* net : {frozen.get(), eager.get(), eager_profiling.get()})
        set_new_input(*net, 1, make_values(hidden, 14));
    run_all("external buffer rebind");
    EXPECT_GT(frozen->get_last_frozen_prepare_skips(), 0u);

    // Step 4: steady state after the rebind - full Frozen skip count restored.
    for (auto* net : {frozen.get(), eager.get(), eager_profiling.get()})
        refill_input(*net, "input", make_values(hidden, 15));
    run_all("steady state after rebind");
    EXPECT_GT(frozen->get_last_frozen_prepare_skips(), 0u);
}

TEST(frozen_prepare_skip_test, localized_input_rebind_preserves_unrelated_frozen_branch) {
    if (has_debug_dump_env())
        GTEST_SKIP() << "Dump options disable the Frozen prepare-skip path";

    ScopedEnvVar verify(verify_env, "1");

    auto& engine = get_test_engine();
    auto weights_mem = engine.allocate_memory({{hidden, hidden}, data_types::f32, format::bfyx});
    std::vector<float> weights(weights_mem->get_layout().count());
    for (size_t i = 0; i < weights.size(); ++i)
        weights[i] = (static_cast<float>(i * 13 % 19) / 19.f - 0.5f) * 0.02f;
    set_values(weights_mem, weights);

    auto bias_mem = engine.allocate_memory({{hidden}, data_types::f32, format::bfyx});
    set_values(bias_mem, std::vector<float>(hidden, 0.25f));

    // Two independent input branches merged at output:
    //   branch A (steady): input_a -> fc_a -> add_a -> merge (output)
    //   branch B (rebound every step): input_b -> act_b -> merge (output)
    auto make_two_branch_topology = [&]() {
        return topology(input_layout("input_a", layout{ov::PartialShape{-1, hidden}, data_types::f32, format::bfyx}),
                        input_layout("input_b", layout{ov::PartialShape{-1, hidden}, data_types::f32, format::bfyx}),
                        data("weight", weights_mem),
                        data("bias_const", bias_mem),
                        fully_connected("fc_a", input_info("input_a"), "weight", "", 2),
                        eltwise("add_a", input_info("fc_a"), input_info("bias_const"), eltwise_mode::sum),
                        activation("act_b", input_info("input_b"), activation_func::relu),
                        eltwise("merge", input_info("add_a"), input_info("act_b"), eltwise_mode::sum));
    };

    network::ptr frozen;
    network::ptr eager;
    {
        ScopedEnvVar disable(disable_env, "0");
        frozen = std::make_shared<network>(engine, make_two_branch_topology(), prepare_skip_config());
    }
    {
        ScopedEnvVar disable(disable_env, "1");
        eager = std::make_shared<network>(engine, make_two_branch_topology(), prepare_skip_config());
    }

    auto mem_a = engine.allocate_memory({{1, hidden}, data_types::f32, format::bfyx});
    auto mem_b0 = engine.allocate_memory({{1, hidden}, data_types::f32, format::bfyx});
    set_values(mem_a, make_values(hidden, 1));
    set_values(mem_b0, make_values(hidden, 2));
    for (auto* net : {frozen.get(), eager.get()}) {
        net->set_input_data("input_a", mem_a);
        net->set_input_data("input_b", mem_b0);
    }

    // Step 0: initial full prepare.
    OV_ASSERT_NO_THROW(frozen->execute());
    OV_ASSERT_NO_THROW(eager->execute());
    expect_bitwise_equal(read_output(*frozen, "merge"), read_output(*eager, "merge"), "two-branch step 0");
    EXPECT_EQ(frozen->get_last_frozen_prepare_skips(), 0u);

    // Steps 1..3: rebind ONLY input_b to a brand-new buffer every step (mimicking attention_mask rebind);
    // input_a's branch (fc_a, add_a) must stay Frozen while act_b re-prepares with the new buffer.
    for (size_t iter = 1; iter <= 3; ++iter) {
        const auto vals_a = make_values(hidden, 10 + iter);
        refill_input(*frozen, "input_a", vals_a);
        refill_input(*eager, "input_a", vals_a);

        const auto vals_b = make_values(hidden, 20 + iter);
        for (auto* net : {frozen.get(), eager.get()}) {
            auto fresh_b = engine.allocate_memory({{1, hidden}, data_types::f32, format::bfyx});
            set_values(fresh_b, vals_b);
            net->set_input_data("input_b", fresh_b);
        }

        OV_ASSERT_NO_THROW(frozen->execute());
        OV_ASSERT_NO_THROW(eager->execute());
        expect_bitwise_equal(read_output(*frozen, "merge"), read_output(*eager, "merge"), "two-branch step " + std::to_string(iter));
        EXPECT_GT(frozen->get_last_frozen_prepare_skips(), 0u) << "unrelated branch must remain Frozen on step " << iter;
    }
}

TEST(frozen_prepare_skip_test, out_of_order_queue_and_profiling_disable_frozen) {
    if (has_debug_dump_env())
        GTEST_SKIP() << "Dump options disable the Frozen prepare-skip path";

    auto& engine = get_test_engine();
    struct variant {
        QueueTypes queue_type;
        bool profiling;
        const char* name;
    };
    const std::vector<variant> variants = {
        {QueueTypes::out_of_order, false, "out-of-order queue"},
        {QueueTypes::in_order, true, "profiling enabled"},
    };

    for (const auto& v : variants) {
        // The networks of a previous variant must be gone before the next one is built.
        const auto make_net = [&](bool eager, const ExecutionConfig& config) {
            network::ptr net;
            ScopedEnvVar disable(disable_env, eager ? "1" : "0");
            net = std::make_shared<network>(engine, make_static_fc_topology(0.5f), config);
            return net;
        };
        const auto config = prepare_skip_config(v.queue_type, v.profiling);
        auto frozen = make_net(false, config);
        auto eager = make_net(true, config);
        ASSERT_EQ(frozen->get_stream().get_queue_type(), v.queue_type) << v.name;

        auto input_mem = engine.allocate_memory({{hidden, hidden}, data_types::f32, format::bfyx});
        set_values(input_mem, make_values(static_cast<size_t>(hidden) * hidden, 0));
        frozen->set_input_data("input", input_mem);
        eager->set_input_data("input", input_mem);

        for (size_t iter = 0; iter < 4; ++iter) {
            if (iter > 0) {
                const auto values = make_values(static_cast<size_t>(hidden) * hidden, iter);
                refill_input(*frozen, "input", values);
                refill_input(*eager, "input", values);
            }
            OV_ASSERT_NO_THROW(frozen->execute());
            OV_ASSERT_NO_THROW(eager->execute());

            const std::string step = std::string(v.name) + ", iteration " + std::to_string(iter);
            expect_bitwise_equal(read_output(*frozen, "act"), read_output(*eager, "act"), step);
            EXPECT_EQ(frozen->get_last_frozen_prepare_skips(), 0u) << step;
        }
    }
}

TEST(frozen_prepare_skip_test, stateful_reset_state_with_frozen_verify) {
    if (has_debug_dump_env())
        GTEST_SKIP() << "Dump options disable the Frozen prepare-skip path";

    ScopedEnvVar verify(verify_env, "1");

    auto& engine = get_test_engine();
    auto context = std::make_shared<ov::intel_gpu::RemoteContextImpl>("GPU",
                                                                      std::vector<cldnn::device::ptr>{engine.get_device()});
    const auto var_layout = layout{{1, hidden}, data_types::f32, format::bfyx};

    const auto make_net = [&](bool eager) {
        network::ptr net;
        ScopedEnvVar disable(disable_env, eager ? "1" : "0");
        net = std::make_shared<network>(engine, make_stateful_topology(), prepare_skip_config());
        auto variable = std::make_shared<ov::intel_gpu::VariableState>(ov::intel_gpu::VariableStateInfo{state_var_id, var_layout},
                                                                     context,
                                                                     net->get_shape_predictor());
        net->set_variable(state_var_id, variable);
        return net;
    };
    auto frozen = make_net(false);
    auto eager = make_net(true);

    auto init_mem = engine.allocate_memory(var_layout);
    set_values(init_mem, std::vector<float>(hidden, 0.f));
    auto input_mem = engine.allocate_memory(var_layout);
    set_values(input_mem, make_values(hidden, 0));
    for (auto* net : {frozen.get(), eager.get()}) {
        net->set_input_data("init", init_mem);
        net->set_input_data("input", input_mem);
    }

    const auto run_step = [&](const std::string& step, bool expect_skips) {
        OV_ASSERT_NO_THROW(frozen->execute());
        OV_ASSERT_NO_THROW(eager->execute());
        expect_bitwise_equal(read_output(*frozen, "output"), read_output(*eager, "output"), step);
        if (expect_skips)
            EXPECT_GT(frozen->get_last_frozen_prepare_skips(), 0u) << step;
        else
            EXPECT_EQ(frozen->get_last_frozen_prepare_skips(), 0u) << step;
    };

    const auto refill_both = [&](size_t step) {
        const auto values = make_values(hidden, step);
        refill_input(*frozen, "input", values);
        refill_input(*eager, "input", values);
    };

    // Step 0: initial full prepare, the variable is loaded and updated by the network itself.
    run_step("initial state", false);
    // Steps 1..2: steady state reads the variable assigned by the previous inference.
    for (size_t step = 1; step <= 2; ++step) {
        refill_both(step);
        run_step("steady state " + std::to_string(step), true);
    }

    // Step 3: reset the variable through the state object; both networks must agree afterwards
    // under OV_GPU_FROZEN_VERIFY=1.
    for (auto* net : {frozen.get(), eager.get()})
        OV_ASSERT_NO_THROW(net->get_variables().at(state_var_id)->reset());
    OV_ASSERT_NO_THROW(frozen->execute());
    OV_ASSERT_NO_THROW(eager->execute());
    expect_bitwise_equal(read_output(*frozen, "output"), read_output(*eager, "output"), "after variable reset");

    // Steps 4..6: keep running, the network must self-heal back into the Frozen path.
    for (size_t step = 3; step <= 5; ++step) {
        refill_both(step + 10);
        run_step("steady state after reset " + std::to_string(step), true);
    }
}

// A brand-new input buffer on a static-shape topology: the input consumer ('fc') always has has_mutable_input() == true,
// while the downstream Frozen node ('add_bias') is unrelated to the input buffer and must stay Frozen.
TEST(frozen_prepare_skip_test, static_input_rebind_matches_eager_bitwise) {
    if (has_debug_dump_env())
        GTEST_SKIP() << "Dump options disable the Frozen prepare-skip path";

    ScopedEnvVar verify(verify_env, "1");

    auto& engine = get_test_engine();
    const auto make_net = [&](bool eager) {
        network::ptr net;
        ScopedEnvVar disable(disable_env, eager ? "1" : "0");
        net = std::make_shared<network>(engine, make_static_input_topology(0.5f), prepare_skip_config());
        return net;
    };
    auto frozen = make_net(false);
    auto eager = make_net(true);

    constexpr size_t count = static_cast<size_t>(hidden);
    auto input_mem = engine.allocate_memory({{1, hidden}, data_types::f32, format::bfyx});
    set_values(input_mem, make_values(count, 0));
    frozen->set_input_data("input", input_mem);
    eager->set_input_data("input", input_mem);

    const auto run_step = [&](const std::string& step) {
        OV_ASSERT_NO_THROW(frozen->execute());
        OV_ASSERT_NO_THROW(eager->execute());
        const auto frozen_out = read_output(*frozen, "act");
        expect_bitwise_equal(frozen_out, read_output(*eager, "act"), step);
        EXPECT_EQ(frozen_out.size(), static_cast<size_t>(hidden)) << step;
    };

    // Step 0: initial full prepare.
    run_step("step 0: initial full prepare");
    EXPECT_EQ(frozen->get_last_frozen_prepare_skips(), 0u) << "step 0: initial full prepare";

    // Step 1: steady state on the same buffer.
    refill_input(*frozen, "input", make_values(count, 1));
    refill_input(*eager, "input", make_values(count, 1));
    run_step("step 1: steady state");
    EXPECT_GT(frozen->get_last_frozen_prepare_skips(), 0u) << "step 1: steady state";

    // Step 2: brand-new input buffer with different values. 'fc' is re-prepared as a mutable-input consumer,
    // 'add_bias' and the nodes below it keep their prepared state.
    for (auto* net : {frozen.get(), eager.get()}) {
        auto fresh = engine.allocate_memory({{1, hidden}, data_types::f32, format::bfyx});
        set_values(fresh, make_values(count, 2));
        net->set_input_data("input", fresh);
    }
    run_step("step 2: new input buffer");
    EXPECT_GT(frozen->get_last_frozen_prepare_skips(), 0u) << "step 2: unrelated downstream node must remain Frozen";

    // Step 3: same buffer again, the whole cone is Frozen again.
    refill_input(*frozen, "input", make_values(count, 3));
    refill_input(*eager, "input", make_values(count, 3));
    run_step("step 3: steady state after the rebind");
    EXPECT_GT(frozen->get_last_frozen_prepare_skips(), 0u) << "step 3: steady state after the rebind";
}

// Re-binding the network output buffer invalidates the replay recording, so the next execution is a full prepare,
// and the one after it falls back into the Frozen path.
TEST(frozen_prepare_skip_test, output_memory_rebind_invalidates_and_self_heals) {
    if (has_debug_dump_env())
        GTEST_SKIP() << "Dump options disable the Frozen prepare-skip path";

    ScopedEnvVar verify(verify_env, "1");

    auto& engine = get_test_engine();
    const auto make_net = [&](bool eager) {
        network::ptr net;
        ScopedEnvVar disable(disable_env, eager ? "1" : "0");
        net = std::make_shared<network>(engine, make_static_fc_topology(0.5f), prepare_skip_config());
        return net;
    };
    auto frozen = make_net(false);
    auto eager = make_net(true);

    constexpr size_t count = static_cast<size_t>(hidden);
    auto input_mem = engine.allocate_memory({{1, hidden}, data_types::f32, format::bfyx});
    set_values(input_mem, make_values(count, 0));
    frozen->set_input_data("input", input_mem);
    eager->set_input_data("input", input_mem);

    const auto run_step = [&](const std::string& step, bool expect_skips) {
        OV_ASSERT_NO_THROW(frozen->execute());
        OV_ASSERT_NO_THROW(eager->execute());
        expect_bitwise_equal(read_output(*frozen, "act"), read_output(*eager, "act"), step);
        if (expect_skips)
            EXPECT_GT(frozen->get_last_frozen_prepare_skips(), 0u) << step;
        else
            EXPECT_EQ(frozen->get_last_frozen_prepare_skips(), 0u) << step;
    };

    // Step 0: initial full prepare.
    run_step("step 0: initial full prepare", false);

    // Step 1: steady state.
    refill_input(*frozen, "input", make_values(count, 1));
    refill_input(*eager, "input", make_values(count, 1));
    run_step("step 1: steady state", true);

    // Step 2: new output buffer with the layout the graph produces - every node is re-prepared.
    for (auto* net : {frozen.get(), eager.get()}) {
        auto new_out = engine.allocate_memory({{1, hidden}, data_types::f32, format::bfyx});
        {
            mem_lock<float, mem_lock_type::write> lock(new_out, net->get_stream());
            std::fill(lock.begin(), lock.end(), 0.f);
        }
        net->set_output_memory("act", new_out);
    }
    run_step("step 2: output buffer rebind", false);

    // Step 3: same input buffer again, the network self-heals into the Frozen path.
    refill_input(*frozen, "input", make_values(count, 2));
    refill_input(*eager, "input", make_values(count, 2));
    run_step("step 3: steady state after the output rebind", true);
}

// An exception thrown by prepare_primitive() (here: an FC feature dimension that does not match the weight) forces a
// full prepare on the retry. The input flags produced before the exception are not discarded, so the retry is correct.
TEST(frozen_prepare_skip_test, exception_forces_full_prepare_and_recovers_on_retry) {
    if (has_debug_dump_env())
        GTEST_SKIP() << "Dump options disable the Frozen prepare-skip path";

    ScopedEnvVar verify(verify_env, "1");

    auto& engine = get_test_engine();
    const auto make_net = [&](bool eager) {
        network::ptr net;
        ScopedEnvVar disable(disable_env, eager ? "1" : "0");
        net = std::make_shared<network>(engine, make_dynamic_fc_topology(), prepare_skip_config());
        return net;
    };
    auto frozen = make_net(false);
    auto eager = make_net(true);

    const auto set_new_input = [&](network& net, int64_t len, size_t iteration) {
        auto mem = engine.allocate_memory({{len, hidden}, data_types::f32, format::bfyx});
        set_values(mem, make_values(static_cast<size_t>(len) * hidden, iteration));
        net.set_input_data("input", mem);
    };
    const auto refill_both = [&](size_t iteration) {
        const auto values = make_values(static_cast<size_t>(4) * hidden, iteration);
        refill_input(*frozen, "input", values);
        refill_input(*eager, "input", values);
    };

    // Step 0: valid decode shape, initial full prepare.
    for (auto* net : {frozen.get(), eager.get()})
        set_new_input(*net, 1, 0);
    OV_ASSERT_NO_THROW(frozen->execute());
    OV_ASSERT_NO_THROW(eager->execute());
    expect_bitwise_equal(read_output(*frozen, "act"), read_output(*eager, "act"), "step 0: initial full prepare");
    EXPECT_EQ(frozen->get_last_frozen_prepare_skips(), 0u) << "step 0: initial full prepare";

    // Step 1: valid decode shape, steady state.
    refill_input(*frozen, "input", make_values(hidden, 1));
    refill_input(*eager, "input", make_values(hidden, 1));
    OV_ASSERT_NO_THROW(frozen->execute());
    OV_ASSERT_NO_THROW(eager->execute());
    expect_bitwise_equal(read_output(*frozen, "act"), read_output(*eager, "act"), "step 1: steady state");
    EXPECT_GT(frozen->get_last_frozen_prepare_skips(), 0u) << "step 1: steady state";

    // Step 2: FC rejects a feature dimension that does not match its {hidden, hidden} weight.
    {
        auto bad_mem = engine.allocate_memory({{1, hidden + 1}, data_types::f32, format::bfyx});
        set_values(bad_mem, make_values(static_cast<size_t>(hidden + 1), 2));
        frozen->set_input_data("input", bad_mem);
    }
    EXPECT_ANY_THROW(frozen->execute()) << "step 2: the invalid feature dimension must throw";

    // Step 3: retry with another valid shape - the forced full prepare runs and the result must match eager.
    for (auto* net : {frozen.get(), eager.get()})
        set_new_input(*net, 4, 3);
    OV_ASSERT_NO_THROW(frozen->execute());
    OV_ASSERT_NO_THROW(eager->execute());
    expect_bitwise_equal(read_output(*frozen, "act"), read_output(*eager, "act"), "step 3: retry after the exception");
    EXPECT_EQ(frozen->get_last_frozen_prepare_skips(), 0u) << "step 3: full prepare forced after the exception";
    EXPECT_EQ(eager->get_last_frozen_prepare_skips(), 0u) << "step 3: full prepare forced after the exception";

    // Step 4: steady state on the retried shape, the Frozen path self-heals.
    refill_both(4);
    OV_ASSERT_NO_THROW(frozen->execute());
    OV_ASSERT_NO_THROW(eager->execute());
    expect_bitwise_equal(read_output(*frozen, "act"), read_output(*eager, "act"), "step 4: steady state after retry");
    EXPECT_GT(frozen->get_last_frozen_prepare_skips(), 0u) << "step 4: steady state after retry";
}

// input_layout -> eltwise -> strided_slice(constant begin/end/strides) -> eltwise -> activation.
// The slice range is in the impl parameters, so the slice itself is Frozen in steady state and re-prepared on a shape change.
topology make_strided_slice_topology() {
    auto& engine = get_test_engine();

    auto shift_mem = engine.allocate_memory({{1, 1, hidden}, data_types::f32, format::bfyx});
    set_values(shift_mem, std::vector<float>(hidden, 1.5f));

    const auto slice_out_size = ov::Shape{1, 1, hidden};

    return topology(input_layout("input", layout{ov::PartialShape{-1, 4, hidden}, data_types::f32, format::bfyx}),
                    data("shift_const", shift_mem),
                    eltwise("scale", input_info("input"), input_info("shift_const"), eltwise_mode::sum),
                    strided_slice("slice", input_info("scale"), {0, 0, 0}, {1, 1, hidden}, {1, 1, 1}, {}, {}, {}, {}, {}, slice_out_size),
                    eltwise("bias", input_info("slice"), input_info("shift_const"), eltwise_mode::sum),
                    activation("act", input_info("bias"), activation_func::relu));
}

// input_layout -> pre_act -> dynamic_quantize -> compressed fully_connected -> out_act.
// dynamic_quantize is skipped in place (cbo) once the token count is within the dynamic quantization threshold,
// and executes real i8 quantization when a larger prefill batch exceeds the threshold.
constexpr int64_t dyn_quan_tokens_k = 64;
constexpr size_t dyn_quan_threshold = 8;

topology make_dynamic_quantize_topology() {
    auto& engine = get_test_engine();

    auto weights_mem = engine.allocate_memory({{hidden, dyn_quan_tokens_k}, data_types::i8, format::bfyx});
    std::vector<int8_t> weights(weights_mem->get_layout().count());
    for (size_t i = 0; i < weights.size(); ++i)
        weights[i] = static_cast<int8_t>((static_cast<int>(i * 11 % 13) - 6) * 4);
    set_values(weights_mem, weights);

    auto scale_mem = engine.allocate_memory({{hidden, 1}, data_types::f16, format::bfyx});
    set_values(scale_mem, std::vector<ov::float16>(hidden, ov::float16(0.05f)));

    ov::op::internal::DynamicQuantize::Attributes dq_config;
    dq_config.quantization_type = ov::op::internal::DynamicQuantize::QuantizationType::Symmetric;
    dq_config.quantization_dt = ov::element::i8;
    dq_config.scale_dt = ov::element::f16;
    dq_config.group_sizes = {1, static_cast<uint64_t>(dyn_quan_tokens_k)};  // per-token quantization

    auto fc_prim = fully_connected("fc",
                                   input_info("dyn_quan", 0),
                                   "weight",
                                   "",
                                   "w_scale",
                                   "",
                                   input_info("dyn_quan", 1),
                                   input_info("", 0),
                                   input_info("", 0),
                                   data_types::f16,
                                   2,
                                   2);

    return topology(input_layout("input", layout{ov::PartialShape{-1, dyn_quan_tokens_k}, data_types::f16, format::bfyx}),
                    data("weight", weights_mem),
                    data("w_scale", scale_mem),
                    activation("pre_act", input_info("input"), activation_func::relu),
                    dynamic_quantize("dyn_quan", input_info("pre_act"), dq_config, 2),
                    fc_prim,
                    reorder("out", input_info("fc"), format::bfyx, data_types::f32));
}

// input_layout -> pre_act -> reshape(attribute target shape, no dynamic padding) -> out_act.
// pre_act insulates reshape from S1 (mutable input) and out_act avoids the replayed runtime-skip users (cbo reorder user).
topology make_attr_reshape_topology() {
    return topology(input_layout("input", layout{ov::PartialShape{-1, 4, hidden}, data_types::f32, format::bfyx}),
                    activation("pre_act", input_info("input"), activation_func::relu),
                    reshape("reshape", input_info("pre_act"), false, {1, -1}, ov::PartialShape{1, -1}),
                    activation("out", input_info("reshape"), activation_func::relu));
}

// input_layout([?, 16]) -> strided_slice(fixed [0:1]) -> activation([1, 16]) -> out_act.
// slice reads input_layout directly (mutable input -> always Live) and outputs fixed [1, 16] regardless of batch.
// When batch grows, slice sets SHAPE_CHANGED with unchanged output layout [1, 16], so act stays Frozen on that step.
constexpr int64_t same_layout_features = 16;

topology make_same_layout_topology() {
    return topology(input_layout("input", layout{ov::PartialShape{-1, same_layout_features}, data_types::f32, format::bfyx}),
                    strided_slice("slice",
                                  input_info("input"),
                                  {0, 0},
                                  {1, same_layout_features},
                                  {1, 1},
                                  {},
                                  {},
                                  {},
                                  {},
                                  {},
                                  ov::Shape{1, same_layout_features}),
                    activation("act", input_info("slice"), activation_func::relu),
                    activation("out", input_info("act"), activation_func::abs));
}

TEST(frozen_prepare_skip_test, strided_slice_steady_state_skips_and_self_heals) {
    if (has_debug_dump_env())
        GTEST_SKIP() << "Dump options disable the Frozen prepare-skip path";

    ScopedEnvVar verify(verify_env, "1");

    auto& engine = get_test_engine();
    const auto make_net = [&](bool eager) {
        network::ptr net;
        ScopedEnvVar disable(disable_env, eager ? "1" : "0");
        net = std::make_shared<network>(engine, make_strided_slice_topology(), prepare_skip_config());
        return net;
    };
    auto frozen = make_net(false);
    auto eager = make_net(true);
    EXPECT_TRUE(frozen->get_primitive("slice")->supports_prepare_skip());

    struct step_desc {
        int64_t len;
        bool expect_steady;
        const char* name;
    };
    const std::vector<step_desc> steps = {
        {4, false, "shape A full prepare"},
        {4, true, "shape A steady state"},
        {1, false, "shape B invalidates the slice"},
        {1, true, "shape B steady state"},
        {4, false, "shape A again invalidates the slice"},
        {4, true, "shape A steady state again"},
    };

    for (size_t step = 0; step < steps.size(); ++step) {
        const auto& desc = steps[step];
        const auto values = make_values(static_cast<size_t>(desc.len) * 4 * hidden, step + 5);
        const bool same_shape_as_prev = step > 0 && steps[step - 1].len == desc.len;
        if (same_shape_as_prev) {
            refill_input(*frozen, "input", values);
            refill_input(*eager, "input", values);
        } else {
            for (auto* net : {frozen.get(), eager.get()}) {
                auto mem = engine.allocate_memory({{desc.len, 4, hidden}, data_types::f32, format::bfyx});
                set_values(mem, values);
                net->set_input_data("input", mem);
            }
        }

        if (desc.expect_steady) {
            EXPECT_TRUE(frozen->get_primitive("slice")->can_skip_prepare()) << desc.name << ": slice ready to skip";
        }

        OV_ASSERT_NO_THROW(frozen->execute());
        OV_ASSERT_NO_THROW(eager->execute());

        const auto frozen_out = read_output(*frozen, "act");
        expect_bitwise_equal(frozen_out, read_output(*eager, "act"), desc.name);
        EXPECT_EQ(frozen_out.size(), static_cast<size_t>(hidden)) << desc.name;

        // After every completed execute() (both full-prepare self-heal and steady skip), slice must be ready to skip on the next steady step.
        EXPECT_TRUE(frozen->get_primitive("slice")->can_skip_prepare()) << desc.name << ": slice is frozen-ready after execution";
        if (desc.expect_steady) {
            EXPECT_GT(frozen->get_last_frozen_prepare_skips(), 0u) << desc.name;
        }
        EXPECT_EQ(eager->get_last_frozen_prepare_skips(), 0u) << desc.name;
    }
}

TEST(frozen_prepare_skip_test, dynamic_quantize_toggles_between_frozen_and_live) {
    if (has_debug_dump_env())
        GTEST_SKIP() << "Dump options disable the Frozen prepare-skip path";
    if (!get_test_engine().get_device_info().supports_immad)
        GTEST_SKIP() << "Dynamic quantization of a fully connected activation requires the IMAD engine";

    ScopedEnvVar verify(verify_env, "1");

    auto& engine = get_test_engine();
    const auto make_config = []() {
        auto config = prepare_skip_config();
        // Decode (1 token) is within the threshold, so dynamic_quantize passes its input through (cbo=true -> Frozen);
        // a 32-token prefill exceeds it and executes real quantization (cbo=false -> Live).
        config.set_property(ov::intel_gpu::dynamic_quantization_threshold(dyn_quan_threshold));
        config.set_user_property(ov::hint::dynamic_quantization_group_size(static_cast<uint64_t>(dyn_quan_tokens_k)));
        return config;
    };
    const auto make_net = [&](bool eager) {
        network::ptr net;
        ScopedEnvVar disable(disable_env, eager ? "1" : "0");
        net = std::make_shared<network>(engine, make_dynamic_quantize_topology(), make_config());
        return net;
    };
    auto frozen = make_net(false);
    auto eager = make_net(true);
    auto& dyn_quan_frozen = *frozen->get_primitive("dyn_quan");
    EXPECT_TRUE(dyn_quan_frozen.supports_prepare_skip());

    struct step_desc {
        int64_t tokens;
        bool expect_cbo;
        bool expect_steady;
        const char* name;
    };
    const std::vector<step_desc> steps = {
        {32, false, false, "prefill executes dynamic_quantize"},
        {1, true, false, "decode passes through, full prepare"},
        {1, true, true, "decode steady state"},
        {32, false, false, "prefill again re-prepares"},
        {1, true, false, "decode after prefill re-prepares"},
        {1, true, true, "decode steady state again"},
    };

    std::vector<ov::float16> half_values;
    for (size_t step = 0; step < steps.size(); ++step) {
        const auto& desc = steps[step];
        const ov::PartialShape shape{desc.tokens, dyn_quan_tokens_k};
        const auto values = make_values(static_cast<size_t>(desc.tokens) * dyn_quan_tokens_k, step + 7);
        half_values.resize(values.size());
        for (size_t i = 0; i < values.size(); ++i)
            half_values[i] = ov::float16(values[i] * 0.05f);

        for (auto* net : {frozen.get(), eager.get()}) {
            if (net->get_primitive("input")->output_memory_ptr() &&
                net->get_primitive("input")->output_memory_ptr()->get_layout().get_partial_shape() == shape) {
                auto mem = net->get_primitive("input")->output_memory_ptr();
                ASSERT_EQ(static_cast<size_t>(mem->get_layout().count()), half_values.size());
                mem_lock<ov::float16, mem_lock_type::write> lock(mem, net->get_stream());
                std::copy(half_values.begin(), half_values.end(), lock.begin());
            } else {
                auto mem = engine.allocate_memory({shape, data_types::f16, format::bfyx});
                set_values(mem, half_values);
                net->set_input_data("input", mem);
            }
        }

        if (desc.expect_steady) {
            EXPECT_TRUE(dyn_quan_frozen.can_be_optimized()) << desc.name << ": cbo before steady decode";
            EXPECT_TRUE(dyn_quan_frozen.can_skip_prepare()) << desc.name << ": dyn_quan ready to skip before steady decode";
        }

        OV_ASSERT_NO_THROW(frozen->execute());
        OV_ASSERT_NO_THROW(eager->execute());

        const auto frozen_out = read_output(*frozen, "out");
        expect_bitwise_equal(frozen_out, read_output(*eager, "out"), desc.name);
        EXPECT_EQ(frozen_out.size(), static_cast<size_t>(desc.tokens) * hidden) << desc.name;

        EXPECT_EQ(dyn_quan_frozen.can_be_optimized(), desc.expect_cbo) << desc.name << ": can_be_optimized after execution";
        // Pass-through decode (cbo=true) becomes Frozen-ready; real-quantization prefill (cbo=false) stays Live.
        EXPECT_EQ(dyn_quan_frozen.can_skip_prepare(), desc.expect_cbo) << desc.name << ": can_skip_prepare after execution";
        if (desc.expect_steady) {
            EXPECT_GT(frozen->get_last_frozen_prepare_skips(), 0u) << desc.name;
        }
        EXPECT_EQ(eager->get_last_frozen_prepare_skips(), 0u) << desc.name;
    }
}

TEST(frozen_prepare_skip_test, attr_reshape_steady_state_skips_and_self_heals) {
    if (has_debug_dump_env())
        GTEST_SKIP() << "Dump options disable the Frozen prepare-skip path";

    ScopedEnvVar verify(verify_env, "1");

    auto& engine = get_test_engine();
    const auto make_net = [&](bool eager) {
        network::ptr net;
        ScopedEnvVar disable(disable_env, eager ? "1" : "0");
        net = std::make_shared<network>(engine, make_attr_reshape_topology(), prepare_skip_config());
        return net;
    };
    auto frozen = make_net(false);
    auto eager = make_net(true);
    EXPECT_TRUE(frozen->get_primitive("reshape")->supports_prepare_skip());

    struct step_desc {
        int64_t len;
        bool expect_steady;
        const char* name;
    };
    const std::vector<step_desc> steps = {
        {4, false, "shape A full prepare"},
        {4, true, "shape A steady state"},
        {1, false, "shape B invalidates the reshape"},
        {1, true, "shape B steady state"},
    };
    const int64_t inner = 4 * hidden;
    for (size_t step = 0; step < steps.size(); ++step) {
        const auto& desc = steps[step];
        const auto values = make_values(static_cast<size_t>(desc.len) * inner, step + 11);
        const bool same_shape_as_prev = step > 0 && steps[step - 1].len == desc.len;
        if (same_shape_as_prev) {
            refill_input(*frozen, "input", values);
            refill_input(*eager, "input", values);
        } else {
            for (auto* net : {frozen.get(), eager.get()}) {
                auto mem = engine.allocate_memory({{desc.len, 4, hidden}, data_types::f32, format::bfyx});
                set_values(mem, values);
                net->set_input_data("input", mem);
            }
        }

        if (desc.expect_steady) {
            EXPECT_TRUE(frozen->get_primitive("reshape")->can_skip_prepare()) << desc.name << ": reshape ready to skip";
        }

        OV_ASSERT_NO_THROW(frozen->execute());
        OV_ASSERT_NO_THROW(eager->execute());
        const auto frozen_out = read_output(*frozen, "out");
        expect_bitwise_equal(frozen_out, read_output(*eager, "out"), desc.name);
        EXPECT_EQ(frozen_out.size(), static_cast<size_t>(desc.len) * inner) << desc.name;
        EXPECT_TRUE(frozen->get_primitive("reshape")->can_skip_prepare()) << desc.name << ": reshape frozen-ready after execution";
        if (desc.expect_steady) {
            EXPECT_GT(frozen->get_last_frozen_prepare_skips(), 0u) << desc.name;
        } else {
            EXPECT_EQ(frozen->get_last_frozen_prepare_skips(), 0u) << desc.name;
        }
    }
}

// The executed upstream node keeps its output layout, so the activation reading it stays Frozen: a SHAPE_CHANGED dependency is only a
// full-prepare trigger for the primitives whose own input layout has not caught up with that output.
TEST(frozen_prepare_skip_test, same_layout_upstream_execution_keeps_downstream_frozen) {
    if (has_debug_dump_env())
        GTEST_SKIP() << "Dump options disable the Frozen prepare-skip path";

    ScopedEnvVar verify(verify_env, "1");

    auto& engine = get_test_engine();
    const auto make_net = [&](bool eager) {
        network::ptr net;
        ScopedEnvVar disable(disable_env, eager ? "1" : "0");
        net = std::make_shared<network>(engine, make_same_layout_topology(), prepare_skip_config());
        return net;
    };
    auto frozen = make_net(false);
    auto eager = make_net(true);
    EXPECT_TRUE(frozen->get_primitive("slice")->supports_prepare_skip());

    const auto set_step = [&](int64_t batch, size_t iteration) {
        const auto values = make_values(static_cast<size_t>(batch) * same_layout_features, iteration);
        const ov::PartialShape shape{batch, same_layout_features};
        for (auto* net : {frozen.get(), eager.get()}) {
            auto existing = net->get_primitive("input")->output_memory_ptr();
            if (existing && existing->get_layout().get_partial_shape() == shape) {
                refill_input(*net, "input", values);
            } else {
                auto mem = engine.allocate_memory({shape, data_types::f32, format::bfyx});
                set_values(mem, values);
                net->set_input_data("input", mem);
            }
        }
    };
    const auto run = [&](const std::string& step) {
        OV_ASSERT_NO_THROW(frozen->execute());
        OV_ASSERT_NO_THROW(eager->execute());
        auto frozen_out = read_output(*frozen, "out");
        expect_bitwise_equal(frozen_out, read_output(*eager, "out"), step);
        EXPECT_EQ(frozen_out.size(), static_cast<size_t>(same_layout_features)) << step;
    };

    set_step(2, 1);
    run("step 0: initial full prepare");
    EXPECT_EQ(frozen->get_last_frozen_prepare_skips(), 0u) << "step 0: initial full prepare";

    set_step(2, 2);
    run("step 1: steady state");
    EXPECT_GT(frozen->get_last_frozen_prepare_skips(), 0u) << "step 1: steady state";
    EXPECT_TRUE(frozen->get_primitive("act")->can_skip_prepare()) << "step 1: the activation is frozen";

    // The batch grows, so the slice re-executes over a different input layout (setting SHAPE_CHANGED) while its [1, 16] output layout
    // is unchanged. The activation reads that exact layout, so it must keep skipping prepare_primitive() on this very step.
    set_step(4, 3);
    EXPECT_FALSE(frozen->get_primitive("slice")->can_skip_prepare()) << "step 2: the slice re-prepares on the batch change";
    EXPECT_TRUE(frozen->get_primitive("act")->can_skip_prepare()) << "step 2: the activation stays frozen for the same output layout";
    run("step 2: same-layout upstream execution");
    EXPECT_GT(frozen->get_last_frozen_prepare_skips(), 0u) << "step 2: the activation still skips prepare_primitive()";
    EXPECT_TRUE(frozen->get_primitive("act")->can_skip_prepare()) << "step 2: the activation stays frozen after execution";

    set_step(4, 4);
    run("step 3: steady state after the batch change");
    EXPECT_GT(frozen->get_last_frozen_prepare_skips(), 0u) << "step 3: steady state after the batch change";
}


// ---------------------------------------------------------------------------------------------------
// Runtime skippable crop / reorder / concatenation users of a prepare-skipped producer
// ---------------------------------------------------------------------------------------------------
// The producer's runtime-skippable users are not prepared on their own: the producer replays the state prepare_primitive() used to
// leave in them (on_prepare_skipped()), so the producer may stay Frozen while the users keep their exact eager behaviour.
constexpr int64_t crop_chain_width = 4 * hidden;

// input_layout -> softmax(pre) -> eltwise(scale) -> two in-place crops(variadic_split, axis=1, output 0 / 1) -> {reshape_q -> out_q | out_k}
// 'scale' neither consumes the network input directly nor produces a network output, so it is the Frozen producer, while the two
// in-place crops and the dynamic-padding reshape below crop_q are the replayed runtime-skip users.
topology make_runtime_skip_crop_topology() {
    auto& engine = get_test_engine();

    auto axis_mem = engine.allocate_memory({{}, data_types::i64, format::bfyx});
    set_values(axis_mem, {1});
    auto split_lengths_mem = engine.allocate_memory({{4}, data_types::i64, format::bfyx});
    set_values(split_lengths_mem, {hidden, hidden, hidden, hidden});
    auto scale_mem = engine.allocate_memory({{1, crop_chain_width}, data_types::f32, format::bfyx});
    std::vector<float> scale(static_cast<size_t>(crop_chain_width));
    for (size_t i = 0; i < scale.size(); ++i)
        scale[i] = 1.f + static_cast<float>(i % 7) * 0.25f;
    set_values(scale_mem, scale);
    std::vector<float> weight_q(static_cast<size_t>(hidden));
    for (size_t i = 0; i < weight_q.size(); ++i)
        weight_q[i] = 0.5f + static_cast<float>(i % 13) * 0.125f;
    auto weight_q_mem = engine.allocate_memory({{1, 2, hidden / 2}, data_types::f32, format::bfyx});
    set_values(weight_q_mem, weight_q);
    std::vector<float> weight_k(static_cast<size_t>(hidden));
    for (size_t i = 0; i < weight_k.size(); ++i)
        weight_k[i] = 0.75f + static_cast<float>(i % 11) * 0.125f;
    auto weight_k_mem = engine.allocate_memory({{1, hidden}, data_types::f32, format::bfyx});
    set_values(weight_k_mem, weight_k);

    return topology(input_layout("input", layout{ov::PartialShape{-1, crop_chain_width}, data_types::f32, format::bfyx}),
                    data("axis", axis_mem),
                    data("split_lengths", split_lengths_mem),
                    data("scale_const", scale_mem),
                    data("weight_q_const", weight_q_mem),
                    data("weight_k_const", weight_k_mem),
                    softmax("pre", input_info("input"), 1),
                    eltwise("scale", input_info("pre"), input_info("scale_const"), eltwise_mode::prod),
                    // Crop 0 feeds a base-mode reshape [rows, hidden] -> [rows, 2, hidden/2] that receives propagated crop padding.
                    crop("crop_q", {input_info("scale"), input_info("axis"), input_info("split_lengths")},
                         tensor(1), tensor(0), crop_ngraph_op_mode::variadic_split, 0, 1),
                    reshape("reshape_q", input_info("crop_q"), false, {-1, 2, hidden / 2}, ov::PartialShape{-1, 2, hidden / 2}),
                    eltwise("out_q", input_info("reshape_q"), input_info("weight_q_const"), eltwise_mode::prod),
                    // Crop 1 has no reshape user: it feeds an eltwise directly.
                    crop("crop_k", {input_info("scale"), input_info("axis"), input_info("split_lengths")},
                         tensor(1), tensor(0), crop_ngraph_op_mode::variadic_split, 1, 1),
                    eltwise("out_k", input_info("crop_k"), input_info("weight_k_const"), eltwise_mode::prod));
}

// input_layout -> activation(pre) -> eltwise(scale) -> reorder(same format & type) -> eltwise(out)
topology make_runtime_skip_reorder_topology() {
    auto& engine = get_test_engine();

    auto scale_mem = engine.allocate_memory({{1, crop_chain_width}, data_types::f32, format::bfyx});
    std::vector<float> scale(static_cast<size_t>(crop_chain_width));
    for (size_t i = 0; i < scale.size(); ++i)
        scale[i] = 1.f + static_cast<float>(i % 11) * 0.125f;
    set_values(scale_mem, scale);

    return topology(input_layout("input", layout{ov::PartialShape{-1, crop_chain_width}, data_types::f32, format::bfyx}),
                    data("scale_const", scale_mem),
                    activation("pre", input_info("input"), activation_func::relu),
                    eltwise("scale", input_info("pre"), input_info("scale_const"), eltwise_mode::prod),
                    reorder("reorder", input_info("scale"), format::bfyx, data_types::f32),
                    eltwise("out", input_info("reorder"), input_info("scale_const", 0), eltwise_mode::prod));
}

// Two dynamic branches merged by an in-place concatenation along the feature axis:
//   input_a -> pre_a(softmax) -> scale_a -------> concat(axis=1) -> out
//   input_b -> pre_b(softmax) -> scale_b -------> concat(axis=1)
topology make_runtime_skip_concat_topology() {
    auto& engine = get_test_engine();

    auto scale_a_mem = engine.allocate_memory({{1, 1}, data_types::f32, format::bfyx});
    set_values(scale_a_mem, {1.25f});
    auto scale_b_mem = engine.allocate_memory({{1, 1}, data_types::f32, format::bfyx});
    set_values(scale_b_mem, {0.75f});
    auto scale_out_mem = engine.allocate_memory({{1, 1}, data_types::f32, format::bfyx});
    set_values(scale_out_mem, {0.5f});

    return topology(input_layout("input_a", layout{ov::PartialShape{-1, -1}, data_types::f32, format::bfyx}),
                    input_layout("input_b", layout{ov::PartialShape{-1, -1}, data_types::f32, format::bfyx}),
                    data("scale_a_const", scale_a_mem),
                    data("scale_b_const", scale_b_mem),
                    data("scale_out_const", scale_out_mem),
                    softmax("pre_a", input_info("input_a"), 1),
                    eltwise("scale_a", input_info("pre_a"), input_info("scale_a_const"), eltwise_mode::prod),
                    softmax("pre_b", input_info("input_b"), 1),
                    eltwise("scale_b", input_info("pre_b"), input_info("scale_b_const"), eltwise_mode::prod),
                    concatenation("concat", {input_info("scale_a"), input_info("scale_b")}, 1),
                    eltwise("out", input_info("concat"), input_info("scale_out_const"), eltwise_mode::prod));
}

// The runtime-skip users require the prepare-skip of their producer to be registered in both the Frozen and the eager network, so the same
// runtime state is exercised on both sides of the comparison.
void expect_runtime_skip_users_registered(network& net, const primitive_id& producer, size_t expected_count) {
    const auto inst = net.get_primitive(producer);
    ASSERT_NE(inst, nullptr) << producer;
    EXPECT_EQ(PrimitiveInstTestHelper::replayed_runtime_skip_users_count(inst), expected_count) << producer << ": replayed runtime skippable users";
}

TEST(frozen_prepare_skip_test, crop_user_steady_state_skips_and_self_heals) {
    if (has_debug_dump_env())
        GTEST_SKIP() << "Dump options disable the Frozen prepare-skip path";

    auto& engine = get_test_engine();
    struct variant {
        const char* verify;
        const char* name;
    };
    const std::vector<variant> variants = {
        {nullptr, "OV_GPU_FROZEN_VERIFY=0"},
        {"1", "OV_GPU_FROZEN_VERIFY=1"},
    };

    // Prefill (4 rows) <-> Decode (1 row): the two in-place crops feed a padded reshape and an eltwise directly, so every switch
    // re-pads and re-sizes the chain on both replayed runtime-skip users.
    struct step_desc {
        int64_t len;
        bool expect_steady;
        const char* name;
    };
    const std::vector<step_desc> steps = {
        {4, false, "prefill full prepare"},
        {4, true, "prefill steady state"},
        {1, false, "decode re-pads the crop chain"},
        {1, true, "decode steady state"},
        {4, false, "prefill re-pads the crop chain again"},
        {4, true, "prefill steady state again"},
    };

    for (const auto& v : variants) {
        ScopedEnvVar verify(verify_env, v.verify);
        const auto make_net = [&](bool eager) {
            network::ptr net;
            ScopedEnvVar disable(disable_env, eager ? "1" : "0");
            auto cfg = prepare_skip_config();
            cfg.set_property(ov::intel_gpu::optimize_data(true));
            net = std::make_shared<network>(engine, make_runtime_skip_crop_topology(), cfg);
            return net;
        };
        network::ptr frozen = make_net(false);
        network::ptr eager = make_net(true);
        ASSERT_TRUE(frozen->get_primitive("crop_q")->get_node().can_be_optimized());
        ASSERT_TRUE(frozen->get_primitive("crop_k")->get_node().can_be_optimized());
        // Two in-place crops (one of them feeding the dynamic-padding reshape) live in the replay set of the producer.
        expect_runtime_skip_users_registered(*frozen, "scale", 2);
        expect_runtime_skip_users_registered(*eager, "scale", 2);

        for (size_t step = 0; step < steps.size(); ++step) {
            const auto& desc = steps[step];
            const std::string name = std::string(v.name) + ", " + desc.name;
            const auto values = make_values(static_cast<size_t>(desc.len) * static_cast<size_t>(crop_chain_width), step);
            const bool same_shape_as_prev = step > 0 && steps[step - 1].len == desc.len;
            if (same_shape_as_prev) {
                refill_input(*frozen, "input", values);
                refill_input(*eager, "input", values);
            } else {
                for (auto* net : {frozen.get(), eager.get()}) {
                    auto mem = engine.allocate_memory({{desc.len, crop_chain_width}, data_types::f32, format::bfyx});
                    set_values(mem, values);
                    net->set_input_data("input", mem);
                }
            }

            if (desc.expect_steady) {
                EXPECT_TRUE(frozen->get_primitive("scale")->can_skip_prepare()) << name << ": the producer is ready to skip";
            }

            OV_ASSERT_NO_THROW(frozen->execute());
            OV_ASSERT_NO_THROW(eager->execute());

            const auto frozen_q = read_output(*frozen, "out_q");
            const auto frozen_k = read_output(*frozen, "out_k");
            expect_bitwise_equal(frozen_q, read_output(*eager, "out_q"), name + " (out_q)");
            expect_bitwise_equal(frozen_k, read_output(*eager, "out_k"), name + " (out_k)");
            EXPECT_EQ(frozen_q.size(), static_cast<size_t>(desc.len) * static_cast<size_t>(hidden)) << name;
            EXPECT_EQ(frozen_k.size(), static_cast<size_t>(desc.len) * static_cast<size_t>(hidden)) << name;
            if (desc.expect_steady) {
                EXPECT_GT(frozen->get_last_frozen_prepare_skips(), 0u) << name;
            } else {
                EXPECT_EQ(frozen->get_last_frozen_prepare_skips(), 0u) << name;
            }
            // The producer must be ready again on the very next steady step, both after a skip and after a self-heal.
            EXPECT_TRUE(frozen->get_primitive("scale")->can_skip_prepare()) << name << ": the producer is ready to skip after execution";
        }
    }
}

TEST(frozen_prepare_skip_test, reorder_user_steady_state_skips_and_self_heals) {
    if (has_debug_dump_env())
        GTEST_SKIP() << "Dump options disable the Frozen prepare-skip path";

    auto& engine = get_test_engine();
    // Both production replay paths are exercised: VERIFY=0 runs on_prepare_skipped(), VERIFY=1 the full prepare compared against it.
    struct variant {
        const char* verify;
        const char* name;
    };
    const std::vector<variant> variants = {
        {nullptr, "OV_GPU_FROZEN_VERIFY=0"},
        {"1", "OV_GPU_FROZEN_VERIFY=1"},
    };

    struct step_desc {
        int64_t len;
        bool expect_steady;
        const char* name;
    };
    const std::vector<step_desc> steps = {
        {4, false, "shape A full prepare"},
        {4, true, "shape A steady state"},
        {1, false, "shape B invalidates the producer"},
        {1, true, "shape B steady state"},
    };

    for (const auto& v : variants) {
        ScopedEnvVar verify(verify_env, v.verify);
        const auto make_net = [&](bool eager) {
            network::ptr net;
            ScopedEnvVar disable(disable_env, eager ? "1" : "0");
            net = std::make_shared<network>(engine, make_runtime_skip_reorder_topology(), prepare_skip_config());
            return net;
        };
        network::ptr frozen = make_net(false);
        network::ptr eager = make_net(true);
        expect_runtime_skip_users_registered(*frozen, "scale", 1);
        expect_runtime_skip_users_registered(*eager, "scale", 1);

        for (size_t step = 0; step < steps.size(); ++step) {
            const auto& desc = steps[step];
            const std::string name = std::string(v.name) + ", " + desc.name;
            const auto values = make_values(static_cast<size_t>(desc.len) * static_cast<size_t>(crop_chain_width), step + 3);
            const bool same_shape_as_prev = step > 0 && steps[step - 1].len == desc.len;
            if (same_shape_as_prev) {
                refill_input(*frozen, "input", values);
                refill_input(*eager, "input", values);
            } else {
                for (auto* net : {frozen.get(), eager.get()}) {
                    auto mem = engine.allocate_memory({{desc.len, crop_chain_width}, data_types::f32, format::bfyx});
                    set_values(mem, values);
                    net->set_input_data("input", mem);
                }
            }

            if (desc.expect_steady) {
                EXPECT_TRUE(frozen->get_primitive("scale")->can_skip_prepare()) << name << ": the producer is ready to skip";
            }

            OV_ASSERT_NO_THROW(frozen->execute());
            OV_ASSERT_NO_THROW(eager->execute());
            const auto frozen_out = read_output(*frozen, "out");
            expect_bitwise_equal(frozen_out, read_output(*eager, "out"), name);
            EXPECT_EQ(frozen_out.size(), static_cast<size_t>(desc.len) * static_cast<size_t>(crop_chain_width)) << name;
            if (desc.expect_steady) {
                EXPECT_GT(frozen->get_last_frozen_prepare_skips(), 0u) << name;
            } else {
                EXPECT_EQ(frozen->get_last_frozen_prepare_skips(), 0u) << name;
            }
            EXPECT_TRUE(frozen->get_primitive("scale")->can_skip_prepare()) << name << ": the producer is ready to skip after execution";
        }
    }
}

TEST(frozen_prepare_skip_test, concat_user_keeps_producer_live) {
    if (has_debug_dump_env())
        GTEST_SKIP() << "Dump options disable the Frozen prepare-skip path";

    auto& engine = get_test_engine();
    ScopedEnvVar verify(verify_env, "1");

    const auto make_net = [&](bool eager) {
        network::ptr net;
        ScopedEnvVar disable(disable_env, eager ? "1" : "0");
        auto cfg = prepare_skip_config();
        cfg.set_property(ov::intel_gpu::optimize_data(true));
        net = std::make_shared<network>(engine, make_runtime_skip_concat_topology(), cfg);
        return net;
    };
    network::ptr frozen = make_net(false);
    network::ptr eager = make_net(true);
    ASSERT_TRUE(frozen->get_primitive("concat")->get_node().can_be_optimized());
    ASSERT_TRUE(frozen->get_primitive("concat")->get_node().is_runtime_skippable());
    // The in-place concatenation needs the update_shape() of all of its predecessors, so no user of its producers is replayed.
    for (const auto& producer : {primitive_id("scale_a"), primitive_id("scale_b")}) {
        expect_runtime_skip_users_registered(*frozen, producer, 0);
        expect_runtime_skip_users_registered(*eager, producer, 0);
    }

    const auto set_step = [&](int64_t width_a, int64_t width_b, size_t iteration) {
        const int64_t rows = 4;
        const ov::PartialShape shape_a{rows, width_a};
        const ov::PartialShape shape_b{rows, width_b};
        for (auto* net : {frozen.get(), eager.get()}) {
            for (const auto& [id, shape, count] :
                 {std::make_tuple(primitive_id("input_a"), shape_a, static_cast<size_t>(rows * width_a)),
                  std::make_tuple(primitive_id("input_b"), shape_b, static_cast<size_t>(rows * width_b))}) {
                auto existing = net->get_primitive(id)->output_memory_ptr();
                if (existing && existing->get_layout().get_partial_shape() == shape) {
                    refill_input(*net, id, make_values(count, iteration));
                } else {
                    auto mem = engine.allocate_memory({shape, data_types::f32, format::bfyx});
                    set_values(mem, make_values(count, iteration));
                    net->set_input_data(id, mem);
                }
            }
        }
    };
    const auto run = [&](const std::string& step) {
        OV_ASSERT_NO_THROW(frozen->execute());
        OV_ASSERT_NO_THROW(eager->execute());
        const auto frozen_out = read_output(*frozen, "out");
        expect_bitwise_equal(frozen_out, read_output(*eager, "out"), step);
        EXPECT_FALSE(frozen->get_primitive("scale_a")->can_skip_prepare()) << step;
        EXPECT_FALSE(frozen->get_primitive("scale_b")->can_skip_prepare()) << step;
        EXPECT_EQ(frozen->get_last_frozen_prepare_skips(), 0u) << step;
    };

    set_step(crop_chain_width, crop_chain_width, 1);
    run("step 0: initial full prepare");
    set_step(crop_chain_width, crop_chain_width, 2);
    run("step 1: steady state keeps concat producers live");
    // Only the second branch changes feature width while the first stays identical: concat must re-plan both producers cleanly.
    set_step(crop_chain_width, hidden, 3);
    run("step 2: sibling branch shape change");
    set_step(crop_chain_width, hidden, 4);
    run("step 3: steady state after the sibling change");
}


// ---------------------------------------------------------------------------------------------------
// Stage 2 execute fast path: the OCL stream applies the kernel arguments in set_arguments(), so it does not
// need them at enqueue, and a single-kernel impl executed again reuses the kernel dump info entry without growing it.
// ---------------------------------------------------------------------------------------------------
TEST(frozen_prepare_skip_test, ocl_enqueue_fast_path_keeps_dump_info) {
    if (has_debug_dump_env())
        GTEST_SKIP() << "Dump options disable the Frozen prepare-skip path";

    auto& engine = get_test_engine();
    const auto make_net = [&](bool eager) {
        network::ptr net;
        ScopedEnvVar disable(disable_env, eager ? "1" : "0");
        net = std::make_shared<network>(engine, make_dynamic_fc_topology(), prepare_skip_config());
        return net;
    };
    network::ptr frozen = make_net(false);
    network::ptr eager = make_net(true);

    // The OCL in-order queue without profiling takes the SyncMethods::none enqueue fast path.
    if (frozen->get_stream().needs_kernel_args_at_enqueue())
        GTEST_SKIP() << "Enqueue fast path applies to streams that bind args in set_arguments() (OCL)";
    ASSERT_EQ(frozen->get_stream().get_queue_type(), QueueTypes::in_order);
    ASSERT_EQ(frozen->get_stream().get_sync_method(), SyncMethods::none);

    const auto dump_entries = [](network& net, const primitive_id& id) {
        auto* impl = net.get_primitive(id)->get_impl();
        EXPECT_NE(impl, nullptr) << id;
        return impl != nullptr ? impl->get_kernels_dump_info(*net.get_primitive(id)->get_impl_params()).get_entries()
                               : std::string{};
    };
    // 'add_bias' and 'act' are OCL kernels (fc may use oneDNN on IMMAD GPUs, which has empty OCL dump entries).
    const std::vector<primitive_id> ocl_nodes = {"add_bias", "act"};
    const std::vector<primitive_id> all_nodes = {"fc", "add_bias", "act"};

    struct step_desc {
        int64_t len;
        bool expect_skips;
        const char* name;
    };
    const std::vector<step_desc> steps = {
        {8, false, "step 0: shape A, initial full prepare"},
        {8, true, "step 1: shape A, steady state"},
        {8, true, "step 2: shape A, steady state"},
        {1, false, "step 3: shape B invalidates"},
        {1, true, "step 4: shape B steady state"},
        {1, true, "step 5: shape B steady state"},
        {8, false, "step 6: shape A invalidates again"},
        {8, true, "step 7: shape A steady state"},
    };

    std::map<primitive_id, std::string> shape_a_first_entries;
    std::map<primitive_id, std::string> shape_b_first_entries;
    for (size_t step = 0; step < steps.size(); ++step) {
        const auto& desc = steps[step];
        const auto values = make_values(static_cast<size_t>(desc.len) * hidden, step);
        const bool same_shape_as_prev = step > 0 && steps[step - 1].len == desc.len;
        if (same_shape_as_prev) {
            refill_input(*frozen, "input", values);
            refill_input(*eager, "input", values);
        } else {
            for (auto* net : {frozen.get(), eager.get()}) {
                auto mem = engine.allocate_memory({{desc.len, hidden}, data_types::f32, format::bfyx});
                set_values(mem, values);
                net->set_input_data("input", mem);
            }
        }

        OV_ASSERT_NO_THROW(frozen->execute());
        OV_ASSERT_NO_THROW(eager->execute());

        const std::string label = desc.name;
        expect_bitwise_equal(read_output(*frozen, "act"), read_output(*eager, "act"), label);
        if (desc.expect_skips)
            EXPECT_GT(frozen->get_last_frozen_prepare_skips(), 0u) << label;
        else
            EXPECT_EQ(frozen->get_last_frozen_prepare_skips(), 0u) << label;

        for (const auto& id : all_nodes) {
            const auto frozen_entries = dump_entries(*frozen, id);
            EXPECT_EQ(frozen_entries, dump_entries(*eager, id)) << label << ": " << id;
        }
        // OCL dump entries must stay non-empty AND identical across repeated steady-state steps (never accumulate duplicates).
        auto& baseline = (desc.len == 8) ? shape_a_first_entries : shape_b_first_entries;
        for (const auto& id : ocl_nodes) {
            const auto frozen_entries = dump_entries(*frozen, id);
            EXPECT_FALSE(frozen_entries.empty()) << label << ": " << id;
            if (baseline.find(id) == baseline.end()) {
                baseline[id] = frozen_entries;
            } else {
                EXPECT_EQ(frozen_entries, baseline[id]) << label << ": " << id << " dump entries drifted or duplicated";
            }
        }
    }
}

namespace {

// input_layout -> eltwise -> reshape(constant target shape, aliases its input) -> eltwise -> activation, ending in a network output.
// The reshape keeps can_be_optimized() across dynamic batch shapes, so it is the optimized-out link between the 'scale' compute node
// and the output that invalidate_ext_block_compute_nodes() has to walk.
topology make_output_block_topology() {
    auto& engine = get_test_engine();
    auto scale_mem = engine.allocate_memory({{1, 1, hidden}, data_types::f32, format::bfyx});
    std::vector<float> scale(hidden);
    for (size_t i = 0; i < scale.size(); ++i)
        scale[i] = 1.f + static_cast<float>(i % 5) * 0.25f;
    set_values(scale_mem, scale);

    auto shift_mem = engine.allocate_memory({{1, hidden}, data_types::f32, format::bfyx});
    set_values(shift_mem, std::vector<float>(hidden, 1.5f));

    return topology(input_layout("input", layout{ov::PartialShape{-1, 4, hidden}, data_types::f32, format::bfyx}),
                    data("scale_const", scale_mem),
                    data("shift_const", shift_mem),
                    eltwise("scale", input_info("input"), input_info("scale_const"), eltwise_mode::prod),
                    reshape("reshape", input_info("scale"), true, {-1, hidden}, ov::PartialShape{-1, hidden}),
                    eltwise("shift", input_info("reshape"), input_info("shift_const"), eltwise_mode::sum),
                    activation("act", input_info("shift"), activation_func::relu));
}

}  // namespace

// An external output memory block is bound by the infer request before every inference. register_output_memory_block() has to walk
// back from the output through the optimized-out nodes to the compute node whose kernel writes there, because the previous block may
// still be held by another request: with unchanged shapes nothing else reallocates it, and the stale block would be written instead.
TEST(frozen_prepare_skip_test, output_memory_block_rebinding_invalidates_compute_node) {
    if (has_debug_dump_env())
        GTEST_SKIP() << "Dump options disable the Frozen prepare-skip path";

    auto& engine = get_test_engine();
    auto make_net = [&](bool eager) {
        network::ptr net;
        ScopedEnvVar disable(disable_env, eager ? "1" : "0");
        net = std::make_shared<network>(engine, make_output_block_topology(), prepare_skip_config());
        return net;
    };
    auto frozen = make_net(false);
    auto eager = make_net(true);

    constexpr int64_t rows = 4;
    constexpr size_t row_count = static_cast<size_t>(rows * hidden);
    auto set_rows = [&](size_t iteration) {
        for (auto* net : {frozen.get(), eager.get()}) {
            auto mem = engine.allocate_memory({{rows, hidden}, data_types::f32, format::bfyx});
            set_values(mem, make_values(row_count, iteration));
            net->set_input_data("input", mem);
        }
    };

    ov::intel_gpu::OutputMemoryBlock block_a{engine};
    ov::intel_gpu::OutputMemoryBlock block_b{engine};

    set_rows(0);
    frozen->register_output_memory_block("act", &block_a);
    eager->register_output_memory_block("act", &block_a);
    OV_ASSERT_NO_THROW(frozen->execute());
    OV_ASSERT_NO_THROW(eager->execute());
    expect_bitwise_equal(read_output(*frozen, "act"), read_output(*eager, "act"), "block A, first binding");

    set_rows(1);
    frozen->execute();
    eager->execute();
    EXPECT_GT(frozen->get_last_frozen_prepare_skips(), 0u) << "block A, steady state";

    // The same shape, a different block: register_output_memory_block() sets _force_full_prepare for the next execution.
    for (auto* net : {frozen.get(), eager.get()})
        net->register_output_memory_block("act", &block_b);
    EXPECT_FALSE(frozen->is_frozen_prepare_enabled()) << "register_output_memory_block() must request a full prepare on the next execution";

    set_rows(2);
    OV_ASSERT_NO_THROW(frozen->execute());
    OV_ASSERT_NO_THROW(eager->execute());
    expect_bitwise_equal(read_output(*frozen, "act"), read_output(*eager, "act"), "the execution after the rebinding");
    EXPECT_TRUE(frozen->is_frozen_prepare_enabled()) << "the one-shot full-prepare request must clear after execute()";

    // The output must be written through the newly registered block.
    auto* act_inst = frozen->get_primitive("act").get();
    EXPECT_TRUE(act_inst->output_memory_ptr() && block_b.memory());
    EXPECT_TRUE(engine.is_the_same_buffer(*block_b.memory(), *act_inst->output_memory_ptr()))
        << "the output must be written through the newly registered block";

    // The rebinding forces one full prepare; the steady state has to resume on the next execution.
    set_rows(3);
    OV_ASSERT_NO_THROW(frozen->execute());
    OV_ASSERT_NO_THROW(eager->execute());
    expect_bitwise_equal(read_output(*frozen, "act"), read_output(*eager, "act"), "steady state after the rebinding");
    EXPECT_GT(frozen->get_last_frozen_prepare_skips(), 0u) << "the prepare-skip must resume once the new block is bound";

    // Unregistering has to invalidate the same way: the output falls back to a buffer of its own.
    for (auto* net : {frozen.get(), eager.get()})
        net->unregister_output_memory_block("act");
    set_rows(4);
    OV_ASSERT_NO_THROW(frozen->execute());
    OV_ASSERT_NO_THROW(eager->execute());
    expect_bitwise_equal(read_output(*frozen, "act"), read_output(*eager, "act"), "after unregistering");
    EXPECT_FALSE(engine.is_the_same_buffer(*block_b.memory(), *frozen->get_primitive("act")->output_memory_ptr()))
        << "the unregistered block must not keep receiving the output";

    set_rows(5);
    frozen->execute();
    eager->execute();
    EXPECT_GT(frozen->get_last_frozen_prepare_skips(), 0u) << "the prepare-skip must resume after unregistering as well";
}

TEST(frozen_prepare_skip_test, kv_cache_impl_does_not_support_replay) {
    if (has_debug_dump_env())
        GTEST_SKIP() << "Dump options disable the Frozen prepare-skip path";

    auto& engine = get_test_engine();

    constexpr int64_t concat_axis = 2;
    constexpr int64_t gather_axis = 0;
    constexpr int64_t batch = 1;
    constexpr int64_t heads = 1;
    constexpr int64_t head_size = 16;

    // State layouts stay dynamic like in production
    ov::PartialShape kv_shape{batch, heads, ov::Dimension::dynamic(), head_size};
    const auto kv_init_layout = layout{ov::PartialShape{batch, heads, 0, head_size}, data_types::f32, format::bfyx};
    const auto kv_input_layout = layout{ov::PartialShape{batch, heads, -1, head_size}, data_types::f32, format::bfyx};
    ov::op::util::VariableInfo info{kv_shape, data_types::f32, "kv_state"};

    topology topology(input_layout("init", kv_init_layout),
                      input_layout("input", kv_input_layout),
                      read_value("past", {input_info("init")}, "kv_state", {layout{kv_shape, data_types::f32, format::bfyx}}, data_types::f32),
                      kv_cache("my_kv_cache",
                               {input_info("past"), input_info("input")},
                               info,
                               concat_axis,
                               gather_axis,
                               false /*indirect*/,
                               false /*trim*/,
                               false /*update_kv*/));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network net(engine, topology, config);
    auto context = std::make_shared<ov::intel_gpu::RemoteContextImpl>("GPU",
                                                                      std::vector<cldnn::device::ptr>{engine.get_device()});
    auto variable = std::make_shared<ov::intel_gpu::VariableState>(
        ov::intel_gpu::VariableStateInfo{"kv_state", layout{kv_shape, data_types::f32, format::bfyx}},
        context,
        net.get_shape_predictor());
    net.set_variable("kv_state", variable);

    auto init_mem = engine.allocate_memory({{batch, heads, 0, head_size}, data_types::f32, format::bfyx});
    auto in_mem = engine.allocate_memory({{batch, heads, 1, head_size}, data_types::f32, format::bfyx});
    set_values(in_mem, make_values(batch * heads * head_size, 0));
    net.set_input_data("init", init_mem);
    net.set_input_data("input", in_mem);
    OV_ASSERT_NO_THROW(net.execute());

    auto impl = net.get_primitive("my_kv_cache")->get_impl();
    ASSERT_NE(impl, nullptr);
    // The cache update mutates the variable state and picks its stages at runtime, so it must never be replayed
    EXPECT_FALSE(impl->supports_replay());
    EXPECT_FALSE(impl->is_cpu());
}

// ISTFT fills its output on the host behind a barrier before every kernel execution, so the impl must never be replayed.
TEST(frozen_prepare_skip_test, istft_impl_does_not_support_replay) {
    if (has_debug_dump_env())
        GTEST_SKIP() << "Dump options disable the Frozen prepare-skip path";

    auto& engine = get_test_engine();
    const auto scalar_layout = layout{ov::PartialShape{}, data_types::i64, format::bfyx};
    const topology topology(input_layout("signal", layout{ov::PartialShape{9, 1, 2}, data_types::f32, format::bfyx}),
                            input_layout("window", layout{ov::PartialShape{16}, data_types::f32, format::bfyx}),
                            input_layout("frame_size", scalar_layout),
                            input_layout("frame_step", scalar_layout),
                            ISTFT("istft", {input_info("signal"), input_info("window"), input_info("frame_size"), input_info("frame_step")}, false, false),
                            reorder("out", input_info("istft"), format::bfyx, data_types::f32));

    network net(engine, topology, prepare_skip_config());
    auto signal_mem = engine.allocate_memory({{9, 1, 2}, data_types::f32, format::bfyx});
    auto window_mem = engine.allocate_memory({{16}, data_types::f32, format::bfyx});
    auto frame_size_mem = engine.allocate_memory(scalar_layout);
    auto frame_step_mem = engine.allocate_memory(scalar_layout);
    set_values(signal_mem, make_values(18, 0));
    set_values(window_mem, std::vector<float>(16, 1.f));
    set_values<int64_t>(frame_size_mem, {16});
    set_values<int64_t>(frame_step_mem, {16});
    net.set_input_data("signal", signal_mem);
    net.set_input_data("window", window_mem);
    net.set_input_data("frame_size", frame_size_mem);
    net.set_input_data("frame_step", frame_step_mem);
    OV_ASSERT_NO_THROW(net.execute());

    auto impl = net.get_primitive("istft")->get_impl();
    ASSERT_NE(impl, nullptr);
    EXPECT_FALSE(impl->is_cpu());
    EXPECT_FALSE(impl->supports_replay());
    // ... and that decision is what keeps the node out of the Frozen path.
    EXPECT_FALSE(PrimitiveInstTestHelper::can_skip_prepare(net.get_primitive("istft")));
}

// The stateless KV stages are re-dispatched from the runtime concatenation offset and its in-place state, so no replay is safe.
TEST(frozen_prepare_skip_test, stateless_kv_impl_does_not_support_replay) {
    if (has_debug_dump_env())
        GTEST_SKIP() << "Dump options disable the Frozen prepare-skip path";

    auto& engine = get_test_engine();
    const auto seq_len_layout = layout{ov::PartialShape{1}, data_types::i64, format::bfyx};
    auto kv = stateless_kv("my_stateless_kv", {input_info("past"), input_info("new_token"), input_info("present_len")}, 2, true);
    kv.num_outputs = 2;
    kv.output_data_types = {data_types::f32, data_types::f32};

    const topology topology(input_layout("past", layout{ov::PartialShape{1, 2, -1, 4}, data_types::f32, format::bfyx}),
                            input_layout("new_token", layout{ov::PartialShape{1, 2, 1, 4}, data_types::f32, format::bfyx}),
                            input_layout("present_len", seq_len_layout),
                            kv,
                            reorder("out", input_info("my_stateless_kv", 0), format::bfyx, data_types::f32));

    network net(engine, topology, prepare_skip_config());
    auto past_mem = engine.allocate_memory({{1, 2, 4, 4}, data_types::f32, format::bfyx});
    auto token_mem = engine.allocate_memory({{1, 2, 1, 4}, data_types::f32, format::bfyx});
    auto seq_len_mem = engine.allocate_memory(seq_len_layout);
    set_values(past_mem, make_values(static_cast<size_t>(1 * 2 * 4 * 4), 0));
    set_values(token_mem, make_values(static_cast<size_t>(1 * 2 * 4), 1));
    set_values<int64_t>(seq_len_mem, {4});
    net.set_input_data("past", past_mem);
    net.set_input_data("new_token", token_mem);
    net.set_input_data("present_len", seq_len_mem);
    OV_ASSERT_NO_THROW(net.execute());

    auto impl = net.get_primitive("my_stateless_kv")->get_impl();
    ASSERT_NE(impl, nullptr);
    EXPECT_FALSE(impl->is_cpu());
    EXPECT_FALSE(impl->supports_replay());
    EXPECT_FALSE(PrimitiveInstTestHelper::can_skip_prepare(net.get_primitive("my_stateless_kv")));
}

constexpr size_t gr_hc_count = 4;  // the only hc_count gated_residual_caps accepts
constexpr size_t gr_hidden = 64;

bool gated_residual_device_supported() {
    return cldnn::gated_residual_caps::is_device_supported(get_test_engine().get_device_info()) &&
           cldnn::gated_residual_caps::is_geometry_supported(gated_residual::Mode::WRITE,
                                                             gr_hc_count,
                                                             gr_hidden,
                                                             0,
                                                             get_test_engine().get_device_info().supports_immad);
}

// input_layouts(bfyx f16) -> pre_* activations -> gated_residual(WRITE) -> fully_connected -> activation.
// The pre_* activations insulate gated_residual from the network inputs (mutable input -> always Live), so it can stay Frozen.
// The rows are the leading dimension, so the decode / prefill tiers differ in shape only for this node.
topology make_gated_residual_topology() {
    auto& engine = get_test_engine();
    const size_t cd = gr_hc_count * gr_hidden;
    const auto dyn_rows = [](int64_t width) {
        return layout{ov::PartialShape{-1, static_cast<int64_t>(width)}, data_types::f16, format::bfyx};
    };

    auto residual_mem = engine.allocate_memory({{1, static_cast<int64_t>(cd)}, data_types::f16, format::bfyx});
    auto y_mem = engine.allocate_memory({{1, static_cast<int64_t>(gr_hidden)}, data_types::f16, format::bfyx});
    auto gate_mem = engine.allocate_memory({{1, static_cast<int64_t>(gr_hc_count)}, data_types::f16, format::bfyx});
    // gated_residual(WRITE) emits [rows, hc_count * hidden], so the downstream MatMul contracts over that same width:
    // fully_connected weights are {out_features, in_features} = {hidden, hc_count * hidden}.
    auto weight_mem = engine.allocate_memory({{static_cast<int64_t>(gr_hidden), static_cast<int64_t>(cd)}, data_types::f16, format::bfyx});

    return topology(input_layout("residual", dyn_rows(cd)),
                    input_layout("y", dyn_rows(gr_hidden)),
                    input_layout("gate", dyn_rows(gr_hc_count)),
                    data("weight", weight_mem),
                    // A non-identity activation keeps the pre_* nodes alive: activation_func::none is elided by graph optimization.
                    activation("pre_residual", input_info("residual"), activation_func::relu),
                    activation("pre_y", input_info("y"), activation_func::relu),
                    activation("pre_gate", input_info("gate"), activation_func::relu),
                    gated_residual("gr", {input_info("pre_residual"), input_info("pre_y"), input_info("pre_gate")},
                                   gated_residual::Mode::WRITE, gr_hc_count, gr_hidden, 0, 1e-6f, false),
                    fully_connected("fc", input_info("gr"), "weight", "", 2),
                    activation("act", input_info("fc"), activation_func::relu));
}

// f16 inputs keep their values exactly for the small magnitudes used here, so a bitwise comparison against the eager reference is fair.
std::vector<ov::float16> make_half_values(size_t count, size_t iteration) {
    const auto values = make_values(count, iteration);
    std::vector<ov::float16> half_values(values.size());
    for (size_t i = 0; i < values.size(); ++i)
        half_values[i] = ov::float16(values[i] * 0.01f);
    return half_values;
}

// The three gated_residual inputs are bound to freshly allocated buffers of the new shape; the unchanged-shape path refills instead.
void set_gated_residual_inputs(network& net, int64_t rows, size_t iteration, bool same_shape_as_prev) {
    auto& engine = get_test_engine();
    const std::vector<std::pair<const char*, size_t>> inputs = {
        {"residual", gr_hc_count * gr_hidden},
        {"y", gr_hidden},
        {"gate", gr_hc_count},
    };
    for (size_t k = 0; k < inputs.size(); ++k) {
        auto values = make_half_values(static_cast<size_t>(rows) * inputs[k].second, iteration + k);
        auto mem = net.get_primitive(inputs[k].first)->output_memory_ptr();
        if (same_shape_as_prev && mem && mem->get_layout().is_static() && mem->get_layout().count() == values.size()) {
            mem_lock<ov::float16, mem_lock_type::write> lock(mem, net.get_stream());
            std::copy(values.begin(), values.end(), lock.begin());
        } else {
            auto new_mem = engine.allocate_memory({{rows, static_cast<int64_t>(inputs[k].second)}, data_types::f16, format::bfyx});
            set_values(new_mem, values);
            net.set_input_data(inputs[k].first, new_mem);
        }
    }
}


// ---------------------------------------------------------------------------------------------------
// W1: gated_residual (prepare side)
// ---------------------------------------------------------------------------------------------------
// The instance opts in through supports_prepare_skip(), which has no cbo, aliasing or per-instance guard behind it, so the
// stage sequence the rows pick is the only thing that changes between the decode and the prefill tier.
static network::ptr make_gated_residual_net(engine& engine, bool eager) {
    network::ptr net;
    ScopedEnvVar disable(disable_env, eager ? "1" : "0");
    auto config = prepare_skip_config();
    config.set_property(ov::intel_gpu::optimize_data(true));
    net = std::make_shared<network>(engine, make_gated_residual_topology(), config);
    return net;
}


TEST(frozen_prepare_skip_test, gated_residual_steady_state_skips_and_matches_eager) {
    if (has_debug_dump_env())
        GTEST_SKIP() << "Dump options disable the Frozen prepare-skip path";
    if (!gated_residual_device_supported())
        GTEST_SKIP() << "no GatedResidual implementation is available on this device";

    ScopedEnvVar verify(verify_env, "1");

    auto& engine = get_test_engine();
    auto frozen = make_gated_residual_net(engine, false);
    auto eager = make_gated_residual_net(engine, true);
    EXPECT_TRUE(frozen->get_primitive("gr")->supports_prepare_skip());

    constexpr int64_t rows = 1;
    constexpr size_t iterations = 4;
    for (size_t iter = 0; iter < iterations; ++iter) {
        const std::string step = "iteration " + std::to_string(iter);
        set_gated_residual_inputs(*frozen, rows, iter, iter > 0);
        set_gated_residual_inputs(*eager, rows, iter, iter > 0);

        OV_ASSERT_NO_THROW(frozen->execute());
        OV_ASSERT_NO_THROW(eager->execute());

        const auto frozen_out = read_output_f16(*frozen, "act");
        expect_bitwise_equal(frozen_out, read_output_f16(*eager, "act"), step);
        EXPECT_EQ(frozen_out.size(), static_cast<size_t>(rows) * gr_hidden) << step;

        if (iter == 0)
            EXPECT_EQ(frozen->get_last_frozen_prepare_skips(), 0u) << step << ": initial full prepare";
        else
            EXPECT_GT(frozen->get_last_frozen_prepare_skips(), 0u) << step << ": steady state must skip prepare";
        EXPECT_EQ(eager->get_last_frozen_prepare_skips(), 0u) << step;
    }
}

TEST(frozen_prepare_skip_test, gated_residual_shape_change_reprepares_and_matches_eager) {
    if (has_debug_dump_env())
        GTEST_SKIP() << "Dump options disable the Frozen prepare-skip path";
    if (!gated_residual_device_supported())
        GTEST_SKIP() << "no GatedResidual implementation is available on this device";

    auto& engine = get_test_engine();
    auto frozen = make_gated_residual_net(engine, false);
    auto eager = make_gated_residual_net(engine, true);

    // Decode (1 row) <-> Prefill (4 rows): the row count selects the gated_residual stage sequence.
    struct step_desc {
        int64_t rows;
        bool expect_steady;
        const char* name;
    };
    const std::vector<step_desc> steps = {
        {1, false, "decode full prepare"},
        {1, true, "decode steady state"},
        {4, false, "prefill invalidates the row-dependent stages"},
        {4, true, "prefill steady state"},
        {1, false, "decode invalidates again"},
        {1, true, "decode steady state again"},
    };

    for (size_t step = 0; step < steps.size(); ++step) {
        const auto& desc = steps[step];
        set_gated_residual_inputs(*frozen, desc.rows, step, false);
        set_gated_residual_inputs(*eager, desc.rows, step, false);

        OV_ASSERT_NO_THROW(frozen->execute());
        OV_ASSERT_NO_THROW(eager->execute());

        const auto frozen_out = read_output_f16(*frozen, "act");
        expect_bitwise_equal(frozen_out, read_output_f16(*eager, "act"), desc.name);
        EXPECT_EQ(frozen_out.size(), static_cast<size_t>(desc.rows) * gr_hidden) << desc.name;

        if (desc.expect_steady)
            EXPECT_GT(frozen->get_last_frozen_prepare_skips(), 0u) << desc.name;
        else
            EXPECT_EQ(frozen->get_last_frozen_prepare_skips(), 0u) << desc.name;
        EXPECT_EQ(eager->get_last_frozen_prepare_skips(), 0u) << desc.name;
    }
}


// ---------------------------------------------------------------------------------------------------
// W2: moe_router_fused (prepare side)
// ---------------------------------------------------------------------------------------------------
// The router needs no host read-back and its output layout is data independent, so it opts into the prepare-skip through
// supports_prepare_skip(); the token count is the only shape that changes between the decode and the prefill tier.
constexpr size_t mrf_num_experts = 8;
constexpr size_t mrf_top_k = 2;

bool moe_router_fused_device_supported() {
    return get_test_engine().get_device_info().supports_immad;
}

std::vector<ov::float16> make_router_logits(size_t tokens, size_t iteration) {
    std::vector<ov::float16> logits(tokens * mrf_num_experts);
    for (size_t i = 0; i < logits.size(); ++i) {
        // Small magnitudes stay exact in f16, so the bitwise comparison against the eager reference is fair.
        const float raw = static_cast<float>((i + iteration * 13) % 41) * 0.01f - 0.2f;
        logits[i] = ov::float16(raw);
    }
    return logits;
}

// input_layout(dynamic tokens, num_experts) -> pre(non-identity activation) [+ routing_bias, routing_eps for SIGMOID_BIAS]
// -> moe_router_fused -> reorder(topk_weights, f32) / reorder(topk_indices, f32)
// The 'pre' activation insulates the router from the network input (mutable input -> always Live), so it can stay Frozen. It must not
// be identity: activation_func::none is elided by graph optimization, which would reconnect moe_router_fused straight to the input.
// Both consumers narrow to f32 instead of the router's native f16 / i32 output types: a type-narrowing reorder is never elided by
// remove_redundant_reorders, so the router is never a network output (S1_IO_OR_MUTABLE) and keeps its prepare-skip. The f32 outputs
// are also read straight through read_output().
topology make_moe_router_fused_topology(MoERouterFused::RoutingType routing_type) {
    auto& engine = get_test_engine();
    topology topology;
    topology.add(input_layout("logits", layout{ov::PartialShape{-1, static_cast<int64_t>(mrf_num_experts)}, data_types::f16, format::bfyx}));
    topology.add(activation("pre", input_info("logits"), activation_func::relu));

    MoERouterFused::Config config;
    config.num_expert = mrf_num_experts;
    config.top_k = mrf_top_k;
    config.routing_type = routing_type;

    if (routing_type == MoERouterFused::RoutingType::SIGMOID_BIAS) {
        auto bias_mem = engine.allocate_memory({{1, static_cast<int64_t>(mrf_num_experts)}, data_types::f16, format::bfyx});
        std::vector<ov::float16> bias(mrf_num_experts);
        for (size_t e = 0; e < bias.size(); ++e)
            bias[e] = ov::float16(static_cast<float>(e % 5) * 0.02f - 0.04f);
        set_values(bias_mem, bias);

        auto eps_mem = engine.allocate_memory({data_types::f16, format::bfyx, {1, 1, 1, 1}});
        set_values(eps_mem, {ov::float16(1e-6f)});

        topology.add(data("bias", bias_mem));
        topology.add(data("eps", eps_mem));
        topology.add(moe_router_fused("router", {input_info("pre"), input_info("bias"), input_info("eps")}, config));
    } else {
        topology.add(moe_router_fused("router", {input_info("pre")}, config));
    }

    topology.add(reorder("topk_weights", input_info("router", 0), format::bfyx, data_types::f32));
    topology.add(reorder("topk_indices", input_info("router", 1), format::bfyx, data_types::f32));
    return topology;
}

network::ptr make_moe_router_fused_net(engine& engine, MoERouterFused::RoutingType routing_type, bool eager) {
    network::ptr net;
    ScopedEnvVar disable(disable_env, eager ? "1" : "0");
    net = std::make_shared<network>(engine, make_moe_router_fused_topology(routing_type), prepare_skip_config());
    return net;
}

// The router logits are bound to freshly allocated buffers of the new token count; the unchanged-shape path refills instead.
void set_moe_router_fused_inputs(network& net, size_t tokens, size_t iteration, bool same_shape_as_prev) {
    auto& engine = get_test_engine();
    auto values = make_router_logits(tokens, iteration);
    auto mem = net.get_primitive("logits")->output_memory_ptr();
    if (same_shape_as_prev && mem && mem->get_layout().is_static() && mem->get_layout().count() == values.size()) {
        mem_lock<ov::float16, mem_lock_type::write> lock(mem, net.get_stream());
        std::copy(values.begin(), values.end(), lock.begin());
    } else {
        auto new_mem = engine.allocate_memory({{static_cast<int64_t>(tokens), static_cast<int64_t>(mrf_num_experts)}, data_types::f16, format::bfyx});
        set_values(new_mem, values);
        net.set_input_data("logits", new_mem);
    }
}

// Both router outputs reach the network as f32 (binary-exact upcasts from the native f16 / i32), so plain float reads are valid.
std::vector<float> read_moe_router_weights(network& net) {
    return read_output(net, "topk_weights");
}

std::vector<float> read_moe_router_indices(network& net) {
    return read_output(net, "topk_indices");
}

void run_moe_router_fused_shape_change(MoERouterFused::RoutingType routing_type) {
    if (has_debug_dump_env())
        GTEST_SKIP() << "Dump options disable the Frozen prepare-skip path";
    if (!moe_router_fused_device_supported())
        GTEST_SKIP() << "No immad support";

    auto& engine = get_test_engine();
    auto frozen = make_moe_router_fused_net(engine, routing_type, false);
    auto eager = make_moe_router_fused_net(engine, routing_type, true);
    ASSERT_TRUE(frozen->get_primitive("router")->supports_prepare_skip());

    // Decode (1 token) <-> Prefill (4 tokens): the token count selects the router stage sequence.
    struct step_desc {
        size_t tokens;
        bool expect_steady;
        const char* name;
    };
    const std::vector<step_desc> steps = {
        {1, false, "decode full prepare"},
        {1, true, "decode steady state"},
        {4, false, "prefill invalidates the token-dependent shape"},
        {4, true, "prefill steady state"},
        {1, false, "decode invalidates again"},
        {1, true, "decode steady state again"},
    };

    for (size_t step = 0; step < steps.size(); ++step) {
        const auto& desc = steps[step];
        const std::string step_name = std::string(routing_type == MoERouterFused::RoutingType::SOFTMAX ? "softmax " : "sigmoid_bias ") + desc.name;
        set_moe_router_fused_inputs(*frozen, desc.tokens, step, desc.expect_steady);
        set_moe_router_fused_inputs(*eager, desc.tokens, step, desc.expect_steady);

        OV_ASSERT_NO_THROW(frozen->execute());
        OV_ASSERT_NO_THROW(eager->execute());

        const auto frozen_weights = read_moe_router_weights(*frozen);
        const auto frozen_indices = read_moe_router_indices(*frozen);
        expect_bitwise_equal(frozen_weights, read_moe_router_weights(*eager), step_name + " topk_weights");
        expect_bitwise_equal(frozen_indices, read_moe_router_indices(*eager), step_name + " topk_indices");
        EXPECT_EQ(frozen_weights.size(), desc.tokens * mrf_top_k) << step_name;

        if (desc.expect_steady)
            EXPECT_GT(frozen->get_last_frozen_prepare_skips(), 0u) << step_name << ": steady state must skip prepare";
        else
            EXPECT_EQ(frozen->get_last_frozen_prepare_skips(), 0u) << step_name << ": full prepare expected";
        EXPECT_EQ(eager->get_last_frozen_prepare_skips(), 0u) << step_name;
    }
}

TEST(frozen_prepare_skip_test, moe_router_fused_softmax_steady_state_and_shape_change) {
    if (has_debug_dump_env())
        GTEST_SKIP() << "Dump options disable the Frozen prepare-skip path";
    if (!moe_router_fused_device_supported())
        GTEST_SKIP() << "No immad support";

    ScopedEnvVar verify(verify_env, "1");

    auto& engine = get_test_engine();
    auto frozen = make_moe_router_fused_net(engine, MoERouterFused::RoutingType::SOFTMAX, false);

    // Steady state: the token count is unchanged, so only the refilled buffer differs between the iterations.
    constexpr size_t tokens = 1;
    for (size_t iter = 0; iter < 4; ++iter) {
        const std::string step = "iteration " + std::to_string(iter);
        set_moe_router_fused_inputs(*frozen, tokens, iter, iter > 0);

        OV_ASSERT_NO_THROW(frozen->execute());

        EXPECT_EQ(read_moe_router_weights(*frozen).size(), tokens * mrf_top_k) << step;
        if (iter == 0)
            EXPECT_EQ(frozen->get_last_frozen_prepare_skips(), 0u) << step << ": initial full prepare";
        else
            EXPECT_GT(frozen->get_last_frozen_prepare_skips(), 0u) << step << ": steady state must skip prepare";
    }

    // Shape change: a new token count re-prepares and self-heals against the eager reference.
    run_moe_router_fused_shape_change(MoERouterFused::RoutingType::SOFTMAX);
}

TEST(frozen_prepare_skip_test, moe_router_fused_sigmoid_bias_steady_state_and_shape_change) {
    if (has_debug_dump_env())
        GTEST_SKIP() << "Dump options disable the Frozen prepare-skip path";
    if (!moe_router_fused_device_supported())
        GTEST_SKIP() << "No immad support";

    ScopedEnvVar verify(verify_env, "1");

    auto& engine = get_test_engine();
    auto eager = make_moe_router_fused_net(engine, MoERouterFused::RoutingType::SIGMOID_BIAS, true);
    auto frozen = make_moe_router_fused_net(engine, MoERouterFused::RoutingType::SIGMOID_BIAS, false);
    ASSERT_TRUE(frozen->get_primitive("router")->supports_prepare_skip());

    // Steady state with the three-input routing stage (logits, routing_bias, routing_eps).
    constexpr size_t tokens = 1;
    for (size_t iter = 0; iter < 4; ++iter) {
        const std::string step = "iteration " + std::to_string(iter);
        set_moe_router_fused_inputs(*frozen, tokens, iter, iter > 0);
        set_moe_router_fused_inputs(*eager, tokens, iter, iter > 0);

        OV_ASSERT_NO_THROW(frozen->execute());
        OV_ASSERT_NO_THROW(eager->execute());

        const auto frozen_weights = read_moe_router_weights(*frozen);
        expect_bitwise_equal(frozen_weights, read_moe_router_weights(*eager), step + " topk_weights");
        expect_bitwise_equal(read_moe_router_indices(*frozen), read_moe_router_indices(*eager), step + " topk_indices");
        EXPECT_EQ(frozen_weights.size(), tokens * mrf_top_k) << step;

        if (iter == 0)
            EXPECT_EQ(frozen->get_last_frozen_prepare_skips(), 0u) << step << ": initial full prepare";
        else
            EXPECT_GT(frozen->get_last_frozen_prepare_skips(), 0u) << step << ": steady state must skip prepare";
        EXPECT_EQ(eager->get_last_frozen_prepare_skips(), 0u) << step;
    }

    run_moe_router_fused_shape_change(MoERouterFused::RoutingType::SIGMOID_BIAS);
}

}  // namespace
