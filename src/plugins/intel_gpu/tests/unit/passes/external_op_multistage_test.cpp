// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Hooks of the GPU kernel provider SPI that a multi-stage provider depends on and that the
// default provider behaviour never reaches: host_read_inputs(), dispatch_depends_on_values(), execution_order() and
// internal_buffers() with ArgKind::INTERNAL. The tests use in-process OpenCL providers whose stages have different
// dispatch parameters, so that a stage with stale or never computed dispatch data produces a wrong result.

#include <array>
#include <atomic>
#include <functional>
#include <numeric>
#include <optional>

#include "external_op_inst.h"
#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/primitives/external_op.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/runtime/extension_registry.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "openvino/runtime/extension/gpu_extension_api.hpp"
#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;

namespace {

using namespace ov::intel_gpu::ext;

// A provider whose hooks are defined by the test.
class ScriptedProvider final : public IGpuKernelProvider {
public:
    struct Script {
        std::string id;
        std::vector<uint32_t> host_reads;
        std::optional<bool> values_dependent;  // nullopt: default of IGpuKernelProvider
        std::vector<StageSpec> stages;
        std::function<std::vector<uint32_t>(const RuntimeView&, size_t)> order;  // empty: default of IGpuKernelProvider
        std::function<std::vector<BufferSpec>(const RuntimeView&)> buffers;
        std::function<void(uint32_t, const RuntimeView&, DispatchSpec&)> dispatch;
    };

    explicit ScriptedProvider(Script script) : m_script(std::move(script)) {}

    std::string provider_id() const override {
        return m_script.id;
    }
    std::string content_hash() const override {
        return "multistage-test-1";
    }
    bool validate(const NodeView& view) const override {
        return !view.inputs.empty() && view.inputs[0].type == ov::element::f32;
    }
    std::vector<TensorDesc> infer_outputs(const NodeView& view) const override {
        return {view.inputs.at(0)};
    }
    std::vector<uint32_t> host_read_inputs(const NodeView&) const override {
        return m_script.host_reads;
    }
    std::vector<StageSpec> make_stages(const NodeView&) const override {
        return m_script.stages;
    }
    std::vector<BufferSpec> internal_buffers(const RuntimeView& view) const override {
        return m_script.buffers ? m_script.buffers(view) : std::vector<BufferSpec>{};
    }
    std::vector<uint32_t> execution_order(const RuntimeView& view, size_t n_stages) const override {
        return m_script.order ? m_script.order(view, n_stages) : IGpuKernelProvider::execution_order(view, n_stages);
    }
    void dispatch(uint32_t stage_idx, const RuntimeView& view, DispatchSpec& out) const override {
        m_dispatch_calls.at(stage_idx)++;
        m_script.dispatch(stage_idx, view, out);
    }
    bool dispatch_depends_on_values(const NodeView& view) const override {
        return m_script.values_dependent ? *m_script.values_dependent : IGpuKernelProvider::dispatch_depends_on_values(view);
    }

    size_t dispatch_calls(size_t stage_idx) const {
        return m_dispatch_calls.at(stage_idx).load();
    }

private:
    Script m_script;
    mutable std::array<std::atomic<size_t>, 2> m_dispatch_calls{};
};

class ScriptedExtension final : public GpuExtension {
public:
    explicit ScriptedExtension(std::shared_ptr<const IGpuKernelProvider> provider) : m_provider(std::move(provider)) {}
    bool bind(IGpuExtensionRegistry& registry, std::string& error) const override {
        return registry.register_provider(ov::DiscreteTypeInfo{"MultistageTestOp", "test"}, m_provider, error);
    }

private:
    std::shared_ptr<const IGpuKernelProvider> m_provider;
};

// out = x + 1
constexpr const char* kPlusOneSource = "__kernel void KERNEL_NAME(const __global float* restrict x, __global float* restrict y, uint n) {\n"
                                       "    const uint i = get_global_id(0);\n"
                                       "    if (i < n) {\n"
                                       "        y[i] = x[i] + 1.0f;\n"
                                       "    }\n"
                                       "}\n";

// out = 2 * x; every work item handles two elements, so that the dispatch differs from the dispatch of kPlusOneSource
constexpr const char* kDoubleSource = "__kernel void KERNEL_NAME(const __global float* restrict x, __global float* restrict y, uint n) {\n"
                                      "    const uint i = get_global_id(0);\n"
                                      "    if (2 * i + 1 < n) {\n"
                                      "        y[2 * i] = x[2 * i] * 2.0f;\n"
                                      "        y[2 * i + 1] = x[2 * i + 1] * 2.0f;\n"
                                      "    }\n"
                                      "}\n";

// block = number of consecutive elements per work item, y = x + block
constexpr const char* kBlockSource = "__kernel void KERNEL_NAME(const __global float* restrict x, __global float* restrict y, uint n, uint block) {\n"
                                     "    const uint b = get_global_id(0);\n"
                                     "    for (uint j = b * block; j < (b + 1) * block && j < n; ++j) {\n"
                                     "        y[j] = x[j] + (float)block;\n"
                                     "    }\n"
                                     "}\n";

// scratch = 3 * x
constexpr const char* kToScratchSource = "__kernel void KERNEL_NAME(const __global float* restrict x, __global float* restrict scratch, uint n) {\n"
                                         "    const uint i = get_global_id(0);\n"
                                         "    if (i < n) {\n"
                                         "        scratch[i] = x[i] * 3.0f;\n"
                                         "    }\n"
                                         "}\n";

// y = scratch + 1
constexpr const char* kFromScratchSource = "__kernel void KERNEL_NAME(const __global float* restrict scratch, __global float* restrict y, uint n) {\n"
                                           "    const uint i = get_global_id(0);\n"
                                           "    if (i < n) {\n"
                                           "        y[i] = scratch[i] + 1.0f;\n"
                                           "    }\n"
                                           "}\n";

StageSpec ocl_stage(const std::string& name, const char* source, std::vector<ArgBinding> args) {
    StageSpec stage;
    stage.name = name;
    stage.language = KernelLanguage::OCL;
    stage.source = source;
    stage.args = std::move(args);
    return stage;
}

const std::vector<ArgBinding> kXToYWithN = {{ArgKind::INPUT, 0}, {ArgKind::OUTPUT, 0}, {ArgKind::SCALAR, 0}};

// Dispatch of the two-stage "plus one" / "double" providers: the stages use different global work sizes.
void dispatch_plus_one_or_double(uint32_t stage, const RuntimeView& view, DispatchSpec& out) {
    const size_t n = view.inputs.at(0).element_count();
    out.lws = {1, 1, 1};
    out.gws = {stage == 0 ? n : n / 2, 1, 1};
    out.scalars = {Scalar::make_u32(static_cast<uint32_t>(n))};
}

ExecutionConfig make_config(engine& engine) {
    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    return config;
}

// Builds a network whose program sees the extension that serves `provider`.
network::ptr build_scripted_network(engine& engine,
                                    const topology& topology,
                                    const ExecutionConfig& config,
                                    const std::shared_ptr<const IGpuKernelProvider>& provider) {
    ov::intel_gpu::ExtensionContext ext_ctx{ov::intel_gpu::GpuExtensionRegistry::create({std::make_shared<ScriptedExtension>(provider)}), {}, {}};
    return network::allocate_network(engine, program::build_program(engine, topology, config, false, false, false, std::move(ext_ctx)), false, true);
}

memory::ptr make_f32(engine& engine, size_t n) {
    auto mem = engine.allocate_memory({ov::PartialShape{1, static_cast<int64_t>(n)}, data_types::f32, format::bfyx});
    std::vector<float> values(n);
    for (size_t i = 0; i < n; ++i) {
        values[i] = static_cast<float>(i) * 0.5f - 3.0f;
    }
    set_values(mem, values);
    return mem;
}

memory::ptr make_i32(engine& engine, int32_t value) {
    auto mem = engine.allocate_memory({ov::PartialShape{1}, data_types::i32, format::bfyx});
    set_values<int32_t>(mem, {value});
    return mem;
}

std::vector<float> read(const memory::ptr& mem) {
    mem_lock<float, mem_lock_type::read> lock(mem, get_test_stream());
    return {lock.begin(), lock.end()};
}

// Topology with the input "x" (static [1, 16] or dynamic [1, ?]), optionally the host-read input "sel", and the
// operation "ext".
topology make_topology(bool dynamic, bool with_selector, const std::string& provider_id) {
    topology topology;
    topology.add(input_layout("x", {dynamic ? ov::PartialShape{1, -1} : ov::PartialShape{1, 16}, data_types::f32, format::bfyx}));
    if (with_selector) {
        topology.add(input_layout("sel", {ov::PartialShape{1}, data_types::i32, format::bfyx}));
        topology.add(external_op("ext", {input_info("x"), input_info("sel")}, provider_id, {}, 1, {data_types::f32}, {1}));
    } else {
        topology.add(external_op("ext", {input_info("x")}, provider_id, {}, 1, {data_types::f32}, {}));
    }
    return topology;
}

void expect_values(const std::vector<float>& actual, const std::vector<float>& x, const std::function<float(float)>& expected, const std::string& what) {
    ASSERT_EQ(actual.size(), x.size()) << what;
    for (size_t i = 0; i < x.size(); ++i) {
        ASSERT_FLOAT_EQ(actual[i], expected(x[i])) << what << ", index " << i;
    }
}

std::string error_of(const std::function<void()>& body) {
    try {
        body();
    } catch (const std::exception& e) {
        return e.what();
    }
    return {};
}

}  // namespace

// The stage is chosen from a host value with dispatch_depends_on_values() == false. The stages have different dispatch
// parameters: a stage that is skipped for some executions must still get its arguments and dispatch data computed
// when it runs for the first time, and nothing may be recomputed while the shapes stay the same.
TEST(external_op_multistage, execution_order_selected_by_host_value) {
    auto& engine = get_test_engine();
    ScriptedProvider::Script script;
    script.id = "Multistage.Select@test";
    script.host_reads = {1};
    script.values_dependent = false;
    script.stages = {ocl_stage("plus_one", kPlusOneSource, kXToYWithN), ocl_stage("double", kDoubleSource, kXToYWithN)};
    script.order = [](const RuntimeView& view, size_t) {
        const auto* selector = view.host_input(1);
        EXPECT_NE(selector, nullptr);
        return std::vector<uint32_t>{selector && selector->as_scalar<int32_t>() == 0 ? 0u : 1u};
    };
    script.dispatch = dispatch_plus_one_or_double;
    const auto provider = std::make_shared<ScriptedProvider>(script);

    auto network = build_scripted_network(engine, make_topology(false, true, script.id), make_config(engine), provider);
    auto x = make_f32(engine, 16);
    network->set_input_data("x", x);
    const auto x_values = read(x);

    // The first use of the second stage comes after several executions that skipped it
    const std::vector<int32_t> selectors = {0, 0, 0, 1, 1, 0, 1, 0};
    for (size_t run = 0; run < selectors.size(); ++run) {
        network->set_input_data("sel", make_i32(engine, selectors[run]));
        auto outputs = network->execute();
        const auto what = "execution " + std::to_string(run) + ", selector " + std::to_string(selectors[run]);
        if (selectors[run] == 0) {
            expect_values(read(outputs.at("ext").get_memory()), x_values, [](float v) {
                return v + 1.0f;
            }, what);
        } else {
            expect_values(read(outputs.at("ext").get_memory()), x_values, [](float v) {
                return v * 2.0f;
            }, what);
        }
    }

    // Shapes did not change and dispatch does not depend on values: every stage is dispatched once
    EXPECT_EQ(provider->dispatch_calls(0), 1u);
    EXPECT_EQ(provider->dispatch_calls(1), 1u);
}

// A host value that changes the global work size and the scalars: the dispatch is recomputed for every execution.
TEST(external_op_multistage, host_value_changes_dispatch_static_shape) {
    auto& engine = get_test_engine();
    ScriptedProvider::Script script;
    script.id = "Multistage.HostBlock@test";
    script.host_reads = {1};
    script.stages = {ocl_stage("block", kBlockSource, {{ArgKind::INPUT, 0}, {ArgKind::OUTPUT, 0}, {ArgKind::SCALAR, 0}, {ArgKind::SCALAR, 1}})};
    script.dispatch = [](uint32_t, const RuntimeView& view, DispatchSpec& out) {
        const size_t n = view.inputs.at(0).element_count();
        const auto block = view.host_input(1)->as_scalar<uint32_t>();
        out.lws = {1, 1, 1};
        out.gws = {(n + block - 1) / block, 1, 1};
        out.scalars = {Scalar::make_u32(static_cast<uint32_t>(n)), Scalar::make_u32(block)};
    };
    const auto provider = std::make_shared<ScriptedProvider>(script);

    auto network = build_scripted_network(engine, make_topology(false, true, script.id), make_config(engine), provider);
    auto x = make_f32(engine, 16);
    network->set_input_data("x", x);
    const auto x_values = read(x);

    const std::vector<int32_t> blocks = {2, 4, 8, 1, 4, 4, 2};
    for (size_t run = 0; run < blocks.size(); ++run) {
        network->set_input_data("sel", make_i32(engine, blocks[run]));
        auto outputs = network->execute();
        const float block = static_cast<float>(blocks[run]);
        expect_values(read(outputs.at("ext").get_memory()), x_values, [block](float v) {
            return v + block;
        }, "execution " + std::to_string(run) + ", block " + std::to_string(blocks[run]));
    }
    EXPECT_GE(provider->dispatch_calls(0), blocks.size());
}

TEST(external_op_multistage, host_value_changes_dispatch_dynamic_shape) {
    auto& engine = get_test_engine();
    ScriptedProvider::Script script;
    script.id = "Multistage.HostBlockDynamic@test";
    script.host_reads = {1};
    script.stages = {ocl_stage("block", kBlockSource, {{ArgKind::INPUT, 0}, {ArgKind::OUTPUT, 0}, {ArgKind::SCALAR, 0}, {ArgKind::SCALAR, 1}})};
    script.dispatch = [](uint32_t, const RuntimeView& view, DispatchSpec& out) {
        const size_t n = view.inputs.at(0).element_count();
        const auto block = view.host_input(1)->as_scalar<uint32_t>();
        out.lws = {1, 1, 1};
        out.gws = {(n + block - 1) / block, 1, 1};
        out.scalars = {Scalar::make_u32(static_cast<uint32_t>(n)), Scalar::make_u32(block)};
    };
    const auto provider = std::make_shared<ScriptedProvider>(script);

    auto network = build_scripted_network(engine, make_topology(true, true, script.id), make_config(engine), provider);

    // Same shape with a new value, then new shapes with new values
    const std::vector<std::pair<size_t, int32_t>> runs = {{16, 4}, {16, 2}, {16, 4}, {24, 8}, {24, 3}, {10, 4}, {10, 5}};
    for (size_t run = 0; run < runs.size(); ++run) {
        const auto [n, block] = runs[run];
        auto x = make_f32(engine, n);
        network->set_input_data("x", x);
        network->set_input_data("sel", make_i32(engine, block));
        auto outputs = network->execute();
        expect_values(read(outputs.at("ext").get_memory()), read(x), [block](float v) {
            return v + static_cast<float>(block);
        }, "execution " + std::to_string(run) + ", n " + std::to_string(n) + ", block " + std::to_string(block));
    }
}

// A scratch buffer of the operation is written by the first stage and read by the second one.
TEST(external_op_multistage, internal_buffer_is_shared_between_stages) {
    auto& engine = get_test_engine();
    ScriptedProvider::Script script;
    script.id = "Multistage.Scratch@test";
    script.stages = {ocl_stage("to_scratch", kToScratchSource, {{ArgKind::INPUT, 0}, {ArgKind::INTERNAL, 0}, {ArgKind::SCALAR, 0}}),
                     ocl_stage("from_scratch", kFromScratchSource, {{ArgKind::INTERNAL, 0}, {ArgKind::OUTPUT, 0}, {ArgKind::SCALAR, 0}})};
    script.buffers = [](const RuntimeView& view) {
        EXPECT_TRUE(view.host_inputs.empty());
        return std::vector<BufferSpec>{{view.inputs.at(0).element_count(), ov::element::f32}};
    };
    script.dispatch = [](uint32_t, const RuntimeView& view, DispatchSpec& out) {
        const size_t n = view.inputs.at(0).element_count();
        out.lws = {1, 1, 1};
        out.gws = {n, 1, 1};
        out.scalars = {Scalar::make_u32(static_cast<uint32_t>(n))};
    };
    const auto provider = std::make_shared<ScriptedProvider>(script);

    const auto check = [&](bool dynamic, const std::vector<size_t>& sizes) {
        auto network = build_scripted_network(engine, make_topology(dynamic, false, script.id), make_config(engine), provider);
        for (const auto n : sizes) {
            auto x = make_f32(engine, n);
            network->set_input_data("x", x);
            auto outputs = network->execute();
            expect_values(read(outputs.at("ext").get_memory()), read(x), [](float v) {
                return v * 3.0f + 1.0f;
            }, std::string(dynamic ? "dynamic" : "static") + " shape, n " + std::to_string(n));
        }
    };
    check(false, {16, 16});
    check(true, {16, 40, 8});
}

// A provider must return at least one stage and only valid stage indices: the plugin reports the violation.
TEST(external_op_multistage, empty_execution_order_throws) {
    auto& engine = get_test_engine();
    ScriptedProvider::Script script;
    script.id = "Multistage.EmptyOrder@test";
    script.stages = {ocl_stage("plus_one", kPlusOneSource, kXToYWithN), ocl_stage("double", kDoubleSource, kXToYWithN)};
    script.order = [](const RuntimeView&, size_t) {
        return std::vector<uint32_t>{};
    };
    script.dispatch = dispatch_plus_one_or_double;
    const auto provider = std::make_shared<ScriptedProvider>(script);

    const auto message = error_of([&] {
        auto network = build_scripted_network(engine, make_topology(false, false, script.id), make_config(engine), provider);
        network->set_input_data("x", make_f32(engine, 16));
        network->execute();
    });
    EXPECT_NE(message.find("execution order must contain at least one stage"), std::string::npos) << message;
}

// The CM gate lives in the plugin: a provider whose validate() accepts the node (it does not reject CM itself) but whose
// make_stages() returns a CM stage is rejected with use_cm=false, before any kernel is built or dispatched.
TEST(external_op_multistage, cm_stage_is_rejected_by_the_plugin_when_use_cm_is_off) {
    auto& engine = get_test_engine();
    ScriptedProvider::Script script;
    script.id = "Multistage.CmGate@test";
    script.stages = {ocl_stage("cm_stage", kPlusOneSource, kXToYWithN)};
    script.stages[0].language = KernelLanguage::CM;
    script.dispatch = dispatch_plus_one_or_double;
    const auto provider = std::make_shared<ScriptedProvider>(script);
    auto config = make_config(engine);
    config.set_property(ov::intel_gpu::use_cm(false));

    const auto message = error_of([&] {
        auto network = build_scripted_network(engine, make_topology(false, false, script.id), config, provider);
        network->set_input_data("x", make_f32(engine, 16));
        network->execute();
    });
    EXPECT_NE(message.find("uses KernelLanguage::CM, but CM is not available on this device (use_cm=0"), std::string::npos) << message;
    EXPECT_EQ(provider->dispatch_calls(0), 0u);
}

TEST(external_op_multistage, out_of_range_stage_index_throws) {
    auto& engine = get_test_engine();
    ScriptedProvider::Script script;
    script.id = "Multistage.BadIndex@test";
    script.stages = {ocl_stage("plus_one", kPlusOneSource, kXToYWithN), ocl_stage("double", kDoubleSource, kXToYWithN)};
    script.order = [](const RuntimeView&, size_t n_stages) {
        return std::vector<uint32_t>{0u, static_cast<uint32_t>(n_stages)};
    };
    script.dispatch = dispatch_plus_one_or_double;
    const auto provider = std::make_shared<ScriptedProvider>(script);

    const auto message = error_of([&] {
        auto network = build_scripted_network(engine, make_topology(false, false, script.id), make_config(engine), provider);
        network->set_input_data("x", make_f32(engine, 16));
        network->execute();
    });
    EXPECT_NE(message.find("invalid stage index 2"), std::string::npos) << message;
}
