// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// A runtime extension kernel (external_op) reads its inputs and writes its outputs as dense arrays. The graph passes
// must not hand it padded inputs (padding requested by neighbouring OpenCL convolutions, in-place crop views) and must
// not merge padding into its outputs. The tests use an in-process kernel provider and force OpenCL convolutions, so
// that the padding paths are reached on every device.

#include "convolution_inst.h"
#include "crop_inst.h"
#include "data_inst.h"
#include "external_op_inst.h"
#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/convolution.hpp"
#include "intel_gpu/primitives/crop.hpp"
#include "intel_gpu/primitives/external_op.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/primitives/reorder.hpp"
#include "intel_gpu/runtime/extension_registry.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "openvino/runtime/extension/gpu_extension_api.hpp"
#include "openvino/core/except.hpp"
#include "random_generator.hpp"
#include "reorder_inst.h"
#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;

namespace {

using namespace ov::intel_gpu::ext;

// out = in, one stage, dense f32 tensors
class CopyProvider final : public IGpuKernelProvider {
public:
    std::string content_hash() const override {
        return "dense-io-test-1";
    }
    bool validate(const NodeView& view) const override {
        return view.inputs.size() == 1 && view.inputs[0].type == ov::element::f32;
    }
    std::vector<TensorDesc> infer_outputs(const NodeView& view) const override {
        return {view.inputs.at(0)};
    }
    std::vector<StageSpec> make_stages(const NodeView&) const override {
        StageSpec stage;
        stage.name = "copy";
        stage.language = KernelLanguage::OCL;
        stage.source = "__kernel void KERNEL_NAME(const __global float* restrict x, __global float* restrict y, uint n) {\n"
                       "    const uint i = get_global_id(0);\n"
                       "    if (i < n) {\n"
                       "        y[i] = x[i];\n"
                       "    }\n"
                       "}\n";
        stage.args = {{ArgKind::INPUT, 0}, {ArgKind::OUTPUT, 0}, {ArgKind::SCALAR, 0}};
        return {stage};
    }
    void dispatch(uint32_t, const RuntimeView& view, DispatchSpec& out) const override {
        const size_t n = view.outputs.at(0).element_count();
        out.lws = {64, 1, 1};
        out.gws = {(n + 63) / 64 * 64, 1, 1};
        out.scalars = {Scalar::make_u32(static_cast<uint32_t>(n))};
    }
};

class TestExtension final : public GpuExtension {
public:
    bool bind(IGpuExtensionRegistry& registry, std::string& error) const override {
        // "ExtRoundTrip" is the type of the primitive the serialization test deserializes.
        return registry.register_provider(ov::DiscreteTypeInfo{"DenseIoCopy", "test"}, std::make_shared<CopyProvider>(), error) &&
               registry.register_provider(ov::DiscreteTypeInfo{"ExtRoundTrip", "ve1"}, std::make_shared<CopyProvider>(), error);
    }
};

// A copy provider that records the views it gets in infer_outputs() and in make_stages().
class InferProbeProvider final : public IGpuKernelProvider {
public:
    std::string content_hash() const override {
        return "infer-probe-test-1";
    }
    bool validate(const NodeView& view) const override {
        return m_copy.validate(view);
    }
    std::vector<TensorDesc> infer_outputs(const NodeView& view) const override {
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_views.push_back(view);
        }
        return m_copy.infer_outputs(view);
    }
    std::vector<StageSpec> make_stages(const NodeView& view) const override {
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_stage_views.push_back(view);
        }
        return m_copy.make_stages(view);
    }
    void dispatch(uint32_t stage_idx, const RuntimeView& view, DispatchSpec& out) const override {
        m_copy.dispatch(stage_idx, view, out);
    }

    std::vector<NodeView> views() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_views;
    }

    std::vector<NodeView> stage_views() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_stage_views;
    }

private:
    CopyProvider m_copy;
    mutable std::mutex m_mutex;
    mutable std::vector<NodeView> m_views;
    mutable std::vector<NodeView> m_stage_views;
};

class InferProbeExtension final : public GpuExtension {
public:
    explicit InferProbeExtension(std::shared_ptr<const IGpuKernelProvider> provider) : m_provider(std::move(provider)) {}
    bool bind(IGpuExtensionRegistry& registry, std::string& error) const override {
        return registry.register_provider(ov::DiscreteTypeInfo{"InferProbe", "test"}, m_provider, error);
    }

private:
    std::shared_ptr<const IGpuKernelProvider> m_provider;
};

// With `has_conv`, the topology contains a convolution with id "conv" that is forced to the OpenCL implementation.
ExecutionConfig make_config(engine& engine, bool has_conv = true) {
    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    if (has_conv) {
        config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"conv", {format::bfyx, "", impl_types::ocl}}}));
    }
    return config;
}

// A plain cldnn program build: runtime extensions do not take part in it (the ProgramBuilder resolves the providers of
// its external ops, a hand-built topology carries them in the primitive).
program::ptr make_program(engine& engine, const topology& topology, const ExecutionConfig& config) {
    return program::build_program(engine, topology, config, false, false, false);
}

// The primitive holds the provider it was created with (the ProgramBuilder resolves it during compilation): the
// provider of "DenseIoCopy@test" is the TestExtension binding.
external_op copy_op(const primitive_id& id, const input_info& input) {
    static const auto provider = std::make_shared<CopyProvider>();
    return external_op(id, {input}, ov::DiscreteTypeInfo{"DenseIoCopy", "test"}, provider, {}, 1, {data_types::f32}, {});
}

std::vector<float> read(const memory::ptr& mem) {
    mem_lock<float, mem_lock_type::read> lock(mem, get_test_stream());
    return {lock.begin(), lock.end()};
}

}  // namespace

// The producer of the extension kernel is shared with a padded OpenCL convolution: the kernel must get a dense copy.
TEST(external_op_dense_io, padded_producer_is_not_fed_to_the_kernel) {
    tests::random_generator rg(GET_SUITE_NAME);
    auto& engine = get_test_engine();
    const layout in_layout{{1, 4, 8, 8}, data_types::f32, format::bfyx};
    auto input = engine.allocate_memory(in_layout);
    set_values(input, rg.generate_random_1d<float>(in_layout.count(), -1, 1));
    auto weights = engine.allocate_memory({{4, 4, 3, 3}, data_types::f32, format::bfyx});
    set_values(weights, rg.generate_random_1d<float>(4 * 4 * 9, -1, 1));

    topology topology;
    topology.add(input_layout("input", in_layout));
    topology.add(data("weights", weights));
    topology.add(activation("producer", input_info("input"), activation_func::relu));
    topology.add(convolution("conv", input_info("producer"), "weights", "", 1, {1, 1}, {1, 1}, {1, 1}, {1, 1}, false));
    topology.add(copy_op("ext", input_info("producer")));

    network network(make_program(engine, topology, make_config(engine)));
    network.set_input_data("input", input);
    auto outputs = network.execute();

    const auto& ext = network.get_program()->get_node("ext");
    EXPECT_FALSE(ext.get_input_layout(0).data_padding);
    EXPECT_FALSE(ext.get_output_layout(0).data_padding);

    const auto in_values = read(input);
    const auto out_values = read(outputs.at("ext").get_memory());
    ASSERT_EQ(out_values.size(), in_values.size());
    for (size_t i = 0; i < in_values.size(); ++i) {
        ASSERT_FLOAT_EQ(out_values[i], std::max(in_values[i], 0.0f)) << "index " << i;
    }
}

// A padded OpenCL convolution consumes the output of the extension kernel: the padding must not be merged into it.
TEST(external_op_dense_io, padding_is_not_merged_into_the_kernel_output) {
    tests::random_generator rg(GET_SUITE_NAME);
    auto& engine = get_test_engine();
    const layout in_layout{{1, 4, 8, 8}, data_types::f32, format::bfyx};
    auto input = engine.allocate_memory(in_layout);
    set_values(input, rg.generate_random_1d<float>(in_layout.count(), -1, 1));
    auto weights = engine.allocate_memory({{4, 4, 3, 3}, data_types::f32, format::bfyx});
    set_values(weights, rg.generate_random_1d<float>(4 * 4 * 9, -1, 1));

    topology topology;
    topology.add(input_layout("input", in_layout));
    topology.add(data("weights", weights));
    topology.add(copy_op("ext", input_info("input")));
    topology.add(convolution("conv", input_info("ext"), "weights", "", 1, {1, 1}, {1, 1}, {1, 1}, {1, 1}, false));
    topology.add(activation("tap", input_info("ext"), activation_func::relu));

    network network(make_program(engine, topology, make_config(engine)));
    network.set_input_data("input", input);
    auto outputs = network.execute();

    const auto& ext = network.get_program()->get_node("ext");
    EXPECT_FALSE(ext.get_output_layout(0).data_padding);
    EXPECT_NE(network.get_program()->get_node("conv").get_dependency(0).id(), "ext");

    const auto in_values = read(input);
    const auto tap_values = read(outputs.at("tap").get_memory());
    ASSERT_EQ(tap_values.size(), in_values.size());
    for (size_t i = 0; i < in_values.size(); ++i) {
        ASSERT_FLOAT_EQ(tap_values[i], std::max(in_values[i], 0.0f)) << "index " << i;
    }
}

// A feature slice that is an in-place view (padded) is copied by a dense reorder before it is passed to the kernel.
TEST(external_op_dense_io, crop_feeding_the_kernel_is_not_in_place) {
    tests::random_generator rg(GET_SUITE_NAME);
    auto& engine = get_test_engine();
    const layout in_layout{{1, 6, 4, 4}, data_types::f32, format::bfyx};
    auto input = engine.allocate_memory(in_layout);
    set_values(input, rg.generate_random_1d<float>(in_layout.count(), -1, 1));

    topology topology;
    topology.add(input_layout("input", in_layout));
    topology.add(crop("crop", input_info("input"), tensor{1, 3, 4, 4}, tensor{0, 3, 0, 0}));
    topology.add(copy_op("ext", input_info("crop")));

    network network(make_program(engine, topology, make_config(engine, false)));
    network.set_input_data("input", input);
    auto outputs = network.execute();

    const auto& ext = network.get_program()->get_node("ext");
    EXPECT_FALSE(ext.get_input_layout(0).data_padding);
    EXPECT_TRUE(ext.get_dependency(0).is_type<reorder>());
    const auto in_values = read(input);
    const auto out_values = read(outputs.at("ext").get_memory());
    ASSERT_EQ(out_values.size(), 3u * 16u);
    for (size_t i = 0; i < out_values.size(); ++i) {
        ASSERT_FLOAT_EQ(out_values[i], in_values[3 * 16 + i]) << "index " << i;
    }
}

// The output of the kernel is shared by two consumers, an OpenCL convolution and an activation: the output of the
// kernel stays dense and each consumer keeps reading the layout it planned, through a reorder that carries the padding
// it asked for, so the padding is never folded back onto the dense kernel output. The numerical result is compared
// against the same network without the extension, so the copy kernel is checked against a reference, not against the
// raw input of a convolution.
TEST(external_op_dense_io, padding_is_not_folded_into_the_kernel_output) {
    tests::random_generator rg(GET_SUITE_NAME);
    auto& engine = get_test_engine();
    const layout in_layout{{1, 4, 8, 8}, data_types::f32, format::bfyx};
    auto input = engine.allocate_memory(in_layout);
    set_values(input, rg.generate_random_1d<float>(in_layout.count(), -1, 1));
    auto weights = engine.allocate_memory({{4, 4, 3, 3}, data_types::f32, format::bfyx});
    set_values(weights, rg.generate_random_1d<float>(4 * 4 * 9, -1, 1));

    // `with_extension`: both consumers read the extension kernel "producer"; the reference network keeps the identical
    // topology but replaces the kernel with a pass-through activation that has no effect on the values.
    const auto build = [&](bool with_extension, const ExecutionConfig& config) {
        topology topology;
        topology.add(input_layout("input", in_layout));
        topology.add(data("weights", weights));
        if (with_extension) {
            topology.add(copy_op("producer", input_info("input")));
        } else {
            topology.add(activation("producer", input_info("input"), activation_func::none));
        }
        topology.add(convolution("conv", input_info("producer"), "weights", "", 1, {1, 1}, {1, 1}, {1, 1}, {1, 1}, false));
        // A second consumer of the producer keeps the topology of both networks identical.
        topology.add(activation("tap", input_info("producer"), activation_func::relu));
        return network(make_program(engine, topology, config));
    };

    ExecutionConfig ext_config = make_config(engine, false);
    ext_config.set_property(ov::intel_gpu::force_implementations(
        ov::intel_gpu::ImplForcingMap{{"producer", {format::bfyx, "", impl_types::ocl}},
                                      {"conv", {format::bfyx, "", impl_types::ocl}}}));
    network ext_network = build(true, ext_config);
    ext_network.set_input_data("input", input);
    auto ext_outputs = ext_network.execute();

    ExecutionConfig ref_config = make_config(engine, false);
    ref_config.set_property(ov::intel_gpu::force_implementations(
        ov::intel_gpu::ImplForcingMap{{"producer", {format::bfyx, "", impl_types::ocl}},
                                      {"conv", {format::bfyx, "", impl_types::ocl}}}));
    network ref_network = build(false, ref_config);
    ref_network.set_input_data("input", input);
    auto ref_outputs = ref_network.execute();

    const auto& ext = ext_network.get_program()->get_node("producer");
    // Neither consumer may fold its padding into the dense kernel output.
    EXPECT_FALSE(ext.get_output_layout(0).data_padding);

    // The convolution reads through a reorder that carries the padding it asked for, or reads the dense output
    // directly; in both cases the layout handed to the convolution is the one the pass planned.
    const auto& conv_input = ext_network.get_program()->get_node("conv").get_dependency(0);
    if (conv_input.is_type<reorder>()) {
        EXPECT_EQ(conv_input.get_dependency(0).id(), "producer");
    } else {
        EXPECT_EQ(conv_input.id(), "producer");
        EXPECT_FALSE(conv_input.get_output_layout(0).data_padding);
    }

    // Numerical parity against the reference network without the extension.
    for (const auto& id : {"conv", "tap"}) {
        const auto ext_values = read(ext_outputs.at(id).get_memory());
        const auto ref_values = read(ref_outputs.at(id).get_memory());
        ASSERT_EQ(ext_values.size(), ref_values.size()) << id;
        for (size_t i = 0; i < ref_values.size(); ++i) {
            // A tolerance absorbs the layout-dependent floating-point rounding of the OpenCL convolution.
            ASSERT_NEAR(ext_values[i], ref_values[i], 1e-4f) << id << " index " << i;
        }
    }
}

// The reorder that produces the input of the kernel stays a real reorder: remove_redundant_reorders() may not reinterpret
// an fsv16 buffer as bfyx when every user of the reorder reads dense tensors, because it merges the feature padding that a
// dense reader cannot handle. The topology keeps the graph optimizer reachable (the producer is forced to OpenCL and a
// convolution shares the fsv16 buffer); with the guard in place the reorder feeding the kernel is never reinterpreted, so
// it reaches the kernel as a reorder node, which is asserted unconditionally (a conditional check would pass unnoticed
// once the topology stopped producing it).
TEST(external_op_dense_io, fsv16_reorder_feeding_the_kernel_is_not_reinterpreted) {
    tests::random_generator rg(GET_SUITE_NAME);
    auto& engine = get_test_engine();
    const layout in_layout{{1, 20, 1, 1}, data_types::f32, format::bfyx};
    auto input = engine.allocate_memory(in_layout);
    set_values(input, rg.generate_random_1d<float>(in_layout.count(), -1, 1));
    auto weights = engine.allocate_memory({{20, 20, 1, 1}, data_types::f32, format::bfyx});
    set_values(weights, rg.generate_random_1d<float>(20 * 20, -1, 1));

    topology topology;
    topology.add(input_layout("input", in_layout));
    topology.add(data("weights", weights));
    topology.add(reorder("to_fsv16", input_info("input"), format::b_fs_yx_fsv16, data_types::f32));
    topology.add(activation("producer", input_info("to_fsv16"), activation_func::relu));
    topology.add(convolution("conv", input_info("to_fsv16"), "weights", "", 1, {1, 1}, {1, 1}, {1, 1}, {1, 1}, false));
    topology.add(copy_op("ext", input_info("producer")));

    ExecutionConfig config = make_config(engine, false);
    config.set_property(ov::intel_gpu::force_implementations(
        ov::intel_gpu::ImplForcingMap{{"producer", {format::b_fs_yx_fsv16, "", impl_types::ocl}}}));
    network network(make_program(engine, topology, config));
    network.set_input_data("input", input);
    auto outputs = network.execute();

    // Without the guard the reorder is reinterpreted (can_be_optimized), the producer is fed a padded fsv16 buffer and the
    // kernel rejects it.
    const auto& ext = network.get_program()->get_node("ext");
    EXPECT_FALSE(ext.get_input_layout(0).data_padding);
    ASSERT_TRUE(ext.get_dependency(0).is_type<reorder>())
        << "the kernel must read through the reorder of the fsv16 buffer, got " << ext.get_dependency(0).id();
    EXPECT_FALSE(ext.get_dependency(0).can_be_optimized()) << "the reorder feeding the kernel was reinterpreted";

    const auto in_values = read(input);
    const auto out_values = read(outputs.at("ext").get_memory());
    ASSERT_EQ(out_values.size(), in_values.size());
    for (size_t i = 0; i < in_values.size(); ++i) {
        ASSERT_FLOAT_EQ(out_values[i], std::max(in_values[i], 0.0f)) << "index " << i;
    }
}

// A provider that reads a dimension where it must be known (a JIT define of make_stages()) gets an exception instead of a
// placeholder, so that a dynamic dimension cannot silently become 0 or -1 in a define.
TEST(external_op_stages, static_dim_rejects_a_dynamic_dimension) {
    const TensorDesc d{ov::element::f32, {1, -1}};
    EXPECT_EQ(d.static_dim(0), 1);
    EXPECT_THROW(d.static_dim(1), ov::Exception);
    EXPECT_THROW(d.static_dim(2), ov::Exception);
}

// Per-extension isolation: when two extensions claim the same operation type (the only registry key), it is conflicted (the
// first loaded extension never wins silently) and reported in `error`, while an unrelated healthy extension stays usable.
TEST(extension_registry, binding_failure_isolates_only_the_failing_extension) {
    std::string error;
    ov::intel_gpu::GpuExtensionRegistry::Ptr registry;
    ASSERT_NO_THROW(registry = ov::intel_gpu::GpuExtensionRegistry::create({std::make_shared<TestExtension>(),
                                                                            std::make_shared<TestExtension>(),
                                                                            std::make_shared<InferProbeExtension>(std::make_shared<InferProbeProvider>())},
                                                                           &error));
    ASSERT_NE(registry, nullptr);
    const ov::DiscreteTypeInfo conflicted_type{"DenseIoCopy", "test"};
    EXPECT_EQ(registry->find_provider(conflicted_type), nullptr);
    EXPECT_NE(registry->conflict_error(conflicted_type).find("DenseIoCopy"), std::string::npos);
    EXPECT_NE(error.find("DenseIoCopy"), std::string::npos) << error;

    const ov::DiscreteTypeInfo healthy_type{"InferProbe", "test"};
    EXPECT_NE(registry->find_provider(healthy_type), nullptr);
    EXPECT_TRUE(registry->conflict_error(healthy_type).empty());

    error.clear();
    const auto healthy = ov::intel_gpu::GpuExtensionRegistry::create({std::make_shared<TestExtension>()}, &error);
    ASSERT_NE(healthy, nullptr) << error;
    EXPECT_TRUE(error.empty());
    EXPECT_NE(healthy->find_provider(conflicted_type), nullptr);
}

// The attribute blob accepts exactly the canonical attribute types of openvino/runtime/extension/op_attributes.hpp.
TEST(external_op_attrs, non_canonical_types_are_rejected) {
    const std::vector<std::pair<std::string, ov::Any>> unsupported = {{"i32", int32_t{1}},
                                                                      {"u32", uint32_t{1}},
                                                                      {"u64", uint64_t{1}},
                                                                      {"f32", 1.5f},
                                                                      {"type", ov::element::f16},
                                                                      {"i32s", std::vector<int32_t>{1}},
                                                                      {"u64s", std::vector<uint64_t>{1}},
                                                                      {"f32s", std::vector<float>{1.5f}},
                                                                      {"bytes", std::vector<uint8_t>{1}}};
    for (const auto& [name, value] : unsupported) {
        try {
            external_op::encode_attrs({{name, value}});
            ADD_FAILURE() << "attribute '" << name << "' is accepted";
        } catch (const ov::Exception& e) {
            EXPECT_NE(std::string(e.what()).find("'" + name + "'"), std::string::npos) << e.what();
        }
    }
}

TEST(external_op_attrs, canonical_types_round_trip) {
    const ov::AnyMap attrs = {{"flag", true},
                              {"i64", int64_t{-9000000000}},
                              {"f64", 0.1},
                              {"text", std::string("abc")},
                              {"i64s", std::vector<int64_t>{-1, 7, 9000000000}},
                              {"f64s", std::vector<double>{0.25, 1e-300}},
                              {"texts", std::vector<std::string>{"x", "", "yz"}}};
    const auto blob = external_op::encode_attrs(attrs);
    const auto decoded = external_op::decode_attrs(blob);
    ASSERT_EQ(decoded.size(), attrs.size());
    EXPECT_EQ(decoded.at("flag").as<bool>(), true);
    EXPECT_EQ(decoded.at("i64").as<int64_t>(), int64_t{-9000000000});
    EXPECT_EQ(decoded.at("f64").as<double>(), 0.1);
    EXPECT_EQ(decoded.at("text").as<std::string>(), "abc");
    EXPECT_EQ(decoded.at("i64s").as<std::vector<int64_t>>(), (std::vector<int64_t>{-1, 7, 9000000000}));
    EXPECT_EQ(decoded.at("f64s").as<std::vector<double>>(), (std::vector<double>{0.25, 1e-300}));
    EXPECT_EQ(decoded.at("texts").as<std::vector<std::string>>(), (std::vector<std::string>{"x", "", "yz"}));
    // The blob is the source of truth for hashing and the model cache: encoding the decoded attributes is identical
    EXPECT_EQ(external_op::encode_attrs(decoded), blob);
}

namespace {

void expect_infer_views_have_device_and_no_outputs(engine& engine, const std::vector<NodeView>& views) {
    ASSERT_FALSE(views.empty());
    const auto& info = engine.get_device_info();
    for (const auto& view : views) {
        EXPECT_EQ(view.provider_id, "InferProbe@test");
        EXPECT_EQ(view.inputs.size(), 1u);
        EXPECT_TRUE(view.outputs.empty());
        EXPECT_FALSE(view.device.device_name.empty());
        EXPECT_EQ(view.device.device_name, info.dev_name);
        EXPECT_EQ(view.device.supports_fp16, info.supports_fp16);
        EXPECT_EQ(view.device.supports_immad, info.supports_immad);
    }
}

ExecutionConfig make_probe_config(engine& engine, const std::shared_ptr<const IGpuKernelProvider>& provider) {
    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    return config;
}

}  // namespace

// infer_outputs() gets the device capabilities and no output descriptors (static shapes).
TEST(external_op_infer_outputs, view_has_device_and_no_outputs_static_shape) {
    auto& engine = get_test_engine();
    const auto provider = std::make_shared<InferProbeProvider>();
    topology topology;
    topology.add(input_layout("x", {ov::PartialShape{1, 16}, data_types::f32, format::bfyx}));
    topology.add(external_op("ext", {input_info("x")}, ov::DiscreteTypeInfo{"InferProbe", "test"}, provider, {}, 1, {data_types::f32}, {}));

    network network(make_program(engine, topology, make_probe_config(engine, provider)));
    auto x = engine.allocate_memory({ov::PartialShape{1, 16}, data_types::f32, format::bfyx});
    set_values(x, std::vector<float>(16, 1.0f));
    network.set_input_data("x", x);
    network.execute();

    expect_infer_views_have_device_and_no_outputs(engine, provider->views());
}

// The same on the dynamic shape path, where infer_outputs() runs again for every new input shape.
TEST(external_op_infer_outputs, view_has_device_and_no_outputs_dynamic_shape) {
    auto& engine = get_test_engine();
    const auto provider = std::make_shared<InferProbeProvider>();
    topology topology;
    topology.add(input_layout("x", {ov::PartialShape{1, -1}, data_types::f32, format::bfyx}));
    topology.add(external_op("ext", {input_info("x")}, ov::DiscreteTypeInfo{"InferProbe", "test"}, provider, {}, 1, {data_types::f32}, {}));

    network network(make_program(engine, topology, make_probe_config(engine, provider)));
    for (const int64_t n : {16, 24}) {
        auto x = engine.allocate_memory({ov::PartialShape{1, n}, data_types::f32, format::bfyx});
        set_values(x, std::vector<float>(static_cast<size_t>(n), 2.0f));
        network.set_input_data("x", x);
        auto outputs = network.execute();
        EXPECT_EQ(outputs.at("ext").get_memory()->get_layout().count(), static_cast<size_t>(n));
    }

    const auto views = provider->views();
    expect_infer_views_have_device_and_no_outputs(engine, views);
    // Both shapes reached infer_outputs(): the last input dimension is seen as 16 and as 24
    bool saw16 = false;
    bool saw24 = false;
    for (const auto& view : views) {
        const auto& in = view.inputs.at(0);
        if (in.is_dynamic(1)) {
            continue;  // the make_stages() view of a dynamic node
        }
        saw16 |= in.static_dim(1) == 16;
        saw24 |= in.static_dim(1) == 24;
    }
    EXPECT_TRUE(saw16);
    EXPECT_TRUE(saw24);
}

// The SPI contract of a dynamic node: make_stages() is called once, for the node parameters, and sees a dynamic dimension
// as -1 (the same value validate() rejects and TensorDesc::static_dim() refuses to read). A stage therefore cannot be
// built for a run-time extent; such an extent has to travel as a scalar from dispatch(). This characterization test locks
// the host behavior: it is green when the stages are built from the node params and red if a path builds them from a
// run-time static shape instead.
TEST(external_op_stages, dynamic_node_sees_minus_one_in_make_stages) {
    auto& engine = get_test_engine();
    const auto provider = std::make_shared<InferProbeProvider>();
    topology topology;
    topology.add(input_layout("x", {ov::PartialShape{1, -1}, data_types::f32, format::bfyx}));
    topology.add(external_op("ext", {input_info("x")}, ov::DiscreteTypeInfo{"InferProbe", "test"}, provider, {}, 1, {data_types::f32}, {}));

    network network(make_program(engine, topology, make_probe_config(engine, provider)));
    for (const int64_t n : {16, 24}) {
        auto x = engine.allocate_memory({ov::PartialShape{1, n}, data_types::f32, format::bfyx});
        set_values(x, std::vector<float>(static_cast<size_t>(n), 2.0f));
        network.set_input_data("x", x);
        network.execute();
    }

    const auto stage_views = provider->stage_views();
    ASSERT_FALSE(stage_views.empty());
    for (const auto& view : stage_views) {
        ASSERT_FALSE(view.inputs.empty());
        EXPECT_EQ(view.inputs.at(0).rank(), 2u);
        EXPECT_EQ(view.inputs.at(0).static_dim(0), 1) << "make_stages() saw a run-time static shape";
        EXPECT_TRUE(view.inputs.at(0).is_dynamic(1)) << "make_stages() saw a run-time static shape";
    }
}

// The operation type of a deserialized external_op is reconstructed on demand from the stored strings: it never points
// into the storage of the source primitive, so cloning or destroying the source cannot dangle it.
TEST(external_op_serialization, op_type_survives_load_clone_and_source_destruction) {
    std::shared_ptr<external_op> loaded;
    {
        const external_op source("ext", {input_info("x")}, ov::DiscreteTypeInfo{"ExtRoundTrip", "ve1"}, nullptr, {{"scale", 2.5}}, 1,
                                 {data_types::f32}, {});
        std::stringstream stream;
        {
            BinaryOutputBuffer ob(stream);
            source.save(ob);
        }
        // The deserialization resolves the provider of the primitive in the context of the importing buffer.
        ov::intel_gpu::ExtensionContext ext_ctx{ov::intel_gpu::GpuExtensionRegistry::create({std::make_shared<TestExtension>()}), {}, {}};
        BinaryInputBuffer ib(stream, get_test_engine(), false, std::move(ext_ctx));
        loaded = std::make_shared<external_op>();
        loaded->load(ib);
    }
    // The source primitive, which owned the strings of its type info, is destroyed here.
    const std::shared_ptr<primitive> cloned = loaded->clone();
    loaded.reset();
    const auto clone = std::static_pointer_cast<cldnn::external_op>(cloned);
    const ov::DiscreteTypeInfo op_type = clone->op_type();
    EXPECT_EQ(std::string(op_type.name), "ExtRoundTrip");
    EXPECT_EQ(std::string(op_type.version_id), "ve1");
    EXPECT_EQ(op_type, (ov::DiscreteTypeInfo{"ExtRoundTrip", "ve1"}));
    EXPECT_EQ(derive_provider_id(op_type), "ExtRoundTrip@ve1");
    EXPECT_EQ(clone->attrs.at("scale").as<double>(), 2.5);
}
