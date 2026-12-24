// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// HW-free compilation round trip: compile a topology on the compile-only engine built from the test
// device's descriptor, import the blob on the test device without runtime compilation, and expect
// the same output as a regular compile.

#include "random_generator.hpp"
#include "test_utils.h"

#include <intel_gpu/primitives/activation.hpp>
#include <intel_gpu/primitives/convolution.hpp>
#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/eltwise.hpp>
#include <intel_gpu/primitives/fully_connected.hpp>
#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/reorder.hpp>

#include "common_utils/device_queries.hpp"
#include "intel_gpu/graph/serialization/binary_buffer.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "runtime/ocl/device_descriptor.hpp"
#include "runtime/ocl/ocloc_offline_compiler.hpp"
#include "runtime/ocl/offline_device.hpp"
#include "runtime/ocl/offline_engine.hpp"

#ifdef ENABLE_ONEDNN_FOR_GPU
#include <oneapi/dnnl/dnnl_ocl.hpp>
#endif

using namespace cldnn;
using namespace ::tests;

namespace {

using topology_builder = std::function<topology(engine&)>;

std::string make_descriptor(engine& engine, const ExecutionConfig& config) {
    std::string onednn_version;
    std::vector<uint8_t> onednn_device_info;
#ifdef ENABLE_ONEDNN_FOR_GPU
    if (engine.get_device_info().supports_immad) {
        engine.create_onednn_engine(config);
        onednn_device_info = dnnl::ocl_interop::get_engine_cache_blob(engine.get_onednn_engine());
        onednn_version = ocl::onednn_fingerprint();
    }
#endif
    ocl::device_probes probes{query_microkernels_supported(engine, config),
                              query_register_file_size_option_supported(engine, config)};
    return ocl::serialize_device_info(engine.get_device_info(), probes, onednn_version, onednn_device_info);
}

std::vector<uint8_t> read_bytes(memory::ptr mem) {
    std::vector<uint8_t> bytes(mem->size());
    mem->copy_to(get_test_stream(), bytes.data(), 0, 0, bytes.size(), true);
    return bytes;
}

class hw_free_roundtrip : public ::testing::Test {
protected:
    void SetUp() override {
        if (!ocloc::load_ocloc().ok())
            GTEST_SKIP() << "libocloc is not available (set OV_GPU_OCLOC_PATH)";
    }

    // Runs `build` compiled online and HW-free (exported, then imported), and checks both outputs are bit-exact.
    void run(const topology_builder& build,
             const layout& input_layout,
             const primitive_id& output_id,
             ExecutionConfig config,
             const ov::AnyMap& export_options = {}) {
        auto& engine = get_test_engine();
        tests::random_generator rg(GET_SUITE_NAME);
        auto input = engine.allocate_memory(input_layout);
        set_values(input, rg.generate_random_1d<ov::float16>(input_layout.count(), -1, 1));

        network online(engine, build(engine), config);
        online.set_input_data("input", input);
        const auto ref = read_bytes(online.execute().at(output_id).get_memory());

        const auto desc = make_descriptor(engine, config);
        auto device = std::make_shared<ocl::offline_device>(ocl::make_offline_device_info(desc),
                                                            ocl::deserialize_device_probes(desc),
                                                            ocl::make_offline_onednn_device_info(desc));
        ocl::offline_engine offline_engine(device);
        auto export_config = config;
        export_config.set_property(ov::intel_gpu::offline_compile(true));
        export_config.set_property(export_options);

        membuf blob;
        {
            std::ostream out(&blob);
            BinaryOutputBuffer ob(out);
            auto stream = offline_engine.create_stream(export_config);
            ob.set_stream(stream.get());
            program::build_program(offline_engine, build(offline_engine), export_config)->save(ob);
        }

        auto import_config = config;
        import_config.set_property(ov::intel_gpu::disallow_runtime_compilation(true));
        std::istream in(&blob);
        BinaryInputBuffer ib(in, engine);
        auto imported = std::make_shared<program>(engine, import_config);
        imported->load(ib);
        network hw_free(imported);
        hw_free.set_input_data("input", input);
        EXPECT_EQ(read_bytes(hw_free.execute().at(output_id).get_memory()), ref);
    }
};

const layout fc_input{ov::PartialShape{16, 512}, data_types::f16, format::bfyx};

// Two FCs whose weights need a layout reorder, so the reorders are deferred to import.
topology fc_chain(engine& engine) {
    tests::random_generator rg("hw_free_fc_chain");
    topology t;
    t.add(input_layout("input", fc_input));
    for (const auto& [id, src] : {std::pair<std::string, std::string>{"fc0", "input"}, {"fc1", "fc0"}}) {
        auto weights = engine.allocate_memory({ov::PartialShape{512, 512}, data_types::f16, format::bfyx});
        set_values(weights, rg.generate_random_1d<ov::float16>(512 * 512, -1, 1));
        t.add(data(id + "_weights", weights));
        t.add(fully_connected(id, input_info(src), id + "_weights"));
    }
    t.add(reorder("output", input_info("fc1"), format::bfyx, data_types::f32));
    return t;
}

}  // namespace

TEST_F(hw_free_roundtrip, eltwise_with_constant) {
    const layout in_layout{ov::PartialShape{1, 16, 8, 8}, data_types::f16, format::bfyx};
    auto build = [&](engine& engine) {
        tests::random_generator rg("hw_free_eltwise");
        auto bias = engine.allocate_memory(in_layout);
        set_values(bias, rg.generate_random_1d<ov::float16>(in_layout.count(), -1, 1));
        topology t;
        t.add(input_layout("input", in_layout));
        t.add(data("bias", bias));
        t.add(eltwise("sum", {input_info("input"), input_info("bias")}, eltwise_mode::sum));
        t.add(activation("relu", input_info("sum"), activation_func::relu));
        t.add(reorder("output", input_info("relu"), format::bfyx, data_types::f32));
        return t;
    };
    run(build, in_layout, "output", get_test_default_config(get_test_engine()));
}

TEST_F(hw_free_roundtrip, fc_ocl_deferred_weights) {
    auto config = get_test_default_config(get_test_engine());
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
        {"fc0", {format::bfyx, "", impl_types::ocl}},
        {"fc1", {format::bfyx, "", impl_types::ocl}}}));
    run(fc_chain, fc_input, "output", config);
}

#ifdef GPU_DEBUG_CONFIG
TEST_F(hw_free_roundtrip, fc_ocl_serial_ocloc) {
    auto config = get_test_default_config(get_test_engine());
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
        {"fc0", {format::bfyx, "", impl_types::ocl}},
        {"fc1", {format::bfyx, "", impl_types::ocl}}}));
    run(fc_chain, fc_input, "output", config, {ov::intel_gpu::serial_ocloc_compile(true)});
}
#endif

#ifdef ENABLE_ONEDNN_FOR_GPU
TEST_F(hw_free_roundtrip, fc_onednn) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad)
        GTEST_SKIP() << "oneDNN FC needs XMX";
    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
        {"fc0", {format::bfyx, "", impl_types::onednn}},
        {"fc1", {format::bfyx, "", impl_types::onednn}}}));
    run(fc_chain, fc_input, "output", config);
}
#endif

TEST_F(hw_free_roundtrip, convolution) {
    const layout in_layout{ov::PartialShape{1, 16, 14, 14}, data_types::f16, format::bfyx};
    auto build = [&](engine& engine) {
        tests::random_generator rg("hw_free_conv");
        auto weights = engine.allocate_memory({ov::PartialShape{32, 16, 3, 3}, data_types::f16, format::bfyx});
        set_values(weights, rg.generate_random_1d<ov::float16>(32 * 16 * 3 * 3, -1, 1));
        topology t;
        t.add(input_layout("input", in_layout));
        t.add(data("weights", weights));
        t.add(convolution("conv", input_info("input"), "weights", "", 1, {1, 1}, {1, 1}, {1, 1}, {1, 1}, false));
        t.add(reorder("output", input_info("conv"), format::bfyx, data_types::f32));
        return t;
    };
    run(build, in_layout, "output", get_test_default_config(get_test_engine()));
}
