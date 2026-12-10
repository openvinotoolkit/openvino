// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cmath>
#include <intel_gpu/primitives/activation.hpp>
#include <intel_gpu/primitives/convolution.hpp>
#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/deconvolution.hpp>
#include <intel_gpu/primitives/eltwise.hpp>
#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/reorder.hpp>
#include <intel_gpu/primitives/reshape.hpp>
#include <intel_gpu/primitives/shape_of.hpp>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "convolution_inst.h"
#include "intel_gpu/runtime/compilation_context.hpp"
#include "primitive_inst.h"
#include "random_generator.hpp"
#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;

namespace {

// When a dynamic model gets a new input shape, the first primitive that has to create its static impl synchronously also
// creates the static oneDNN impls of the following convolutions/deconvolutions on worker threads, from their predicted
// layouts, if at least two are needed (network::create_static_impls_ahead()). Execution then takes them instead of creating
// them.
class static_impls_ahead : public ::testing::Test {
public:
    void SetUp() override {
        if (!get_test_engine().get_device_info().supports_immad) {
            GTEST_SKIP() << "Static impls are only created ahead for oneDNN convolutions";
        }
        if (program::make_task_executor(get_test_default_config(get_test_engine()))->get_streams_num() < 2) {
            GTEST_SKIP() << "Static impls are only created ahead with at least two task executor streams";
        }
        rg.set_seed(GET_SUITE_NAME);
    }

protected:
    // Random values in [-range, range] with a resolution of 1/k
    memory::ptr make_random(const layout& l, double range, int k) {
        auto mem = get_test_engine().allocate_memory(l);
        if (l.data_type == data_types::f32) {
            set_values(mem, rg.generate_random_1d<float>(l.count(), -range, range, k));
        } else {
            set_values(mem, rg.generate_random_1d<ov::float16>(l.count(), -range, range, k));
        }
        return mem;
    }

    memory::ptr make_weights(const ov::PartialShape& shape, data_types type = data_types::f16) {
        const layout weights_layout{shape, type, format::bfyx};
        // Keeps the outputs near unit scale for every fan-in
        const double range = 3.0 / std::sqrt(static_cast<double>(weights_layout.count() / shape[0].get_length()));
        return make_random(weights_layout, range, 64);
    }

    memory::ptr make_input(int64_t height, int64_t width, data_types type = data_types::f16) {
        return make_random({ov::PartialShape{1, 16, height, width}, type, format::bfyx}, 1.0, 8);
    }

    struct conv_chain_weights {
        memory::ptr conv1;
        memory::ptr conv2;
        memory::ptr conv3;
        memory::ptr deconv;
    };

    conv_chain_weights make_conv_chain_weights() {
        return {make_weights({32, 16, 3, 3}), make_weights({32, 32, 3, 3}), make_weights({16, 32, 1, 1}), make_weights({16, 16, 2, 2})};
    }

    // Each network needs its own topology: on dGPU, transfer_memory_to_device() resets the mem of the data primitives.
    static topology make_conv_chain(const conv_chain_weights& weights) {
        topology topo;
        topo.add(input_layout("input", layout{ov::PartialShape{1, 16, ov::Dimension::dynamic(), ov::Dimension::dynamic()}, data_types::f16, format::bfyx}));
        topo.add(data("conv1_weights", weights.conv1));
        topo.add(convolution("conv1", input_info("input"), "conv1_weights", "", 1, {1, 1}, {1, 1}, {1, 1}, {1, 1}, false));
        topo.add(activation("relu1", input_info("conv1"), activation_func::relu));
        topo.add(data("conv2_weights", weights.conv2));
        topo.add(convolution("conv2", input_info("relu1"), "conv2_weights", "", 1, {2, 2}, {1, 1}, {1, 1}, {1, 1}, false));
        topo.add(activation("relu2", input_info("conv2"), activation_func::relu));
        topo.add(data("conv3_weights", weights.conv3));
        topo.add(convolution("conv3", input_info("relu2"), "conv3_weights", "", 1, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false));
        topo.add(data("deconv_weights", weights.deconv));
        topo.add(deconvolution("deconv", input_info("conv3"), "deconv_weights", "", {2, 2}, {0, 0}, {1, 1}));
        topo.add(reorder("output", input_info("deconv"), format::bfyx, data_types::f32));
        return topo;
    }

    static network::ptr build_network(const topology& topo, size_t creation_threads, ExecutionConfig config = get_test_default_config(get_test_engine())) {
        config.set_property(ov::intel_gpu::optimize_data(true));
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        config.set_property(ov::intel_gpu::runtime_impl_creation_threads(creation_threads));
        return std::make_shared<network>(get_test_engine(), topo, config);
    }

    static std::vector<float> run(network& net, const memory::ptr& input) {
        net.set_input_data("input", input);
        auto outputs = net.execute();
        auto output = outputs.at("output");
        auto mem = output.get_memory();
        mem_lock<float, mem_lock_type::read> lock(mem, get_test_stream());
        // Dynamic outputs may sit in a larger, preallocated buffer
        return std::vector<float>(lock.data(), lock.data() + output.get_layout().count());
    }

    static size_t count_cached_impls(network& net, const primitive_id& id) {
        net.get_program()->get_compilation_context().wait_all();
        const auto keys = net.get_program()->get_implementations_cache().get_all_keys();
        return std::count_if(keys.begin(), keys.end(), [&id](const kernel_impl_params& params) {
            return params.desc != nullptr && params.desc->id == id;
        });
    }

    tests::random_generator rg;
};

TEST_F(static_impls_ahead, conv_chain_uses_impls_created_ahead) {
    const auto weights = make_conv_chain_weights();
    auto net = build_network(make_conv_chain(weights), 2);
    // The reference creates every static impl when execution reaches its primitive
    auto ref_net = build_network(make_conv_chain(weights), 0);

    const std::vector<primitive_id> candidates = {"conv1", "conv2", "conv3", "deconv"};
    for (const auto& id : candidates) {
        ASSERT_TRUE(net->get_primitive(id)->can_create_static_impl_ahead()) << id;
    }

    std::set<std::pair<int64_t, int64_t>> seen;
    for (const auto& [height, width] : std::vector<std::pair<int64_t, int64_t>>{{24, 40}, {32, 32}, {24, 40}, {17, 9}}) {
        const auto input = make_input(height, width);
        const auto used_before = net->get_static_impls_used_ahead();
        const auto expected = run(*ref_net, input);
        const auto actual = run(*net, input);
        // Same impl params give the same oneDNN primitives
        ASSERT_EQ(expected, actual) << height << "x" << width;

        const auto used = net->get_static_impls_used_ahead() - used_before;
        if (seen.insert({height, width}).second) {
            // All but the first convolution, which triggers the creation, use an impl created ahead
            EXPECT_GE(used, candidates.size() - 1) << height << "x" << width;
        } else {
            // A repeated shape finds its impls in the cache
            EXPECT_EQ(used, 0u) << height << "x" << width;
        }
        for (const auto& id : candidates) {
            EXPECT_TRUE(net->get_primitive(id)->get_impl()->is_onednn()) << id;
        }
    }
    EXPECT_EQ(ref_net->get_static_impls_used_ahead(), 0u);

    // An impl created ahead enters the cache when it is used, like a newly created one: one impl per node and shape
    for (const auto& id : candidates) {
        EXPECT_EQ(count_cached_impls(*net, id), seen.size()) << id;
        EXPECT_EQ(count_cached_impls(*ref_net, id), seen.size()) << id;
    }
}

// create() of a oneDNN convolution with zero points converts them in the shared data node, so it is not done on a worker
TEST_F(static_impls_ahead, conv_with_zero_points_is_not_created_ahead) {
    auto& engine = get_test_engine();
    auto weights = engine.allocate_memory({ov::PartialShape{16, 16, 3, 3}, data_types::i8, format::bfyx});
    set_values(weights, rg.generate_random_1d<int8_t>(weights->get_layout().count(), -4, 4));
    auto a_zp = engine.allocate_memory({ov::PartialShape{1, 1, 1, 1}, data_types::u8, format::bfyx});
    set_values<uint8_t>(a_zp, {2});

    topology topo(input_layout("input", layout{ov::PartialShape{1, 16, ov::Dimension::dynamic(), ov::Dimension::dynamic()}, data_types::u8, format::bfyx}),
                  data("weights", weights),
                  data("a_zp", a_zp),
                  convolution("conv", input_info("input"), "weights", "", "", "a_zp", "", 1, {1, 1}, {1, 1}, {1, 1}, {1, 1}, false, data_types::f32),
                  reorder("output", input_info("conv"), format::bfyx, data_types::f32));
    auto net = build_network(topo, 2);

    const auto& node = net->get_primitive("conv")->get_node();
    ASSERT_TRUE(node.is_dynamic());
    ASSERT_EQ(node.get_preferred_impl_type(), impl_types::onednn);
    ASSERT_TRUE(node.as<convolution>().activations_zero_points_term());
    ASSERT_FALSE(net->get_primitive("conv")->can_create_static_impl_ahead());

    auto input = engine.allocate_memory({ov::PartialShape{1, 16, 8, 8}, data_types::u8, format::bfyx});
    set_values(input, rg.generate_random_1d<uint8_t>(input->get_layout().count(), 0, 8));
    net->set_input_data("input", input);
    net->execute();
    EXPECT_TRUE(net->get_primitive("conv")->get_impl()->is_onednn());
    EXPECT_EQ(net->get_static_impls_used_ahead(), 0u);
}

// The impls created ahead stay out of the implementations cache until they are used, so even a cache that holds a single
// impl does not evict them before execution reaches their primitives
TEST_F(static_impls_ahead, impls_created_ahead_are_not_evicted_from_cache) {
    const auto weights = make_conv_chain_weights();
    auto config = get_test_default_config(get_test_engine());
    config.set_property(ov::intel_gpu::impls_cache_capacity(1));
    auto net = build_network(make_conv_chain(weights), 2, config);
    auto ref_net = build_network(make_conv_chain(weights), 0);

    for (const auto& [height, width] : std::vector<std::pair<int64_t, int64_t>>{{24, 40}, {32, 32}, {17, 9}}) {
        const auto input = make_input(height, width);
        const auto used_before = net->get_static_impls_used_ahead();
        const auto expected = run(*ref_net, input);
        ASSERT_EQ(expected, run(*net, input)) << height << "x" << width;
        // All but conv1, which triggers the creation
        EXPECT_GE(net->get_static_impls_used_ahead() - used_before, 3u) << height << "x" << width;
    }
}

// With a binary post-op on an f32 constant followed by a linear eltwise, create_onednn_primitive_attributes() folds the
// eltwise into the constant in place (program_node::try_optimize_post_ops()), so it must not run again for an impl created ahead
TEST_F(static_impls_ahead, conv_with_fused_f32_constant_is_not_created_ahead) {
    const auto conv1_weights = make_weights({32, 16, 3, 3}, data_types::f32);
    const auto conv2_weights = make_weights({32, 32, 3, 3}, data_types::f32);
    const auto conv3_weights = make_weights({32, 32, 3, 3}, data_types::f32);
    const auto conv4_weights = make_weights({16, 32, 1, 1}, data_types::f32);
    const auto scale_values = rg.generate_random_1d<float>(32, 0.5, 2);
    auto make_topology = [&]() {
        // Each network gets its own constant, as the folding changes it
        auto scale = get_test_engine().allocate_memory({ov::PartialShape{1, 32, 1, 1}, data_types::f32, format::bfyx});
        set_values(scale, scale_values);
        return topology(
            input_layout("input", layout{ov::PartialShape{1, 16, ov::Dimension::dynamic(), ov::Dimension::dynamic()}, data_types::f32, format::bfyx}),
            data("conv1_weights", conv1_weights),
            convolution("conv1", input_info("input"), "conv1_weights", "", 1, {1, 1}, {1, 1}, {1, 1}, {1, 1}, false),
            data("conv2_weights", conv2_weights),
            convolution("conv2", input_info("conv1"), "conv2_weights", "", 1, {1, 1}, {1, 1}, {1, 1}, {1, 1}, false),
            data("scale", scale),
            eltwise("scale_mul", {input_info("conv2"), input_info("scale")}, eltwise_mode::prod),
            activation("negative", input_info("scale_mul"), activation_func::negative),
            data("conv3_weights", conv3_weights),
            convolution("conv3", input_info("negative"), "conv3_weights", "", 1, {1, 1}, {1, 1}, {1, 1}, {1, 1}, false),
            data("conv4_weights", conv4_weights),
            convolution("conv4", input_info("conv3"), "conv4_weights", "", 1, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false),
            reorder("output", input_info("conv4"), format::bfyx, data_types::f32));
    };
    // f32 convolutions do not prefer oneDNN
    auto config = get_test_default_config(get_test_engine());
    const ov::intel_gpu::ImplementationDesc onednn_conv = {format::b_fs_yx_fsv16, "", impl_types::onednn};
    config.set_property(ov::intel_gpu::force_implementations(
        ov::intel_gpu::ImplForcingMap{{"conv1", onednn_conv}, {"conv2", onednn_conv}, {"conv3", onednn_conv}, {"conv4", onednn_conv}}));
    auto net = build_network(make_topology(), 2, config);
    auto ref_net = build_network(make_topology(), 0, config);

    const auto& conv2 = net->get_primitive("conv2")->get_node();
    ASSERT_EQ(conv2.get_preferred_impl_type(), impl_types::onednn);
    ASSERT_EQ(conv2.get_fused_primitives().size(), 2u);
    ASSERT_FALSE(net->get_primitive("conv2")->can_create_static_impl_ahead());
    for (const auto& id : {"conv1", "conv3", "conv4"}) {
        ASSERT_TRUE(net->get_primitive(id)->can_create_static_impl_ahead()) << id;
    }

    std::set<std::pair<int64_t, int64_t>> seen;
    for (const auto& [height, width] : std::vector<std::pair<int64_t, int64_t>>{{24, 40}, {32, 32}, {24, 40}, {17, 9}}) {
        const auto input = make_input(height, width, data_types::f32);
        const auto used_before = net->get_static_impls_used_ahead();
        // Both networks fold their constant the same number of times
        const auto expected = run(*ref_net, input);
        ASSERT_EQ(expected, run(*net, input)) << height << "x" << width;
        EXPECT_TRUE(net->get_primitive("conv2")->get_impl()->is_onednn());

        const auto used = net->get_static_impls_used_ahead() - used_before;
        if (seen.insert({height, width}).second) {
            // conv1 triggers the creation of the impls of conv3 and conv4, but not of conv2
            EXPECT_EQ(used, 2u) << height << "x" << width;
        } else {
            EXPECT_EQ(used, 0u) << height << "x" << width;
        }
    }
}

// Prediction reads shape data only when it is final and in host memory. A reshape pattern computed on the GPU needs a sync,
// and one in device memory a blocking copy, so prediction stops at the reshape and the convolution after it creates its
// static impl itself.
TEST_F(static_impls_ahead, prediction_reads_only_final_shape_data_in_host_memory) {
    auto& engine = get_test_engine();
    if (!engine.supports_allocation(allocation_type::usm_host) || !engine.supports_allocation(allocation_type::usm_device)) {
        GTEST_SKIP() << "Needs usm_host and usm_device allocations";
    }
    const auto conv1_weights = make_weights({32, 16, 3, 3});
    const auto conv2_weights = make_weights({32, 32, 3, 3});
    const auto conv3_weights = make_weights({32, 32, 1, 1});
    const auto conv4_weights = make_weights({16, 16, 1, 1});
    // Reshapes [1, 32, H, W] to [1, 16, 2H, W]
    const layout pattern_layout{ov::PartialShape{4}, data_types::i32, format::bfyx};
    auto make_pattern = [&](allocation_type type, const std::vector<int32_t>& values) {
        auto mem = engine.allocate_memory(pattern_layout, type);
        set_values(mem, values);
        return mem;
    };
    const auto host_pattern = make_pattern(allocation_type::usm_host, {0, 16, -1, 0});
    const auto device_pattern = make_pattern(allocation_type::usm_device, {0, 16, -1, 0});
    const auto pattern_zero = make_pattern(allocation_type::usm_host, {0, 0, 0, 0});

    enum class pattern_source { gpu, host_constant, device_constant };
    // Returns the number of impls created ahead that execution used, for each new input shape
    auto run_with_pattern = [&](pattern_source source) {
        auto make_topology = [&]() {
            topology topo(
                input_layout("input", layout{ov::PartialShape{1, 16, ov::Dimension::dynamic(), ov::Dimension::dynamic()}, data_types::f16, format::bfyx}),
                data("conv1_weights", conv1_weights),
                convolution("conv1", input_info("input"), "conv1_weights", "", 1, {1, 1}, {1, 1}, {1, 1}, {1, 1}, false),
                data("conv2_weights", conv2_weights),
                convolution("conv2", input_info("conv1"), "conv2_weights", "", 1, {1, 1}, {1, 1}, {1, 1}, {1, 1}, false),
                data("conv3_weights", conv3_weights),
                convolution("conv3", input_info("conv2"), "conv3_weights", "", 1, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false),
                reshape("reshape", input_info("conv3"), input_info("pattern"), true, ov::PartialShape::dynamic(4)),
                data("conv4_weights", conv4_weights),
                convolution("conv4", input_info("reshape"), "conv4_weights", "", 1, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false),
                reorder("output", input_info("conv4"), format::bfyx, data_types::f32));
            if (source == pattern_source::gpu) {
                topo.add(input_layout("pattern_input", pattern_layout),
                         data("pattern_zero", pattern_zero),
                         eltwise("pattern", {input_info("pattern_input"), input_info("pattern_zero")}, eltwise_mode::sum));
            } else if (source == pattern_source::host_constant) {
                topo.add(data("pattern", host_pattern));
            } else {
                // Skips transfer_memory_to_device(), which would move a shape dependency to host memory
                topo.add(data("pattern", device_pattern, true));
            }
            return topo;
        };
        auto net = build_network(make_topology(), 2);
        auto ref_net = build_network(make_topology(), 0);
        if (source == pattern_source::gpu) {
            net->set_input_data("pattern_input", host_pattern);
            ref_net->set_input_data("pattern_input", host_pattern);
            const auto* pattern_impl = net->get_primitive("pattern")->get_impl();
            EXPECT_TRUE(pattern_impl != nullptr && !pattern_impl->is_cpu());
        } else {
            const auto expected_type = source == pattern_source::host_constant ? allocation_type::usm_host : allocation_type::usm_device;
            EXPECT_EQ(net->get_primitive("pattern")->output_memory().get_allocation_type(), expected_type);
        }
        EXPECT_TRUE(net->get_primitive("conv4")->can_create_static_impl_ahead());
        // The reshape is optimized out, but its first execution still creates its static impl, and that can predict the
        // convolution after it. Count from the second execution on.
        const auto first_input = make_input(8, 8);
        const auto first_expected = run(*ref_net, first_input);
        EXPECT_EQ(first_expected, run(*net, first_input));

        std::vector<size_t> used_for_new_shapes;
        std::set<std::pair<int64_t, int64_t>> seen;
        for (const auto& [height, width] : std::vector<std::pair<int64_t, int64_t>>{{24, 40}, {32, 32}, {24, 40}, {17, 9}}) {
            const auto input = make_input(height, width);
            const auto used_before = net->get_static_impls_used_ahead();
            const auto expected = run(*ref_net, input);
            EXPECT_EQ(expected, run(*net, input)) << height << "x" << width;
            const auto used = net->get_static_impls_used_ahead() - used_before;
            if (seen.insert({height, width}).second) {
                used_for_new_shapes.push_back(used);
            } else {
                EXPECT_EQ(used, 0u) << height << "x" << width;
            }
        }
        return used_for_new_shapes;
    };

    const auto host_constant = run_with_pattern(pattern_source::host_constant);
    const auto gpu = run_with_pattern(pattern_source::gpu);
    const auto device_constant = run_with_pattern(pattern_source::device_constant);
    ASSERT_EQ(host_constant.size(), 3u);
    ASSERT_EQ(gpu.size(), host_constant.size());
    ASSERT_EQ(device_constant.size(), host_constant.size());
    for (size_t i = 0; i < host_constant.size(); ++i) {
        // conv2 and conv3, before the reshape, are created ahead with any pattern
        EXPECT_GE(gpu[i], 2u) << i;
        // conv4, after it, only with a constant pattern in host memory
        EXPECT_EQ(gpu[i] + 1, host_constant[i]) << i;
        EXPECT_EQ(device_constant[i] + 1, host_constant[i]) << i;
    }
}

// A single impl would be created alone while the inference thread waits, so it is left to its primitive
TEST_F(static_impls_ahead, single_impl_is_not_created_ahead) {
    const auto conv1_weights = make_weights({32, 16, 3, 3});
    const auto conv2_weights = make_weights({16, 32, 1, 1});
    auto make_topology = [&]() {
        return topology(
            input_layout("input", layout{ov::PartialShape{1, 16, ov::Dimension::dynamic(), ov::Dimension::dynamic()}, data_types::f16, format::bfyx}),
            data("conv1_weights", conv1_weights),
            convolution("conv1", input_info("input"), "conv1_weights", "", 1, {1, 1}, {1, 1}, {1, 1}, {1, 1}, false),
            data("conv2_weights", conv2_weights),
            convolution("conv2", input_info("conv1"), "conv2_weights", "", 1, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false),
            reorder("output", input_info("conv2"), format::bfyx, data_types::f32));
    };
    auto net = build_network(make_topology(), 2);
    auto ref_net = build_network(make_topology(), 0);
    ASSERT_TRUE(net->get_primitive("conv2")->can_create_static_impl_ahead());

    for (const auto& [height, width] : std::vector<std::pair<int64_t, int64_t>>{{24, 40}, {32, 32}, {17, 9}}) {
        const auto input = make_input(height, width);
        const auto expected = run(*ref_net, input);
        ASSERT_EQ(expected, run(*net, input)) << height << "x" << width;
        EXPECT_TRUE(net->get_primitive("conv2")->get_impl()->is_onednn());
    }
    // conv1 triggers the prediction, which finds only conv2
    EXPECT_EQ(net->get_static_impls_used_ahead(), 0u);
}

// With one task executor stream, the impls would be created one after another while the inference thread waits
TEST_F(static_impls_ahead, impls_are_not_created_ahead_with_one_stream) {
    const auto weights = make_conv_chain_weights();
    auto config = get_test_default_config(get_test_engine());
    config.set_property(ov::compilation_num_threads(1));
    auto net = build_network(make_conv_chain(weights), 2, config);
    auto ref_net = build_network(make_conv_chain(weights), 0);
    ASSERT_EQ(net->get_program()->get_task_executor()->get_streams_num(), 1);

    for (const auto& [height, width] : std::vector<std::pair<int64_t, int64_t>>{{24, 40}, {32, 32}, {17, 9}}) {
        const auto input = make_input(height, width);
        const auto expected = run(*ref_net, input);
        ASSERT_EQ(expected, run(*net, input)) << height << "x" << width;
    }
    EXPECT_EQ(net->get_static_impls_used_ahead(), 0u);
}

// conv1 and conv2 have equal impl params, so the impl created ahead for conv2 is the one that conv1, the trigger, needs: conv1
// takes it, and conv2 then finds it in the implementations cache
TEST_F(static_impls_ahead, trigger_takes_impl_created_ahead_for_equal_params) {
    const auto conv1_weights = make_weights({16, 16, 3, 3});
    const auto conv2_weights = make_weights({16, 16, 3, 3});
    const auto conv3_weights = make_weights({32, 16, 1, 1});
    auto make_topology = [&]() {
        return topology(
            input_layout("input", layout{ov::PartialShape{1, 16, ov::Dimension::dynamic(), ov::Dimension::dynamic()}, data_types::f16, format::bfyx}),
            data("conv1_weights", conv1_weights),
            convolution("conv1", input_info("input"), "conv1_weights", "", 1, {1, 1}, {1, 1}, {1, 1}, {1, 1}, false),
            data("conv2_weights", conv2_weights),
            convolution("conv2", input_info("conv1"), "conv2_weights", "", 1, {1, 1}, {1, 1}, {1, 1}, {1, 1}, false),
            data("conv3_weights", conv3_weights),
            convolution("conv3", input_info("conv2"), "conv3_weights", "", 1, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false),
            reorder("output", input_info("conv3"), format::bfyx, data_types::f32));
    };
    auto net = build_network(make_topology(), 2);
    auto ref_net = build_network(make_topology(), 0);

    std::set<std::pair<int64_t, int64_t>> seen;
    for (const auto& [height, width] : std::vector<std::pair<int64_t, int64_t>>{{24, 40}, {32, 32}, {24, 40}, {17, 9}}) {
        const auto input = make_input(height, width);
        const auto used_before = net->get_static_impls_used_ahead();
        const auto expected = run(*ref_net, input);
        ASSERT_EQ(expected, run(*net, input)) << height << "x" << width;

        const auto used = net->get_static_impls_used_ahead() - used_before;
        if (seen.insert({height, width}).second) {
            // conv1 triggers the creation of the impls of conv2 and conv3 and takes the one of conv2
            EXPECT_EQ(used, 2u) << height << "x" << width;
        } else {
            EXPECT_EQ(used, 0u) << height << "x" << width;
        }
    }
    // In both networks conv2 uses the cache entries of conv1
    for (auto* n : {net.get(), ref_net.get()}) {
        EXPECT_EQ(count_cached_impls(*n, "conv1"), seen.size());
        EXPECT_EQ(count_cached_impls(*n, "conv2"), 0u);
        EXPECT_EQ(count_cached_impls(*n, "conv3"), seen.size());
    }
}

// A primitive looks for another static impl only if its input layouts or the output layout from shape inference change. Otherwise it
// keeps the impl it has, even if the implementations cache has evicted the entry of that impl, so an impl created ahead for it would
// never be used
TEST_F(static_impls_ahead, impls_are_not_created_ahead_for_primitives_that_keep_their_impl) {
    const auto conv1_weights = make_weights({32, 16, 3, 3});
    const auto conv2_weights = make_weights({32, 32, 3, 3});
    const auto conv3_weights = make_weights({16, 32, 1, 1});
    const auto deconv_weights = make_weights({16, 16, 2, 2});
    auto make_topology = [&]() {
        return topology(
            input_layout("input", layout{ov::PartialShape{1, 16, ov::Dimension::dynamic(), ov::Dimension::dynamic()}, data_types::f16, format::bfyx}),
            data("conv1_weights", conv1_weights),
            // With a stride of 2, 25 and 26 rows both give 13 rows, 27 rows give 14
            convolution("conv1", input_info("input"), "conv1_weights", "", 1, {2, 2}, {1, 1}, {1, 1}, {1, 1}, false),
            activation("relu1", input_info("conv1"), activation_func::relu),
            data("conv2_weights", conv2_weights),
            convolution("conv2", input_info("relu1"), "conv2_weights", "", 1, {1, 1}, {1, 1}, {1, 1}, {1, 1}, false),
            activation("relu2", input_info("conv2"), activation_func::relu),
            data("conv3_weights", conv3_weights),
            convolution("conv3", input_info("relu2"), "conv3_weights", "", 1, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false),
            data("deconv_weights", deconv_weights),
            deconvolution("deconv", input_info("conv3"), "deconv_weights", "", {2, 2}, {0, 0}, {1, 1}),
            reorder("output", input_info("deconv"), format::bfyx, data_types::f32));
    };
    auto config = get_test_default_config(get_test_engine());
    // A single entry leaves out the impls of conv2 and conv3, so their cache misses do not tell that they need a new impl
    config.set_property(ov::intel_gpu::impls_cache_capacity(1));
    auto net = build_network(make_topology(), 2, config);
    auto ref_net = build_network(make_topology(), 0);

    struct step {
        int64_t height;
        int64_t width;
        bool downstream_layouts_change;
    };
    for (const auto& [height, width, downstream_layouts_change] : std::vector<step>{{25, 24, true}, {26, 24, false}, {27, 24, true}}) {
        const auto input = make_input(height, width);
        const auto created_before = net->get_static_impls_created_ahead();
        const auto used_before = net->get_static_impls_used_ahead();
        const auto expected = run(*ref_net, input);
        ASSERT_EQ(expected, run(*net, input)) << height << "x" << width;

        const auto created = net->get_static_impls_created_ahead() - created_before;
        const auto used = net->get_static_impls_used_ahead() - used_before;
        if (downstream_layouts_change) {
            // All but conv1, which triggers the creation
            EXPECT_EQ(created, 3u) << height << "x" << width;
            EXPECT_EQ(used, 3u) << height << "x" << width;
        } else {
            // conv2, conv3 and deconv keep their impls
            EXPECT_EQ(created, 0u) << height << "x" << width;
            EXPECT_EQ(used, 0u) << height << "x" << width;
        }
    }
}

// A deconvolution can get another output layout from the values of its output_shape input while its input layouts stay the same.
// It then looks for another impl, which is created ahead like the others. The shapes come from shape_of nodes, which have CPU impls
// and run before conv, the trigger.
TEST_F(static_impls_ahead, deconvolutions_with_new_output_shape_are_created_ahead) {
    auto& engine = get_test_engine();
    if (!engine.supports_allocation(allocation_type::usm_host)) {
        GTEST_SKIP() << "Needs usm_host allocations";
    }
    const auto conv_weights = make_weights({16, 16, 3, 3});
    const auto deconv_a_weights = make_weights({16, 16, 2, 2});
    const auto deconv_b_weights = make_weights({16, 16, 2, 2});
    // Keeps the shape of the input, and puts conv after the shape_of nodes in every processing order
    auto pattern = engine.allocate_memory({ov::PartialShape{4}, data_types::i32, format::bfyx}, allocation_type::usm_host);
    set_values<int32_t>(pattern, {0, 0, 0, 0});
    const layout source_layout{ov::PartialShape{ov::Dimension::dynamic(), ov::Dimension::dynamic()}, data_types::f16, format::bfyx};
    auto make_topology = [&]() {
        auto make_deconv = [](const primitive_id& id, const primitive_id& input, const primitive_id& weights, const primitive_id& output_shape) {
            auto deconv = deconvolution(id, input_info(input), weights, "", {2, 2}, {0, 0}, {1, 1});
            deconv.auto_pad = ov::op::PadType::SAME_UPPER;
            deconv.output_shape_id = input_info(output_shape);
            return deconv;
        };
        return topology(
            input_layout("input", layout{ov::PartialShape{1, 16, ov::Dimension::dynamic(), ov::Dimension::dynamic()}, data_types::f16, format::bfyx}),
            data("pattern", pattern),
            reshape("pre", input_info("input"), input_info("pattern"), true, ov::PartialShape::dynamic(4)),
            data("conv_weights", conv_weights),
            // With a stride of 2, 25 and 26 rows both give 13 rows
            convolution("conv", input_info("pre"), "conv_weights", "", 1, {2, 2}, {1, 1}, {1, 1}, {1, 1}, false),
            input_layout("source_a", source_layout),
            shape_of("shape_a", input_info("source_a"), data_types::i64),
            data("deconv_a_weights", deconv_a_weights),
            make_deconv("deconv_a", "conv", "deconv_a_weights", "shape_a"),
            input_layout("source_b", source_layout),
            shape_of("shape_b", input_info("source_b"), data_types::i64),
            data("deconv_b_weights", deconv_b_weights),
            make_deconv("deconv_b", "deconv_a", "deconv_b_weights", "shape_b"),
            reorder("output", input_info("deconv_b"), format::bfyx, data_types::f32));
    };
    auto net = build_network(make_topology(), 2);
    auto ref_net = build_network(make_topology(), 0);
    for (const auto& id : {"deconv_a", "deconv_b"}) {
        ASSERT_TRUE(net->get_primitive(id)->can_create_static_impl_ahead()) << id;
    }

    // Returns the number of impls created ahead that execution used. The output shape of deconv_a is the shape of source_a.
    auto run_step = [&](int64_t height, const std::vector<int64_t>& shape_a, const std::vector<int64_t>& shape_b) {
        const auto input = make_input(height, 24);
        const auto source_a = make_random({ov::PartialShape{shape_a[0], shape_a[1]}, data_types::f16, format::bfyx}, 1.0, 8);
        const auto source_b = make_random({ov::PartialShape{shape_b[0], shape_b[1]}, data_types::f16, format::bfyx}, 1.0, 8);
        for (auto* n : {net.get(), ref_net.get()}) {
            n->set_input_data("source_a", source_a);
            n->set_input_data("source_b", source_b);
        }
        const auto used_before = net->get_static_impls_used_ahead();
        const auto expected = run(*ref_net, input);
        EXPECT_EQ(expected, run(*net, input)) << height << "x24";
        return net->get_static_impls_used_ahead() - used_before;
    };
    // The first execution creates the static impl of the reshape, which can trigger a prediction as well
    run_step(25, {26, 24}, {52, 48});
    for (const auto& id : {"shape_a", "shape_b"}) {
        ASSERT_TRUE(net->get_primitive(id)->get_impl() != nullptr && net->get_primitive(id)->get_impl()->is_cpu()) << id;
    }
    // conv has the same 13 rows with 25 and 26 rows, so its output does not change. Only the output shapes of the deconvolutions
    // do, and conv, which gets a new impl, triggers the creation of the impls of both.
    EXPECT_EQ(run_step(26, {25, 24}, {50, 48}), 2u);
    // All impls are in the cache again
    EXPECT_EQ(run_step(25, {26, 24}, {52, 48}), 0u);
}

}  // namespace
