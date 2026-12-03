// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cmath>
#include <intel_gpu/primitives/activation.hpp>
#include <intel_gpu/primitives/convolution.hpp>
#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/deconvolution.hpp>
#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/reorder.hpp>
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
// layouts (network::create_static_impls_ahead()). Execution then takes them from the implementations cache.
class static_impls_ahead : public ::testing::Test {
public:
    void SetUp() override {
        if (!get_test_engine().get_device_info().supports_immad) {
            GTEST_SKIP() << "Static impls are only created ahead for oneDNN convolutions";
        }
        rg.set_seed(GET_SUITE_NAME);
    }

protected:
    memory::ptr make_weights(const ov::PartialShape& shape) {
        const layout weights_layout{shape, data_types::f16, format::bfyx};
        // Keeps the outputs near unit scale for every fan-in
        const double range = 3.0 / std::sqrt(static_cast<double>(weights_layout.count() / shape[0].get_length()));
        auto weights = get_test_engine().allocate_memory(weights_layout);
        set_values(weights, rg.generate_random_1d<ov::float16>(weights_layout.count(), -range, range, 64));
        return weights;
    }

    memory::ptr make_input(int64_t height, int64_t width) {
        const layout in_layout{ov::PartialShape{1, 16, height, width}, data_types::f16, format::bfyx};
        auto input = get_test_engine().allocate_memory(in_layout);
        set_values(input, rg.generate_random_1d<ov::float16>(in_layout.count(), -1, 1));
        return input;
    }

    topology make_conv_chain() {
        topology topo;
        topo.add(input_layout("input", layout{ov::PartialShape{1, 16, ov::Dimension::dynamic(), ov::Dimension::dynamic()}, data_types::f16, format::bfyx}));
        topo.add(data("conv1_weights", make_weights({32, 16, 3, 3})));
        topo.add(convolution("conv1", input_info("input"), "conv1_weights", "", 1, {1, 1}, {1, 1}, {1, 1}, {1, 1}, false));
        topo.add(activation("relu1", input_info("conv1"), activation_func::relu));
        topo.add(data("conv2_weights", make_weights({32, 32, 3, 3})));
        topo.add(convolution("conv2", input_info("relu1"), "conv2_weights", "", 1, {2, 2}, {1, 1}, {1, 1}, {1, 1}, false));
        topo.add(activation("relu2", input_info("conv2"), activation_func::relu));
        topo.add(data("conv3_weights", make_weights({16, 32, 1, 1})));
        topo.add(convolution("conv3", input_info("relu2"), "conv3_weights", "", 1, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false));
        topo.add(data("deconv_weights", make_weights({16, 16, 2, 2})));
        topo.add(deconvolution("deconv", input_info("conv3"), "deconv_weights", "", {2, 2}, {0, 0}, {1, 1}));
        topo.add(reorder("output", input_info("deconv"), format::bfyx, data_types::f32));
        return topo;
    }

    static network::ptr build_network(const topology& topo, size_t creation_threads) {
        auto config = get_test_default_config(get_test_engine());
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
    const auto topo = make_conv_chain();
    auto net = build_network(topo, 2);
    // The reference creates every static impl when execution reaches its primitive
    auto ref_net = build_network(topo, 0);

    const std::vector<primitive_id> candidates = {"conv1", "conv2", "conv3", "deconv"};
    for (const auto& id : candidates) {
        ASSERT_TRUE(net->get_primitive(id)->can_create_static_impl_ahead()) << id;
    }

    std::set<std::pair<int64_t, int64_t>> seen;
    for (const auto& [height, width] : std::vector<std::pair<int64_t, int64_t>>{{24, 40}, {32, 32}, {24, 40}, {17, 9}}) {
        const auto input = make_input(height, width);
        const auto created_before = net->get_static_impls_created_ahead();
        const auto expected = run(*ref_net, input);
        const auto actual = run(*net, input);
        // Same impl params give the same oneDNN primitives
        ASSERT_EQ(expected, actual) << height << "x" << width;

        const auto created = net->get_static_impls_created_ahead() - created_before;
        if (seen.insert({height, width}).second) {
            // All but the first convolution, which triggers the creation, find their impls in the cache
            EXPECT_GE(created, candidates.size() - 1) << height << "x" << width;
        } else {
            EXPECT_EQ(created, 0u) << height << "x" << width;
        }
        for (const auto& id : candidates) {
            EXPECT_TRUE(net->get_primitive(id)->get_impl()->is_onednn()) << id;
        }
    }
    EXPECT_EQ(ref_net->get_static_impls_created_ahead(), 0u);

    // One impl per shape: an impl created for wrongly predicted params would stay in the cache unused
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
    EXPECT_EQ(net->get_static_impls_created_ahead(), 0u);
}

}  // namespace
