// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <intel_gpu/primitives/convolution.hpp>
#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/hyper_connection_pre.hpp>
#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/reorder.hpp>
#include <vector>

#include "hyper_connection_pre_inst.h"
#include "program_wrapper.h"
#include "random_generator.hpp"
#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;

TEST(hyper_connection_pre_gpu, validate_dynamic_inputs_at_dispatch) {
    program prog(get_test_engine());
    const std::vector<input_info> inputs{input_info("res"), input_info("fn"), input_info("scale"), input_info("base")};
    const std::vector<ov::PartialShape> shapes{{1, -1}, {-1, -1}, {-1}, {-1}};
    auto& node = prog.get_or_create(std::make_shared<hyper_connection_pre>("read", inputs, 4, 4, 20, 1e-6f, 1e-6f));
    for (size_t i = 0; i < inputs.size(); ++i) {
        auto& input = prog.get_or_create(std::make_shared<input_layout>(inputs[i].pid,
            layout{shapes[i], data_types::f32, format::bfyx}));
        program_wrapper::add_connection(prog, input, node);
    }
    auto params = *node.get_kernel_impl_params();
    auto infer = [&]() {
        return hyper_connection_pre_inst::calc_output_layouts<ov::PartialShape>(node.as<hyper_connection_pre>(), params);
    };
    EXPECT_EQ(infer().at(0).get_partial_shape(), (ov::PartialShape{1, 4}));
    const std::vector<ov::PartialShape> valid{{1, 16}, {24, 16}, {3}, {24}};
    const std::vector<ov::PartialShape> invalid{{1, 8}, {24, 8}, {1}, {23}};
    for (size_t i = 0; i < inputs.size(); ++i)
        params.input_layouts[i] = layout{valid[i], data_types::f32, format::bfyx};
    EXPECT_EQ(infer().at(2).get_partial_shape(), (ov::PartialShape{1, 4, 4}));
    for (size_t i = 0; i < inputs.size(); ++i) {
        SCOPED_TRACE(i);
        params.input_layouts[i] = layout{invalid[i], data_types::f32, format::bfyx};
        EXPECT_THROW(infer(), ov::Exception);
        params.input_layouts[i] = layout{valid[i], data_types::f32, format::bfyx};
    }
}

TEST(hyper_connection_pre_gpu, reject_broadcasted_dynamic_gain_and_fn) {
    program prog(get_test_engine());
    const std::vector<input_info> inputs{input_info("res"),
                                         input_info("product"),
                                         input_info("scale"),
                                         input_info("base"),
                                         input_info("gain"),
                                         input_info("fn")};
    const std::vector<ov::PartialShape> shapes{{1, 16}, {24, 16}, {3}, {24}, {-1}, {24, -1}};
    auto& node = prog.get_or_create(std::make_shared<hyper_connection_pre>("read", inputs, 4, 4, 20, 1e-6f, 1e-6f));
    for (size_t i = 0; i < inputs.size(); ++i) {
        auto& input = prog.get_or_create(std::make_shared<input_layout>(inputs[i].pid, layout{shapes[i], data_types::f32, format::bfyx}));
        program_wrapper::add_connection(prog, input, node);
    }
    auto params = *node.get_kernel_impl_params();
    const auto infer = [&](int gain_width, int fn_width) {
        params.input_layouts[4] = layout{ov::PartialShape{gain_width}, data_types::f32, format::bfyx};
        params.input_layouts[5] = layout{ov::PartialShape{24, fn_width}, data_types::f32, format::bfyx};
        return hyper_connection_pre_inst::calc_output_layouts<ov::PartialShape>(node.as<hyper_connection_pre>(), params);
    };
    EXPECT_EQ(infer(16, 16).at(0).get_partial_shape(), (ov::PartialShape{1, 4}));
    EXPECT_THROW(infer(1, 16), ov::Exception);
    EXPECT_THROW(infer(16, 1), ov::Exception);
}

TEST(hyper_connection_pre_gpu, prepare_padding_adds_reorder_before_conv) {
    tests::random_generator rg(GET_SUITE_NAME);
    auto& engine = get_test_engine();
    auto weights_mem = engine.allocate_memory({{8, 8, 3, 3}, data_types::f16, format::bfyx});
    set_values(weights_mem, rg.generate_random_4d<ov::float16>(8, 8, 3, 3, -1, 1));
    topology topo;
    topo.add(input_layout("res", layout{ov::PartialShape{1, 8, 6, 16}, data_types::f16, format::bfyx}));
    topo.add(input_layout("fn", layout{ov::PartialShape{24, 16}, data_types::f16, format::bfyx}));
    topo.add(input_layout("scale", layout{ov::PartialShape{3}, data_types::f16, format::bfyx}));
    topo.add(input_layout("base", layout{ov::PartialShape{24}, data_types::f16, format::bfyx}));
    topo.add(hyper_connection_pre("hc_pre", {input_info("res"), input_info("fn"), input_info("scale"), input_info("base")}, 4, 4, 20, 1e-6f, 1e-6f));
    topo.add(data("weight", weights_mem));
    topo.add(convolution("conv", input_info("hc_pre", 0), "weight", "", 1, {1, 1}, {1, 1}, {1, 1}, {1, 1}, false));
    topo.add(reorder("output", input_info("conv"), format::bfyx, data_types::f32));
    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    network::ptr net;
    ASSERT_NO_THROW(net = std::make_shared<network>(engine, topo, config));
    const auto& read = net->get_program()->get_node("hc_pre");
    EXPECT_FALSE(static_cast<bool>(read.get_output_layout(0).data_padding));
}
