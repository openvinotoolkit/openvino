// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <intel_gpu/primitives/convolution.hpp>
#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/hyper_connection_post.hpp>
#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/reorder.hpp>
#include <vector>

#include "hyper_connection_post_inst.h"
#include "ocl_v2/hyper_connection_post_ref.hpp"
#include "program_wrapper.h"
#include "random_generator.hpp"
#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;

namespace {

constexpr int64_t C = 4;
constexpr int64_t D = 4;

struct hc_post_shapes {
    ov::PartialShape y;
    ov::PartialShape residual;
    ov::PartialShape post;
    ov::PartialShape comb;
};

program_node& add_hc_post_node(program& prog, const hc_post_shapes& s, data_types dt = data_types::f32) {
    auto& y = prog.get_or_create(std::make_shared<input_layout>("y", layout{s.y, dt, format::get_default_format(s.y.size())}));
    auto& res = prog.get_or_create(std::make_shared<input_layout>("res", layout{s.residual, dt, format::get_default_format(s.residual.size())}));
    auto& post = prog.get_or_create(std::make_shared<input_layout>("post", layout{s.post, dt, format::get_default_format(s.post.size())}));
    auto& comb = prog.get_or_create(std::make_shared<input_layout>("comb", layout{s.comb, dt, format::get_default_format(s.comb.size())}));
    auto prim = std::make_shared<hyper_connection_post>("hc_post",
                                                        std::vector<input_info>{input_info("y"), input_info("res"), input_info("post"), input_info("comb")},
                                                        C,
                                                        D);
    auto& node = prog.get_or_create(prim);
    program_wrapper::add_connection(prog, y, node);
    program_wrapper::add_connection(prog, res, node);
    program_wrapper::add_connection(prog, post, node);
    program_wrapper::add_connection(prog, comb, node);
    return node;
}

std::vector<layout> calc_hc_post_layouts(const hc_post_shapes& s) {
    auto& engine = get_test_engine();
    program prog(engine);
    auto& node = add_hc_post_node(prog, s);
    return hyper_connection_post_inst::calc_output_layouts<ov::PartialShape>(node.as<hyper_connection_post>(), *node.get_kernel_impl_params());
}

}  // namespace

// The output shape comes from the core GatedResidual (MANIFOLD WRITE) shape inference, so dynamic inputs are
// validated once their runtime shapes are known.
TEST(hyper_connection_post_gpu, shape_infer_valid) {
    const hc_post_shapes static_shapes{{2, 3, D}, {2, 3, C * D}, {2, 3, C}, {2, 3, C, C}};
    auto res = calc_hc_post_layouts(static_shapes);
    ASSERT_EQ(res.size(), 1);
    EXPECT_EQ(res[0].get_partial_shape(), (ov::PartialShape{2, 3, C * D}));
    EXPECT_EQ(res[0].format, format::bfyx);
    EXPECT_EQ(res[0].data_type, data_types::f32);

    // Dynamic rows with a dynamic residual width: the output width is still C*D.
    const auto dyn = ov::Dimension::dynamic();
    const hc_post_shapes dynamic_shapes{{dyn, dyn, D}, {dyn, dyn, dyn}, {dyn, dyn, C}, {dyn, dyn, C, C}};
    res = calc_hc_post_layouts(dynamic_shapes);
    ASSERT_EQ(res.size(), 1);
    EXPECT_EQ(res[0].get_partial_shape(), (ov::PartialShape{dyn, dyn, C * D}));
}

TEST(hyper_connection_post_gpu, shape_infer_rejects_mismatched_shapes) {
    // Residual width 12 != C*D = 16: the kernel would read and write 32 elements of a 24-element tensor.
    EXPECT_ANY_THROW(calc_hc_post_layouts({{1, 2, D}, {1, 2, 12}, {1, 2, C}, {1, 2, C, C}}));
    // Wrong widths of Y, post and comb.
    EXPECT_ANY_THROW(calc_hc_post_layouts({{1, 2, D + 1}, {1, 2, C * D}, {1, 2, C}, {1, 2, C, C}}));
    EXPECT_ANY_THROW(calc_hc_post_layouts({{1, 2, D}, {1, 2, C * D}, {1, 2, C - 1}, {1, 2, C, C}}));
    EXPECT_ANY_THROW(calc_hc_post_layouts({{1, 2, D}, {1, 2, C * D}, {1, 2, C}, {1, 2, C, C + 1}}));
    // Row counts that differ between the inputs.
    EXPECT_ANY_THROW(calc_hc_post_layouts({{1, 3, D}, {1, 2, C * D}, {1, 2, C}, {1, 2, C, C}}));
    EXPECT_ANY_THROW(calc_hc_post_layouts({{1, 2, D}, {1, 2, C * D}, {2, 2, C}, {1, 2, C, C}}));
    EXPECT_ANY_THROW(calc_hc_post_layouts({{1, 2, D}, {1, 2, C * D}, {1, 2, C}, {1, 5, C, C}}));
}

namespace {

std::vector<float> hc_post_reference(const std::vector<float>& y,
                                     const std::vector<float>& res,
                                     const std::vector<float>& post,
                                     const std::vector<float>& comb,
                                     size_t rows) {
    std::vector<float> out(rows * C * D);
    for (size_t r = 0; r < rows; r++) {
        for (size_t d = 0; d < C; d++) {
            for (size_t e = 0; e < D; e++) {
                float acc = y[r * D + e] * post[r * C + d];
                for (size_t s = 0; s < C; s++) {
                    acc += comb[(r * C + s) * C + d] * res[(r * C + s) * D + e];
                }
                out[(r * C + d) * D + e] = acc;
            }
        }
    }
    return out;
}

network::ptr make_dynamic_hc_post_network() {
    auto& engine = get_test_engine();
    const auto dyn = ov::Dimension::dynamic();
    topology topo;
    topo.add(input_layout("y", layout{ov::PartialShape{dyn, dyn, D}, data_types::f32, format::bfyx}));
    topo.add(input_layout("res", layout{ov::PartialShape{dyn, dyn, dyn}, data_types::f32, format::bfyx}));
    topo.add(input_layout("post", layout{ov::PartialShape{dyn, dyn, C}, data_types::f32, format::bfyx}));
    topo.add(input_layout("comb", layout{ov::PartialShape{dyn, dyn, C, C}, data_types::f32, format::bfyx}));
    topo.add(hyper_connection_post("hc_post", {input_info("y"), input_info("res"), input_info("post"), input_info("comb")}, C, D));
    topo.add(reorder("output", input_info("hc_post"), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    return get_network(engine, topo, config, get_test_stream_ptr(), false);
}

}  // namespace

TEST(hyper_connection_post_gpu, dynamic_valid_and_mismatched_runtime_shapes) {
    tests::random_generator rg(GET_SUITE_NAME);
    auto& engine = get_test_engine();
    auto net = make_dynamic_hc_post_network();

    const size_t b = 1, t = 3, rows = b * t;
    auto y_data = rg.generate_random_1d<float>(rows * D, -1, 1);
    auto res_data = rg.generate_random_1d<float>(rows * C * D, -1, 1);
    auto post_data = rg.generate_random_1d<float>(rows * C, -1, 1);
    auto comb_data = rg.generate_random_1d<float>(rows * C * C, 0, 1);
    auto y_mem = engine.allocate_memory({ov::PartialShape{1, 3, D}, data_types::f32, format::bfyx});
    auto res_mem = engine.allocate_memory({ov::PartialShape{1, 3, C * D}, data_types::f32, format::bfyx});
    auto post_mem = engine.allocate_memory({ov::PartialShape{1, 3, C}, data_types::f32, format::bfyx});
    auto comb_mem = engine.allocate_memory({ov::PartialShape{1, 3, C, C}, data_types::f32, format::bfyx});
    set_values(y_mem, y_data);
    set_values(res_mem, res_data);
    set_values(post_mem, post_data);
    set_values(comb_mem, comb_data);

    net->set_input_data("y", y_mem);
    net->set_input_data("res", res_mem);
    net->set_input_data("post", post_mem);
    net->set_input_data("comb", comb_mem);
    auto outputs = net->execute();
    auto out_mem = outputs.at("output").get_memory();
    ASSERT_EQ(out_mem->get_layout().get_partial_shape(), (ov::PartialShape{1, 3, C * D}));
    cldnn::mem_lock<float, mem_lock_type::read> out(out_mem, get_test_stream());
    const auto expected = hc_post_reference(y_data, res_data, post_data, comb_data, rows);
    for (size_t i = 0; i < expected.size(); i++) {
        ASSERT_NEAR(out[i], expected[i], 1e-5F) << "i = " << i;
    }

    // Residual [1, 2, 12] with C = D = 4 must be rejected rather than produce a 24-element output.
    auto bad_y_mem = engine.allocate_memory({ov::PartialShape{1, 2, D}, data_types::f32, format::bfyx});
    auto bad_res_mem = engine.allocate_memory({ov::PartialShape{1, 2, 12}, data_types::f32, format::bfyx});
    auto bad_post_mem = engine.allocate_memory({ov::PartialShape{1, 2, C}, data_types::f32, format::bfyx});
    auto bad_comb_mem = engine.allocate_memory({ov::PartialShape{1, 2, C, C}, data_types::f32, format::bfyx});
    net->set_input_data("y", bad_y_mem);
    net->set_input_data("res", bad_res_mem);
    net->set_input_data("post", bad_post_mem);
    net->set_input_data("comb", bad_comb_mem);
    EXPECT_ANY_THROW(net->execute());

    // Independently dynamic row counts that do not match.
    auto net2 = make_dynamic_hc_post_network();
    net2->set_input_data("y", y_mem);
    net2->set_input_data("res", res_mem);
    net2->set_input_data("post", post_mem);
    net2->set_input_data("comb", bad_comb_mem);
    EXPECT_ANY_THROW(net2->execute());
}

// The reference kernel ignores offsets and pitches: validate must reject padded inputs and outputs.
TEST(hyper_connection_post_gpu, ref_validate_rejects_padding) {
    auto& engine = get_test_engine();
    const hc_post_shapes shapes{{2, 3, D}, {2, 3, C * D}, {2, 3, C}, {2, 3, C, C}};
    ov::intel_gpu::ocl::HyperConnectionPostRef ref_manager(shape_types::any);

    {
        program prog(engine);
        auto& node = add_hc_post_node(prog, shapes);
        node.recalc_output_layout();
        EXPECT_TRUE(ref_manager.validate(node));
        node.set_output_padding(padding({0, 0, 1}, {0, 0, 1}));
        EXPECT_TRUE(static_cast<bool>(node.get_output_layout().data_padding));
        EXPECT_FALSE(ref_manager.validate(node));
    }
    {
        program prog(engine);
        auto& node = add_hc_post_node(prog, shapes);
        node.recalc_output_layout();
        node.get_dependency(1).set_output_padding(padding({0, 1, 0}, {0, 0, 0}));
        EXPECT_FALSE(ref_manager.validate(node));
    }
}

// A convolution that needs a padded input must not pad the output of hyper_connection_post: prepare_padding adds a
// reorder in between, as for col2im.
TEST(hyper_connection_post_gpu, prepare_padding_adds_reorder_before_conv) {
    tests::random_generator rg(GET_SUITE_NAME);
    auto& engine = get_test_engine();
    // Rows [1, 8, 6], so the output [1, 8, 6, C*D] is a 4D conv input with 8 features.
    auto weights_data = rg.generate_random_4d<ov::float16>(8, 8, 3, 3, -1, 1);
    auto weights_mem = engine.allocate_memory({{8, 8, 3, 3}, data_types::f16, format::bfyx});
    set_values(weights_mem, weights_data);

    topology topo;
    topo.add(input_layout("y", layout{ov::PartialShape{1, 8, 6, D}, data_types::f16, format::bfyx}));
    topo.add(input_layout("res", layout{ov::PartialShape{1, 8, 6, C * D}, data_types::f16, format::bfyx}));
    topo.add(input_layout("post", layout{ov::PartialShape{1, 8, 6, C}, data_types::f16, format::bfyx}));
    topo.add(input_layout("comb", layout{ov::PartialShape{1, 8, 6, C, C}, data_types::f16, format::bfzyx}));
    topo.add(hyper_connection_post("hc_post", {input_info("y"), input_info("res"), input_info("post"), input_info("comb")}, C, D));
    topo.add(data("weight", weights_mem));
    topo.add(convolution("conv", input_info("hc_post"), "weight", "", 1, {1, 1}, {1, 1}, {1, 1}, {1, 1}, false));
    topo.add(reorder("output", input_info("conv"), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    // Building the network selects the ref impl, which fails if hyper_connection_post got a padded output.
    network::ptr net;
    ASSERT_NO_THROW(net = std::make_shared<network>(engine, topo, config));
    const auto& hc_post = net->get_program()->get_node("hc_post");
    EXPECT_FALSE(static_cast<bool>(hc_post.get_output_layout().data_padding));
}
