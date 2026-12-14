// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <intel_gpu/primitives/hyper_connection_pre.hpp>
#include <intel_gpu/primitives/input_layout.hpp>
#include <vector>

#include "hyper_connection_pre_inst.h"
#include "program_wrapper.h"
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
