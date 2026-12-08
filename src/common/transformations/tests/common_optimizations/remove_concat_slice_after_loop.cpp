// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/remove_concat_slice_after_loop.hpp"

#include <limits>

#include "common_test_utils/ov_test_utils.hpp"
#include "gdn_test_models.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/reduce_prod.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "ssm_test_models.hpp"

TEST_F(TransformationTestsF, RemoveConcatSliceAfterLoop_SSM) {
    using namespace ov::op;

    model = ov::test::ssm::build_looped_ssm(/*num_heads=*/4, /*num_groups=*/2, /*head_dim=*/8, /*state_size=*/16);
    model_ref = ov::test::ssm::build_looped_ssm(/*num_heads=*/4, /*num_groups=*/2, /*head_dim=*/8, /*state_size=*/16);

    const auto output = model->get_results().at(0)->input_value(0);
    const auto state = model->get_sinks().at(0)->input_value(0);
    auto flat_shape = v0::Constant::create(ov::element::i64, {1}, {-1});
    auto flat_output = std::make_shared<v1::Reshape>(output, flat_shape, false);
    auto flat_state = std::make_shared<v1::Reshape>(state, flat_shape, false);
    auto concat = std::make_shared<v0::Concat>(ov::OutputVector{flat_output, flat_state}, 0);

    auto output_shape = std::make_shared<v3::ShapeOf>(output);
    auto state_shape = std::make_shared<v3::ShapeOf>(state);
    auto zero = v0::Constant::create(ov::element::i64, {1}, {0});
    auto one = v0::Constant::create(ov::element::i64, {1}, {1});
    auto end = v0::Constant::create(ov::element::i64, {1}, {std::numeric_limits<int64_t>::max()});
    auto output_numel = std::make_shared<v1::ReduceProd>(output_shape, zero, true);
    auto output_slice = std::make_shared<v8::Slice>(concat, zero, output_numel, one, zero);
    auto state_slice = std::make_shared<v8::Slice>(concat, output_numel, end, one, zero);
    auto restored_output = std::make_shared<v1::Reshape>(output_slice, output_shape, false);
    auto restored_state = std::make_shared<v1::Reshape>(state_slice, state_shape, false);

    model->get_results().at(0)->input(0).replace_source_output(restored_output->output(0));
    model->get_sinks().at(0)->input(0).replace_source_output(restored_state->output(0));
    manager.register_pass<ov::pass::RemoveConcatSliceAfterLoop>();
    // Removing the restoring Reshape changes the Result's producer to the multi-output Loop.
    disable_result_friendly_names_check();
}

TEST_F(TransformationTestsF, RemoveConcatSliceAfterLoop_GDN) {
    using namespace ov::op;

    model = ov::test::gdn::build_looped_gdn(/*batch=*/-1,
                                            /*seq_len=*/-1,
                                            /*qk_head_num=*/4,
                                            /*v_head_num=*/4,
                                            /*qk_head_size=*/8,
                                            /*v_head_size=*/16,
                                            ov::element::f32,
                                            {0, 1, 2, 3});
    model_ref = model->clone();

    const auto final_reshape = model->get_results().at(0)->input_value(0).get_node_shared_ptr();
    const auto output = final_reshape->input_value(0);
    const auto state = model->get_results().at(1)->input_value(0);
    const auto core = model->get_parameters().at(2);
    const auto h0 = model->get_parameters().at(3);
    auto flat_shape = v0::Constant::create(ov::element::i64, {1}, {-1});
    auto flat_output = std::make_shared<v1::Reshape>(output, flat_shape, false);
    auto flat_state = std::make_shared<v1::Reshape>(state, flat_shape, false);
    auto concat = std::make_shared<v0::Concat>(ov::OutputVector{flat_output, flat_state}, 0);

    // GDN restores shapes taken from Loop inputs, rather than from its outputs.
    auto core_shape = std::make_shared<v3::ShapeOf>(core);
    auto h_shape = std::make_shared<v3::ShapeOf>(h0);
    auto zero = v0::Constant::create(ov::element::i64, {1}, {0});
    auto one = v0::Constant::create(ov::element::i64, {1}, {1});
    auto end = v0::Constant::create(ov::element::i64, {1}, {std::numeric_limits<int64_t>::max()});
    auto output_numel = std::make_shared<v1::ReduceProd>(core_shape, zero, true);
    auto output_slice = std::make_shared<v8::Slice>(concat, zero, output_numel, one, zero);
    auto state_slice = std::make_shared<v8::Slice>(concat, output_numel, end, one, zero);
    auto restored_output = std::make_shared<v1::Reshape>(output_slice, core_shape, false);
    auto restored_state = std::make_shared<v1::Reshape>(state_slice, h_shape, false);

    final_reshape->input(0).replace_source_output(restored_output->output(0));
    model->get_results().at(1)->input(0).replace_source_output(restored_state->output(0));
    manager.register_pass<ov::pass::RemoveConcatSliceAfterLoop>();
    // Removing the restoring Reshape changes the state Result's producer to the multi-output Loop.
    disable_result_friendly_names_check();
}
