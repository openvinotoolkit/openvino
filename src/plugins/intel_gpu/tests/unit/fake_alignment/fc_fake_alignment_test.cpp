// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "test_utils.h"

#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/fully_connected.hpp>
#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/eltwise.hpp>
#include <intel_gpu/primitives/permute.hpp>

#include "fully_connected_inst.h"
#include "eltwise_inst.h"

#include "test_utils.h"
#include "random_generator.hpp"

#include "program_wrapper.h"

#include <cmath>
#include <algorithm>

using namespace cldnn;
using namespace ::tests;

namespace fake_alignment_tests {

struct fc_fake_align_params {
    layout input_layout;
    layout weight_layout;
    data_types data_type;
    layout expected_input_layout_igpu;
    layout expected_output_layout_igpu;
    layout expected_input_layout_dgpu;
    layout expected_output_layout_dgpu;

};

class fully_connected_fake_align_test : public testing::TestWithParam<fc_fake_align_params> {};

TEST_P(fully_connected_fake_align_test, fake_alignment) {
    auto p = GetParam();

    auto& engine = get_test_engine();

    auto input_size = p.input_layout.get_partial_shape().size();
    auto input_layout_prim = std::make_shared<input_layout>("input", p.input_layout);
    auto weight_layout_prim = std::make_shared<input_layout>("weight", p.weight_layout);
    auto fully_connected_prim = std::make_shared<fully_connected>("output", input_info("input"), "weight", "", p.data_type, input_size);

    cldnn::program prog(engine);

    auto& input_node = prog.get_or_create(input_layout_prim);
    auto& weight_node = prog.get_or_create(weight_layout_prim);
    auto& fully_connected_node = prog.get_or_create(fully_connected_prim);
    program_wrapper::add_connection(prog, input_node, fully_connected_node);
    program_wrapper::add_connection(prog, weight_node, fully_connected_node);

    auto impl_param = fully_connected_node.get_kernel_impl_params();
    impl_param->output_layouts[0] = fully_connected_inst::calc_output_layouts<ov::PartialShape>(fully_connected_node, *fully_connected_node.get_kernel_impl_params())[0];

    if (impl_param->get_input_layout().is_dynamic() || impl_param->get_output_layout().is_dynamic()) {
        EXPECT_THROW(fully_connected_inst::get_fake_aligned_params(*impl_param), std::exception);
    } else {
        auto updated_param = fully_connected_inst::get_fake_aligned_params(*impl_param);
        // Fake alignment logic branches on dev_type (integrated vs discrete GPU),
        // not on supports_immad, because alignment base differs by memory architecture.
        if (engine.get_device_info().dev_type == cldnn::device_type::integrated_gpu) {
            ASSERT_EQ(updated_param.get_input_layout(), p.expected_input_layout_igpu);
            ASSERT_EQ(updated_param.get_output_layout(), p.expected_output_layout_igpu);
        } else {
            ASSERT_EQ(updated_param.get_input_layout(), p.expected_input_layout_dgpu);
            ASSERT_EQ(updated_param.get_output_layout(), p.expected_output_layout_dgpu);
        }
    }
}

INSTANTIATE_TEST_SUITE_P(smoke, fully_connected_fake_align_test,
    testing::ValuesIn(std::vector<fc_fake_align_params>{
        {
            layout{ov::PartialShape{0, 1024}, data_types::i8, format::bfyx, padding{{1,1,1,1}, 0}},    // input_layout
            layout{ov::PartialShape{1000, 1024}, data_types::i8, format::bfyx},                        // weight layout
            data_types::f16,
            layout{ov::PartialShape{0, 1024}, data_types::i8, format::bfyx, padding{{1,1,1,1}, 0}},    // fake_aligned input layout_igpu
            layout{ov::PartialShape{0, 1000}, data_types::f16, format::bfyx},                          // fake_aligned output layout_igpu
            layout{ov::PartialShape{0, 1024}, data_types::i8, format::bfyx, padding{{1,1,1,1}, 0}},    // fake_aligned input layout_dgpu
            layout{ov::PartialShape{0, 1000}, data_types::f16, format::bfyx}                           // fake_aligned output layout_dgpu
        },
        {
            layout{ov::PartialShape{11, 1024}, data_types::i8, format::bfyx, padding{{1,1,1,1}, 0}},   // input_layout
            layout{ov::PartialShape{1000, 1024}, data_types::i8, format::bfyx},                        // weight layout
            data_types::f16,
            layout{ov::PartialShape{16, 1024}, data_types::i8, format::bfyx, padding{{1,1,1,1}, 0}},   // fake_aligned input layout_igpu
            layout{ov::PartialShape{16, 1000}, data_types::f16, format::bfyx},                         // fake_aligned output layout_igpu
            layout{ov::PartialShape{16, 1024}, data_types::i8, format::bfyx, padding{{1,1,1,1}, 0}},   // fake_aligned input layout_dgpu
            layout{ov::PartialShape{16, 1000}, data_types::f16, format::bfyx}                          // fake_aligned output layout_dgpu

        },
        {
            layout{ov::PartialShape{133, 511}, data_types::i8, format::bfyx, padding{{1,1,1,1}, 0}},   // input_layout
            layout{ov::PartialShape{800, 511}, data_types::i8, format::bfyx},                          // weight layout
            data_types::f16,
            layout{ov::PartialShape{144, 511}, data_types::i8, format::bfyx, padding{{1,1,1,1}, 0}},   // fake_aligned input layout_igpu
            layout{ov::PartialShape{144, 800}, data_types::f16, format::bfyx},                         // fake_aligned output layout_igpu
            layout{ov::PartialShape{136, 511}, data_types::i8, format::bfyx, padding{{1,1,1,1}, 0}},   // fake_aligned input layout_dgpu
            layout{ov::PartialShape{136, 800}, data_types::f16, format::bfyx}                          // fake_aligned output layout_dgpu
        },
        {
            layout{ov::PartialShape::dynamic(2), data_types::i8, format::bfyx, padding{{1,1,1,1}, 0}}, // input_layout
            layout{ov::PartialShape{1000, 1024}, data_types::i8, format::bfyx},                        // weight layout
            data_types::f16,
            layout{ov::PartialShape{-1, -1}, data_types::i8, format::bfyx},                            // fake_aligned input layout_igpu // dummy
            layout{ov::PartialShape{-1, -1}, data_types::f16, format::bfyx},                           // fake_aligned output layout_igpu // dummy
            layout{ov::PartialShape{-1, -1}, data_types::i8, format::bfyx},                            // fake_aligned input layout_dgpu // dummy
            layout{ov::PartialShape{-1, -1}, data_types::f16, format::bfyx}                            // fake_aligned output layout_dgpu // dummy
        },
        {
            layout{ov::PartialShape{1, 55, 511}, data_types::f16, format::bfyx},                       // input_layout
            layout{ov::PartialShape{800, 511}, data_types::f16, format::bfyx},                         // weight layout
            data_types::f16,
            layout{ov::PartialShape{64, 1, 511}, data_types::f16, format::bfyx},                       // fake_aligned input layout_igpu
            layout{ov::PartialShape{64, 1, 800}, data_types::f16, format::bfyx},                       // fake_aligned output layout_igpu
            layout{ov::PartialShape{56, 1, 511}, data_types::f16, format::bfyx},                       // fake_aligned input layout_dgpu
            layout{ov::PartialShape{56, 1, 800}, data_types::f16, format::bfyx}                        // fake_aligned output layout_dgpu
        },
        {
            layout{ov::PartialShape{2, 55, 511}, data_types::f16, format::bfyx},                       // input_layout
            layout{ov::PartialShape{800, 511}, data_types::f16, format::bfyx},                         // weight layout
            data_types::f16,
            layout{ov::PartialShape{112, 1, 511}, data_types::f16, format::bfyx},                      // fake_aligned input layout_igpu
            layout{ov::PartialShape{112, 1, 800}, data_types::f16, format::bfyx},                      // fake_aligned output layout_igpu
            layout{ov::PartialShape{112, 1, 511}, data_types::f16, format::bfyx},                      // fake_aligned input layout_dgpu
            layout{ov::PartialShape{112, 1, 800}, data_types::f16, format::bfyx}                       // fake_aligned output layout_dgpu
        },
        {
            layout{ov::PartialShape{55, 1, 511}, data_types::f16, format::bfyx},                       // input_layout
            layout{ov::PartialShape{800, 511}, data_types::f16, format::bfyx},                         // weight layout
            data_types::f16,
            layout{ov::PartialShape{64, 1, 511}, data_types::f16, format::bfyx},                       // fake_aligned input layout_igpu
            layout{ov::PartialShape{64, 1, 800}, data_types::f16, format::bfyx},                       // fake_aligned output layout_igpu
            layout{ov::PartialShape{56, 1, 511}, data_types::f16, format::bfyx},                       // fake_aligned input layout_dgpu
            layout{ov::PartialShape{56, 1, 800}, data_types::f16, format::bfyx}                        // fake_aligned output layout_dgpu
        },
        {
            layout{ov::PartialShape{240, 1,  511}, data_types::f16, format::bfyx},                     // input_layout
            layout{ov::PartialShape{800, 511}, data_types::f16, format::bfyx},                         // weight layout
            data_types::f16,
            layout{ov::PartialShape{240, 1, 511}, data_types::f16, format::bfyx},                      // fake_aligned input layout_igpu
            layout{ov::PartialShape{240, 1, 800}, data_types::f16, format::bfyx},                      // fake_aligned output layout_igpu
            layout{ov::PartialShape{240, 1, 511}, data_types::f16, format::bfyx},                      // fake_aligned input layout_dgpu
            layout{ov::PartialShape{240, 1, 800}, data_types::f16, format::bfyx}                       // fake_aligned output layout_dgpu
        },
        {
            layout{ov::PartialShape{241, 1, 511}, data_types::f16, format::bfyx},                      // input_layout
            layout{ov::PartialShape{800, 511}, data_types::f16, format::bfyx},                         // weight layout
            data_types::f16,
            layout{ov::PartialShape{256, 1, 511}, data_types::f16, format::bfyx},                      // fake_aligned input layout_igpu
            layout{ov::PartialShape{256, 1, 800}, data_types::f16, format::bfyx},                      // fake_aligned output layout_igpu
            layout{ov::PartialShape{248, 1, 511}, data_types::f16, format::bfyx},                      // fake_aligned input layout_dgpu
            layout{ov::PartialShape{248, 1, 800}, data_types::f16, format::bfyx}                       // fake_aligned output layout_dgpu
        },
        {
            layout{ov::PartialShape{257, 1, 511}, data_types::f16, format::bfyx},                      // input_layout
            layout{ov::PartialShape{800, 511}, data_types::f16, format::bfyx},                         // weight layout
            data_types::f16,
            layout{ov::PartialShape{272, 1, 511}, data_types::f16, format::bfyx},                      // fake_aligned input layout_igpu
            layout{ov::PartialShape{272, 1, 800}, data_types::f16, format::bfyx},                      // fake_aligned output layout_igpu
            layout{ov::PartialShape{264, 1, 511}, data_types::f16, format::bfyx},                      // fake_aligned input layout_dgpu
            layout{ov::PartialShape{264, 1, 800}, data_types::f16, format::bfyx}                       // fake_aligned output layout_dgpu
        },
        {
            layout{ov::PartialShape{55, 1, 511}, data_types::f16, format::bfyx, padding{{2,0,1,0}, 0}}, // input_layout
            layout{ov::PartialShape{800, 511}, data_types::f16, format::bfyx},                          // weight layout
            data_types::f16,
            layout{ov::PartialShape{64, 1, 511}, data_types::f16, format::bfyx, padding{{2,0,1,0}, 0}}, // fake_aligned input layout_igpu
            layout{ov::PartialShape{64, 1, 800}, data_types::f16, format::bfyx},                        // fake_aligned output layout_igpu
            layout{ov::PartialShape{56, 1, 511}, data_types::f16, format::bfyx, padding{{2,0,1,0}, 0}}, // fake_aligned input layout_dgpu
            layout{ov::PartialShape{56, 1, 800}, data_types::f16, format::bfyx}                         // fake_aligned output layout_dgpu
        },
        {
            layout{ov::PartialShape{55, 1, 511}, data_types::f16, format::bfyx, padding{{0,1,1,0}, 0}}, // input_layout
            layout{ov::PartialShape{800, 511}, data_types::f16, format::bfyx},                          // weight layout
            data_types::f16,
            layout{ov::PartialShape{55, 1, 511}, data_types::f16, format::bfyx, padding{{0,1,1,0}, 0}}, // fake_aligned input layout_igpu
            layout{ov::PartialShape{55, 1, 800}, data_types::f16, format::bfyx},                        // fake_aligned output layout_igpu
            layout{ov::PartialShape{55, 1, 511}, data_types::f16, format::bfyx, padding{{0,1,1,0}, 0}}, // fake_aligned input layout_dgpu
            layout{ov::PartialShape{55, 1, 800}, data_types::f16, format::bfyx}                         // fake_aligned output layout_dgpu
        },

        /* int4 compressed weights */
        {
            layout{ov::PartialShape{240, 1, 511}, data_types::f16, format::bfyx},                      // input_layout
            layout{ov::PartialShape{800, 511}, data_types::u4, format::bfyx},                          // weight layout
            data_types::f16,
            layout{ov::PartialShape{240, 1, 511}, data_types::f16, format::bfyx},                      // fake_aligned input layout_igpu
            layout{ov::PartialShape{240, 1, 800}, data_types::f16, format::bfyx},                      // fake_aligned output layout_igpu
            layout{ov::PartialShape{240, 1, 511}, data_types::f16, format::bfyx},                      // fake_aligned input layout_dgpu
            layout{ov::PartialShape{240, 1, 800}, data_types::f16, format::bfyx}                       // fake_aligned output layout_dgpu
        },
        {
            layout{ov::PartialShape{241, 1, 511}, data_types::f16, format::bfyx},                      // input_layout
            layout{ov::PartialShape{800, 511}, data_types::u4, format::bfyx},                          // weight layout
            data_types::f16,
            layout{ov::PartialShape{256, 1, 511}, data_types::f16, format::bfyx},                      // fake_aligned input layout_igpu
            layout{ov::PartialShape{256, 1, 800}, data_types::f16, format::bfyx},                      // fake_aligned output layout_igpu
            layout{ov::PartialShape{248, 1, 511}, data_types::f16, format::bfyx},                      // fake_aligned input layout_dgpu
            layout{ov::PartialShape{248, 1, 800}, data_types::f16, format::bfyx}                       // fake_aligned output layout_dgpu
        },
        {
            layout{ov::PartialShape{257, 1, 511}, data_types::f16, format::bfyx},                      // input_layout
            layout{ov::PartialShape{800, 511}, data_types::u4, format::bfyx},                          // weight layout
            data_types::f16,
            layout{ov::PartialShape{320, 1, 511}, data_types::f16, format::bfyx},                      // fake_aligned input layout_igpu
            layout{ov::PartialShape{320, 1, 800}, data_types::f16, format::bfyx},                      // fake_aligned output layout_igpu
            layout{ov::PartialShape{264, 1, 511}, data_types::f16, format::bfyx},                      // fake_aligned input layout_dgpu
            layout{ov::PartialShape{264, 1, 800}, data_types::f16, format::bfyx}                       // fake_aligned output layout_dgpu
        },

        /* f32 output of FC without compressed weights is never aligned (compressed weights: fully_connected_fake_align_f32_output_test) */
        {
            layout{ov::PartialShape{257, 1, 511}, data_types::f16, format::bfyx},                      // input_layout
            layout{ov::PartialShape{800, 511}, data_types::u8, format::bfyx},                          // weight layout
            data_types::f32,
            layout{ov::PartialShape{257, 1, 511}, data_types::f16, format::bfyx},                      // fake_aligned input layout_igpu
            layout{ov::PartialShape{257, 1, 800}, data_types::f32, format::bfyx},                      // fake_aligned output layout_igpu
            layout{ov::PartialShape{257, 1, 511}, data_types::f16, format::bfyx},                      // fake_aligned input layout_dgpu
            layout{ov::PartialShape{257, 1, 800}, data_types::f32, format::bfyx}                       // fake_aligned output layout_dgpu
        },
        {
            layout{ov::PartialShape{241, 1, 511}, data_types::f16, format::bfyx},                      // input_layout
            layout{ov::PartialShape{800, 511}, data_types::u8, format::bfyx},                          // weight layout
            data_types::f32,
            layout{ov::PartialShape{241, 1, 511}, data_types::f16, format::bfyx},                      // fake_aligned input layout_igpu
            layout{ov::PartialShape{241, 1, 800}, data_types::f32, format::bfyx},                      // fake_aligned output layout_igpu
            layout{ov::PartialShape{241, 1, 511}, data_types::f16, format::bfyx},                      // fake_aligned input layout_dgpu
            layout{ov::PartialShape{241, 1, 800}, data_types::f32, format::bfyx}                       // fake_aligned output layout_dgpu
        },
        {
            layout{ov::PartialShape{257, 1, 511}, data_types::f32, format::bfyx},                      // input_layout
            layout{ov::PartialShape{800, 511}, data_types::u8, format::bfyx},                          // weight layout
            data_types::f32,
            layout{ov::PartialShape{257, 1, 511}, data_types::f32, format::bfyx},                      // fake_aligned input layout_igpu
            layout{ov::PartialShape{257, 1, 800}, data_types::f32, format::bfyx},                      // fake_aligned output layout_igpu
            layout{ov::PartialShape{257, 1, 511}, data_types::f32, format::bfyx},                      // fake_aligned input layout_dgpu
            layout{ov::PartialShape{257, 1, 800}, data_types::f32, format::bfyx}                       // fake_aligned output layout_dgpu
        },
        {
            layout{ov::PartialShape{257, 1, 511}, data_types::f16, format::bfyx},                      // input_layout
            layout{ov::PartialShape{65536, 511}, data_types::u8, format::bfyx},                        // weight layout
            data_types::f32,
            layout{ov::PartialShape{257, 1, 511}, data_types::f16, format::bfyx},                      // fake_aligned input layout_igpu
            layout{ov::PartialShape{257, 1, 65536}, data_types::f32, format::bfyx},                    // fake_aligned output layout_igpu
            layout{ov::PartialShape{257, 1, 511}, data_types::f16, format::bfyx},                      // fake_aligned input layout_dgpu
            layout{ov::PartialShape{257, 1, 65536}, data_types::f32, format::bfyx}                     // fake_aligned output layout_dgpu
        },
        {
            layout{ov::PartialShape{257, 1, 511}, data_types::f16, format::bfyx},                      // input_layout
            layout{ov::PartialShape{800, 511}, data_types::f16, format::bfyx},                         // weight layout
            data_types::f32,
            layout{ov::PartialShape{257, 1, 511}, data_types::f16, format::bfyx},                      // fake_aligned input layout_igpu
            layout{ov::PartialShape{257, 1, 800}, data_types::f32, format::bfyx},                      // fake_aligned output layout_igpu
            layout{ov::PartialShape{257, 1, 511}, data_types::f16, format::bfyx},                      // fake_aligned input layout_dgpu
            layout{ov::PartialShape{257, 1, 800}, data_types::f32, format::bfyx}                       // fake_aligned output layout_dgpu
        },
    }));

struct fc_f32_output_params {
    size_t rows;
    data_types input_dt;
    data_types weights_dt;
    size_t ofm;
    bool compressed;
    bool aligned_on_non_xmx_igpu;
};

class fully_connected_fake_align_f32_output_test : public testing::TestWithParam<fc_f32_output_params> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<fc_f32_output_params>& obj) {
        const auto& p = obj.param;
        return std::to_string(p.rows) + "rows_" + ov::element::Type(p.input_dt).get_type_name() + "_in_" + ov::element::Type(p.weights_dt).get_type_name() +
               "_wei_" + std::to_string(p.ofm) + "_ofm_" + (p.compressed ? "compressed" : "plain");
    }
};

// An f32 output is aligned (to 64 rows) only where it enables the SLM bf_tiled kernel: compressed 4/8-bit weights and f16 input on an iGPU
// without XMX; XMX iGPUs, dGPUs and all other configurations keep the unaligned shape.
TEST_P(fully_connected_fake_align_f32_output_test, fake_alignment) {
    const auto p = GetParam();
    auto& engine = get_test_engine();
    const size_t ifm = 511;
    const auto& device_info = engine.get_device_info();
    const bool is_aligned = p.aligned_on_non_xmx_igpu && device_info.dev_type == cldnn::device_type::integrated_gpu && !device_info.supports_immad;
    const size_t expected_rows = is_aligned ? (p.rows + 63) / 64 * 64 : p.rows;

    cldnn::program prog(engine);
    const auto rows = static_cast<int64_t>(p.rows);
    const auto ofm = static_cast<int64_t>(p.ofm);
    auto input_prim = std::make_shared<input_layout>("input", layout{ov::PartialShape{rows, 1, static_cast<int64_t>(ifm)}, p.input_dt, format::bfyx});
    auto weight_prim = std::make_shared<input_layout>("weight", layout{ov::PartialShape{ofm, static_cast<int64_t>(ifm)}, p.weights_dt, format::bfyx});
    auto scale_prim = std::make_shared<input_layout>("scale", layout{ov::PartialShape{static_cast<int64_t>(p.ofm), 1}, data_types::f16, format::bfyx});
    auto fc_prim = p.compressed ? std::make_shared<fully_connected>("output", input_info("input"), "weight", "", "scale", "", data_types::f32, 3, 2)
                                : std::make_shared<fully_connected>("output", input_info("input"), "weight", "", data_types::f32, 3, 2);

    auto& input_node = prog.get_or_create(input_prim);
    auto& weight_node = prog.get_or_create(weight_prim);
    auto& fc_node = prog.get_or_create(fc_prim);
    program_wrapper::add_connection(prog, input_node, fc_node);
    program_wrapper::add_connection(prog, weight_node, fc_node);
    if (p.compressed) {
        auto& scale_node = prog.get_or_create(scale_prim);
        program_wrapper::add_connection(prog, scale_node, fc_node);
    }

    auto impl_param = fc_node.get_kernel_impl_params();
    impl_param->output_layouts[0] = fully_connected_inst::calc_output_layouts<ov::PartialShape>(fc_node, *impl_param)[0];
    ASSERT_EQ(impl_param->get_output_layout().data_type, data_types::f32);

    const auto updated_param = fully_connected_inst::get_fake_aligned_params(*impl_param);
    ASSERT_EQ(updated_param.get_input_layout().get_partial_shape(),
              (ov::PartialShape{static_cast<int64_t>(expected_rows), 1, static_cast<int64_t>(ifm)}));
    ASSERT_EQ(updated_param.get_output_layout().get_partial_shape(), (ov::PartialShape{static_cast<int64_t>(expected_rows), 1, static_cast<int64_t>(p.ofm)}));
}

INSTANTIATE_TEST_SUITE_P(smoke, fully_connected_fake_align_f32_output_test,
    testing::ValuesIn(std::vector<fc_f32_output_params>{
        // rows, input type, weights type, ofm, compressed, aligned on an iGPU without XMX
        {257, data_types::f16, data_types::u8, 800, true, true},
        {257, data_types::f16, data_types::u4, 800, true, true},
        {257, data_types::f16, data_types::u8, 800, false, false},   // weights are not compressed
        {241, data_types::f16, data_types::u8, 800, true, false},    // fewer than 256 rows: no SLM kernel
        {257, data_types::f32, data_types::u8, 800, true, false},    // f32 input
        {257, data_types::f16, data_types::u8, 65536, true, false},  // output wider than the padding cap
    }),
    fully_connected_fake_align_f32_output_test::getTestCaseName);

struct fc_fake_align_int4_small_batch_params {
    int64_t rows;
    int64_t aligned_rows_xmx_igpu;
    int64_t aligned_rows_igpu;  // integrated GPU without XMX
    int64_t aligned_rows_dgpu;
};

class fully_connected_fake_align_int4_small_batch_test : public testing::TestWithParam<fc_fake_align_int4_small_batch_params> {};

// 4-bit weights with 2..4 rows are not padded on integrated GPUs with XMX: the padded shape would select the
// 256-GRF systolic gemm instead of the 128-GRF dot kernel that covers 2..4 rows. Integrated GPUs without XMX
// do not run the FC on oneDNN and keep the padding. 512 input features keep the 1-row case away from the
// vector-by-matrix early return, so it reaches the 2..4 row check.
TEST_P(fully_connected_fake_align_int4_small_batch_test, fake_alignment) {
    auto p = GetParam();

    auto& engine = get_test_engine();

    auto input_layout_prim = std::make_shared<input_layout>("input", layout{ov::PartialShape{p.rows, 512}, data_types::f16, format::bfyx});
    auto weight_layout_prim = std::make_shared<input_layout>("weight", layout{ov::PartialShape{1000, 512}, data_types::i4, format::bfyx});
    auto fully_connected_prim = std::make_shared<fully_connected>("output", input_info("input"), "weight", "", data_types::f16, 2);

    cldnn::program prog(engine);

    auto& input_node = prog.get_or_create(input_layout_prim);
    auto& weight_node = prog.get_or_create(weight_layout_prim);
    auto& fully_connected_node = prog.get_or_create(fully_connected_prim);
    program_wrapper::add_connection(prog, input_node, fully_connected_node);
    program_wrapper::add_connection(prog, weight_node, fully_connected_node);

    auto impl_param = fully_connected_node.get_kernel_impl_params();
    impl_param->output_layouts[0] = fully_connected_inst::calc_output_layouts<ov::PartialShape>(fully_connected_node, *impl_param)[0];

    auto updated_param = fully_connected_inst::get_fake_aligned_params(*impl_param);

    const auto& device_info = engine.get_device_info();
    auto aligned_rows = p.aligned_rows_dgpu;
    if (device_info.dev_type == cldnn::device_type::integrated_gpu) {
        aligned_rows = device_info.supports_immad ? p.aligned_rows_xmx_igpu : p.aligned_rows_igpu;
    }
    ASSERT_EQ(updated_param.get_input_layout(), (layout{ov::PartialShape{aligned_rows, 512}, data_types::f16, format::bfyx}));
    ASSERT_EQ(updated_param.get_output_layout(), (layout{ov::PartialShape{aligned_rows, 1000}, data_types::f16, format::bfyx}));
}

INSTANTIATE_TEST_SUITE_P(smoke, fully_connected_fake_align_int4_small_batch_test,
    testing::ValuesIn(std::vector<fc_fake_align_int4_small_batch_params>{
        // rows, aligned rows on an XMX iGPU, on an iGPU without XMX, on a dGPU
        {1, 16, 16, 8},
        {2, 2, 16, 8},
        {3, 3, 16, 8},
        {4, 4, 16, 8},
        {5, 16, 16, 8},
    }));

class fully_connected_skip_fake_align_test : public testing::TestWithParam<fc_fake_align_params> {};

// Skip fake alignment when fused desc has full tensor dependency
TEST_P(fully_connected_skip_fake_align_test, skip_fake_alignment_case) {
    auto p = GetParam();

    auto& engine = get_test_engine();
    topology topology;
    cldnn::program prog(engine);

    topology.add(input_layout("input", p.input_layout));
    topology.add(input_layout("eltwise_data1",p.input_layout));
    topology.add(eltwise("eltwise_add1", { input_info("input"), input_info("eltwise_data1") }, eltwise_mode::sum));

    topology.add(input_layout("weights", p.weight_layout));
    topology.add(fully_connected("fc_prim1", input_info("eltwise_add1"), "weights", "",
                 cldnn::data_types::f32, p.input_layout.get_partial_shape().size(), p.weight_layout.get_partial_shape().size()));

    topology.add(input_layout("bias",
                 layout{ov::PartialShape{1, 1, p.expected_output_layout_igpu.get_dims()[2]}, cldnn::data_types::f32, cldnn::format::bfyx}));
    topology.add(eltwise("bias_add", { input_info("fc_prim1"), input_info("bias") }, eltwise_mode::sum));

    topology.add(input_layout("dequantize_scale",
                 layout{ov::PartialShape{1, 1, p.expected_output_layout_igpu.get_dims()[2]}, cldnn::data_types::f32, cldnn::format::bfyx}));
    topology.add(eltwise("eltwise_multiply", { input_info("bias_add"), input_info("dequantize_scale") }, eltwise_mode::prod));

    topology.add(input_layout("eltwise_data2", p.expected_output_layout_igpu));
    topology.add(eltwise("eltwise_add2", { input_info("eltwise_multiply"), input_info("eltwise_data2") }, eltwise_mode::sum));
    topology.add(permute("permute", input_info("eltwise_add2"), {2, 1, 0}));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network network(engine, topology, config);

    auto impl_param = network.get_primitive("fc_prim1")->get_impl_params();

    if (impl_param->get_input_layout().is_dynamic() || impl_param->get_output_layout().is_dynamic()) {
        EXPECT_THROW(fully_connected_inst::get_fake_aligned_params(*impl_param), std::exception);
    } else {
        auto updated_param = fully_connected_inst::get_fake_aligned_params(*impl_param);
        if (engine.get_device_info().dev_type == cldnn::device_type::integrated_gpu) {
            ASSERT_EQ(updated_param.get_input_layout(), p.expected_input_layout_igpu);
            ASSERT_EQ(updated_param.get_output_layout(), p.expected_output_layout_igpu);
        } else {
            ASSERT_EQ(updated_param.get_input_layout(), p.expected_input_layout_dgpu);
            ASSERT_EQ(updated_param.get_output_layout(), p.expected_output_layout_dgpu);
        }
    }
}

INSTANTIATE_TEST_SUITE_P(smoke, fully_connected_skip_fake_align_test,
    testing::ValuesIn(std::vector<fc_fake_align_params>{
        {
            layout{ov::PartialShape{1, 1000, 2048}, data_types::u8, format::bfyx},    // input_layout
            layout{ov::PartialShape{512, 2048}, data_types::i8, format::bfyx},        // weight layout
            data_types::f32,
            layout{ov::PartialShape{1, 1000, 2048}, data_types::u8, format::bfyx},    // skiped fake_aligned input layout_igpu
            layout{ov::PartialShape{1, 1000, 512}, data_types::f32, format::bfyx},    // skipped fake_aligned output layout_igpu
            layout{ov::PartialShape{1, 1000, 2048}, data_types::u8, format::bfyx},    // skipped fake_aligned input layout_dgpu
            layout{ov::PartialShape{1, 1000, 512}, data_types::f32, format::bfyx}     // skipped fake_aligned output layout_dgpu
        },
    }));

class fully_connected_skip_fake_align_test2 : public testing::TestWithParam<fc_fake_align_params> {};

TEST_P(fully_connected_skip_fake_align_test2, runtime_skip_and_fake_alginement) {
    auto p = GetParam();
    tests::random_generator rg;
    auto& engine = get_test_engine();
    auto rank = p.input_layout.get_partial_shape().size();
    auto input_layout_dynamic = layout {ov::PartialShape::dynamic(rank), data_types::f16, format::get_default_format(rank)};
    auto weights_mem = engine.allocate_memory(p.weight_layout);
    auto weights_data = rg.generate_random_2d<ov::float16>(3584, 3584, -1, 1);
    set_values(weights_mem, weights_data);

    topology topology(input_layout("input", input_layout_dynamic),
                      permute("permute", input_info("input"), {0, 2, 1}),
                      data("weight", weights_mem),
                      fully_connected("fc", input_info("permute"), "weight", "", p.data_type, rank),
                      reorder("reorder", input_info("fc"), format::get_default_format(rank), data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);

    auto input_mem = engine.allocate_memory(p.input_layout);
    network.set_input_data("input", input_mem);

    std::map<primitive_id, network_output> outputs;
    OV_ASSERT_NO_THROW(outputs = network.execute());
    outputs.begin()->second.get_memory();

    auto permute_inst = network.get_primitive("permute");
    ASSERT_EQ(permute_inst->can_be_optimized(), true);
}

INSTANTIATE_TEST_SUITE_P(smoke, fully_connected_skip_fake_align_test2,
    testing::ValuesIn(std::vector<fc_fake_align_params>{
        {
            layout{ov::PartialShape{1014, 3584, 1}, data_types::f16, format::bfyx},    // input_layout
            layout{ov::PartialShape{3584, 3584}, data_types::f16, format::bfyx},        // weight layout
            data_types::f16,
            layout{ov::PartialShape{1014, 1, 3584}, data_types::f16, format::bfyx},    // not used in this test
            layout{ov::PartialShape{1014, 1, 3584}, data_types::f16, format::bfyx},    // not used in this test 
            layout{ov::PartialShape{1014, 1, 3584}, data_types::f16, format::bfyx},    // not used in this test
            layout{ov::PartialShape{1014, 1, 3584}, data_types::f16, format::bfyx}     // not used in this test
        },
    }));
}  // fake_alignment_tests
