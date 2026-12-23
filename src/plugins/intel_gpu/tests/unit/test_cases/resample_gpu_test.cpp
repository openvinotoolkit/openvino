// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <set>
#include <tuple>
#include "test_utils.h"
#include "random_generator.hpp"

#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/resample.hpp>
#include <intel_gpu/primitives/reorder.hpp>
#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/eltwise.hpp>
#include "resample_inst.h"
#include "intel_gpu/runtime/compilation_context.hpp"

#include "openvino/reference/interpolate.hpp"
#include "openvino/reference/interpolate_pil.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

using namespace cldnn;
using namespace ::tests;

template <typename T>
void test_basic_in2x3x2x2_nearest(bool is_caching_test) {
    //  Input  : 2x2x3x2
    //  Output : 2x2x6x4
    //  Sample Type: Nearest

    //  Input:
    //  f0: b0:  1    2  -10   b1:   0    0     -11
    //  f0: b0:  3    4  -14   b1:   0.5 -0.5   -15
    //  f1: b0:  5    6  -12   b1:   1.5  5.2   -13
    //  f1: b0:  7    8  -16   b1:   12   9     -17
    //

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 2, 3, 2 } });

    auto output_size = tensor(batch(2), feature(2), spatial(6, 4));
    uint32_t num_filter = 0u;

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(resample("upsampling", input_info("input"), output_size, num_filter, resample::InterpolateOp::InterpolateMode::NEAREST));

    set_values(input, {
        1.f, 2.f, -10.f,
        3.f, 4.f, -14.f,
        5.f, 6.f, -12.f,
        7.f, 8.f, -16.f,
        0.f, 0.f, -11.f,
        0.5f, -0.5f, -15.f,
        1.5f, 5.2f, -13.f,
        12.f, 9.f, -17.f,
    });

    cldnn::network::ptr net = get_network(engine, topology, get_test_default_config(engine), get_test_stream_ptr(), is_caching_test);

    net->set_input_data("input", input);

    auto outputs = net->execute();

    auto output = outputs.at("upsampling").get_memory();
    cldnn::mem_lock<T, mem_lock_type::read> output_ptr(output, get_test_stream());

    T answers[96] = {
        1.f, 1.f, 2.f,   2.f,   -10.f,  -10.f,
        1.f, 1.f, 2.f,   2.f,   -10.f,  -10.f,
        3.f, 3.f, 4.f,   4.f,   -14.f,  -14.f,
        3.f, 3.f, 4.f,   4.f,   -14.f,  -14.f,
        5.f, 5.f, 6.f,   6.f,   -12.f,  -12.f,
        5.f, 5.f, 6.f,   6.f,   -12.f,  -12.f,
        7.f, 7.f, 8.f,   8.f,   -16.f,  -16.f,
        7.f, 7.f, 8.f,   8.f,   -16.f,  -16.f,
        0.f, 0.f, 0.f,   0.f,   -11.f,  -11.f,
        0.f, 0.f, 0.f,   0.f,   -11.f,  -11.f,
        0.5f,0.5f, -0.5f, -0.5f, -15.f,  -15.f,
        0.5f,0.5f, -0.5f, -0.5f, -15.f,  -15.f,
        1.5f,1.5f, 5.2f,  5.2f,  -13.f,  -13.f,
        1.5f,1.5f, 5.2f,  5.2f,  -13.f,  -13.f,
        12.f,12.f, 9.f,   9.f,  -17.f,  -17.f,
        12.f,12.f, 9.f,   9.f,  -17.f,  -17.f,
    };

    for (int i = 0; i < 2; ++i) { // B
        for (int j = 0; j < 2; ++j) { // F
            for (int k = 0; k < 4; ++k) { // Y
                for (int l = 0; l < 6; ++l) { // X
                    auto linear_id = l + k * 6 + j * 4 * 6 + i * 2 * 4 * 6;
                    ASSERT_TRUE(are_equal(answers[linear_id], output_ptr[linear_id]));
                }
            }
        }
    }
}

TEST(resample_gpu, basic_in2x3x2x2_nearest) {
    test_basic_in2x3x2x2_nearest<float>(false);
}

TEST(resample_gpu, basic_in2x3x2x2_bilinear) {
    //  Input  : 1x1x2x2
    //  Output : 1x1x4x4
    //  Sample Type: Nearest

    //  Input:
    //  f0: b0:  1    2
    //  f0: b0:  3    4
    //

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 1, 2, 2 } });

    auto output_size = tensor(batch(1), feature(1), spatial(4, 4));
    uint32_t num_filter = 1u;

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(resample("upsampling", input_info("input"), output_size, num_filter, resample::InterpolateOp::InterpolateMode::LINEAR));

    set_values(input, {
        1.f, 2.f,
        3.f, 4.f,
    });

    cldnn::network net{ engine, topology, get_test_default_config(engine) };
    net.set_input_data("input", input);

    auto outputs = net.execute();

    auto output = outputs.at("upsampling").get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    ASSERT_EQ(output->get_layout().get_linear_size(), (size_t) 16);

    float answers[16] = {
        1.f, 1.25f, 1.75f, 2.f,
        1.5f, 1.75f, 2.25f, 2.5f,
        2.5f, 2.75f, 3.25f, 3.5f,
        3.f, 3.25f, 3.75f, 4.f,
    };

    for (int k = 0; k < 4; ++k) { // Y
        for (int l = 0; l < 4; ++l) { // X
            auto linear_id = l + k * 4;
            ASSERT_NEAR(answers[linear_id], output_ptr[linear_id], 1e-05F);
        }
    }
}

TEST(resample_gpu, nearest_asymmetric) {
    //  Input  : 1x1x2x2
    //  Output : 1x1x5x4
    //  Sample Type: Nearest

    //  Input:
    //  f0: b0:  1    2
    //  f0: b0:  3    4
    //

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 1, 2, 2 } });

    auto output_size = tensor(batch(1), feature(1), spatial(5, 4));

    topology topology;
    uint32_t num_filter = 1u;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(resample("upsampling", input_info("input"), output_size, num_filter, resample::InterpolateOp::InterpolateMode::NEAREST));

    set_values(input, {
        1.f, 2.f,
        3.f, 4.f,
    });

    cldnn::network net{ engine, topology, get_test_default_config(engine) };
    net.set_input_data("input", input);

    auto outputs = net.execute();

    auto output = outputs.at("upsampling").get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    ASSERT_EQ(output->get_layout().get_linear_size(), (size_t)20);

    float answers[20] = {
        1.f, 1.f, 1.f, 2.f, 2.f,
        1.f, 1.f, 1.f, 2.f, 2.f,
        3.f, 3.f, 3.f, 4.f, 4.f,
        3.f, 3.f, 3.f, 4.f, 4.f,
    };

    for (int k = 0; k < 4; ++k) { // Y
        for (int l = 0; l < 5; ++l) { // X
            auto linear_id = l + k * 5;
            ASSERT_NEAR(answers[linear_id], output_ptr[linear_id], 1e-05F);
        }
    }
}

TEST(resample_gpu, nearest_asymmetric_i8) {
    //  Input  : 1x1x2x2
    //  Output : 1x1x5x4
    //  Sample Type: Nearest

    //  Input:
    //  f0: b0:  1    2
    //  f0: b0:  3    4
    //

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::i8, format::bfyx, { 1, 1, 2, 2 } });

    auto output_size = tensor(batch(1), feature(1), spatial(5, 4));

    topology topology;
    uint32_t num_filter = 1u;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(resample("upsampling", input_info("input"), output_size, num_filter, resample::InterpolateOp::InterpolateMode::NEAREST));

    set_values<int8_t>(input, {
            1, 2,
            3, 4,
    });

    cldnn::network net{ engine, topology, get_test_default_config(engine) };
    net.set_input_data("input", input);

    auto outputs = net.execute();

    auto output = outputs.at("upsampling").get_memory();
    cldnn::mem_lock<int8_t, mem_lock_type::read> output_ptr(output, get_test_stream());

    ASSERT_EQ(output->get_layout().get_linear_size(), (size_t)20);

    int8_t answers[20] = {
            1, 1, 1, 2, 2,
            1, 1, 1, 2, 2,
            3, 3, 3, 4, 4,
            3, 3, 3, 4, 4,
    };

    for (int k = 0; k < 4; ++k) { // Y
        for (int l = 0; l < 5; ++l) { // X
            auto linear_id = l + k * 5;
            ASSERT_EQ(answers[linear_id], output_ptr[linear_id]);
        }
    }
}

TEST(resample_gpu, bilinear_asymmetric) {
    //  Input  : 1x1x2x2
    //  Output : 1x1x5x4
    //  Sample Type: Nearest

    //  Input:
    //  f0: b0:  1    2
    //  f0: b0:  3    4
    //

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 1, 2, 2 } });

    auto output_size = tensor(batch(1), feature(1), spatial(6, 4));

    topology topology;
    uint32_t num_filter = 1u;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(resample("upsampling", input_info("input"), output_size, num_filter, resample::InterpolateOp::InterpolateMode::LINEAR));

    set_values(input, {
        1.f, 2.f,
        3.f, 4.f,
               });

    cldnn::network net{ engine, topology, get_test_default_config(engine) };
    net.set_input_data("input", input);

    auto outputs = net.execute();

    auto output = outputs.at("upsampling").get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    ASSERT_EQ(output->get_layout().get_linear_size(), (size_t)24);

    float answers[24] = {
        1.f, 1.f, 1.33333f, 1.66667f, 2.f, 2.f,
        1.5f, 1.5f, 1.83333f, 2.16667f, 2.5f, 2.5f,
        2.5f, 2.5f, 2.83333f, 3.16667f, 3.5f, 3.5f,
        3.f, 3.f, 3.33333f, 3.66667f, 4.f, 4.f,
    };

    for (int k = 0; k < 4; ++k) { // Y
        for (int l = 0; l < 6; ++l) { // X
            auto linear_id = l + k * 6;
            ASSERT_NEAR(answers[linear_id], output_ptr[linear_id], 5e-03F) << l << " " << k;
        }
    }
}

struct resample_random_test_params {
    data_types input_type;
    tensor input_size;
    tensor output_size;
    uint32_t num_filter;
    resample::InterpolateOp::InterpolateMode operation_type;
    uint32_t align_corners;
    format::type in_format;
    format::type out_format;
};

struct resample_random_test : testing::TestWithParam<resample_random_test_params>{
    tests::random_generator rg;

    void SetUp() override {
        rg.set_seed(GET_SUITE_NAME);
    }

    template <typename T>
    void fill_random_typed(memory::ptr mem, int min, int max, int k) {
        auto l = mem->get_layout();
        size_t b = l.batch();
        size_t f = l.feature();
        size_t x = l.spatial(0);
        size_t y = l.spatial(1);

        auto data = rg.generate_random_4d<T>(b, f, y, x, min, max, k);
        cldnn::mem_lock<T> ptr(mem, get_test_stream());
        for (size_t bi = 0; bi < b; ++bi) {
            for (size_t fi = 0; fi < f; ++fi) {
                for (size_t yi = 0; yi < y; ++yi) {
                    for (size_t xi = 0; xi < x; ++xi) {
                        auto coords = tensor(batch(bi), feature(fi), spatial(xi, yi, 0, 0));
                        auto offset = mem->get_layout().get_linear_offset(coords);
                        ptr[offset] = data[bi][fi][yi][xi];
                    }
                }
            }
        }
    }

    void fill_random(memory::ptr mem) {
        auto dt = mem->get_layout().data_type;
        switch (dt) {
        case data_types::f32:
            fill_random_typed<float>(mem, -127, 127, 2);
            break;
        case data_types::f16:
            fill_random_typed<ov::float16>(mem, -127, 127, 2);
            break;
        case data_types::bf16:
            fill_random_typed<ov::bfloat16>(mem, -127, 127, 2);
            break;
        case data_types::i8:
            fill_random_typed<int8_t>(mem, -127, 127, 1);
            break;
        case data_types::u8:
            fill_random_typed<uint8_t>(mem, 0, 255, 1);
            break;
        default:
            break;
        }
    }

    template <typename T>
    void compare_nearest_typed(const memory::ptr input, const memory::ptr output, uint32_t align_corners) {
        auto output_lay = output->get_layout();
        size_t b = output_lay.batch();
        size_t f = output_lay.feature();
        size_t x = output_lay.spatial(0);
        size_t y = output_lay.spatial(1);
        size_t in_x = input->get_layout().spatial(0);
        size_t in_y = input->get_layout().spatial(1);
        float x_ratio = x > align_corners ? static_cast<float>(in_x - align_corners) / static_cast<float>(x - align_corners) : 0.f;
        float y_ratio = y > align_corners ? static_cast<float>(in_y - align_corners) / static_cast<float>(y - align_corners) : 0.f;

        cldnn::mem_lock<T> in_ptr(input, get_test_stream());
        cldnn::mem_lock<T> out_ptr(output, get_test_stream());
        for (size_t bi = 0; bi < b; ++bi) {
            for (size_t fi = 0; fi < f; ++fi) {
                for (size_t yi = 0; yi < y; ++yi) {
                    for (size_t xi = 0; xi < x; ++xi) {
                        auto in_xi = static_cast<size_t>(floor(x_ratio * xi));
                        auto in_yi = static_cast<size_t>(floor(y_ratio * yi));
                        auto in_coords = tensor(batch(bi), feature(fi), spatial(in_xi, in_yi, 0, 0));
                        auto in_offset = input->get_layout().get_linear_offset(in_coords);
                        auto in_val = in_ptr[in_offset];
                        auto out_coords = tensor(batch(bi), feature(fi), spatial(xi, yi, 0, 0));
                        auto out_offset = output->get_layout().get_linear_offset(out_coords);
                        auto out_val = out_ptr[out_offset];
                        ASSERT_EQ(in_val, out_val) << " at bi=" << bi << ", fi=" << fi << ", xi=" << xi << ", yi=" << yi;
                    }
                }
            }
        }
    }

    template <typename InT, typename OutT>
    void compare_bilinear_typed(const memory::ptr input, const memory::ptr output, uint32_t align_corners) {
        auto output_lay = output->get_layout();
        size_t b = output_lay.batch();
        size_t f = output_lay.feature();
        size_t x = output_lay.spatial(0);
        size_t y = output_lay.spatial(1);
        auto input_lay = input->get_layout();
        size_t in_x = input_lay.spatial(0);
        size_t in_y = input_lay.spatial(1);
        float x_ratio = x > align_corners ? static_cast<float>(in_x - align_corners) / static_cast<float>(x - align_corners) : 0.f;
        float y_ratio = y > align_corners ? static_cast<float>(in_y - align_corners) / static_cast<float>(y - align_corners) : 0.f;

        cldnn::mem_lock<InT> in_ptr(input, get_test_stream());
        cldnn::mem_lock<OutT> out_ptr(output, get_test_stream());
        for (size_t bi = 0; bi < b; ++bi) {
            for (size_t fi = 0; fi < f; ++fi) {
                for (size_t yi = 0; yi < y; ++yi) {
                    for (size_t xi = 0; xi < x; ++xi) {
                        auto low_in_xi = static_cast<size_t>(floor(x_ratio * xi));
                        auto low_in_yi = static_cast<size_t>(floor(y_ratio * yi));
                        auto high_in_xi = static_cast<size_t>(ceil(x_ratio * xi));
                        auto high_in_yi = static_cast<size_t>(ceil(y_ratio * yi));

                        high_in_xi = std::min(high_in_xi, static_cast<size_t>(in_x - 1));
                        high_in_yi = std::min(high_in_yi, static_cast<size_t>(in_y - 1));

                        auto dx = x_ratio * xi - static_cast<float>(low_in_xi);
                        auto dy = y_ratio * yi - static_cast<float>(low_in_yi);

                        auto top_left_coords = tensor(batch(bi), feature(fi), spatial(low_in_xi, low_in_yi, 0, 0));
                        auto top_right_coords = tensor(batch(bi), feature(fi), spatial(high_in_xi, low_in_yi, 0, 0));
                        auto bottom_left_coords = tensor(batch(bi), feature(fi), spatial(low_in_xi, high_in_yi, 0, 0));
                        auto bottom_right_coords = tensor(batch(bi), feature(fi), spatial(high_in_xi, high_in_yi, 0, 0));

                        auto top_left_val = in_ptr[input_lay.get_linear_offset(top_left_coords)];
                        auto top_right_val = in_ptr[input_lay.get_linear_offset(top_right_coords)];
                        auto bottom_left_val = in_ptr[input_lay.get_linear_offset(bottom_left_coords)];
                        auto bottom_right_val = in_ptr[input_lay.get_linear_offset(bottom_right_coords)];

                        auto top_val = static_cast<float>(top_left_val)
                            + (static_cast<float>(top_right_val) - static_cast<float>(top_left_val)) * dx;
                        auto bottom_val = static_cast<float>(bottom_left_val)
                            + (static_cast<float>(bottom_right_val) - static_cast<float>(bottom_left_val)) * dx;

                        auto final_val = top_val + (bottom_val - top_val) * dy;

                        auto output_coords = tensor(batch(bi), feature(fi), spatial(xi, yi, 0, 0));
                        auto output_val = out_ptr[output_lay.get_linear_offset(output_coords)];

                        ASSERT_NEAR(static_cast<float>(output_val), final_val, 1.e-1f)
                            << " at bi=" << bi << ", fi=" << fi << ", xi=" << xi << ", yi=" << yi;
                    }
                }
            }
        }
    }

    void compare(const memory::ptr input, const memory::ptr output, resample::InterpolateOp::InterpolateMode operation, uint32_t align_corners) {
        auto dt = input->get_layout().data_type;
        if (operation == resample::InterpolateOp::InterpolateMode::NEAREST) {
            // Nearest resampling implicitly ignores align_corners
            if (dt == data_types::f32) {
                compare_nearest_typed<float>(input, output, 0);
            } else if (dt == data_types::f16) {
                compare_nearest_typed<ov::float16>(input, output, 0);
            } else if (dt == data_types::bf16) {
                compare_nearest_typed<ov::bfloat16>(input, output, 0);
            } else if (dt == data_types::i8) {
                compare_nearest_typed<int8_t>(input, output, 0);
            } else if (dt == data_types::u8) {
                compare_nearest_typed<uint8_t>(input, output, 0);
            } else {
                FAIL() << "Not supported data type: " << static_cast<size_t>(dt);
            }
        } else {
            FAIL() << "Not supported resample_type: " << static_cast<int32_t>(operation);
        }
    }

    void execute(const resample_random_test_params& params, bool is_caching_test) {
        auto& engine = get_test_engine();

        auto in_layout = layout(params.input_type, params.in_format, params.input_size);

        cldnn::topology topo;
        topo.add(input_layout("in", in_layout));
        auto prim = resample("resample", input_info("in"), params.output_size, params.num_filter, params.operation_type);
        topo.add(prim);

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"resample", {params.out_format, ""}} }));
        cldnn::network::ptr net = get_network(engine, topo, config, get_test_stream_ptr(), is_caching_test);

        auto in_mem = engine.allocate_memory(in_layout);
        fill_random(in_mem);
        net->set_input_data("in", in_mem);

        auto result = net->execute();
        auto output = result.at("resample").get_memory();

        std::string kernel = "";
        if (!is_caching_test) {
            for (auto& info : net->get_primitives_info()) {
                if (info.original_id == "resample") {
                    kernel = info.kernel_id;
                }
            }
        }
    }
};

TEST_P(resample_random_test, random) {
    execute(GetParam(), false);
}

struct resample_random_test_param_generator : std::vector<resample_random_test_params> {
    resample_random_test_param_generator& add(resample_random_test_params params) {
        push_back(params);
        return *this;
    }

    resample_random_test_param_generator& smoke_params(data_types type, format::type input_format, format::type output_format) {
        push_back(resample_random_test_params{ type, {1, 17, 5, 9}, {1, 17, 15, 18}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, input_format, output_format });
        push_back(resample_random_test_params{ type, {2, 17, 5, 9}, {2, 17, 15, 18}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, input_format, output_format });
        push_back(resample_random_test_params{ type, {1, 7, 10, 17}, {1, 7, 21, 35}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, input_format, output_format });
        push_back(resample_random_test_params{ type, {2, 7, 10, 17}, {2, 7, 21, 35}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, input_format, output_format });
        return *this;
    }

};

static const std::vector<resample_random_test_params> smoke_resample_params = resample_random_test_param_generator()
                            .smoke_params(data_types::i8, format::b_fs_yx_fsv4, format::b_fs_yx_fsv4)
                            .smoke_params(data_types::u8, format::b_fs_yx_fsv4, format::b_fs_yx_fsv4)

                            .smoke_params(data_types::f32, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16)
                            .smoke_params(data_types::f16, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16)
                            .smoke_params(data_types::bf16, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16)
                            .smoke_params(data_types::i8, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16)
                            .smoke_params(data_types::u8, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16);
INSTANTIATE_TEST_SUITE_P(smoke_resample,
                        resample_random_test,
                        testing::ValuesIn(smoke_resample_params));


/////////////////////////////////////////////////////////////////////////

struct caffe_resample_random_test_params {
    data_types input_type;
    tensor input_size;
    tensor output_size;
    uint32_t num_filter;
    resample::InterpolateOp::InterpolateMode operation_type;
    uint32_t align_corners;
    format::type in_format;
    format::type out_format;
    std::vector<size_t> pads_begin;
    std::vector<size_t> pads_end;
};

struct caffe_resample_random_test : testing::TestWithParam<caffe_resample_random_test_params>
{
    tests::random_generator rg;

    void SetUp() override {
        rg.set_seed(GET_SUITE_NAME);
    }

    template <typename T>
    void fill_random_typed(memory::ptr mem, int min, int max, int k) {
        auto l = mem->get_layout();
        size_t b = l.batch();
        size_t f = l.feature();
        size_t x = l.spatial(0);
        size_t y = l.spatial(1);

        auto data = rg.generate_random_4d<T>(b, f, y, x, min, max, k);
        cldnn::mem_lock<T> ptr(mem, get_test_stream());
        for (size_t bi = 0; bi < b; ++bi) {
            for (size_t fi = 0; fi < f; ++fi) {
                for (size_t yi = 0; yi < y; ++yi) {
                    for (size_t xi = 0; xi < x; ++xi) {
                        auto coords = tensor(batch(bi), feature(fi), spatial(xi, yi, 0, 0));
                        auto offset = mem->get_layout().get_linear_offset(coords);
                        ptr[offset] = data[bi][fi][yi][xi];
                    }
                }
            }
        }
    }

    void fill_random(memory::ptr mem) {
        auto dt = mem->get_layout().data_type;
        switch (dt) {
        case data_types::f32:
            fill_random_typed<float>(mem, -127, 127, 2);
            break;
        case data_types::f16:
            fill_random_typed<ov::float16>(mem, -127, 127, 2);
            break;
        case data_types::bf16:
            fill_random_typed<ov::bfloat16>(mem, -127, 127, 2);
            break;
        case data_types::i8:
            fill_random_typed<int8_t>(mem, -127, 127, 1);
            break;
        case data_types::u8:
            fill_random_typed<uint8_t>(mem, 0, 255, 1);
            break;
        default:
            break;
        }
    }

    template <typename T>
    void compare_outputs(const memory::ptr out_ref, const memory::ptr out_opt) {
        auto output_lay = out_ref->get_layout();
        auto opt_output_lay = out_opt->get_layout();

        size_t b = output_lay.batch();
        size_t f = output_lay.feature();
        size_t x = output_lay.spatial(0);
        size_t y = output_lay.spatial(1);
        cldnn::mem_lock<T, mem_lock_type::read> ref_ptr(out_ref, get_test_stream());
        cldnn::mem_lock<T, mem_lock_type::read> opt_ptr(out_opt, get_test_stream());
        for (size_t bi = 0; bi < b; ++bi) {
            for (size_t fi = 0; fi < f; ++fi) {
                for (size_t yi = 0; yi < y; ++yi) {
                    for (size_t xi = 0; xi < x; ++xi) {
                        auto ref_out_coords = tensor(batch(bi), feature(fi), spatial(xi, yi, 0, 0));
                        auto ref_out_offset = output_lay.get_linear_offset(ref_out_coords);
                        auto ref_out_val = ref_ptr[ref_out_offset];

                        auto opt_out_offset = opt_output_lay.get_linear_offset(ref_out_coords);
                        auto opt_out_val = opt_ptr[opt_out_offset];

                        ASSERT_EQ(ref_out_offset, opt_out_offset);
                        ASSERT_EQ(opt_out_val, ref_out_val);
                    }
                }
            }
        }
    }

    void execute_compare(const caffe_resample_random_test_params& params, bool check_result, bool is_caching_test) {
        auto& engine = get_test_engine();

        auto in_layout = layout(params.input_type, params.in_format, params.input_size);
        auto in_mem = engine.allocate_memory(in_layout);
        fill_random(in_mem);

        cldnn::topology topo;
        topo.add(input_layout("in", in_layout));
        auto prim = resample("resample", input_info("in"), params.output_size, params.num_filter, params.operation_type);
        prim.pads_begin = params.pads_begin;
        prim.pads_end = params.pads_end;
        topo.add(prim);

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"resample"}));
        config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"resample", {params.in_format, "resample_ref"}} }));

        cldnn::network net(engine, topo, config);
        net.set_input_data("in", in_mem);

        auto result = net.execute();
        auto output = result.at("resample").get_memory();

        // Execute resample_opt
        cldnn::topology topo_opt;
        topo_opt.add(input_layout("in", in_layout));
        auto prim_opt = resample("resample_opt", input_info("in"), params.output_size, params.num_filter, params.operation_type);
        prim_opt.pads_begin = params.pads_begin;
        prim_opt.pads_end = params.pads_end;
        topo_opt.add(prim_opt);

        ExecutionConfig config_opt = get_test_default_config(engine);
        config_opt.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"resample_opt"}));
        config_opt.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"resample_opt", {params.in_format, "resample_opt"}} }));

        cldnn::network::ptr net_opt = get_network(engine, topo_opt, config_opt, get_test_stream_ptr(), is_caching_test);

        // Use in_mem from ref network
        net_opt->set_input_data("in", in_mem);

        auto result_opt = net_opt->execute();
        auto output_opt = result_opt.at("resample_opt").get_memory();

        if (check_result == true) {
            // Check data_types
            if (params.input_type == data_types::f32) {
                compare_outputs<float>(output, output_opt);
            } else if (params.input_type == data_types::f16) {
                compare_outputs<ov::float16>(output, output_opt);
            } else if (params.input_type == data_types::bf16) {
                compare_outputs<ov::bfloat16>(output, output_opt);
            } else if (params.input_type == data_types::i8) {
                compare_outputs<int8_t>(output, output_opt);
            } else if (params.input_type == data_types::u8) {
                compare_outputs<uint8_t>(output, output_opt);
            } else {
                FAIL() << "Not supported data type: " << static_cast<size_t>(params.input_type);
            }
        }
    }
};

struct caffe_resample_random_test_param_generator : std::vector<caffe_resample_random_test_params> {
    caffe_resample_random_test_param_generator& add(caffe_resample_random_test_params params) {
        push_back(params);
        return *this;
    }

    caffe_resample_random_test_param_generator& smoke_params(data_types type, format::type input_format, format::type output_format) {
        push_back(caffe_resample_random_test_params{ type, {1, 512, 16, 16}, {1, 512, 32, 32}, 1, resample::InterpolateOp::InterpolateMode::LINEAR, 1, input_format, output_format, {}, {}});
        push_back(caffe_resample_random_test_params{ type, {1, 512, 32, 32}, {1, 512, 16, 16}, 1, resample::InterpolateOp::InterpolateMode::LINEAR, 1, input_format, output_format, {}, {}});
        push_back(caffe_resample_random_test_params{ type, {1, 24, 32, 32}, {1, 24, 64, 64}, 1,   resample::InterpolateOp::InterpolateMode::LINEAR, 1, input_format, output_format, {}, {}});
        push_back(caffe_resample_random_test_params{ type, {1, 24, 96, 96}, {1, 24, 32, 32}, 1,   resample::InterpolateOp::InterpolateMode::LINEAR, 1, input_format, output_format, {}, {}});
        push_back(caffe_resample_random_test_params{ type, {1, 8, 64, 64},  {1, 8, 32, 32},  1,   resample::InterpolateOp::InterpolateMode::LINEAR, 1, input_format, output_format, {}, {}});
        push_back(caffe_resample_random_test_params{ type, {1, 20, 10, 10}, {1, 20, 20, 20}, 1,   resample::InterpolateOp::InterpolateMode::LINEAR, 1, input_format, output_format, {}, {}});
        push_back(caffe_resample_random_test_params{ type, {1, 20, 20, 20}, {1, 20, 10, 10}, 1,   resample::InterpolateOp::InterpolateMode::LINEAR, 1, input_format, output_format, {}, {}});
        // Padding applied
        push_back(caffe_resample_random_test_params{ type, {1, 96, 16, 16}, {1, 96, 32, 32}, 1, resample::InterpolateOp::InterpolateMode::LINEAR, 1, input_format, output_format, {0, 0, 1, 1}, {0, 0, 1, 1}});
        push_back(caffe_resample_random_test_params{ type, {1, 96, 32, 32}, {1, 96, 16, 16}, 1, resample::InterpolateOp::InterpolateMode::LINEAR, 1, input_format, output_format, {0, 0, 1, 1}, {0, 0, 1, 1}});
        return *this;
    }
};

TEST_P(caffe_resample_random_test, random) {
    auto param = GetParam();
    execute_compare(param, true, false);
}

static const std::vector<caffe_resample_random_test_params> caffe_smoke_caffe_fsv16_params = caffe_resample_random_test_param_generator()
                            .smoke_params(data_types::f32, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16)
                            .smoke_params(data_types::f16, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16)
                            .smoke_params(data_types::bf16, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16);
INSTANTIATE_TEST_SUITE_P(caffe_smoke_caffe_fsv16,
                        caffe_resample_random_test,
                        testing::ValuesIn(caffe_smoke_caffe_fsv16_params));

static const std::vector<caffe_resample_random_test_params> caffe_smoke_caffe_fsv32_params = caffe_resample_random_test_param_generator()
                            .smoke_params(data_types::f16, format::fs_b_yx_fsv32, format::fs_b_yx_fsv32)
                            .smoke_params(data_types::bf16, format::fs_b_yx_fsv32, format::fs_b_yx_fsv32);
INSTANTIATE_TEST_SUITE_P(caffe_smoke_caffe_fsv32,
                        caffe_resample_random_test,
                        testing::ValuesIn(caffe_smoke_caffe_fsv32_params));

TEST(resample_gpu, interpolate_in2x2x3x2_nearest1) {
    //  Input  : 2x2x3x2
    //  Output : 2x2x6x4
    //  Sample Type: Nearest

    auto& engine = get_test_engine();
    ov::intel_gpu::ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    int b = 2;
    int f = 2;
    int y = 3;
    int x = 2;
    tensor shape = tensor{batch(b), feature(f), spatial(x, y)};
    auto input = engine.allocate_memory({ data_types::f32, format::bfyx, shape });

    std::vector<int64_t> output_pattern {b, f, y*2, x*2};

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    int32_t antialias = 0;
    float cube_coeff = -0.75f;
    auto mode = resample::InterpolateOp::InterpolateMode::NEAREST;
    auto ctm = resample::InterpolateOp::CoordinateTransformMode::HALF_PIXEL;
    auto nm = resample::InterpolateOp::NearestMode::CEIL;
    auto shapeCalcMode = resample::InterpolateOp::ShapeCalcMode::SIZES;
    topology.add(resample("interpolate", input_info("input"), output_pattern, std::vector<float>{}, {}, {0, 0, 0, 0}, {0, 0, 0, 0}, antialias, cube_coeff, mode, shapeCalcMode, ctm, nm));

    set_values(input, {
        0.f, 1.f, 2.f,
        3.f, 4.f, 5.f,
        6.f, 7.f, 8.f,
        9.f, 10.f, 11.f,
        12.f, 13.f, 14.f,
        15.f, 16.f, 17.f,
        18.f, 19.f, 20.f,
        21.f, 22.f, 23.f,
    });

    cldnn::network net{ engine, topology, config };

    net.set_input_data("input", input);

    auto outputs = net.execute();

    auto output = outputs.at("interpolate").get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    float answers[96] = {
         0.f,  1.f,  1.f,  1.f,
         2.f,  3.f,  3.f,  3.f,
         2.f,  3.f,  3.f,  3.f,
         4.f,  5.f,  5.f,  5.f,
         4.f,  5.f,  5.f,  5.f,
         4.f,  5.f,  5.f,  5.f,

         6.f,  7.f,  7.f,  7.f,
         8.f,  9.f,  9.f,  9.f,
         8.f,  9.f,  9.f,  9.f,
        10.f, 11.f, 11.f, 11.f,
        10.f, 11.f, 11.f, 11.f,
        10.f, 11.f, 11.f, 11.f,

        12.f, 13.f, 13.f, 13.f,
        14.f, 15.f, 15.f, 15.f,
        14.f, 15.f, 15.f, 15.f,
        16.f, 17.f, 17.f, 17.f,
        16.f, 17.f, 17.f, 17.f,
        16.f, 17.f, 17.f, 17.f,

        18.f, 19.f, 19.f, 19.f,
        20.f, 21.f, 21.f, 21.f,
        20.f, 21.f, 21.f, 21.f,
        22.f, 23.f, 23.f, 23.f,
        22.f, 23.f, 23.f, 23.f,
        22.f, 23.f, 23.f, 23.f,
    };

    for (int i = 0; i < 2; ++i) { // B
        for (int j = 0; j < 2; ++j) { // F
            for (int k = 0; k < 4; ++k) { // Y
                for (int l = 0; l < 6; ++l) { // X
                    auto linear_id = l + k * 6 + j * 4 * 6 + i * 2 * 4 * 6;
                    ASSERT_TRUE(are_equal(answers[linear_id], output_ptr[linear_id])) << linear_id;
                }
            }
        }
    }
}

TEST(resample_gpu, interpolate_in2x2x3x2_nearest2) {
    //  Input  : 2x2x3x2
    //  Output : 2x2x6x4
    //  Sample Type: Nearest

    auto& engine = get_test_engine();
    ov::intel_gpu::ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    int b = 2;
    int f = 2;
    int y = 3;
    int x = 2;
    tensor shape = tensor{batch(b), feature(f), spatial(x, y)};
    auto input = engine.allocate_memory({ data_types::f32, format::bfyx, shape });

    std::vector<int64_t> output_pattern {b, f, y*2, x*2};

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    int32_t antialias = 0;
    float cube_coeff = -0.75f;
    auto mode = resample::InterpolateOp::InterpolateMode::NEAREST;
    auto ctm = resample::InterpolateOp::CoordinateTransformMode::HALF_PIXEL;
    auto nm = resample::InterpolateOp::NearestMode::ROUND_PREFER_FLOOR;
    auto shapeCalcMode = resample::InterpolateOp::ShapeCalcMode::SIZES;
    topology.add(resample("interpolate", input_info("input"), output_pattern, std::vector<float>{}, {}, {0, 0, 0, 0}, {0, 0, 0, 0}, antialias, cube_coeff, mode, shapeCalcMode, ctm, nm));

    set_values(input, {
        0.f, 1.f, 2.f,
        3.f, 4.f, 5.f,
        6.f, 7.f, 8.f,
        9.f, 10.f, 11.f,
        12.f, 13.f, 14.f,
        15.f, 16.f, 17.f,
        18.f, 19.f, 20.f,
        21.f, 22.f, 23.f,
    });

    cldnn::network net{ engine, topology, config };

    net.set_input_data("input", input);

    auto outputs = net.execute();

    auto output = outputs.at("interpolate").get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    float answers[96] = {
         0.f,  0.f,  1.f,  1.f,
         0.f,  0.f,  1.f,  1.f,
         2.f,  2.f,  3.f,  3.f,
         2.f,  2.f,  3.f,  3.f,
         4.f,  4.f,  5.f,  5.f,
         4.f,  4.f,  5.f,  5.f,

         6.f,  6.f,  7.f,  7.f,
         6.f,  6.f,  7.f,  7.f,
         8.f,  8.f,  9.f,  9.f,
         8.f,  8.f,  9.f,  9.f,
        10.f, 10.f, 11.f, 11.f,
        10.f, 10.f, 11.f, 11.f,

        12.f, 12.f, 13.f, 13.f,
        12.f, 12.f, 13.f, 13.f,
        14.f, 14.f, 15.f, 15.f,
        14.f, 14.f, 15.f, 15.f,
        16.f, 16.f, 17.f, 17.f,
        16.f, 16.f, 17.f, 17.f,

        18.f, 18.f, 19.f, 19.f,
        18.f, 18.f, 19.f, 19.f,
        20.f, 20.f, 21.f, 21.f,
        20.f, 20.f, 21.f, 21.f,
        22.f, 22.f, 23.f, 23.f,
        22.f, 22.f, 23.f, 23.f,
    };

    for (int i = 0; i < 2; ++i) { // B
        for (int j = 0; j < 2; ++j) { // F
            for (int k = 0; k < 4; ++k) { // Y
                for (int l = 0; l < 6; ++l) { // X
                    auto linear_id = l + k * 6 + j * 4 * 6 + i * 2 * 4 * 6;
                    ASSERT_TRUE(are_equal(answers[linear_id], output_ptr[linear_id])) << linear_id;
                }
            }
        }
    }
}

TEST(resample_gpu, interpolate_in2x2x3x2_nearest3) {
    //  Input  : 2x2x3x2
    //  Output : 2x2x6x4
    //  Sample Type: Nearest

    auto& engine = get_test_engine();
    ov::intel_gpu::ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    int b = 2;
    int f = 2;
    int y = 3;
    int x = 2;
    tensor shape = tensor{batch(b), feature(f), spatial(x, y)};
    auto input = engine.allocate_memory({ data_types::f32, format::bfyx, shape });

    std::vector<int64_t> output_pattern {b, f, y*2, x*2};

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    int32_t antialias = 0;
    float cube_coeff = -0.75f;
    auto mode = resample::InterpolateOp::InterpolateMode::NEAREST;
    auto ctm = resample::InterpolateOp::CoordinateTransformMode::HALF_PIXEL;
    auto nm = resample::InterpolateOp::NearestMode::ROUND_PREFER_CEIL;
    auto shapeCalcMode = resample::InterpolateOp::ShapeCalcMode::SIZES;
    topology.add(resample("interpolate", input_info("input"), output_pattern, std::vector<float>{}, {}, {0, 0, 0, 0}, {0, 0, 0, 0}, antialias, cube_coeff, mode, shapeCalcMode, ctm, nm));

    set_values(input, {
        0.f, 1.f, 2.f,
        3.f, 4.f, 5.f,
        6.f, 7.f, 8.f,
        9.f, 10.f, 11.f,
        12.f, 13.f, 14.f,
        15.f, 16.f, 17.f,
        18.f, 19.f, 20.f,
        21.f, 22.f, 23.f,
    });

    cldnn::network net{ engine, topology, config };

    net.set_input_data("input", input);

    auto outputs = net.execute();

    auto output = outputs.at("interpolate").get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    float answers[96] = {
         0.f,  0.f,  1.f,  1.f,
         0.f,  0.f,  1.f,  1.f,
         2.f,  2.f,  3.f,  3.f,
         2.f,  2.f,  3.f,  3.f,
         4.f,  4.f,  5.f,  5.f,
         4.f,  4.f,  5.f,  5.f,

         6.f,  6.f,  7.f,  7.f,
         6.f,  6.f,  7.f,  7.f,
         8.f,  8.f,  9.f,  9.f,
         8.f,  8.f,  9.f,  9.f,
        10.f, 10.f, 11.f, 11.f,
        10.f, 10.f, 11.f, 11.f,

        12.f, 12.f, 13.f, 13.f,
        12.f, 12.f, 13.f, 13.f,
        14.f, 14.f, 15.f, 15.f,
        14.f, 14.f, 15.f, 15.f,
        16.f, 16.f, 17.f, 17.f,
        16.f, 16.f, 17.f, 17.f,

        18.f, 18.f, 19.f, 19.f,
        18.f, 18.f, 19.f, 19.f,
        20.f, 20.f, 21.f, 21.f,
        20.f, 20.f, 21.f, 21.f,
        22.f, 22.f, 23.f, 23.f,
        22.f, 22.f, 23.f, 23.f,
    };

    for (int i = 0; i < 2; ++i) { // B
        for (int j = 0; j < 2; ++j) { // F
            for (int k = 0; k < 4; ++k) { // Y
                for (int l = 0; l < 6; ++l) { // X
                    auto linear_id = l + k * 6 + j * 4 * 6 + i * 2 * 4 * 6;
                    ASSERT_TRUE(are_equal(answers[linear_id], output_ptr[linear_id])) << linear_id;
                }
            }
        }
    }
}

TEST(resample_gpu, interpolate_in2x2x3x2_nearest4) {
    //  Input  : 2x2x3x2
    //  Output : 2x2x6x4
    //  Sample Type: Nearest

    auto& engine = get_test_engine();
    ov::intel_gpu::ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    int b = 2;
    int f = 2;
    int y = 3;
    int x = 2;
    tensor shape = tensor{batch(b), feature(f), spatial(x, y)};
    auto input = engine.allocate_memory({ data_types::f32, format::bfyx, shape });

    std::vector<int64_t> output_pattern {b, f, y*2, x*2};

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    int32_t antialias = 0;
    float cube_coeff = -0.75f;
    auto mode = resample::InterpolateOp::InterpolateMode::NEAREST;
    auto ctm = resample::InterpolateOp::CoordinateTransformMode::HALF_PIXEL;
    auto nm = resample::InterpolateOp::NearestMode::FLOOR;
    auto shapeCalcMode = resample::InterpolateOp::ShapeCalcMode::SIZES;
    topology.add(resample("interpolate", input_info("input"), output_pattern, std::vector<float>{}, {}, {0, 0, 0, 0}, {0, 0, 0, 0}, antialias, cube_coeff, mode, shapeCalcMode, ctm, nm));

    set_values(input, {
        0.f, 1.f, 2.f,
        3.f, 4.f, 5.f,
        6.f, 7.f, 8.f,
        9.f, 10.f, 11.f,
        12.f, 13.f, 14.f,
        15.f, 16.f, 17.f,
        18.f, 19.f, 20.f,
        21.f, 22.f, 23.f,
    });

    cldnn::network net{ engine, topology, config };

    net.set_input_data("input", input);

    auto outputs = net.execute();

    auto output = outputs.at("interpolate").get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    float answers[96] = {
         0.f,  0.f,  0.f,  1.f,
         0.f,  0.f,  0.f,  1.f,
         0.f,  0.f,  0.f,  1.f,
         2.f,  2.f,  2.f,  3.f,
         2.f,  2.f,  2.f,  3.f,
         4.f,  4.f,  4.f,  5.f,

         6.f,  6.f,  6.f,  7.f,
         6.f,  6.f,  6.f,  7.f,
         6.f,  6.f,  6.f,  7.f,
         8.f,  8.f,  8.f,  9.f,
         8.f,  8.f,  8.f,  9.f,
        10.f, 10.f, 10.f, 11.f,

        12.f, 12.f, 12.f, 13.f,
        12.f, 12.f, 12.f, 13.f,
        12.f, 12.f, 12.f, 13.f,
        14.f, 14.f, 14.f, 15.f,
        14.f, 14.f, 14.f, 15.f,
        16.f, 16.f, 16.f, 17.f,

        18.f, 18.f, 18.f, 19.f,
        18.f, 18.f, 18.f, 19.f,
        18.f, 18.f, 18.f, 19.f,
        20.f, 20.f, 20.f, 21.f,
        20.f, 20.f, 20.f, 21.f,
        22.f, 22.f, 22.f, 23.f,
    };

    for (int i = 0; i < 2; ++i) { // B
        for (int j = 0; j < 2; ++j) { // F
            for (int k = 0; k < 4; ++k) { // Y
                for (int l = 0; l < 6; ++l) { // X
                    auto linear_id = l + k * 6 + j * 4 * 6 + i * 2 * 4 * 6;
                    ASSERT_TRUE(are_equal(answers[linear_id], output_ptr[linear_id])) << linear_id;
                }
            }
        }
    }
}

TEST(resample_gpu, interpolate_in2x2x3x2_nearest5) {
    //  Input  : 2x2x3x2
    //  Output : 2x2x6x4
    //  Sample Type: Nearest

    auto& engine = get_test_engine();
    ov::intel_gpu::ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    int b = 2;
    int f = 2;
    int y = 3;
    int x = 2;
    tensor shape = tensor{batch(b), feature(f), spatial(x, y)};
    auto input = engine.allocate_memory({ data_types::f32, format::bfyx, shape });

    std::vector<int64_t> output_pattern {b, f, y*2, x*2};

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    int32_t antialias = 0;
    float cube_coeff = -0.75f;
    auto mode = resample::InterpolateOp::InterpolateMode::NEAREST;
    auto ctm = resample::InterpolateOp::CoordinateTransformMode::HALF_PIXEL;
    auto nm = resample::InterpolateOp::NearestMode::SIMPLE;
    auto shapeCalcMode = resample::InterpolateOp::ShapeCalcMode::SIZES;
    topology.add(resample("interpolate", input_info("input"), output_pattern, std::vector<float>{}, {}, {0, 0, 0, 0}, {0, 0, 0, 0}, antialias, cube_coeff, mode, shapeCalcMode, ctm, nm));

    set_values(input, {
        0.f, 1.f, 2.f,
        3.f, 4.f, 5.f,
        6.f, 7.f, 8.f,
        9.f, 10.f, 11.f,
        12.f, 13.f, 14.f,
        15.f, 16.f, 17.f,
        18.f, 19.f, 20.f,
        21.f, 22.f, 23.f,
    });

    cldnn::network net{ engine, topology, config };

    net.set_input_data("input", input);

    auto outputs = net.execute();

    auto output = outputs.at("interpolate").get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    float answers[96] = {
         0.f,  0.f,  0.f,  1.f,
         0.f,  0.f,  0.f,  1.f,
         0.f,  0.f,  0.f,  1.f,
         2.f,  2.f,  2.f,  3.f,
         2.f,  2.f,  2.f,  3.f,
         4.f,  4.f,  4.f,  5.f,

         6.f,  6.f,  6.f,  7.f,
         6.f,  6.f,  6.f,  7.f,
         6.f,  6.f,  6.f,  7.f,
         8.f,  8.f,  8.f,  9.f,
         8.f,  8.f,  8.f,  9.f,
        10.f, 10.f, 10.f, 11.f,

        12.f, 12.f, 12.f, 13.f,
        12.f, 12.f, 12.f, 13.f,
        12.f, 12.f, 12.f, 13.f,
        14.f, 14.f, 14.f, 15.f,
        14.f, 14.f, 14.f, 15.f,
        16.f, 16.f, 16.f, 17.f,

        18.f, 18.f, 18.f, 19.f,
        18.f, 18.f, 18.f, 19.f,
        18.f, 18.f, 18.f, 19.f,
        20.f, 20.f, 20.f, 21.f,
        20.f, 20.f, 20.f, 21.f,
        22.f, 22.f, 22.f, 23.f,
    };

    for (int i = 0; i < 2; ++i) { // B
        for (int j = 0; j < 2; ++j) { // F
            for (int k = 0; k < 4; ++k) { // Y
                for (int l = 0; l < 6; ++l) { // X
                    auto linear_id = l + k * 6 + j * 4 * 6 + i * 2 * 4 * 6;
                    ASSERT_TRUE(are_equal(answers[linear_id], output_ptr[linear_id])) << linear_id;
                }
            }
        }
    }
}

TEST(resample_gpu, interpolate_in2x2x3x2_coord_transform_mode1) {
    //  Input  : 2x2x3x2
    //  Output : 2x2x6x4
    //  Sample Type: Nearest

    auto& engine = get_test_engine();
    ov::intel_gpu::ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    int b = 2;
    int f = 2;
    int y = 3;
    int x = 2;
    tensor shape = tensor{batch(b), feature(f), spatial(x, y)};
    auto input = engine.allocate_memory({ data_types::f32, format::bfyx, shape });

    y = 2;
    x = 3;
    std::vector<int64_t> output_pattern {b, f, y, x};

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    int32_t antialias = 0;
    float cube_coeff = -0.75f;
    auto mode = resample::InterpolateOp::InterpolateMode::NEAREST;
    auto ctm = resample::InterpolateOp::CoordinateTransformMode::HALF_PIXEL;
    auto nm = resample::InterpolateOp::NearestMode::ROUND_PREFER_FLOOR;
    auto shapeCalcMode = resample::InterpolateOp::ShapeCalcMode::SIZES;
    topology.add(resample("interpolate", input_info("input"), output_pattern, std::vector<float>{}, {}, {0, 0, 0, 0}, {0, 0, 0, 0}, antialias, cube_coeff, mode, shapeCalcMode, ctm, nm));

    set_values(input, {
        0.f, 1.f, 2.f,
        3.f, 4.f, 5.f,
        6.f, 7.f, 8.f,
        9.f, 10.f, 11.f,
        12.f, 13.f, 14.f,
        15.f, 16.f, 17.f,
        18.f, 19.f, 20.f,
        21.f, 22.f, 23.f,
    });

    cldnn::network net{ engine, topology, config };

    net.set_input_data("input", input);

    auto outputs = net.execute();

    auto output = outputs.at("interpolate").get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    std::vector<float> answers = {
         0.f,  0.f,  1.f,
         4.f,  4.f,  5.f,

         6.f,  6.f,  7.f,
        10.f, 10.f, 11.f,

        12.f, 12.f, 13.f,
        16.f, 16.f, 17.f,

        18.f, 18.f, 19.f,
        22.f, 22.f, 23.f,
    };

    ASSERT_EQ(answers.size(), output_ptr.size());
    for (size_t i = 0; i < answers.size(); ++i) {
        ASSERT_TRUE(are_equal(answers[i], output_ptr[i])) << i;
    }
}

TEST(resample_gpu, interpolate_in2x2x3x2_coord_transform_mode2) {
    //  Input  : 2x2x3x2
    //  Output : 2x2x6x4
    //  Sample Type: Nearest

    auto& engine = get_test_engine();
    ov::intel_gpu::ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    int b = 2;
    int f = 2;
    int y = 3;
    int x = 2;
    tensor shape = tensor{batch(b), feature(f), spatial(x, y)};
    auto input = engine.allocate_memory({ data_types::f32, format::bfyx, shape });

    y = 1;
    x = 3;
    std::vector<int64_t> output_pattern {b, f, y, x};

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    int32_t antialias = 0;
    float cube_coeff = -0.75f;
    auto mode = resample::InterpolateOp::InterpolateMode::NEAREST;
    auto ctm = resample::InterpolateOp::CoordinateTransformMode::PYTORCH_HALF_PIXEL;
    auto nm = resample::InterpolateOp::NearestMode::ROUND_PREFER_FLOOR;
    auto shapeCalcMode = resample::InterpolateOp::ShapeCalcMode::SIZES;
    topology.add(resample("interpolate", input_info("input"), output_pattern, std::vector<float>{}, {}, {0, 0, 0, 0}, {0, 0, 0, 0}, antialias, cube_coeff, mode, shapeCalcMode, ctm, nm));

    set_values(input, {
        0.f, 1.f, 2.f,
        3.f, 4.f, 5.f,
        6.f, 7.f, 8.f,
        9.f, 10.f, 11.f,
        12.f, 13.f, 14.f,
        15.f, 16.f, 17.f,
        18.f, 19.f, 20.f,
        21.f, 22.f, 23.f,
    });

    cldnn::network net{ engine, topology, config };

    net.set_input_data("input", input);

    auto outputs = net.execute();

    auto output = outputs.at("interpolate").get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    std::vector<float> answers = {
         0.f,  0.f,  1.f,
         6.f,  6.f,  7.f,

        12.f, 12.f, 13.f,
        18.f, 18.f, 19.f,
    };

    ASSERT_EQ(answers.size(), output_ptr.size());
    for (size_t i = 0; i < answers.size(); ++i) {
        ASSERT_TRUE(are_equal(answers[i], output_ptr[i])) << i;
    }
}

TEST(resample_gpu, interpolate_in2x2x3x2_coord_transform_mode3) {
    //  Input  : 2x2x3x2
    //  Output : 2x2x6x4
    //  Sample Type: Nearest

    auto& engine = get_test_engine();
    ov::intel_gpu::ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    int b = 2;
    int f = 2;
    int y = 3;
    int x = 2;
    tensor shape = tensor{batch(b), feature(f), spatial(x, y)};
    auto input = engine.allocate_memory({ data_types::f32, format::bfyx, shape });

    y = 2;
    x = 3;
    std::vector<int64_t> output_pattern {b, f, y, x};

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    int32_t antialias = 0;
    float cube_coeff = -0.75f;
    auto mode = resample::InterpolateOp::InterpolateMode::NEAREST;
    auto ctm = resample::InterpolateOp::CoordinateTransformMode::ASYMMETRIC;
    auto nm = resample::InterpolateOp::NearestMode::ROUND_PREFER_FLOOR;
    auto shapeCalcMode = resample::InterpolateOp::ShapeCalcMode::SIZES;
    topology.add(resample("interpolate", input_info("input"), output_pattern, std::vector<float>{}, {}, {0, 0, 0, 0}, {0, 0, 0, 0}, antialias, cube_coeff, mode, shapeCalcMode, ctm, nm));

    set_values(input, {
        0.f, 1.f, 2.f,
        3.f, 4.f, 5.f,
        6.f, 7.f, 8.f,
        9.f, 10.f, 11.f,
        12.f, 13.f, 14.f,
        15.f, 16.f, 17.f,
        18.f, 19.f, 20.f,
        21.f, 22.f, 23.f,
    });

    cldnn::network net{ engine, topology, config };

    net.set_input_data("input", input);

    auto outputs = net.execute();

    auto output = outputs.at("interpolate").get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    std::vector<float> answers = {
         0.f,  1.f,  1.f,
         2.f,  3.f,  3.f,

         6.f,  7.f,  7.f,
         8.f,  9.f,  9.f,

        12.f, 13.f, 13.f,
        14.f, 15.f, 15.f,

        18.f, 19.f, 19.f,
        20.f, 21.f, 21.f,
    };

    ASSERT_EQ(answers.size(), output_ptr.size());
    for (size_t i = 0; i < answers.size(); ++i) {
        ASSERT_TRUE(are_equal(answers[i], output_ptr[i])) << i;
    }
}

TEST(resample_gpu, interpolate_in2x2x3x2_coord_transform_mode4) {
    //  Input  : 2x2x3x2
    //  Output : 2x2x6x4
    //  Sample Type: Nearest

    auto& engine = get_test_engine();
    ov::intel_gpu::ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    int b = 2;
    int f = 2;
    int y = 3;
    int x = 2;
    tensor shape = tensor{batch(b), feature(f), spatial(x, y)};
    auto input = engine.allocate_memory({ data_types::f32, format::bfyx, shape });

    y = 2;
    x = 3;
    std::vector<int64_t> output_pattern {b, f, y, x};

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    int32_t antialias = 0;
    float cube_coeff = -0.75f;
    auto mode = resample::InterpolateOp::InterpolateMode::NEAREST;
    auto ctm = resample::InterpolateOp::CoordinateTransformMode::TF_HALF_PIXEL_FOR_NN;
    auto nm = resample::InterpolateOp::NearestMode::ROUND_PREFER_FLOOR;
    auto shapeCalcMode = resample::InterpolateOp::ShapeCalcMode::SIZES;
    topology.add(resample("interpolate", input_info("input"), output_pattern, std::vector<float>{}, {}, {0, 0, 0, 0}, {0, 0, 0, 0}, antialias, cube_coeff, mode, shapeCalcMode, ctm, nm));

    set_values(input, {
        0.f, 1.f, 2.f,
        3.f, 4.f, 5.f,
        6.f, 7.f, 8.f,
        9.f, 10.f, 11.f,
        12.f, 13.f, 14.f,
        15.f, 16.f, 17.f,
        18.f, 19.f, 20.f,
        21.f, 22.f, 23.f,
    });

    cldnn::network net{ engine, topology, config };

    net.set_input_data("input", input);

    auto outputs = net.execute();

    auto output = outputs.at("interpolate").get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    std::vector<float> answers = {
         2.f,  3.f,  3.f,
         4.f,  5.f,  5.f,

         8.f,  9.f,  9.f,
        10.f, 11.f, 11.f,

        14.f, 15.f, 15.f,
        16.f, 17.f, 17.f,

        20.f, 21.f, 21.f,
        22.f, 23.f, 23.f,
    };

    ASSERT_EQ(answers.size(), output_ptr.size());
    for (size_t i = 0; i < answers.size(); ++i) {
        ASSERT_TRUE(are_equal(answers[i], output_ptr[i])) << i;
    }
}

TEST(resample_gpu, interpolate_in2x2x3x2_coord_transform_mode5) {
    //  Input  : 2x2x3x2
    //  Output : 2x2x6x4
    //  Sample Type: Nearest

    auto& engine = get_test_engine();
    ov::intel_gpu::ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    int b = 2;
    int f = 2;
    int y = 3;
    int x = 2;
    tensor shape = tensor{batch(b), feature(f), spatial(x, y)};
    auto input = engine.allocate_memory({ data_types::f32, format::bfyx, shape });

    y = 2;
    x = 3;
    std::vector<int64_t> output_pattern {b, f, y, x};

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    int32_t antialias = 0;
    float cube_coeff = -0.75f;
    auto mode = resample::InterpolateOp::InterpolateMode::NEAREST;
    auto ctm = resample::InterpolateOp::CoordinateTransformMode::ALIGN_CORNERS;
    auto nm = resample::InterpolateOp::NearestMode::ROUND_PREFER_FLOOR;
    auto shapeCalcMode = resample::InterpolateOp::ShapeCalcMode::SIZES;
    topology.add(resample("interpolate", input_info("input"), output_pattern, std::vector<float>{}, {}, {0, 0, 0, 0}, {0, 0, 0, 0}, antialias, cube_coeff, mode, shapeCalcMode, ctm, nm));

    set_values(input, {
        0.f, 1.f, 2.f,
        3.f, 4.f, 5.f,
        6.f, 7.f, 8.f,
        9.f, 10.f, 11.f,
        12.f, 13.f, 14.f,
        15.f, 16.f, 17.f,
        18.f, 19.f, 20.f,
        21.f, 22.f, 23.f,
    });

    cldnn::network net{ engine, topology, config };

    net.set_input_data("input", input);

    auto outputs = net.execute();

    auto output = outputs.at("interpolate").get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    std::vector<float> answers = {
         0.f,  0.f,  1.f,
         4.f,  4.f,  5.f,

         6.f,  6.f,  7.f,
        10.f, 10.f, 11.f,

        12.f, 12.f, 13.f,
        16.f, 16.f, 17.f,

        18.f, 18.f, 19.f,
        22.f, 22.f, 23.f,
    };

    ASSERT_EQ(answers.size(), output_ptr.size());
    for (size_t i = 0; i < answers.size(); ++i) {
        ASSERT_TRUE(are_equal(answers[i], output_ptr[i])) << i;
    }
}

TEST(resample_gpu, interpolate_in2x2x3x2_cubic) {
    //  Input  : 2x2x3x2
    //  Output : 2x2x6x4
    //  Sample Type: Nearest

    auto& engine = get_test_engine();
    ov::intel_gpu::ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    int b = 2;
    int f = 2;
    int y = 3;
    int x = 2;
    tensor shape = tensor{batch(b), feature(f), spatial(x, y)};
    auto input = engine.allocate_memory({ data_types::f32, format::bfyx, shape });

    y = 2;
    x = 3;
    std::vector<int64_t> output_pattern {b, f, y, x};

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    int32_t antialias = 0;
    float cube_coeff = -0.75f;
    auto mode = resample::InterpolateOp::InterpolateMode::CUBIC;
    auto shapeCalcMode = resample::InterpolateOp::ShapeCalcMode::SIZES;
    topology.add(resample("interpolate", input_info("input"), output_pattern, std::vector<float>{}, {}, {0, 0, 0, 0}, {0, 0, 0, 0}, antialias, cube_coeff, mode, shapeCalcMode));

    set_values(input, {
        0.f, 1.f, 2.f,
        3.f, 4.f, 5.f,
        6.f, 7.f, 8.f,
        9.f, 10.f, 11.f,
        12.f, 13.f, 14.f,
        15.f, 16.f, 17.f,
        18.f, 19.f, 20.f,
        21.f, 22.f, 23.f,
    });

    cldnn::network net{ engine, topology, config };

    net.set_input_data("input", input);

    auto outputs = net.execute();

    auto output = outputs.at("interpolate").get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    std::vector<float> answers = {
         0.29600694f,  0.8828125f,  1.46961806f,
         3.53038194f,  4.1171875f,  4.70399306f,

         6.29600694f,  6.8828125f,  7.46961806f,
         9.53038194f, 10.1171875f, 10.70399306f,

        12.29600694f, 12.8828125f, 13.46961806f,
        15.53038194f, 16.1171875f, 16.70399306f,

        18.29600694f, 18.8828125f, 19.46961806f,
        21.53038194f, 22.1171875f, 22.70399306f,
    };

    ASSERT_EQ(answers.size(), output_ptr.size());
    for (size_t i = 0; i < answers.size(); ++i) {
        ASSERT_TRUE(are_equal(answers[i], output_ptr[i])) << i;
    }
}

TEST(resample_gpu, interpolate_in2x2x3x2_cubic2) {
    //  Input  : 2x2x3x2
    //  Output : 2x2x6x4
    //  Sample Type: Nearest

    auto& engine = get_test_engine();
    ov::intel_gpu::ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    int b = 1;
    int f = 1;
    int y = 3;
    int x = 2;
    tensor shape = tensor{batch(b), feature(f), spatial(x, y)};
    auto input = engine.allocate_memory({ data_types::f32, format::bfyx, shape });

    x = 3;
    std::vector<int64_t> output_pattern {b, f, y, x};

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    int32_t antialias = 0;
    float cube_coeff = -0.75f;
    auto mode = resample::InterpolateOp::InterpolateMode::CUBIC;
    auto shapeCalcMode = resample::InterpolateOp::ShapeCalcMode::SIZES;
    topology.add(resample("interpolate", input_info("input"), output_pattern, std::vector<float>{}, {}, {0, 0, 0, 0}, {0, 0, 0, 0}, antialias, cube_coeff, mode, shapeCalcMode));

    set_values(input, {
        5.f, 1.f, 2.f,
        3.f, 4.f, 5.f,
    });

    cldnn::network net{ engine, topology, config };

    net.set_input_data("input", input);

    auto outputs = net.execute();

    auto output = outputs.at("interpolate").get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    std::vector<float> answers = {
          5.34722222f,  3.f, 0.65277778f,
          1.91319444f, 2.5f, 3.08680556f,
          3.91319444f, 4.5f, 5.08680556f,
    };

    ASSERT_EQ(answers.size(), output_ptr.size());
    for (size_t i = 0; i < answers.size(); ++i) {
        ASSERT_TRUE(are_equal(answers[i], output_ptr[i])) << i;
    }
}

TEST(resample_gpu, interpolate_in2x2x3x2_linear) {
    //  Input  : 2x2x3x2
    //  Output : 2x2x6x4
    //  Sample Type: Nearest

    auto& engine = get_test_engine();
    ov::intel_gpu::ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    int b = 2;
    int f = 2;
    int y = 3;
    int x = 2;
    tensor shape = tensor{batch(b), feature(f), spatial(x, y)};
    auto input = engine.allocate_memory({ data_types::f32, format::bfyx, shape });

    y = 2;
    x = 3;
    std::vector<int64_t> output_pattern {b, f, y, x};

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    int32_t antialias = 0;
    float cube_coeff = -0.75f;
    auto mode = resample::InterpolateOp::InterpolateMode::LINEAR;
    auto shapeCalcMode = resample::InterpolateOp::ShapeCalcMode::SIZES;
    topology.add(resample("interpolate", input_info("input"), output_pattern, std::vector<float>{}, {}, {0, 0, 0, 0}, {0, 0, 0, 0}, antialias, cube_coeff, mode, shapeCalcMode));

    set_values(input, {
        0.f, 1.f, 2.f,
        3.f, 4.f, 5.f,
        6.f, 7.f, 8.f,
        9.f, 10.f, 11.f,
        12.f, 13.f, 14.f,
        15.f, 16.f, 17.f,
        18.f, 19.f, 20.f,
        21.f, 22.f, 23.f,
    });

    cldnn::network net{ engine, topology, config };

    net.set_input_data("input", input);

    auto outputs = net.execute();

    auto output = outputs.at("interpolate").get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    std::vector<float> answers = {
         0.5f,  1.f,  1.5f,
         3.5f,  4.f,  4.5f,

         6.5f,  7.f,  7.5f,
         9.5f, 10.f, 10.5f,

        12.5f, 13.f, 13.5f,
        15.5f, 16.f, 16.5f,

        18.5f, 19.f, 19.5f,
        21.5f, 22.f, 22.5f,
    };

    ASSERT_EQ(answers.size(), output_ptr.size());
    for (size_t i = 0; i < answers.size(); ++i) {
        ASSERT_TRUE(are_equal(answers[i], output_ptr[i])) << i;
    }
}

static tensor create_tensor(const std::vector<int64_t>& shape) {
    switch (shape.size()) {
    case 4:
        return tensor{batch(shape[0]), feature(shape[1]), spatial(shape[2], shape[3])};
        break;
    case 5:
        return tensor{batch(shape[0]), feature(shape[1]), spatial(shape[4], shape[3], shape[2])};
        break;
    default:
        throw std::runtime_error("Only 4d or 5d formats are supported");
    }
}

template <cldnn::format::type FMT>
struct format_wrapper {
    static constexpr cldnn::format::type fmt = FMT;
};

template <typename T>
struct onnx_5d_format : public ::testing::Test {
    onnx_5d_format() : shapes_and_attrs {// resize_downsample_scales_linear
                            {{1, 1, 3, 2, 4},
                             {2, 3, 4},
                             {1, 1, 2, 1, 2},
                             {0.8f, 0.6f, 0.6f},
                             resample::InterpolateOp::CoordinateTransformMode::HALF_PIXEL,
                             resample::InterpolateOp::ShapeCalcMode::SCALES},
                            // resize_downsample_scales_linear_align_corners
                            {{1, 1, 3, 2, 4},
                             {2, 3, 4},
                             {1, 1, 2, 1, 2},
                             {0.8f, 0.6f, 0.6f},
                             resample::InterpolateOp::CoordinateTransformMode::ALIGN_CORNERS,
                             resample::InterpolateOp::ShapeCalcMode::SCALES},
                            // resize_upsample_scales_linear
                            {{1, 1, 2, 2, 2},
                             {2, 3, 4},
                             {1, 1, 4, 4, 4},
                             {2.0, 2.0, 2.0},
                             resample::InterpolateOp::CoordinateTransformMode::HALF_PIXEL,
                             resample::InterpolateOp::ShapeCalcMode::SCALES},
                            // resize_upsample_scales_linear_align_corners
                            {{1, 1, 2, 2, 2},
                             {2, 3, 4},
                             {1, 1, 4, 4, 4},
                             {2.0, 2.0, 2.0},
                             resample::InterpolateOp::CoordinateTransformMode::ALIGN_CORNERS,
                             resample::InterpolateOp::ShapeCalcMode::SCALES},
                            // resize_downsample_sizes_linear_pytorch_half_pixel
                            {{1, 1, 2, 4, 4},
                             {2, 3, 4},
                             {1, 1, 1, 3, 1},
                             {0.5, 0.75, 0.25},
                             resample::InterpolateOp::CoordinateTransformMode::PYTORCH_HALF_PIXEL,
                             resample::InterpolateOp::ShapeCalcMode::SIZES}
        }
        , input_data_list {
            // resize_downsample_scales_linear
            {1.0f,  2.0f,  3.0f,  4.0f,  5.0f,  6.0f,  7.0f,  8.0f,  9.0f,  10.0f, 11.0f, 12.0f,
             13.0f, 14.0f, 15.0f, 16.0f, 17.0f, 18.0f, 19.0f, 20.0f, 21.0f, 22.0f, 23.0f, 24.0f},
            // resize_downsample_scales_linear_align_corners
            {1.0f,  2.0f,  3.0f,  4.0f,  5.0f,  6.0f,  7.0f,  8.0f,  9.0f,  10.0f, 11.0f, 12.0f,
             13.0f, 14.0f, 15.0f, 16.0f, 17.0f, 18.0f, 19.0f, 20.0f, 21.0f, 22.0f, 23.0f, 24.0f},
            // resize_upsample_scales_linear
            {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f},
            // resize_upsample_scales_linear_align_corners
            {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f},
            // resize_downsample_sizes_linear_pytorch_half_pixel
            {1.0f,  2.0f,  3.0f,  4.0f,  5.0f,  6.0f,  7.0f,  8.0f,  9.0f,  10.0f, 11.0f,
             12.0f, 13.0f, 14.0f, 15.0f, 16.0f, 17.0f, 18.0f, 19.0f, 20.0f, 21.0f, 22.0f,
             23.0f, 24.0f, 25.0f, 26.0f, 27.0f, 28.0f, 29.0f, 30.0f, 31.0f, 32.0f}}
        , expected_results {
            // resize_downsample_scales_linear
            {3.6666665, 5.333333, 13.666666, 15.333333},
            // resize_downsample_scales_linear_align_corners
            {1.0, 4.0, 17.0, 20.0},
            // resize_upsample_scales_linear
            {1.0, 1.25, 1.75, 2.0, 1.5, 1.75, 2.25, 2.5, 2.5, 2.75, 3.25, 3.5, 3.0, 3.25, 3.75, 4.0,
             2.0, 2.25, 2.75, 3.0, 2.5, 2.75, 3.25, 3.5, 3.5, 3.75, 4.25, 4.5, 4.0, 4.25, 4.75, 5.0,
             4.0, 4.25, 4.75, 5.0, 4.5, 4.75, 5.25, 5.5, 5.5, 5.75, 6.25, 6.5, 6.0, 6.25, 6.75, 7.0,
             5.0, 5.25, 5.75, 6.0, 5.5, 5.75, 6.25, 6.5, 6.5, 6.75, 7.25, 7.5, 7.0, 7.25, 7.75, 8.0},
            // resize_upsample_scales_linear_align_corners
            {1.0,       1.3333333, 1.6666667, 2.0,       1.6666666, 2.0,       2.3333335, 2.6666667, 2.3333333, 2.6666665,
             3.0,       3.3333335, 3.0,       3.3333333, 3.6666665, 4.0,       2.3333335, 2.6666665, 3.0,       3.3333333,
             3.0,       3.333333,  3.6666665, 3.9999995, 3.6666665, 4.0,       4.3333335, 4.6666665, 4.333333,  4.6666665,
             4.9999995, 5.333333,  3.6666667, 4.0,       4.3333335, 4.6666665, 4.3333335, 4.6666665, 5.0,       5.333333,
             5.0,       5.3333335, 5.666667,  6.0,       5.666667,  5.9999995, 6.333333,  6.666667,  5.0,       5.333333,
             5.6666665, 6.0,       5.666667,  5.9999995, 6.333333,  6.666666,  6.3333335, 6.666666,  7.0,       7.3333335,
             7.0,       7.333333,  7.6666675, 8.0},
            // resize_downsample_sizes_linear_pytorch_half_pixel
            {1.6666667, 7.0, 12.333333}}
      , fmt{T::fmt}
    {}

    struct ShapesAndAttrs {
        std::vector<int64_t> input_data_shape;
        std::vector<int64_t> axes;
        std::vector<int64_t> out_shape;
        std::vector<float> scales_data;
        resample::InterpolateOp::CoordinateTransformMode transform_mode;
        resample::InterpolateOp::ShapeCalcMode calculation_mode;
    };
    std::vector<ShapesAndAttrs> shapes_and_attrs;
    std::vector<std::vector<float>> input_data_list;
    std::vector<std::vector<float>> expected_results;
    format fmt;
};

using cldnn_5d_formats = testing::Types<format_wrapper<format::bfzyx>,
                                        format_wrapper<format::bs_fs_zyx_bsv16_fsv32>,
                                        format_wrapper<format::bs_fs_zyx_bsv16_fsv16>,
                                        format_wrapper<format::bs_fs_zyx_bsv32_fsv32>,
                                        format_wrapper<format::bs_fs_zyx_bsv32_fsv16>>;
TYPED_TEST_SUITE(onnx_5d_format,  cldnn_5d_formats);

TYPED_TEST(onnx_5d_format, interpolate_linear_onnx5d)
{
    auto& engine = get_test_engine();

    std::size_t i = 0;
    for (const auto& s : this->shapes_and_attrs) {
        tensor input_tensor = create_tensor(s.input_data_shape);
        auto input = engine.allocate_memory({ data_types::f32, format::bfzyx, input_tensor });;
        //auto output_tensor = create_tensor(s.out_shape);

        topology topology;

        topology.add(input_layout("input", input->get_layout()));
        topology.add(reorder("input_reordered", input_info("input"), this->fmt, data_types::f32));
        int32_t antialias = 0;
        float cube_coeff = -0.75f;

        resample::InterpolateOp::InterpolateMode mode = resample::InterpolateOp::InterpolateMode::LINEAR_ONNX;
        resample::InterpolateOp::CoordinateTransformMode ctm = s.transform_mode;
        resample::InterpolateOp::ShapeCalcMode shapeCalcMode = s.calculation_mode;
        topology.add(resample("interpolate", input_info("input_reordered"), s.out_shape, s.scales_data, s.axes,
                   {0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}, antialias, cube_coeff, mode, shapeCalcMode, ctm));

        topology.add(reorder("output", input_info("interpolate"), format::bfzyx, data_types::f32));

        set_values(input, this->input_data_list[i]);

        cldnn::network net {engine, topology };
        net.set_input_data("input", input);
        auto outputs = net.execute();

        auto output = outputs.at("output").get_memory();
        cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

        ASSERT_EQ(this->expected_results[i].size(), output_ptr.size());
        for (size_t j = 0; j < this->expected_results[i].size(); ++j) {
            //ASSERT_TRUE(are_equal(expected_results[i][j], output_ptr[i])) << i;
            ASSERT_NEAR(this->expected_results[i][j], output_ptr[j], 0.001) << j;
        }

        ++i;
    }
}

TEST(resample_gpu, interpolate_in1x1x2x4_linear_scale) {
    //  Input  : 1x1x2x4
    //  Output : 1x1x1x2
    //  Sample Type: Linear

    auto& engine = get_test_engine();
    ov::intel_gpu::ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    int b = 1;
    int f = 1;
    int y = 2;
    int x = 4;
    tensor shape = tensor{batch(b), feature(f), spatial(x, y)};
    auto input = engine.allocate_memory({ data_types::f32, format::bfyx, shape });

    y = 1;
    x = 2;
    std::vector<int64_t> output_pattern {b, f, y, x};

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    int32_t antialias = 0;
    float cube_coeff = -0.75f;
    auto mode = resample::InterpolateOp::InterpolateMode::LINEAR;
    auto shapeCalcMode = resample::InterpolateOp::ShapeCalcMode::SCALES;

    topology.add(resample("interpolate", input_info("input"), output_pattern, std::vector<float>{0.6f, 0.6f}, {2, 3}, {0, 0, 0, 0}, {0, 0, 0, 0}, antialias, cube_coeff, mode, shapeCalcMode));

    set_values(input, {
        1.f, 2.f, 3.f, 4.f,
        5.f, 6.f, 7.f, 8.f,
    });

    cldnn::network net{ engine, topology, config };

    net.set_input_data("input", input);

    auto outputs = net.execute();

    auto output = outputs.at("interpolate").get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    std::vector<float> answers = {
         2.6666665f,  4.3333331f
    };

    ASSERT_EQ(answers.size(), output_ptr.size());
    for (size_t i = 0; i < answers.size(); ++i) {
        ASSERT_TRUE(are_equal(answers[i], output_ptr[i])) << i;
    }
}

TEST(resample_gpu, downsampling_u8) {
    auto& engine = get_test_engine();
    auto input = engine.allocate_memory({ { 1, 1, 9, 16 }, data_types::u8, format::bfyx });

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(resample("resample", input_info("input"), {1, 1, 3, 5}, {}, {0, 1, 2, 3}));

    set_values<uint8_t>(input, {
        124, 126, 128, 130, 131, 131, 129, 128, 119, 119, 119, 119, 119, 119, 119, 119,
        125, 124, 120, 118, 115, 111, 109, 106, 103, 109, 95, 120, 155, 150, 142, 139,
        129, 128, 122, 110, 98, 85, 81, 78, 79, 78, 76, 75, 74, 75, 76, 77,
        78, 77, 77, 76, 76, 77, 77, 78, 80, 77, 75, 75, 78, 81, 83, 83,
        79, 79, 78, 78, 78, 77, 75, 75, 70, 71, 73, 74, 76, 76, 75, 74,
        74, 72, 71, 70, 71, 72, 75, 76, 74, 73, 74, 72, 73, 73, 72, 72,
        71, 71, 71, 72, 72, 72, 73, 73, 73, 71, 69, 71, 75, 78, 78, 75,
        72, 72, 75, 77, 79, 79, 79, 78, 76, 75, 74, 72, 72, 73, 74, 75,
        74, 74, 75, 75, 75, 75, 75, 75, 77, 74, 70, 67, 67, 69, 73, 76
    });

    ov::intel_gpu::ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    cldnn::network net{ engine, topology, config };
    net.set_input_data("input", input);

    auto outputs = net.execute();

    auto output = outputs.at("resample").get_memory();
    cldnn::mem_lock<uint8_t, mem_lock_type::read> output_ptr(output, get_test_stream());

    std::vector<uint8_t> ref_out = { 124, 114, 104, 112, 143, 79, 78, 72, 74, 75, 72, 79, 77, 73, 74 };

    for (size_t i = 0; i < ref_out.size(); ++i) {
        ASSERT_EQ(ref_out[i], output_ptr[i]);
    }
}

struct resample_opt_random_test_params {
    data_types input_type;
    tensor input_size;
    tensor output_size;
    uint32_t num_filter;
    resample::InterpolateOp::InterpolateMode operation_type;
    uint32_t align_corners;
    format::type in_format;
    format::type out_format;
    std::vector<size_t> pads_begin;
    std::vector<size_t> pads_end;
    resample::InterpolateOp::CoordinateTransformMode coord_trans_mode =
        resample::InterpolateOp::CoordinateTransformMode::ASYMMETRIC;
    resample::InterpolateOp::NearestMode nearest_mode =
        resample::InterpolateOp::NearestMode::FLOOR;
};

struct resample_opt_random_test : testing::TestWithParam<resample_opt_random_test_params>
{
    tests::random_generator rg;

    void SetUp() override {
        rg.set_seed(GET_SUITE_NAME);
    }

    template <typename T>
    void fill_random_typed(memory::ptr mem, int min, int max, int k) {
        auto l = mem->get_layout();
        size_t b = l.batch();
        size_t f = l.feature();
        size_t x = l.spatial(0);
        size_t y = l.spatial(1);
        size_t z = l.spatial(2);

        auto data = rg.generate_random_5d<T>(b, f, z, y, x, min, max, k);
        mem_lock<T> ptr{mem, get_test_stream()};
        for (size_t bi = 0; bi < b; ++bi) {
            for (size_t fi = 0; fi < f; ++fi) {
                for (size_t zi = 0; zi < z; ++zi) {
                    for (size_t yi = 0; yi < y; ++yi) {
                        for (size_t xi = 0; xi < x; ++xi) {
                            auto coords = tensor(batch(bi), feature(fi), spatial(xi, yi, zi, 0));
                            auto offset = mem->get_layout().get_linear_offset(coords);
                            ptr[offset] = data[bi][fi][zi][yi][xi];
                        }
                    }
                }
            }
        }
    }

    void fill_random(memory::ptr mem) {
        auto dt = mem->get_layout().data_type;
        switch (dt) {
        case data_types::f32:
            fill_random_typed<float>(mem, -127, 127, 2);
            break;
        case data_types::f16:
            fill_random_typed<ov::float16>(mem, -127, 127, 2);
            break;
        case data_types::bf16:
            fill_random_typed<ov::bfloat16>(mem, -127, 127, 2);
            break;
        case data_types::i8:
            fill_random_typed<int8_t>(mem, -127, 127, 1);
            break;
        case data_types::u8:
            fill_random_typed<uint8_t>(mem, 0, 255, 1);
            break;
        default:
            break;
        }
    }

    template <typename T>
    void compare_outputs(const memory::ptr out_ref, const memory::ptr out_opt) {
        auto output_lay = out_ref->get_layout();
        auto opt_output_lay = out_opt->get_layout();

        size_t b = output_lay.batch();
        size_t f = output_lay.feature();
        size_t x = output_lay.spatial(0);
        size_t y = output_lay.spatial(1);
        size_t z = output_lay.spatial(2);
        mem_lock<T> ref_ptr{out_ref, get_test_stream()};
        mem_lock<T> opt_ptr{out_opt, get_test_stream()};
        for (size_t bi = 0; bi < b; ++bi) {
            for (size_t fi = 0; fi < f; ++fi) {
                for (size_t zi = 0; zi < z; ++zi) {
                    for (size_t yi = 0; yi < y; ++yi) {
                        for (size_t xi = 0; xi < x; ++xi) {
                            auto ref_out_coords = tensor(batch(bi), feature(fi), spatial(xi, yi, zi, 0));
                            auto ref_out_offset = output_lay.get_linear_offset(ref_out_coords);
                            auto ref_out_val = ref_ptr[ref_out_offset];
                            auto opt_out_offset = opt_output_lay.get_linear_offset(ref_out_coords);
                            auto opt_out_val = opt_ptr[opt_out_offset];
                            ASSERT_EQ(ref_out_offset, opt_out_offset);
                            if (std::is_same<T, ov::float16>::value || std::is_same<T, ov::bfloat16>::value) {
                                ASSERT_NEAR(static_cast<float>(opt_out_val), static_cast<float>(ref_out_val), 1.e-1f);
                            } else {
                                ASSERT_EQ(opt_out_val, ref_out_val);
                            }
                        }
                    }
                }
            }
        }
    }

    void execute_compare(const resample_opt_random_test_params& params, bool check_result,
                         bool is_caching_test, const std::string& kernel = "resample_opt") {
        auto& engine = get_test_engine();

        const format origin_format = format::dimension(params.in_format) == 4 ? format::bfyx : format::bfzyx;
        auto in_layout = layout(params.input_type, origin_format, params.input_size);
        auto in_mem = engine.allocate_memory(in_layout);
        fill_random(in_mem);

        /// bfyx or bfzyx
        cldnn::topology topo;
        topo.add(input_layout("in", in_layout));
        auto prim = resample("resample", input_info("in"), params.output_size, params.num_filter, params.operation_type);
        prim.pads_begin = params.pads_begin;
        prim.pads_end = params.pads_end;
        prim.coord_trans_mode = params.coord_trans_mode;
        prim.round_mode = params.nearest_mode;
        topo.add(prim);

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"resample"}));
        config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"resample", {origin_format, "resample_ref"}} }));

        network net(engine, topo, config);
        net.set_input_data("in", in_mem);

        // first execution of ref
        auto result = net.execute();
        auto output = result.at("resample").get_memory();

        cldnn::topology topo_opt;
        topo_opt.add(input_layout("in", in_layout));
        topo_opt.add(reorder("in_to_input_type", input_info("in"), params.in_format, params.input_type));
        auto prim_opt = resample("resample_opt", input_info("in_to_input_type"), params.output_size, params.num_filter, params.operation_type);
        prim_opt.pads_begin = params.pads_begin;
        prim_opt.pads_end = params.pads_end;
        prim_opt.coord_trans_mode = params.coord_trans_mode;
        prim_opt.round_mode = params.nearest_mode;
        topo_opt.add(prim_opt);
        topo_opt.add(reorder("res_to_bfyx", input_info("resample_opt"), origin_format, params.input_type));

        ExecutionConfig config_opt = get_test_default_config(engine);
        config_opt.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"resample_opt", "res_to_bfyx"}));
        if (params.operation_type != resample::InterpolateOp::InterpolateMode::LINEAR_ONNX) {
            config_opt.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"resample_opt", {params.in_format, "resample_opt"}} }));
        }

        cldnn::network::ptr net_opt = get_network(engine, topo_opt, config_opt, get_test_stream_ptr(), is_caching_test);

        // Use in_mem from ref network
        net_opt->set_input_data("in", in_mem);

        // first execution of opt
        auto result_opt = net_opt->execute();
        auto output_opt = result_opt.at("res_to_bfyx").get_memory();
        if (!format::is_simple_data_format(params.in_format)) {
            ASSERT_FALSE(format::is_simple_data_format(result_opt.at("resample_opt").get_memory()->get_layout().format));
        }
        if (check_result == true) {
            // Check data_types
            if (params.input_type == data_types::f32) {
                compare_outputs<float>(output, output_opt);
            } else if (params.input_type == data_types::f16) {
                compare_outputs<ov::float16>(output, output_opt);
            } else if (params.input_type == data_types::bf16) {
                compare_outputs<ov::bfloat16>(output, output_opt);
            } else if (params.input_type == data_types::i8) {
                compare_outputs<int8_t>(output, output_opt);
            } else if (params.input_type == data_types::u8) {
                compare_outputs<uint8_t>(output, output_opt);
            } else {
                FAIL() << "Not supported data type: " << static_cast<size_t>(params.input_type);
            }
        }
    }
};

struct resample_opt_random_test_ext : resample_opt_random_test
{
    void execute_perf_test(const resample_opt_random_test_params& params, const std::string& kernel, const bool do_planar = false) {
        auto& engine = get_test_engine();

        const format origin_format = format::dimension(params.in_format) == 4 ? format::bfyx : format::bfzyx;
        auto in_layout = layout(params.input_type, origin_format, params.input_size);
        auto in_mem = engine.allocate_memory(in_layout);
        fill_random(in_mem);

        format working_format = do_planar == true ? origin_format : format(params.in_format);

        cldnn::topology topo_opt;
        topo_opt.add(input_layout("in", in_layout));
        topo_opt.add(reorder("in_to_input_type", input_info("in"), working_format, params.input_type));
        auto prim_opt = resample("resample_opt", input_info("in_to_input_type"), params.output_size, params.num_filter, params.operation_type);
        prim_opt.pads_begin = params.pads_begin;
        prim_opt.pads_end = params.pads_end;
        topo_opt.add(prim_opt);
        topo_opt.add(reorder("res_to_bfyx", input_info("resample_opt"), origin_format, params.input_type));

        ExecutionConfig cfg = get_test_default_config(engine);
        cfg.set_property(ov::enable_profiling(true));
        cfg.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"res_to_bfyx"}));
        cfg.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"resample_opt", {working_format, kernel}} }));

        network net_opt(engine, topo_opt, cfg);

        // Use in_mem from ref network
        net_opt.set_input_data("in", in_mem);

        // first execution of opt
        std::map<primitive_id, network_output> result_opt;
        auto r = 100;
        double exectime = 0.f;
        for (int i = 0; i < r; ++i) {
            result_opt = net_opt.execute();
            exectime += get_profiling_exectime(result_opt, "resample_opt");
        }
        exectime /= r;
        std::string frm_str = format(working_format).to_string();
        std::string input_type = ov::element::Type(params.input_type).get_type_name();
        std::string is_opt = (do_planar == true) ? " not optimazed " : " optimized ";
        std::string mode;
        switch (params.operation_type) {
        case resample::InterpolateOp::InterpolateMode::NEAREST:
            mode = "nearest";
            break;
        case resample::InterpolateOp::InterpolateMode::LINEAR_ONNX:
            mode = "onnx";
            break;
        default:
            mode = "unknown";
        }

        std::cout << "Exectued time " << "" << mode << " " << is_opt << " " << kernel << " " << " input(" << params.input_size.to_string()
                  << ") output(" << params.output_size.to_string() << ") "
                  << frm_str << " " << input_type << " " << exectime << std::endl;

        // Uncomment line below if you like to see the latencies of all operations from last iteration
        //print_profiling_all_exectimes(result_opt);
    }
};

struct resample_onnx_random_test : resample_opt_random_test {
    template <typename T>
    void compare(const memory::ptr out_ref, const memory::ptr out_opt) {
        auto ref_count = out_ref->count();
        auto opt_count = out_opt->count();

        ASSERT_EQ(ref_count, opt_count);

        mem_lock<T> ref_ptr{out_ref, get_test_stream()};
        mem_lock<T> opt_ptr{out_opt, get_test_stream()};
        for (size_t i = 0; i < ref_count; ++i) {
            ASSERT_NEAR(static_cast<float>(opt_ptr[i]), static_cast<float>(ref_ptr[i]), 1.e-1f);
        }
    }

    void execute_compare(const resample_opt_random_test_params& params, bool check_result) {
        auto& engine = get_test_engine();

        const format origin_format = format::dimension(params.in_format) == 4 ? format::bfyx : format::bfzyx;
        auto in_layout = layout(params.input_type, origin_format, params.input_size);
        auto in_mem = engine.allocate_memory(in_layout);
        fill_random(in_mem);

        /// bfyx or bfzyx
        cldnn::topology topo;
        topo.add(input_layout("in", in_layout));
        topo.add(reorder("in_to_input_type", input_info("in"), params.in_format, params.input_type));
        auto prim = resample("resample", input_info("in_to_input_type"), params.output_size, params.num_filter, params.operation_type);
        topo.add(prim);
        topo.add(reorder("res_to_bfyx", input_info("resample"), origin_format, params.input_type));

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"resample", "res_to_bfyx"}));
        ov::intel_gpu::ImplementationDesc resample_impl = { params.in_format, "resample_ref", impl_types::ocl };
        config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ { "resample", resample_impl } }));

        network net(engine, topo, config);
        net.set_input_data("in", in_mem);

        // first execution of ref
        auto result = net.execute();
        auto output = result.at("resample").get_memory();

        cldnn::topology topo_opt;
        topo_opt.add(input_layout("in", in_layout));
        topo_opt.add(reorder("in_to_input_type", input_info("in"), params.in_format, params.input_type));
        auto prim_opt = resample("resample_opt", input_info("in_to_input_type"), params.output_size, params.num_filter, params.operation_type);
        topo_opt.add(prim_opt);
        topo_opt.add(reorder("res_to_bfyx", input_info("resample_opt"), origin_format, params.input_type));

        ExecutionConfig config_opt = get_test_default_config(engine);
        config_opt.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"resample_opt", "res_to_bfyx"}));
        ov::intel_gpu::ImplementationDesc resample_opt_impl = { params.in_format, "resample_onnx", impl_types::ocl };
        config_opt.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ { "resample_opt", resample_opt_impl } }));

        cldnn::network::ptr net_opt = get_network(engine, topo_opt, config_opt, get_test_stream_ptr(), false);

        // Use in_mem from ref network
        net_opt->set_input_data("in", in_mem);

        // first execution of opt
        auto result_opt = net_opt->execute();
        auto output_opt = result_opt.at("resample_opt").get_memory();
        if (!format::is_simple_data_format(params.in_format)) {
            ASSERT_FALSE(format::is_simple_data_format(result_opt.at("resample_opt").get_memory()->get_layout().format));
        }

        // Compares not only outputs but also padding values for block format.
        if (check_result == true) {
            // Check data_types
            if (params.input_type == data_types::f32) {
                compare<float>(output, output_opt);
            } else if (params.input_type == data_types::f16) {
                compare<ov::float16>(output, output_opt);
            } else if (params.input_type == data_types::bf16) {
                compare<ov::bfloat16>(output, output_opt);
            } else if (params.input_type == data_types::i8) {
                compare<int8_t>(output, output_opt);
            } else if (params.input_type == data_types::u8) {
                compare<uint8_t>(output, output_opt);
            } else {
                FAIL() << "Not supported data type: " << static_cast<size_t>(params.input_type);
            }
        }
    }
};

TEST_P(resample_opt_random_test, random) {
    auto param = GetParam();
    execute_compare(param, true, false);
}

TEST_P(resample_opt_random_test_ext, DISABLED_random) {
    auto param = GetParam();
//   Comparison tests (2 lines below) are disabled because they took too much time on big shapes
//    execute_compare(param, true, "resample_opt");
//    execute_compare(param, true, "resample_ref");
    execute_perf_test(param, "resample_opt");
    execute_perf_test(param, "resample_ref", false);
    execute_perf_test(param, "resample_ref", true);
}

TEST_P(resample_onnx_random_test, random) {
    auto param = GetParam();
    execute_compare(param, true);
}

INSTANTIATE_TEST_SUITE_P(resample_onnx_smoke_not_aligned,
                         resample_onnx_random_test,
                         testing::ValuesIn(
                            std::vector<resample_opt_random_test_params>{
                                { data_types::f16, {1, 24, 13, 13},  {1, 24, 26, 26},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_yx_fsv32, format::b_fs_yx_fsv32, {}, {}},
                                { data_types::bf16, {1, 24, 13, 13},  {1, 24, 26, 26},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_yx_fsv32, format::b_fs_yx_fsv32, {}, {}},
                                { data_types::f16, {1, 24, 13, 13},  {1, 24, 26, 26},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_yx_bsv32_fsv16, format::bs_fs_yx_bsv32_fsv16, {}, {}},
                                { data_types::bf16, {1, 24, 13, 13},  {1, 24, 26, 26},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_yx_bsv32_fsv16, format::bs_fs_yx_bsv32_fsv16, {}, {}},
                                { data_types::f16, {1, 24, 13, 13},  {1, 24, 26, 26},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_yx_bsv32_fsv32, format::bs_fs_yx_bsv32_fsv32, {}, {}},
                                { data_types::bf16, {1, 24, 13, 13},  {1, 24, 26, 26},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_yx_bsv32_fsv32, format::bs_fs_yx_bsv32_fsv32, {}, {}},
                                { data_types::f16, {1, 24, 13, 13},  {1, 24, 26, 26},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_yx_bsv16_fsv16, format::bs_fs_yx_bsv16_fsv16, {}, {}},
                                { data_types::bf16, {1, 24, 13, 13},  {1, 24, 26, 26},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_yx_bsv16_fsv16, format::bs_fs_yx_bsv16_fsv16, {}, {}},
                                { data_types::f16, {1, 24, 13, 13},  {1, 24, 26, 26},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_yx_fsv16, format::b_fs_yx_fsv32, {}, {}},
                                { data_types::bf16, {1, 24, 13, 13},  {1, 24, 26, 26},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_yx_fsv16, format::b_fs_yx_fsv32, {}, {}},

                                { data_types::f16, {1,  9, 13, 13, 5}, { 1, 9, 26, 26, 5}, 1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_zyx_fsv16, format::b_fs_zyx_fsv16, {}, {}},
                                { data_types::bf16, {1,  9, 13, 13, 5}, { 1, 9, 26, 26, 5}, 1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_zyx_fsv16, format::b_fs_zyx_fsv16, {}, {}},
                                { data_types::f32, {1,  9, 13, 13, 5}, { 1, 9, 26, 26, 5}, 1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_zyx_fsv16, format::b_fs_zyx_fsv16, {}, {}},
                                { data_types::f16, {16, 9,  7,  7, 5}, {16, 9, 14, 14, 5}, 1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_zyx_bsv16_fsv16, format::bs_fs_zyx_bsv16_fsv16, {}, {}},
                                { data_types::bf16, {16, 9,  7,  7, 5}, {16, 9, 14, 14, 5}, 1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_zyx_bsv16_fsv16, format::bs_fs_zyx_bsv16_fsv16, {}, {}},
                                { data_types::f32, {16, 9,  7,  7, 5}, {16, 9, 14, 14, 5}, 1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_zyx_bsv16_fsv16, format::bs_fs_zyx_bsv16_fsv16, {}, {}},
                                { data_types::f16, {32, 9,  7,  7, 5}, {32, 9, 14, 14, 5}, 1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_zyx_bsv32_fsv16, format::bs_fs_zyx_bsv32_fsv16, {}, {}},
                                { data_types::bf16, {32, 9,  7,  7, 5}, {32, 9, 14, 14, 5}, 1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_zyx_bsv32_fsv16, format::bs_fs_zyx_bsv32_fsv16, {}, {}},
                                { data_types::f32, {32, 9,  7,  7, 5}, {32, 9, 14, 14, 5}, 1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_zyx_bsv32_fsv16, format::bs_fs_zyx_bsv32_fsv16, {}, {}},

                                { data_types::i8, {1,  9, 13, 13, 5}, {1,  9, 26, 26, 5}, 1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_zyx_fsv32, format::b_fs_zyx_fsv32, {}, {}},
                                { data_types::u8, {1,  9, 13, 13, 5}, {1,  9, 26, 26, 5}, 1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_zyx_fsv32, format::b_fs_zyx_fsv32, {}, {}},
                                { data_types::i8, {16, 9,  7,  7, 5}, {16, 9, 14, 14, 5}, 1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_zyx_bsv16_fsv32, format::bs_fs_zyx_bsv16_fsv32, {}, {}},
                                { data_types::u8, {16, 9,  7,  7, 5}, {16, 9, 14, 14, 5}, 1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_zyx_bsv16_fsv32, format::bs_fs_zyx_bsv16_fsv32, {}, {}},
                                { data_types::i8, {32, 9,  7,  7, 5}, {32, 9, 14, 14, 5}, 1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_zyx_bsv32_fsv32, format::bs_fs_zyx_bsv32_fsv32, {}, {}},
                                { data_types::u8, {32, 9,  7,  7, 5}, {32, 9, 14, 14, 5}, 1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_zyx_bsv32_fsv32, format::bs_fs_zyx_bsv32_fsv32, {}, {}},
                            }
                        ));

static const std::vector<resample_opt_random_test_params> resample_opt_smoke_nearest_params{
                                { data_types::i8,  {1, 128, 13, 13},  {1, 128, 26, 26},  1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16, {}, {}},
                                { data_types::i8,  {1, 128, 13, 13},  {1, 128, 26, 26},  1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::b_fs_yx_fsv32, format::b_fs_yx_fsv32, {}, {}},
                                { data_types::i8,  {1, 128, 13, 13},  {1, 128, 26, 26},  1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::bs_fs_yx_bsv32_fsv16, format::bs_fs_yx_bsv32_fsv16, {}, {}},
                                { data_types::i8,  {1, 128, 13, 13},  {1, 128, 26, 26},  1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::bs_fs_yx_bsv32_fsv32, format::bs_fs_yx_bsv32_fsv32, {}, {}},
                                { data_types::i8,  {1, 128, 13, 13},  {1, 128, 26, 26},  1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::bs_fs_yx_bsv16_fsv16, format::bs_fs_yx_bsv16_fsv16, {}, {}},

                                { data_types::u8,  {1, 128, 13, 13},  {1, 128, 26, 26},  1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16, {}, {}},
                                { data_types::u8,  {1, 128, 13, 13},  {1, 128, 26, 26},  1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::b_fs_yx_fsv32, format::b_fs_yx_fsv32, {}, {}},
                                { data_types::u8,  {1, 128, 13, 13},  {1, 128, 26, 26},  1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::bs_fs_yx_bsv32_fsv16, format::bs_fs_yx_bsv32_fsv16, {}, {}},
                                { data_types::u8,  {1, 128, 13, 13},  {1, 128, 26, 26},  1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::bs_fs_yx_bsv32_fsv32, format::bs_fs_yx_bsv32_fsv32, {}, {}},

                                { data_types::f16, {1, 128, 13, 13},  {1, 128, 26, 26},  1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16, {}, {}},
                                { data_types::f16, {1, 128, 13, 13},  {1, 128, 26, 26},  1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::b_fs_yx_fsv32, format::b_fs_yx_fsv32, {}, {}},
                                { data_types::f16, {1, 128, 13, 13},  {1, 128, 26, 26},  1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::bs_fs_yx_bsv32_fsv16, format::bs_fs_yx_bsv32_fsv16, {}, {}},
                                { data_types::f16, {1, 128, 13, 13},  {1, 128, 26, 26},  1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::bs_fs_yx_bsv32_fsv32, format::bs_fs_yx_bsv32_fsv32, {}, {}},
                                { data_types::f16, {1, 128, 13, 13},  {1, 128, 26, 26},  1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::bs_fs_yx_bsv16_fsv16, format::bs_fs_yx_bsv16_fsv16, {}, {}},

                                { data_types::bf16, {1, 128, 13, 13},  {1, 128, 26, 26},  1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16, {}, {}},
                                { data_types::bf16, {1, 128, 13, 13},  {1, 128, 26, 26},  1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::b_fs_yx_fsv32, format::b_fs_yx_fsv32, {}, {}},
                                { data_types::bf16, {1, 128, 13, 13},  {1, 128, 26, 26},  1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::bs_fs_yx_bsv32_fsv16, format::bs_fs_yx_bsv32_fsv16, {}, {}},
                                { data_types::bf16, {1, 128, 13, 13},  {1, 128, 26, 26},  1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::bs_fs_yx_bsv32_fsv32, format::bs_fs_yx_bsv32_fsv32, {}, {}},
                                { data_types::bf16, {1, 128, 13, 13},  {1, 128, 26, 26},  1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::bs_fs_yx_bsv16_fsv16, format::bs_fs_yx_bsv16_fsv16, {}, {}},
                            };
INSTANTIATE_TEST_SUITE_P(resample_opt_smoke_nearest,
                         resample_opt_random_test,
                         testing::ValuesIn(resample_opt_smoke_nearest_params));

static const std::vector<resample_opt_random_test_params> resample_opt_smoke_nearest_modes_params{
                                // upsampling, 13 -> 26
                                { data_types::i8,  {1, 128, 13, 13}, {1, 128, 26, 26}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16, {}, {},
                                  resample::InterpolateOp::CoordinateTransformMode::HALF_PIXEL, resample::InterpolateOp::NearestMode::ROUND_PREFER_FLOOR },
                                { data_types::i8,  {1, 128, 13, 13}, {1, 128, 26, 26}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16, {}, {},
                                  resample::InterpolateOp::CoordinateTransformMode::HALF_PIXEL, resample::InterpolateOp::NearestMode::ROUND_PREFER_CEIL },
                                { data_types::i8,  {1, 128, 13, 13}, {1, 128, 26, 26}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16, {}, {},
                                  resample::InterpolateOp::CoordinateTransformMode::HALF_PIXEL, resample::InterpolateOp::NearestMode::CEIL },
                                { data_types::i8,  {1, 128, 13, 13}, {1, 128, 26, 26}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16, {}, {},
                                  resample::InterpolateOp::CoordinateTransformMode::HALF_PIXEL, resample::InterpolateOp::NearestMode::FLOOR },
                                { data_types::i8,  {1, 128, 13, 13}, {1, 128, 26, 26}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16, {}, {},
                                  resample::InterpolateOp::CoordinateTransformMode::HALF_PIXEL, resample::InterpolateOp::NearestMode::SIMPLE },
                                { data_types::i8,  {1, 128, 13, 13}, {1, 128, 26, 26}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16, {}, {},
                                  resample::InterpolateOp::CoordinateTransformMode::PYTORCH_HALF_PIXEL, resample::InterpolateOp::NearestMode::ROUND_PREFER_FLOOR },
                                { data_types::i8,  {1, 128, 13, 13}, {1, 128, 26, 26}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16, {}, {},
                                  resample::InterpolateOp::CoordinateTransformMode::TF_HALF_PIXEL_FOR_NN, resample::InterpolateOp::NearestMode::ROUND_PREFER_FLOOR },
                                { data_types::i8,  {1, 128, 13, 13}, {1, 128, 26, 26}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16, {}, {},
                                  resample::InterpolateOp::CoordinateTransformMode::ALIGN_CORNERS, resample::InterpolateOp::NearestMode::ROUND_PREFER_FLOOR },

                                { data_types::f16, {1, 128, 13, 13}, {1, 128, 26, 26}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::bs_fs_yx_bsv32_fsv16, format::bs_fs_yx_bsv32_fsv16, {}, {},
                                  resample::InterpolateOp::CoordinateTransformMode::HALF_PIXEL, resample::InterpolateOp::NearestMode::ROUND_PREFER_FLOOR },
                                { data_types::f16, {1, 128, 13, 13}, {1, 128, 26, 26}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::bs_fs_yx_bsv32_fsv16, format::bs_fs_yx_bsv32_fsv16, {}, {},
                                  resample::InterpolateOp::CoordinateTransformMode::TF_HALF_PIXEL_FOR_NN, resample::InterpolateOp::NearestMode::ROUND_PREFER_FLOOR },
                                { data_types::f16, {1, 128, 13, 13}, {1, 128, 26, 26}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::bs_fs_yx_bsv32_fsv16, format::bs_fs_yx_bsv32_fsv16, {}, {},
                                  resample::InterpolateOp::CoordinateTransformMode::ALIGN_CORNERS, resample::InterpolateOp::NearestMode::ROUND_PREFER_FLOOR },

                                { data_types::u8,  {1, 128, 13, 13}, {1, 128, 26, 26}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::b_fs_yx_fsv32, format::b_fs_yx_fsv32, {}, {},
                                  resample::InterpolateOp::CoordinateTransformMode::ALIGN_CORNERS, resample::InterpolateOp::NearestMode::ROUND_PREFER_FLOOR },

                                // Small, non-power-of-two-friendly shapes (e.g. ALIGN_CORNERS 2->3) that stress exact
                                // "x.5" tie-breaking coordinates most, since resample_opt computes
                                // num * (in/out) [legacy-scale multiply] while the generic (non "is_fast_nearest_case")
                                // path in resample_ref computes ref_divide(num, out/in) [true-scale division] for the
                                // same mathematical coordinate: these are different floating-point operations that
                                // could in principle round differently right at a ROUND_PREFER_FLOOR/CEIL tie point.
                                { data_types::i8,  {1, 16, 2, 2}, {1, 16, 3, 3}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16, {}, {},
                                  resample::InterpolateOp::CoordinateTransformMode::ALIGN_CORNERS, resample::InterpolateOp::NearestMode::ROUND_PREFER_FLOOR },
                                { data_types::i8,  {1, 16, 2, 2}, {1, 16, 3, 3}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16, {}, {},
                                  resample::InterpolateOp::CoordinateTransformMode::ALIGN_CORNERS, resample::InterpolateOp::NearestMode::ROUND_PREFER_CEIL },
                                { data_types::i8,  {1, 16, 3, 3}, {1, 16, 2, 2}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16, {}, {},
                                  resample::InterpolateOp::CoordinateTransformMode::ALIGN_CORNERS, resample::InterpolateOp::NearestMode::ROUND_PREFER_FLOOR },
                                { data_types::i8,  {1, 16, 3, 3}, {1, 16, 2, 2}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16, {}, {},
                                  resample::InterpolateOp::CoordinateTransformMode::ALIGN_CORNERS, resample::InterpolateOp::NearestMode::ROUND_PREFER_CEIL },
                                { data_types::i8,  {1, 16, 2, 2}, {1, 16, 5, 5}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16, {}, {},
                                  resample::InterpolateOp::CoordinateTransformMode::ALIGN_CORNERS, resample::InterpolateOp::NearestMode::ROUND_PREFER_CEIL },
                                { data_types::i8,  {1, 16, 5, 5}, {1, 16, 2, 2}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16, {}, {},
                                  resample::InterpolateOp::CoordinateTransformMode::ALIGN_CORNERS, resample::InterpolateOp::NearestMode::ROUND_PREFER_CEIL },
                                { data_types::i8,  {1, 16, 4, 4}, {1, 16, 3, 3}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16, {}, {},
                                  resample::InterpolateOp::CoordinateTransformMode::ALIGN_CORNERS, resample::InterpolateOp::NearestMode::ROUND_PREFER_FLOOR },
                                { data_types::i8,  {1, 16, 2, 2}, {1, 16, 3, 3}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16, {}, {},
                                  resample::InterpolateOp::CoordinateTransformMode::HALF_PIXEL, resample::InterpolateOp::NearestMode::ROUND_PREFER_CEIL },
                                { data_types::i8,  {1, 16, 3, 3}, {1, 16, 2, 2}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16, {}, {},
                                  resample::InterpolateOp::CoordinateTransformMode::HALF_PIXEL, resample::InterpolateOp::NearestMode::ROUND_PREFER_CEIL },

                                // downsampling, 26 -> 13 (boundary math differs most from ASYMMETRIC/FLOOR here)
                                { data_types::i8,  {1, 128, 26, 26}, {1, 128, 13, 13}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16, {}, {},
                                  resample::InterpolateOp::CoordinateTransformMode::HALF_PIXEL, resample::InterpolateOp::NearestMode::ROUND_PREFER_FLOOR },
                                { data_types::i8,  {1, 128, 26, 26}, {1, 128, 13, 13}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16, {}, {},
                                  resample::InterpolateOp::CoordinateTransformMode::ALIGN_CORNERS, resample::InterpolateOp::NearestMode::ROUND_PREFER_FLOOR },
                                { data_types::f16, {1, 128, 26, 26}, {1, 128, 13, 13}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::bs_fs_yx_bsv16_fsv16, format::bs_fs_yx_bsv16_fsv16, {}, {},
                                  resample::InterpolateOp::CoordinateTransformMode::ALIGN_CORNERS, resample::InterpolateOp::NearestMode::ROUND_PREFER_FLOOR },
                            };
INSTANTIATE_TEST_SUITE_P(resample_opt_smoke_nearest_modes,
                         resample_opt_random_test,
                         testing::ValuesIn(resample_opt_smoke_nearest_modes_params));

static const std::vector<resample_opt_random_test_params> resample_opt_smoke_5d_nearest_modes_params{
                                { data_types::i8, {1, 16, 13, 13, 13}, {1, 16, 26, 26, 26}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::b_fs_zyx_fsv16, format::b_fs_zyx_fsv16, {}, {},
                                  resample::InterpolateOp::CoordinateTransformMode::ALIGN_CORNERS, resample::InterpolateOp::NearestMode::ROUND_PREFER_FLOOR },
                                { data_types::f16, {1, 16, 13, 13, 13}, {1, 16, 26, 26, 26}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::b_fs_zyx_fsv32, format::b_fs_zyx_fsv32, {}, {},
                                  resample::InterpolateOp::CoordinateTransformMode::HALF_PIXEL, resample::InterpolateOp::NearestMode::ROUND_PREFER_FLOOR },
                            };
INSTANTIATE_TEST_SUITE_P(resample_opt_smoke_5d_nearest_modes,
                         resample_opt_random_test,
                         testing::ValuesIn(resample_opt_smoke_5d_nearest_modes_params));

static const std::vector<resample_opt_random_test_params> resample_opt_smoke_linear_onnx_4d_padding_params{
                                { data_types::f16, {1, 128, 13, 13},  {1, 128, 26, 26},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_yx_fsv32, format::b_fs_yx_fsv32, {0, 0, 1, 1}, {0, 0, 1, 1}},
                                { data_types::bf16, {1, 128, 13, 13},  {1, 128, 26, 26},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_yx_fsv32, format::b_fs_yx_fsv32, {0, 0, 1, 1}, {0, 0, 1, 1}},
                                { data_types::f16, {1, 128, 13, 13},  {1, 128, 26, 26},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_yx_bsv32_fsv16, format::bs_fs_yx_bsv32_fsv16, {0, 0, 0, 0}, {0, 0, 1, 1}},
                                { data_types::bf16, {1, 128, 13, 13},  {1, 128, 26, 26},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_yx_bsv32_fsv16, format::bs_fs_yx_bsv32_fsv16, {0, 0, 0, 0}, {0, 0, 1, 1}},
                                { data_types::f16, {1, 128, 13, 13},  {1, 128, 26, 26},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_yx_bsv32_fsv32, format::bs_fs_yx_bsv32_fsv32, {0, 0, 1, 1}, {0, 0, 0, 0}},
                                { data_types::bf16, {1, 128, 13, 13},  {1, 128, 26, 26},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_yx_bsv32_fsv32, format::bs_fs_yx_bsv32_fsv32, {0, 0, 1, 1}, {0, 0, 0, 0}},
                            };
INSTANTIATE_TEST_SUITE_P(resample_opt_smoke_linear_onnx_4d_padding,
                         resample_opt_random_test,
                         testing::ValuesIn(resample_opt_smoke_linear_onnx_4d_padding_params));

static const std::vector<resample_opt_random_test_params> resample_opt_smoke_linear_onnx_4d_simple_params{
                                { data_types::f16, {1, 128, 13, 13},  {1, 128, 26, 26},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_yx_fsv32, format::b_fs_yx_fsv32, {}, {}},
                                { data_types::bf16, {1, 128, 13, 13},  {1, 128, 26, 26},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_yx_fsv32, format::b_fs_yx_fsv32, {}, {}},
                                { data_types::f16, {1, 128, 13, 13},  {1, 128, 26, 26},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_yx_bsv32_fsv16, format::bs_fs_yx_bsv32_fsv16, {}, {}},
                                { data_types::bf16, {1, 128, 13, 13},  {1, 128, 26, 26},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_yx_bsv32_fsv16, format::bs_fs_yx_bsv32_fsv16, {}, {}},
                                { data_types::f16, {1, 128, 13, 13},  {1, 128, 26, 26},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_yx_bsv32_fsv32, format::bs_fs_yx_bsv32_fsv32, {}, {}},
                                { data_types::bf16, {1, 128, 13, 13},  {1, 128, 26, 26},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_yx_bsv32_fsv32, format::bs_fs_yx_bsv32_fsv32, {}, {}},
                                { data_types::f16, {1, 128, 13, 13},  {1, 128, 26, 26},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_yx_bsv16_fsv16, format::bs_fs_yx_bsv16_fsv16, {}, {}},
                                { data_types::bf16, {1, 128, 13, 13},  {1, 128, 26, 26},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_yx_bsv16_fsv16, format::bs_fs_yx_bsv16_fsv16, {}, {}},
                                { data_types::f16, {1, 128, 13, 13},  {1, 128, 26, 26},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_yx_fsv16, format::b_fs_yx_fsv32, {}, {}},
                                { data_types::bf16, {1, 128, 13, 13},  {1, 128, 26, 26},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_yx_fsv16, format::b_fs_yx_fsv32, {}, {}},
                                { data_types::f16, {2, 32, 14, 14},  {2, 32, 28, 28},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::fs_b_yx_fsv32, format::fs_b_yx_fsv32, {}, {}},
                                { data_types::bf16, {2, 32, 14, 14},  {2, 32, 28, 28},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::fs_b_yx_fsv32, format::fs_b_yx_fsv32, {}, {}},
                            };
INSTANTIATE_TEST_SUITE_P(resample_opt_smoke_linear_onnx_4d_simple,
                         resample_opt_random_test,
                         testing::ValuesIn(resample_opt_smoke_linear_onnx_4d_simple_params));

// resample_opt (blocked layouts, picked for static shapes) must compute ALIGN_CORNERS source coordinates bit-exactly
// like resample_ref (planar layouts, picked for dynamic shapes). For non-trivial ratios a plain fp32 division differs
// from ref_divide() by an ULP, which at coordinates in the hundreds shifts the interpolation weights by ~1e-5..1e-4
// (static vs dynamic shape mismatch). Shapes follow the DPT head of Depth-Anything-V2 (x, y order).
static const std::vector<resample_opt_random_test_params> resample_opt_smoke_linear_onnx_4d_align_corners_params{
                                { data_types::f32, {1, 16, 19, 19},  {1, 16, 37, 37},   1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16, {}, {},
                                  resample::InterpolateOp::CoordinateTransformMode::ALIGN_CORNERS },
                                { data_types::f32, {1, 16, 37, 37},  {1, 16, 74, 74},   1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16, {}, {},
                                  resample::InterpolateOp::CoordinateTransformMode::ALIGN_CORNERS },
                                { data_types::f32, {1, 16, 74, 74},  {1, 16, 148, 148}, 1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16, {}, {},
                                  resample::InterpolateOp::CoordinateTransformMode::ALIGN_CORNERS },
                                { data_types::f32, {1, 16, 148, 8},  {1, 16, 296, 15},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16, {}, {},
                                  resample::InterpolateOp::CoordinateTransformMode::ALIGN_CORNERS },
                                { data_types::f32, {1, 16, 296, 8},  {1, 16, 518, 15},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16, {}, {},
                                  resample::InterpolateOp::CoordinateTransformMode::ALIGN_CORNERS },
                                { data_types::f32, {1, 32, 296, 8},  {1, 32, 518, 15},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_yx_fsv32, format::b_fs_yx_fsv32, {}, {},
                                  resample::InterpolateOp::CoordinateTransformMode::ALIGN_CORNERS },
                                { data_types::f32, {16, 16, 296, 4}, {16, 16, 518, 7},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_yx_bsv16_fsv16, format::bs_fs_yx_bsv16_fsv16, {}, {},
                                  resample::InterpolateOp::CoordinateTransformMode::ALIGN_CORNERS },
                                // x block of 16 (one coordinate per lane) and of 17 (more than a sub-group, computed per column)
                                { data_types::f32, {1, 16, 50, 9},   {1, 16, 96, 17},   1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16, {}, {},
                                  resample::InterpolateOp::CoordinateTransformMode::ALIGN_CORNERS },
                                { data_types::f32, {1, 16, 26, 5},   {1, 16, 51, 9},    1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16, {}, {},
                                  resample::InterpolateOp::CoordinateTransformMode::ALIGN_CORNERS },
                            };
INSTANTIATE_TEST_SUITE_P(resample_opt_smoke_linear_onnx_4d_align_corners,
                         resample_opt_random_test,
                         testing::ValuesIn(resample_opt_smoke_linear_onnx_4d_align_corners_params));

// Covers the x block sizes of resample_opt (1, 2, 16 and 17 columns per work-item) with the other coordinate modes.
static const std::vector<resample_opt_random_test_params> resample_opt_smoke_linear_onnx_4d_coord_modes_params{
                                { data_types::f16, {1, 16, 26, 5},   {1, 16, 51, 9},    1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16, {}, {},
                                  resample::InterpolateOp::CoordinateTransformMode::HALF_PIXEL },
                                { data_types::f16, {1, 16, 50, 9},   {1, 16, 96, 17},   1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16, {}, {},
                                  resample::InterpolateOp::CoordinateTransformMode::PYTORCH_HALF_PIXEL },
                                { data_types::f16, {1, 16, 19, 19},  {1, 16, 37, 37},   1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16, {}, {},
                                  resample::InterpolateOp::CoordinateTransformMode::TF_HALF_PIXEL_FOR_NN },
                                { data_types::f16, {1, 32, 296, 8},  {1, 32, 518, 15},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_yx_fsv32, format::b_fs_yx_fsv32, {}, {},
                                  resample::InterpolateOp::CoordinateTransformMode::ASYMMETRIC },
                                { data_types::f16, {1, 16, 296, 8},  {1, 16, 518, 15},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16, {}, {},
                                  resample::InterpolateOp::CoordinateTransformMode::ALIGN_CORNERS },
                            };
INSTANTIATE_TEST_SUITE_P(resample_opt_smoke_linear_onnx_4d_coord_modes,
                         resample_opt_random_test,
                         testing::ValuesIn(resample_opt_smoke_linear_onnx_4d_coord_modes_params));

static const std::vector<resample_opt_random_test_params> resample_opt_smoke_5d_nearest_params{
                                { data_types::i8, {1, 16, 13, 13, 13}, {1, 16, 26, 26, 26}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::b_fs_zyx_fsv16, format::b_fs_zyx_fsv16, {}, {}},
                                { data_types::i8, {1, 16, 13, 13, 13}, {1, 16, 26, 26, 26}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::b_fs_zyx_fsv32, format::b_fs_zyx_fsv32, {}, {}},
                                { data_types::i8, {1, 16, 13, 13, 13}, {1, 16, 26, 26, 26}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::bs_fs_zyx_bsv16_fsv32, format::bs_fs_zyx_bsv16_fsv32, {}, {}},
                                { data_types::i8, {1, 16, 13, 13, 13}, {1, 16, 26, 26, 26}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::bs_fs_zyx_bsv32_fsv32, format::bs_fs_zyx_bsv32_fsv32, {}, {}},

                                { data_types::u8, {1, 16, 13, 13, 13}, {1, 16, 26, 26, 26}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::b_fs_zyx_fsv16, format::b_fs_zyx_fsv16, {}, {}},
                                { data_types::u8, {1, 16, 13, 13, 13}, {1, 16, 26, 26, 26}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::b_fs_zyx_fsv32, format::b_fs_zyx_fsv32, {}, {}},
                                { data_types::u8, {1, 16, 13, 13, 13}, {1, 16, 26, 26, 26}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::bs_fs_zyx_bsv16_fsv32, format::bs_fs_zyx_bsv16_fsv32, {}, {}},
                                { data_types::u8, {1, 16, 13, 13, 13}, {1, 16, 26, 26, 26}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::bs_fs_zyx_bsv32_fsv32, format::bs_fs_zyx_bsv32_fsv32, {}, {}},

                                { data_types::f16, {1, 16, 13, 13, 13}, {1, 16, 26, 26, 26}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::b_fs_zyx_fsv16, format::b_fs_zyx_fsv16, {}, {}},
                                { data_types::f16, {1, 16, 13, 13, 13}, {1, 16, 26, 26, 26}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::b_fs_zyx_fsv32, format::b_fs_zyx_fsv32, {}, {}},
                                { data_types::f16, {1, 16, 13, 13, 13}, {1, 16, 26, 26, 26}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::bs_fs_zyx_bsv16_fsv32, format::bs_fs_zyx_bsv16_fsv32, {}, {}},
                                { data_types::f16, {1, 16, 13, 13, 13}, {1, 16, 26, 26, 26}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::bs_fs_zyx_bsv32_fsv32, format::bs_fs_zyx_bsv32_fsv32, {}, {}},

                                { data_types::bf16, {1, 16, 13, 13, 13}, {1, 16, 26, 26, 26}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::b_fs_zyx_fsv16, format::b_fs_zyx_fsv16, {}, {}},
                                { data_types::bf16, {1, 16, 13, 13, 13}, {1, 16, 26, 26, 26}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::b_fs_zyx_fsv32, format::b_fs_zyx_fsv32, {}, {}},
                                { data_types::bf16, {1, 16, 13, 13, 13}, {1, 16, 26, 26, 26}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::bs_fs_zyx_bsv16_fsv32, format::bs_fs_zyx_bsv16_fsv32, {}, {}},
                                { data_types::bf16, {1, 16, 13, 13, 13}, {1, 16, 26, 26, 26}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::bs_fs_zyx_bsv32_fsv32, format::bs_fs_zyx_bsv32_fsv32, {}, {}},
                            };
INSTANTIATE_TEST_SUITE_P(resample_opt_smoke_5d_nearest,
                         resample_opt_random_test,
                         testing::ValuesIn(resample_opt_smoke_5d_nearest_params));

static const std::vector<resample_opt_random_test_params> resample_opt_smoke_5d_onnx_params{
                                 { data_types::f16, {1, 16, 13, 13, 5}, {1, 16, 26, 26, 5}, 1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_zyx_fsv16, format::b_fs_zyx_fsv16, {}, {}},
                                 { data_types::bf16, {1, 16, 13, 13, 5}, {1, 16, 26, 26, 5}, 1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_zyx_fsv16, format::b_fs_zyx_fsv16, {}, {}},
                                 { data_types::f32, {1, 16, 13, 13, 5}, {1, 16, 26, 26, 5}, 1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_zyx_fsv16, format::b_fs_zyx_fsv16, {}, {}},
                                 { data_types::f16, {16, 16, 7, 7, 5}, {16, 16, 14, 14, 5}, 1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_zyx_bsv16_fsv16, format::bs_fs_zyx_bsv16_fsv16, {}, {}},
                                 { data_types::bf16, {16, 16, 7, 7, 5}, {16, 16, 14, 14, 5}, 1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_zyx_bsv16_fsv16, format::bs_fs_zyx_bsv16_fsv16, {}, {}},
                                 { data_types::f32, {16, 16, 7, 7, 5}, {16, 16, 14, 14, 5}, 1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_zyx_bsv16_fsv16, format::bs_fs_zyx_bsv16_fsv16, {}, {}},
                                 { data_types::f16, {32, 16, 7, 7, 5}, {32, 16, 14, 14, 5}, 1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_zyx_bsv32_fsv16, format::bs_fs_zyx_bsv32_fsv16, {}, {}},
                                 { data_types::bf16, {32, 16, 7, 7, 5}, {32, 16, 14, 14, 5}, 1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_zyx_bsv32_fsv16, format::bs_fs_zyx_bsv32_fsv16, {}, {}},
                                 { data_types::f32, {32, 16, 7, 7, 5}, {32, 16, 14, 14, 5}, 1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_zyx_bsv32_fsv16, format::bs_fs_zyx_bsv32_fsv16, {}, {}},

                                 { data_types::i8, {1, 16, 13, 13, 5}, {1, 16, 26, 26, 5}, 1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_zyx_fsv32, format::b_fs_zyx_fsv32, {}, {}},
                                 { data_types::u8, {1, 16, 13, 13, 5}, {1, 16, 26, 26, 5}, 1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_zyx_fsv32, format::b_fs_zyx_fsv32, {}, {}},
                                 { data_types::i8, {16, 16, 7, 7, 5}, {16, 16, 14, 14, 5}, 1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_zyx_bsv16_fsv32, format::bs_fs_zyx_bsv16_fsv32, {}, {}},
                                 { data_types::u8, {16, 16, 7, 7, 5}, {16, 16, 14, 14, 5}, 1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_zyx_bsv16_fsv32, format::bs_fs_zyx_bsv16_fsv32, {}, {}},
                                 { data_types::i8, {32, 16, 7, 7, 5}, {32, 16, 14, 14, 5}, 1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_zyx_bsv32_fsv32, format::bs_fs_zyx_bsv32_fsv32, {}, {}},
                                 { data_types::u8, {32, 16, 7, 7, 5}, {32, 16, 14, 14, 5}, 1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_zyx_bsv32_fsv32, format::bs_fs_zyx_bsv32_fsv32, {}, {}},
                            };
INSTANTIATE_TEST_SUITE_P(resample_opt_smoke_5d_onnx,
                         resample_opt_random_test,
                         testing::ValuesIn(resample_opt_smoke_5d_onnx_params));

// those tests should be disabled or deleted
INSTANTIATE_TEST_SUITE_P(resample_opt_perf_linear_5_onnx,
                         resample_opt_random_test_ext,
                         testing::ValuesIn(
                            std::vector<resample_opt_random_test_params>{
                                { data_types::f16, {1, 32, 64, 64, 5}, {1, 32, 128, 128, 5}, 1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_zyx_fsv16, format::b_fs_zyx_fsv16, {}, {}},
                                { data_types::f32, {1, 32, 64, 64, 5}, {1, 32, 128, 128, 5}, 1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_zyx_fsv16, format::b_fs_zyx_fsv16, {}, {}},
                                { data_types::f16, {16, 32, 64, 64, 5}, {16, 32, 128, 128, 5}, 1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_zyx_bsv16_fsv16, format::bs_fs_zyx_bsv16_fsv16, {}, {}},
                                { data_types::f32, {16, 32, 64, 64, 5}, {16, 32, 128, 128, 5}, 1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_zyx_bsv16_fsv16, format::bs_fs_zyx_bsv16_fsv16, {}, {}},
                                { data_types::f16, {32, 32, 64, 64, 5}, {32, 32, 128, 128, 5}, 1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_zyx_bsv32_fsv16, format::bs_fs_zyx_bsv32_fsv16, {}, {}},
                                { data_types::f32, {32, 32, 64, 64, 5}, {32, 32, 128, 128, 5}, 1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_zyx_bsv32_fsv16, format::bs_fs_zyx_bsv32_fsv16, {}, {}},

                                { data_types::i8, {1, 32, 64, 64, 5}, {1, 32, 128, 128, 5},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_zyx_fsv32, format::b_fs_zyx_fsv32, {}, {}},
                                { data_types::u8, {1, 32, 64, 64, 5}, {1, 32, 128, 128, 5},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_zyx_fsv32, format::b_fs_zyx_fsv32, {}, {}},
                                { data_types::i8, {16, 32, 64, 64, 5}, {16, 32, 128, 128, 5},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_zyx_bsv16_fsv32, format::bs_fs_zyx_bsv16_fsv32, {}, {}},
                                { data_types::u8, {16, 32, 64, 64, 5}, {16, 32, 128, 128, 5},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_zyx_bsv16_fsv32, format::bs_fs_zyx_bsv16_fsv32, {}, {}},
                                { data_types::i8, {32, 32, 64, 64, 5}, {32, 32, 128, 128, 5},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_zyx_bsv32_fsv32, format::bs_fs_zyx_bsv32_fsv32, {}, {}},
                                { data_types::u8, {32, 32, 64, 64, 5}, {32, 32, 128, 128, 5},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_zyx_bsv32_fsv32, format::bs_fs_zyx_bsv32_fsv32, {}, {}},

                                { data_types::f16, {32, 32, 256, 256, 1}, {32, 32, 512, 512, 1}, 1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_zyx_bsv32_fsv16, format::bs_fs_zyx_bsv32_fsv16, {}, {}},
                                { data_types::f16, {1, 32, 64, 64, 32}, {1, 32, 128, 128, 32}, 1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_zyx_fsv16, format::b_fs_zyx_fsv16, {}, {}},
                            }
                        ));

INSTANTIATE_TEST_SUITE_P(resample_opt_perf_linear_5_nearest,
                         resample_opt_random_test_ext,
                         testing::ValuesIn(
                            std::vector<resample_opt_random_test_params>{
                                { data_types::f16, {1, 128, 16, 16, 16}, {1, 128, 32, 32, 32}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::b_fs_zyx_fsv16, format::b_fs_zyx_fsv16, {}, {}},
                                { data_types::f16, {1, 128, 32, 32, 32}, {1, 128, 64, 64, 64}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::b_fs_zyx_fsv16, format::b_fs_zyx_fsv16, {}, {}},
                                { data_types::f16, {1, 128, 64, 64, 64}, {1, 128, 128, 128, 128}, 1, resample::InterpolateOp::InterpolateMode::NEAREST, 1, format::b_fs_zyx_fsv16, format::b_fs_zyx_fsv16, {}, {}},
                            }
                        ));
static const std::vector<resample_opt_random_test_params> resample_opt_smoke_linear_onnx_5d_3axes_padding_params{
                                { data_types::f16, {1, 16, 13, 13, 13},  {1, 16, 26, 26, 26},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_zyx_fsv16, format::b_fs_zyx_fsv16, {0, 0, 1, 1, 1}, {0, 0, 1, 1, 1}},
                                { data_types::bf16, {1, 16, 13, 13, 13},  {1, 16, 26, 26, 26},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_zyx_fsv16, format::b_fs_zyx_fsv16, {0, 0, 1, 1, 1}, {0, 0, 1, 1, 1}},
                                { data_types::f16, {1, 16, 13, 13, 13},  {1, 16, 26, 26, 26},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_yx_fsv32, format::b_fs_yx_fsv32, {0, 0, 0, 0, 0}, {0, 0, 1, 1, 1}},
                                { data_types::bf16, {1, 16, 13, 13, 13},  {1, 16, 26, 26, 26},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_yx_fsv32, format::b_fs_yx_fsv32, {0, 0, 0, 0, 0}, {0, 0, 1, 1, 1}},
                                { data_types::f16, {1, 16, 13, 13, 13},  {1, 16, 26, 26, 26},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_yx_bsv32_fsv16, format::bs_fs_yx_bsv32_fsv16, {0, 0, 1, 1, 1}, {0, 0, 0, 0, 0}},
                                { data_types::bf16, {1, 16, 13, 13, 13},  {1, 16, 26, 26, 26},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_yx_bsv32_fsv16, format::bs_fs_yx_bsv32_fsv16, {0, 0, 1, 1, 1}, {0, 0, 0, 0, 0}},
                            };
INSTANTIATE_TEST_SUITE_P(resample_opt_smoke_linear_onnx_5d_3axes_padding,
                         resample_opt_random_test,
                         testing::ValuesIn(resample_opt_smoke_linear_onnx_5d_3axes_padding_params));

static const std::vector<resample_opt_random_test_params> resample_opt_smoke_linear_onnx_5d_3axes_simple_params{
                                { data_types::f16, {1, 16, 13, 13, 13},  {1, 16, 26, 26, 26},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_zyx_fsv16, format::b_fs_zyx_fsv16, {}, {}},
                                { data_types::bf16, {1, 16, 13, 13, 13},  {1, 16, 26, 26, 26},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_zyx_fsv16, format::b_fs_zyx_fsv16, {}, {}},
                                { data_types::f16, {1, 16, 13, 13, 13},  {1, 16, 26, 26, 26},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_yx_fsv32, format::b_fs_yx_fsv32, {}, {}},
                                { data_types::bf16, {1, 16, 13, 13, 13},  {1, 16, 26, 26, 26},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_yx_fsv32, format::b_fs_yx_fsv32, {}, {}},
                                { data_types::f16, {1, 16, 13, 13, 13},  {1, 16, 26, 26, 26},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_yx_bsv32_fsv16, format::bs_fs_yx_bsv32_fsv16, {}, {}},
                                { data_types::bf16, {1, 16, 13, 13, 13},  {1, 16, 26, 26, 26},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_yx_bsv32_fsv16, format::bs_fs_yx_bsv32_fsv16, {}, {}},
                                { data_types::f16, {1, 16, 13, 13, 13},  {1, 16, 26, 26, 26},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_yx_bsv32_fsv32, format::bs_fs_yx_bsv32_fsv32, {}, {}},
                                { data_types::bf16, {1, 16, 13, 13, 13},  {1, 16, 26, 26, 26},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::bs_fs_yx_bsv32_fsv32, format::bs_fs_yx_bsv32_fsv32, {}, {}},
                                { data_types::f16, {1, 16, 13, 13, 13},  {1, 16, 26, 26, 26},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_yx_fsv16, format::b_fs_yx_fsv32, {}, {}},
                                { data_types::bf16, {1, 16, 13, 13, 13},  {1, 16, 26, 26, 26},  1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX, 1, format::b_fs_yx_fsv16, format::b_fs_yx_fsv32, {}, {}},
                            };
INSTANTIATE_TEST_SUITE_P(resample_opt_smoke_linear_onnx_5d_3axes_simple,
                         resample_opt_random_test,
                         testing::ValuesIn(resample_opt_smoke_linear_onnx_5d_3axes_simple_params));

#ifdef RUN_ALL_MODEL_CACHING_TESTS
// Export/import of a compiled network depends on the data type, the formats and the interpolation mode (they select the kernel),
// but not on the particular shape. The cached suites therefore keep one case per such combination.
template <typename Params>
std::vector<Params> pick_first_per_config(const std::vector<Params>& all) {
    std::set<std::tuple<int, int, int, int, bool>> seen;
    std::vector<Params> result;
    for (const auto& p : all) {
        auto key = std::make_tuple(static_cast<int>(p.input_type),
                                   static_cast<int>(p.operation_type),
                                   static_cast<int>(p.in_format),
                                   static_cast<int>(p.out_format),
                                   !p.pads_begin.empty() || !p.pads_end.empty());
        if (seen.insert(key).second)
            result.push_back(p);
    }
    return result;
}

template <>
std::vector<resample_random_test_params> pick_first_per_config(const std::vector<resample_random_test_params>& all) {
    std::set<std::tuple<int, int, int, int>> seen;
    std::vector<resample_random_test_params> result;
    for (const auto& p : all) {
        auto key = std::make_tuple(static_cast<int>(p.input_type),
                                   static_cast<int>(p.operation_type),
                                   static_cast<int>(p.in_format),
                                   static_cast<int>(p.out_format));
        if (seen.insert(key).second)
            result.push_back(p);
    }
    return result;
}

struct resample_random_test_cached : resample_random_test {};
struct caffe_resample_random_test_cached : caffe_resample_random_test {};
struct resample_opt_random_test_cached : resample_opt_random_test {};

TEST_P(resample_random_test_cached, random_cached) {
    execute(GetParam(), true);
}

TEST_P(caffe_resample_random_test_cached, random_cached) {
    auto param = GetParam();
    execute_compare(param, true, true);
}

TEST_P(resample_opt_random_test_cached, random_cached) {
    auto param = GetParam();
    execute_compare(param, true, true);
}

static std::vector<resample_opt_random_test_params> resample_opt_all_params() {
    std::vector<resample_opt_random_test_params> all;
    for (const auto* v : std::vector<const std::vector<resample_opt_random_test_params>*>{&resample_opt_smoke_nearest_params, &resample_opt_smoke_nearest_modes_params, &resample_opt_smoke_5d_nearest_modes_params, &resample_opt_smoke_linear_onnx_4d_padding_params, &resample_opt_smoke_linear_onnx_4d_simple_params, &resample_opt_smoke_linear_onnx_4d_align_corners_params, &resample_opt_smoke_linear_onnx_4d_coord_modes_params, &resample_opt_smoke_5d_nearest_params, &resample_opt_smoke_5d_onnx_params, &resample_opt_smoke_linear_onnx_5d_3axes_padding_params, &resample_opt_smoke_linear_onnx_5d_3axes_simple_params})
        all.insert(all.end(), v->begin(), v->end());
    return all;
}

static std::vector<caffe_resample_random_test_params> caffe_resample_all_params() {
    std::vector<caffe_resample_random_test_params> all(caffe_smoke_caffe_fsv16_params);
    all.insert(all.end(), caffe_smoke_caffe_fsv32_params.begin(), caffe_smoke_caffe_fsv32_params.end());
    return all;
}

INSTANTIATE_TEST_SUITE_P(smoke_resample_cached,
                         resample_random_test_cached,
                         testing::ValuesIn(pick_first_per_config(smoke_resample_params)));

INSTANTIATE_TEST_SUITE_P(caffe_smoke_cached,
                         caffe_resample_random_test_cached,
                         testing::ValuesIn(pick_first_per_config(caffe_resample_all_params())));

INSTANTIATE_TEST_SUITE_P(resample_opt_smoke_cached,
                         resample_opt_random_test_cached,
                         testing::ValuesIn(pick_first_per_config(resample_opt_all_params())));
#endif

TEST(resample_gpu, interpolate_in2x2x3x2_cubic_opt) {
    // Verify optimized cubic kernel produces same results as reference
    // Input  : 2x2x3x2  (b=2, f=2, y=3, x=2)
    // Output : 2x2x2x3

    auto& engine = get_test_engine();
    ov::intel_gpu::ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::force_implementations(
        ov::intel_gpu::ImplForcingMap{{"interpolate", {format::bfyx, "resample_bfyx_cubic_opt"}}}));

    int b = 2;
    int f = 2;
    int y = 3;
    int x = 2;
    tensor shape = tensor{batch(b), feature(f), spatial(x, y)};
    auto input = engine.allocate_memory({ data_types::f32, format::bfyx, shape });

    y = 2;
    x = 3;
    std::vector<int64_t> output_pattern {b, f, y, x};

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    int32_t antialias = 0;
    float cube_coeff = -0.75f;
    auto mode = resample::InterpolateOp::InterpolateMode::CUBIC;
    auto shapeCalcMode = resample::InterpolateOp::ShapeCalcMode::SIZES;
    topology.add(resample("interpolate", input_info("input"), output_pattern, std::vector<float>{}, {}, {0, 0, 0, 0}, {0, 0, 0, 0}, antialias, cube_coeff, mode, shapeCalcMode));

    set_values(input, {
        0.f, 1.f, 2.f,
        3.f, 4.f, 5.f,
        6.f, 7.f, 8.f,
        9.f, 10.f, 11.f,
        12.f, 13.f, 14.f,
        15.f, 16.f, 17.f,
        18.f, 19.f, 20.f,
        21.f, 22.f, 23.f,
    });

    cldnn::network net{ engine, topology, config };
    net.set_input_data("input", input);

    auto outputs = net.execute();
    auto output = outputs.at("interpolate").get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    std::vector<float> answers = {
         0.29600694f,  0.8828125f,  1.46961806f,
         3.53038194f,  4.1171875f,  4.70399306f,

         6.29600694f,  6.8828125f,  7.46961806f,
         9.53038194f, 10.1171875f, 10.70399306f,

        12.29600694f, 12.8828125f, 13.46961806f,
        15.53038194f, 16.1171875f, 16.70399306f,

        18.29600694f, 18.8828125f, 19.46961806f,
        21.53038194f, 22.1171875f, 22.70399306f,
    };

    ASSERT_EQ(answers.size(), output_ptr.size());
    for (size_t i = 0; i < answers.size(); ++i) {
        ASSERT_TRUE(are_equal(answers[i], output_ptr[i])) << i;
    }
}

TEST(resample_gpu, interpolate_in1x1x3x2_cubic_opt) {
    // Single batch/feature cubic test
    // Input  : 1x1x3x2  (b=1, f=1, y=3, x=2)
    // Output : 1x1x3x3

    auto& engine = get_test_engine();
    ov::intel_gpu::ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::force_implementations(
        ov::intel_gpu::ImplForcingMap{{"interpolate", {format::bfyx, "resample_bfyx_cubic_opt"}}}));

    int b = 1;
    int f = 1;
    int y = 3;
    int x = 2;
    tensor shape = tensor{batch(b), feature(f), spatial(x, y)};
    auto input = engine.allocate_memory({ data_types::f32, format::bfyx, shape });

    x = 3;
    std::vector<int64_t> output_pattern {b, f, y, x};

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    int32_t antialias = 0;
    float cube_coeff = -0.75f;
    auto mode = resample::InterpolateOp::InterpolateMode::CUBIC;
    auto shapeCalcMode = resample::InterpolateOp::ShapeCalcMode::SIZES;
    topology.add(resample("interpolate", input_info("input"), output_pattern, std::vector<float>{}, {}, {0, 0, 0, 0}, {0, 0, 0, 0}, antialias, cube_coeff, mode, shapeCalcMode));

    set_values(input, {
        5.f, 1.f, 2.f,
        3.f, 4.f, 5.f,
    });

    cldnn::network net{ engine, topology, config };
    net.set_input_data("input", input);

    auto outputs = net.execute();
    auto output = outputs.at("interpolate").get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    std::vector<float> answers = {
          5.34722222f,  3.f, 0.65277778f,
          1.91319444f, 2.5f, 3.08680556f,
          3.91319444f, 4.5f, 5.08680556f,
    };

    ASSERT_EQ(answers.size(), output_ptr.size());
    for (size_t i = 0; i < answers.size(); ++i) {
        ASSERT_TRUE(are_equal(answers[i], output_ptr[i])) << i;
    }
}

// Parametrized random test: compare optimized cubic bfyx kernel against reference
struct resample_cubic_random_test_params {
    data_types input_type;
    tensor input_size;
    tensor output_size;
};

struct resample_cubic_random_test : testing::TestWithParam<resample_cubic_random_test_params> {
    tests::random_generator rg;

    void SetUp() override {
        rg.set_seed(GET_SUITE_NAME);
    }

    template <typename T>
    void fill_random_typed(memory::ptr mem, int min, int max, int k) {
        auto l = mem->get_layout();
        size_t b = l.batch();
        size_t f = l.feature();
        size_t x = l.spatial(0);
        size_t y = l.spatial(1);

        auto data = rg.generate_random_4d<T>(b, f, y, x, min, max, k);
        mem_lock<T> ptr{mem, get_test_stream()};
        for (size_t bi = 0; bi < b; ++bi) {
            for (size_t fi = 0; fi < f; ++fi) {
                for (size_t yi = 0; yi < y; ++yi) {
                    for (size_t xi = 0; xi < x; ++xi) {
                        auto coords = tensor(batch(bi), feature(fi), spatial(xi, yi, 0, 0));
                        auto offset = mem->get_layout().get_linear_offset(coords);
                        ptr[offset] = data[bi][fi][yi][xi];
                    }
                }
            }
        }
    }

    void fill_random(memory::ptr mem) {
        auto dt = mem->get_layout().data_type;
        switch (dt) {
        case data_types::f32:
            fill_random_typed<float>(mem, -127, 127, 2);
            break;
        case data_types::f16:
            fill_random_typed<ov::float16>(mem, -127, 127, 2);
            break;
        case data_types::bf16:
            fill_random_typed<ov::bfloat16>(mem, -127, 127, 2);
            break;
        default:
            break;
        }
    }

    template <typename T>
    void compare_outputs(const memory::ptr out_ref, const memory::ptr out_opt, float tolerance) {
        auto ref_lay = out_ref->get_layout();
        auto opt_lay = out_opt->get_layout();

        size_t b = ref_lay.batch();
        size_t f = ref_lay.feature();
        size_t x = ref_lay.spatial(0);
        size_t y = ref_lay.spatial(1);
        mem_lock<T> ref_ptr{out_ref, get_test_stream()};
        mem_lock<T> opt_ptr{out_opt, get_test_stream()};
        for (size_t bi = 0; bi < b; ++bi) {
            for (size_t fi = 0; fi < f; ++fi) {
                for (size_t yi = 0; yi < y; ++yi) {
                    for (size_t xi = 0; xi < x; ++xi) {
                        auto coords = tensor(batch(bi), feature(fi), spatial(xi, yi, 0, 0));
                        auto ref_offset = ref_lay.get_linear_offset(coords);
                        auto opt_offset = opt_lay.get_linear_offset(coords);
                        auto ref_val = static_cast<float>(ref_ptr[ref_offset]);
                        auto opt_val = static_cast<float>(opt_ptr[opt_offset]);
                        ASSERT_NEAR(opt_val, ref_val, tolerance)
                            << " at b=" << bi << ", f=" << fi << ", y=" << yi << ", x=" << xi;
                    }
                }
            }
        }
    }

    void execute_compare(const resample_cubic_random_test_params& params) {
        auto& engine = get_test_engine();

        auto in_layout = layout(params.input_type, format::bfyx, params.input_size);
        auto in_mem = engine.allocate_memory(in_layout);
        fill_random(in_mem);

        int b = params.output_size.batch[0];
        int f = params.output_size.feature[0];
        int y = params.output_size.spatial[1];
        int x = params.output_size.spatial[0];
        std::vector<int64_t> output_pattern {b, f, y, x};

        // Reference network (uses resample_ref kernel)
        cldnn::topology topo_ref;
        topo_ref.add(input_layout("in", in_layout));
        auto prim_ref = resample("resample", input_info("in"), output_pattern, std::vector<float>{}, {},
                                 {0, 0, 0, 0}, {0, 0, 0, 0}, 0, -0.75f,
                                 resample::InterpolateOp::InterpolateMode::CUBIC,
                                 resample::InterpolateOp::ShapeCalcMode::SIZES);
        topo_ref.add(prim_ref);

        ExecutionConfig config_ref = get_test_default_config(engine);
        config_ref.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        config_ref.set_property(ov::intel_gpu::force_implementations(
            ov::intel_gpu::ImplForcingMap{{"resample", {format::bfyx, "resample_ref"}}}));

        network net_ref(engine, topo_ref, config_ref);
        net_ref.set_input_data("in", in_mem);
        auto result_ref = net_ref.execute();
        auto output_ref = result_ref.at("resample").get_memory();

        // Optimized network (uses resample_cubic kernel)
        cldnn::topology topo_opt;
        topo_opt.add(input_layout("in", in_layout));
        auto prim_opt = resample("resample", input_info("in"), output_pattern, std::vector<float>{}, {},
                                 {0, 0, 0, 0}, {0, 0, 0, 0}, 0, -0.75f,
                                 resample::InterpolateOp::InterpolateMode::CUBIC,
                                 resample::InterpolateOp::ShapeCalcMode::SIZES);
        topo_opt.add(prim_opt);

        ExecutionConfig config_opt = get_test_default_config(engine);
        config_opt.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        config_opt.set_property(ov::intel_gpu::force_implementations(
            ov::intel_gpu::ImplForcingMap{{"resample", {format::bfyx, "resample_bfyx_cubic_opt"}}}));

        network net_opt(engine, topo_opt, config_opt);
        net_opt.set_input_data("in", in_mem);
        auto result_opt = net_opt.execute();
        auto output_opt = result_opt.at("resample").get_memory();

        // Compare results
        // Bicubic overshoot from [-127,127] inputs can reach ~179 (FP16 ULP=0.125 in [128,256)).
        // 16 fma accumulations in different order between ref/opt can diverge by 2-3 ULPs.
        float tolerance = (params.input_type == data_types::f16 || params.input_type == data_types::bf16) ? 5.e-1f : 1.e-4f;
        if (params.input_type == data_types::f32) {
            compare_outputs<float>(output_ref, output_opt, tolerance);
        } else if (params.input_type == data_types::f16) {
            compare_outputs<ov::float16>(output_ref, output_opt, tolerance);
        } else if (params.input_type == data_types::bf16) {
            compare_outputs<ov::bfloat16>(output_ref, output_opt, tolerance);
        }
    }
};

TEST_P(resample_cubic_random_test, random) {
    execute_compare(GetParam());
}

INSTANTIATE_TEST_SUITE_P(resample_cubic_bfyx_smoke,
                         resample_cubic_random_test,
                         testing::ValuesIn(
                            std::vector<resample_cubic_random_test_params>{
                                // Upscale cases
                                { data_types::f32, {1, 1, 3, 2},    {1, 1, 6, 4} },
                                { data_types::f32, {1, 1, 5, 5},    {1, 1, 10, 10} },
                                { data_types::f32, {2, 3, 4, 4},    {2, 3, 8, 8} },
                                { data_types::f32, {1, 16, 7, 7},   {1, 16, 14, 14} },
                                { data_types::f32, {1, 32, 16, 16}, {1, 32, 32, 32} },
                                // Downscale cases
                                { data_types::f32, {1, 1, 8, 8},    {1, 1, 4, 4} },
                                { data_types::f32, {2, 3, 16, 16},  {2, 3, 8, 8} },
                                // Non-power-of-2 sizes
                                { data_types::f32, {1, 3, 13, 13},  {1, 3, 26, 26} },
                                { data_types::f32, {1, 3, 7, 11},   {1, 3, 21, 33} },
                                { data_types::f32, {1, 1, 3, 2},    {1, 1, 2, 3} },
                                // f16 cases
                                { data_types::f16, {1, 1, 5, 5},    {1, 1, 10, 10} },
                                { data_types::f16, {2, 3, 4, 4},    {2, 3, 8, 8} },
                                { data_types::f16, {1, 16, 7, 7},   {1, 16, 14, 14} },
                                { data_types::f16, {1, 3, 13, 13},  {1, 3, 26, 26} },
                                // bf16 cases
                                { data_types::bf16, {1, 1, 5, 5},    {1, 1, 10, 10} },
                                { data_types::bf16, {2, 3, 4, 4},    {2, 3, 8, 8} },
                                { data_types::bf16, {1, 16, 7, 7},   {1, 16, 14, 14} },
                                { data_types::bf16, {1, 3, 13, 13},  {1, 3, 26, 26} },
                            }
                        ));

namespace {
// Interpolate mixes the input only along its axes: an output keeps its own coordinate on every other dim and reads 4
// cubic taps only along the axes. resample_ref used to read 4 taps on all 5 dims, also on the dims that are not
// interpolated (with the cubic weight 0 for the neighbors), so a NaN or Inf next to an output along such a dim reached
// it through 0 * NaN or 0 * Inf.
// The input is finite except where the sum of its coordinates along the dims that are not in axes is odd: there it is
// NaN for an even batch index and +Inf for an odd one. The taps of an output share its coordinates along those dims,
// so they are either all finite or all NaN / Inf: the reference keeps the outputs of the finite elements (and of the
// zero pads) finite, while a kernel that also reads a neighbor along a dim that is not interpolated makes them
// non-finite. Every output must be finite where the reference is, and then match it, and non-finite where it is not.
// pads_begin and pads_end are the zero pads of Interpolate, applied before the resize (none by default).
void test_cubic_ref_reads_only_reference_taps(const ov::Shape& in_shape,
                                              const std::vector<int64_t>& axes,
                                              const std::vector<int64_t>& sizes,
                                              format fmt,
                                              std::vector<size_t> pads_begin = {},
                                              std::vector<size_t> pads_end = {}) {
    auto& engine = get_test_engine();
    const size_t rank = in_shape.size();
    pads_begin.resize(rank, 0);
    pads_end.resize(rank, 0);
    const auto ctm = resample::InterpolateOp::CoordinateTransformMode::PYTORCH_HALF_PIXEL;
    const float cube_coeff = -0.75f;

    std::vector<bool> is_axis(rank, false);
    for (const auto axis : axes) {
        is_axis[axis] = true;
    }
    std::vector<float> in_vals(ov::shape_size(in_shape));
    const size_t batch_pitch = in_vals.size() / in_shape[0];
    for (size_t i = 0; i < in_vals.size(); ++i) {
        size_t other_dims_coord_sum = 0;
        size_t rest = i;
        for (size_t d = rank; d-- > 0;) {
            if (!is_axis[d]) {
                other_dims_coord_sum += rest % in_shape[d];
            }
            rest /= in_shape[d];
        }
        if (other_dims_coord_sum % 2 == 0) {
            in_vals[i] = 0.25f * static_cast<float>((i * 7) % 29) - 3.f;
        } else if ((i / batch_pitch) % 2 == 0) {
            in_vals[i] = std::numeric_limits<float>::quiet_NaN();
        } else {
            in_vals[i] = std::numeric_limits<float>::infinity();
        }
    }

    const layout in_layout{ov::PartialShape(in_shape), data_types::f32, fmt};
    auto input = engine.allocate_memory(in_layout);
    set_values(input, in_vals);

    topology topology;
    topology.add(input_layout("input", in_layout));
    topology.add(resample("interpolate", input_info("input"), sizes, std::vector<float>{}, axes,
                          pads_begin, pads_end, 0, cube_coeff,
                          resample::InterpolateOp::InterpolateMode::CUBIC,
                          resample::InterpolateOp::ShapeCalcMode::SIZES, ctm));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    // resample_ref is the kernel under test; f32 bfyx would otherwise select resample_bfyx_cubic_opt for some cases
    config.set_property(ov::intel_gpu::force_implementations(
        ov::intel_gpu::ImplForcingMap{{"interpolate", {fmt, "resample_ref"}}}));
    network net(engine, topology, config);
    net.set_input_data("input", input);
    auto output = net.execute().at("interpolate").get_memory();

    const auto primitives_info = net.get_primitives_info();
    const auto info = std::find_if(primitives_info.begin(), primitives_info.end(), [](const primitive_info& pi) {
        return pi.original_id == "interpolate";
    });
    ASSERT_NE(info, primitives_info.end());
    ASSERT_EQ(info->kernel_id.rfind("resample_ref", 0), 0u) << info->kernel_id;

    // The reference resizes the zero-padded input, as Interpolate's evaluate does
    ov::Shape padded_shape = in_shape;
    for (size_t d = 0; d < rank; ++d) {
        padded_shape[d] += pads_begin[d] + pads_end[d];
    }
    std::vector<float> padded_vals(ov::shape_size(padded_shape), 0.f);
    ov::reference::pad_input_data(reinterpret_cast<const uint8_t*>(in_vals.data()),
                                  reinterpret_cast<uint8_t*>(padded_vals.data()),
                                  sizeof(float),
                                  in_shape,
                                  padded_shape,
                                  pads_begin);
    ov::Shape out_shape = padded_shape;
    std::vector<float> scales;
    for (size_t i = 0; i < axes.size(); ++i) {
        out_shape[axes[i]] = static_cast<size_t>(sizes[i]);
        scales.push_back(static_cast<float>(sizes[i]) / static_cast<float>(padded_shape[axes[i]]));
    }
    const ov::op::v4::Interpolate::InterpolateAttrs attrs(ov::op::v4::Interpolate::InterpolateMode::CUBIC,
                                                          ov::op::v4::Interpolate::ShapeCalcMode::SIZES,
                                                          pads_begin,
                                                          pads_end,
                                                          ctm,
                                                          ov::op::v4::Interpolate::NearestMode::ROUND_PREFER_FLOOR,
                                                          false,
                                                          cube_coeff);
    std::vector<float> ref(ov::shape_size(out_shape));
    ov::reference::interpolate<float>(padded_vals.data(), padded_shape, scales, axes, ref.data(), out_shape, attrs);

    ASSERT_EQ(output->get_layout().get_shape(), out_shape);
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());
    ASSERT_EQ(output_ptr.size(), ref.size());
    const auto out_coord = [&out_shape](size_t i) {
        std::vector<size_t> coord(out_shape.size());
        for (size_t d = out_shape.size(); d-- > 0;) {
            coord[d] = i % out_shape[d];
            i /= out_shape[d];
        }
        return ov::Shape(coord).to_string();
    };
    size_t finite_outputs = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (std::isfinite(ref[i])) {
            ++finite_outputs;
            ASSERT_TRUE(std::isfinite(output_ptr[i])) << "output " << out_coord(i) << ": " << output_ptr[i];
            ASSERT_NEAR(ref[i], output_ptr[i], 1e-4f * std::max(1.f, std::abs(ref[i]))) << "output " << out_coord(i);
        } else {
            // The outputs of the NaN and Inf elements stay non-finite, as in the reference
            ASSERT_FALSE(std::isfinite(output_ptr[i])) << "output " << out_coord(i) << ": " << output_ptr[i];
        }
    }
    // Both kinds of outputs exist, so the case tells a kernel that reads only the reference taps from one that does not
    ASSERT_GT(finite_outputs, 0u);
    ASSERT_LT(finite_outputs, ref.size());
}
}  // namespace

// Batch and feature are not interpolated: (b0, f1) is NaN and (b1, f0) is +Inf
TEST(resample_gpu, interpolate_cubic_ref_4d_other_batch_feature_not_read) {
    test_cubic_ref_reads_only_reference_taps({2, 2, 4, 5}, {2, 3}, {3, 8}, format::bfyx);
}

TEST(resample_gpu, interpolate_cubic_ref_5d_other_batch_feature_not_read) {
    test_cubic_ref_reads_only_reference_taps({2, 2, 3, 4, 3}, {2, 3, 4}, {5, 3, 4}, format::bfzyx);
}

// Only X is interpolated, Y keeps its coordinate like batch and feature
TEST(resample_gpu, interpolate_cubic_ref_4d_x_axis_only) {
    test_cubic_ref_reads_only_reference_taps({2, 2, 4, 5}, {3}, {8}, format::bfyx);
}

// As above, with zero pads on Y and X: Y is padded to 1 + 4 + 2 but not interpolated, and its pad rows read no input,
// while X is padded to 1 + 5 + 2 and resized to 10
TEST(resample_gpu, interpolate_cubic_ref_4d_x_axis_only_padded) {
    test_cubic_ref_reads_only_reference_taps({2, 2, 4, 5}, {3}, {10}, format::bfyx, {0, 0, 1, 1}, {0, 0, 2, 2});
}

// The feature axis is interpolated with its 4 taps, batch and Y are not
TEST(resample_gpu, interpolate_cubic_ref_4d_feature_and_x_axes) {
    test_cubic_ref_reads_only_reference_taps({2, 2, 4, 5}, {1, 3}, {3, 8}, format::bfyx);
}

// Test bugfix for identity resample with BILINEAR_PILLOW / BICUBIC_PILLOW. When input spatial size
// equals output spatial size on both axes, the pil_ref kernel previously emitted zero passes and crashed.
TEST(resample_gpu, pillow_identity_resample_no_crash) {
    auto& engine = get_test_engine();

    const int32_t b = 1, f = 3, y = 8, x = 8;
    auto input_mem = engine.allocate_memory({ data_types::f32, format::bfyx, { b, f, x, y } });

    // Fill with sequential values
    std::vector<float> input_data(b * f * y * x);
    for (size_t i = 0; i < input_data.size(); ++i) {
        input_data[i] = static_cast<float>(i + 1);
    }
    set_values(input_mem, input_data);

    // Test both BILINEAR_PILLOW and BICUBIC_PILLOW with identity spatial size
    std::vector<resample::InterpolateOp::InterpolateMode> modes = {
        resample::InterpolateOp::InterpolateMode::BILINEAR_PILLOW,
        resample::InterpolateOp::InterpolateMode::BICUBIC_PILLOW,
    };

    for (auto mode : modes) {
        topology topology;
        topology.add(input_layout("input", input_mem->get_layout()));
        // output size == input size on spatial axes (identity)
        topology.add(resample("resample", input_info("input"),
                              std::vector<int64_t>{y, x},   // sizes: same as input
                              std::vector<float>{},          // scales: unused
                              std::vector<int64_t>{2, 3},    // axes: Y, X
                              {},                            // pads_begin
                              {},                            // pads_end
                              0,                             // antialias
                              -0.75f,                        // cube_coeff
                              mode,
                              resample::InterpolateOp::ShapeCalcMode::SIZES));

        auto config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

        cldnn::network net(engine, topology, config);
        net.set_input_data("input", input_mem);

        auto outputs = net.execute();
        auto output_mem = outputs.at("resample").get_memory();
        cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_mem, get_test_stream());

        // Identity resample: output must equal input
        for (size_t i = 0; i < input_data.size(); ++i) {
            ASSERT_NEAR(output_ptr[i], input_data[i], 1e-3f)
                << "Mismatch at index " << i << " for mode " << static_cast<int>(mode);
        }
    }
}

// Simple 2x upscale test exercising the pil_ref kernel with half-precision inputs.
// Runs for both BILINEAR_PILLOW and BICUBIC_PILLOW and verifies the half-precision
// output matches an f32 reference produced by the same kernel.
template <typename T>
void test_pillow_half_precision(data_types dt) {
    auto& engine = get_test_engine();

    const int32_t b = 1, f = 2, y = 4, x = 4;
    const int32_t out_y = 8, out_x = 8;

    std::vector<float> input_data(b * f * y * x);
    for (size_t i = 0; i < input_data.size(); ++i) {
        input_data[i] = static_cast<float>(i % 16) - 7.0f;
    }

    std::vector<resample::InterpolateOp::InterpolateMode> modes = {
        resample::InterpolateOp::InterpolateMode::BILINEAR_PILLOW,
        resample::InterpolateOp::InterpolateMode::BICUBIC_PILLOW,
    };

    auto run = [&](data_types type, resample::InterpolateOp::InterpolateMode mode) {
        auto input_mem = engine.allocate_memory({ type, format::bfyx, { b, f, x, y } });
        if (type == data_types::f32) {
            set_values(input_mem, input_data);
        } else {
            std::vector<T> typed(input_data.begin(), input_data.end());
            set_values(input_mem, typed);
        }

        topology topology;
        topology.add(input_layout("input", input_mem->get_layout()));
        topology.add(resample("resample", input_info("input"),
                              std::vector<int64_t>{out_y, out_x},  // sizes
                              std::vector<float>{},                 // scales: unused
                              std::vector<int64_t>{2, 3},           // axes: Y, X
                              {},                                   // pads_begin
                              {},                                   // pads_end
                              0,                                    // antialias
                              -0.75f,                               // cube_coeff
                              mode,
                              resample::InterpolateOp::ShapeCalcMode::SIZES));

        auto config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

        cldnn::network net(engine, topology, config);
        net.set_input_data("input", input_mem);
        return net.execute().at("resample").get_memory();
    };

    for (auto mode : modes) {
        auto ref_mem = run(data_types::f32, mode);
        auto out_mem = run(dt, mode);

        cldnn::mem_lock<float, mem_lock_type::read> ref_ptr(ref_mem, get_test_stream());
        cldnn::mem_lock<T, mem_lock_type::read> out_ptr(out_mem, get_test_stream());

        ASSERT_EQ(ref_ptr.size(), out_ptr.size());
        for (size_t i = 0; i < ref_ptr.size(); ++i) {
            ASSERT_NEAR(static_cast<float>(out_ptr[i]), ref_ptr[i], 1.0f)
                << "Mismatch at index " << i << " for mode " << static_cast<int>(mode);
        }
    }
}

TEST(resample_gpu, pillow_f16) {
    test_pillow_half_precision<ov::float16>(data_types::f16);
}

TEST(resample_gpu, pillow_bf16) {
    test_pillow_half_precision<ov::bfloat16>(data_types::bf16);
}

// Resamples a planar f32 1x1xin_yxin_x saw-tooth image with BILINEAR_PILLOW / BICUBIC_PILLOW on the GPU and returns the
// largest absolute difference to the reference implementation (Pillow's algorithm in f64), or the first non-finite one.
static float pillow_resample_max_error(cldnn::engine& engine,
                                       resample::InterpolateOp::InterpolateMode mode,
                                       int32_t in_y,
                                       int32_t in_x,
                                       int32_t out_y,
                                       int32_t out_x) {
    namespace pil = ov::reference::interpolate_pil;
    std::vector<float> input_data(static_cast<size_t>(in_y) * in_x);
    for (size_t i = 0; i < input_data.size(); ++i) {
        input_data[i] = static_cast<float>((i * 37) % 256);
    }
    auto input_mem = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 1, in_x, in_y } });
    set_values(input_mem, input_data);

    topology topology;
    topology.add(input_layout("input", input_mem->get_layout()));
    topology.add(resample("resample", input_info("input"),
                          std::vector<int64_t>{out_y, out_x},  // sizes
                          std::vector<float>{},                 // scales: unused
                          std::vector<int64_t>{2, 3},           // axes: Y, X
                          {},                                   // pads_begin
                          {},                                   // pads_end
                          0,                                    // antialias
                          -0.5f,                                // cube_coeff
                          mode,
                          resample::InterpolateOp::ShapeCalcMode::SIZES));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    cldnn::network net(engine, topology, config);
    net.set_input_data("input", input_mem);
    auto output_mem = net.execute().at("resample").get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_mem, get_test_stream());

    const auto ref_filter = mode == resample::InterpolateOp::InterpolateMode::BILINEAR_PILLOW
                                ? pil::filter{pil::bilinear_filter, 1.0, -0.5}
                                : pil::filter{pil::bicubic_filter, 2.0, -0.5};
    std::vector<float> ref(static_cast<size_t>(out_y) * out_x);
    std::vector<float> box = {0.f, 0.f, static_cast<float>(in_x), static_cast<float>(in_y)};
    pil::imaging_resample_inner(input_data.data(), in_x, in_y, out_x, out_y, ref_filter, box.data(), ref.data());

    EXPECT_EQ(output_ptr.size(), ref.size());
    if (output_ptr.size() != ref.size()) {
        return std::numeric_limits<float>::infinity();
    }
    float max_err = 0.f;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float err = std::fabs(output_ptr[i] - ref[i]);
        if (!std::isfinite(err)) {
            return err;  // std::max() would drop a NaN; a NaN or inf result fails the caller's EXPECT_LE
        }
        max_err = std::max(max_err, err);
    }
    return max_err;
}

// The pil_ref coefficient stages run one work-item per output column (row) with LWS = min(size, max work-group size).
// With GWS equal to the output size, an output size above the max work-group size that is not a multiple of it was
// rejected by the dispatch check, leaving the node without a kernel ("Could not find a suitable kernel"), e.g. the
// 1x3x1830x3394 -> 1x3x1824x3392 BICUBIC_PILLOW resize of the Qwen3-Omni image preprocessing.
TEST(resample_gpu, pillow_output_size_not_multiple_of_max_work_group_size) {
    using mode = resample::InterpolateOp::InterpolateMode;
    auto& engine = get_test_engine();
    const auto wgs = static_cast<int32_t>(engine.get_device_info().max_work_group_size);
    const int32_t big = 2 * wgs + 64;  // above the max work-group size and not a multiple of it

    struct test_case {
        mode resample_mode;
        int32_t in_y, in_x, out_y, out_x;
    };
    const std::vector<test_case> cases = {
        // slight downscale like the Qwen3-Omni preprocessing: horizontal pass only, vertical pass only, both passes
        {mode::BICUBIC_PILLOW, 4, big + 2, 4, big},
        {mode::BICUBIC_PILLOW, big + 2, 4, big, 4},
        {mode::BICUBIC_PILLOW, wgs + 6, wgs + 3, wgs + 1, wgs + 1},
        // upscale
        {mode::BICUBIC_PILLOW, wgs / 2 + 1, wgs / 2 + 2, wgs + 1, wgs + 1},
        {mode::BILINEAR_PILLOW, 4, big / 2, 4, big},
        {mode::BILINEAR_PILLOW, big / 2, 4, big, 4},
        {mode::BILINEAR_PILLOW, wgs / 2 + 1, wgs / 2 + 2, wgs + 1, wgs + 1},
    };
    // The kernel computes source coordinates and filter weights in f32, the reference in f64; for this saw-tooth input
    // (steps of up to 255) that moves outputs by up to ~0.03 at coordinates around 2000. Missing or misplaced
    // coefficients change outputs by whole pixel steps.
    const float tolerance = 0.1f;

    for (const auto& c : cases) {
        EXPECT_LE(pillow_resample_max_error(engine, c.resample_mode, c.in_y, c.in_x, c.out_y, c.out_x), tolerance)
            << "mode " << static_cast<int>(c.resample_mode) << ", " << c.in_y << "x" << c.in_x << " -> " << c.out_y
            << "x" << c.out_x;
    }
}

// On downscale the filter gets wider with the scale factor, so that every input pixel contributes to the output
// (antialiasing).
TEST(resample_gpu, pillow_downscale) {
    using mode = resample::InterpolateOp::InterpolateMode;
    auto& engine = get_test_engine();

    struct test_case {
        int32_t in_y, in_x, out_y, out_x;
    };
    const std::vector<test_case> cases = {
        {32, 32, 16, 16},
        {32, 32, 8, 8},
        {45, 61, 13, 7},
        {32, 32, 32, 8},  // horizontal pass only
        {32, 32, 8, 32},  // vertical pass only
        {16, 32, 32, 8},  // upscale on Y, downscale on X
    };

    for (const auto resample_mode : {mode::BILINEAR_PILLOW, mode::BICUBIC_PILLOW}) {
        for (const auto& c : cases) {
            EXPECT_LE(pillow_resample_max_error(engine, resample_mode, c.in_y, c.in_x, c.out_y, c.out_x), 0.01f)
                << "mode " << static_cast<int>(resample_mode) << ", " << c.in_y << "x" << c.in_x << " -> " << c.out_y
                << "x" << c.out_x;
        }
    }
}

TEST(resample_gpu, basic_in2x3x2x2_nearest_cached) {
    test_basic_in2x3x2x2_nearest<float>(true);
}

// resample_opt handles LINEAR_ONNX for 4D inputs.
TEST(resample_gpu, opt_linear_onnx_4d_f16) {
    auto& engine = get_test_engine();

    tensor input_size{1, 8, 13, 13};
    tensor output_size{1, 8, 26, 26};
    auto in_mem = engine.allocate_memory({ data_types::f16, format::bfyx, input_size });
    std::vector<ov::float16> in_vals(input_size.count());
    for (size_t i = 0; i < in_vals.size(); ++i) {
        in_vals[i] = ov::float16(0.1f * static_cast<float>(i % 17) - 0.8f);
    }
    set_values<ov::float16>(in_mem, in_vals);

    auto make_net = [&](const std::string& kernel) {
        topology topo(input_layout("in", in_mem->get_layout()),
                      resample("resample", input_info("in"), output_size, 8,
                                resample::InterpolateOp::InterpolateMode::LINEAR_ONNX));
        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{ "resample" }));
        ov::intel_gpu::ImplementationDesc impl = { format::b_fs_yx_fsv16, kernel };
        config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ { "resample", impl } }));
        network net(engine, topo, config);
        net.set_input_data("in", in_mem);
        return net.execute().at("resample").get_memory();
    };

    auto out_ref = make_net("resample_ref");
    auto out_opt = make_net("resample_opt");

    cldnn::mem_lock<ov::float16, mem_lock_type::read> ref_ptr(out_ref, get_test_stream());
    cldnn::mem_lock<ov::float16, mem_lock_type::read> opt_ptr(out_opt, get_test_stream());
    for (size_t i = 0; i < ref_ptr.size(); ++i) {
        ASSERT_TRUE(are_equal(ref_ptr[i], opt_ptr[i], 1e-2f))
            << "Mismatch at " << i << ": ref " << ref_ptr[i] << " opt " << opt_ptr[i];
    }
}

namespace {
// Runs a single-node resample network without any forced implementation and returns the
// selected kernel id (e.g. "resample_opt__f16") for the "resample" node. This exercises the
// real kernel-selector path, so the assertions below fail if resample_opt is ever chosen for
// an input it rejects (or never chosen for one it should handle).
//
// The input is created directly in b_fs_yx_fsv16 (a format both resample_opt and resample_onnx
// support, unlike bfyx which only resample_ref handles) so that the selector actually has to
// choose between resample_opt and resample_onnx. No force_implementations is used.
std::string select_resample_kernel(const tensor& input_size,
                                   const tensor& output_size,
                                   std::vector<size_t> pads_begin,
                                   std::vector<size_t> pads_end) {
    auto& engine = get_test_engine();

    auto in_layout = layout(data_types::f16, format::b_fs_yx_fsv16, input_size);
    auto in_mem = engine.allocate_memory(in_layout);
    std::vector<ov::float16> in_vals(input_size.count());
    for (size_t i = 0; i < in_vals.size(); ++i) {
        in_vals[i] = ov::float16(0.1f * static_cast<float>(i % 17) - 0.8f);
    }
    set_values<ov::float16>(in_mem, in_vals);

    auto resample_prim = resample("resample", input_info("in"), output_size, 8,
                                  resample::InterpolateOp::InterpolateMode::LINEAR_ONNX);
    resample_prim.pads_begin = std::move(pads_begin);
    resample_prim.pads_end = std::move(pads_end);

    topology topo(input_layout("in", in_layout), resample_prim);
    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{ "resample" }));
    network net(engine, topo, config);
    net.set_input_data("in", in_mem);
    net.execute();

    for (const auto& info : net.get_primitives_info()) {
        if (info.original_id == "resample") {
            return info.kernel_id;
        }
    }
    return {};
}
}  // namespace

// Selector-level coverage (no forced implementation): an unpadded 4-D LINEAR_ONNX resample
// with unchanged batch/feature must select the higher-priority resample_opt kernel
// (FORCE_PRIORITY_3), not fall back to resample_onnx (FORCE_PRIORITY_4) or resample_ref.
TEST(resample_gpu, opt_linear_onnx_4d_selector) {
    const std::string kernel_id = select_resample_kernel({ 1, 8, 13, 13 }, { 1, 8, 26, 26 }, {}, {});
    EXPECT_EQ(kernel_id.rfind("resample_opt", 0), 0)
        << "Expected resample_opt to be selected for an unpadded 4-D LINEAR_ONNX resample, got: " << kernel_id;
}

// Selector-level coverage (no forced implementation): a 4-D LINEAR_ONNX resample with
// non-zero spatial padding must NOT select resample_opt (it does not implement OOB-to-zero
// for padded coordinates), and must fall back to resample_onnx which does handle padding.
TEST(resample_gpu, onnx_linear_onnx_4d_padding_selector) {
    const std::string kernel_id = select_resample_kernel({ 1, 8, 13, 13 }, { 1, 8, 26, 26 },
                                                         { 0, 0, 1, 1 }, { 0, 0, 1, 1 });
    // Starts with "resample_onnx" implies resample_opt (which rejects padding) was not selected.
    EXPECT_EQ(kernel_id.rfind("resample_onnx", 0), 0)
        << "Expected resample_onnx to be selected for a padded 4-D LINEAR_ONNX resample, got: " << kernel_id;
}

// Regression: the resample_opt kernel previously defined FUSED_OPS twice in NEAREST mode
// (a branch-local block plus the shared one), which failed the CL build with
// CL_BUILD_PROGRAM_FAILURE as soon as an eltwise op fused into the node. This forces
// resample_opt for a NEAREST node that carries a fused eltwise.
TEST(resample_gpu, opt_nearest_fused_eltwise_builds) {
    auto& engine = get_test_engine();

    tensor input_size{1, 8, 13, 13};
    tensor output_size{1, 8, 26, 26};
    auto in_mem = engine.allocate_memory({ data_types::f16, format::bfyx, input_size });
    std::vector<ov::float16> in_vals(input_size.count());
    for (size_t i = 0; i < in_vals.size(); ++i) {
        in_vals[i] = ov::float16(0.1f * static_cast<float>(i % 13) - 0.6f);
    }
    set_values<ov::float16>(in_mem, in_vals);
    // the scale has the resample output shape so the eltwise product broadcasts over it
    auto scale = engine.allocate_memory({ data_types::f16, format::bfyx, output_size });
    set_values<ov::float16>(scale, std::vector<ov::float16>(output_size.count(), ov::float16(0.5f)));

    // eltwise wired after the resample; the pass manager fuses it into the resample node.
    topology topo(input_layout("in", in_mem->get_layout()),
                  data("scale", scale),
                  resample("resample", input_info("in"), output_size, 8,
                            resample::InterpolateOp::InterpolateMode::NEAREST),
                  eltwise("scaled", input_info("resample"), input_info("scale"), eltwise_mode::prod),
                  reorder("output", input_info("scaled"), format::bfyx, data_types::f16));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{ "output" }));
    ov::intel_gpu::ImplementationDesc impl = { format::b_fs_yx_fsv16, "resample_opt" };
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ { "resample", impl } }));
    network net(engine, topo, config);
    net.set_input_data("in", in_mem);

    // Before the FUSED_OPS structure fix this throws (CL build failure); it must now build and run.
    const auto primitives_info = net.get_primitives_info();
    const auto resample_info = std::find_if(primitives_info.begin(), primitives_info.end(), [](const primitive_info& info) {
        return info.original_id == "resample";
    });
    ASSERT_NE(resample_info, primitives_info.end());
    ASSERT_NE(std::find(resample_info->c_fused_ids.begin(), resample_info->c_fused_ids.end(), "scaled"),
              resample_info->c_fused_ids.end());
    auto out_opt = net.execute().at("output").get_memory();

    // The nearest-2x sample picks one of the input values; the eltwise multiplies it by 0.5.
    // We check that invariant instead of comparing against a free-selection reference, whose
    // resample kernel may use a different coordinate convention for NEAREST.
    std::unordered_set<float> in_set(in_vals.begin(), in_vals.end());
    cldnn::mem_lock<ov::float16, mem_lock_type::read> opt_ptr(out_opt, get_test_stream());
    for (size_t i = 0; i < opt_ptr.size(); ++i) {
        float v = float(opt_ptr[i]);
        ASSERT_TRUE(std::isfinite(v)) << "Non-finite output at " << i;
        // v must equal 0.5 * input[j] for some input j.
        bool found = false;
        for (float src : in_set) {
            if (std::abs(v - 0.5f * src) < 1e-2f) {
                found = true;
                break;
            }
        }
        ASSERT_TRUE(found) << "Output " << v << " at " << i << " is not 0.5 * any input value.";
    }
}

namespace {
struct resample_dynamic_params {
    resample::InterpolateOp::InterpolateMode mode;
    resample::InterpolateOp::ShapeCalcMode calc_mode;
    resample::InterpolateOp::CoordinateTransformMode ctm;
    resample::InterpolateOp::NearestMode nm;
    std::vector<int64_t> sizes;
    std::vector<float> scales;
    std::vector<int64_t> axes;
    data_types dt;
    format::type fmt;
    ov::PartialShape dyn_shape;
    std::vector<ov::Shape> shapes;
    bool expect_shape_agnostic;
    impl_types forced_impl = impl_types::any;
    bool is_caching_test = false;
};

// One dynamic network runs every shape; each result must match a network compiled for that static shape. A new shape runs the
// shape-agnostic impl and queues a static impl in the background, which the same shape runs once it is compiled.
void test_resample_dynamic_vs_static(const resample_dynamic_params& p, tests::random_generator& rg) {
    auto& engine = get_test_engine();

    auto create_topology = [&](const ov::PartialShape& in_shape) {
        topology topology;
        topology.add(input_layout("input", layout{in_shape, data_types::f32, format::bfyx}));
        topology.add(reorder("cast", input_info("input"), format::bfyx, p.dt));
        topology.add(resample("interp", input_info("cast"), p.sizes, p.scales, p.axes, {}, {}, 0, -0.75f,
                              p.mode, p.calc_mode, p.ctm, p.nm));
        topology.add(reorder("out", input_info("interp"), format::bfyx, data_types::f32));
        return topology;
    };

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    // impl_types::any only pins the format, so the shape-agnostic impl still goes through its validator; a forced impl type skips it.
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"interp", {p.fmt, "", p.forced_impl}}}));

    // With is_caching_test the dynamic network is exported to a blob and imported from it, as with the model cache.
    auto topology_dyn = create_topology(p.dyn_shape);
    auto net_dyn = get_network(engine, topology_dyn, config, get_test_stream_ptr(), p.is_caching_test);
    const float tolerance = p.dt == data_types::f16 ? 1e-2f : 1e-5f;
    std::vector<ov::Shape> seen_shapes;
    for (const auto& shape : p.shapes) {
        auto input = engine.allocate_memory(layout{ov::PartialShape(shape), data_types::f32, format::bfyx});
        set_values(input, rg.generate_random_1d<float>(ov::shape_size(shape), -1, 1));

        network net_static(engine, create_topology(ov::PartialShape(shape)), config);
        net_static.set_input_data("input", input);
        auto out_static = net_static.execute().at("out").get_memory();

        auto run_dynamic = [&](bool expect_shape_agnostic) {
            net_dyn->set_input_data("input", input);
            auto outputs_dyn = net_dyn->execute();
            auto impl = net_dyn->get_primitive("interp")->get_impl();
            ASSERT_NE(impl, nullptr);
            ASSERT_EQ(impl->is_dynamic(), expect_shape_agnostic) << "shape " << shape;

            // The dynamic network may reuse a larger buffer, so take the shape from the output, not from its memory.
            ASSERT_EQ(outputs_dyn.at("out").get_layout().get_partial_shape(), out_static->get_layout().get_partial_shape());
            cldnn::mem_lock<float, mem_lock_type::read> dyn_ptr(outputs_dyn.at("out").get_memory(), get_test_stream());
            cldnn::mem_lock<float, mem_lock_type::read> static_ptr(out_static, get_test_stream());
            for (size_t i = 0; i < out_static->count(); ++i) {
                ASSERT_NEAR(dyn_ptr[i], static_ptr[i], tolerance) << "shape " << shape << ", i = " << i;
            }
        };

        const bool new_shape = std::find(seen_shapes.begin(), seen_shapes.end(), shape) == seen_shapes.end();
        seen_shapes.push_back(shape);
        ASSERT_NO_FATAL_FAILURE(run_dynamic(p.expect_shape_agnostic && new_shape));
        if (p.expect_shape_agnostic && new_shape) {
            net_dyn->get_program()->get_compilation_context().wait_all();
            ASSERT_NO_FATAL_FAILURE(run_dynamic(false));
        }
    }
}

using InterpMode = resample::InterpolateOp::InterpolateMode;
using CalcMode = resample::InterpolateOp::ShapeCalcMode;
using CoordMode = resample::InterpolateOp::CoordinateTransformMode;
using NearestMode = resample::InterpolateOp::NearestMode;

const std::vector<ov::Shape> shapes_1d = {{1, 16, 7}, {1, 16, 12}, {1, 16, 5}, {1, 16, 7}};
const std::vector<ov::Shape> shapes_2d = {{1, 24, 4, 6}, {1, 24, 7, 3}, {1, 24, 5, 5}};
}  // namespace

TEST(resample_gpu_dynamic, shape_agnostic_nearest_1d_bfyx_f32) {
    tests::random_generator rg(GET_SUITE_NAME);
    test_resample_dynamic_vs_static({InterpMode::NEAREST, CalcMode::SCALES, CoordMode::ASYMMETRIC, NearestMode::FLOOR, {}, {2.f}, {2},
                                     data_types::f32, format::bfyx, {1, 16, -1}, shapes_1d, true}, rg);
}

TEST(resample_gpu_dynamic, shape_agnostic_nearest_1d_fsv16_f16) {
    tests::random_generator rg(GET_SUITE_NAME);
    test_resample_dynamic_vs_static({InterpMode::NEAREST, CalcMode::SCALES, CoordMode::ASYMMETRIC, NearestMode::FLOOR, {}, {2.f}, {2},
                                     data_types::f16, format::b_fs_yx_fsv16, {1, 16, -1}, shapes_1d, true}, rg);
}

TEST(resample_gpu_dynamic, shape_agnostic_nearest_2d_fsv16_f32) {
    tests::random_generator rg(GET_SUITE_NAME);
    test_resample_dynamic_vs_static({InterpMode::NEAREST, CalcMode::SCALES, CoordMode::ASYMMETRIC, NearestMode::FLOOR, {}, {2.f, 3.f}, {2, 3},
                                     data_types::f32, format::b_fs_yx_fsv16, {1, 24, -1, -1}, shapes_2d, true}, rg);
}

TEST(resample_gpu_dynamic, shape_agnostic_nearest_half_pixel_round_bfyx_f32) {
    tests::random_generator rg(GET_SUITE_NAME);
    test_resample_dynamic_vs_static({InterpMode::NEAREST, CalcMode::SCALES, CoordMode::HALF_PIXEL, NearestMode::ROUND_PREFER_FLOOR, {}, {2.f, 2.f},
                                     {2, 3}, data_types::f32, format::bfyx, {1, 24, -1, -1}, shapes_2d, true}, rg);
}

TEST(resample_gpu_dynamic, shape_agnostic_linear_pytorch_half_pixel_1d_bfyx_f32) {
    tests::random_generator rg(GET_SUITE_NAME);
    test_resample_dynamic_vs_static({InterpMode::LINEAR, CalcMode::SCALES, CoordMode::PYTORCH_HALF_PIXEL, NearestMode::FLOOR, {}, {5.f}, {2},
                                     data_types::f32, format::bfyx, {1, 16, -1}, shapes_1d, true}, rg);
}

TEST(resample_gpu_dynamic, shape_agnostic_linear_half_pixel_2d_fsv16_f16) {
    tests::random_generator rg(GET_SUITE_NAME);
    test_resample_dynamic_vs_static({InterpMode::LINEAR, CalcMode::SCALES, CoordMode::HALF_PIXEL, NearestMode::FLOOR, {}, {2.f, 2.f}, {2, 3},
                                     data_types::f16, format::b_fs_yx_fsv16, {1, 24, -1, -1}, shapes_2d, true}, rg);
}

// Large blocked int8 outputs take the feature-packing path in the static kernel, which the shape-agnostic kernel must not use.
TEST(resample_gpu_dynamic, shape_agnostic_nearest_2d_fsv16_i8_large) {
    tests::random_generator rg(GET_SUITE_NAME);
    test_resample_dynamic_vs_static({InterpMode::NEAREST, CalcMode::SCALES, CoordMode::ASYMMETRIC, NearestMode::FLOOR, {}, {2.f, 2.f}, {2, 3},
                                     data_types::i8, format::b_fs_yx_fsv16, {1, 32, -1, -1}, {{1, 32, 64, 64}, {1, 32, 48, 80}}, true}, rg);
}

// LINEAR splits the features into blocks (4 wide for 37 features), and only the last block is partial. The static impl of a bfyx
// network is the same reference kernel, so the expected values are computed instead: with ASYMMETRIC coordinates and scale 2,
// out[c][x] = (c + 1) * 10 + x / 2 for in[c][x] = (c + 1) * 10 + x, clamped to the last input element.
TEST(resample_gpu_dynamic, shape_agnostic_linear_feature_leftover_bfyx_f32) {
    auto& engine = get_test_engine();
    const size_t channels = 37;
    auto create_topology = [&](const ov::PartialShape& in_shape) {
        topology topology;
        topology.add(input_layout("input", layout{in_shape, data_types::f32, format::bfyx}));
        topology.add(reorder("cast", input_info("input"), format::bfyx, data_types::f32));
        topology.add(resample("interp", input_info("cast"), {}, {2.f}, {2}, {}, {}, 0, -0.75f, InterpMode::LINEAR, CalcMode::SCALES,
                              CoordMode::ASYMMETRIC, NearestMode::FLOOR));
        topology.add(reorder("out", input_info("interp"), format::bfyx, data_types::f32));
        return topology;
    };

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"interp", {format::bfyx, "", impl_types::any}}}));

    network net(engine, create_topology({1, static_cast<int64_t>(channels), -1}), config);
    const std::vector<size_t> lengths = {5, 8, 5};
    std::vector<size_t> seen_lengths;
    for (const size_t in_x : lengths) {
        std::vector<float> in_data(channels * in_x);
        for (size_t c = 0; c < channels; ++c) {
            for (size_t x = 0; x < in_x; ++x) {
                in_data[c * in_x + x] = static_cast<float>((c + 1) * 10 + x);
            }
        }
        auto input = engine.allocate_memory(layout{ov::PartialShape(ov::Shape{1, channels, in_x}), data_types::f32, format::bfyx});
        set_values(input, in_data);

        auto run = [&](bool expect_shape_agnostic) {
            net.set_input_data("input", input);
            auto outputs = net.execute();
            auto impl = net.get_primitive("interp")->get_impl();
            ASSERT_NE(impl, nullptr);
            ASSERT_EQ(impl->is_dynamic(), expect_shape_agnostic) << "length " << in_x;
            // The dynamic network may reuse a larger buffer, so take the shape from the output, not from its memory.
            ASSERT_EQ(outputs.at("out").get_layout().get_shape(), (ov::Shape{1, channels, 2 * in_x}));
            cldnn::mem_lock<float, mem_lock_type::read> out_ptr(outputs.at("out").get_memory(), get_test_stream());
            for (size_t c = 0; c < channels; ++c) {
                for (size_t x = 0; x < 2 * in_x; ++x) {
                    const float expected = static_cast<float>((c + 1) * 10) + std::min(0.5f * static_cast<float>(x), static_cast<float>(in_x - 1));
                    ASSERT_NEAR(out_ptr[c * 2 * in_x + x], expected, 1e-4f) << "length " << in_x << ", c = " << c << ", x = " << x;
                }
            }
        };

        const bool new_length = std::find(seen_lengths.begin(), seen_lengths.end(), in_x) == seen_lengths.end();
        seen_lengths.push_back(in_x);
        ASSERT_NO_FATAL_FAILURE(run(new_length));
        if (new_length) {
            net.get_program()->get_compilation_context().wait_all();
            ASSERT_NO_FATAL_FAILURE(run(false));
        }
    }
}

// The model cache stores neither kernel params nor the dispatch callback: the impl restores the callback on load and rebuilds the
// params on its first run.
TEST(resample_gpu_dynamic, shape_agnostic_nearest_2d_fsv16_f32_cached) {
    tests::random_generator rg(GET_SUITE_NAME);
    test_resample_dynamic_vs_static({InterpMode::NEAREST, CalcMode::SCALES, CoordMode::ASYMMETRIC, NearestMode::FLOOR, {}, {2.f, 3.f}, {2, 3},
                                     data_types::f32, format::b_fs_yx_fsv16, {1, 24, -1, -1}, shapes_2d, true, impl_types::any, true}, rg);
}

TEST(resample_gpu_dynamic, shape_agnostic_linear_pytorch_half_pixel_1d_bfyx_f32_cached) {
    tests::random_generator rg(GET_SUITE_NAME);
    test_resample_dynamic_vs_static({InterpMode::LINEAR, CalcMode::SCALES, CoordMode::PYTORCH_HALF_PIXEL, NearestMode::FLOOR, {}, {5.f}, {2},
                                     data_types::f32, format::bfyx, {1, 16, -1}, shapes_1d, true, impl_types::any, true}, rg);
}

// Cases the shape-agnostic kernel cannot serve must keep the per-shape static impl (and stay correct).
TEST(resample_gpu_dynamic, sizes_mode_uses_static_impl) {
    tests::random_generator rg(GET_SUITE_NAME);
    test_resample_dynamic_vs_static({InterpMode::NEAREST, CalcMode::SIZES, CoordMode::ASYMMETRIC, NearestMode::FLOOR, {20}, {}, {2},
                                     data_types::f32, format::bfyx, {1, 16, -1}, shapes_1d, false}, rg);
}

// A forced impl type skips the validator, so the dynamic factory gets the node and must not cache a kernel built for the first shape.
TEST(resample_gpu_dynamic, sizes_mode_forced_ocl_uses_static_impl) {
    tests::random_generator rg(GET_SUITE_NAME);
    test_resample_dynamic_vs_static({InterpMode::NEAREST, CalcMode::SIZES, CoordMode::ASYMMETRIC, NearestMode::FLOOR, {20}, {}, {2},
                                     data_types::f32, format::bfyx, {1, 16, -1}, shapes_1d, false, impl_types::ocl}, rg);
}

TEST(resample_gpu_dynamic, linear_onnx_uses_static_impl) {
    tests::random_generator rg(GET_SUITE_NAME);
    test_resample_dynamic_vs_static({InterpMode::LINEAR_ONNX, CalcMode::SCALES, CoordMode::HALF_PIXEL, NearestMode::FLOOR, {}, {2.f, 2.f}, {2, 3},
                                     data_types::f32, format::bfyx, {1, 24, -1, -1}, shapes_2d, false}, rg);
}

TEST(resample_gpu_dynamic, feature_axis_uses_static_impl) {
    tests::random_generator rg(GET_SUITE_NAME);
    test_resample_dynamic_vs_static({InterpMode::NEAREST, CalcMode::SCALES, CoordMode::ASYMMETRIC, NearestMode::FLOOR, {}, {2.f, 2.f}, {1, 2},
                                     data_types::f32, format::bfyx, {1, 16, -1}, shapes_1d, false}, rg);
}
