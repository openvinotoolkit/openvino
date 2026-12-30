// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "test_utils.h"

#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/tile.hpp>
#include "tile_inst.h"

#include <iostream>

using namespace cldnn;
using namespace ::tests;

template<typename data_t>
void tile_ref(const memory::ptr input, memory::ptr output, int64_t axis, int num_tiles) {
    auto get_sizes = [](const layout& l, int64_t axis, size_t rank) -> std::pair<int, int> {
        switch (axis) {
            case 0: return std::make_pair(1, l.batch() * l.feature() * l.spatial(2) * l.spatial(1) * l.spatial(0));
            case 1: return std::make_pair(l.batch(), l.feature() * l.spatial(2) * l.spatial(1) * l.spatial(0));
            case 2:
                if (rank > 4)
                    return std::make_pair(l.batch() * l.feature(), l.spatial(2) * l.spatial(1) * l.spatial(0));
                else
                    return std::make_pair(l.batch() * l.feature() * l.spatial(2), l.spatial(1) * l.spatial(0));
            case 3:
                if (rank > 4)
                    return std::make_pair(l.batch() * l.feature() * l.spatial(2), l.spatial(1) * l.spatial(0));
                else
                    return std::make_pair(l.batch() * l.feature() * l.spatial(2) * l.spatial(1), l.spatial(0));
            case 4: return std::make_pair(l.batch() * l.feature() * l.spatial(2) * l.spatial(1), l.spatial(0));
            default: throw std::invalid_argument("Invalid axis(" + std::to_string(static_cast<int>(axis)) + ") in tile ref version");
        }
    };

    cldnn::mem_lock<data_t> src(input, get_test_stream());
    cldnn::mem_lock<data_t> dst(output, get_test_stream());

    const data_t* psrc = src.data();
    data_t* pdst = dst.data();

    auto sizes = get_sizes(input->get_layout(), axis, input->get_layout().get_rank());
    int outer_dim = sizes.first;
    int inner_dim = sizes.second;

    for (int i = 0; i < outer_dim; i++) {
        for (int t = 0; t < num_tiles; t++) {
            for (int j = 0; j < inner_dim; j++) {
                pdst[j] = psrc[j];
            }
            pdst += inner_dim;
        }
        psrc += inner_dim;
    }
}

class tile_gpu: public ::testing::Test {
public:
    void test_basic_in1x2x2x2_axis_b(bool is_caching_test, impl_types impl_type = impl_types::any) {
        auto& engine = get_test_engine();

        auto input = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 2, 2, 2 } });
        auto output_ref = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 2, 2, 2 } });

        topology topology;
        topology.add(input_layout("input", input->get_layout()));
        topology.add(tile("tile", input_info("input"), std::vector<int64_t>{ 2, 1, 1, 1 }));

        std::vector<float> input_vec = { 1.f, 0.f, 5.f, 1.5f,
                                        2.f, 0.f, 6.f, 5.2f };
        set_values(input, input_vec);
        tile_ref<float>(input, output_ref, 0, 2);

        auto config = get_test_default_config(engine);
        if (impl_type != impl_types::any)
            config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"tile", {format::bfyx, "", impl_types::cpu}} }));

        cldnn::network::ptr network = get_network(engine, topology, config, get_test_stream_ptr(), is_caching_test);
        network->set_input_data("input", input);

        auto outputs = network->execute();

        auto output = outputs.at("tile").get_memory();
        cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());
        cldnn::mem_lock<float> output_ref_ptr(output_ref, get_test_stream());

        for (unsigned int i = 0; i < output_ref->count(); ++i) {
            ASSERT_EQ(output_ptr[i], output_ref_ptr[i]) << "Index=" << i;
        }
    }

    void test_basic_in1x2x2x2_axis_f(bool is_caching_test, impl_types impl_type = impl_types::any) {
        auto& engine = get_test_engine();

        auto input = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 2, 2, 2 } });
        auto output_ref = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 4, 2, 2 } });

        topology topology;
        topology.add(input_layout("input", input->get_layout()));
        topology.add(tile("tile", input_info("input"), std::vector<int64_t>{ 1, 2, 1, 1 }));

        std::vector<float> input_vec = { 1.f, 0.f,
                                        5.f, 1.5f,

                                        2.f, 0.f,
                                        6.f, 5.2f };
        set_values(input, input_vec);
        tile_ref<float>(input, output_ref, 1, 2);

        auto config = get_test_default_config(engine);
        if (impl_type != impl_types::any)
            config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"tile", {format::bfyx, "", impl_types::cpu}} }));

        cldnn::network::ptr network = get_network(engine, topology, config, get_test_stream_ptr(), is_caching_test);
        network->set_input_data("input", input);

        auto outputs = network->execute();

        auto output = outputs.at("tile").get_memory();
        cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());
        cldnn::mem_lock<float> output_ref_ptr(output_ref, get_test_stream());

        for (unsigned int i = 0; i < output_ref->count(); ++i) {
            ASSERT_EQ(output_ptr[i], output_ref_ptr[i]) << "Index=" << i;
        }
    }

    void test_basic_in1x2x2x2_axis_y(bool is_caching_test, impl_types impl_type = impl_types::any) {
        auto& engine = get_test_engine();

        auto input = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 2, 3, 4 } });
        auto output_ref = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 2, 3, 8 } });

        topology topology;
        topology.add(input_layout("input", input->get_layout()));
        topology.add(tile("tile", input_info("input"), std::vector<int64_t>{ 1, 1, 2, 1 }));

        std::vector<float> input_vec = { 0.f, 1.f, 2.f,
                                        3.f, 4.f, 5.f,
                                        6.f, 7.f, 8.f,
                                        9.f, 10.f, 11.f,

                                        12.f, 13.f, 14.f,
                                        15.f, 16.f, 17.f,
                                        18.f, 19.f, 20.f,
                                        21.f, 22.f, 23.f };
        set_values(input, input_vec);
        tile_ref<float>(input, output_ref, 2, 2);

        auto config = get_test_default_config(engine);
        if (impl_type != impl_types::any)
            config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"tile", {format::bfyx, "", impl_types::cpu}} }));

        cldnn::network::ptr network = get_network(engine, topology, get_test_default_config(engine), get_test_stream_ptr(), is_caching_test);
        network->set_input_data("input", input);

        auto outputs = network->execute();

        auto output = outputs.at("tile").get_memory();
        cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());
        cldnn::mem_lock<float> output_ref_ptr(output_ref, get_test_stream());

        for (unsigned int i = 0; i < output_ref->count(); ++i) {
            ASSERT_EQ(output_ptr[i], output_ref_ptr[i]) << "Index=" << i;
        }
    }

    void test_basic_in1x2x2x2_axis_x(bool is_caching_test, impl_types impl_type = impl_types::any) {
        auto& engine = get_test_engine();

        auto input = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 2, 2, 2 } });
        auto output_ref = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 2, 4, 2 } });

        topology topology;
        topology.add(input_layout("input", input->get_layout()));
        topology.add(tile("tile", input_info("input"), std::vector<int64_t>{ 1, 1, 1, 2 }));

        std::vector<float> input_vec = { 0.f, 1.f,
                                        2.f, 3.f,

                                        4.f, 5.f,
                                        6.f, 7.f };
        set_values(input, input_vec);
        tile_ref<float>(input, output_ref, 3, 2);

        auto config = get_test_default_config(engine);
        if (impl_type != impl_types::any)
            config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"tile", {format::bfyx, "", impl_types::cpu}} }));

        cldnn::network::ptr network = get_network(engine, topology, config, get_test_stream_ptr(), is_caching_test);
        network->set_input_data("input", input);

        auto outputs = network->execute();

        auto output = outputs.at("tile").get_memory();
        cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());
        cldnn::mem_lock<float> output_ref_ptr(output_ref, get_test_stream());

        for (unsigned int i = 0; i < output_ref->count(); ++i) {
            ASSERT_EQ(output_ptr[i], output_ref_ptr[i]) << "Index=" << i;
        }
    }

    void test_basic_in1x2x2x2_axis_x_dense(bool is_caching_test, impl_types impl_type = impl_types::any) {
        auto& engine = get_test_engine();

        auto input = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 2, 1, 2 } });
        auto output_ref = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 2, 4, 2 } });

        topology topology;
        topology.add(input_layout("input", input->get_layout()));
        topology.add(tile("tile", input_info("input"), std::vector<int64_t>{ 1, 1, 1, 4 }));

        std::vector<float> input_vec = { 1.f, 0.f, 5.f, 1.5f };
        set_values(input, input_vec);
        tile_ref<float>(input, output_ref, 3, 4);

        auto config = get_test_default_config(engine);
        if (impl_type != impl_types::any)
            config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"tile", {format::bfyx, "", impl_types::cpu}} }));

        cldnn::network::ptr network = get_network(engine, topology, config, get_test_stream_ptr(), is_caching_test);
        network->set_input_data("input", input);

        auto outputs = network->execute();

        auto output = outputs.at("tile").get_memory();
        cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());
        cldnn::mem_lock<float> output_ref_ptr(output_ref, get_test_stream());

        for (unsigned int i = 0; i < output_ref->count(); ++i) {
            ASSERT_EQ(output_ptr[i], output_ref_ptr[i]) << "Index=" << i;
        }
    }

    void test_basic_in1x2x2x2_axis_z(bool is_caching_test, impl_types impl_type = impl_types::any) {
        auto& engine = get_test_engine();

        auto input = engine.allocate_memory({ data_types::f32, format::bfzyx,{ 1, 2, 2, 2, 2 } });
        auto output_ref = engine.allocate_memory({ data_types::f32, format::bfzyx,{ 1, 2, 2, 2, 4 } });

        topology topology;
        topology.add(input_layout("input", input->get_layout()));
        topology.add(tile("tile", input_info("input"), std::vector<int64_t>{ 1, 1, 2, 1, 1 }));

        std::vector<float> input_vec = {
            1.f, 0.f,
            5.f, 1.5f,
            2.f, 0.f,
            6.f, 5.2f,
            1.f, 0.f,
            5.f, 1.5f,
            2.f, 0.f,
            6.f, 5.2f
        };
        set_values(input, input_vec);
        tile_ref<float>(input, output_ref, 2, 2);

        auto config = get_test_default_config(engine);
        if (impl_type != impl_types::any)
            config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"tile", {format::bfzyx, "", impl_types::cpu}} }));

        cldnn::network::ptr network = get_network(engine, topology, config, get_test_stream_ptr(), is_caching_test);
        network->set_input_data("input", input);

        auto outputs = network->execute();

        auto output = outputs.at("tile").get_memory();
        cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());
        cldnn::mem_lock<float> output_ref_ptr(output_ref, get_test_stream());

        for (unsigned int i = 0; i < output_ref->count(); ++i) {
            ASSERT_EQ(output_ptr[i], output_ref_ptr[i]) << "Index=" << i;
        }
    }

    void test_dynamic_1x2x2x2_axis_f(impl_types impl_type = impl_types::any) {
        auto& engine = get_test_engine();

        ov::Shape input_shape = { 1, 2, 2, 2 };
        auto input_dyn_layout = layout{ ov::PartialShape::dynamic(input_shape.size()), data_types::f32, format::bfyx };
        auto input = engine.allocate_memory({ input_shape, data_types::f32, format::bfyx });

        set_values(input, { 1.f, 0.f,
                            5.f, 1.5f,
                            2.f, 0.f,
                            6.f, 5.2f });

        topology topology;
        topology.add(input_layout("input", input_dyn_layout));
        topology.add(tile("tile", input_info("input"), std::vector<int64_t>{ 1, 2, 1, 1 }));

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        if (impl_type != impl_types::any)
            config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"tile", {format::bfyx, "", impl_types::cpu}} }));

        network network(engine, topology, config);
        network.set_input_data("input", input);

        auto inst = network.get_primitive("tile");
        auto impl = inst->get_impl();
        ASSERT_TRUE(impl != nullptr);
        ASSERT_TRUE(impl->is_dynamic());

        auto outputs = network.execute();

        auto output = outputs.at("tile").get_memory();
        cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

        std::vector<float> ref_data = { 1.f, 0.f,
                                        5.f, 1.5f,
                                        2.f, 0.f,
                                        6.f, 5.2f,

                                        1.f, 0.f,
                                        5.f, 1.5f,
                                        2.f, 0.f,
                                        6.f, 5.2f };

        for (size_t i = 0; i < ref_data.size(); ++i) {
            ASSERT_EQ(output_ptr[i], ref_data[i]) << "Index=" << i;
        }
    }
};

TEST_F(tile_gpu, basic_in1x2x2x2_axis_b) {
    this->test_basic_in1x2x2x2_axis_b(false);
}

TEST_F(tile_gpu, basic_in1x2x2x2_axis_f) {
    this->test_basic_in1x2x2x2_axis_f(false);
}

TEST_F(tile_gpu, basic_in1x2x2x2_axis_y) {
    this->test_basic_in1x2x2x2_axis_y(false);
}

TEST_F(tile_gpu, basic_in1x2x2x2_axis_x) {
    this->test_basic_in1x2x2x2_axis_x(false);
}

TEST_F(tile_gpu, basic_in1x2x2x2_axis_x_dense) {
    this->test_basic_in1x2x2x2_axis_x_dense(false);
}

TEST_F(tile_gpu, basic_in1x2x2x2_axis_z) {
    this->test_basic_in1x2x2x2_axis_z(false);
}

TEST_F(tile_gpu, dynamic) {
    this->test_dynamic_1x2x2x2_axis_f();
}

class tile_gpu_byxf_test : public ::testing::TestWithParam<bool> {};

TEST_P(tile_gpu_byxf_test, axis_x) {
    auto& engine = get_test_engine();
    const bool is_dynamic = GetParam();
    const ov::PartialShape input_shape{1, 2, 2, 2};
    auto input = engine.allocate_memory({input_shape, data_types::f32, format::byxf});

    // Logical value at (b, f, y, x) is f*4 + y*2 + x; data below is in byxf memory order.
    set_values(input, {0.f, 4.f, 1.f, 5.f,
                       2.f, 6.f, 3.f, 7.f});

    const auto in_shape = is_dynamic ? ov::PartialShape::dynamic(4) : input_shape;
    topology topology;
    topology.add(input_layout("input", layout{in_shape, data_types::f32, format::byxf}));
    topology.add(tile("tile", input_info("input"), std::vector<int64_t>{1, 1, 1, 2}));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::force_implementations(
        ov::intel_gpu::ImplForcingMap{{"tile", {format::byxf, "", impl_types::ocl}}}));

    network network(engine, topology, config);
    network.set_input_data("input", input);

    auto inst = network.get_primitive("tile");
    ASSERT_EQ(inst->get_input_layout(0).format, format::byxf);
    ASSERT_NE(inst->get_impl(), nullptr);
    ASSERT_EQ(inst->get_impl()->is_dynamic(), is_dynamic);

    auto outputs = network.execute();
    auto output = outputs.at("tile").get_memory();
    ASSERT_EQ(output->get_layout().format, format::byxf);
    ASSERT_EQ(output->get_layout().get_partial_shape(), ov::PartialShape({1, 2, 2, 4}));

    // Output [1, 2, 2, 4] in byxf memory order: out(f, y, x) = in(f, y, x % 2).
    std::vector<float> ref_data = {0.f, 4.f, 1.f, 5.f, 0.f, 4.f, 1.f, 5.f,
                                   2.f, 6.f, 3.f, 7.f, 2.f, 6.f, 3.f, 7.f};

    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());
    ASSERT_EQ(output_ptr.size(), ref_data.size());
    for (size_t i = 0; i < ref_data.size(); ++i) {
        ASSERT_EQ(output_ptr[i], ref_data[i]) << "Index=" << i;
    }
}

INSTANTIATE_TEST_SUITE_P(tile_gpu,
                         tile_gpu_byxf_test,
                         ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool>& info) {
                             return info.param ? "dynamic" : "static";
                         });

TEST_F(tile_gpu, fbyx_in2x1x1x2_axis_y_legacy_shape_infer) {
    auto& engine = get_test_engine();
    auto input = engine.allocate_memory({ov::PartialShape{2, 1, 1, 2}, data_types::f32, format::fbyx});
    set_values(input, {1.f, 0.f, 5.f, 1.5f});

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(tile("tile", input_info("input"), std::vector<int64_t>{1, 1, 4, 1}));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(false));
    network network(engine, topology, config);
    network.set_input_data("input", input);

    auto outputs = network.execute();
    auto output = outputs.at("tile").get_memory();
    EXPECT_EQ(output->get_layout().get_partial_shape(), (ov::PartialShape{2, 1, 4, 2}));
    ASSERT_EQ(output->get_layout().format, format::bfyx);

    const std::vector<float> expected = {
        1.f, 0.f, 1.f, 0.f, 1.f, 0.f, 1.f, 0.f,
        5.f, 1.5f, 5.f, 1.5f, 5.f, 1.5f, 5.f, 1.5f
    };
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());
    ASSERT_EQ(output->count(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(output_ptr[i], expected[i]) << "Index=" << i;
    }
}

class tile_cpu_impl : public tile_gpu {};
TEST_F(tile_cpu_impl, basic_in1x2x2x2_axis_b) {
    this->test_basic_in1x2x2x2_axis_b(false, impl_types::cpu);
}

TEST_F(tile_cpu_impl, basic_in1x2x2x2_axis_f) {
    this->test_basic_in1x2x2x2_axis_f(false, impl_types::cpu);
}

TEST_F(tile_cpu_impl, basic_in1x2x2x2_axis_y) {
    this->test_basic_in1x2x2x2_axis_y(false, impl_types::cpu);
}

TEST_F(tile_cpu_impl, basic_in1x2x2x2_axis_x) {
    this->test_basic_in1x2x2x2_axis_x(false, impl_types::cpu);
}

TEST_F(tile_cpu_impl, basic_in1x2x2x2_axis_x_dense) {
    this->test_basic_in1x2x2x2_axis_x_dense(false, impl_types::cpu);
}

TEST_F(tile_cpu_impl, basic_in1x2x2x2_axis_z) {
    this->test_basic_in1x2x2x2_axis_z(false, impl_types::cpu);
}

TEST_F(tile_cpu_impl, dynamic) {
    this->test_dynamic_1x2x2x2_axis_f(impl_types::cpu);
}

TEST(tile_cpu_imp_test, disable_usm) {
    auto engine = create_test_engine(engine_types::ocl, runtime_types::ocl, false);

    auto input = engine->allocate_memory({ data_types::f32, format::bfzyx,{ 1, 2, 2, 2, 2 } });
    auto output_ref = engine->allocate_memory({ data_types::f32, format::bfzyx,{ 1, 2, 2, 2, 4 } });

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(tile("tile", input_info("input"), std::vector<int64_t>{ 1, 1, 2, 1, 1 }));

    std::vector<float> input_vec = {
        1.f, 0.f,
        5.f, 1.5f,
        2.f, 0.f,
        6.f, 5.2f,
        1.f, 0.f,
        5.f, 1.5f,
        2.f, 0.f,
        6.f, 5.2f
    };
    set_values(input, input_vec);
    tile_ref<float>(input, output_ref, 2, 2);

    auto config = get_test_default_config(*engine);
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"tile", {format::bfzyx, "", impl_types::cpu}} }));

    cldnn::network::ptr network = get_network(*engine, topology, config, get_test_stream_ptr(), false);
    network->set_input_data("input", input);

    auto outputs = network->execute();

    auto output = outputs.at("tile").get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());
    cldnn::mem_lock<float> output_ref_ptr(output_ref, get_test_stream());

    for (unsigned int i = 0; i < output_ref->count(); ++i) {
        ASSERT_EQ(output_ptr[i], output_ref_ptr[i]) << "Index=" << i;
    }
}

namespace {
template<typename T>
struct Params {
    tensor input_tensor;
    std::vector<T> inputs;
    std::vector<int64_t> repeats;
    tensor output_tensor;
    std::vector<T> outputs;
};

template<typename T>
using ParamsWithLayout = std::tuple<
    Params<T>,
    format::type,   // source (plain) layout - bfyx or bfzyx
    format::type    // target (blocked) layout
>;

const std::vector<format::type> layouts_2d = {
    format::bfyx,
    format::b_fs_yx_fsv16,
    format::b_fs_yx_fsv32,
    format::bs_fs_yx_bsv16_fsv16,
    format::bs_fs_yx_bsv32_fsv16,
    format::bs_fs_yx_bsv32_fsv32
};

const std::vector<format::type> layouts_3d = {
    format::bfzyx,
    format::b_fs_zyx_fsv16,
    format::b_fs_zyx_fsv32,
    format::bs_fs_zyx_bsv16_fsv32,
    format::bs_fs_zyx_bsv16_fsv16,
    format::bs_fs_zyx_bsv32_fsv32,
    format::bs_fs_zyx_bsv32_fsv16
};

template<typename T>
std::vector<T> getValues(const std::vector<float> &values) {
    std::vector<T> result(values.begin(), values.end());
    return result;
}

template<typename T>
std::vector<Params<T>> generateTileParams2D() {
    static const std::vector<Params<T>> result = {
        {
            tensor(1, 2, 2, 2),
            getValues<T>({
                             1.f, 0.f,
                             5.f, 1.5f,

                             2.f, 0.f,
                             6.f, 5.2f
                         }),
            {2, 1, 1, 1},
            tensor(2, 2, 2, 2),
            getValues<T>({
                             1.f, 0.f,
                             5.f, 1.5f,

                             2.f, 0.f,
                             6.f, 5.2f,
                         }),
        },
        {
            tensor(1, 2, 2, 2),
            getValues<T>({
                             1.f, 0.f,
                             5.f, 1.5f,

                             2.f, 0.f,
                             6.f, 5.2f
                         }),
            {1, 2, 1, 1},
            tensor(1, 4, 2, 2),
            getValues<T>({
                             1.f, 0.f,
                             5.f, 1.5f,

                             2.f, 0.f,
                             6.f, 5.2f,
                         }),
        },
        {
            tensor(1, 2, 2, 2),
            getValues<T>({
                             1.f, 0.f,
                             5.f, 1.5f,

                             2.f, 0.f,
                             6.f, 5.2f
                         }),
            {1, 1, 2, 1},
            tensor(1, 2, 2, 4),
            getValues<T>({
                             1.f, 0.f, 5.f, 1.5f,
                             1.f, 0.f, 5.f, 1.5f,

                             2.f, 0.f, 6.f, 5.2f,
                             2.f, 0.f, 6.f, 5.2f,
                         }),
        },
        {
            tensor(1, 2, 2, 2),
            getValues<T>({
                             1.f, 0.f,
                             5.f, 1.5f,

                             2.f, 0.f,
                             6.f, 5.2f
                         }),
            {1, 1, 1, 2},
            tensor(1, 2, 4, 2),
            getValues<T>({
                             1.f, 0.f,
                             1.f, 0.f,
                             5.f, 1.5f,
                             5.f, 1.5f,

                             2.f, 0.f,
                             2.f, 0.f,
                             6.f, 5.2f,
                             6.f, 5.2f,
                         }),
        },
        {
            tensor(1, 2, 1, 2),
            getValues<T>({1.f, 0.f, 5.f, 1.5f}),
            {1, 1, 1, 4},
            tensor(1, 2, 4, 2),
            getValues<T>({
                             1.f, 1.f, 1.f, 1.f,

                             0.f, 0.f, 0.f, 0.f,

                             5.f, 5.f, 5.f, 5.f,

                             1.5f, 1.5f, 1.5f, 1.5f,
                         }),
        },
    };
    return result;
}

template<typename T>
std::vector<Params<T>> generateTileParams3D() {
    static const std::vector<Params<T>> result = {
        {
            {
                tensor(1, 2, 2, 2, 2),
                getValues<T>({
                                 1.f, 0.f,
                                 5.f, 1.5f,
                                 2.f, 0.f,
                                 6.f, 5.2f,

                                 1.f, 0.f,
                                 5.f, 1.5f,
                                 2.f, 0.f,
                                 6.f, 5.2f
                             }),
                {2, 1, 1, 1, 1},
                tensor(2, 2, 2, 2, 2),
                getValues<T>({
                                 1.f, 0.f,
                                 5.f, 1.5f,
                                 2.f, 0.f,
                                 6.f, 5.2f,

                                 1.f, 0.f,
                                 5.f, 1.5f,
                                 2.f, 0.f,
                                 6.f, 5.2f,
                             }),
            },
            {
                tensor(1, 2, 2, 2, 2),
                getValues<T>({
                                 1.f, 0.f,
                                 5.f, 1.5f,
                                 2.f, 0.f,
                                 6.f, 5.2f,

                                 1.f, 0.f,
                                 5.f, 1.5f,
                                 2.f, 0.f,
                                 6.f, 5.2f
                             }),
                {1, 2, 1, 1, 1},
                tensor(1, 4, 2, 2, 2),
                getValues<T>({
                                 1.f, 0.f,
                                 5.f, 1.5f,
                                 2.f, 0.f,
                                 6.f, 5.2f,

                                 1.f, 0.f,
                                 5.f, 1.5f,
                                 2.f, 0.f,
                                 6.f, 5.2f,
                             }),
            },
            {
                tensor(1, 2, 2, 2, 2),
                getValues<T>({
                                 1.f, 0.f,
                                 5.f, 1.5f,
                                 2.f, 0.f,
                                 6.f, 5.2f,

                                 1.f, 0.f,
                                 5.f, 1.5f,
                                 2.f, 0.f,
                                 6.f, 5.2f
                             }),
                {1, 1, 1, 1, 2},
                tensor(1, 2, 4, 2, 2),
                getValues<T>({
                                 1.f, 0.f,
                                 1.f, 0.f,
                                 5.f, 1.5f,
                                 5.f, 1.5f,
                                 2.f, 0.f,
                                 2.f, 0.f,
                                 6.f, 5.2f,
                                 6.f, 5.2f,

                                 1.f, 0.f,
                                 1.f, 0.f,
                                 5.f, 1.5f,
                                 5.f, 1.5f,
                                 2.f, 0.f,
                                 2.f, 0.f,
                                 6.f, 5.2f,
                                 6.f, 5.2f,
                             }),
            },
            {
                tensor(1, 2, 2, 2, 2),
                getValues<T>({
                                 1.f, 0.f,
                                 5.f, 1.5f,
                                 2.f, 0.f,
                                 6.f, 5.2f,

                                 1.f, 0.f,
                                 5.f, 1.5f,
                                 2.f, 0.f,
                                 6.f, 5.2f
                             }),
                {1, 1, 1, 2, 1},
                tensor(1, 2, 2, 4, 2),
                getValues<T>({
                                 1.f, 0.f, 5.f, 1.5f,
                                 1.f, 0.f, 5.f, 1.5f,
                                 2.f, 0.f, 6.f, 5.2f,
                                 2.f, 0.f, 6.f, 5.2f,

                                 1.f, 0.f, 5.f, 1.5f,
                                 1.f, 0.f, 5.f, 1.5f,
                                 2.f, 0.f, 6.f, 5.2f,
                                 2.f, 0.f, 6.f, 5.2f,
                             }),
            },
            {
                tensor(1, 2, 2, 2, 2),
                getValues<T>({
                                 1.f, 0.f,
                                 5.f, 1.5f,
                                 2.f, 0.f,
                                 6.f, 5.2f,

                                 1.f, 0.f,
                                 5.f, 1.5f,
                                 2.f, 0.f,
                                 6.f, 5.2f
                             }),
                {1, 1, 2, 1, 1},
                tensor(1, 2, 2, 2, 4),
                getValues<T>({
                                 1.f, 0.f, 5.f, 1.5f, 2.f, 0.f, 6.f, 5.2f,
                                 1.f, 0.f, 5.f, 1.5f, 2.f, 0.f, 6.f, 5.2f,

                                 1.f, 0.f, 5.f, 1.5f, 2.f, 0.f, 6.f, 5.2f,
                                 1.f, 0.f, 5.f, 1.5f, 2.f, 0.f, 6.f, 5.2f,
                             }),
            },
        }
    };
    return result;
}

struct PrintToStringParamName {
    template<class T>
    std::string operator()(const testing::TestParamInfo<ParamsWithLayout<T> > &param) {
        std::stringstream buf;

        const auto& [p, plain_layout, target_layout] = param.param;
        buf << " input tensor " << p.input_tensor.to_string()
            << " output tensor " << p.output_tensor.to_string()
            << " plain layout " << plain_layout
            << " target layout " << target_layout;
        return buf.str();
    }
};
};

template<typename T>
struct tile_test
    : public ::testing::TestWithParam<ParamsWithLayout<T> > {
public:
    void test(bool is_caching_test) {
        const auto data_type = ov::element::from<T>();

        const auto& [params, plain_layout, target_layout] = this->GetParam();

        const bool need_reorder = target_layout != plain_layout;

        auto &engine = get_test_engine();

        auto input = engine.allocate_memory({data_type, plain_layout, params.input_tensor});

        set_values(input, params.inputs);

        const std::string input_data_id = "input_id";
        topology topology;
        topology.add(input_layout(input_data_id, input->get_layout()));

        std::string input_id = input_data_id;
        if (need_reorder) {
            const std::string reorder_input_id = input_data_id + "_reordered";
            topology.add(reorder(reorder_input_id, input_info(input_data_id), target_layout, data_type));
            input_id = reorder_input_id;
        }

        const std::string result_data_id = "result_id";
        topology.add(tile(result_data_id, input_info(input_id), params.repeats));

        std::string result_id = result_data_id;
        if (need_reorder) {
            const primitive_id reorder_result_id = result_data_id + "_reordered";
            topology.add(reorder(reorder_result_id, input_info(result_data_id), plain_layout, data_type));
            result_id = reorder_result_id;
        }

        cldnn::network::ptr network = get_network(engine, topology, get_test_default_config(engine), get_test_stream_ptr(), is_caching_test);

        network->set_input_data(input_data_id, input);

        auto result = network->execute();

        auto out_mem = result.at(result_id).get_memory();
        cldnn::mem_lock<T, mem_lock_type::read> out_ptr(out_mem, get_test_stream());

        ASSERT_EQ(params.output_tensor.count(), out_ptr.size());

        for (size_t i = 0; i < params.outputs.size(); ++i) {
            ASSERT_NEAR(params.outputs[i], out_ptr[i], 0.005) << "at i = " << i;
        }
    }
};

using tile_test_f32 = tile_test<float>;
using tile_test_f16 = tile_test<ov::float16>;
using tile_test_bf16 = tile_test<ov::bfloat16>;

TEST_P(tile_test_f32, test_case) {
    ASSERT_NO_FATAL_FAILURE(test(false));
}

TEST_P(tile_test_f16, test_case) {
    ASSERT_NO_FATAL_FAILURE(test(false));
}

TEST_P(tile_test_bf16, test_case) {
    ASSERT_NO_FATAL_FAILURE(test(false));
}

// The tile kernel is dtype-generic and f32 runs the full parameter grid. For f16/bf16 only the dtype-dependent
// parts matter (JIT type and the reorders to/from blocked layouts), so the first and the last repeat sets are
// run on every layout.
template<typename T>
std::vector<Params<T>> firstAndLastTileParam(const std::vector<Params<T>>& all) {
    return {all.front(), all.back()};
}

INSTANTIATE_TEST_SUITE_P(tile_gpu_2D,
                         tile_test_f32,
                         ::testing::Combine(
                             ::testing::ValuesIn(generateTileParams2D<float>()),
                             ::testing::Values(format::bfyx),
                             ::testing::ValuesIn(layouts_2d)),
                         PrintToStringParamName());

INSTANTIATE_TEST_SUITE_P(tile_gpu_2D,
                         tile_test_f16,
                         ::testing::Combine(
                             ::testing::ValuesIn(firstAndLastTileParam<ov::float16>(generateTileParams2D<ov::float16>())),
                             ::testing::Values(format::bfyx),
                             ::testing::ValuesIn(layouts_2d)),
                         PrintToStringParamName());

INSTANTIATE_TEST_SUITE_P(tile_gpu_2D,
                         tile_test_bf16,
                         ::testing::Combine(
                             ::testing::ValuesIn(firstAndLastTileParam<ov::bfloat16>(generateTileParams2D<ov::bfloat16>())),
                             ::testing::Values(format::bfyx),
                             ::testing::ValuesIn(layouts_2d)),
                         PrintToStringParamName());

INSTANTIATE_TEST_SUITE_P(tile_gpu_3D,
                         tile_test_f32,
                         ::testing::Combine(
                             ::testing::ValuesIn(generateTileParams3D<float>()),
                             ::testing::Values(format::bfzyx),
                             ::testing::ValuesIn(layouts_3d)),
                         PrintToStringParamName());

INSTANTIATE_TEST_SUITE_P(tile_gpu_3D,
                         tile_test_f16,
                         ::testing::Combine(
                             ::testing::ValuesIn(firstAndLastTileParam<ov::float16>(generateTileParams3D<ov::float16>())),
                             ::testing::Values(format::bfzyx),
                             ::testing::ValuesIn(layouts_3d)),
                         PrintToStringParamName());

INSTANTIATE_TEST_SUITE_P(tile_gpu_3D,
                         tile_test_bf16,
                         ::testing::Combine(
                             ::testing::ValuesIn(firstAndLastTileParam<ov::bfloat16>(generateTileParams3D<ov::bfloat16>())),
                             ::testing::Values(format::bfzyx),
                             ::testing::ValuesIn(layouts_3d)),
                         PrintToStringParamName());

#ifdef RUN_ALL_MODEL_CACHING_TESTS
TEST_F(tile_gpu, basic_in1x2x2x2_axis_b_cached) {
    this->test_basic_in1x2x2x2_axis_b(true);
}

TEST_F(tile_gpu, basic_in1x2x2x2_axis_f_cached) {
    this->test_basic_in1x2x2x2_axis_f(true);
}

TEST_F(tile_gpu, basic_in1x2x2x2_axis_y_cached) {
    this->test_basic_in1x2x2x2_axis_y(true);
}

TEST_F(tile_gpu, basic_in1x2x2x2_axis_x_cached) {
    this->test_basic_in1x2x2x2_axis_x(true);
}

TEST_F(tile_gpu, basic_in1x2x2x2_axis_x_dense_cached) {
    this->test_basic_in1x2x2x2_axis_x_dense(true);
}

// Model export/import does not depend on the tiled axis, so the cached variants run a single
// parameter set per (dtype, layout) instead of the full grid.
struct tile_test_f32_cached : tile_test<float> {};
struct tile_test_f16_cached : tile_test<ov::float16> {};
struct tile_test_bf16_cached : tile_test<ov::bfloat16> {};

template<typename T>
std::vector<Params<T>> firstTileParam(const std::vector<Params<T>>& all) {
    return {all.front()};
}

TEST_P(tile_test_f32_cached, test_case) {
    ASSERT_NO_FATAL_FAILURE(test(true));
}

TEST_P(tile_test_f16_cached, test_case) {
    ASSERT_NO_FATAL_FAILURE(test(true));
}

TEST_P(tile_test_bf16_cached, test_case) {
    ASSERT_NO_FATAL_FAILURE(test(true));
}

#define TILE_CACHED_INSTANTIATE(SUITE, FIXTURE, T, DIM, FMT, LAYOUTS)                      \
    INSTANTIATE_TEST_SUITE_P(SUITE, FIXTURE,                                              \
                             ::testing::Combine(                                          \
                                 ::testing::ValuesIn(firstTileParam<T>(generateTileParams##DIM<T>())), \
                                 ::testing::Values(FMT),                                  \
                                 ::testing::ValuesIn(LAYOUTS)),                           \
                             PrintToStringParamName())

TILE_CACHED_INSTANTIATE(tile_gpu_2D, tile_test_f32_cached, float, 2D, format::bfyx, layouts_2d);
TILE_CACHED_INSTANTIATE(tile_gpu_2D, tile_test_f16_cached, ov::float16, 2D, format::bfyx, layouts_2d);
TILE_CACHED_INSTANTIATE(tile_gpu_2D, tile_test_bf16_cached, ov::bfloat16, 2D, format::bfyx, layouts_2d);
TILE_CACHED_INSTANTIATE(tile_gpu_3D, tile_test_f32_cached, float, 3D, format::bfzyx, layouts_3d);
TILE_CACHED_INSTANTIATE(tile_gpu_3D, tile_test_f16_cached, ov::float16, 3D, format::bfzyx, layouts_3d);
TILE_CACHED_INSTANTIATE(tile_gpu_3D, tile_test_bf16_cached, ov::bfloat16, 3D, format::bfzyx, layouts_3d);
#undef TILE_CACHED_INSTANTIATE
#endif
TEST_F(tile_gpu, basic_in1x2x2x2_axis_z_cached) {
    this->test_basic_in1x2x2x2_axis_z(true);
}
