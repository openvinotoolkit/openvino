// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "test_utils.h"
#include "random_generator.hpp"

#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/gemm.hpp>
#include <intel_gpu/primitives/grouped_matmul.hpp>
#include <intel_gpu/primitives/crop.hpp>
#include <intel_gpu/primitives/reorder.hpp>
#include "openvino/reference/matmul.hpp"
#include "openvino/reference/transpose.hpp"
#include "openvino/reference/reshape.hpp"
#include "openvino/reference/grouped_matmul.hpp"

 #include <numeric>

#include "intel_gpu/runtime/compilation_context.hpp"
#include "intel_gpu/runtime/device.hpp"
#include "gemm_inst.h"
#include "permute_inst.h"
#include "layout_optimizer.h"

#ifdef ENABLE_ONEDNN_FOR_GPU
#include "graph/impls/onednn/gemm_onednn.hpp"
#include "graph/impls/onednn/primitive_onednn_base.h"
#endif

#include <cstddef>
#include <algorithm>
#include <functional>
#include <limits>
#include <vector>

using namespace cldnn;
using namespace ::tests;

namespace  {

const std::vector<cldnn::format> f_blocked_4d_formats = {
    format::b_fs_yx_fsv16,
    format::b_fs_yx_fsv32,
};

const std::vector<cldnn::format> f_blocked_5d_formats = {
    format::b_fs_zyx_fsv16,
    format::b_fs_zyx_fsv32,
};

const std::vector<cldnn::format> b_blocked_4d_formats = {
    format::bs_fs_yx_bsv16_fsv16,
    format::bs_fs_yx_bsv32_fsv16,
    format::bs_fs_yx_bsv32_fsv32,
};

const std::vector<cldnn::format> b_blocked_5d_formats = {
    format::bs_fs_zyx_bsv16_fsv32,
    format::bs_fs_zyx_bsv16_fsv16,
    format::bs_fs_zyx_bsv32_fsv32,
    format::bs_fs_zyx_bsv32_fsv16,
};

// TODO: uncomment in scope of CVS-85940
const std::vector<cldnn::format> planar_formats = {
    format::bfyx,
    /*
    format::bfzyx,
    format::bfwzyx,
     */
};


const std::vector<data_types> float_types = {
    data_types::f16, data_types::f32 };

const std::vector<data_types> all_types = {
    data_types::f16, data_types::f32 , data_types::i8, data_types::u8, data_types::i32
};

typedef std::tuple<
std::vector<std::vector<ov::Dimension::value_type>>,
std::vector<std::vector<float>>,
format,
data_types,
std::vector<float>,
bool,
bool,
float,
float
>
GemmParams;

class GemmGPUTest : public ::testing::TestWithParam<GemmParams> {
protected:
    std::vector<std::vector<float>> input_data;
    std::vector<float> out_data;
    std::vector<std::vector<ov::Dimension::value_type>> shapes;
    format fmt{format::bfyx};
    data_types type;
    bool transpose_input0;
    bool transpose_input1;
    float alpha;
    float beta;

    virtual void fill_gemm_params() {
        GemmParams params = testing::TestWithParam<GemmParams>::GetParam();
        std::tie(shapes, input_data, fmt, type, out_data, transpose_input0,
                 transpose_input1, alpha, beta) = params;
    }

    virtual void process_program(program::ptr) {
    }

public:
    virtual ~GemmGPUTest() {}
    void test(bool is_caching_test = false) {

        fill_gemm_params();

        topology tp;

        std::vector<std::pair<primitive_id, memory_ptr>> network_inputs;
        std::vector<input_info> gemm_inputs;

        auto &engine = get_test_engine();
        for (size_t i = 0; i < shapes.size(); ++i) {
            tensor t{shapes[i]};
            layout l{data_types::f32, format::bfyx, t};
            auto input = engine.allocate_memory(l);
            set_values(input, input_data[i]);
            primitive_id prim_id = std::string("input") + std::to_string(i);
            network_inputs.emplace_back(prim_id, input);

            primitive_id prim_id_reordered = prim_id + "_reordered";
            // tp.add(data(prim_id, input));
            tp.add(input_layout(prim_id, input->get_layout()));
            tp.add(reorder(prim_id_reordered, prim_id, fmt, type));
            gemm_inputs.push_back(input_info(prim_id_reordered));
        }

        auto g = gemm("gemm_output", gemm_inputs, type, transpose_input0, transpose_input1, alpha, beta);
        tp.add(g);
        tp.add(reorder("output", input_info("gemm_output"), format::bfyx, data_types::f32));

        cldnn::network::ptr network;
        if (is_caching_test) {
            membuf mem_buf;
            {
                std::ostream out_mem(&mem_buf);
                BinaryOutputBuffer ob = BinaryOutputBuffer(out_mem);
                ob.set_stream(get_test_stream_ptr().get());
                program::build_program(engine, tp, get_test_default_config(engine))->save(ob);
            }
            {
                std::istream in_mem(&mem_buf);
                BinaryInputBuffer ib = BinaryInputBuffer(in_mem, engine);
                auto imported_prog = std::make_shared<cldnn::program>(engine, get_test_default_config(engine));
                imported_prog->load(ib);
                network = std::make_shared<cldnn::network>(imported_prog);
            }
        } else {
            network = std::make_shared<cldnn::network>(engine, tp, get_test_default_config(engine));
        }
        process_program(network->get_program());

        for (auto &input : network_inputs) {
            network->set_input_data(input.first, input.second);
        }
        auto outputs = network->execute();
        auto output = outputs.at("output").get_memory();
        cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

        ASSERT_EQ(output_ptr.size(), out_data.size());
        const auto abs_error = type == data_types::f16 ? 0.1 : 0.0001;
        for (uint32_t i = 0; i < out_data.size(); ++i) {
            ASSERT_NEAR(output_ptr[i], out_data[i], abs_error);
        }
    }
};

class GemmGPUTestRandom : public GemmGPUTest {

    ov::Shape input0_shape;
    ov::Shape input1_shape;
    ov::Shape output_shape;

    tests::random_generator rg;

    void SetUp() override {
        rg.set_seed(GET_SUITE_NAME);
    }

    void generated_inputs() {
        for (size_t i = 0; i < shapes.size(); ++i) {
            size_t size = ov::shape_size(shapes[i]);
            input_data[i] = rg.generate_random_1d<float>(size, -1, 1, 10);
        }
    }

    void process_program(program::ptr p) override {
        std::vector<program_node*>& prog_nodes = p->get_outputs();
        auto inputs = p->get_inputs();
        auto input_it = inputs.begin();
        input0_shape = (*input_it)->get_output_layout().get_shape();
        ++input_it;
        input1_shape = (*input_it)->get_output_layout().get_shape();
        layout output_layout = prog_nodes[0]->get_output_layout();
        output_shape = output_layout.get_shape();
        out_data.resize(ov::shape_size(output_shape));
        calculate_output_data();
    }

    void calculate_output_data() {
        ov::reference::matmul<float>(input_data[0].data(),
                                     input_data[1].data(),
                                     out_data.data(),
                                     input0_shape,
                                     input1_shape,
                                     output_shape,
                                     transpose_input0,
                                     transpose_input1);
    }

protected:

    void fill_gemm_params() override {
        GemmGPUTest::fill_gemm_params();
        // this class support only simple gemm case: 2 inputs, alpha eq 1.f and beta eq 0.f
        ASSERT_THAT(input_data.size(), 2ul);
        ASSERT_THAT(alpha, 1.f);
        ASSERT_THAT(beta, 0.f);
        generated_inputs();
    }

};

TEST_P(GemmGPUTest, basic) {
    ASSERT_NO_FATAL_FAILURE(test());
}

TEST_P(GemmGPUTestRandom, basic) {
    ASSERT_NO_FATAL_FAILURE(test());
}

INSTANTIATE_TEST_SUITE_P(
    GemmGPUTest_basic_t1, GemmGPUTestRandom,
    ::testing::Combine(
        ::testing::Values(std::vector<std::vector<ov::Dimension::value_type>>{{1, 1, 3, 4},
                                                                              {1, 1, 1, 4}}),
        ::testing::Values(std::vector<std::vector<float>>{{}, {}}),
        ::testing::ValuesIn(planar_formats), ::testing::ValuesIn(float_types),
        ::testing::Values(std::vector<float>{}),
        ::testing::Values(true), ::testing::Values(false),
        ::testing::Values(1.0f), ::testing::Values(0.0f)));

INSTANTIATE_TEST_SUITE_P(
    GemmGPUTest_basic_t2, GemmGPUTestRandom,
    ::testing::Combine(
        ::testing::Values(std::vector<std::vector<ov::Dimension::value_type>>{{1, 1, 4, 3},
                                                                              {1, 1, 4, 1}}),
        ::testing::Values(std::vector<std::vector<float>>{{}, {}}),
        ::testing::ValuesIn(planar_formats), ::testing::ValuesIn(float_types),
        ::testing::Values(std::vector<float>{}),
        ::testing::Values(false), ::testing::Values(true),
        ::testing::Values(1.0f), ::testing::Values(0.0f)));

class gemm_gpu_tests: public ::testing::Test {
public:
    void test_basic_bfyx_t2_inplace_crop_with_pad(bool is_caching_test) {
        auto& engine = get_test_engine();
        auto input = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 2, 4, 3 } });
        auto input2 = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 1, 4, 1 } });

        std::vector<float> input_data = {
            1.f, -2.f,  3.f, -4.f,
            5.f,  6.f, 1.f, 2.f,
            3.f, 3.f, 2.f, -1.f,

            1.f, -2.f,  3.f, -4.f,
            5.f,  6.f, 1.f, 2.f,
            3.f, 3.f, 2.f, -1.f,
        };

        std::vector<float> input_data2 = {
            2.f, 5.f, -4.f, -7.f,
        };
        set_values(input, input_data);
        set_values(input2, input_data2);

        std::vector<float> out_data = {
            8.f, 22.f, 20.f
        };

        topology topology;
        topology.add(
            input_layout("input", input->get_layout())
        );
        topology.add(
            input_layout("input2", input2->get_layout())
        );
        topology.add(
            crop("crop.1", input_info("input"), { 1, 1, 4, 3 }, { 0, 1, 0, 0 })
        );
        topology.add(
            gemm("output", { input_info("crop.1"), input_info("input2") }, data_types::f32, false, true)
        );

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(true));
        cldnn::network::ptr network = get_network(engine, topology, config, get_test_stream_ptr(), is_caching_test);
        network->set_input_data("input", input);
        network->set_input_data("input2", input2);
        auto outputs = network->execute();

        auto output = outputs.at("output").get_memory();
        cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

        ASSERT_EQ(output_ptr.size(), (uint32_t)3);
        for (uint32_t i = 0; i < out_data.size(); ++i) {
            ASSERT_FLOAT_EQ(output_ptr[i], out_data[i]);
        }
    }

    void test_dynamic(bool is_caching_test) {
        auto& engine = get_test_engine();
        ov::Shape in1_shape = { 1, 1, 3, 4 };
        ov::Shape in2_shape = { 1, 4 };
        auto in1_layout = layout{ov::PartialShape::dynamic(in1_shape.size()), data_types::f32, format::bfyx};
        auto in2_layout = layout{ov::PartialShape::dynamic(in2_shape.size()), data_types::f32, format::bfyx};
        auto input1 = engine.allocate_memory(layout{ov::PartialShape(in1_shape), data_types::f32, format::bfyx});
        auto input2 = engine.allocate_memory(layout{ov::PartialShape(in2_shape), data_types::f32, format::bfyx});

        std::vector<float> input1_data = {
            1.f, -2.f, 3.f, -4.f,
            5.f, 6.f, 1.f, 2.f,
            3.f, 3.f, 2.f, -1.f,
        };

        std::vector<float> input2_data = {
            2.f, 5.f, -4.f, -7.f,
        };
        set_values(input1, input1_data);
        set_values(input2, input2_data);

        std::vector<float> out_data = {
            8.f, 22.f, 20.f
        };

        topology topology;
        topology.add(input_layout("input1", in1_layout),
                    input_layout("input2", in2_layout),
                    gemm("gemm", { input_info("input1"), input_info("input2") }, data_types::f32, false, true, 1.0f, 0.0f, 4, 2)
        );

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(true));
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        network::ptr network = get_network(engine, topology, config, get_test_stream_ptr(), is_caching_test);
        network->set_input_data("input1", input1);
        network->set_input_data("input2", input2);

        auto inst = network->get_primitive("gemm");
        auto impl = inst->get_impl();
        ASSERT_TRUE(impl != nullptr);
        ASSERT_TRUE(impl->is_dynamic());

        auto outputs = network->execute();

        auto output = outputs.at("gemm").get_memory();
        cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

        ASSERT_EQ(output_ptr.size(), (uint32_t)3);
        for (uint32_t i = 0; i < out_data.size(); ++i) {
            ASSERT_FLOAT_EQ(output_ptr[i], out_data[i]);
        }
    }

    void test_dynamic_padding(bool is_caching_test, bool n_dim_only) {
        tests::random_generator rg;
        rg.set_seed(GET_SUITE_NAME);

        auto& engine = get_test_engine();

        const unsigned long BATCH_SIZE = 31;
        const unsigned long M_SIZE = 11;
        const unsigned long K_SIZE = 37;
        const unsigned long N_SIZE = 49;

        auto fill_mem = [&](cldnn::memory_ptr mem, std::vector<ov::float16>& data) {
            cldnn::mem_lock<ov::float16> mem_ptr(mem, get_test_stream());
            auto&& l = mem->get_layout();
            auto data_idx = 0;
            for (ov::Dimension::value_type b = 0; b < l.batch(); ++b) {
                for (ov::Dimension::value_type f = 0; f < l.feature(); ++f) {
                    for (ov::Dimension::value_type y = 0; y < l.spatial(1); ++y) {
                        for (ov::Dimension::value_type x = 0; x < l.spatial(0); ++x) {
                            auto tensor_coord = cldnn::tensor{{b, f, x, y}, 0};
                            auto buffer_idx = l.get_linear_offset(tensor_coord);
                            mem_ptr[buffer_idx] = data[data_idx++];
                        }
                    }
                }
            }
        };

        const auto align_size_m = 13;
        const auto align_size_k = 16;
        const auto align_size_n = 15;
        const auto align_size_b1 = 3;
        const auto align_size_b2 = 19;

        const auto aligned_batch1_size = align_to(1ul, align_size_b1);
        auto padding_size_batch1 = static_cast<int>(aligned_batch1_size - 1);

        const auto aligned_batch2_size = align_to(BATCH_SIZE, align_size_b2);
        auto padding_size_batch2 = static_cast<int>(aligned_batch2_size - BATCH_SIZE);

        const auto aligned_m_size = align_to(M_SIZE, align_size_m);
        auto padding_size_m = static_cast<int>(aligned_m_size - M_SIZE);
        const auto aligned_k_size = align_to(K_SIZE, align_size_k);
        auto padding_size_k = static_cast<int>(aligned_k_size - K_SIZE);
        const auto aligned_n_size = align_to(N_SIZE, align_size_n);
        auto padding_size_n = static_cast<int>(aligned_n_size - N_SIZE);

        ov::Shape in1_shape = { 1, BATCH_SIZE, M_SIZE, K_SIZE };
        ov::Shape in2_shape = { 1, BATCH_SIZE, K_SIZE, N_SIZE };
        ov::Shape in1_shape_aligned = { aligned_batch1_size, aligned_batch2_size, aligned_m_size, aligned_k_size };
        ov::Shape in2_shape_aligned = { aligned_batch1_size, aligned_batch2_size, aligned_k_size, aligned_n_size };

        // Use dynamic padding for all BFYX dimensions
        padding::DynamicDimsMask dyn_pad_dims_input1;
        padding::DynamicDimsMask dyn_pad_dims_input2;

        if (n_dim_only) {
            dyn_pad_dims_input1 = 0ul;
            dyn_pad_dims_input2 = padding::DynamicDimsMask("1000");
        } else {
            dyn_pad_dims_input1 = padding::DynamicDimsMask("1111");
            dyn_pad_dims_input2 = padding::DynamicDimsMask("1111");
        }

        auto in1_layout = layout{ {-1, -1, -1, -1}, data_types::f16, format::bfyx, padding({0, 0, 0, 0}, {0, 0, 0, 0}, dyn_pad_dims_input1)};
        auto in2_layout = layout{ {-1, -1, -1, -1}, data_types::f16, format::bfyx, padding({0, 0, 0, 0}, {0, 0, 0, 0}, dyn_pad_dims_input2)};

        auto aligned_input1_mem = engine.allocate_memory({ov::PartialShape(in1_shape_aligned), data_types::f16, format::bfyx});
        auto aligned_input2_mem = engine.allocate_memory({ov::PartialShape(in2_shape_aligned), data_types::f16, format::bfyx});

        auto input1_mem = engine.reinterpret_buffer(*aligned_input1_mem, layout{ov::PartialShape(in1_shape),
                                                                                data_types::f16,
                                                                                format::bfyx,
                                                                                n_dim_only ? padding({0, 0, 0, 0}, {0, 0, 0, 0}, dyn_pad_dims_input1) :
                                                                                             padding({padding_size_batch1, 0, 0, 0}, {0, padding_size_batch2, padding_size_m, padding_size_k}, dyn_pad_dims_input1)});

        auto input2_mem = engine.reinterpret_buffer(*aligned_input2_mem, layout{ov::PartialShape(in2_shape),
                                                                                data_types::f16,
                                                                                format::bfyx,
                                                                                n_dim_only ? padding({0, 0, 0, 0}, {0, 0, 0, padding_size_n}, dyn_pad_dims_input2) :
                                                                                            padding({0, padding_size_batch2, 0, 0}, {padding_size_batch1, 0, padding_size_k, padding_size_n}, dyn_pad_dims_input2)});

        auto input_1_data = rg.generate_random_1d<ov::float16>(ov::shape_size(in1_shape), -2, 2);
        auto input_2_data = rg.generate_random_1d<ov::float16>(ov::shape_size(in2_shape), -2, 2);

        fill_mem(input1_mem, input_1_data);
        fill_mem(input2_mem, input_2_data);

        auto get_ref_results = [&]() {
            ov::Shape in1_shape = { 1, BATCH_SIZE, M_SIZE, K_SIZE };
            ov::Shape in2_shape = { 1, BATCH_SIZE, K_SIZE, N_SIZE };
            auto in1_layout = layout{ {-1, -1, -1, -1}, data_types::f16, format::bfyx};
            auto in2_layout = layout{ {-1, -1, -1, -1}, data_types::f16, format::bfyx};

            auto input1_mem = engine.allocate_memory(layout{ov::PartialShape(in1_shape), data_types::f16, format::bfyx});
            auto input2_mem = engine.allocate_memory(layout{ov::PartialShape(in2_shape), data_types::f16, format::bfyx});

            fill_mem(input1_mem, input_1_data);
            fill_mem(input2_mem, input_2_data);

            topology topology;
            topology.add(input_layout("input1", in1_layout),
                        input_layout("input2", in2_layout),
                        gemm("gemm_ref", { input_info("input1"), input_info("input2") }, data_types::f16, false, false, 1.0f, 0.0f, 4, 4)
            );

            auto config = get_test_default_config(engine);
            config.set_property(ov::intel_gpu::optimize_data(true));
            config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

            ov::intel_gpu::ImplementationDesc gemm_impl = { format::bfyx, "", impl_types::ocl };
            config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"gemm_ref", gemm_impl} }));

            network network(engine, topology, config);
            network.set_input_data("input1", input1_mem);
            network.set_input_data("input2", input2_mem);

            auto outputs = network.execute();
            OPENVINO_ASSERT(outputs.size() == 1);
            OPENVINO_ASSERT(outputs.begin()->first == "gemm_ref");

            auto inst = network.get_primitive("gemm_ref");

            auto output_mem = outputs.at("gemm_ref").get_memory();
            auto output_layout = outputs.at("gemm_ref").get_layout();

            return engine.reinterpret_buffer(*output_mem, output_layout);
        };

        topology topology;
        topology.add(input_layout("input1", in1_layout),
                     input_layout("input2", in2_layout),
                     gemm("gemm", { input_info("input1"), input_info("input2") }, data_types::f16, false, false, 1.0f, 0.0f, 4, 4)
        );

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(true));
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

        ov::intel_gpu::ImplementationDesc gemm_impl = { format::bfyx, "", impl_types::ocl };
        config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"gemm", gemm_impl} }));

        network::ptr network = get_network(engine, topology, config, get_test_stream_ptr(), is_caching_test);
        network->set_input_data("input1", input1_mem);
        network->set_input_data("input2", input2_mem);

        auto inst = network->get_primitive("gemm");
        auto impl = inst->get_impl();
        ASSERT_TRUE(impl != nullptr);
        ASSERT_TRUE(impl->is_dynamic());

        auto outputs = network->execute();

        auto output_mem = outputs.at("gemm").get_memory();
        auto output_layout = outputs.at("gemm").get_layout();

        auto res = engine.reinterpret_buffer(*output_mem, output_layout);

        auto ref_res = get_ref_results();

        mem_lock<ov::float16> res_lock(res, get_test_stream());
        mem_lock<ov::float16> res_ref_lock(ref_res, get_test_stream());
        for (size_t i = 0; i < res->count(); i++) {
            ASSERT_EQ(res_lock[i], res_ref_lock[i]) << i;
        }
    }

    void test_dynamic_padding_w_transpose_order(bool is_caching_test, bool n_dim_only) {
        tests::random_generator rg;
        rg.set_seed(GET_SUITE_NAME);

        auto& engine = get_test_engine();

        const unsigned long BATCH_SIZE = 128;
        const unsigned long M_SIZE = 12;
        const unsigned long K_SIZE = 64;
        const unsigned long N_SIZE = 12;

        auto fill_mem = [&](cldnn::memory_ptr mem, std::vector<ov::float16>& data) {
            cldnn::mem_lock<ov::float16> mem_ptr(mem, get_test_stream());
            auto&& l = mem->get_layout();
            auto data_idx = 0;
            for (ov::Dimension::value_type b = 0; b < l.batch(); ++b) {
                for (ov::Dimension::value_type f = 0; f < l.feature(); ++f) {
                    for (ov::Dimension::value_type y = 0; y < l.spatial(1); ++y) {
                        for (ov::Dimension::value_type x = 0; x < l.spatial(0); ++x) {
                            auto tensor_coord = cldnn::tensor{{b, f, x, y}, 0};
                            auto buffer_idx = l.get_linear_offset(tensor_coord);
                            mem_ptr[buffer_idx] = data[data_idx++];
                        }
                    }
                }
            }
        };

        const auto align_size_m = 13;
        const auto align_size_k = 16;
        const auto align_size_n = 15;
        const auto align_size_b1 = 3;
        const auto align_size_b2 = 19;

        const auto aligned_batch1_size = align_to(1ul, align_size_b1);
        auto padding_size_batch1 = static_cast<int>(aligned_batch1_size - 1);

        const auto aligned_batch2_size = align_to(BATCH_SIZE, align_size_b2);
        auto padding_size_batch2 = static_cast<int>(aligned_batch2_size - BATCH_SIZE);

        const auto aligned_m_size = align_to(M_SIZE, align_size_m);
        auto padding_size_m = static_cast<int>(aligned_m_size - M_SIZE);
        const auto aligned_k_size = align_to(K_SIZE, align_size_k);
        auto padding_size_k = static_cast<int>(aligned_k_size - K_SIZE);
        const auto aligned_n_size = align_to(N_SIZE, align_size_n);
        auto padding_size_n = static_cast<int>(aligned_n_size - N_SIZE);

        ov::Shape in1_shape = { 1, BATCH_SIZE, M_SIZE, K_SIZE };
        ov::Shape in2_shape = { 1, BATCH_SIZE, N_SIZE, K_SIZE };
        ov::Shape in1_shape_aligned = { aligned_batch1_size, aligned_batch2_size, aligned_m_size, aligned_k_size };
        ov::Shape in2_shape_aligned = { aligned_batch1_size, aligned_batch2_size, aligned_n_size, aligned_k_size };

        // Use dynamic padding for all BFYX dimensions
        padding::DynamicDimsMask dyn_pad_dims_input1;
        padding::DynamicDimsMask dyn_pad_dims_input2;

        if (n_dim_only) {
            dyn_pad_dims_input1 = 0ul;
            dyn_pad_dims_input2 = padding::DynamicDimsMask("1000");
        } else {
            dyn_pad_dims_input1 = padding::DynamicDimsMask("1111");
            dyn_pad_dims_input2 = padding::DynamicDimsMask("1111");
        }

        auto in1_layout = layout{ {-1, -1, -1, -1}, data_types::f16, format::bfyx, padding({0, 0, 0, 0}, {0, 0, 0, 0}, dyn_pad_dims_input1)};
        auto in2_layout = layout{ {-1, -1, -1, -1}, data_types::f16, format::bfyx, padding({0, 0, 0, 0}, {0, 0, 0, 0}, dyn_pad_dims_input2)};

        auto aligned_input1_mem = engine.allocate_memory({ov::PartialShape(in1_shape_aligned), data_types::f16, format::bfyx});
        auto aligned_input2_mem = engine.allocate_memory({ov::PartialShape(in2_shape_aligned), data_types::f16, format::bfyx});

        auto input1_mem = engine.reinterpret_buffer(*aligned_input1_mem, layout{ov::PartialShape(in1_shape),
                                                                                data_types::f16,
                                                                                format::bfyx,
                                                                                n_dim_only ? padding({0, 0, 0, 0 }, {0, 0, 0, 0}, dyn_pad_dims_input1) :
                                                                                             padding({padding_size_batch1, 0, 0, 0}, {0, padding_size_batch2, padding_size_m, padding_size_k}, dyn_pad_dims_input1)});

        auto input2_mem = engine.reinterpret_buffer(*aligned_input2_mem, layout{ov::PartialShape(in2_shape),
                                                                                data_types::f16,
                                                                                format::bfyx,
                                                                                n_dim_only ? padding({0, 0, 0, 0}, {0, 0, 0, padding_size_n}, dyn_pad_dims_input2) :
                                                                                            padding({0, padding_size_batch2, 0, 0}, {padding_size_batch1, 0, padding_size_n, padding_size_k }, dyn_pad_dims_input2)});

        auto input_1_data = rg.generate_random_1d<ov::float16>(ov::shape_size(in1_shape), -2, 2);
        auto input_2_data = rg.generate_random_1d<ov::float16>(ov::shape_size(in2_shape), -2, 2);

        fill_mem(input1_mem, input_1_data);
        fill_mem(input2_mem, input_2_data);

        auto get_ref_results = [&]() {
            ov::Shape in1_shape = { 1, BATCH_SIZE, M_SIZE, K_SIZE };
            ov::Shape in2_shape = { 1, BATCH_SIZE, N_SIZE, K_SIZE };
            auto in1_layout = layout{ {-1, -1, -1, -1}, data_types::f16, format::bfyx};
            auto in2_layout = layout{ {-1, -1, -1, -1}, data_types::f16, format::bfyx};

            auto input1_mem = engine.allocate_memory(layout{ov::PartialShape(in1_shape), data_types::f16, format::bfyx});
            auto input2_mem = engine.allocate_memory(layout{ov::PartialShape(in2_shape), data_types::f16, format::bfyx});

            fill_mem(input1_mem, input_1_data);
            fill_mem(input2_mem, input_2_data);

            topology topology;
            topology.add(input_layout("input1", in1_layout),
                        input_layout("input2", in2_layout),
                        gemm("gemm_ref", { input_info("input1"), input_info("input2") }, data_types::f16,
                             {0, 2, 1, 3}, {0, 2, 3, 1}, {0, 1, 2, 3})
            );

            auto config = get_test_default_config(engine);
            config.set_property(ov::intel_gpu::optimize_data(true));
            config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

            network network(engine, topology, config);
            network.set_input_data("input1", input1_mem);
            network.set_input_data("input2", input2_mem);

            auto outputs = network.execute();
            OPENVINO_ASSERT(outputs.size() == 1);
            OPENVINO_ASSERT(outputs.begin()->first == "gemm_ref");

            auto inst = network.get_primitive("gemm_ref");

            auto output_mem = outputs.at("gemm_ref").get_memory();
            auto output_layout = outputs.at("gemm_ref").get_layout();

            return engine.reinterpret_buffer(*output_mem, output_layout);
        };

        topology topology;
        topology.add(input_layout("input1", in1_layout),
                     input_layout("input2", in2_layout),
                     gemm("gemm", { input_info("input1"), input_info("input2") }, data_types::f16,
                             {0, 2, 1, 3}, {0, 2, 3, 1}, {0, 1, 2, 3})
        );

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(true));
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        network::ptr network = get_network(engine, topology, config, get_test_stream_ptr(), is_caching_test);
        network->set_input_data("input1", input1_mem);
        network->set_input_data("input2", input2_mem);

        auto inst = network->get_primitive("gemm");
        auto impl = inst->get_impl();
        ASSERT_TRUE(impl != nullptr);
        ASSERT_TRUE(impl->is_dynamic());

        auto outputs = network->execute();

        auto output_mem = outputs.at("gemm").get_memory();
        auto output_layout = outputs.at("gemm").get_layout();

        auto res = engine.reinterpret_buffer(*output_mem, output_layout);

        auto ref_res = get_ref_results();

        mem_lock<ov::float16> res_lock(res, get_test_stream());
        mem_lock<ov::float16> res_ref_lock(ref_res, get_test_stream());
        for (size_t i = 0; i < res->count(); i++) {
            ASSERT_EQ(res_lock[i], res_ref_lock[i]) << i;
        }
    }

    void test_dynamic_multi_inference_same_shape(bool is_caching_test) {
        auto& engine = get_test_engine();

        auto in1_dyn_layout = layout{ ov::PartialShape{ 1, 1, ov::Dimension(1, 10), 4 }, data_types::f32, format::bfyx };
        auto in1_actual_layout = layout{ ov::PartialShape{ 1, 1, 3, 4 }, data_types::f32, format::bfyx };
        auto in2_dyn_layout = layout{ ov::PartialShape{ 4, ov::Dimension(1, 10) }, data_types::f32, format::bfyx };
        auto in2_actual_layout = layout{ ov::PartialShape{ 4, 1 }, data_types::f32, format::bfyx };
        auto input1_1 = engine.allocate_memory(in1_actual_layout);
        auto input1_2 = engine.allocate_memory(in1_actual_layout);
        auto input2_1 = engine.allocate_memory(in2_actual_layout);
        auto input2_2 = engine.allocate_memory(in2_actual_layout);

        std::vector<float> input1_data1 = {
            1.f, -2.f, 3.f, -4.f,
            5.f, 6.f, 1.f, 2.f,
            3.f, 3.f, 2.f, -1.f,
        };
        std::vector<float> input1_data2 = {
            -1.f, 2.f, -3.f, 4.f,
            5.f, 6.f, -1.f, 2.f,
            3.f, -3.f, 2.f, 1.f,
        };
        std::vector<float> input2_data1 = {
            2.f, 5.f, -4.f, -7.f,
        };
        std::vector<float> input2_data2 = {
            4.f, 7.f, 2.f, 5.f,
        };
        set_values(input1_1, input1_data1);
        set_values(input1_2, input1_data2);
        set_values(input2_1, input2_data1);
        set_values(input2_2, input2_data2);

        std::vector<float> out_data1 = {
            8.f, 22.f, 20.f
        };
        std::vector<float> out_data2 = {
            24.f, 70.f, 0.f
        };

        topology topology;
        topology.add(input_layout("input1", in1_dyn_layout),
                    input_layout("input2", in2_dyn_layout),
                    gemm("gemm", { input_info("input1"), input_info("input2") }, data_types::f32, false, false, 1.0f, 0.0f, 4, 2)
        );

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(true));
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        network::ptr network = get_network(engine, topology, config, get_test_stream_ptr(), is_caching_test);

        {
            network->set_input_data("input1", input1_1);
            network->set_input_data("input2", input2_1);

            auto outputs = network->execute();
            ASSERT_EQ(outputs.size(), size_t(1));
            ASSERT_EQ(outputs.begin()->first, "gemm");

            auto prog = network->get_program();
            auto& node = prog->get_node("gemm");
            auto impl = node.get_selected_impl();
            ASSERT_TRUE(impl != nullptr);
            ASSERT_TRUE(impl->is_dynamic());

            auto output_prim_mem = outputs.begin()->second.get_memory();
            cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_prim_mem, get_test_stream());

            ASSERT_EQ(output_ptr.size(), (uint32_t)3);
            for (uint32_t i = 0; i < out_data1.size(); ++i) {
                ASSERT_FLOAT_EQ(output_ptr[i], out_data1[i]);
            }
        }

        {
            network->set_input_data("input1", input1_2);
            network->set_input_data("input2", input2_2);

            auto outputs = network->execute();
            ASSERT_EQ(outputs.size(), size_t(1));
            ASSERT_EQ(outputs.begin()->first, "gemm");

            auto output_prim_mem = outputs.begin()->second.get_memory();
            cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_prim_mem, get_test_stream());

            ASSERT_EQ(output_ptr.size(), (uint32_t)3);
            for (uint32_t i = 0; i < out_data2.size(); ++i) {
                ASSERT_FLOAT_EQ(output_ptr[i], out_data2[i]);
            }
        }
    }

#ifdef ENABLE_ONEDNN_FOR_GPU
    template <typename T>
    void test_dynamic_multi_inference_different_shape_onednn(bool is_caching_test, data_types data_type) {
        auto& engine = get_test_engine();

        if (!engine.get_device_info().supports_immad)
            GTEST_SKIP() << "oneDNN GEMM is not supported on this device";

        auto in1_dyn_layout = layout{ov::PartialShape{1, 1, ov::Dimension(1, 10), 4}, data_type, format::bfyx};
        auto in1_actual_layout1 = layout{ov::PartialShape{1, 1, 3, 4}, data_type, format::bfyx};
        auto in1_actual_layout2 = layout{ov::PartialShape{1, 1, 4, 4}, data_type, format::bfyx};
        auto in2_dyn_layout = layout{ov::PartialShape{4, ov::Dimension(1, 10)}, data_type, format::bfyx};
        auto in2_actual_layout = layout{ov::PartialShape{4, 1}, data_type, format::bfyx};
        auto input1_1 = engine.allocate_memory(in1_actual_layout1);
        auto input1_2 = engine.allocate_memory(in1_actual_layout2);
        auto input2 = engine.allocate_memory(in2_actual_layout);

        const auto make_values = [](std::initializer_list<float> values) {
            std::vector<T> result;
            result.reserve(values.size());
            for (auto value : values)
                result.emplace_back(value);
            return result;
        };
        set_values(input1_1, make_values({1.f, -2.f, 3.f, -4.f, 5.f, 6.f, 1.f, 2.f, 3.f, 3.f, 2.f, -1.f}));
        set_values(input1_2, make_values({-1.f, 2.f, -3.f, 4.f, 5.f, 6.f, -1.f, 2.f,
                                           3.f, -3.f, 2.f, 1.f, 1.f, 2.f, -5.f, 6.f}));
        set_values(input2, make_values({2.f, 5.f, -4.f, -7.f}));

        topology topology;
        topology.add(input_layout("input1", in1_dyn_layout),
                     input_layout("input2", in2_dyn_layout),
                     gemm("gemm", {input_info("input1"), input_info("input2")}, data_type, false, false, 1.0f, 0.0f, 4, 2));

        auto config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(true));
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        config.set_property(ov::intel_gpu::use_onednn(true));
        config.set_property(ov::intel_gpu::force_implementations(
            ov::intel_gpu::ImplForcingMap{{"gemm", {format::bfyx, "", impl_types::onednn}}}));
        auto network = get_network(engine, topology, config, get_test_stream_ptr(), is_caching_test);

        auto execute_and_check = [&](const memory::ptr& input1, size_t expected_size, const std::vector<float>& expected) {
            network->set_input_data("input1", input1);
            network->set_input_data("input2", input2);
            auto outputs = network->execute();

            auto impl = network->get_primitive("gemm")->get_impl();
            ASSERT_NE(impl, nullptr);
            ASSERT_EQ(impl->m_manager->get_impl_type(), impl_types::onednn);
            ASSERT_EQ(impl->m_manager->get_shape_type(), shape_types::dynamic_shape);
            ASSERT_TRUE(impl->is_dynamic());

            auto output = outputs.at("gemm").get_memory();
            mem_lock<T, mem_lock_type::read> output_ptr(output, get_test_stream());
            ASSERT_EQ(output_ptr.size(), expected_size);
            for (size_t i = 0; i < expected.size(); ++i)
                ASSERT_NEAR(static_cast<float>(output_ptr[i]), expected[i], data_type == data_types::bf16 ? 0.1f : 0.01f);
        };

        execute_and_check(input1_1, 3, {8.f, 22.f, 20.f});
        execute_and_check(input1_2, 4, {-8.f, 30.f, -24.f, -10.f});
    }

    void test_dynamic_multi_inference_different_shape_onednn_bias(bool is_caching_test, size_t weight_rank) {
        auto& engine = get_test_engine();

        if (!engine.get_device_info().supports_immad)
            GTEST_SKIP() << "oneDNN GEMM is not supported on this device";

        const auto data_type = data_types::f16;
        auto input1_dyn_layout = layout{ov::PartialShape{1, 1, ov::Dimension(1, 10), 4}, data_type, format::bfyx};
        auto input1_layout1 = layout{ov::PartialShape{1, 1, 3, 4}, data_type, format::bfyx};
        auto input1_layout2 = layout{ov::PartialShape{1, 1, 2, 4}, data_type, format::bfyx};
        auto input2_layout = weight_rank == 2 ? layout{ov::PartialShape{4, 2}, data_type, format::bfyx}
                                              : layout{ov::PartialShape{1, 1, 4, 2}, data_type, format::bfyx};
        auto bias_layout = weight_rank == 2 ? layout{ov::PartialShape{2}, data_type, format::bfyx}
                                            : layout{ov::PartialShape{1, 2}, data_type, format::bfyx};

        auto input1_1 = engine.allocate_memory(input1_layout1);
        auto input1_2 = engine.allocate_memory(input1_layout2);
        auto input2 = engine.allocate_memory(input2_layout);
        auto bias1 = engine.allocate_memory(bias_layout);
        auto bias2 = engine.allocate_memory(bias_layout);

        set_values(input1_1, std::vector<ov::float16>{1.f, 2.f, 0.f, -1.f, 2.f, 0.f, 1.f, 3.f, -1.f, 1.f, 2.f, 0.f});
        set_values(input1_2, std::vector<ov::float16>{0.f, 1.f, 2.f, 1.f, 1.f, -1.f, 0.f, 2.f});
        set_values(input2, std::vector<ov::float16>{1.f, 2.f, 0.f, 1.f, -1.f, 0.f, 2.f, -1.f});
        set_values(bias1, std::vector<ov::float16>{1.f, 2.f});
        set_values(bias2, std::vector<ov::float16>{-3.f, 4.f});

        topology topology;
        topology.add(input_layout("input1", input1_dyn_layout),
                     input_layout("input2", input2_layout),
                     input_layout("bias", bias_layout),
                     gemm("gemm",
                          {input_info("input1"), input_info("input2"), input_info("bias")},
                          data_type,
                          false,
                          false,
                          1.0f,
                          1.0f,
                          4,
                          weight_rank));

        auto config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(true));
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        config.set_property(ov::intel_gpu::use_onednn(true));
        config.set_property(ov::intel_gpu::force_implementations(
            ov::intel_gpu::ImplForcingMap{{"gemm", {format::bfyx, "", impl_types::onednn}}}));
        auto network = get_network(engine, topology, config, get_test_stream_ptr(), is_caching_test);

        auto execute_and_check = [&](const memory::ptr& input1, const memory::ptr& bias, const std::vector<float>& expected) {
            network->set_input_data("input1", input1);
            network->set_input_data("input2", input2);
            network->set_input_data("bias", bias);
            auto outputs = network->execute();

            auto impl = network->get_primitive("gemm")->get_impl();
            ASSERT_NE(impl, nullptr);
            ASSERT_EQ(impl->m_manager->get_impl_type(), impl_types::onednn);
            ASSERT_EQ(impl->m_manager->get_shape_type(), shape_types::dynamic_shape);
            ASSERT_TRUE(impl->is_dynamic());

            auto output = outputs.at("gemm").get_memory();
            mem_lock<ov::float16, mem_lock_type::read> output_ptr(output, get_test_stream());
            ASSERT_EQ(output_ptr.size(), expected.size());
            for (size_t i = 0; i < expected.size(); ++i)
                ASSERT_NEAR(static_cast<float>(output_ptr[i]), expected[i], 0.01f);
        };

        execute_and_check(input1_1, bias1, {0.f, 7.f, 8.f, 3.f, -2.f, 1.f});
        execute_and_check(input1_2, bias2, {-3.f, 4.f, 2.f, 3.f});
    }
#endif

    void test_dynamic_multi_inference_different_shape(bool is_caching_test) {
        auto& engine = get_test_engine();

        auto in1_dyn_layout = layout{ ov::PartialShape{ 1, 1, ov::Dimension(1, 10), 4 }, data_types::f32, format::bfyx };
        auto in1_actual_layout1 = layout{ ov::PartialShape{ 1, 1, 3, 4 }, data_types::f32, format::bfyx };
        auto in1_actual_layout2 = layout{ ov::PartialShape{ 1, 1, 4, 4 }, data_types::f32, format::bfyx };
        auto in2_dyn_layout = layout{ ov::PartialShape{ 4, ov::Dimension(1, 10) }, data_types::f32, format::bfyx };
        auto in2_actual_layout = layout{ ov::PartialShape{ 4, 1 }, data_types::f32, format::bfyx };
        auto input1_1 = engine.allocate_memory(in1_actual_layout1);
        auto input1_2 = engine.allocate_memory(in1_actual_layout2);
        auto input2 = engine.allocate_memory(in2_actual_layout);

        std::vector<float> input1_data1 = {
            1.f, -2.f, 3.f, -4.f,
            5.f, 6.f, 1.f, 2.f,
            3.f, 3.f, 2.f, -1.f,
        };
        std::vector<float> input1_data2 = {
            -1.f, 2.f, -3.f, 4.f,
            5.f, 6.f, -1.f, 2.f,
            3.f, -3.f, 2.f, 1.f,
            1.f, 2.f, -5.f, 6.f,
        };
        std::vector<float> input2_data = {
            2.f, 5.f, -4.f, -7.f,
        };
        set_values(input1_1, input1_data1);
        set_values(input1_2, input1_data2);
        set_values(input2, input2_data);

        std::vector<float> out_data1 = {
            8.f, 22.f, 20.f
        };
        std::vector<float> out_data2 = {
            -8.f, 30.f, -24.f, -10.f
        };

        topology topology;
        topology.add(input_layout("input1", in1_dyn_layout),
                    input_layout("input2", in2_dyn_layout),
                    gemm("gemm", { input_info("input1"), input_info("input2") }, data_types::f32, false, false, 1.0f, 0.0f, 4, 2)
        );

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(true));
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        network::ptr network = get_network(engine, topology, config, get_test_stream_ptr(), is_caching_test);

        {
            network->set_input_data("input1", input1_1);
            network->set_input_data("input2", input2);

            auto outputs = network->execute();
            ASSERT_EQ(outputs.size(), size_t(1));
            ASSERT_EQ(outputs.begin()->first, "gemm");

            auto prog = network->get_program();
            auto& node = prog->get_node("gemm");
            auto impl = node.get_selected_impl();
            ASSERT_TRUE(impl != nullptr);
            ASSERT_TRUE(impl->is_dynamic());

            auto output_prim_mem = outputs.begin()->second.get_memory();
            cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_prim_mem, get_test_stream());

            ASSERT_EQ(output_ptr.size(), (uint32_t)3);
            for (uint32_t i = 0; i < out_data1.size(); ++i) {
                ASSERT_FLOAT_EQ(output_ptr[i], out_data1[i]);
            }
        }

        {
            network->set_input_data("input1", input1_2);
            network->set_input_data("input2", input2);

            auto outputs = network->execute();
            ASSERT_EQ(outputs.size(), size_t(1));
            ASSERT_EQ(outputs.begin()->first, "gemm");

            auto output_prim_mem = outputs.begin()->second.get_memory();
            cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_prim_mem, get_test_stream());

            ASSERT_EQ(output_ptr.size(), (uint32_t)4);
            for (uint32_t i = 0; i < out_data2.size(); ++i) {
                ASSERT_FLOAT_EQ(output_ptr[i], out_data2[i]);
            }
        }
    }

    void test_transpose_indirect(bool is_caching_test, bool indirect_input0 = false, bool indirect_input1 = false) {
        tests::random_generator rg;
        rg.set_seed(GET_SUITE_NAME);

        const unsigned long BATCH_SIZE = 19;
        const unsigned long M_SIZE = 37;
        const unsigned long K_SIZE = 23;
        const unsigned long N_SIZE = 29;

        auto fill_mem = [&](cldnn::memory_ptr mem, std::vector<float>& data) {
            cldnn::mem_lock<float> mem_ptr(mem, get_test_stream());
            auto&& l = mem->get_layout();
            auto data_idx = 0;
            for (ov::Dimension::value_type b = 0; b < l.batch(); ++b) {
                for (ov::Dimension::value_type f = 0; f < l.feature(); ++f) {
                    for (ov::Dimension::value_type y = 0; y < l.spatial(1); ++y) {
                        for (ov::Dimension::value_type x = 0; x < l.spatial(0); ++x) {
                            auto tensor_coord = cldnn::tensor{{b, f, x, y}, 0};
                            auto buffer_idx = l.get_linear_offset(tensor_coord);
                            mem_ptr[buffer_idx] = data[data_idx++];
                        }
                    }
                }
            }
        };

        auto& engine = get_test_engine();
        ov::Shape beam_table_shape;

        ov::Shape input0_shape = { BATCH_SIZE, K_SIZE, 1, M_SIZE };
        ov::Shape input1_shape = { BATCH_SIZE, 1, N_SIZE, K_SIZE };
        std::vector<int64_t> input0_order = { 0, 2, 3, 1 };
        std::vector<int64_t> input1_order = { 0, 1, 3, 2 };
        if (indirect_input0)
            beam_table_shape = { BATCH_SIZE, K_SIZE, 1, 1 };
        else if (indirect_input1)
            beam_table_shape = { BATCH_SIZE, 1, 1, K_SIZE };
        int64_t indirect_axis = 0;

        cldnn::layout input0_layout = layout{ov::PartialShape::dynamic(input0_shape.size()), data_types::f32, format::bfyx};
        cldnn::layout input1_layout = layout{ov::PartialShape::dynamic(input1_shape.size()), data_types::f32, format::bfyx};

        auto beam_table_layout = layout{ov::PartialShape::dynamic(beam_table_shape.size()), data_types::i32, format::bfyx};
        auto input0_mem = engine.allocate_memory(layout{ov::PartialShape(input0_shape), data_types::f32, format::bfyx});
        auto input1_mem = engine.allocate_memory(layout{ov::PartialShape(input1_shape), data_types::f32, format::bfyx});
        auto beam_table_mem = engine.allocate_memory(layout{ov::PartialShape(beam_table_shape), data_types::i32, format::bfyx});

        auto input_0_data = rg.generate_random_1d<float>(ov::shape_size(input0_shape), -2, 2);
        auto input_1_data = rg.generate_random_1d<float>(ov::shape_size(input1_shape), -2, 2);
        auto beam_table_data = rg.generate_random_1d<int32_t>(ov::shape_size(beam_table_shape), 0, BATCH_SIZE - 1, 1);

        fill_mem(input0_mem, input_0_data);
        fill_mem(input1_mem, input_1_data);
        set_values(beam_table_mem, beam_table_data);

        topology topology;
        topology.add(input_layout("input0", input0_layout),
                     input_layout("input1", input1_layout),
                     input_layout("beam_table", beam_table_layout),
                     gemm("gemm", { input_info("input0"), input_info("input1") }, input_info("beam_table"), data_types::f32, input0_order, input1_order, {}, indirect_input0, indirect_input1, indirect_axis)
            );

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(true));
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        network::ptr network = get_network(engine, topology, config, get_test_stream_ptr(), is_caching_test);
        network->set_input_data("input0", input0_mem);
        network->set_input_data("input1", input1_mem);
        network->set_input_data("beam_table", beam_table_mem);

        auto inst = network->get_primitive("gemm");
        auto impl = inst->get_impl();
        ASSERT_TRUE(impl != nullptr);

        auto outputs = network->execute();

        auto output_mem = outputs.at("gemm").get_memory();
        cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_mem, get_test_stream());

        ov::Shape ref_input0_shape = { BATCH_SIZE, 1, M_SIZE, K_SIZE };
        ov::Shape ref_input1_shape = { BATCH_SIZE, 1, K_SIZE, N_SIZE };
        ov::Shape ref_output_shape = { BATCH_SIZE, 1, M_SIZE, N_SIZE };

        std::vector<float> ref_out_data;
        ref_out_data.resize(ov::shape_size(ref_output_shape));

        std::vector<float> ref_input_0_data(input_0_data.size());
        std::vector<float> ref_input_1_data(input_1_data.size());

        ov::reference::transpose((const char *)(input_0_data.data()),
                                 (char *)(ref_input_0_data.data()),
                                 input0_shape,
                                 sizeof(float),
                                 input0_order,
                                 ref_input0_shape);

        ov::reference::transpose((const char *)(input_1_data.data()),
                                 (char *)(ref_input_1_data.data()),
                                 input1_shape,
                                 sizeof(float),
                                 input1_order,
                                 ref_input1_shape);

        if (indirect_input0) {
            std::vector<float> ref_input_0_data_tmp = ref_input_0_data;
            const size_t b_pitch = M_SIZE * K_SIZE;
            for (size_t b = 0; b < BATCH_SIZE; b++) {
                for (size_t m = 0; m < M_SIZE; m++) {
                    for (size_t k = 0; k < K_SIZE; k++) {
                        const size_t b_new = beam_table_data[b * K_SIZE + k];
                        ref_input_0_data[b * b_pitch + m * K_SIZE + k] = ref_input_0_data_tmp[b_new * b_pitch + m * K_SIZE + k];
                    }
                }
            }
        }

        if (indirect_input1) {
            std::vector<float> ref_input_1_data_tmp = ref_input_1_data;
            const size_t b_pitch = N_SIZE * K_SIZE;
            for (size_t b = 0; b < BATCH_SIZE; b++) {
                for (size_t k = 0; k < K_SIZE; k++) {
                    for (size_t n = 0; n < N_SIZE; n++) {
                        const size_t b_new = beam_table_data[b * K_SIZE + k];
                        ref_input_1_data[b * b_pitch + k * N_SIZE + n] = ref_input_1_data_tmp[b_new * b_pitch + k * N_SIZE + n];
                    }
                }
            }
        }

        ov::reference::matmul<float>(ref_input_0_data.data(),
                                     ref_input_1_data.data(),
                                     ref_out_data.data(),
                                     ref_input0_shape,
                                     ref_input1_shape,
                                     ref_output_shape,
                                     false,
                                     false);

        ASSERT_EQ(output_ptr.size(), ref_out_data.size());

        const auto abs_error = 0.0001;
        for (uint32_t i = 0; i < ref_out_data.size(); ++i) {
            ASSERT_NEAR(output_ptr[i], ref_out_data[i], abs_error) << "at " << i;
        }
    }

    void test_unsqueeze_broadcast_reshape_transpose_matmul(bool is_caching_test) {
        tests::random_generator rg;
        rg.set_seed(GET_SUITE_NAME);

        const unsigned long BATCH_SIZE = 1;
        const unsigned long M_SIZE = 1;
        const unsigned long K_SIZE = 32;
        const unsigned long N_SIZE = 21;

        auto fill_mem = [&](cldnn::memory_ptr mem, std::vector<float>& data) {
            cldnn::mem_lock<float> mem_ptr(mem, get_test_stream());
            auto&& l = mem->get_layout();
            auto data_idx = 0;
            for (ov::Dimension::value_type b = 0; b < l.batch(); ++b) {
                for (ov::Dimension::value_type f = 0; f < l.feature(); ++f) {
                    for (ov::Dimension::value_type y = 0; y < l.spatial(1); ++y) {
                        for (ov::Dimension::value_type x = 0; x < l.spatial(0); ++x) {
                            auto tensor_coord = cldnn::tensor{{b, f, x, y}, 0};
                            auto buffer_idx = l.get_linear_offset(tensor_coord);
                            mem_ptr[buffer_idx] = data[data_idx++];
                        }
                    }
                }
            }
        };

        auto& engine = get_test_engine();
        ov::Shape input0_shape;
        ov::Shape input1_shape;
        std::vector<int64_t> input0_order;
        std::vector<int64_t> input1_order;
        ov::Shape beam_table_shape;
        cldnn::layout input0_layout;
        cldnn::layout input1_layout;

        input0_shape = { BATCH_SIZE, 32, M_SIZE, K_SIZE };
        input1_shape = { N_SIZE, BATCH_SIZE, 2, K_SIZE };
        input0_order = { 0, 1, 2, 3 };
        input1_order = { 1, 2, 3, 0 };

        input0_layout = layout{ov::PartialShape{ov::Dimension::dynamic(), 32, ov::Dimension::dynamic(), K_SIZE}, data_types::f32, format::bfyx};
        input1_layout = layout{ov::PartialShape{ov::Dimension::dynamic(), ov::Dimension::dynamic(), 2, K_SIZE}, data_types::f32, format::bfyx};

        auto input0_mem = engine.allocate_memory(layout{ov::PartialShape(input0_shape), data_types::f32, format::bfyx});
        auto input1_mem = engine.allocate_memory(layout{ov::PartialShape(input1_shape), data_types::f32, format::bfyx});

        auto input_0_data = rg.generate_random_1d<float>(ov::shape_size(input0_shape), -2, 2);
        auto input_1_data = rg.generate_random_1d<float>(ov::shape_size(input1_shape), -2, 2);

        fill_mem(input0_mem, input_0_data);
        fill_mem(input1_mem, input_1_data);

        topology topology;
        topology.add(input_layout("input0", input0_layout),
                     input_layout("input1", input1_layout),
                     gemm("gemm", { input_info("input0"), input_info("input1") }, data_types::f32, input0_order, input1_order)
        );

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(true));
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        network::ptr network = get_network(engine, topology, config, get_test_stream_ptr(), is_caching_test);
        network->set_input_data("input0", input0_mem);
        network->set_input_data("input1", input1_mem);

        auto inst = network->get_primitive("gemm");
        auto impl = inst->get_impl();
        ASSERT_TRUE(impl != nullptr);

        auto outputs = network->execute();

        auto output_mem = outputs.at("gemm").get_memory();
        cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_mem, get_test_stream());

        ov::Shape ref_input0_shape;
        ov::Shape ref_input1_unsqueezed_shape;
        ov::Shape ref_input1_broadcasted_shape;
        ov::Shape ref_input1_reshaped_shape;
        ov::Shape ref_input1_shape;
        ov::Shape ref_output_shape;

        ref_input0_shape = { BATCH_SIZE, 32, M_SIZE, K_SIZE };
        ref_input1_unsqueezed_shape = { N_SIZE, BATCH_SIZE, 2, 1, K_SIZE };
        ref_input1_broadcasted_shape = { N_SIZE, BATCH_SIZE, 2, 16, K_SIZE };
        ref_input1_reshaped_shape = { N_SIZE, BATCH_SIZE, 32, K_SIZE };
        ref_input1_shape = { BATCH_SIZE, 32, K_SIZE, N_SIZE };
        ref_output_shape = { BATCH_SIZE, 32, M_SIZE, N_SIZE };

        std::vector<float> ref_out_data;
        ref_out_data.resize(ov::shape_size(ref_output_shape));

        std::vector<float> ref_input_0_data(input_0_data.size());
        std::vector<float> ref_input_1_broadcasted_data(ov::shape_size(ref_input1_broadcasted_shape));
        std::vector<float> ref_input_1_reshaped_data(ov::shape_size(ref_input1_reshaped_shape));
        std::vector<float> ref_input_1_data(ref_input_1_broadcasted_data.size());

        ov::reference::transpose((const char *)(input_0_data.data()),
                                 (char *)(ref_input_0_data.data()),
                                 input0_shape,
                                 sizeof(float),
                                 input0_order,
                                 ref_input0_shape);

        ov::reference::broadcast(reinterpret_cast<const char*>(input_1_data.data()),
                                 reinterpret_cast<char*>(ref_input_1_broadcasted_data.data()),
                                 ref_input1_unsqueezed_shape,
                                 ref_input1_broadcasted_shape,
                                 ov::AxisSet({}),
                                 sizeof(float));

        std::vector<size_t> axes_order(ov::shape_size(ref_input1_broadcasted_shape));
        std::iota(axes_order.begin(), axes_order.end(), 0);

        ov::reference::reshape(reinterpret_cast<const char*>(ref_input_1_broadcasted_data.data()),
                               reinterpret_cast<char*>(ref_input_1_reshaped_data.data()),
                               ref_input1_broadcasted_shape,
                               axes_order,
                               ref_input1_reshaped_shape,
                               sizeof(float));

        ov::reference::transpose((const char *)(ref_input_1_reshaped_data.data()),
                                 (char *)(ref_input_1_data.data()),
                                 ref_input1_reshaped_shape,
                                 sizeof(float),
                                 input1_order,
                                 ref_input1_shape);

        ov::reference::matmul<float>(ref_input_0_data.data(),
                                     ref_input_1_data.data(),
                                     ref_out_data.data(),
                                     ref_input0_shape,
                                     ref_input1_shape,
                                     ref_output_shape,
                                     false,
                                     false);

        ASSERT_EQ(output_ptr.size(), ref_out_data.size());

        const auto abs_error = 0.0001;
        for (uint32_t i = 0; i < ref_out_data.size(); ++i) {
            ASSERT_NEAR(output_ptr[i], ref_out_data[i], abs_error) << "at " << i;
        }
    }

    void test_transpose_matmul_transpose(size_t num_dims, bool is_input_dynamic, bool is_caching_test) {
        tests::random_generator rg;
        rg.set_seed(GET_SUITE_NAME);

        const unsigned long BATCH_SIZE = 19;
        const unsigned long M_SIZE = 17;
        const unsigned long K_SIZE = 22;
        const unsigned long N_SIZE = 32;

        auto fill_mem = [&](cldnn::memory_ptr mem, std::vector<ov::float16>& data) {
            cldnn::mem_lock<ov::float16> mem_ptr(mem, get_test_stream());
            auto&& l = mem->get_layout();
            auto data_idx = 0;
            for (ov::Dimension::value_type b = 0; b < l.batch(); ++b) {
                for (ov::Dimension::value_type f = 0; f < l.feature(); ++f) {
                    for (ov::Dimension::value_type y = 0; y < l.spatial(1); ++y) {
                        for (ov::Dimension::value_type x = 0; x < l.spatial(0); ++x) {
                            auto tensor_coord = cldnn::tensor{{b, f, x, y}, 0};
                            auto buffer_idx = l.get_linear_offset(tensor_coord);
                            mem_ptr[buffer_idx] = data[data_idx++];
                        }
                    }
                }
            }
        };

        auto& engine = get_test_engine();
        ov::Shape input0_shape;
        ov::Shape input1_shape;
        std::vector<int64_t> input0_order;
        std::vector<int64_t> input1_order;
        std::vector<int64_t> output_order;
        cldnn::layout input0_layout;
        cldnn::layout input1_layout;

        if (num_dims == 1) {
            input0_shape = { K_SIZE };
            input1_shape = { N_SIZE, K_SIZE };
            input0_order = { 0 };
            input1_order = { 1, 0 };
            output_order = { 0 };
        } else if (num_dims == 2) {
            input0_shape = { K_SIZE, M_SIZE };
            input1_shape = { N_SIZE, K_SIZE };
            input0_order = { 1, 0 };
            input1_order = { 1, 0 };
            output_order = { 1, 0 };
        } else if (num_dims == 3) {
            input0_shape = { BATCH_SIZE, K_SIZE, M_SIZE };
            input1_shape = { N_SIZE, BATCH_SIZE, K_SIZE };
            input0_order = { 0, 2, 1 };
            input1_order = { 1, 2, 0 };
            output_order = { 1, 0, 2 };
        } else if (num_dims == 4) {
            input0_shape = { M_SIZE, K_SIZE, 1, BATCH_SIZE };
            input1_shape = { N_SIZE, 1, BATCH_SIZE, K_SIZE };
            input0_order = {3, 2, 0, 1};
            input1_order = {2, 1, 3, 0};
            output_order = {1, 0, 3, 2};
        }

        if (is_input_dynamic) {
            input0_layout = layout{ov::PartialShape::dynamic(input0_shape.size()), data_types::f16, format::bfyx};
            input1_layout = layout{ov::PartialShape::dynamic(input1_shape.size()), data_types::f16, format::bfyx};
        } else {
            input0_layout = layout{ov::PartialShape(input0_shape), data_types::f16, format::bfyx};
            input1_layout = layout{ov::PartialShape(input1_shape), data_types::f16, format::bfyx};
        }
        auto input0_mem = engine.allocate_memory(layout{ov::PartialShape(input0_shape), data_types::f16, format::bfyx});
        auto input1_mem = engine.allocate_memory(layout{ov::PartialShape(input1_shape), data_types::f16, format::bfyx});

        auto input_0_data = rg.generate_random_1d<ov::float16>(ov::shape_size(input0_shape), -2, 2);
        auto input_1_data = rg.generate_random_1d<ov::float16>(ov::shape_size(input1_shape), -2, 2);

        fill_mem(input0_mem, input_0_data);
        fill_mem(input1_mem, input_1_data);

        topology topology;
        topology.add(input_layout("input0", input0_layout),
                     input_layout("input1", input1_layout),
                     gemm("gemm", { input_info("input0"), input_info("input1") }, data_types::f16, input0_order, input1_order, output_order)
        );

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(true));
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        network::ptr network = get_network(engine, topology, config, get_test_stream_ptr(), is_caching_test);
        network->set_input_data("input0", input0_mem);
        network->set_input_data("input1", input1_mem);

        if (!engine.get_device_info().supports_immad) {
            auto inst = network->get_primitive("gemm");
            auto impl = inst->get_impl();
            ASSERT_TRUE(impl != nullptr);
            ASSERT_TRUE(impl->is_dynamic() == is_input_dynamic);
        }

        auto outputs = network->execute();

        auto output_mem = outputs.at("gemm").get_memory();
        cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output_mem, get_test_stream());

        ov::Shape ref_input0_shape;
        ov::Shape ref_input1_shape;
        ov::Shape ref_output_shape;
        ov::Shape transposed_output_shape;
        if (num_dims == 1) {
            ref_input0_shape = { K_SIZE };
            ref_input1_shape = { K_SIZE, N_SIZE };
            ref_output_shape = { 1, N_SIZE };
            transposed_output_shape = { N_SIZE, 1 };
        } else if (num_dims == 2) {
            ref_input0_shape = { M_SIZE, K_SIZE };
            ref_input1_shape = { K_SIZE, N_SIZE };
            ref_output_shape = { M_SIZE, N_SIZE };
            transposed_output_shape = { N_SIZE, M_SIZE };
        } else if (num_dims == 3) {
            ref_input0_shape = { BATCH_SIZE, M_SIZE, K_SIZE };
            ref_input1_shape = { BATCH_SIZE, K_SIZE, N_SIZE };
            ref_output_shape = { BATCH_SIZE, M_SIZE, N_SIZE };
            transposed_output_shape = { M_SIZE, BATCH_SIZE, N_SIZE };
        } else if (num_dims == 4) {
            ref_input0_shape = { BATCH_SIZE, 1, M_SIZE, K_SIZE };
            ref_input1_shape = { BATCH_SIZE, 1, K_SIZE, N_SIZE };
            ref_output_shape = { BATCH_SIZE, 1, M_SIZE, N_SIZE };
            transposed_output_shape = { 1, BATCH_SIZE, N_SIZE, M_SIZE };
        }

        std::vector<ov::float16> ref_out_data;
        ref_out_data.resize(ov::shape_size(ref_output_shape));
        std::vector<ov::float16> transposed_out_data;
        transposed_out_data.resize(ov::shape_size(ref_output_shape));

        std::vector<ov::float16> ref_input_0_data(input_0_data.size());
        std::vector<ov::float16> ref_input_1_data(input_1_data.size());

        ov::reference::transpose((const char *)(input_0_data.data()),
                                 (char *)(ref_input_0_data.data()),
                                 input0_shape,
                                 sizeof(ov::float16),
                                 input0_order,
                                 ref_input0_shape);

        ov::reference::transpose((const char *)(input_1_data.data()),
                                 (char *)(ref_input_1_data.data()),
                                 input1_shape,
                                 sizeof(ov::float16),
                                 input1_order,
                                 ref_input1_shape);

        ov::reference::matmul<ov::float16>(ref_input_0_data.data(),
                                           ref_input_1_data.data(),
                                           ref_out_data.data(),
                                           ref_input0_shape,
                                           ref_input1_shape,
                                           ref_output_shape,
                                           false,
                                           false);

        ov::reference::transpose((const char *)(ref_out_data.data()),
                                 (char *)(transposed_out_data.data()),
                                 ref_output_shape,
                                 sizeof(ov::float16),
                                 output_order,
                                 transposed_output_shape);

        ASSERT_EQ(output_ptr.size(), transposed_out_data.size());

        const auto abs_error = 0.0001;
        for (uint32_t i = 0; i < transposed_out_data.size(); ++i) {
            ASSERT_NEAR(output_ptr[i], transposed_out_data[i], abs_error);
        }
    }

    // Test for FP16 accumulator accuracy
    void test_fp16_accumulator_accuracy(bool is_caching_test = false) {
        auto& engine = get_test_engine();

        const size_t batch_size = 1;
        const size_t m_size = 16;
        const size_t n_size = 16;
        const size_t k_size = 4096;  // Large K to amplify FP16 accumulation error significantly

        // Create FP16 input layouts
        auto input0_layout = layout{
            ov::PartialShape({batch_size, 1, m_size, k_size}),
            data_types::f16,
            format::bfyx
        };
        auto input1_layout = layout{
            ov::PartialShape({batch_size, 1, k_size, n_size}),
            data_types::f16,
            format::bfyx
        };

        auto input0_mem = engine.allocate_memory(input0_layout);
        auto input1_mem = engine.allocate_memory(input1_layout);

        // Create test data: small uniform values to expose FP16 precision loss
        // When 4096 products of ~0.0001f are accumulated in FP16, precision loss is significant
        // because FP16 has only 10-bit mantissa
        std::vector<ov::float16> input0_data(batch_size * m_size * k_size);
        std::vector<ov::float16> input1_data(batch_size * k_size * n_size);

        // Fill with small identical values: 0.01f
        // Sum = 4096 * 0.01 * 0.01 = 0.4096 per output element
        // An FP16 running sum stops growing at 0.25, where half of its ULP (2^-13) exceeds each product.
        // Each product (~1e-4) is a normal FP16 value: the kernel accumulates the products of a K tile in FP16.
        const float val = 0.01f;
        for (size_t i = 0; i < input0_data.size(); ++i) {
            input0_data[i] = ov::float16(val);
        }
        for (size_t i = 0; i < input1_data.size(); ++i) {
            input1_data[i] = ov::float16(val);
        }

        set_values(input0_mem, input0_data);
        set_values(input1_mem, input1_data);

        // Build topology
        topology topology;
        topology.add(
            input_layout("input0", input0_layout),
            input_layout("input1", input1_layout),
            gemm("gemm", {input_info("input0"), input_info("input1")}, data_types::f16, false, false, 1.0f, 0.0f),
            reorder("output", input_info("gemm"), format::bfyx, data_types::f32)
        );

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(true));
        network::ptr network = get_network(engine, topology, config, get_test_stream_ptr(), is_caching_test);

        network->set_input_data("input0", input0_mem);
        network->set_input_data("input1", input1_mem);

        auto outputs = network->execute();
        auto output_mem = outputs.at("output").get_memory();
        cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_mem, get_test_stream());

        // Compute CPU reference with double precision
        std::vector<double> ref_output(batch_size * m_size * n_size, 0.0);

        for (size_t b = 0; b < batch_size; ++b) {
            for (size_t m = 0; m < m_size; ++m) {
                for (size_t n = 0; n < n_size; ++n) {
                    double sum = 0.0;
                    for (size_t k = 0; k < k_size; ++k) {
                        size_t idx0 = b * m_size * k_size + m * k_size + k;
                        size_t idx1 = b * k_size * n_size + k * n_size + n;
                        sum += static_cast<double>(input0_data[idx0]) * static_cast<double>(input1_data[idx1]);
                    }
                    ref_output[b * m_size * n_size + m * n_size + n] = sum;
                }
            }
        }

        // Very strict tolerance: 0.1% relative error
        const float tolerance = 0.001f;

        for (size_t i = 0; i < ref_output.size(); ++i) {
            float gpu_val = output_ptr[i];
            float cpu_val = static_cast<float>(ref_output[i]);

            float max_val = std::max(std::abs(gpu_val), std::abs(cpu_val));
            float abs_error = std::abs(gpu_val - cpu_val);
            float rel_error = max_val > 1e-9f ? (abs_error / max_val) : abs_error;

            ASSERT_LE(rel_error, tolerance)
                << "Mismatch at index " << i
                << ": GPU=" << gpu_val
                << ", CPU=" << cpu_val
                << ", RelError=" << rel_error
                << " (expected < " << tolerance << ")";
        }
    }

    // Accuracy of the static FP16 gemm_tiled_opt kernel over a long K: the products of each K tile (SIMD width, 8 or 16)
    // are accumulated in FP16, and each tile partial sum is merged into a float running sum.
    // - The first 16 products of every output sum to 64..144 (magnitudes 2..3 x 2..3, signs alternating by row and column).
    // - Every later K tile adds less than 0.03 (products 0.125 x 0.015), less than half of the FP16 ULP of the running sum
    //   (0.03125 at 64): a pure FP16 running sum stagnates and loses about 5.7 over K = 3072. Each product and each tile
    //   partial sum is a normal FP16 value, so the FP16 tile partial sums lose less than 0.03 in total.
    // - The products of the K leftover (K % 16 != 0) are large too, so that the leftover tile must be merged as well.
    void test_fp16_k_tile_accumulation_accuracy(size_t batch_size, size_t m_size, size_t n_size, size_t k_size,
                                                bool transpose_input0, bool transpose_input1) {
        tests::random_generator rg;
        rg.set_seed(GET_SUITE_NAME);

        auto& engine = get_test_engine();

        const size_t k_full_tiles_end = k_size / 16 * 16;
        auto is_large = [&](size_t k) { return k < 16 || k >= k_full_tiles_end; };
        auto row_sign = [](size_t m) { return m % 2 == 0 ? 1.0f : -1.0f; };
        auto col_sign = [](size_t n) { return n % 2 == 0 ? -1.0f : 1.0f; };

        // Logical A [batch, M, K] and B [batch, K, N]
        auto a_large = rg.generate_random_1d<float>(batch_size * m_size * k_size, 2, 3, 2);
        auto b_large = rg.generate_random_1d<float>(batch_size * k_size * n_size, 2, 3, 2);
        std::vector<ov::float16> a(a_large.size());
        std::vector<ov::float16> b(b_large.size());
        std::vector<ov::float16> input0_data(a.size());
        std::vector<ov::float16> input1_data(b.size());
        for (size_t bi = 0; bi < batch_size; ++bi) {
            for (size_t m = 0; m < m_size; ++m) {
                for (size_t k = 0; k < k_size; ++k) {
                    const size_t idx = (bi * m_size + m) * k_size + k;
                    a[idx] = ov::float16(row_sign(m) * (is_large(k) ? a_large[idx] : 0.125f));
                    input0_data[transpose_input0 ? (bi * k_size + k) * m_size + m : idx] = a[idx];
                }
            }
            for (size_t k = 0; k < k_size; ++k) {
                for (size_t n = 0; n < n_size; ++n) {
                    const size_t idx = (bi * k_size + k) * n_size + n;
                    b[idx] = ov::float16(col_sign(n) * (is_large(k) ? b_large[idx] : 0.015f));
                    input1_data[transpose_input1 ? (bi * n_size + n) * k_size + k : idx] = b[idx];
                }
            }
        }

        auto input0_shape = transpose_input0 ? ov::Shape{batch_size, 1, k_size, m_size} : ov::Shape{batch_size, 1, m_size, k_size};
        auto input1_shape = transpose_input1 ? ov::Shape{batch_size, 1, n_size, k_size} : ov::Shape{batch_size, 1, k_size, n_size};
        auto input0_layout = layout{ov::PartialShape(input0_shape), data_types::f16, format::bfyx};
        auto input1_layout = layout{ov::PartialShape(input1_shape), data_types::f16, format::bfyx};
        auto input0_mem = engine.allocate_memory(input0_layout);
        auto input1_mem = engine.allocate_memory(input1_layout);
        set_values(input0_mem, input0_data);
        set_values(input1_mem, input1_data);

        topology topology;
        topology.add(input_layout("input0", input0_layout),
                     input_layout("input1", input1_layout),
                     gemm("gemm", {input_info("input0"), input_info("input1")}, data_types::f16, transpose_input0, transpose_input1, 1.0f, 0.0f));

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(true));
        ov::intel_gpu::ImplementationDesc gemm_impl = { format::bfyx, "gemm_tiled_opt", impl_types::ocl };
        config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"gemm", gemm_impl} }));
        network::ptr network = get_network(engine, topology, config, get_test_stream_ptr(), false);
        network->set_input_data("input0", input0_mem);
        network->set_input_data("input1", input1_mem);

        auto inst = network->get_primitive("gemm");
        auto impl = inst->get_impl();
        ASSERT_TRUE(impl != nullptr);
        ASSERT_FALSE(impl->is_dynamic());
        ASSERT_EQ(impl->get_kernel_name(), "gemm_tiled_opt");

        auto outputs = network->execute();
        auto output_mem = outputs.at("gemm").get_memory();
        cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output_mem, get_test_stream());
        ASSERT_EQ(output_ptr.size(), batch_size * m_size * n_size);

        // Reference in double from the FP16 inputs
        std::vector<double> ref(batch_size * m_size * n_size, 0.0);
        for (size_t bi = 0; bi < batch_size; ++bi) {
            for (size_t m = 0; m < m_size; ++m) {
                double* ref_row = &ref[(bi * m_size + m) * n_size];
                for (size_t k = 0; k < k_size; ++k) {
                    const double a_val = static_cast<float>(a[(bi * m_size + m) * k_size + k]);
                    const ov::float16* b_row = &b[(bi * k_size + k) * n_size];
                    for (size_t n = 0; n < n_size; ++n) {
                        ref_row[n] += a_val * static_cast<float>(b_row[n]);
                    }
                }
            }
        }

        // |ref| < 256: the FP16 output rounds by up to 0.0625, and the FP16 tile partial sums lose less than 0.03.
        const float tolerance = 0.125f;
        for (size_t i = 0; i < ref.size(); ++i) {
            ASSERT_NEAR(static_cast<float>(output_ptr[i]), ref[i], tolerance)
                << "b=" << i / (m_size * n_size) << " m=" << i / n_size % m_size << " n=" << i % n_size;
        }
    }

    // Precision limits of the FP16 K-tile accumulation of the static FP16 gemm_tiled_opt kernel (see gemm_tiled_opt.cl):
    // the exact result fits in FP16, but terms are lost inside a K tile. A[b, m, k] = a_of_k(k) and B[b, k, n] = b_of_k(k),
    // so every output is the same dot product. The patterns have a period of 8 in K, so that SIMD8 and SIMD16 K tiles give
    // the same result. The output must be `expected`, the result of the documented limit, instead of `exact`: a change of
    // these limits must also update the comment in the kernel.
    void test_fp16_k_tile_accumulation_limit(size_t batch_size, size_t m_size, size_t n_size, size_t k_size,
                                             const std::function<float(size_t)>& a_of_k,
                                             const std::function<float(size_t)>& b_of_k,
                                             double exact, float expected) {
        auto& engine = get_test_engine();

        std::vector<ov::float16> a_k(k_size);
        std::vector<ov::float16> b_k(k_size);
        double exact_ref = 0.0;
        for (size_t k = 0; k < k_size; ++k) {
            a_k[k] = ov::float16(a_of_k(k));
            b_k[k] = ov::float16(b_of_k(k));
            exact_ref += static_cast<double>(static_cast<float>(a_k[k])) * static_cast<float>(b_k[k]);
        }
        ASSERT_NEAR(exact_ref, exact, 0.001 * std::abs(exact));
        ASSERT_LE(std::abs(exact_ref), 65504.0) << "The exact result must fit in FP16";

        std::vector<ov::float16> input0_data(batch_size * m_size * k_size);
        std::vector<ov::float16> input1_data(batch_size * k_size * n_size);
        for (size_t i = 0; i < input0_data.size(); ++i) {
            input0_data[i] = a_k[i % k_size];
        }
        for (size_t i = 0; i < input1_data.size(); ++i) {
            input1_data[i] = b_k[i / n_size % k_size];
        }

        auto input0_layout = layout{ov::PartialShape(ov::Shape{batch_size, 1, m_size, k_size}), data_types::f16, format::bfyx};
        auto input1_layout = layout{ov::PartialShape(ov::Shape{batch_size, 1, k_size, n_size}), data_types::f16, format::bfyx};
        auto input0_mem = engine.allocate_memory(input0_layout);
        auto input1_mem = engine.allocate_memory(input1_layout);
        set_values(input0_mem, input0_data);
        set_values(input1_mem, input1_data);

        topology topology;
        topology.add(input_layout("input0", input0_layout),
                     input_layout("input1", input1_layout),
                     gemm("gemm", {input_info("input0"), input_info("input1")}, data_types::f16, false, false, 1.0f, 0.0f));

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(true));
        ov::intel_gpu::ImplementationDesc gemm_impl = { format::bfyx, "gemm_tiled_opt", impl_types::ocl };
        config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"gemm", gemm_impl} }));
        network::ptr network = get_network(engine, topology, config, get_test_stream_ptr(), false);
        network->set_input_data("input0", input0_mem);
        network->set_input_data("input1", input1_mem);

        auto impl = network->get_primitive("gemm")->get_impl();
        ASSERT_TRUE(impl != nullptr);
        ASSERT_FALSE(impl->is_dynamic());
        ASSERT_EQ(impl->get_kernel_name(), "gemm_tiled_opt");

        auto outputs = network->execute();
        cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(outputs.at("gemm").get_memory(), get_test_stream());
        ASSERT_EQ(output_ptr.size(), batch_size * m_size * n_size);
        for (size_t i = 0; i < output_ptr.size(); ++i) {
            ASSERT_EQ(static_cast<float>(output_ptr[i]), expected) << "index " << i << ", exact result " << exact_ref;
        }
    }

    void set_default_shapes(size_t num_dims, std::vector<size_t>& BMKN, ov::Shape& input0_shape_default, ov::Shape& input1_shape_default, ov::Shape& output_shape_default) {
        size_t BATCH_SIZE = BMKN[0];
        size_t M_SIZE = BMKN[1];
        size_t K_SIZE = BMKN[2];
        size_t N_SIZE = BMKN[3];
        if (num_dims == 1) {
            input0_shape_default = { K_SIZE };
            input1_shape_default = { K_SIZE, N_SIZE };
            output_shape_default = { 1, N_SIZE };
        } else if (num_dims == 2) {
            input0_shape_default = { M_SIZE, K_SIZE };
            input1_shape_default = { K_SIZE, N_SIZE };
            output_shape_default = { M_SIZE, N_SIZE };
        } else if (num_dims == 3) {
            input0_shape_default = { BATCH_SIZE, M_SIZE, K_SIZE };
            input1_shape_default = { BATCH_SIZE, K_SIZE, N_SIZE };
            output_shape_default = { BATCH_SIZE, M_SIZE, N_SIZE };
        } else if (num_dims == 4) {
            input0_shape_default = { BATCH_SIZE, 1, M_SIZE, K_SIZE};
            input1_shape_default = { BATCH_SIZE, 1, K_SIZE, N_SIZE};
            output_shape_default = { BATCH_SIZE, 1, M_SIZE, N_SIZE };
        }
    }

    void test_transpose_matmul_f32(size_t num_dims,
                                   bool is_input_dynamic,
                                   bool is_caching_test,
                                   std::vector<size_t> BMKN,
                                   std::vector<int64_t> input0_order,
                                   std::vector<int64_t> input1_order,
                                   std::vector<int64_t> output_order = {}) {
        tests::random_generator rg;
        rg.set_seed(GET_SUITE_NAME);

        auto& engine = get_test_engine();
        ov::Shape input0_shape_default;
        ov::Shape input1_shape_default;
        ov::Shape output_shape_default;
        ov::Shape beam_table_shape;
        cldnn::layout input0_layout;
        cldnn::layout input1_layout;

        set_default_shapes(num_dims, BMKN, input0_shape_default, input1_shape_default, output_shape_default);
        ov::Shape input0_shape(input0_shape_default.size());
        ov::Shape input1_shape(input1_shape_default.size());
        ov::Shape output_shape(output_shape_default.size());

        for (size_t dim = 0; dim < input0_shape_default.size(); ++dim) {
            input0_shape[input0_order[dim]] = input0_shape_default[dim];
        }

        for (size_t dim = 0; dim < input1_shape_default.size(); ++dim) {
            input1_shape[input1_order[dim]] = input1_shape_default[dim];
        }

        if (!output_order.empty()) {
            for (size_t dim = 0; dim < output_shape_default.size(); ++dim) {
                output_shape[output_order[dim]] = output_shape_default[dim];
            }
        }

        if (is_input_dynamic) {
            input0_layout = layout{ov::PartialShape::dynamic(input0_shape.size()), data_types::f32, format::bfyx};
            input1_layout = layout{ov::PartialShape::dynamic(input1_shape.size()), data_types::f32, format::bfyx};
        } else {
            input0_layout = layout{ov::PartialShape(input0_shape), data_types::f32, format::bfyx};
            input1_layout = layout{ov::PartialShape(input1_shape), data_types::f32, format::bfyx};
        }

        auto input0_mem = engine.allocate_memory(layout{ov::PartialShape(input0_shape), data_types::f32, format::bfyx});
        auto input1_mem = engine.allocate_memory(layout{ov::PartialShape(input1_shape), data_types::f32, format::bfyx});

        auto input_0_data = rg.generate_random_1d<float>(ov::shape_size(input0_shape), -2, 2);
        auto input_1_data = rg.generate_random_1d<float>(ov::shape_size(input1_shape), -2, 2);

        set_values(input0_mem, input_0_data);
        set_values(input1_mem, input_1_data);

        topology topology;
        topology.add(input_layout("input0", input0_layout),
                     input_layout("input1", input1_layout),
                     gemm("gemm", { input_info("input0"), input_info("input1") }, data_types::f32, input0_order, input1_order, output_order)
        );

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(true));
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        network::ptr network = get_network(engine, topology, config, get_test_stream_ptr(), is_caching_test);
        network->set_input_data("input0", input0_mem);
        network->set_input_data("input1", input1_mem);

        auto inst = network->get_primitive("gemm");
        auto impl = inst->get_impl();
        ASSERT_TRUE(impl != nullptr);
        ASSERT_TRUE(impl->is_dynamic() == is_input_dynamic);

        auto outputs = network->execute();

        auto output_mem = outputs.at("gemm").get_memory();
        cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_mem, get_test_stream());

        std::vector<float> ref_out_data;
        ref_out_data.resize(ov::shape_size(output_shape_default));

        std::vector<float> ref_input_0_data(input_0_data.size());
        std::vector<float> ref_input_1_data(input_1_data.size());

        ov::reference::transpose((const char *)(input_0_data.data()),
                                 (char *)(ref_input_0_data.data()),
                                 input0_shape,
                                 sizeof(float),
                                 input0_order,
                                 input0_shape_default);

        ov::reference::transpose((const char *)(input_1_data.data()),
                                 (char *)(ref_input_1_data.data()),
                                 input1_shape,
                                 sizeof(float),
                                 input1_order,
                                 input1_shape_default);

        ov::reference::matmul<float>(ref_input_0_data.data(),
                                     ref_input_1_data.data(),
                                     ref_out_data.data(),
                                     input0_shape_default,
                                     input1_shape_default,
                                     output_shape_default,
                                     false,
                                     false);

        if (!output_order.empty()) {
            std::vector<float> out_data_transposed(ov::shape_size(output_shape_default));

            ov::reference::transpose((const char *)(ref_out_data.data()),
                                    (char *)(out_data_transposed.data()),
                                    output_shape_default,
                                    sizeof(float),
                                    output_order,
                                    output_shape);

            ref_out_data = out_data_transposed;
        }

        ASSERT_EQ(output_ptr.size(), ref_out_data.size());

        const auto abs_error = 0.0001;
        for (uint32_t i = 0; i < ref_out_data.size(); ++i) {
            ASSERT_NEAR(output_ptr[i], ref_out_data[i], abs_error) << "at " << i;
        }
    }

    void test_transpose_matmul_1d_weight(bool is_input_dynamic, size_t M) {
        tests::random_generator rg;
        rg.set_seed(GET_SUITE_NAME);

        auto& engine = get_test_engine();

        const size_t K = 33;
        ov::Shape in0_shape = {M, K};
        ov::Shape in1_shape = {K};

        auto in0_layout = is_input_dynamic
            ? layout{ov::PartialShape::dynamic(in0_shape.size()), data_types::f32, format::bfyx}
            : layout{ov::PartialShape(in0_shape), data_types::f32, format::bfyx};
        auto in1_layout = is_input_dynamic
            ? layout{ov::PartialShape::dynamic(in1_shape.size()), data_types::f32, format::bfyx}
            : layout{ov::PartialShape(in1_shape), data_types::f32, format::bfyx};
        auto input0_mem = engine.allocate_memory(layout{ov::PartialShape(in0_shape), data_types::f32, format::bfyx});
        auto input1_mem = engine.allocate_memory(layout{ov::PartialShape(in1_shape), data_types::f32, format::bfyx});

        auto input0_data = rg.generate_random_1d<float>(ov::shape_size(in0_shape), -2, 2);
        auto input1_data = rg.generate_random_1d<float>(ov::shape_size(in1_shape), -2, 2);
        set_values(input0_mem, input0_data);
        set_values(input1_mem, input1_data);

        topology topology;
        topology.add(input_layout("input0", in0_layout),
                     input_layout("input1", in1_layout),
                     gemm("gemm", { input_info("input0"), input_info("input1") },
                          data_types::f32, false, true, 1.0f, 0.0f, 2, 1)
        );

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(true));
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        ov::intel_gpu::ImplementationDesc gemm_impl = { format::bfyx, "gemm_tiled_opt", impl_types::ocl };
        config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"gemm", gemm_impl} }));
        network::ptr network = get_network(engine, topology, config, get_test_stream_ptr(), false);
        network->set_input_data("input0", input0_mem);
        network->set_input_data("input1", input1_mem);

        if (is_input_dynamic) {
            auto inst = network->get_primitive("gemm");
            auto impl = inst->get_impl();
            ASSERT_TRUE(impl != nullptr);
            ASSERT_TRUE(impl->is_dynamic());
        }

        auto outputs = network->execute();
        auto output_mem = outputs.at("gemm").get_memory();
        cldnn::mem_lock<float> output_ptr(output_mem, get_test_stream());

        ov::Shape out_shape = {M};
        std::vector<float> ref_out(M, 0.f);
        ov::reference::matmul<float>(input0_data.data(),
                                     input1_data.data(),
                                     ref_out.data(),
                                     in0_shape,
                                     in1_shape,
                                     out_shape,
                                     false,
                                     true);

        ASSERT_EQ(output_ptr.size(), ref_out.size());
        for (size_t i = 0; i < ref_out.size(); ++i) {
            ASSERT_NEAR(output_ptr[i], ref_out[i], 0.001f) << "at " << i;
        }
    }

    void test_transpose_matmul_f16(size_t num_dims, bool is_input_dynamic, bool is_caching_test, std::vector<size_t> BMKN, std::vector<int64_t> input0_order, std::vector<int64_t> input1_order, const double abs_error = 0.0001) {
        tests::random_generator rg;
        rg.set_seed(GET_SUITE_NAME);

        auto& engine = get_test_engine();
        ov::Shape input0_shape_default;
        ov::Shape input1_shape_default;
        ov::Shape output_shape_default;
        ov::Shape beam_table_shape;
        cldnn::layout input0_layout;
        cldnn::layout input1_layout;

        set_default_shapes(num_dims, BMKN, input0_shape_default, input1_shape_default, output_shape_default);
        ov::Shape input0_shape(input0_shape_default.size());
        ov::Shape input1_shape(input1_shape_default.size());

        for (size_t dim = 0; dim < input0_shape_default.size(); ++dim) {
            input0_shape[input0_order[dim]] = input0_shape_default[dim];
        }

        for (size_t dim = 0; dim < input1_shape_default.size(); ++dim) {
            input1_shape[input1_order[dim]] = input1_shape_default[dim];
        }

        if (is_input_dynamic) {
            input0_layout = layout{ov::PartialShape::dynamic(input0_shape.size()), data_types::f16, format::bfyx};
            input1_layout = layout{ov::PartialShape::dynamic(input1_shape.size()), data_types::f16, format::bfyx};
        } else {
            input0_layout = layout{ov::PartialShape(input0_shape), data_types::f16, format::bfyx};
            input1_layout = layout{ov::PartialShape(input1_shape), data_types::f16, format::bfyx};
        }

        auto input0_mem = engine.allocate_memory(layout{ov::PartialShape(input0_shape), data_types::f16, format::bfyx});
        auto input1_mem = engine.allocate_memory(layout{ov::PartialShape(input1_shape), data_types::f16, format::bfyx});

        auto input_0_data = rg.generate_random_1d<ov::float16>(ov::shape_size(input0_shape), -2, 2);
        auto input_1_data = rg.generate_random_1d<ov::float16>(ov::shape_size(input1_shape), -2, 2);

        set_values(input0_mem, input_0_data);
        set_values(input1_mem, input_1_data);

        topology topology;
        topology.add(input_layout("input0", input0_layout),
                     input_layout("input1", input1_layout),
                     gemm("gemm", { input_info("input0"), input_info("input1") }, data_types::f16, input0_order, input1_order)
        );

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(true));
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        network::ptr network = get_network(engine, topology, config, get_test_stream_ptr(), is_caching_test);
        network->set_input_data("input0", input0_mem);
        network->set_input_data("input1", input1_mem);

        if (!engine.get_device_info().supports_immad) {
            auto inst = network->get_primitive("gemm");
            auto impl = inst->get_impl();
            ASSERT_TRUE(impl != nullptr);
            ASSERT_TRUE(impl->is_dynamic() == is_input_dynamic);
        }

        auto outputs = network->execute();

        auto output_mem = outputs.at("gemm").get_memory();
        cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output_mem, get_test_stream());

        std::vector<ov::float16> ref_out_data;
        ref_out_data.resize(ov::shape_size(output_shape_default));

        std::vector<ov::float16> ref_input_0_data(input_0_data.size());
        std::vector<ov::float16> ref_input_1_data(input_1_data.size());

        ov::reference::transpose((const char *)(input_0_data.data()),
                                 (char *)(ref_input_0_data.data()),
                                 input0_shape,
                                 sizeof(ov::float16),
                                 input0_order,
                                 input0_shape_default);

        ov::reference::transpose((const char *)(input_1_data.data()),
                                 (char *)(ref_input_1_data.data()),
                                 input1_shape,
                                 sizeof(ov::float16),
                                 input1_order,
                                 input1_shape_default);

        ov::reference::matmul<ov::float16>(ref_input_0_data.data(),
                                     ref_input_1_data.data(),
                                     ref_out_data.data(),
                                     input0_shape_default,
                                     input1_shape_default,
                                     output_shape_default,
                                     false,
                                     false);

        ASSERT_EQ(output_ptr.size(), ref_out_data.size());

        for (uint32_t i = 0; i < ref_out_data.size(); ++i) {
            ASSERT_NEAR(output_ptr[i], ref_out_data[i], abs_error) << "at " << i;
        }
    }

    void test_dynamic_static_broadcast_3dim(std::vector<size_t> BMKN, bool is_caching_test, const double abs_error = 0.0001) {
        tests::random_generator rg;
        rg.set_seed(GET_SUITE_NAME);

        auto& engine = get_test_engine();
        cldnn::layout input0_layout;
        cldnn::layout input1_layout;

        std::vector<int64_t> input0_order = {0, 1, 2};
        std::vector<int64_t> input1_order = {0, 1, 2};
        std::vector<int64_t> output_order = {0, 1, 2};

        size_t BATCH_SIZE = BMKN[0];
        size_t M_SIZE = BMKN[1];
        size_t K_SIZE = BMKN[2];
        size_t N_SIZE = BMKN[3];

        ov::Shape input0_shape = { BATCH_SIZE, M_SIZE, K_SIZE };
        ov::Shape input1_shape = {          1, K_SIZE, N_SIZE };
        ov::Shape output_shape = { BATCH_SIZE, M_SIZE, N_SIZE };

        input0_layout = layout{ov::PartialShape::dynamic(input0_shape.size()), data_types::f16, format::bfyx};
        input1_layout = layout{ov::PartialShape(input1_shape), data_types::f16, format::bfyx};

        auto input0_mem = engine.allocate_memory(layout{ov::PartialShape(input0_shape), data_types::f16, format::bfyx});
        auto input1_mem = engine.allocate_memory(layout{ov::PartialShape(input1_shape), data_types::f16, format::bfyx});

        auto input_0_data = rg.generate_random_1d<ov::float16>(ov::shape_size(input0_shape), -2, 2);
        auto input_1_data = rg.generate_random_1d<ov::float16>(ov::shape_size(input1_shape), -2, 2);

        set_values(input0_mem, input_0_data);
        set_values(input1_mem, input_1_data);

        topology topology;
        topology.add(input_layout("input0", input0_layout),
                     input_layout("input1", input1_layout),
                     gemm("gemm", { input_info("input0"), input_info("input1") }, data_types::f16, input0_order, input1_order, output_order)
        );

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(true));
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        network::ptr network = get_network(engine, topology, config, get_test_stream_ptr(), is_caching_test);
        network->set_input_data("input0", input0_mem);
        network->set_input_data("input1", input1_mem);

        auto outputs = network->execute();

        auto output_mem = outputs.at("gemm").get_memory();
        cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output_mem, get_test_stream());

        std::vector<ov::float16> ref_out_data;
        ref_out_data.resize(ov::shape_size(output_shape));

        ov::reference::matmul<ov::float16>(input_0_data.data(),
                                     input_1_data.data(),
                                     ref_out_data.data(),
                                     input0_shape,
                                     input1_shape,
                                     output_shape,
                                     false,
                                     false);

        ASSERT_EQ(output_ptr.size(), ref_out_data.size());

        for (uint32_t i = 0; i < ref_out_data.size(); ++i) {
            ASSERT_NEAR(output_ptr[i], ref_out_data[i], abs_error) << "at " << i;
        }
    }

    // Same as test_dynamic_static_broadcast_3dim, but the batch which has to be broadcast
    // belongs to the *first* input: [1, M, K] x [B, K, N] -> [B, M, N].
    // gemm_inst::transform_output_layout seeds the output shape from input0, so only this
    // direction exposes a missing batch broadcast in it.
    void test_static_dynamic_broadcast_3dim_in0(std::vector<size_t> BMKN, bool is_caching_test, const double abs_error = 0.0001) {
        tests::random_generator rg;
        rg.set_seed(GET_SUITE_NAME);

        auto& engine = get_test_engine();

        std::vector<int64_t> input0_order = {0, 1, 2};
        std::vector<int64_t> input1_order = {0, 1, 2};
        std::vector<int64_t> output_order = {0, 1, 2};

        size_t BATCH_SIZE = BMKN[0];
        size_t M_SIZE = BMKN[1];
        size_t K_SIZE = BMKN[2];
        size_t N_SIZE = BMKN[3];

        ov::Shape input0_shape = {          1, M_SIZE, K_SIZE };
        ov::Shape input1_shape = { BATCH_SIZE, K_SIZE, N_SIZE };
        ov::Shape output_shape = { BATCH_SIZE, M_SIZE, N_SIZE };

        auto input0_layout = layout{ov::PartialShape(input0_shape), data_types::f16, format::bfyx};
        auto input1_layout = layout{ov::PartialShape::dynamic(input1_shape.size()), data_types::f16, format::bfyx};

        auto input0_mem = engine.allocate_memory(layout{ov::PartialShape(input0_shape), data_types::f16, format::bfyx});
        auto input1_mem = engine.allocate_memory(layout{ov::PartialShape(input1_shape), data_types::f16, format::bfyx});

        auto input_0_data = rg.generate_random_1d<ov::float16>(ov::shape_size(input0_shape), -2, 2);
        auto input_1_data = rg.generate_random_1d<ov::float16>(ov::shape_size(input1_shape), -2, 2);

        set_values(input0_mem, input_0_data);
        set_values(input1_mem, input_1_data);

        topology topology;
        topology.add(input_layout("input0", input0_layout),
                     input_layout("input1", input1_layout),
                     gemm("gemm", { input_info("input0"), input_info("input1") }, data_types::f16, input0_order, input1_order, output_order)
        );

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(true));
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        network::ptr network = get_network(engine, topology, config, get_test_stream_ptr(), is_caching_test);
        network->set_input_data("input0", input0_mem);
        network->set_input_data("input1", input1_mem);

        auto outputs = network->execute();

        auto output_mem = outputs.at("gemm").get_memory();
        cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output_mem, get_test_stream());

        std::vector<ov::float16> ref_out_data;
        ref_out_data.resize(ov::shape_size(output_shape));

        ov::reference::matmul<ov::float16>(input_0_data.data(),
                                     input_1_data.data(),
                                     ref_out_data.data(),
                                     input0_shape,
                                     input1_shape,
                                     output_shape,
                                     false,
                                     false);

        ASSERT_EQ(output_ptr.size(), ref_out_data.size());

        for (uint32_t i = 0; i < ref_out_data.size(); ++i) {
            ASSERT_NEAR(output_ptr[i], ref_out_data[i], abs_error) << "at " << i;
        }
    }
};

TEST_F(gemm_gpu_tests, basic_bfyx_t2_inplace_crop_with_pad) {
    this->test_basic_bfyx_t2_inplace_crop_with_pad(false);
}

TEST_F(gemm_gpu_tests, dynamic) {
    this->test_dynamic(false);
}

TEST_F(gemm_gpu_tests, dynamic_padding_all_dim) {
    this->test_dynamic_padding(false, false);
}

TEST_F(gemm_gpu_tests, dynamic_padding_n_dim_only) {
    this->test_dynamic_padding(false, true);
}

#ifndef ENABLE_ONEDNN_FOR_GPU
// Disable onednn test because onednn does not support format_tag::cbda, format_tag::badc.
TEST_F(gemm_gpu_tests, dynamic_padding_w_transpose_order_all_dim) {
    this->test_dynamic_padding_w_transpose_order(false, false);
}

TEST_F(gemm_gpu_tests, dynamic_padding_w_transpose_order_n_dim_only) {
    this->test_dynamic_padding_w_transpose_order(false, true);
}
#endif

TEST_F(gemm_gpu_tests, dynamic_multi_inference_same_shape) {
    this->test_dynamic_multi_inference_same_shape(false);
}

TEST_F(gemm_gpu_tests, dynamic_multi_inference_different_shape) {
    this->test_dynamic_multi_inference_different_shape(false);
}

#ifdef ENABLE_ONEDNN_FOR_GPU
TEST_F(gemm_gpu_tests, dynamic_onednn_concurrent_scratchpad) {
    auto& engine = get_test_engine();
    const auto& info = engine.get_device_info();
    if (!info.supports_immad || info.arch == gpu_arch::unknown)
        GTEST_SKIP() << "oneDNN GEMM is not supported on this device";

    constexpr size_t m = 64, k = 128, n = 128;
    const layout dynamic_input{ov::PartialShape{1, 1, ov::Dimension(1, 128), k}, data_types::f16, format::bfyx};
    const layout input_layout_value{ov::PartialShape{1, 1, m, k}, data_types::f16, format::bfyx};
    const layout weights_layout{ov::PartialShape{1, 1, k, n}, data_types::f16, format::bfyx};
    topology topology(input_layout("input", dynamic_input),
                      input_layout("weights", weights_layout),
                      gemm("gemm", {input_info("input"), input_info("weights")},
                           data_types::f16, false, false, 1.f, 0.f, 4, 4));
    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::use_onednn(true));
    config.set_property(ov::intel_gpu::force_implementations(
        ov::intel_gpu::ImplForcingMap{{"gemm", {format::bfyx, "", impl_types::onednn}}}));
    auto prog = program::build_program(engine, topology, config);
    cldnn::network network0(prog, 0);
    cldnn::network network1(prog, 1);
    auto input0 = engine.allocate_memory(input_layout_value);
    auto input1 = engine.allocate_memory(input_layout_value);
    auto weights = engine.allocate_memory(weights_layout);
    set_values(input0, std::vector<ov::float16>(m * k, ov::float16(1.f)));
    set_values(input1, std::vector<ov::float16>(m * k, ov::float16(2.f)));
    set_values(weights, std::vector<ov::float16>(k * n, ov::float16(1.f)));
    network0.set_input_data("input", input0);
    network1.set_input_data("input", input1);
    network0.set_input_data("weights", weights);
    network1.set_input_data("weights", weights);

    for (size_t iteration = 0; iteration < 10; ++iteration) {
        auto outputs0 = network0.execute();
        auto outputs1 = network1.execute();
        auto output0 = outputs0.at("gemm").get_memory();
        auto output1 = outputs1.at("gemm").get_memory();
        for (auto* network : {&network0, &network1}) {
            auto* impl = network->get_primitive("gemm")->get_impl();
            ASSERT_NE(impl, nullptr);
            ASSERT_EQ(impl->m_manager->get_impl_type(), impl_types::onednn);
            ASSERT_EQ(impl->m_manager->get_shape_type(), shape_types::dynamic_shape);
            auto* onednn_impl = dynamic_cast<onednn::typed_primitive_onednn_impl<gemm>*>(impl);
            ASSERT_NE(onednn_impl, nullptr);
            EXPECT_EQ(onednn_impl->_pd.get_primitive_attr().get_scratchpad_mode(), dnnl::scratchpad_mode::user);
        }
        const auto& scratchpad0 = network0.get_primitive("gemm")->get_intermediates_memories();
        const auto& scratchpad1 = network1.get_primitive("gemm")->get_intermediates_memories();
        ASSERT_EQ(scratchpad0.size(), scratchpad1.size());
        if (!scratchpad0.empty()) {
            EXPECT_NE(scratchpad0[0]->buffer_ptr(), scratchpad1[0]->buffer_ptr());
        }
        mem_lock<ov::float16, mem_lock_type::read> result0(output0, network0.get_stream());
        mem_lock<ov::float16, mem_lock_type::read> result1(output1, network1.get_stream());
        ASSERT_EQ(result0.size(), m * n);
        ASSERT_EQ(result1.size(), m * n);
        for (size_t i = 0; i < m * n; ++i) {
            EXPECT_FLOAT_EQ(static_cast<float>(result0[i]), static_cast<float>(k));
            EXPECT_FLOAT_EQ(static_cast<float>(result1[i]), static_cast<float>(2 * k));
        }
    }
}

TEST_F(gemm_gpu_tests, dynamic_onednn_rejects_static_params) {
    auto& engine = get_test_engine();
    const auto& info = engine.get_device_info();
    if (!info.supports_immad || info.arch == gpu_arch::unknown)
        GTEST_SKIP() << "oneDNN GEMM is not supported on this device";

    const layout dynamic_matrix{ov::PartialShape{1, 1, ov::Dimension(1, 10), 2}, data_types::f16, format::bfyx};
    const layout matrix{ov::PartialShape{1, 1, 2, 2}, data_types::f16, format::bfyx};
    topology topology(input_layout("input0", dynamic_matrix),
                      input_layout("input1", matrix),
                      gemm("gemm", {input_info("input0"), input_info("input1")},
                           data_types::f16, false, false, 1.f, 0.f, 4, 4));
    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::use_onednn(true));
    auto prog = program::build_program(engine, topology, config, false, true);
    const auto& node = prog->get_node("gemm");
    auto params = *node.get_kernel_impl_params();
    ASSERT_TRUE(params.is_dynamic());
    params.input_layouts[0] = matrix;
    params.output_layouts[0] = matrix;
    ASSERT_FALSE(params.is_dynamic());
    ASSERT_TRUE(node.get_fused_primitives().empty());

    const onednn::GemmImplementationManager manager(shape_types::dynamic_shape);
    EXPECT_EQ(manager.create_impl(node, params), nullptr);
}

TEST_F(gemm_gpu_tests, dynamic_onednn_validates_bias_beta) {
    auto& engine = get_test_engine();
    const auto& info = engine.get_device_info();
    if (!info.supports_immad || info.arch == gpu_arch::unknown)
        GTEST_SKIP() << "oneDNN GEMM is not supported on this device";

    const layout dynamic_matrix{ov::PartialShape{1, 1, ov::Dimension(1, 10), 4}, data_types::f16, format::bfyx};
    const layout weights{ov::PartialShape{4, 2}, data_types::f16, format::bfyx};
    const layout bias{ov::PartialShape{2}, data_types::f16, format::bfyx};
    const onednn::GemmImplementationManager manager(shape_types::dynamic_shape);

    const auto validate = [&](bool with_bias, float beta) {
        topology topology;
        topology.add(input_layout("input0", dynamic_matrix));
        topology.add(input_layout("input1", weights));

        std::vector<input_info> gemm_inputs{input_info("input0"), input_info("input1")};
        if (with_bias) {
            topology.add(input_layout("bias", bias));
            gemm_inputs.emplace_back("bias");
        }
        topology.add(gemm("gemm", gemm_inputs, data_types::f16, false, false, 1.f, beta, 4, 2));

        auto config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        config.set_property(ov::intel_gpu::use_onednn(true));
        auto prog = program::build_program(engine, topology, config, false, true);
        return manager.validate_impl(prog->get_node("gemm"));
    };

    EXPECT_TRUE(validate(false, 0.f));
    EXPECT_TRUE(validate(true, 1.f));
    EXPECT_FALSE(validate(false, 1.f));
    EXPECT_FALSE(validate(true, 0.5f));
}

TEST_F(gemm_gpu_tests, onednn_gemm_ignores_bias_when_beta_is_zero) {
    auto& engine = get_test_engine();
    const auto& info = engine.get_device_info();
    if (!info.supports_immad || info.arch == gpu_arch::unknown)
        GTEST_SKIP() << "oneDNN GEMM is not supported on this device";

    const data_types data_type = data_types::f16;
    const layout bias_layout{ov::PartialShape{2}, data_type, format::bfyx};
    const auto run_case = [&](const layout& input0_layout, const layout& input1_layout, bool is_caching_test) {
        topology topology(input_layout("input0", input0_layout),
                          input_layout("input1", input1_layout),
                          input_layout("bias", bias_layout),
                          gemm("gemm",
                               {input_info("input0"), input_info("input1"), input_info("bias")},
                               data_type,
                               false,
                               false,
                               1.f,
                               0.f,
                               2,
                               2));
        auto config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        config.set_property(ov::intel_gpu::use_onednn(true));
        config.set_property(ov::intel_gpu::force_implementations(
            ov::intel_gpu::ImplForcingMap{{"gemm", {format::bfyx, "", impl_types::onednn}}}));
        auto network = get_network(engine, topology, config, get_test_stream_ptr(), is_caching_test);

        const layout actual_layout{ov::PartialShape{2, 2}, data_type, format::bfyx};
        auto input0 = engine.allocate_memory(actual_layout);
        auto input1 = engine.allocate_memory(actual_layout);
        auto bias = engine.allocate_memory(bias_layout);
        set_values(input0, std::vector<ov::float16>{1.f, 2.f, 3.f, 4.f});
        set_values(input1, std::vector<ov::float16>{5.f, 6.f, 7.f, 8.f});
        set_values(bias, std::vector<ov::float16>{100.f, 200.f});
        network->set_input_data("input0", input0);
        network->set_input_data("input1", input1);
        network->set_input_data("bias", bias);

        auto impl = network->get_primitive("gemm")->get_impl();
        ASSERT_NE(impl, nullptr);
        ASSERT_EQ(impl->m_manager->get_impl_type(), impl_types::onednn);

        auto outputs = network->execute();
        auto output = outputs.at("gemm").get_memory();
        mem_lock<ov::float16, mem_lock_type::read> output_ptr(output, get_test_stream());
        const std::vector<float> expected{19.f, 22.f, 43.f, 50.f};
        ASSERT_EQ(output_ptr.size(), expected.size());
        for (size_t i = 0; i < expected.size(); ++i)
            EXPECT_FLOAT_EQ(static_cast<float>(output_ptr[i]), expected[i]) << "at " << i;
    };

    const layout static_input{ov::PartialShape{2, 2}, data_type, format::bfyx};
    run_case(static_input, static_input, false);
    run_case(static_input, static_input, true);
    if (info.vendor_id != INTEL_VENDOR_ID) {
        run_case(layout{ov::PartialShape{2, ov::Dimension(1, 4)}, data_type, format::bfyx},
                 layout{ov::PartialShape{ov::Dimension(1, 4), 2}, data_type, format::bfyx},
                 false);
    }
}

TEST_F(gemm_gpu_tests, gemm_zero_reduction_with_bias) {
    auto& engine = get_test_engine();

    const data_types data_type = data_types::f16;
    const layout input0_static{ov::PartialShape{2, 0}, data_type, format::bfyx};
    const layout input1_static{ov::PartialShape{0, 3}, data_type, format::bfyx};
    const layout input0_dynamic{ov::PartialShape{2, ov::Dimension(0, 4)}, data_type, format::bfyx};
    const layout input1_dynamic{ov::PartialShape{ov::Dimension(0, 4), 3}, data_type, format::bfyx};
    const layout input0_transposed_dynamic{ov::PartialShape{ov::Dimension(0, 4), 2}, data_type, format::bfyx};
    const layout input1_transposed_dynamic{ov::PartialShape{3, ov::Dimension(0, 4)}, data_type, format::bfyx};
    const layout bias_layout{ov::PartialShape{3}, data_type, format::bfyx};

    const auto run_case = [&](const layout& input0_layout,
                              const layout& input1_layout,
                              bool has_bias,
                              float beta,
                              const std::vector<float>& expected,
                              bool transpose_inputs = false) {
        topology topology;
        topology.add(input_layout("input0", input0_layout));
        topology.add(input_layout("input1", input1_layout));

        std::vector<input_info> gemm_inputs{input_info("input0"), input_info("input1")};
        if (has_bias) {
            topology.add(input_layout("bias", bias_layout));
            gemm_inputs.emplace_back("bias");
        }
        if (transpose_inputs) {
            const std::vector<int64_t> transpose_order{1, 0};
            topology.add(gemm("gemm", gemm_inputs, data_type, transpose_order, transpose_order, {}, 1.f, beta));
        } else {
            topology.add(gemm("gemm", gemm_inputs, data_type, false, false, 1.f, beta, 2, 2));
        }

        auto config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        config.set_property(ov::intel_gpu::use_onednn(true));
        auto network = get_network(engine, topology, config, get_test_stream_ptr(), false);

        memory::ptr bias;
        if (has_bias) {
            bias = engine.allocate_memory(bias_layout);
            set_values(bias, std::vector<ov::float16>{1.f, 2.f, 3.f});
            network->set_input_data("bias", bias);
        }

        const auto check_output = [&](const std::vector<float>& values) {
            auto outputs = network->execute();
            auto output = outputs.at("gemm").get_memory();
            mem_lock<ov::float16, mem_lock_type::read> output_ptr(output, get_test_stream());
            ASSERT_EQ(output_ptr.size(), values.size());
            for (size_t i = 0; i < values.size(); ++i)
                EXPECT_FLOAT_EQ(static_cast<float>(output_ptr[i]), values[i]) << "at " << i;
        };

        if (input0_layout.is_dynamic()) {
            const layout input0_nonempty{ov::PartialShape{2, 2}, data_type, format::bfyx};
            const layout input1_nonempty{transpose_inputs ? ov::PartialShape{3, 2} : ov::PartialShape{2, 3},
                                         data_type,
                                         format::bfyx};
            auto input0 = engine.allocate_memory(input0_nonempty);
            auto input1 = engine.allocate_memory(input1_nonempty);
            set_values(input0, std::vector<ov::float16>(4, 0.f));
            set_values(input1, std::vector<ov::float16>(6, 0.f));
            network->set_input_data("input0", input0);
            network->set_input_data("input1", input1);
            check_output(expected);
        }

        const layout input0_actual{transpose_inputs ? ov::PartialShape{0, 2} : ov::PartialShape{2, 0}, data_type, format::bfyx};
        const layout input1_actual{transpose_inputs ? ov::PartialShape{3, 0} : ov::PartialShape{0, 3}, data_type, format::bfyx};
        auto input0 = engine.allocate_memory(input0_actual);
        auto input1 = engine.allocate_memory(input1_actual);
        network->set_input_data("input0", input0);
        network->set_input_data("input1", input1);

        check_output(expected);
        auto impl = network->get_primitive("gemm")->get_impl();
        ASSERT_NE(impl, nullptr);
        if (has_bias && beta != 0.0f) {
            EXPECT_EQ(impl->m_manager->get_impl_type(), impl_types::ocl);
        }
    };

    run_case(input0_static, input1_static, true, 1.f, {1.f, 2.f, 3.f, 1.f, 2.f, 3.f});
    run_case(input0_dynamic, input1_dynamic, true, 1.f, {1.f, 2.f, 3.f, 1.f, 2.f, 3.f});
    run_case(input0_dynamic, input1_dynamic, false, 0.f, {0.f, 0.f, 0.f, 0.f, 0.f, 0.f});
    run_case(input0_dynamic, input1_dynamic, true, 0.f, {0.f, 0.f, 0.f, 0.f, 0.f, 0.f});
    run_case(input0_transposed_dynamic,
             input1_transposed_dynamic,
             true,
             1.f,
             {1.f, 2.f, 3.f, 1.f, 2.f, 3.f},
             true);
    run_case(layout{ov::PartialShape{0, 2}, data_type, format::bfyx},
             layout{ov::PartialShape{3, 0}, data_type, format::bfyx},
             true,
             1.f,
             {1.f, 2.f, 3.f, 1.f, 2.f, 3.f},
             true);
}

TEST_F(gemm_gpu_tests, gemm_zero_reduction_indirect_with_bias) {
    auto& engine = get_test_engine();
    const data_types data_type = data_types::f16;
    const std::vector<int64_t> input0_order{0, 2, 3, 1};
    const std::vector<int64_t> input1_order{0, 1, 3, 2};

    topology topology;
    topology.add(input_layout("input0", layout{ov::PartialShape::dynamic(4), data_type, format::bfyx}),
                 input_layout("input1", layout{ov::PartialShape::dynamic(4), data_type, format::bfyx}),
                 input_layout("bias", layout{ov::PartialShape{3}, data_type, format::bfyx}),
                 input_layout("beam_table", layout{ov::PartialShape::dynamic(4), data_types::i32, format::bfyx}),
                 gemm("gemm",
                      {input_info("input0"), input_info("input1"), input_info("bias")},
                      input_info("beam_table"),
                      data_type,
                      input0_order,
                      input1_order,
                      {},
                      true,
                      false,
                      0,
                      1.0f,
                      1.0f));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::use_onednn(true));
    auto network = get_network(engine, topology, config, get_test_stream_ptr(), false);

    auto input0 = engine.allocate_memory(layout{ov::PartialShape{2, 0, 1, 2}, data_type, format::bfyx});
    auto input1 = engine.allocate_memory(layout{ov::PartialShape{2, 1, 3, 0}, data_type, format::bfyx});
    auto bias = engine.allocate_memory(layout{ov::PartialShape{3}, data_type, format::bfyx});
    auto beam_table = engine.allocate_memory(layout{ov::PartialShape{2, 0, 1, 1}, data_types::i32, format::bfyx});
    set_values(bias, std::vector<ov::float16>{1.f, 2.f, 3.f});
    network->set_input_data("input0", input0);
    network->set_input_data("input1", input1);
    network->set_input_data("bias", bias);
    network->set_input_data("beam_table", beam_table);

    auto outputs = network->execute();
    const auto& output = outputs.at("gemm").get_memory();
    mem_lock<ov::float16, mem_lock_type::read> output_ptr(output, get_test_stream());
    const std::vector<float> expected{1.f, 2.f, 3.f, 1.f, 2.f, 3.f,
                                      1.f, 2.f, 3.f, 1.f, 2.f, 3.f};
    ASSERT_EQ(output_ptr.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_FLOAT_EQ(static_cast<float>(output_ptr[i]), expected[i]) << "at " << i;
    }

    auto impl = network->get_primitive("gemm")->get_impl();
    ASSERT_NE(impl, nullptr);
    EXPECT_EQ(impl->m_manager->get_impl_type(), impl_types::ocl);
    EXPECT_EQ(impl->m_manager->get_shape_type(), shape_types::dynamic_shape);
}

TEST_F(gemm_gpu_tests, gemm_zero_reduction_legacy_rank_inputs_with_bias) {
    auto& engine = get_test_engine();
    const auto& info = engine.get_device_info();
    if (!info.supports_immad || info.arch == gpu_arch::unknown)
        GTEST_SKIP() << "oneDNN GEMM is not supported on this device";

    const data_types data_type = data_types::f16;
    const layout input0_layout{ov::PartialShape{2, 0, 1, 1}, data_type, format::bfyx};
    const layout input1_layout{ov::PartialShape{0, 3, 1, 1}, data_type, format::bfyx};
    const layout bias_layout{ov::PartialShape{2, 3, 1, 1}, data_type, format::bfyx};

    topology topology(input_layout("input0", input0_layout),
                      input_layout("input1", input1_layout),
                      input_layout("bias", bias_layout),
                      gemm("gemm",
                           {input_info("input0"), input_info("input1"), input_info("bias")},
                           data_type,
                           false,
                           false,
                           1.f,
                           1.f,
                           2,
                           2));
    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(false));
    config.set_property(ov::intel_gpu::use_onednn(true));
    auto prog = program::build_program(engine, topology, config, false, true);
    const auto& node = prog->get_node("gemm");
    const onednn::GemmImplementationManager manager(shape_types::static_shape);
    EXPECT_FALSE(manager.validate_impl(node));

    const layout nonempty_input0{ov::PartialShape{2, 2, 1, 1}, data_type, format::bfyx};
    const layout nonempty_input1{ov::PartialShape{2, 3, 1, 1}, data_type, format::bfyx};
    cldnn::topology nonempty_topology(input_layout("input0", nonempty_input0),
                                      input_layout("input1", nonempty_input1),
                                      input_layout("bias", bias_layout),
                                      gemm("gemm",
                                           {input_info("input0"), input_info("input1"), input_info("bias")},
                                           data_type,
                                           false,
                                           false,
                                           1.f,
                                           1.f,
                                           2,
                                           2));
    auto nonempty_prog = program::build_program(engine, nonempty_topology, config, false, true);
    EXPECT_TRUE(manager.validate_impl(nonempty_prog->get_node("gemm")));

    auto network = get_network(engine, topology, config, get_test_stream_ptr(), false);
    network->set_input_data("input0", engine.allocate_memory(input0_layout));
    network->set_input_data("input1", engine.allocate_memory(input1_layout));
    auto bias = engine.allocate_memory(bias_layout);
    set_values(bias, std::vector<ov::float16>{1.f, 2.f, 3.f, 4.f, 5.f, 6.f});
    network->set_input_data("bias", bias);

    const auto outputs = network->execute();
    const auto impl = network->get_primitive("gemm")->get_impl();
    ASSERT_NE(impl, nullptr);
    EXPECT_EQ(impl->m_manager->get_impl_type(), impl_types::ocl);

    const auto output = outputs.at("gemm").get_memory();
    mem_lock<ov::float16, mem_lock_type::read> output_ptr(output, get_test_stream());
    const std::vector<float> expected{1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
    ASSERT_EQ(output_ptr.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i)
        EXPECT_FLOAT_EQ(static_cast<float>(output_ptr[i]), expected[i]) << "at " << i;
}

TEST_F(gemm_gpu_tests, gemm_zero_reduction_legacy_rank1_input_with_bias) {
    auto& engine = get_test_engine();
    const data_types data_type = data_types::f16;
    const layout input0_layout{ov::PartialShape{0, 1, 1, 1}, data_type, format::bfyx};
    const layout input1_layout{ov::PartialShape{0, 3}, data_type, format::bfyx};
    const layout bias_layout{ov::PartialShape{1, 3}, data_type, format::bfyx};

    topology topology(input_layout("input0", input0_layout),
                      input_layout("input1", input1_layout),
                      input_layout("bias", bias_layout),
                      gemm("gemm",
                           {input_info("input0"), input_info("input1"), input_info("bias")},
                           data_type,
                           false,
                           false,
                           1.f,
                           1.f,
                           1,
                           2));
    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(false));
    config.set_property(ov::intel_gpu::use_onednn(true));
    auto network = get_network(engine, topology, config, get_test_stream_ptr(), false);
    const auto& node = network->get_program()->get_node("gemm");
    const auto transformed_inputs =
        gemm_inst::transform_input_layouts(node.as<gemm>().get_primitive(),
                                           {input0_layout, input1_layout, bias_layout},
                                           false);
    ASSERT_EQ(transformed_inputs[0].get_partial_shape(), ov::PartialShape({1, 1, 1, 0}));

    auto bias = engine.allocate_memory(bias_layout);
    set_values(bias, std::vector<ov::float16>{1.f, 2.f, 3.f});
    network->set_input_data("bias", bias);
    network->set_input_data("input0", engine.allocate_memory(input0_layout));
    network->set_input_data("input1", engine.allocate_memory(input1_layout));
    const auto outputs = network->execute();
    const auto output = outputs.at("gemm").get_memory();
    cldnn::mem_lock<ov::float16, cldnn::mem_lock_type::read> output_ptr(output, get_test_stream());
    const std::vector<float> expected{1.f, 2.f, 3.f};
    ASSERT_EQ(output_ptr.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_FLOAT_EQ(static_cast<float>(output_ptr[i]), expected[i]);
    }
}

TEST_F(gemm_gpu_tests, gemm_zero_reduction_with_unallocated_input_and_bias) {
    auto& engine = get_test_engine();

    const data_types data_type = data_types::f16;
    const layout input0_dynamic{ov::PartialShape{2, ov::Dimension(0, 4)}, data_type, format::bfyx};
    const layout input1_dynamic{ov::PartialShape{ov::Dimension(0, 4), 3}, data_type, format::bfyx};
    const layout bias_layout{ov::PartialShape{3}, data_type, format::bfyx};

    topology topology;
    topology.add(input_layout("input0", input0_dynamic));
    topology.add(activation("empty_input0", input_info("input0"), activation_func::relu));
    topology.add(input_layout("input1", input1_dynamic));
    topology.add(input_layout("bias", bias_layout));
    topology.add(gemm("gemm",
                      {input_info("empty_input0"), input_info("input1"), input_info("bias")},
                      data_type,
                      false,
                      false,
                      1.f,
                      1.f,
                      2,
                      2));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::use_onednn(true));
    auto network = get_network(engine, topology, config, get_test_stream_ptr(), false);

    const layout input0_actual{ov::PartialShape{2, 0}, data_type, format::bfyx};
    const layout input1_actual{ov::PartialShape{0, 3}, data_type, format::bfyx};
    network->set_input_data("input0", engine.allocate_memory(input0_actual));
    network->set_input_data("input1", engine.allocate_memory(input1_actual));

    auto bias = engine.allocate_memory(bias_layout);
    set_values(bias, std::vector<ov::float16>{1.f, 2.f, 3.f});
    network->set_input_data("bias", bias);

    auto empty_input0 = network->get_primitive("empty_input0");
    // Simulate an empty producer whose output was never allocated.
    empty_input0->clear_output_memory();
    ASSERT_EQ(empty_input0->output_memory_ptr(), nullptr);

    const auto outputs = network->execute();
    ASSERT_EQ(empty_input0->output_memory_ptr(), nullptr);
    const auto output = outputs.at("gemm").get_memory();
    mem_lock<ov::float16, mem_lock_type::read> output_ptr(output, get_test_stream());
    const std::vector<float> expected{1.f, 2.f, 3.f, 1.f, 2.f, 3.f};
    ASSERT_EQ(output_ptr.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i)
        EXPECT_FLOAT_EQ(static_cast<float>(output_ptr[i]), expected[i]) << "at " << i;

    const auto impl = network->get_primitive("gemm")->get_impl();
    ASSERT_NE(impl, nullptr);
    EXPECT_EQ(impl->m_manager->get_impl_type(), impl_types::ocl);
}

TEST_F(gemm_gpu_tests, dynamic_onednn_rejects_dynamic_input_padding) {
    auto& engine = get_test_engine();
    const auto& info = engine.get_device_info();
    if (!info.supports_immad || info.arch == gpu_arch::unknown)
        GTEST_SKIP() << "oneDNN GEMM is not supported on this device";

    const ov::PartialShape shape{1, 1, ov::Dimension(1, 10), 4};
    const padding dynamic_padding{{0, 0, 0, 0}, {0, 0, 0, 0}, padding::DynamicDimsMask("1000")};
    const onednn::GemmImplementationManager manager(shape_types::dynamic_shape);

    for (int padded_input = -1; padded_input < 2; ++padded_input) {
        SCOPED_TRACE(padded_input);
        const layout input0{shape, data_types::f16, format::bfyx, padded_input == 0 ? dynamic_padding : padding{}};
        const layout input1{shape, data_types::f16, format::bfyx, padded_input == 1 ? dynamic_padding : padding{}};
        topology topology(input_layout("input0", input0),
                          input_layout("input1", input1),
                          gemm("gemm", {input_info("input0"), input_info("input1")},
                               data_types::f16, false, true, 1.f, 0.f, 4, 4));
        auto config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        config.set_property(ov::intel_gpu::use_onednn(true));
        auto prog = program::build_program(engine, topology, config, false, true);
        const auto& node = prog->get_node("gemm");

        if (padded_input >= 0) {
            const auto& input_padding = node.get_input_layout(padded_input).data_padding;
            ASSERT_FALSE(static_cast<bool>(input_padding));
            ASSERT_TRUE(input_padding.is_dynamic());
        }
        EXPECT_EQ(manager.validate_impl(node), padded_input == -1);
    }
}

TEST_F(gemm_gpu_tests, onednn_rejects_bias_padding) {
    auto& engine = get_test_engine();
    const auto& info = engine.get_device_info();
    if (!info.supports_immad || info.arch == gpu_arch::unknown)
        GTEST_SKIP() << "oneDNN GEMM is not supported on this device";

    const std::vector<padding> paddings{
        {},
        padding{{0, 0, 0, 0}, {0, 0, 0, 1}},
        padding{{0, 0, 0, 1}, {0, 0, 0, 0}},
        padding{{0, 0, 0, 0}, {0, 0, 0, 0}, padding::DynamicDimsMask("1000")}};
    for (const auto shape_type : {shape_types::static_shape, shape_types::dynamic_shape}) {
        SCOPED_TRACE(shape_type == shape_types::static_shape ? "static" : "dynamic");
        const ov::PartialShape input_shape = shape_type == shape_types::static_shape
                                                 ? ov::PartialShape{1, 1, 2, 2}
                                                 : ov::PartialShape{1, 1, ov::Dimension(1, 3), 2};
        const layout input{input_shape, data_types::f16, format::bfyx};
        const layout weights{ov::PartialShape{1, 1, 2, 2}, data_types::f16, format::bfyx};
        const onednn::GemmImplementationManager manager(shape_type);

        for (size_t i = 0; i < paddings.size(); ++i) {
            SCOPED_TRACE(i);
            const layout bias{ov::PartialShape{1, 1, 2, 2}, data_types::f16, format::bfyx, paddings[i]};
            topology topology(input_layout("input", input),
                              input_layout("weights", weights),
                              input_layout("bias", bias),
                              gemm("gemm", {input_info("input"), input_info("weights"), input_info("bias")},
                                   data_types::f16, false, false, 1.f, 1.f, 4, 4));
            auto config = get_test_default_config(engine);
            config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
            config.set_property(ov::intel_gpu::use_onednn(true));
            auto prog = program::build_program(engine, topology, config, false, true);
            const auto& node = prog->get_node("gemm");
            auto params = *node.get_kernel_impl_params();

            EXPECT_EQ(manager.validate_impl(node), i == 0);
            if (i != 0) {
                EXPECT_EQ(manager.create_impl(node, params), nullptr);
                if (shape_type == shape_types::dynamic_shape) {
                    params.input_layouts[2].data_padding = {};
                    EXPECT_EQ(manager.create_impl(node, params), nullptr);
                }
            } else {
                for (size_t j : {1, 3}) {
                    params.input_layouts[2].data_padding = paddings[j];
                    EXPECT_EQ(manager.create_impl(node, params), nullptr);
                }
            }
        }
    }
}

TEST_F(gemm_gpu_tests, onednn_padded_bias_falls_back) {
    auto& engine = get_test_engine();
    const auto& info = engine.get_device_info();
    if (!info.supports_immad || info.arch == gpu_arch::unknown)
        GTEST_SKIP() << "oneDNN GEMM is not supported on this device";

    const layout matrix{ov::PartialShape{1, 1, 2, 2}, data_types::f16, format::bfyx};
    const std::vector<padding> paddings{
        padding{{0, 0, 0, 0}, {0, 0, 0, 1}},
        padding{{0, 0, 0, 1}, {0, 0, 0, 0}}};
    for (bool dynamic : {false, true}) {
        SCOPED_TRACE(dynamic ? "dynamic" : "static");
        for (const auto& bias_padding : paddings) {
            const layout input_dynamic{dynamic ? ov::PartialShape{1, 1, ov::Dimension(1, 3), 2}
                                               : matrix.get_partial_shape(),
                                       data_types::f16,
                                       format::bfyx};
            const layout bias_layout{matrix.get_partial_shape(), data_types::f16, format::bfyx, bias_padding};
            auto input = engine.allocate_memory(matrix);
            auto weights = engine.allocate_memory(matrix);
            auto bias = engine.allocate_memory(bias_layout);
            set_values(input, std::vector<ov::float16>{1.f, 2.f, 3.f, 4.f});
            set_values(weights, std::vector<ov::float16>{1.f, 0.f, 0.f, 1.f});
            {
                mem_lock<ov::float16> bias_ptr(bias, get_test_stream());
                const std::vector<ov::float16> values{1.f, 2.f, 10.f, 20.f};
                for (int y = 0; y < 2; ++y) {
                    for (int x = 0; x < 2; ++x) {
                        bias_ptr[bias_layout.get_linear_offset(tensor{{0, 0, x, y}, 0})] = values[y * 2 + x];
                    }
                }
            }

            topology topology(input_layout("input", input_dynamic),
                              input_layout("weights", matrix),
                              input_layout("bias", bias_layout),
                              gemm("gemm", {input_info("input"), input_info("weights"), input_info("bias")},
                                   data_types::f16, false, false, 1.f, 1.f, 4, 4));
            auto config = get_test_default_config(engine);
            config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
            config.set_property(ov::intel_gpu::use_onednn(true));
            auto network = get_network(engine, topology, config, get_test_stream_ptr(), false);
            network->set_input_data("input", input);
            network->set_input_data("weights", weights);
            network->set_input_data("bias", bias);
            auto outputs = network->execute();

            auto impl = network->get_primitive("gemm")->get_impl();
            ASSERT_NE(impl, nullptr);
            EXPECT_NE(impl->m_manager->get_impl_type(), impl_types::onednn);
            auto output = outputs.at("gemm").get_memory();
            mem_lock<ov::float16, mem_lock_type::read> output_ptr(output, get_test_stream());
            const std::vector<float> expected{2.f, 4.f, 13.f, 24.f};
            ASSERT_EQ(output_ptr.size(), expected.size());
            for (size_t i = 0; i < expected.size(); ++i)
                EXPECT_FLOAT_EQ(static_cast<float>(output_ptr[i]), expected[i]);
        }
    }
}

TEST_F(gemm_gpu_tests, onednn_unsupported_bias_format_falls_back) {
    auto& engine = get_test_engine();
    const auto& info = engine.get_device_info();
    if (!info.supports_immad || info.arch == gpu_arch::unknown)
        GTEST_SKIP() << "oneDNN GEMM is not supported on this device";

    const layout matrix{ov::PartialShape{1, 1, 2, 2}, data_types::f16, format::bfyx};
    const layout bias_layout{matrix.get_partial_shape(), data_types::f16, format::b_fs_yx_fsv16};
    auto input = engine.allocate_memory(matrix);
    auto weights = engine.allocate_memory(matrix);
    auto bias = engine.allocate_memory(bias_layout);
    set_values(input, std::vector<ov::float16>{1.f, 2.f, 3.f, 4.f});
    set_values(weights, std::vector<ov::float16>{1.f, 0.f, 0.f, 1.f});
    {
        mem_lock<ov::float16> bias_ptr(bias, get_test_stream());
        const std::vector<ov::float16> values{1.f, 2.f, 10.f, 20.f};
        for (int y = 0; y < 2; ++y) {
            for (int x = 0; x < 2; ++x) {
                bias_ptr[bias_layout.get_linear_offset(tensor{{0, 0, x, y}, 0})] = values[y * 2 + x];
            }
        }
    }

    topology topology(input_layout("input", matrix),
                      input_layout("weights", matrix),
                      input_layout("bias", bias_layout),
                      gemm("gemm", {input_info("input"), input_info("weights"), input_info("bias")},
                           data_types::f16, false, false, 1.f, 1.f, 4, 4));
    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::use_onednn(true));
    auto network = get_network(engine, topology, config, get_test_stream_ptr(), false);
    network->set_input_data("input", input);
    network->set_input_data("weights", weights);
    network->set_input_data("bias", bias);

    const auto outputs = network->execute();
    const auto impl = network->get_primitive("gemm")->get_impl();
    ASSERT_NE(impl, nullptr);
    EXPECT_NE(impl->m_manager->get_impl_type(), impl_types::onednn);

    const auto output = outputs.at("gemm").get_memory();
    mem_lock<ov::float16, mem_lock_type::read> output_ptr(output, get_test_stream());
    const std::vector<float> expected{2.f, 4.f, 13.f, 24.f};
    ASSERT_EQ(output_ptr.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i)
        EXPECT_FLOAT_EQ(static_cast<float>(output_ptr[i]), expected[i]);
}

TEST_F(gemm_gpu_tests, onednn_padded_rank1_bias_falls_back) {
    auto& engine = get_test_engine();
    const auto& info = engine.get_device_info();
    if (!info.supports_immad || info.arch == gpu_arch::unknown)
        GTEST_SKIP() << "oneDNN GEMM is not supported on this device";

    const data_types data_type = data_types::f16;
    const layout input_layout_0{ov::PartialShape{2, 3}, data_type, format::bfyx};
    const layout input_layout_1{ov::PartialShape{3, 3}, data_type, format::bfyx};
    const std::vector<ov::Dimension::value_type> lower_padding{1};
    const std::vector<ov::Dimension::value_type> upper_padding{1};
    const padding bias_padding{lower_padding, upper_padding};
    const layout bias_layout{ov::PartialShape{3}, data_type, format::bfyx, bias_padding};
    auto gemm_primitive = gemm("gemm",
                               {input_info("input0"), input_info("input1"), input_info("bias")},
                               data_type,
                               false,
                               false,
                               1.f,
                               1.f,
                               2,
                               2);
    auto gemm_primitive_ptr = std::make_shared<gemm>(gemm_primitive);
    topology topology(input_layout("input0", input_layout_0),
                      input_layout("input1", input_layout_1),
                      input_layout("bias", bias_layout),
                      gemm_primitive);
    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::use_onednn(true));
    auto network = get_network(engine, topology, config, get_test_stream_ptr(), false);

    auto input0 = engine.allocate_memory(input_layout_0);
    auto input1 = engine.allocate_memory(input_layout_1);
    auto bias = engine.allocate_memory(bias_layout);
    set_values(input0, std::vector<ov::float16>{1.f, 2.f, 3.f, 4.f, 5.f, 6.f});
    set_values(input1, std::vector<ov::float16>{1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f});
    {
        mem_lock<ov::float16> bias_ptr(bias, get_test_stream());
        const std::vector<ov::float16> values{10.f, 20.f, 30.f};
        for (size_t i = 0; i < values.size(); ++i) {
            bias_ptr[bias_layout.get_linear_offset(tensor{{static_cast<int32_t>(i), 0, 0, 0}, 0})] = values[i];
        }
    }
    network->set_input_data("input0", input0);
    network->set_input_data("input1", input1);
    network->set_input_data("bias", bias);

    auto impl = network->get_primitive("gemm")->get_impl();
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->m_manager->get_impl_type(), impl_types::onednn);

    auto outputs = network->execute();
    auto output = outputs.at("gemm").get_memory();
    mem_lock<ov::float16, mem_lock_type::read> output_ptr(output, get_test_stream());
    const std::vector<float> expected{11.f, 22.f, 33.f, 14.f, 25.f, 36.f};
    ASSERT_EQ(output_ptr.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_FLOAT_EQ(static_cast<float>(output_ptr[i]), expected[i]) << "at " << i;
    }

    auto dynamic_mask = padding::DynamicDimsMask{};
    dynamic_mask.set(0);
    const std::vector<ov::Dimension::value_type> dynamic_upper_padding{2};
    const layout dynamic_mask_bias_layout{ov::PartialShape{3},
                                          data_type,
                                          format::bfyx,
                                          padding{lower_padding, dynamic_upper_padding, dynamic_mask}};
    const auto transformed_layouts = gemm_inst::transform_input_layouts(
        gemm_primitive_ptr, {input_layout_0, input_layout_1, dynamic_mask_bias_layout}, false);
    ASSERT_EQ(transformed_layouts[2].get_partial_shape(), ov::PartialShape({1, 1, 1, 3}));
    EXPECT_EQ(transformed_layouts[2].data_padding._lower_size[3], 1);
    EXPECT_EQ(transformed_layouts[2].data_padding._upper_size[3], 2);
    EXPECT_TRUE(transformed_layouts[2].data_padding._dynamic_dims_mask[3]);
    EXPECT_FALSE(transformed_layouts[2].data_padding._dynamic_dims_mask[0]);
}

TEST_F(gemm_gpu_tests, dynamic_onednn_implementation_vendor_selection) {
    auto& engine = get_test_engine();
    const auto& info = engine.get_device_info();
    if (!info.supports_immad || info.arch == gpu_arch::unknown)
        GTEST_SKIP() << "oneDNN GEMM is not supported on this device";

    topology topology;
    topology.add(input_layout("input1", layout{ov::PartialShape{1, 1, ov::Dimension(1, 10), 4}, data_types::f16, format::bfyx}),
                 input_layout("input2", layout{ov::PartialShape{4, ov::Dimension(1, 10)}, data_types::f16, format::bfyx}),
                 gemm("gemm", {input_info("input1"), input_info("input2")}, data_types::f16, false, false, 1.0f, 0.0f, 4, 2));
    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::use_onednn(true));
    auto prog = program::build_program(engine, topology, config, false, true);
    const auto& node = prog->get_node("gemm");
    const auto supported = node.type()->get_supported_implementations(node);
    const auto has_impl = [&](impl_types type, shape_types shape) {
        return std::any_of(supported.begin(), supported.end(), [&](const std::shared_ptr<ImplementationManager>& impl) {
            return impl->get_impl_type() == type && impl->get_shape_type() == shape;
        });
    };

    EXPECT_TRUE(has_impl(impl_types::onednn, shape_types::static_shape));
    EXPECT_EQ(has_impl(impl_types::onednn, shape_types::dynamic_shape), info.vendor_id != INTEL_VENDOR_ID);
    EXPECT_TRUE(has_impl(impl_types::ocl, shape_types::static_shape));
    EXPECT_TRUE(has_impl(impl_types::ocl, shape_types::dynamic_shape));
}

TEST_F(gemm_gpu_tests, dynamic_multi_inference_different_shape_f16_onednn) {
    this->test_dynamic_multi_inference_different_shape_onednn<ov::float16>(false, data_types::f16);
}

TEST_F(gemm_gpu_tests, dynamic_multi_inference_different_shape_bf16_onednn) {
    this->test_dynamic_multi_inference_different_shape_onednn<ov::bfloat16>(false, data_types::bf16);
}

TEST_F(gemm_gpu_tests, dynamic_multi_inference_mixed_batch_dims_f16_onednn) {
    auto& engine = get_test_engine();
    const auto& info = engine.get_device_info();
    if (!info.supports_immad || info.arch == gpu_arch::unknown)
        GTEST_SKIP() << "oneDNN GEMM is not supported on this device";

    const auto data_type = data_types::f16;
    auto src_dynamic_layout =
        layout{ov::PartialShape{ov::Dimension(1, 4), 1, ov::Dimension(1, 4), 2}, data_type, format::bfyx};
    auto src_layout1 = layout{ov::PartialShape{2, 1, 2, 2}, data_type, format::bfyx};
    auto src_layout2 = layout{ov::PartialShape{3, 1, 1, 2}, data_type, format::bfyx};
    auto weights_layout = layout{ov::PartialShape{2, 2}, data_type, format::bfyx};

    auto src1 = engine.allocate_memory(src_layout1);
    auto src2 = engine.allocate_memory(src_layout2);
    auto weights = engine.allocate_memory(weights_layout);
    set_values(src1, std::vector<ov::float16>{1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f});
    set_values(src2, std::vector<ov::float16>{3.f, 2.f, 1.f, 0.f, 4.f, 5.f});
    set_values(weights, std::vector<ov::float16>{1.f, 2.f, 3.f, 4.f});

    topology topology;
    topology.add(input_layout("src", src_dynamic_layout),
                 input_layout("weights", weights_layout),
                 gemm("gemm", {input_info("src"), input_info("weights")}, data_type, false, false, 1.f, 0.f, 4, 2));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::use_onednn(true));
    config.set_property(ov::intel_gpu::force_implementations(
        ov::intel_gpu::ImplForcingMap{{"gemm", {format::bfyx, "", impl_types::onednn}}}));
    auto network = get_network(engine, topology, config, get_test_stream_ptr(), false);

    const auto execute_and_check = [&](const memory::ptr& src, const std::vector<float>& expected) {
        network->set_input_data("src", src);
        network->set_input_data("weights", weights);
        auto outputs = network->execute();

        auto impl = network->get_primitive("gemm")->get_impl();
        ASSERT_NE(impl, nullptr);
        ASSERT_EQ(impl->m_manager->get_impl_type(), impl_types::onednn);
        ASSERT_EQ(impl->m_manager->get_shape_type(), shape_types::dynamic_shape);
        ASSERT_TRUE(impl->is_dynamic());

        auto output_mem = outputs.at("gemm").get_memory();
        mem_lock<ov::float16, mem_lock_type::read> output(output_mem, get_test_stream());
        ASSERT_EQ(output.size(), expected.size());
        for (size_t i = 0; i < expected.size(); ++i)
            ASSERT_NEAR(static_cast<float>(output[i]), expected[i], 0.01f);
    };

    execute_and_check(src1, {7.f, 10.f, 15.f, 22.f, 23.f, 34.f, 31.f, 46.f});
    execute_and_check(src2, {9.f, 14.f, 1.f, 2.f, 19.f, 28.f});
}

TEST_F(gemm_gpu_tests, dynamic_multi_inference_different_shape_f16_onednn_cached) {
    this->test_dynamic_multi_inference_different_shape_onednn<ov::float16>(true, data_types::f16);
}

TEST_F(gemm_gpu_tests, dynamic_multi_inference_different_shape_bf16_onednn_cached) {
    this->test_dynamic_multi_inference_different_shape_onednn<ov::bfloat16>(true, data_types::bf16);
}

TEST_F(gemm_gpu_tests, dynamic_multi_inference_different_shape_f16_onednn_bias) {
    this->test_dynamic_multi_inference_different_shape_onednn_bias(false, 2);
}

TEST_F(gemm_gpu_tests, dynamic_multi_inference_different_shape_f16_onednn_bias_cached) {
    this->test_dynamic_multi_inference_different_shape_onednn_bias(true, 2);
}

TEST_F(gemm_gpu_tests, dynamic_multi_inference_different_shape_f16_onednn_bias_rank4_weights) {
    this->test_dynamic_multi_inference_different_shape_onednn_bias(false, 4);
}

TEST_F(gemm_gpu_tests, dynamic_multi_inference_different_shape_f16_onednn_bias_rank4_weights_cached) {
    this->test_dynamic_multi_inference_different_shape_onednn_bias(true, 4);
}
#endif

TEST_F(gemm_gpu_tests, transpose_matmul_dynamic_1d_f16) {
    this->test_transpose_matmul_f16(1, true, false, /*BMKN*/{19, 37, 23, 29}, /*input0_order*/{0}, /*input1_order*/{1, 0});
}

TEST_F(gemm_gpu_tests, transpose_matmul_dynamic_1d_f32) {
    this->test_transpose_matmul_f32(1, true, false, /*BMKN*/{19, 37, 23, 29}, /*input0_order*/{0}, /*input1_order*/{1, 0});
}

TEST_F(gemm_gpu_tests, transpose_matmul_static_1d_f16) {
    this->test_transpose_matmul_f16(1, false, false, /*BMKN*/{19, 37, 23, 29}, /*input0_order*/{0}, /*input1_order*/{1, 0});
}

TEST_F(gemm_gpu_tests, transpose_matmul_static_1d_f32) {
    this->test_transpose_matmul_f32(1, false, false, /*BMKN*/{19, 37, 23, 29}, /*input0_order*/{0}, /*input1_order*/{1, 0});
}

TEST_F(gemm_gpu_tests, transpose_matmul_1d_weight_static) {
    // 1D weight with transpose_input1=true
    this->test_transpose_matmul_1d_weight(false, 1200);
}

TEST_F(gemm_gpu_tests, transpose_matmul_1d_weight_dynamic) {
    // Dynamic shape variant of 1D weight transpose test
    this->test_transpose_matmul_1d_weight(true, 1200);
}

TEST_F(gemm_gpu_tests, dynamic_gemm_1d_weights_with_1d_bias) {
    auto& engine = get_test_engine();

    const layout input0_dynamic{ov::PartialShape{ov::Dimension(1, 3), 3}, data_types::f32, format::bfyx};
    const layout weights_layout{ov::PartialShape{3}, data_types::f32, format::bfyx};
    const layout bias_dynamic{ov::PartialShape{ov::Dimension(1, 3)}, data_types::f32, format::bfyx};

    topology topology(input_layout("input0", input0_dynamic),
                      input_layout("weights", weights_layout),
                      input_layout("bias", bias_dynamic),
                      gemm("gemm",
                           {input_info("input0"), input_info("weights"), input_info("bias")},
                           data_types::f32,
                           false,
                           false,
                           1.f,
                           1.f,
                           2,
                           1));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::force_implementations(
        ov::intel_gpu::ImplForcingMap{{"gemm", {format::bfyx, "gemm_ref", impl_types::ocl}}}));
    auto network = get_network(engine, topology, config, get_test_stream_ptr(), false);

    const auto execute_and_check = [&](const ov::Shape& input_shape,
                                       const ov::Shape& bias_shape,
                                       const std::vector<float>& input_data,
                                       const std::vector<float>& bias_data,
                                       const std::vector<float>& expected) {
        auto input = engine.allocate_memory(layout{ov::PartialShape(input_shape), data_types::f32, format::bfyx});
        auto bias = engine.allocate_memory(layout{ov::PartialShape(bias_shape), data_types::f32, format::bfyx});
        auto weights = engine.allocate_memory(layout{ov::PartialShape{3}, data_types::f32, format::bfyx});
        set_values(input, input_data);
        set_values(weights, std::vector<float>{1.f, 2.f, 3.f});
        set_values(bias, bias_data);

        network->set_input_data("input0", input);
        network->set_input_data("weights", weights);
        network->set_input_data("bias", bias);
        auto outputs = network->execute();

        auto output = outputs.at("gemm").get_memory();
        mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());
        ASSERT_EQ(output_ptr.size(), expected.size());
        for (size_t i = 0; i < expected.size(); ++i) {
            ASSERT_FLOAT_EQ(output_ptr[i], expected[i]) << "at " << i;
        }
    };

    execute_and_check({2, 3}, {2}, {1.f, 2.f, 3.f, 4.f, 5.f, 6.f}, {10.f, 100.f}, {24.f, 132.f});
    execute_and_check({3, 3}, {3}, {0.f, 1.f, 2.f, -1.f, -2.f, -3.f, 3.f, 2.f, 1.f},
                      {5.f, 20.f, 30.f}, {13.f, 6.f, 40.f});
}

TEST_F(gemm_gpu_tests, dynamic_gemm_batched_vector_with_bias) {
    auto& engine = get_test_engine();
    const auto run_case = [&](bool vector_weights, bool broadcast_bias) {
        const ov::PartialShape vector_shape{4};
        const ov::PartialShape matrix_shape = vector_weights ? ov::PartialShape{ov::Dimension(1, 2), 3, 4}
                                                              : ov::PartialShape{ov::Dimension(1, 2), 4, 3};
        const layout input0_dynamic{vector_weights ? matrix_shape : vector_shape, data_types::f32, format::bfyx};
        const layout input1_dynamic{vector_weights ? vector_shape : matrix_shape, data_types::f32, format::bfyx};
        const ov::PartialShape bias_shape = broadcast_bias ? ov::PartialShape{3}
                                                            : ov::PartialShape{ov::Dimension(1, 2), 3};
        const layout bias_dynamic{bias_shape, data_types::f32, format::bfyx};

        topology topology(input_layout("input0", input0_dynamic),
                          input_layout("input1", input1_dynamic),
                          input_layout("bias", bias_dynamic),
                          gemm("gemm",
                               {input_info("input0"), input_info("input1"), input_info("bias")},
                               data_types::f32,
                               false,
                               false,
                               1.f,
                               1.f,
                               vector_weights ? 3 : 1,
                               vector_weights ? 1 : 3));

        auto config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        config.set_property(ov::intel_gpu::force_implementations(
            ov::intel_gpu::ImplForcingMap{{"gemm", {format::bfyx, "gemm_ref", impl_types::ocl}}}));
        auto network = get_network(engine, topology, config, get_test_stream_ptr(), false);

        for (size_t batch : {1, 2}) {
            const ov::Shape matrix_actual = vector_weights ? ov::Shape{batch, 3, 4} : ov::Shape{batch, 4, 3};
            auto input0 = engine.allocate_memory(
                layout{ov::PartialShape(vector_weights ? matrix_actual : ov::Shape{4}), data_types::f32, format::bfyx});
            auto input1 = engine.allocate_memory(
                layout{ov::PartialShape(vector_weights ? ov::Shape{4} : matrix_actual), data_types::f32, format::bfyx});
            const ov::Shape bias_actual = broadcast_bias ? ov::Shape{3} : ov::Shape{batch, 3};
            auto bias = engine.allocate_memory(layout{ov::PartialShape(bias_actual), data_types::f32, format::bfyx});
            set_values(input0, std::vector<float>(vector_weights ? batch * 12 : 4, 1.f));
            set_values(input1, std::vector<float>(vector_weights ? 4 : batch * 12, 1.f));
            std::vector<float> bias_values{1.f, 2.f, 3.f, 10.f, 20.f, 30.f};
            bias_values.resize(broadcast_bias ? 3 : batch * 3);
            set_values(bias, bias_values);

            network->set_input_data("input0", input0);
            network->set_input_data("input1", input1);
            network->set_input_data("bias", bias);
            auto outputs = network->execute();
            auto output = outputs.at("gemm").get_memory();
            mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());
            ASSERT_EQ(output_ptr.size(), batch * 3);
            for (size_t i = 0; i < batch * 3; ++i)
                ASSERT_FLOAT_EQ(output_ptr[i], 4.f + bias_values[broadcast_bias ? i % 3 : i])
                    << "batch " << batch << ", element " << i;
        }
    };

    run_case(true, false);
    run_case(false, false);
    run_case(true, true);
    run_case(false, true);
}

TEST_F(gemm_gpu_tests, gemm_auto_selection_broadcast_bias_uses_reference_kernel) {
    auto& engine = get_test_engine();
    const data_types data_type = data_types::f32;
    const layout matrix_layout{ov::PartialShape{2, 2}, data_type, format::bfyx};
    const layout bias_layout{ov::PartialShape{2}, data_type, format::bfyx};
    topology topology(input_layout("input0", matrix_layout),
                      input_layout("input1", matrix_layout),
                      input_layout("bias", bias_layout),
                      gemm("gemm",
                           {input_info("input0"), input_info("input1"), input_info("bias")},
                           data_type,
                           false,
                           false,
                           1.f,
                           1.f,
                           2,
                           2));
    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network network(engine, topology, config);

    auto input0 = engine.allocate_memory(matrix_layout);
    auto input1 = engine.allocate_memory(matrix_layout);
    auto bias = engine.allocate_memory(bias_layout);
    set_values(input0, std::vector<float>{0.f, 0.f, 0.f, 0.f});
    set_values(input1, std::vector<float>{0.f, 0.f, 0.f, 0.f});
    set_values(bias, std::vector<float>{10.f, 20.f});
    network.set_input_data("input0", input0);
    network.set_input_data("input1", input1);
    network.set_input_data("bias", bias);

    const auto impl = network.get_primitive("gemm")->get_impl();
    ASSERT_NE(impl, nullptr);
    EXPECT_EQ(impl->get_kernel_name(), "gemm_ref");

    const auto outputs = network.execute();
    const auto output = outputs.at("gemm").get_memory();
    mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());
    const std::vector<float> expected{10.f, 20.f, 10.f, 20.f};
    ASSERT_EQ(output_ptr.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_FLOAT_EQ(output_ptr[i], expected[i]) << "at " << i;
    }
}

TEST_F(gemm_gpu_tests, gemm_rank2_matrix_bias_in_bfyx_is_right_aligned) {
    auto& engine = get_test_engine();
    const data_types data_type = data_types::f32;
    const layout input_layout_0{ov::PartialShape{2, 3}, data_type, format::bfyx};
    const layout input_layout_1{ov::PartialShape{3, 3}, data_type, format::bfyx};
    const layout bias_layout{ov::PartialShape{2, 3, 1, 1}, data_type, format::bfyx};
    topology topology(input_layout("input0", input_layout_0),
                      input_layout("input1", input_layout_1),
                      input_layout("bias", bias_layout),
                      gemm("gemm",
                           {input_info("input0"), input_info("input1"), input_info("bias")},
                           data_type,
                           false,
                           false,
                           1.f,
                           1.f,
                           2,
                           2));
    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(false));
    config.set_property(ov::intel_gpu::force_implementations(
        ov::intel_gpu::ImplForcingMap{{"gemm", {format::bfyx, "gemm_ref", impl_types::ocl}}}));
    network network(engine, topology, config);

    auto input0 = engine.allocate_memory(input_layout_0);
    auto input1 = engine.allocate_memory(input_layout_1);
    auto bias = engine.allocate_memory(bias_layout);
    set_values(input0, std::vector<float>{1.f, 2.f, 3.f, 4.f, 5.f, 6.f});
    set_values(input1, std::vector<float>{1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f});
    set_values(bias, std::vector<float>{10.f, 20.f, 30.f, 40.f, 50.f, 60.f});
    network.set_input_data("input0", input0);
    network.set_input_data("input1", input1);
    network.set_input_data("bias", bias);

    const auto outputs = network.execute();
    const auto output = outputs.at("gemm").get_memory();
    mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());
    const std::vector<float> expected{11.f, 22.f, 33.f, 44.f, 55.f, 66.f};
    ASSERT_EQ(output_ptr.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_FLOAT_EQ(output_ptr[i], expected[i]) << "at " << i;
    }
}

TEST_F(gemm_gpu_tests, transpose_matmul_dynamic_2d_f16) {
    this->test_transpose_matmul_f16(2, true, false, /*BMKN*/{19, 37, 23, 29}, /*input0_order*/{1, 0}, /*input1_order*/{1, 0});
}

TEST_F(gemm_gpu_tests, transpose_matmul_dynamic_2d_f32) {
    this->test_transpose_matmul_f32(2, true, false, /*BMKN*/{19, 37, 23, 29}, /*input0_order*/{1, 0}, /*input1_order*/{1, 0});
}

TEST_F(gemm_gpu_tests, transpose_matmul_static_2d_f16) {
    this->test_transpose_matmul_f16(2, false, false, /*BMKN*/{19, 37, 23, 29}, /*input0_order*/{1, 0}, /*input1_order*/{1, 0});
}

TEST_F(gemm_gpu_tests, transpose_matmul_static_2d_f32) {
    this->test_transpose_matmul_f32(2, false, false, /*BMKN*/{19, 37, 23, 29}, /*input0_order*/{1, 0}, /*input1_order*/{1, 0});
}

TEST_F(gemm_gpu_tests, transpose_matmul_dynamic_3d_f16) {
    this->test_transpose_matmul_f16(3, true, false, /*BMKN*/{19, 37, 23, 29}, /*input0_order*/{0, 2, 1}, /*input1_order*/{1, 2, 0});
}

TEST_F(gemm_gpu_tests, transpose_matmul_dynamic_3d_f32) {
    this->test_transpose_matmul_f32(3, true, false, /*BMKN*/{19, 37, 23, 29}, /*input0_order*/{0, 2, 1}, /*input1_order*/{1, 2, 0});
}

TEST_F(gemm_gpu_tests, transpose_matmul_static_3d_f16) {
    this->test_transpose_matmul_f16(3, false, false, /*BMKN*/{19, 37, 23, 29}, /*input0_order*/{0, 2, 1}, /*input1_order*/{1, 2, 0});
}

TEST_F(gemm_gpu_tests, transpose_matmul_static_3d_f16_n32) {
    this->test_transpose_matmul_f16(3, false, false, /*BMKN*/{1, 256, 32, 128}, /*input0_order*/{0, 1, 2}, /*input1_order*/{0, 2, 1}, 0.1);
}

TEST_F(gemm_gpu_tests, transpose_matmul_static_3d_f32) {
    this->test_transpose_matmul_f32(3, false, false, /*BMKN*/{19, 37, 23, 29}, /*input0_order*/{0, 2, 1}, /*input1_order*/{1, 2, 0});
}

TEST_F(gemm_gpu_tests, transpose_matmul_static_3d_f32_n32) {
    this->test_transpose_matmul_f32(3, false, false, /*BMKN*/{2, 128, 16, 256}, /*input0_order*/{0, 1, 2}, /*input1_order*/{0, 2, 1});
}

TEST_F(gemm_gpu_tests, transpose_matmul_static_3d_f32_n32_k_remainder) {
    this->test_transpose_matmul_f32(3, false, false, /*BMKN*/{2, 128, 17, 256}, /*input0_order*/{0, 1, 2}, /*input1_order*/{0, 2, 1});
}

TEST_F(gemm_gpu_tests, transpose_matmul_dynamic_4d_f16_unaligned) {
    this->test_transpose_matmul_f16(4, true, false, /*BMKN*/{19, 37, 23, 29}, /*input0_order*/{0, 2, 3, 1}, /*input1_order*/{1, 2, 3, 0});
}

TEST_F(gemm_gpu_tests, transpose_matmul_dynamic_4d_f16_aligned) {
    this->test_transpose_matmul_f16(4, true, false, /*BMKN*/{1, 128, 32, 64}, /*input0_order*/{0, 2, 3, 1}, /*input1_order*/{1, 2, 3, 0});
}

TEST_F(gemm_gpu_tests, transpose_matmul_dynamic_4d_f16_unaligned_input1_ylast) {
    this->test_transpose_matmul_f16(4, true, false, /*BMKN*/{1, 128, 32, 64}, /*input0_order*/{0, 1, 2, 3}, /*input1_order*/{0, 1, 3, 2});
}

TEST_F(gemm_gpu_tests, transpose_matmul_dynamic_4d_f32) {
    this->test_transpose_matmul_f32(4, true, false, /*BMKN*/{19, 37, 23, 29}, /*input0_order*/{0, 2, 3, 1}, /*input1_order*/{1, 2, 3, 0});
}

TEST_F(gemm_gpu_tests, transpose_matmul_dynamic_4d_f32_n_tile_32_output_ylast) {
    this->test_transpose_matmul_f32(4, true, false, /*BMKN*/{1, 128, 1, 9}, /*input0_order*/{0, 1, 2, 3}, /*input1_order*/{0, 1, 2, 3}, /*output_order*/{0, 1, 3, 2});
}

TEST_F(gemm_gpu_tests, transpose_matmul_static_4d_f16) {
    this->test_transpose_matmul_f16(4, false, false, /*BMKN*/{19, 37, 23, 29}, /*input0_order*/{0, 2, 3, 1}, /*input1_order*/{1, 2, 3, 0});
}

TEST_F(gemm_gpu_tests, transpose_matmul_static_4d_f32_n_tile_16) {
    this->test_transpose_matmul_f32(4, false, false, /*BMKN*/{19, 37, 23, 29}, /*input0_order*/{0, 2, 3, 1}, /*input1_order*/{1, 2, 3, 0});
}

TEST_F(gemm_gpu_tests, transpose_matmul_static_4d_f32_n_tile_32) {
    this->test_transpose_matmul_f32(4, false, false, /*BMKN*/{19, 37, 23, 29}, /*input0_order*/{0, 2, 3, 1}, /*input1_order*/{1, 2, 3, 0});
}

TEST_F(gemm_gpu_tests, transpose_matmul_static_4d_f32_n_tile_32_input1_ylast) {
    this->test_transpose_matmul_f32(4, false, false, /*BMKN*/{19, 37, 23, 29}, /*input0_order*/{0, 1, 2, 3}, /*input1_order*/{0, 1, 3, 2});
}

TEST_F(gemm_gpu_tests, test_dynamic_static_broadcast_3dim) {
    this->test_dynamic_static_broadcast_3dim(/*BMKN*/{2, 16, 2, 2}, false);
}

TEST_F(gemm_gpu_tests, test_static_dynamic_broadcast_3dim_in0) {
    this->test_static_dynamic_broadcast_3dim_in0(/*BMKN*/{2, 16, 2, 2}, false);
}

TEST_F(gemm_gpu_tests, test_static_dynamic_broadcast_3dim_in0_cached) {
    this->test_static_dynamic_broadcast_3dim_in0(/*BMKN*/{2, 16, 2, 2}, true);
}

TEST_F(gemm_gpu_tests, transpose_matmul_in0_indirect) {
    this->test_transpose_indirect(false, true, false);
}

TEST_F(gemm_gpu_tests, transpose_matmul_in1_indirect) {
    this->test_transpose_indirect(false, false, true);
}

TEST_F(gemm_gpu_tests, unsqueeze_broadcast_reshape_transpose_matmul) {
    this->test_unsqueeze_broadcast_reshape_transpose_matmul(false);
}

TEST_F(gemm_gpu_tests, transpose_matmul_transpose_dynamic_1d) {
    this->test_transpose_matmul_transpose(1, true, false);
}

TEST_F(gemm_gpu_tests, transpose_matmul_transpose_static_1d) {
    this->test_transpose_matmul_transpose(1, false, false);
}

TEST_F(gemm_gpu_tests, transpose_matmul_transpose_dynamic_2d) {
    this->test_transpose_matmul_transpose(2, true, false);
}

TEST_F(gemm_gpu_tests, transpose_matmul_transpose_static_2d) {
    this->test_transpose_matmul_transpose(2, false, false);
}

TEST_F(gemm_gpu_tests, transpose_matmul_transpose_dynamic_3d) {
    this->test_transpose_matmul_transpose(3, true, false);
}

TEST_F(gemm_gpu_tests, transpose_matmul_transpose_static_3d) {
    this->test_transpose_matmul_transpose(3, false, false);
}

#ifndef ENABLE_ONEDNN_FOR_GPU
// Disable onednn test because onednn does not support format_tag::cbda, format_tag::badc.
TEST_F(gemm_gpu_tests, transpose_matmul_transpose_dynamic_4d) {
    this->test_transpose_matmul_transpose(4, true, false);
}

TEST_F(gemm_gpu_tests, transpose_matmul_transpose_static_4d) {
    this->test_transpose_matmul_transpose(4, false, false);
}
#endif

INSTANTIATE_TEST_SUITE_P(
        GemmGPUTest_t1t2,
        GemmGPUTestRandom,
        ::testing::Combine(
            ::testing::Values(std::vector<std::vector<ov::Dimension::value_type>>{{2, 1, 3, 4}, {2, 1, 4, 1}}),
            ::testing::Values(std::vector<std::vector<float>>{{}, {}}),
            ::testing::ValuesIn(planar_formats),
            ::testing::ValuesIn(float_types),
            ::testing::Values(std::vector<float>{}),
            ::testing::Values(true),
            ::testing::Values(true),
            ::testing::Values(1.0f),
            ::testing::Values(0.0f)
            )
        );

INSTANTIATE_TEST_SUITE_P(
    GemmGPUTest_basic_input3, GemmGPUTest,
    ::testing::Combine(
        ::testing::Values(std::vector<std::vector<ov::Dimension::value_type>>{
            {1, 1, 3, 2}, {1, 1, 2, 3}, {1, 1, 2, 2}}),
        ::testing::Values(std::vector<std::vector<float>>{
            {1.0f, 2.0f, 3.0f, 1.0f, 0.0f, 1.0f},
            {
                3.0f,
                3.0f,
                1.0f,
                2.0f,
                1.0f,
                2.0f,
            },
            {
                1.0f,
                0.0f,
                2.0f,
                0.0f,
            }}),
        ::testing::ValuesIn(planar_formats), ::testing::ValuesIn(all_types),
        ::testing::Values(std::vector<float>{26.0f, 26.0f, 28.0f, 10.0f}),
        ::testing::Values(false), ::testing::Values(false),
        ::testing::Values(2.0f), ::testing::Values(10.0f)));

INSTANTIATE_TEST_SUITE_P(
        GemmGPUTest_input3_t1t2,
        GemmGPUTest,
                ::testing::Combine(
                    ::testing::Values(std::vector<std::vector<ov::Dimension::value_type>>{{ 1, 1, 4, 3 }, { 1, 1, 3, 2 }, { 1, 1, 2, 4 }}),
                    ::testing::Values(std::vector<std::vector<float>>{
                        {
                            1.0f, 2.0f, 3.0f, 4.0f,
                            1.0f, 0.0f, 1.0f, 0.0f,
                            0.0f, 0.0f, 0.0f, 0.0f
                        },
                        {
                            3.0f, 3.0f, 1.0f,
                            2.0f, 1.0f, 2.0f,
                        },
                        {
                            1.0f, 0.0f,
                            1.0f, 0.0f,
                            2.0f, 2.0f,
                            1.0f, 1.0f,

                        }
                    }),
                    ::testing::ValuesIn(planar_formats),
                    ::testing::ValuesIn(all_types),
                    ::testing::Values(std::vector<float>{
                       15.0f, 6.0f,
                       15.0f, 8.0f,
                       30.0f, 20.0f,
                       27.0f, 19.0f
                    }),
                    ::testing::Values(true),
                    ::testing::Values(true),
                    ::testing::Values(2.0f),
                    ::testing::Values(3.0f)
            )
);

INSTANTIATE_TEST_SUITE_P(
        GemmGPUTest_input3_1,
        GemmGPUTest,
                ::testing::Combine(
                    ::testing::Values(std::vector<std::vector<ov::Dimension::value_type>>{{ 1, 1, 3, 4 }, { 1, 1, 2, 3 }, { 1, 1, 2, 4 }}),
                    ::testing::Values(std::vector<std::vector<float>>{
                        {
                            1.0f, 1.0f, 0.0f,
                            2.0f, 0.0f, 0.0f,
                            3.0f, 1.0f, 0.0f,
                            4.0f, 0.0f, 0.0f

                        },
                        {
                            3.0f, 2.0f,
                            3.0f, 1.0f,
                            1.0f, 2.0f,
                        },
                        {
                            1.0f, 0.0f,
                            1.0f, 0.0f,
                            2.0f, 2.0f,
                            1.0f, 1.0f,

                        }
                    }),
                    ::testing::ValuesIn(planar_formats),
                    ::testing::ValuesIn(all_types),
                    ::testing::Values(std::vector<float>{
                       15.0f, 6.0f,
                       15.0f, 8.0f,
                       30.0f, 20.0f,
                       27.0f, 19.0f
                    }),
                    ::testing::Values(false),
                    ::testing::Values(false),
                    ::testing::Values(2.0f),
                    ::testing::Values(3.0f)
            )
);

INSTANTIATE_TEST_SUITE_P(
        GemmGPUTest_input3_t2,
        GemmGPUTest,
                ::testing::Combine(
                    ::testing::Values(std::vector<std::vector<ov::Dimension::value_type>>{{ 1, 1, 3, 4 }, { 1, 1, 3, 2 }, { 1, 1, 2, 4 }}),
                    ::testing::Values(std::vector<std::vector<float>>{
                        {
                            1.0f, 1.0f, 0.0f,
                            2.0f, 0.0f, 0.0f,
                            3.0f, 1.0f, 0.0f,
                            4.0f, 0.0f, 0.0f

                        },
                        {
                            3.0f, 3.0f, 1.0f,
                            2.0f, 1.0f, 2.0f,
                        },
                        {
                            1.0f, 0.0f,
                            1.0f, 0.0f,
                            2.0f, 2.0f,
                            1.0f, 1.0f,

                        }
                    }),
                    ::testing::ValuesIn(planar_formats),
                    ::testing::ValuesIn(all_types),
                    ::testing::Values(std::vector<float>{
                       15.0f, 6.0f,
                       15.0f, 8.0f,
                       30.0f, 20.0f,
                       27.0f, 19.0f
                    }),
                    ::testing::Values(false),
                    ::testing::Values(true),
                    ::testing::Values(2.0f),
                    ::testing::Values(3.0f)
            )
);

INSTANTIATE_TEST_SUITE_P(
        GemmGPUTest_input3_t1,
        GemmGPUTest,
                ::testing::Combine(
                    ::testing::Values(std::vector<std::vector<ov::Dimension::value_type>>{{ 1, 1, 4, 3 }, { 1, 1, 2, 3 }, { 1, 1, 2, 4 }}),
                    ::testing::Values(std::vector<std::vector<float>>{
                        {
                            1.0f, 2.0f, 3.0f, 4.0f,
                            1.0f, 0.0f, 1.0f, 0.0f,
                            0.0f, 0.0f, 0.0f, 0.0f
                        },
                        {
                            3.0f, 2.0f,
                            3.0f, 1.0f,
                            1.0f, 2.0f,
                        },
                        {
                            1.0f, 0.0f,
                            1.0f, 0.0f,
                            2.0f, 2.0f,
                            1.0f, 1.0f,

                        }
                    }),
                    ::testing::ValuesIn(planar_formats),
                    ::testing::ValuesIn(all_types),
                    ::testing::Values(std::vector<float>{
                       15.0f, 6.0f,
                       15.0f, 8.0f,
                       30.0f, 20.0f,
                       27.0f, 19.0f
                    }),
                    ::testing::Values(true),
                    ::testing::Values(false),
                    ::testing::Values(2.0f),
                    ::testing::Values(3.0f)
            )
);

INSTANTIATE_TEST_SUITE_P(
        GemmGPUTest_basic,
        GemmGPUTestRandom,
                ::testing::Combine(
                    ::testing::Values(std::vector<std::vector<ov::Dimension::value_type>>{{ 2, 1, 4, 3 }, { 2, 1, 1, 4 }}),
                    ::testing::Values(std::vector<std::vector<float>>{{}, {}}),
                    ::testing::ValuesIn(planar_formats),
                    ::testing::ValuesIn(float_types),
                    ::testing::Values(std::vector<float>{}),
                    ::testing::Values(false),
                    ::testing::Values(false),
                    ::testing::Values(1.0f),
                    ::testing::Values(0.0f)
            )
);


INSTANTIATE_TEST_SUITE_P(
        GemmGPUTest_basic3_bfyx,
        GemmGPUTestRandom,
                ::testing::Combine(
                    ::testing::Values(std::vector<std::vector<ov::Dimension::value_type>>{{ 5, 1, 500, 9 }, { 5, 1, 1, 500 }}),
                    ::testing::Values(std::vector<std::vector<float>>{{}, {}}),
                    ::testing::ValuesIn(planar_formats),
                    ::testing::ValuesIn(float_types),
                    ::testing::Values(std::vector<float>{}),
                    ::testing::Values(false),
                    ::testing::Values(false),
                    ::testing::Values(1.0f),
                    ::testing::Values(0.0f)
            )
);

INSTANTIATE_TEST_SUITE_P(
        GemmGPUTest_basic_smarcink2,
        GemmGPUTestRandom,
                ::testing::Combine(
                    ::testing::Values(std::vector<std::vector<ov::Dimension::value_type>>{{ 2, 1, 3, 2 }, { 2, 1, 2, 3 }}),
                    ::testing::Values(std::vector<std::vector<float>>{{}, {}}),
                    ::testing::ValuesIn(planar_formats),
                    ::testing::ValuesIn(float_types),
                    ::testing::Values(std::vector<float>{}),
                    ::testing::Values(false),
                    ::testing::Values(false),
                    ::testing::Values(1.0f),
                    ::testing::Values(0.0f)
            )
);

INSTANTIATE_TEST_SUITE_P(
        GemmGPUTest_f_block_4d_formats,
        GemmGPUTestRandom,
                ::testing::Combine(
                    ::testing::Values(std::vector<std::vector<ov::Dimension::value_type>>{{ 1, 32, 3, 2 }, { 1, 32, 2, 3 }}),
                    ::testing::Values(std::vector<std::vector<float>>{{}, {}}),
                    ::testing::ValuesIn(f_blocked_4d_formats),
                    ::testing::ValuesIn(float_types),
                    ::testing::Values(std::vector<float>{}),
                    ::testing::Values(false),
                    ::testing::Values(false),
                    ::testing::Values(1.0f),
                    ::testing::Values(0.0f)
            )
);

INSTANTIATE_TEST_SUITE_P(
        GemmGPUTest_b_block_4d_formats,
        GemmGPUTestRandom,
                ::testing::Combine(
                    ::testing::Values(std::vector<std::vector<ov::Dimension::value_type>>{{ 32, 1, 3, 2 }, { 32, 1, 2, 3 }}),
                    ::testing::Values(std::vector<std::vector<float>>{{}, {}}),
                    ::testing::ValuesIn(b_blocked_4d_formats),
                    ::testing::ValuesIn(float_types),
                    ::testing::Values(std::vector<float>{}),
                    ::testing::Values(false),
                    ::testing::Values(false),
                    ::testing::Values(1.0f),
                    ::testing::Values(0.0f)
            )
);
// TODO: enable in scope of CVS-85940
INSTANTIATE_TEST_SUITE_P(
        DISABLED_GemmGPUTest_f_block_5d_formats,
        GemmGPUTestRandom,
                ::testing::Combine(
                    ::testing::Values(std::vector<std::vector<ov::Dimension::value_type>>{{ 1, 16, 2, 3, 2 }, { 1, 16, 2, 2, 3 }}),
                    ::testing::Values(std::vector<std::vector<float>>{{}, {}}),
                    ::testing::ValuesIn(f_blocked_5d_formats),
                    ::testing::ValuesIn(float_types),
                    ::testing::Values(std::vector<float>{}),
                    ::testing::Values(false),
                    ::testing::Values(false),
                    ::testing::Values(1.0f),
                    ::testing::Values(0.0f)
            )
);

INSTANTIATE_TEST_SUITE_P(
        DISABLED_GemmGPUTest_b_block_5d_formats,
        GemmGPUTestRandom,
                ::testing::Combine(
                    ::testing::Values(std::vector<std::vector<ov::Dimension::value_type>>{{ 16, 1, 2, 3, 2 }, { 16, 1, 2, 2, 3 }}),
                    ::testing::Values(std::vector<std::vector<float>>{{}, {}}),
                    ::testing::ValuesIn(b_blocked_5d_formats),
                    ::testing::ValuesIn(float_types),
                    ::testing::Values(std::vector<float>{}),
                    ::testing::Values(false),
                    ::testing::Values(false),
                    ::testing::Values(1.0f),
                    ::testing::Values(0.0f)
            )
);

struct gemm_base_test_params {
    size_t m_size;
    size_t n_size;
    size_t k_size;
    size_t b0_num;
    size_t f0_num;
    size_t b1_num;
    size_t f1_num;
    size_t b2_num;
    size_t f2_num;
    size_t b_out_num;
    size_t f_out_num;
    bool transpose_input0;
    bool transpose_input1;
    float alpha;
    float beta;
    cldnn::data_types allocate0_type;
    cldnn::data_types allocate1_type;
    cldnn::data_types allocate2_type;
    cldnn::data_types output_type;
    std::vector <int> range0;
    std::vector <int> range1;
    std::vector <int> range2;
    std::string kernel_name;
};

#ifdef ENABLE_ONEDNN_FOR_GPU

#define CASE_GEMM_INT8_ONEDNN_1 1, 64, 64, 1, 1, 1, 1, 1, 1, 1, 1, false, false, \
1.0f, 0.0f, data_types::i8, data_types::i8, data_types::f32, data_types::f32, { -128, 127, 1 }, { -128, 127, 1 }, { -10, 10, 8 }
#define CASE_GEMM_INT8_ONEDNN_2 64, 1, 64, 1, 1, 1, 1, 1, 1, 1, 1, false, false, \
1.0f, 0.0f, data_types::i8, data_types::i8, data_types::f32, data_types::f32, { -128, 127, 1 }, { -128, 127, 1 }, { -10, 10, 8 }
#define CASE_GEMM_INT8_ONEDNN_3 1, 1, 64, 1, 1, 1, 1, 1, 1, 1, 1, false, false, \
1.0f, 0.0f, data_types::i8, data_types::i8, data_types::f32, data_types::f32, { -128, 127, 1 }, { -128, 127, 1 }, { -10, 10, 8 }
#define CASE_GEMM_INT8_ONEDNN_4 64, 64, 64, 1, 1, 1, 1, 1, 1, 1, 1, false, false, \
1.0f, 0.0f, data_types::i8, data_types::i8, data_types::f32, data_types::f32, { -128, 127, 1 }, { -128, 127, 1 }, { -10, 10, 8 }

#define CASE_GEMM_UINT8_ONEDNN_1 1, 64, 64, 2, 2, 2, 2, 2, 2, 2, 2, false, false, \
1.0f, 1.0f, data_types::u8, data_types::i8, data_types::f32, data_types::f32, { 0, 255, 1 }, { -128, 127, 1 }, { -10, 10, 8 }
#define CASE_GEMM_UINT8_ONEDNN_2 64, 1, 64, 2, 2, 2, 2, 2, 2, 2, 2, false, false, \
1.0f, 1.0f, data_types::u8, data_types::i8, data_types::f32, data_types::f32, { 0, 255, 1 }, { -128, 127, 1 }, { -10, 10, 8 }
#define CASE_GEMM_UINT8_ONEDNN_3 1, 1, 64, 2, 2, 2, 2, 2, 2, 2, 2, false, false, \
1.0f, 1.0f, data_types::u8, data_types::i8, data_types::f32, data_types::f32, { 0, 255, 1 }, { -128, 127, 1 }, { -10, 10, 8 }
#define CASE_GEMM_UINT8_ONEDNN_4 64, 64, 64, 2, 2, 2, 2, 2, 2, 2, 2, false, false, \
1.0f, 1.0f, data_types::u8, data_types::i8, data_types::f32, data_types::f32, { 0, 255, 1 }, { -128, 127, 1 }, { -10, 10, 8 }

#define CASE_GEMM_FP16_ONEDNN_1 1, 64, 64, 1, 1, 1, 1, 1, 1, 1, 1, false, false, \
1.0f, 1.0f, data_types::f16, data_types::f16, data_types::f16, data_types::f16, { -1, 1, 1 }, { -1, 1, 1 }, { -1, 1, 1 }
#define CASE_GEMM_FP16_ONEDNN_2 64, 1, 64, 1, 1, 1, 1, 1, 1, 1, 1, false, false, \
1.0f, 1.0f, data_types::f16, data_types::f16, data_types::f16, data_types::f16, { -1, 1, 1 }, { -1, 1, 1 }, { -1, 1, 1 }
#define CASE_GEMM_FP16_ONEDNN_3 1, 1, 64, 1, 1, 1, 1, 1, 1, 1, 1, false, false, \
1.0f, 1.0f, data_types::f16, data_types::f16, data_types::f16, data_types::f16, { -1, 1, 1 }, { -1, 1, 1 }, { -1, 1, 1 }
#define CASE_GEMM_FP16_ONEDNN_4 64, 64, 64, 1, 1, 1, 1, 1, 1, 1, 1, false, false, \
1.0f, 1.0f, data_types::f16, data_types::f16, data_types::f16, data_types::f16, { -1, 1, 1 }, { -1, 1, 1 }, { -1, 1, 1 }

#define CASE_GEMM_FP32_ONEDNN_1 1, 64, 64, 1, 1, 1, 1, 1, 1, 1, 1, false, false, \
1.0f, 1.0f, data_types::f32, data_types::f32, data_types::f32, data_types::f32, { -128, 127, 1 }, { -128, 127, 1 }, { -10, 10, 8 }
#define CASE_GEMM_FP32_ONEDNN_2 64, 1, 64, 1, 1, 1, 1, 1, 1, 1, 1, false, false, \
1.0f, 1.0f, data_types::f32, data_types::f32, data_types::f32, data_types::f32, { -128, 127, 1 }, { -128, 127, 1 }, { -10, 10, 8 }
#define CASE_GEMM_FP32_ONEDNN_3 1, 1, 64, 1, 1, 1, 1, 1, 1, 1, 1, false, false, \
1.0f, 1.0f, data_types::f32, data_types::f32, data_types::f32, data_types::f32, { -128, 127, 1 }, { -128, 127, 1 }, { -10, 10, 8 }
#define CASE_GEMM_FP32_ONEDNN_4 64, 64, 64, 1, 1, 1, 1, 1, 1, 1, 1, false, false, \
1.0f, 1.0f, data_types::f32, data_types::f32, data_types::f32, data_types::f32, { -128, 127, 1 }, { -128, 127, 1 }, { -10, 10, 8 }

#define CASE_GEMM_INT8_NN_TRANSPOSITION_ONEDNN 64, 64, 64, 1, 1, 1, 1, 1, 1, 1, 1, false, false, \
1.0f, 0.0f, data_types::i8, data_types::i8, data_types::f32, data_types::f32, { -128, 127, 1 }, { -128, 127, 1 }, { -10, 10, 8 }
#define CASE_GEMM_INT8_NT_TRANSPOSITION_ONEDNN 64, 64, 64, 1, 1, 1, 1, 1, 1, 1, 1, false, true, \
1.0f, 0.0f, data_types::i8, data_types::i8, data_types::f32, data_types::f32, { -128, 127, 1 }, { -128, 127, 1 }, { -10, 10, 8 }
#define CASE_GEMM_INT8_TN_TRANSPOSITION_ONEDNN 64, 64, 64, 1, 1, 1, 1, 1, 1, 1, 1, true, false, \
1.0f, 0.0f, data_types::i8, data_types::i8, data_types::f32, data_types::f32, { -128, 127, 1 }, { -128, 127, 1 }, { -10, 10, 8 }
#define CASE_GEMM_INT8_TT_TRANSPOSITION_ONEDNN 64, 64, 64, 1, 1, 1, 1, 1, 1, 1, 1, true, true, \
1.0f, 0.0f, data_types::i8, data_types::i8, data_types::f32, data_types::f32, { -128, 127, 1 }, { -128, 127, 1 }, { -10, 10, 8 }

#define CASE_GEMM_INT8_NN_TRANSPOSITION_LEFTOVERS_ONEDNN 13, 32, 64, 1, 1, 1, 1, 1, 1, 1, 1, false, false, \
1.0f, 0.0f, data_types::i8, data_types::i8, data_types::f32, data_types::f32, { -128, 127, 1 }, { -128, 127, 1 }, { -10, 10, 8 }
#define CASE_GEMM_INT8_NT_TRANSPOSITION_LEFTOVERS_ONEDNN 13, 32, 64, 1, 1, 1, 1, 1, 1, 1, 1, false, true, \
1.0f, 0.0f, data_types::i8, data_types::i8, data_types::f32, data_types::f32, { -128, 127, 1 }, { -128, 127, 1 }, { -10, 10, 8 }
#define CASE_GEMM_INT8_TN_TRANSPOSITION_LEFTOVERS_ONEDNN 13, 32, 64, 1, 1, 1, 1, 1, 1, 1, 1, true, false, \
1.0f, 0.0f, data_types::i8, data_types::i8, data_types::f32, data_types::f32, { -128, 127, 1 }, { -128, 127, 1 }, { -10, 10, 8 }
#define CASE_GEMM_INT8_TT_TRANSPOSITION_LEFTOVERS_ONEDNN 13, 32, 64, 1, 1, 1, 1, 1, 1, 1, 1, true, true, \
1.0f, 0.0f, data_types::i8, data_types::i8, data_types::f32, data_types::f32, { -128, 127, 1 }, { -128, 127, 1 }, { -10, 10, 8 }

#define CASE_GEMM_UINT8_NN_TRANSPOSITION_ONEDNN 64, 64, 64, 1, 1, 1, 1, 1, 1, 1, 1, false, false, \
1.0f, 1.0f, data_types::u8, data_types::i8, data_types::f32, data_types::f32, { 0, 255, 1 }, { -128, 127, 1 }, { -10, 10, 8 }
#define CASE_GEMM_UINT8_NT_TRANSPOSITION_ONEDNN 64, 64, 64, 1, 1, 1, 1, 1, 1, 1, 1, false, true, \
1.0f, 1.0f, data_types::u8, data_types::i8, data_types::f32, data_types::f32, { 0, 255, 1 }, { -128, 127, 1 }, { -10, 10, 8 }
#define CASE_GEMM_UINT8_TN_TRANSPOSITION_ONEDNN 64, 64, 64, 1, 1, 1, 1, 1, 1, 1, 1, true, false, \
1.0f, 1.0f, data_types::u8, data_types::i8, data_types::f32, data_types::f32, { 0, 255, 1 }, { -128, 127, 1 }, { -10, 10, 8 }
#define CASE_GEMM_UINT8_TT_TRANSPOSITION_ONEDNN 64, 64, 64, 1, 1, 1, 1, 1, 1, 1, 1, true, true, \
1.0f, 1.0f, data_types::u8, data_types::i8, data_types::f32, data_types::f32, { 0, 255, 1 }, { -128, 127, 1 }, { -10, 10, 8 }

#define CASE_GEMM_UINT8_NN_TRANSPOSITION_LEFTOVERS_ONEDNN 13, 32, 64, 1, 1, 1, 1, 1, 1, 1, 1, false, false, \
1.0f, 1.0f, data_types::u8, data_types::i8, data_types::f32, data_types::f32, { 0, 255, 1 }, { -128, 127, 1 }, { -10, 10, 8 }
#define CASE_GEMM_UINT8_NT_TRANSPOSITION_LEFTOVERS_ONEDNN 13, 32, 64, 1, 1, 1, 1, 1, 1, 1, 1, false, true, \
1.0f, 1.0f, data_types::u8, data_types::i8, data_types::f32, data_types::f32, { 0, 255, 1 }, { -128, 127, 1 }, { -10, 10, 8 }
#define CASE_GEMM_UINT8_TN_TRANSPOSITION_LEFTOVERS_ONEDNN 13, 32, 64, 1, 1, 1, 1, 1, 1, 1, 1, true, false, \
1.0f, 1.0f, data_types::u8, data_types::i8, data_types::f32, data_types::f32, { 0, 255, 1 }, { -128, 127, 1 }, { -10, 10, 8 }
#define CASE_GEMM_UINT8_TT_TRANSPOSITION_LEFTOVERS_ONEDNN 13, 32, 64, 1, 1, 1, 1, 1, 1, 1, 1, true, true, \
1.0f, 1.0f, data_types::u8, data_types::i8, data_types::f32, data_types::f32, { 0, 255, 1 }, { -128, 127, 1 }, { -10, 10, 8 }

#define CASE_GEMM_FP16_NN_TRANSPOSITION_ONEDNN 32, 16, 64, 1, 1, 1, 1, 1, 1, 1, 1, false, false, \
1.0f, 1.0f, data_types::f16, data_types::f16, data_types::f16, data_types::f16, { -1, 1, 1 }, { -1, 1, 1 }, { -1, 1, 1 }
#define CASE_GEMM_FP16_NT_TRANSPOSITION_ONEDNN 16, 64, 64, 1, 1, 1, 1, 1, 1, 1, 1, false, true, \
1.0f, 1.0f, data_types::f16, data_types::f16, data_types::f16, data_types::f16, { -1, 1, 1 }, { -1, 1, 1 }, { -1, 1, 1 }
#define CASE_GEMM_FP16_TN_TRANSPOSITION_ONEDNN 32, 64, 64, 1, 1, 1, 1, 1, 1, 1, 1, true, false, \
1.0f, 1.0f, data_types::f16, data_types::f16, data_types::f16, data_types::f16, { -1, 1, 1 }, { -1, 1, 1 }, { -1, 1, 1 }
#define CASE_GEMM_FP16_TT_TRANSPOSITION_ONEDNN 32, 64, 96, 1, 1, 1, 1, 1, 1, 1, 1, true, true, \
1.0f, 1.0f, data_types::f16, data_types::f16, data_types::f16, data_types::f16, { -1, 1, 1 }, { -1, 1, 1 }, { -1, 1, 1 }

#define CASE_GEMM_FP32_NN_TRANSPOSITION_ONEDNN 32, 16, 64, 1, 1, 1, 1, 1, 1, 1, 1, false, false, \
1.0f, 1.0f, data_types::f32, data_types::f32, data_types::f32, data_types::f32,  { -128, 127, 1 }, { -128, 127, 1 }, { -10, 10, 8 }
#define CASE_GEMM_FP32_NT_TRANSPOSITION_ONEDNN 16, 64, 128, 1, 1, 1, 1, 1, 1, 1, 1, false, true, \
1.0f, 1.0f, data_types::f32, data_types::f32, data_types::f32, data_types::f32,  { -128, 127, 1 }, { -128, 127, 1 }, { -10, 10, 8 }
#define CASE_GEMM_FP32_TN_TRANSPOSITION_ONEDNN 32, 64, 96, 1, 1, 1, 1, 1, 1, 1, 1, true, false, \
1.0f, 1.0f, data_types::f32, data_types::f32, data_types::f32, data_types::f32,  { -128, 127, 1 }, { -128, 127, 1 }, { -10, 10, 8 }
#define CASE_GEMM_FP32_TT_TRANSPOSITION_ONEDNN 32, 64, 64, 1, 1, 1, 1, 1, 1, 1, 1, true, true, \
1.0f, 1.0f, data_types::f32, data_types::f32, data_types::f32, data_types::f32,  { -128, 127, 1 }, { -128, 127, 1 }, { -10, 10, 8 }

#define CASE_GEMM_INT8_BROADCASTING_ONEDNN_1 32, 32, 64, 1, 2, 1, 1, 1, 1, 1, 2, false, false, \
1.0f, 1.0f, data_types::i8, data_types::i8, data_types::f32, data_types::f32, { -128, 127, 1 }, { -128, 127, 1 }, { -10, 10, 8 }
#define CASE_GEMM_INT8_BROADCASTING_ONEDNN_2 32, 32, 64, 2, 1, 1, 1, 1, 1, 2, 1, false, false, \
1.0f, 1.0f, data_types::i8, data_types::i8, data_types::f32, data_types::f32, { -128, 127, 1 }, { -128, 127, 1 }, { -10, 10, 8 }
#define CASE_GEMM_INT8_BROADCASTING_ONEDNN_3 64, 32, 64, 1, 2, 1, 1, 1, 2, 1, 2, false, false, \
1.0f, 1.0f, data_types::i8, data_types::i8, data_types::f32, data_types::f32, { -128, 127, 1 }, { -128, 127, 1 }, { -10, 10, 8 }
#define CASE_GEMM_INT8_BROADCASTING_ONEDNN_4 32, 64, 64, 1, 1, 2, 2, 2, 2, 2, 2, false, false, \
1.0f, 1.0f, data_types::i8, data_types::i8, data_types::f32, data_types::f32, { -128, 127, 1 }, { -128, 127, 1 }, { -10, 10, 8 }

#define CASE_GEMM_FP16_BROADCASTING_ONEDNN_1 32, 32, 64, 1, 2, 1, 1, 1, 1, 1, 2, false, false, \
1.0f, 0.0f, data_types::f16, data_types::f16, data_types::f16, data_types::f16, { -1, 1, 1 }, { -1, 1, 1 }, { -1, 1, 1 }
#define CASE_GEMM_FP16_BROADCASTING_ONEDNN_2 32, 32, 64, 2, 1, 1, 1, 1, 1, 2, 1, false, false, \
1.0f, 0.0f, data_types::f16, data_types::f16, data_types::f16, data_types::f16, { -1, 1, 1 }, { -1, 1, 1 }, { -1, 1, 1 }
#define CASE_GEMM_FP16_BROADCASTING_ONEDNN_3 64, 32, 64, 1, 2, 1, 1, 1, 2, 1, 2, false, false, \
1.0f, 0.0f, data_types::f16, data_types::f16, data_types::f16, data_types::f16, { -1, 1, 1 }, { -1, 1, 1 }, { -1, 1, 1 }
#define CASE_GEMM_FP16_BROADCASTING_ONEDNN_4 32, 64, 64, 1, 1, 2, 2, 2, 2, 2, 2, false, false, \
1.0f, 0.0f, data_types::f16, data_types::f16, data_types::f16, data_types::f16, { -1, 1, 1 }, { -1, 1, 1 }, { -1, 1, 1 }

#define CASE_GEMM_FP32_BROADCASTING_ONEDNN_1 32, 32, 64, 1, 2, 1, 1, 1, 1, 1, 2, false, false, \
1.0f, 0.0f, data_types::f32, data_types::f32, data_types::f32, data_types::f32, { -128, 127, 1 }, { -128, 127, 1 }, { -10, 10, 8 }
#define CASE_GEMM_FP32_BROADCASTING_ONEDNN_2 32, 32, 64, 2, 1, 1, 1, 1, 1, 2, 1, false, false, \
1.0f, 0.0f, data_types::f32, data_types::f32, data_types::f32, data_types::f32, { -128, 127, 1 }, { -128, 127, 1 }, { -10, 10, 8 }
#define CASE_GEMM_FP32_BROADCASTING_ONEDNN_3 64, 32, 64, 1, 2, 1, 1, 1, 2, 1, 2, false, false, \
1.0f, 0.0f, data_types::f32, data_types::f32, data_types::f32, data_types::f32, { -128, 127, 1 }, { -128, 127, 1 }, { -10, 10, 8 }
#define CASE_GEMM_FP32_BROADCASTING_ONEDNN_4 32, 64, 64, 1, 1, 2, 2, 2, 2, 2, 2, false, false, \
1.0f, 0.0f, data_types::f32, data_types::f32, data_types::f32, data_types::f32, { -128, 127, 1 }, { -128, 127, 1 }, { -10, 10, 8 }

#define CASE_GEMM_INT8_COMBO_ONEDNN_1 5, 18, 99, 1, 2, 1, 1, 1, 1, 1, 2, false, false, \
1.0f, 1.0f, data_types::i8, data_types::i8, data_types::f32, data_types::f32, { -128, 127, 1 }, { -128, 127, 1 }, { -10, 10, 8 }
#define CASE_GEMM_INT8_COMBO_ONEDNN_2 1, 32, 65, 2, 1, 1, 1, 1, 1, 2, 1, false, true, \
1.0f, 1.0f, data_types::i8, data_types::i8, data_types::f32, data_types::f32, { -128, 127, 1 }, { -128, 127, 1 }, { -10, 10, 8 }
#define CASE_GEMM_INT8_COMBO_ONEDNN_3 13, 4, 64, 1, 2, 1, 1, 1, 2, 1, 2, true, false, \
1.0f, 1.0f, data_types::i8, data_types::i8, data_types::f32, data_types::f32, { -128, 127, 1 }, { -128, 127, 1 }, { -10, 10, 8 }
#define CASE_GEMM_INT8_COMBO_ONEDNN_4 128, 126, 127, 1, 1, 2, 2, 2, 2, 2, 2, true, true, \
1.0f, 1.0f, data_types::i8, data_types::i8, data_types::f32, data_types::f32, { -128, 127, 1 }, { -128, 127, 1 }, { -10, 10, 8 }

#define CASE_GEMM_UINT8_COMBO_ONEDNN_1 11, 16, 65, 1, 2, 1, 1, 1, 1, 1, 2, false, false, \
1.0f, 1.0f, data_types::u8, data_types::i8, data_types::f32, data_types::f32, { 0, 255, 1 }, { -128, 127, 1 }, { -10, 10, 8 }
#define CASE_GEMM_UINT8_COMBO_ONEDNN_2 13, 14, 64, 2, 1, 1, 1, 1, 1, 2, 1, false, true, \
1.0f, 1.0f, data_types::u8, data_types::i8, data_types::f32, data_types::f32, { 0, 255, 1 }, { -128, 127, 1 }, { -10, 10, 8 }
#define CASE_GEMM_UINT8_COMBO_ONEDNN_3 16, 16, 99, 1, 2, 1, 2, 1, 2, 1, 2, true, false, \
1.0f, 1.0f, data_types::u8, data_types::i8, data_types::f32, data_types::f32, { 0, 255, 1 }, { -128, 127, 1 }, { -10, 10, 8 }
#define CASE_GEMM_UINT8_COMBO_ONEDNN_4 3, 1, 77, 1, 1, 2, 2, 2, 2, 2, 2, true, true, \
1.0f, 1.0f, data_types::u8, data_types::i8, data_types::f32, data_types::f32, { 0, 255, 1 }, { -128, 127, 1 }, { -10, 10, 8 }

// Currently broadcasting support wasn't implemented for f16 cases with biases
#define CASE_GEMM_FP16_COMBO_ONEDNN_1 5, 7, 65, 1, 2, 1, 1, 1, 1, 1, 2, false, false, \
1.0f, 0.0f, data_types::f16, data_types::f16, data_types::f16, data_types::f16, { -1, 1, 1 }, { -1, 1, 1 }, { -1, 1, 1 }
#define CASE_GEMM_FP16_COMBO_ONEDNN_2 32, 8, 128, 2, 1, 1, 1, 1, 1, 2, 1, false, true, \
1.0f, 0.0f, data_types::f16, data_types::f16, data_types::f16, data_types::f16, { -1, 1, 1 }, { -1, 1, 1 }, { -1, 1, 1 }
#define CASE_GEMM_FP16_COMBO_ONEDNN_3 14, 2, 69, 1, 2, 1, 1, 1, 2, 1, 2, true, false, \
1.0f, 0.0f, data_types::f16, data_types::f16, data_types::f16, data_types::f16, { -1, 1, 1 }, { -1, 1, 1 }, { -1, 1, 1 }
#define CASE_GEMM_FP16_COMBO_ONEDNN_4 1, 1, 64, 1, 1, 2, 2, 2, 2, 2, 2, true, true, \
1.0f, 0.0f, data_types::f16, data_types::f16, data_types::f16, data_types::f16, { -1, 1, 1 }, { -1, 1, 1 }, { -1, 1, 1 }

#define CASE_GEMM_FP32_COMBO_ONEDNN_1 7, 17, 64, 1, 2, 1, 1, 1, 1, 1, 2, false, false, \
1.0f, 1.0f, data_types::f32, data_types::f32, data_types::f32, data_types::f32, { -128, 127, 1 }, { -128, 127, 1 }, { -10, 10, 8 }
#define CASE_GEMM_FP32_COMBO_ONEDNN_2 26, 22, 79, 2, 1, 1, 1, 1, 1, 2, 1, false, true, \
1.0f, 1.0f, data_types::f32, data_types::f32, data_types::f32, data_types::f32, { -128, 127, 1 }, { -128, 127, 1 }, { -10, 10, 8 }
#define CASE_GEMM_FP32_COMBO_ONEDNN_3 5, 7, 81, 1, 2, 1, 1, 1, 2, 1, 2, true, false, \
1.0f, 1.0f, data_types::f32, data_types::f32, data_types::f32, data_types::f32, { -128, 127, 1 }, { -128, 127, 1 }, { -10, 10, 8 }
#define CASE_GEMM_FP32_COMBO_ONEDNN_4 61, 1, 99, 1, 1, 2, 2, 2, 2, 2, 2, true, true, \
1.0f, 1.0f, data_types::f32, data_types::f32, data_types::f32, data_types::f32, { -128, 127, 1 }, { -128, 127, 1 }, { -10, 10, 8 }

#endif  // ENABLE_ONEDNN_FOR_GPU

#define CASE_GEMM_INT8_NN_TRANSPOSITION 64, 64, 64, 1, 2, 1, 2, 1, 2, 1, 2, false, false, \
1.5f, 2.0f, data_types::i8, data_types::u8, data_types::f32, data_types::f32, { -128, 127, 1 }, { 0, 255, 1 }, { -10, 10, 8 }
#define CASE_GEMM_INT8_NT_TRANSPOSITION 32, 64, 32, 2, 1, 2, 1, 2, 1, 2, 1, false, true, \
1.7f, 1.3f, data_types::i8, data_types::u8, data_types::f32, data_types::f32, { -128, 127, 1 }, { 0, 255, 1 }, { -10, 10, 8 }
#define CASE_GEMM_INT8_TN_TRANSPOSITION 128, 64, 32, 2, 2, 2, 2, 2, 2, 2, 2, true, false, \
1.0f, 0.0f, data_types::i8, data_types::u8, data_types::f32, data_types::f32, { -128, 127, 1 }, { 0, 255, 1 }, { -10, 10, 8 }
#define CASE_GEMM_INT8_TT_TRANSPOSITION 32, 32, 32, 1, 1, 1, 1, 1, 1, 1, 1, true, true, \
1.2f, 0.5f, data_types::i8, data_types::u8, data_types::f32, data_types::f32, { -128, 127, 1 }, { 0, 255, 1 }, { -10, 10, 8 }

#define CASE_GEMM_INT8_BROADCAST_1 32, 32, 32, 1, 2, 1, 1, 1, 1, 1, 2, false, false, \
1.5f, 2.0f, data_types::i8, data_types::u8, data_types::f32, data_types::f32, { -128, 127, 1 }, { 0, 255, 1 }, { -10, 10, 8 }
#define CASE_GEMM_INT8_BROADCAST_2 32, 32, 64, 2, 1, 1, 1, 1, 1, 2, 1, false, false, \
1.7f, 1.3f, data_types::i8, data_types::u8, data_types::f32, data_types::f32, { -128, 127, 1 }, { 0, 255, 1 }, { -10, 10, 8 }
#define CASE_GEMM_INT8_BROADCAST_3 64, 32, 32, 1, 2, 2, 1, 1, 2, 2, 2, false, false, \
1.0f, 1.5f, data_types::i8, data_types::u8, data_types::f32, data_types::f32, { -128, 127, 1 }, { 0, 255, 1 }, { -10, 10, 8 }
#define CASE_GEMM_INT8_BROADCAST_4 32, 64, 32, 1, 1, 2, 2, 2, 2, 2, 2, false, false, \
1.2f, 0.5f, data_types::i8, data_types::u8, data_types::f32, data_types::f32, { -128, 127, 1 }, { 0, 255, 1 }, { -10, 10, 8 }

#define CASE_GEMM_INT8_LEFTOVERS_1 13, 32, 32, 1, 1, 1, 1, 1, 1, 1, 1, false, false, \
1.5f, 2.0f, data_types::i8, data_types::u8, data_types::f32, data_types::f32, { -128, 127, 1 }, { 0, 255, 1 }, { -10, 10, 8 }
#define CASE_GEMM_INT8_LEFTOVERS_2 13, 32, 32, 1, 1, 1, 1, 1, 1, 1, 1, false, true, \
1.6f, 1.0f, data_types::i8, data_types::u8, data_types::f32, data_types::f32, { -128, 127, 1 }, { 0, 255, 1 }, { -10, 10, 8 }
#define CASE_GEMM_INT8_LEFTOVERS_3 13, 32, 32, 1, 1, 1, 1, 1, 1, 1, 1, true, false, \
1.0f, 1.5f, data_types::i8, data_types::u8, data_types::f32, data_types::f32, { -128, 127, 1 }, { 0, 255, 1 }, { -10, 10, 8 }
#define CASE_GEMM_INT8_LEFTOVERS_4 13, 32, 32, 1, 1, 1, 1, 1, 1, 1, 1, true, true, \
1.7f, 1.3f, data_types::i8, data_types::u8, data_types::f32, data_types::f32, { -128, 127, 1 }, { 0, 255, 1 }, { -10, 10, 8 }
#define CASE_GEMM_INT8_LEFTOVERS_5 32, 13, 32, 1, 1, 1, 1, 1, 1, 1, 1, false, false, \
1.5f, 2.0f, data_types::i8, data_types::u8, data_types::f32, data_types::f32, { -128, 127, 1 }, { 0, 255, 1 }, { -10, 10, 8 }
#define CASE_GEMM_INT8_LEFTOVERS_6 32, 13, 32, 1, 1, 1, 1, 1, 1, 1, 1, false, true, \
1.6f, 1.0f, data_types::i8, data_types::u8, data_types::f32, data_types::f32, { -128, 127, 1 }, { 0, 255, 1 }, { -10, 10, 8 }
#define CASE_GEMM_INT8_LEFTOVERS_7 32, 13, 32, 1, 1, 1, 1, 1, 1, 1, 1, true, false, \
1.0f, 1.5f, data_types::i8, data_types::u8, data_types::f32, data_types::f32, { -128, 127, 1 }, { 0, 255, 1 }, { -10, 10, 8 }
#define CASE_GEMM_INT8_LEFTOVERS_8 32, 13, 32, 1, 1, 1, 1, 1, 1, 1, 1, true, true, \
1.7f, 1.3f, data_types::i8, data_types::u8, data_types::f32, data_types::f32, { -128, 127, 1 }, { 0, 255, 1 }, { -10, 10, 8 }
#define CASE_GEMM_INT8_LEFTOVERS_9 32, 32, 13, 1, 1, 1, 1, 1, 1, 1, 1, false, false, \
1.5f, 2.0f, data_types::i8, data_types::u8, data_types::f32, data_types::f32, { -128, 127, 1 }, { 0, 255, 1 }, { -10, 10, 8 }
#define CASE_GEMM_INT8_LEFTOVERS_10 32, 32, 13, 1, 1, 1, 1, 1, 1, 1, 1, false, true, \
1.6f, 1.0f, data_types::i8, data_types::u8, data_types::f32, data_types::f32, { -128, 127, 1 }, { 0, 255, 1 }, { -10, 10, 8 }
#define CASE_GEMM_INT8_LEFTOVERS_11 32, 32, 13, 1, 1, 1, 1, 1, 1, 1, 1, true, false, \
1.0f, 1.5f, data_types::i8, data_types::u8, data_types::f32, data_types::f32, { -128, 127, 1 }, { 0, 255, 1 }, { -10, 10, 8 }
#define CASE_GEMM_INT8_LEFTOVERS_12 32, 32, 13, 1, 1, 1, 1, 1, 1, 1, 1, true, true, \
1.7f, 1.3f, data_types::i8, data_types::u8, data_types::f32, data_types::f32, { -128, 127, 1 }, { 0, 255, 1 }, { -10, 10, 8 }

#define CASE_GEMM_INT8_COMBO_1 8, 8, 32, 1, 2, 1, 1, 1, 1, 1, 2, false, false, \
1.5f, 2.0f, data_types::i8, data_types::u8, data_types::f32, data_types::f32, { -128, 127, 1 }, { 0, 255, 1 }, { -10, 10, 8 }
#define CASE_GEMM_INT8_COMBO_2 16, 16, 64, 2, 1, 1, 1, 1, 1, 2, 1, false, true, \
1.7f, 0.0f, data_types::i8, data_types::u8, data_types::f32, data_types::f32, { -128, 127, 1 }, { 0, 255, 1 }, { -10, 10, 8 }
#define CASE_GEMM_INT8_COMBO_3 11, 31, 21, 7, 15, 7, 15, 7, 15, 7, 15, true, false, \
1.0f, 1.5f, data_types::i8, data_types::u8, data_types::f32, data_types::f32, { -128, 127, 1 }, { 0, 255, 1 }, { -10, 10, 8 }
#define CASE_GEMM_INT8_COMBO_4 32, 32, 32, 3, 6, 3, 6, 3, 6, 3, 6, true, true, \
1.2f, 4.0f, data_types::i8, data_types::u8, data_types::f32, data_types::f32, { -128, 127, 1 }, { 0, 255, 1 }, { -10, 10, 8 }

#define CASE_GEMM_INT8_SLM_COMBO_1 64, 64, 64, 1, 2, 1, 1, 1, 1, 1, 2, false, false, \
1.5f, 2.0f, data_types::i8, data_types::u8, data_types::f32, data_types::f32, { -128, 127, 1 }, { 0, 255, 1 }, { -10, 10, 8 }
#define CASE_GEMM_INT8_SLM_COMBO_2 384, 384, 64, 2, 1, 1, 1, 1, 1, 2, 1, false, false, \
1.7f, 0.0f, data_types::i8, data_types::u8, data_types::f32, data_types::f32, { -128, 127, 1 }, { 0, 255, 1 }, { -10, 10, 8 }
#define CASE_GEMM_INT8_SLM_COMBO_3 128, 128, 64, 2, 3, 2, 3, 2, 3, 2, 3, false, false, \
1.0f, 1.5f, data_types::i8, data_types::u8, data_types::f32, data_types::f32, { -128, 127, 1 }, { 0, 255, 1 }, { -10, 10, 8 }
#define CASE_GEMM_INT8_SLM_COMBO_4 256, 64, 64, 3, 6, 3, 6, 3, 6, 3, 6, false, false, \
1.2f, 4.0f, data_types::i8, data_types::u8, data_types::f32, data_types::f32, { -128, 127, 1 }, { 0, 255, 1 }, { -10, 10, 8 }

#define CASE_GEMM_FP32_TILED_NN_1 32, 32, 32, 1, 1, 1, 1, 1, 1, 1, 1, false, false, \
1.5f, 2.0f, data_types::f32, data_types::f32, data_types::f32, data_types::f32, { -10, 10, 8 }, { -10, 10, 8 }, { -10, 10, 8 }
#define CASE_GEMM_FP32_TILED_NN_2 64, 64, 64, 1, 1, 1, 1, 1, 1, 1, 1, false, false, \
1.7f, 0.0f, data_types::f32, data_types::f32, data_types::f32, data_types::f32, { -10, 10, 8 }, { -10, 10, 8 }, { -10, 10, 8 }
#define CASE_GEMM_FP32_TILED_NN_3 31, 47, 65, 1, 1, 1, 1, 1, 1, 1, 1, false, false, \
1.0f, 1.5f, data_types::f32, data_types::f32, data_types::f32, data_types::f32, { -10, 10, 8 }, { -10, 10, 8 }, { -10, 10, 8 }
#define CASE_GEMM_FP32_TILED_NN_4 65, 31, 47, 1, 1, 1, 1, 1, 1, 1, 1, false, false, \
1.0f, 4.0f, data_types::f32, data_types::f32, data_types::f32, data_types::f32, { -10, 10, 8 }, { -10, 10, 8 }, { -10, 10, 8 }

#define CASE_GEMM_FP32_TILED_NT_1 16, 16, 16, 1, 1, 1, 1, 1, 1, 1, 1, false, true, \
1.5f, 2.0f, data_types::f32, data_types::f32, data_types::f32, data_types::f32, { -10, 10, 8 }, { -10, 10, 8 }, { -10, 10, 8 }
#define CASE_GEMM_FP32_TILED_NT_2 32, 32, 32, 1, 1, 1, 1, 1, 1, 1, 1, false, true, \
1.7f, 0.0f, data_types::f32, data_types::f32, data_types::f32, data_types::f32, { -10, 10, 8 }, { -10, 10, 8 }, { -10, 10, 8 }
#define CASE_GEMM_FP32_TILED_NT_3 64, 32, 64, 1, 1, 1, 1, 1, 1, 1, 1, false, true, \
1.0f, 1.5f, data_types::f32, data_types::f32, data_types::f32, data_types::f32, { -10, 10, 8 }, { -10, 10, 8 }, { -10, 10, 8 }
#define CASE_GEMM_FP32_TILED_NT_4 16, 128, 64, 1, 1, 1, 1, 1, 1, 1, 1, false, true, \
1.0f, 4.0f, data_types::f32, data_types::f32, data_types::f32, data_types::f32, { -10, 10, 8 }, { -10, 10, 8 }, { -10, 10, 8 }

#define CASE_GEMM_FP32_TILED_TN_1 16, 16, 16, 1, 1, 1, 1, 1, 1, 1, 1, true, false, \
1.5f, 2.0f, data_types::f32, data_types::f32, data_types::f32, data_types::f32, { -10, 10, 8 }, { -10, 10, 8 }, { -10, 10, 8 }
#define CASE_GEMM_FP32_TILED_TN_2 32, 32, 32, 1, 1, 1, 1, 1, 1, 1, 1, true, false, \
1.7f, 0.0f, data_types::f32, data_types::f32, data_types::f32, data_types::f32, { -10, 10, 8 }, { -10, 10, 8 }, { -10, 10, 8 }
#define CASE_GEMM_FP32_TILED_TN_3 64, 32, 64, 1, 1, 1, 1, 1, 1, 1, 1, true, false, \
1.0f, 1.5f, data_types::f32, data_types::f32, data_types::f32, data_types::f32, { -10, 10, 8 }, { -10, 10, 8 }, { -10, 10, 8 }
#define CASE_GEMM_FP32_TILED_TN_4 16, 128, 64, 1, 1, 1, 1, 1, 1, 1, 1, true, false, \
1.0f, 4.0f, data_types::f32, data_types::f32, data_types::f32, data_types::f32, { -10, 10, 8 }, { -10, 10, 8 }, { -10, 10, 8 }

#define CASE_GEMM_FP32_TILED_TT_1 16, 16, 16, 1, 1, 1, 1, 1, 1, 1, 1, true, true, \
1.5f, 2.0f, data_types::f32, data_types::f32, data_types::f32, data_types::f32, { -10, 10, 8 }, { -10, 10, 8 }, { -10, 10, 8 }
#define CASE_GEMM_FP32_TILED_TT_2 32, 32, 32, 1, 1, 1, 1, 1, 1, 1, 1, true, true, \
1.7f, 0.0f, data_types::f32, data_types::f32, data_types::f32, data_types::f32, { -10, 10, 8 }, { -10, 10, 8 }, { -10, 10, 8 }
#define CASE_GEMM_FP32_TILED_TT_3 64, 32, 64, 1, 1, 1, 1, 1, 1, 1, 1, true, true, \
1.0f, 1.5f, data_types::f32, data_types::f32, data_types::f32, data_types::f32, { -10, 10, 8 }, { -10, 10, 8 }, { -10, 10, 8 }
#define CASE_GEMM_FP32_TILED_TT_4 16, 128, 64, 1, 1, 1, 1, 1, 1, 1, 1, true, true, \
1.0f, 4.0f, data_types::f32, data_types::f32, data_types::f32, data_types::f32, { -10, 10, 8 }, { -10, 10, 8 }, { -10, 10, 8 }

#define CASE_GEMM_FP32_TILED_NN_BROADCAST_1 64, 96, 32, 1, 2, 1, 1, 1, 1, 1, 2, false, false, \
1.5f, 2.0f, data_types::f32, data_types::f32, data_types::f32, data_types::f32, { -10, 10, 8 }, { -10, 10, 8 }, { -10, 10, 8 }
#define CASE_GEMM_FP32_TILED_NN_BROADCAST_2 32, 16, 16, 2, 1, 1, 1, 1, 1, 2, 1, false, false, \
1.7f, 0.0f, data_types::f32, data_types::f32, data_types::f32, data_types::f32, { -10, 10, 8 }, { -10, 10, 8 }, { -10, 10, 8 }
#define CASE_GEMM_FP32_TILED_NN_BROADCAST_3 5, 1, 3, 1, 2, 2, 1, 1, 2, 2, 2, false, false, \
1.0f, 1.5f, data_types::f32, data_types::f32, data_types::f32, data_types::f32, { -10, 10, 8 }, { -10, 10, 8 }, { -10, 10, 8 }
#define CASE_GEMM_FP32_TILED_NN_BROADCAST_4 64, 1, 2, 1, 1, 2, 2, 2, 2, 2, 2, false, false, \
1.0f, 4.0f, data_types::f32, data_types::f32, data_types::f32, data_types::f32, { -10, 10, 8 }, { -10, 10, 8 }, { -10, 10, 8 }

// Reduced shape from real model MatMul_147904 (M=128, K=1025, N=199, f_num=32)
// Key OOB conditions preserved: N%16=7, K%16=1; M and batch reduced to keep CPU ref cost low
#define CASE_GEMM_FP32_TILED_NN_UNALIGNED_1 32, 199, 17, 1, 4, 1, 4, 1, 1, 1, 4, false, false, \
1.0f, 0.0f, data_types::f32, data_types::f32, data_types::f32, data_types::f32, { -10, 10, 8 }, { -10, 10, 8 }, { -10, 10, 8 }

#define CASE_GEMM_FP16_TILED_NN_1 64, 32, 32, 1, 1, 1, 1, 1, 1, 1, 1, false, false, \
1.5f, 2.0f, data_types::f16, data_types::f16, data_types::f16, data_types::f16, { -1, 1, 1 }, { -1, 1, 1 }, { -1, 1, 1 }
#define CASE_GEMM_FP16_TILED_NN_2 128, 64, 64, 1, 1, 1, 1, 1, 1, 1, 1, false, false, \
1.7f, 0.0f, data_types::f16, data_types::f16, data_types::f16, data_types::f16, { -1, 1, 1 }, { -1, 1, 1 }, { -1, 1, 1 }
#define CASE_GEMM_FP16_TILED_NN_3 131, 17, 15, 1, 1, 1, 1, 1, 1, 1, 1, false, false, \
1.0f, 1.5f, data_types::f16, data_types::f16, data_types::f16, data_types::f16, { -1, 1, 1 }, { -1, 1, 1 }, { -1, 1, 1 }
#define CASE_GEMM_FP16_TILED_NN_4 33, 17, 17, 1, 1, 1, 1, 1, 1, 1, 1, false, false, \
1.0f, 4.0f, data_types::f16, data_types::f16, data_types::f16, data_types::f16, { -1, 1, 1 }, { -1, 1, 1 }, { -1, 1, 1 }

#define CASE_GEMM_FP16_TILED_NT_1 16, 16, 16, 1, 1, 1, 1, 1, 1, 1, 1, false, true, \
1.5f, 2.0f, data_types::f16, data_types::f16, data_types::f16, data_types::f16, { -1, 1, 1 }, { -1, 1, 1 }, { -1, 1, 1 }
#define CASE_GEMM_FP16_TILED_NT_2 32, 32, 32, 1, 1, 1, 1, 1, 1, 1, 1, false, true, \
1.7f, 0.0f, data_types::f16, data_types::f16, data_types::f16, data_types::f16, { -1, 1, 1 }, { -1, 1, 1 }, { -1, 1, 1 }
#define CASE_GEMM_FP16_TILED_NT_3 64, 32, 64, 1, 1, 1, 1, 1, 1, 1, 1, false, true, \
1.0f, 1.5f, data_types::f16, data_types::f16, data_types::f16, data_types::f16, { -1, 1, 1 }, { -1, 1, 1 }, { -1, 1, 1 }
#define CASE_GEMM_FP16_TILED_NT_4 16, 128, 64, 1, 1, 1, 1, 1, 1, 1, 1, false, true, \
1.0f, 4.0f, data_types::f16, data_types::f16, data_types::f16, data_types::f16, { -1, 1, 1 }, { -1, 1, 1 }, { -1, 1, 1 }

#define CASE_GEMM_FP16_TILED_TN_1 16, 16, 16, 1, 1, 1, 1, 1, 1, 1, 1, true, false, \
1.5f, 2.0f, data_types::f16, data_types::f16, data_types::f16, data_types::f16, { -1, 1, 1 }, { -1, 1, 1 }, { -1, 1, 1 }
#define CASE_GEMM_FP16_TILED_TN_2 32, 32, 32, 1, 1, 1, 1, 1, 1, 1, 1, true, false, \
1.7f, 0.0f, data_types::f16, data_types::f16, data_types::f16, data_types::f16, { -1, 1, 1 }, { -1, 1, 1 }, { -1, 1, 1 }
#define CASE_GEMM_FP16_TILED_TN_3 64, 32, 64, 1, 1, 1, 1, 1, 1, 1, 1, true, false, \
1.0f, 1.5f, data_types::f16, data_types::f16, data_types::f16, data_types::f16, { -1, 1, 1 }, { -1, 1, 1 }, { -1, 1, 1 }
#define CASE_GEMM_FP16_TILED_TN_4 16, 128, 64, 1, 1, 1, 1, 1, 1, 1, 1, true, false, \
1.0f, 4.0f, data_types::f16, data_types::f16, data_types::f16, data_types::f16, { -1, 1, 1 }, { -1, 1, 1 }, { -1, 1, 1 }

#define CASE_GEMM_FP16_TILED_TT_1 16, 16, 16, 1, 1, 1, 1, 1, 1, 1, 1, true, true, \
1.5f, 2.0f, data_types::f16, data_types::f16, data_types::f16, data_types::f16, { -1, 1, 1 }, { -1, 1, 1 }, { -1, 1, 1 }
#define CASE_GEMM_FP16_TILED_TT_2 32, 32, 32, 1, 1, 1, 1, 1, 1, 1, 1, true, true, \
1.7f, 0.0f, data_types::f16, data_types::f16, data_types::f16, data_types::f16, { -1, 1, 1 }, { -1, 1, 1 }, { -1, 1, 1 }
#define CASE_GEMM_FP16_TILED_TT_3 64, 32, 64, 1, 1, 1, 1, 1, 1, 1, 1, true, true, \
1.0f, 1.5f, data_types::f16, data_types::f16, data_types::f16, data_types::f16, { -1, 1, 1 }, { -1, 1, 1 }, { -1, 1, 1 }
#define CASE_GEMM_FP16_TILED_TT_4 16, 128, 64, 1, 1, 1, 1, 1, 1, 1, 1, true, true, \
1.0f, 4.0f, data_types::f16, data_types::f16, data_types::f16, data_types::f16, { -1, 1, 1 }, { -1, 1, 1 }, { -1, 1, 1 }

#define CASE_GEMM_FP16_TILED_NN_BROADCAST_1 64, 96, 128, 1, 2, 1, 1, 1, 1, 1, 2, false, false, \
1.5f, 2.0f, data_types::f16, data_types::f16, data_types::f16, data_types::f16, { -1, 1, 1 }, { -1, 1, 1 }, { -1, 1, 1 }
#define CASE_GEMM_FP16_TILED_NN_BROADCAST_2 64, 16, 64, 2, 1, 1, 1, 1, 1, 2, 1, false, false, \
1.7f, 0.0f, data_types::f16, data_types::f16, data_types::f16, data_types::f16, { -1, 1, 1 }, { -1, 1, 1 }, { -1, 1, 1 }
#define CASE_GEMM_FP16_TILED_NN_BROADCAST_3 1, 2, 3, 1, 2, 2, 1, 1, 2, 2, 2, false, false, \
1.0f, 1.5f, data_types::f16, data_types::f16, data_types::f16, data_types::f16, { -1, 1, 1 }, { -1, 1, 1 }, { -1, 1, 1 }
#define CASE_GEMM_FP16_TILED_NN_BROADCAST_4 8, 8, 8, 1, 1, 2, 2, 2, 2, 2, 2, false, false, \
1.0f, 4.0f, data_types::f16, data_types::f16, data_types::f16, data_types::f16, { -1, 1, 1 }, { -1, 1, 1 }, { -1, 1, 1 }

template <typename gemm_params, typename input0_type, typename input1_type, typename input2_type, typename output_type, typename accumulator_type>
class GemmBaseTest : public ::testing::TestWithParam<gemm_params> {
public:
    virtual ov::intel_gpu::ImplementationDesc getImplementationDesc(gemm_params& p) {
         return { format::bfyx, p.kernel_name };
    }

    tests::random_generator rg;

    void SetUp() override {
        rg.set_seed(GET_SUITE_NAME);
    }

    inline size_t getGemmIndex(size_t x, size_t y, size_t f, size_t b, size_t x_size, size_t y_size, size_t f_num, size_t b_num,
                               size_t x_pitch, size_t y_pitch, size_t f_pitch, size_t b_pitch) {
        return (x % x_size) * x_pitch + (y % y_size) * y_pitch + (f % f_num) * f_pitch + (b % b_num) * b_pitch;
    }

    void execute(gemm_params& p, bool is_caching_test = false) {
        auto y0_size = p.m_size;
        auto y0_pitch = p.k_size;
        auto x0_size = p.k_size;
        auto x0_pitch = 1;
        auto f0_pitch = y0_size * x0_size;
        auto b0_pitch = p.f0_num * f0_pitch;

        auto y1_size = p.k_size;
        auto y1_pitch = p.n_size;
        auto x1_size = p.n_size;
        auto x1_pitch = 1;
        auto f1_pitch = y1_size * x1_size;
        auto b1_pitch = p.f1_num * f1_pitch;

        auto y2_size = p.m_size;
        auto y2_pitch = p.n_size;
        auto x2_size = p.n_size;
        auto x2_pitch = 1;
        auto f2_pitch = y2_size * x2_size;
        auto b2_pitch = p.f2_num * f2_pitch;

        auto y_out_size = p.m_size;
        auto y_out_pitch = p.n_size;
        auto x_out_size = p.n_size;
        auto x_out_pitch = 1;
        auto f_out_pitch = y_out_size * x_out_size;
        auto b_out_pitch = p.f_out_num * f_out_pitch;

        if (p.transpose_input0) {
            y0_size = p.k_size;
            y0_pitch = p.m_size;
            x0_size = p.m_size;
            x0_pitch = 1;
        }

        if (p.transpose_input1) {
            y1_size = p.n_size;
            y1_pitch = p.k_size;
            x1_size = p.k_size;
            x1_pitch = 1;
        }

        auto& engine = get_test_engine();
        auto input0_size = tensor((int)p.b0_num, (int)p.f0_num, (int)x0_size, (int)y0_size);
        VVVVF<input0_type> input0_data = rg.generate_random_4d<input0_type>(p.b0_num, p.f0_num, x0_size, y0_size, p.range0[0], p.range0[1], p.range0[2]);
        auto input0_data_bfyx = flatten_4d(format::bfyx, input0_data);
        auto input0_mem = engine.allocate_memory({ p.allocate0_type, format::bfyx, input0_size });
        set_values(input0_mem, input0_data_bfyx);

        auto input1_size = tensor((int)p.b1_num, (int)p.f1_num, (int)x1_size, (int)y1_size);
        VVVVF<input1_type> input1_data = rg.generate_random_4d<input1_type>(p.b1_num, p.f1_num, x1_size, y1_size, p.range1[0], p.range1[1], p.range1[2]);
        auto input1_data_bfyx = flatten_4d(format::bfyx, input1_data);
        auto input1_mem = engine.allocate_memory({ p.allocate1_type, format::bfyx, input1_size });
        set_values(input1_mem, input1_data_bfyx);

        auto input2_size = tensor((int)p.b2_num, (int)p.f2_num, (int)x2_size, (int)y2_size);
        VVVVF<input2_type> input2_data = rg.generate_random_4d<input2_type>(p.b2_num, p.f2_num, x2_size, y2_size, p.range2[0], p.range2[1], p.range2[2]);
        auto input2_data_bfyx = flatten_4d(format::bfyx, input2_data);
        auto input2_mem = engine.allocate_memory({ p.allocate2_type, format::bfyx, input2_size });
        set_values(input2_mem, input2_data_bfyx);

        std::vector<output_type> out_data(p.b_out_num * p.f_out_num * p.m_size * p.n_size);

        for (size_t b = 0; b < p.b_out_num; ++b) {
            for (size_t f = 0; f < p.f_out_num; ++f) {
                for (size_t y = 0; y < p.m_size; ++y) {
                    for (size_t x = 0; x < p.n_size; ++x) {
                        size_t input2_data_index = getGemmIndex(x, y, f, b, x2_size, y2_size, p.f2_num, p.b2_num, x2_pitch, y2_pitch, f2_pitch, b2_pitch);
                        size_t out_data_index = getGemmIndex(x, y, f, b, x_out_size, y_out_size, p.f_out_num, p.b_out_num,
                                                             x_out_pitch, y_out_pitch, f_out_pitch, b_out_pitch);
                        accumulator_type acc = 0;

                        for (size_t k = 0; k < p.k_size; ++k) {
                            size_t input0_data_index = getGemmIndex(k * (!p.transpose_input0) + y * p.transpose_input0, y * (!p.transpose_input0) +
                            k * p.transpose_input0, f, b, x0_size, y0_size, p.f0_num, p.b0_num, x0_pitch, y0_pitch, f0_pitch, b0_pitch);
                            size_t input1_data_index = getGemmIndex(x * (!p.transpose_input1) + k * p.transpose_input1, k * (!p.transpose_input1) +
                            x * p.transpose_input1, f, b, x1_size, y1_size, p.f1_num, p.b1_num, x1_pitch, y1_pitch, f1_pitch, b1_pitch);
                            acc += (accumulator_type)input0_data_bfyx[input0_data_index] * (accumulator_type)input1_data_bfyx[input1_data_index];
                        }

                        out_data[out_data_index] = (output_type)acc;
                        out_data[out_data_index] *= (output_type)p.alpha;
                        if (p.beta)
                            out_data[out_data_index] += (output_type)p.beta * (output_type)input2_data_bfyx[input2_data_index];
                    }
                }
            }
        }

        topology topology;
        topology.add(input_layout("input0", input0_mem->get_layout()));
        topology.add(input_layout("input1", input1_mem->get_layout()));
        if (p.beta != 0) {
            topology.add(input_layout("input2", input2_mem->get_layout()));
            topology.add(gemm("gemm_bfyx", { input_info("input0"), input_info("input1"), input_info("input2") }, p.output_type, p.transpose_input0, p.transpose_input1, p.alpha, p.beta));
        } else {
            topology.add(gemm("gemm_bfyx", { input_info("input0"), input_info("input1") }, p.output_type, p.transpose_input0, p.transpose_input1, p.alpha, p.beta));
        }
        topology.add(reorder("reorder_bfyx", input_info("gemm_bfyx"), format::bfyx, data_types::f32));

        ov::intel_gpu::ImplementationDesc gemm_impl = getImplementationDesc(p);

        // gemm_mmad_int8_slm requires SIMD8 with no wider-SIMD fallback
        const auto& supported_simd = engine.get_device_info().supported_simd_sizes;
        if (p.kernel_name == "gemm_mmad_int8_slm" &&
            std::none_of(supported_simd.begin(), supported_simd.end(), [](size_t s) { return s == 8; })) {
            GTEST_SKIP() << p.kernel_name << " requires SIMD8 which is not supported on this platform";
        }

        ExecutionConfig cfg = get_test_default_config(engine);
        cfg.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"gemm_bfyx", gemm_impl} }));

        cldnn::network::ptr network = get_network(engine, topology, cfg, get_test_stream_ptr(), is_caching_test);
        network->set_input_data("input0", input0_mem);
        network->set_input_data("input1", input1_mem);
        if (p.beta != 0) {
            network->set_input_data("input2", input2_mem);
        }
        auto outputs = network->execute();
        auto output = outputs.at("reorder_bfyx").get_memory();
        mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

        const float threshold_int8 = 1.f;
        const float threshold_fp16 = 1e-1;
        const float threshold_fp32 = 3e-4;

        ASSERT_EQ(output_ptr.size(), (size_t)(p.b_out_num * p.f_out_num * p.m_size * p.n_size));
        if (sizeof(input0_type) == 1) {
            for (size_t i = 0; i < out_data.size(); ++i) {
                ASSERT_NEAR(float(output_ptr[i]), float(out_data[i]), threshold_int8) << "index = " << i;
            }
        } else if (sizeof(input0_type) == 2) {
            for (size_t i = 0; i < out_data.size(); ++i) {
                ASSERT_NEAR(float(output_ptr[i]), float(out_data[i]), threshold_fp16) << "index = " << i;
            }
        } else {
            for (size_t i = 0; i < out_data.size(); ++i) {
                ASSERT_NEAR(float(output_ptr[i]), float(out_data[i]), threshold_fp32) << "index = " << i;
            }
        }
    }
};

#ifdef ENABLE_ONEDNN_FOR_GPU
struct gemm_onednn_test_params {
    std::vector<tensor> in_shapes;
    tensor out_shape;
    tensor kernel;
    tensor pad;
    data_types data_type_in0;
    data_types data_type_in1;
    data_types data_type_in2;
    format input_format;
    data_types default_type;
    format default_format;
};

template <typename T>
class GemmOneDNNTest : public ::testing::TestWithParam<T> {
public:
    tests::random_generator rg;
    cldnn::engine& engine = get_test_engine();
    topology topology_ocl;
    topology topology_onednn;

    ExecutionConfig config_ocl;
    ExecutionConfig config_onednn;

    float tolerance = 0.0f;

    void SetUp() override {
        rg.set_seed(GET_SUITE_NAME);
        config_ocl.set_property(ov::intel_gpu::optimize_data(true));
        config_ocl.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
        if (engine.get_device_info().supports_immad) {
            config_onednn.set_property(ov::intel_gpu::optimize_data(true));
            config_onednn.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
        }
    }

    void execute(T& p) {
        auto input0_prim = get_generated_random_1d_mem(engine, get_input_layout(p, 0));
        auto input1_prim = get_generated_random_1d_mem(engine, get_input_layout(p, 1));

        network network_ocl(engine, topology_ocl, config_ocl);
        network network_onednn(engine, topology_onednn, config_onednn);

        network_ocl.set_input_data("input0", input0_prim);
        network_ocl.set_input_data("input1", input1_prim);
        network_onednn.set_input_data("input0", input0_prim);
        network_onednn.set_input_data("input1", input1_prim);

        compare(network_ocl, network_onednn, p);
    }

    void compare(network& network_ocl, network& network_onednn, T& p) {
        auto outputs_ocl = network_ocl.execute();
        auto outputs_onednn = network_onednn.execute();

        ASSERT_EQ(outputs_ocl.size(), outputs_onednn.size());
        ASSERT_EQ(outputs_ocl.size(), size_t(1));

        auto val_ocl = get_output_values_to_float(network_ocl, outputs_ocl.begin()->second);
        auto val_onednn = get_output_values_to_float(network_onednn, outputs_onednn.begin()->second);

        ASSERT_EQ(val_ocl.size(), val_onednn.size());

        for (size_t i = 0; i < val_ocl.size(); i++) {
            ASSERT_NEAR(val_ocl[i], val_onednn[i], tolerance)
                << "tolerance = " << tolerance
                << "\ni = " << i
                << "\nocl[i] = " << val_ocl[i]
                << "\nonednn[i] = " << val_onednn[i];
        }
    }

    layout get_input_layout(T& p, int in_no) {
        auto pad = p.pad;
        std::vector<ov::Dimension::value_type> pad_ = { 0, 0, pad.spatial[0], pad.spatial[1] };
        if (in_no == 0)
            return layout{ p.data_type_in0, p.input_format, p.in_shapes.at(0), padding{ pad_ } };
        else if (in_no == 1)
            return layout{ p.data_type_in1, p.input_format, p.in_shapes.at(1), padding{ pad_ } };
        else
            return layout{ p.data_type_in2, p.input_format, p.in_shapes.at(2), padding{ pad_ } };
    }

    cldnn::memory::ptr get_generated_random_1d_mem(cldnn::engine& engine, cldnn::layout l) {
        auto prim = engine.allocate_memory(l);
        cldnn::tensor s = l.get_tensor();
        if (l.data_type == cldnn::data_types::i8 || l.data_type == cldnn::data_types::u8) {
            VF<uint8_t> rnd_vec = rg.generate_random_1d<uint8_t>(s.count(), -200, 200);
            set_values(prim, rnd_vec);
        } else if (l.data_type == cldnn::data_types::f16) {
            VF<ov::float16> rnd_vec = rg.generate_random_1d<ov::float16>(s.count(), -1, 1);
            set_values(prim, rnd_vec);
        } else {
            VF<float> rnd_vec = rg.generate_random_1d<float>(s.count(), -1, 1);
            set_values(prim, rnd_vec);
        }

        return prim;
    }
};

class gemm_onednn_ndims : public GemmOneDNNTest<gemm_onednn_test_params> {};
TEST_P(gemm_onednn_ndims, basic) {
    if (!engine.get_device_info().supports_immad)
        return;

    auto p = GetParam();

    auto in_layout0 = get_input_layout(p, 0);
    auto in_layout1 = get_input_layout(p, 1);

    topology_ocl.add(input_layout("input0", in_layout0));
    topology_ocl.add(input_layout("input1", in_layout1));
    topology_ocl.add(gemm("gemm0_ocl", { input_info("input0"), input_info("input1") }, data_types::f32, false, false, 1.f, 0.f, in_layout0.get_rank(), in_layout1.get_rank()));
    topology_ocl.add(reorder("reorder0", input_info("gemm0_ocl"), p.default_format, data_types::f32));

    topology_onednn.add(input_layout("input0", get_input_layout(p, 0)));
    topology_onednn.add(input_layout("input1", get_input_layout(p, 1)));
    topology_onednn.add(gemm("gemm0_onednn", { input_info("input0"), input_info("input1") }, data_types::f32, false, false, 1.f, 0.f, in_layout0.get_rank(), in_layout1.get_rank()));
    topology_onednn.add(reorder("reorder0", input_info("gemm0_onednn"), p.default_format, data_types::f32));

    ov::intel_gpu::ImplementationDesc gemm_impl_ocl = { p.default_format, "", impl_types::ocl };
    config_ocl.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ { "gemm0_ocl", gemm_impl_ocl } }));

    ov::intel_gpu::ImplementationDesc gemm_impl_onednn = { p.default_format, "", impl_types::onednn };
    config_onednn.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ { "gemm0_onednn", gemm_impl_onednn } }));

    tolerance = default_tolerance(p.default_type);
    execute(p);
}
#define CASE_GEMM_ONEDNN_FP16_4D { { 2, 3, 2, 2 }, { 2, 3, 2, 2 } }, { 2, 3, 2, 2 }, tensor{ 1 }, tensor{ 0 }, \
data_types::f16, data_types::f16, data_types::f16, format::bfyx, data_types::f16, format::bfyx
#define CASE_GEMM_ONEDNN_FP16_5D { { 1, 3, 4, 4, 4 }, { 1, 3, 4, 4, 4 } }, { 1, 3, 4, 4, 4 }, tensor{ 1 }, tensor{ 0 }, \
data_types::f16, data_types::f16, data_types::f16, format::bfzyx, data_types::f16, format::bfzyx
#define CASE_GEMM_ONEDNN_FP16_6D { { 2, 3, 5, 4, 3, 2 }, { 2, 3, 4, 5, 3, 2 } }, { 2, 3, 5, 5, 3, 2 }, tensor{ 1 }, tensor{ 0 }, \
data_types::f16, data_types::f16, data_types::f16, format::bfwzyx, data_types::f16, format::bfwzyx
#define CASE_GEMM_ONEDNN_I8_4D { { 2, 3, 2, 2 }, { 2, 3, 2, 2 } }, { 2, 3, 2, 2 }, tensor{ 1 }, tensor{ 0 }, \
data_types::i8, data_types::i8, data_types::i8, format::bfyx, data_types::i8, format::bfyx
#define CASE_GEMM_ONEDNN_I8_5D { { 1, 3, 4, 4, 4 }, { 1, 3, 4, 4, 4 } }, { 1, 3, 4, 4, 4 }, tensor{ 1 }, tensor{ 0 }, \
data_types::i8, data_types::i8, data_types::i8, format::bfzyx, data_types::i8, format::bfzyx
#define CASE_GEMM_ONEDNN_I8_6D { { 2, 3, 5, 4, 3, 2 }, { 2, 3, 4, 5, 3, 2 } }, { 2, 3, 5, 5, 3, 2 }, tensor{ 1 }, tensor{ 0 }, \
data_types::i8, data_types::i8, data_types::i8, format::bfwzyx, data_types::i8, format::bfwzyx

INSTANTIATE_TEST_SUITE_P(gemm_gpu, gemm_onednn_ndims, ::testing::ValuesIn(std::vector<gemm_onednn_test_params>{
    gemm_onednn_test_params{ CASE_GEMM_ONEDNN_FP16_4D },
    gemm_onednn_test_params{ CASE_GEMM_ONEDNN_FP16_5D },
    gemm_onednn_test_params{ CASE_GEMM_ONEDNN_FP16_6D },
    gemm_onednn_test_params{ CASE_GEMM_ONEDNN_I8_4D },
    gemm_onednn_test_params{ CASE_GEMM_ONEDNN_I8_5D },
    gemm_onednn_test_params{ CASE_GEMM_ONEDNN_I8_6D },
}));

class gemm_onednn: public ::testing::Test {
public:
    void test_impl_replacement_with_cldnn(bool is_caching_test) {
        auto& engine = get_test_engine();

        if (!engine.get_device_info().supports_immad)
            return;

        ov::Shape in1_shape = { 1, 1, 3, 4 };
        ov::Shape in2_shape = { 1, 4 };
        auto in1_layout = layout{ov::PartialShape::dynamic(in1_shape.size()), data_types::f16, format::bfyx};
        auto in2_layout = layout{ov::PartialShape::dynamic(in2_shape.size()), data_types::f16, format::bfyx};
        auto input1 = engine.allocate_memory(layout{ov::PartialShape(in1_shape), data_types::f16, format::bfyx});
        auto input2 = engine.allocate_memory(layout{ov::PartialShape(in2_shape), data_types::f16, format::bfyx});

        std::vector<ov::float16> input1_data = {
            1.f, -2.f, 3.f, -4.f,
            5.f, 6.f, 1.f, 2.f,
            3.f, 3.f, 2.f, -1.f,
        };

        std::vector<ov::float16> input2_data = {
            2.f, 5.f, -4.f, -7.f,
        };
        set_values(input1, input1_data);
        set_values(input2, input2_data);

        std::vector<ov::float16> out_data = {
            8.f, 22.f, 20.f
        };

        topology topology;
        topology.add(input_layout("input1", in1_layout),
                     input_layout("input2", in2_layout),
                     gemm("gemm", { input_info("input1"), input_info("input2") }, data_types::f16, false, true, 1.0f, 0.0f, 4, 2)
        );

        ExecutionConfig cfg{ ov::intel_gpu::queue_type(QueueTypes::in_order),
                             ov::intel_gpu::optimize_data(true),
                             ov::intel_gpu::allow_new_shape_infer(true) };

        cldnn::network::ptr network;
        if (is_caching_test) {
            membuf mem_buf;
            {
                std::ostream out_mem(&mem_buf);
                BinaryOutputBuffer ob = BinaryOutputBuffer(out_mem);
                ob.set_stream(get_test_stream_ptr().get());
                program::build_program(engine, topology, cfg)->save(ob);
            }
            {
                std::istream in_mem(&mem_buf);
                BinaryInputBuffer ib = BinaryInputBuffer(in_mem, engine);
                auto imported_prog = std::make_shared<cldnn::program>(engine, cfg);
                imported_prog->load(ib);
                network = std::make_shared<cldnn::network>(imported_prog);
            }
        } else {
            network = std::make_shared<cldnn::network>(engine, topology, cfg);
        }
        network->set_input_data("input1", input1);
        network->set_input_data("input2", input2);

        auto inst = network->get_primitive("gemm");
        auto impl = inst->get_impl();
        if (!engine.get_device_info().supports_immad) {
            ASSERT_TRUE(impl != nullptr);
            ASSERT_TRUE(impl->is_dynamic());
        }

        auto outputs = network->execute();

        auto output = outputs.at("gemm").get_memory();
        cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output, get_test_stream());

        ASSERT_EQ(output_ptr.size(), (uint32_t)3);
        for (uint32_t i = 0; i < out_data.size(); ++i) {
            ASSERT_FLOAT_EQ(output_ptr[i], out_data[i]);
        }

        // Call wait_all() to wait for all queued kernels compilation finish
        network->get_program()->get_compilation_context().wait_all();

        auto& lo = network->get_program()->get_layout_optimizer();
        ASSERT_TRUE(lo.has_all_enabled_onednn_impls_optimization_attribute());

        // Check if OneDNN's impl is used for the next execute() call
        network->execute();
        inst = network->get_primitive("gemm");
        impl = inst->get_impl();
        ASSERT_TRUE(impl != nullptr);
        ASSERT_FALSE(impl->is_dynamic());
    }

    void test_check_transpose_format(const std::vector<uint16_t>& permute_order) {
        auto& engine = get_test_engine();
        tests::random_generator rg;
        rg.set_seed(GET_SUITE_NAME);

        if (!engine.get_device_info().supports_immad)
            return;

        auto input0 = engine.allocate_memory({ data_types::f16, format::bfyx, { 1, 128, 64, 12 } });
        auto input1 = engine.allocate_memory({ data_types::f16, format::bfyx, { 1, 128, 64, 12 } });

        topology topology;
        topology.add(input_layout("input0", input0->get_layout()));
        topology.add(permute("permute0", input_info("input0"), permute_order));
        topology.add(input_layout("input1", input1->get_layout()));
        topology.add(permute("permute1", input_info("input1"), permute_order));
        topology.add(gemm("gemm", { input_info("permute0"), input_info("permute1") }, data_types::f16, false, true));

        ov::intel_gpu::ImplementationDesc impl = { format::bfyx, "", impl_types::onednn };
        ExecutionConfig config{ ov::intel_gpu::queue_type(QueueTypes::in_order),
                                ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"gemm", impl} }),
                                ov::intel_gpu::optimize_data(true),
                                ov::intel_gpu::allow_new_shape_infer(false) };
        network network(engine, topology, config);

        auto input0_data = rg.generate_random_1d<ov::float16>(input0->get_layout().count(), -1, 1);
        auto input1_data = rg.generate_random_1d<ov::float16>(input1->get_layout().count(), -1, 1);

        set_values(input0, input0_data);
        set_values(input1, input1_data);

        network.set_input_data("input0", input0);
        network.set_input_data("input1", input1);

        ASSERT_NO_FATAL_FAILURE(network.execute());
    }

    void test_dynamic_padding(bool n_dim_only) {
        tests::random_generator rg;
        rg.set_seed(GET_SUITE_NAME);

        auto& engine = get_test_engine();

        if (!engine.get_device_info().supports_immad)
            return;

        const unsigned long BATCH_SIZE = 31;
        const unsigned long M_SIZE = 11;
        const unsigned long K_SIZE = 37;
        const unsigned long N_SIZE = 49;

        auto fill_mem = [&](cldnn::memory_ptr mem, std::vector<ov::float16>& data) {
            cldnn::mem_lock<ov::float16> mem_ptr(mem, get_test_stream());
            auto&& l = mem->get_layout();
            auto data_idx = 0;
            for (ov::Dimension::value_type b = 0; b < l.batch(); ++b) {
                for (ov::Dimension::value_type f = 0; f < l.feature(); ++f) {
                    for (ov::Dimension::value_type y = 0; y < l.spatial(1); ++y) {
                        for (ov::Dimension::value_type x = 0; x < l.spatial(0); ++x) {
                            auto tensor_coord = cldnn::tensor{{b, f, x, y}, 0};
                            auto buffer_idx = l.get_linear_offset(tensor_coord);
                            mem_ptr[buffer_idx] = data[data_idx++];
                        }
                    }
                }
            }
        };

        const auto align_size_m = 13;
        const auto align_size_k = 16;
        const auto align_size_n = 15;
        const auto align_size_b1 = 3;
        const auto align_size_b2 = 19;

        const auto aligned_batch1_size = align_to(1ul, align_size_b1);
        auto padding_size_batch1 = static_cast<int>(aligned_batch1_size - 1);

        const auto aligned_batch2_size = align_to(BATCH_SIZE, align_size_b2);
        auto padding_size_batch2 = static_cast<int>(aligned_batch2_size - BATCH_SIZE);

        const auto aligned_m_size = align_to(M_SIZE, align_size_m);
        auto padding_size_m = static_cast<int>(aligned_m_size - M_SIZE);
        const auto aligned_k_size = align_to(K_SIZE, align_size_k);
        auto padding_size_k = static_cast<int>(aligned_k_size - K_SIZE);
        const auto aligned_n_size = align_to(N_SIZE, align_size_n);
        auto padding_size_n = static_cast<int>(aligned_n_size - N_SIZE);

        ov::Shape in1_shape = { 1, BATCH_SIZE, M_SIZE, K_SIZE };
        ov::Shape in2_shape = { 1, BATCH_SIZE, K_SIZE, N_SIZE };
        ov::Shape in1_shape_aligned = { aligned_batch1_size, aligned_batch2_size, aligned_m_size, aligned_k_size };
        ov::Shape in2_shape_aligned = { aligned_batch1_size, aligned_batch2_size, aligned_k_size, aligned_n_size };

        // Use dynamic padding for all BFYX dimensions
        padding::DynamicDimsMask dyn_pad_dims_input1;
        padding::DynamicDimsMask dyn_pad_dims_input2;

        if (n_dim_only) {
            dyn_pad_dims_input1 = padding::EMPTY_MASK;                  //tensor({0, 0, 0, 0}, 0).sizes();
            dyn_pad_dims_input2 = padding::DynamicDimsMask("1000");      //tensor({0, 0, 1, 0}, 0).sizes();
        } else {
            dyn_pad_dims_input1 = padding::DynamicDimsMask("1111");      //tensor({1, 1, 1, 1}, 0).sizes();
            dyn_pad_dims_input2 = padding::DynamicDimsMask("1111");      //tensor({1, 1, 1, 1}, 0).sizes();
        }

        auto in1_layout = layout{ {-1, -1, -1, -1}, data_types::f16, format::bfyx, padding({0, 0, 0, 0}, {0, 0, 0, 0}, dyn_pad_dims_input1)};
        auto in2_layout = layout{ {-1, -1, -1, -1}, data_types::f16, format::bfyx, padding({0, 0, 0, 0}, {0, 0, 0, 0}, dyn_pad_dims_input2)};

        auto aligned_input1_mem = engine.allocate_memory({ov::PartialShape(in1_shape_aligned), data_types::f16, format::bfyx});
        auto aligned_input2_mem = engine.allocate_memory({ov::PartialShape(in2_shape_aligned), data_types::f16, format::bfyx});

        auto input1_mem = engine.reinterpret_buffer(*aligned_input1_mem, layout{ov::PartialShape(in1_shape),
                                                                                data_types::f16,
                                                                                format::bfyx,
                                                                                n_dim_only ? padding({0, 0, 0, 0}, {0, 0, 0, 0}, dyn_pad_dims_input1) :
                                                                                             padding({0, 0, 0, 0}, {padding_size_batch1, padding_size_batch2, padding_size_m, padding_size_k}, dyn_pad_dims_input1)});

        auto input2_mem = engine.reinterpret_buffer(*aligned_input2_mem, layout{ov::PartialShape(in2_shape),
                                                                                data_types::f16,
                                                                                format::bfyx,
                                                                                n_dim_only ? padding({0, 0, 0, 0}, {0, 0, 0, padding_size_n}, dyn_pad_dims_input2) :
                                                                                             padding({0, 0, 0, 0}, {padding_size_batch1, padding_size_batch2, padding_size_k, padding_size_n}, dyn_pad_dims_input2)});

        auto input_1_data = rg.generate_random_1d<ov::float16>(ov::shape_size(in1_shape), -2, 2);
        auto input_2_data = rg.generate_random_1d<ov::float16>(ov::shape_size(in2_shape), -2, 2);

        fill_mem(input1_mem, input_1_data);
        fill_mem(input2_mem, input_2_data);

        auto get_ref_results = [&]() {
            ov::Shape in1_shape = { 1, BATCH_SIZE, M_SIZE, K_SIZE };
            ov::Shape in2_shape = { 1, BATCH_SIZE, K_SIZE, N_SIZE };
            auto in1_layout = layout{ {-1, -1, -1, -1}, data_types::f16, format::bfyx};
            auto in2_layout = layout{ {-1, -1, -1, -1}, data_types::f16, format::bfyx};

            auto input1_mem = engine.allocate_memory(layout{ov::PartialShape(in1_shape), data_types::f16, format::bfyx});
            auto input2_mem = engine.allocate_memory(layout{ov::PartialShape(in2_shape), data_types::f16, format::bfyx});

            fill_mem(input1_mem, input_1_data);
            fill_mem(input2_mem, input_2_data);

            topology topology;
            topology.add(input_layout("input1", in1_layout),
                         input_layout("input2", in2_layout),
                         gemm("gemm_ref", { input_info("input1"), input_info("input2") }, data_types::f16, false, false, 1.0f, 0.0f, 4, 4),
                         permute("permute", input_info("gemm_ref"), {0, 2, 1, 3}),
                         reorder("reorder", input_info("permute"), format::bfyx, data_types::f32)
            );

            ov::intel_gpu::ImplementationDesc gemm_impl = { format::bfyx, std::string(""), impl_types::onednn };
            ExecutionConfig cfg{ ov::intel_gpu::queue_type(QueueTypes::in_order),
                                 ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"gemm_ref", gemm_impl} }),
                                 ov::intel_gpu::optimize_data(true),
                                 ov::intel_gpu::allow_new_shape_infer(true) };

            network network(engine, topology, cfg);
            network.set_input_data("input1", input1_mem);
            network.set_input_data("input2", input2_mem);

            auto outputs = network.execute();
            OPENVINO_ASSERT(outputs.size() == 1);
            OPENVINO_ASSERT(outputs.begin()->first == "reorder");

            auto inst = network.get_primitive("reorder");

            auto output_mem = outputs.at("reorder").get_memory();
            auto output_layout = outputs.at("reorder").get_layout();

            return engine.reinterpret_buffer(*output_mem, output_layout);
        };

        topology topology;
        topology.add(input_layout("input1", in1_layout),
                     input_layout("input2", in2_layout),
                     gemm("gemm", { input_info("input1"), input_info("input2") }, data_types::f16, false, false, 1.0f, 0.0f, 4, 4),
                     permute("permute", input_info("gemm"), {0, 2, 1, 3}),
                     reorder("reorder", input_info("permute"), format::bfyx, data_types::f32)
        );

        ov::intel_gpu::ImplementationDesc gemm_impl = { format::bfyx, std::string(""), impl_types::onednn };
        ExecutionConfig cfg{ ov::intel_gpu::queue_type(QueueTypes::in_order),
                             ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"gemm", gemm_impl} }),
                             ov::intel_gpu::optimize_data(true),
                             ov::intel_gpu::allow_new_shape_infer(true) };
        network network(engine, topology, cfg);
        network.set_input_data("input1", input1_mem);
        network.set_input_data("input2", input2_mem);

        auto outputs = network.execute();
        auto gemm_implementation = network.get_primitive("gemm")->get_impl();
        ASSERT_NE(gemm_implementation, nullptr);
        EXPECT_FALSE(gemm_implementation->is_dynamic());

        auto output_mem = outputs.at("reorder").get_memory();
        auto output_layout = outputs.at("reorder").get_layout();

        auto res = engine.reinterpret_buffer(*output_mem, output_layout);

        auto ref_res = get_ref_results();

        mem_lock<ov::float16, mem_lock_type::read> res_lock(res, get_test_stream());
        mem_lock<ov::float16, mem_lock_type::read> res_ref_lock(ref_res, get_test_stream());
        for (size_t i = 0; i < res->count(); i++) {
            ASSERT_EQ(res_lock[i], res_ref_lock[i]) << i;
        }
    }

    void test_dynamic_padding_transpose() {
        tests::random_generator rg;
        rg.set_seed(GET_SUITE_NAME);

        auto& engine = get_test_engine();

        if (!engine.get_device_info().supports_immad)
            return;

        const unsigned long BATCH_SIZE = 31;
        const unsigned long M_SIZE = 11;
        const unsigned long K_SIZE = 37;
        const unsigned long N_SIZE = 49;

        auto fill_mem = [&](cldnn::memory_ptr mem, std::vector<ov::float16>& data) {
            cldnn::mem_lock<ov::float16> mem_ptr(mem, get_test_stream());
            auto&& l = mem->get_layout();
            auto data_idx = 0;
            for (ov::Dimension::value_type b = 0; b < l.batch(); ++b) {
                for (ov::Dimension::value_type f = 0; f < l.feature(); ++f) {
                    for (ov::Dimension::value_type y = 0; y < l.spatial(1); ++y) {
                        for (ov::Dimension::value_type x = 0; x < l.spatial(0); ++x) {
                            auto tensor_coord = cldnn::tensor{{b, f, x, y}, 0};
                            auto buffer_idx = l.get_linear_offset(tensor_coord);
                            mem_ptr[buffer_idx] = data[data_idx++];
                        }
                    }
                }
            }
        };

        const auto align_size_n = 15;

        const auto aligned_n_size = align_to(N_SIZE, align_size_n);
        auto padding_size_n = static_cast<int>(aligned_n_size - N_SIZE);

        ov::Shape in1_shape = { 1, BATCH_SIZE, M_SIZE, K_SIZE };
        ov::Shape in2_shape = { 1, BATCH_SIZE, N_SIZE, K_SIZE };
        ov::Shape in1_shape_aligned = in1_shape;
        ov::Shape in2_shape_aligned = { 1, BATCH_SIZE, aligned_n_size, K_SIZE };

        padding::DynamicDimsMask dyn_pad_dims_input2("0100");  // {0, 0, 1, 0};

        auto in1_layout = layout{ {-1, -1, -1, -1}, data_types::f16, format::bfyx};
        auto in2_layout = layout{ {-1, -1, -1, -1}, data_types::f16, format::bfyx, padding({0, 0, 0, 0}, {0, 0, 0, 0}, dyn_pad_dims_input2)};

        auto aligned_input2_mem = engine.allocate_memory({ov::PartialShape(in2_shape_aligned), data_types::f16, format::bfyx});

        auto input1_mem = engine.allocate_memory({ov::PartialShape(in1_shape_aligned), data_types::f16, format::bfyx});

        auto input2_mem = engine.reinterpret_buffer(*aligned_input2_mem, layout{ov::PartialShape(in2_shape),
                                                                                data_types::f16,
                                                                                format::bfyx,
                                                                                padding({0, 0, 0, 0}, {0, 0, padding_size_n, 0}, dyn_pad_dims_input2)});

        auto input_1_data = rg.generate_random_1d<ov::float16>(ov::shape_size(in1_shape), -2, 2);
        auto input_2_data = rg.generate_random_1d<ov::float16>(ov::shape_size(in2_shape), -2, 2);

        fill_mem(input1_mem, input_1_data);
        fill_mem(input2_mem, input_2_data);

        auto get_ref_results = [&]() {
            ov::Shape in1_shape = { 1, BATCH_SIZE, M_SIZE, K_SIZE };
            ov::Shape in2_shape = { 1, BATCH_SIZE, N_SIZE, K_SIZE };
            auto in1_layout = layout{ {-1, -1, -1, -1}, data_types::f16, format::bfyx};
            auto in2_layout = layout{ {-1, -1, -1, -1}, data_types::f16, format::bfyx};

            auto input1_mem = engine.allocate_memory(layout{ov::PartialShape(in1_shape), data_types::f16, format::bfyx});
            auto input2_mem = engine.allocate_memory(layout{ov::PartialShape(in2_shape), data_types::f16, format::bfyx});

            fill_mem(input1_mem, input_1_data);
            fill_mem(input2_mem, input_2_data);

            topology topology;
            topology.add(input_layout("input1", in1_layout),
                         input_layout("input2", in2_layout),
                         gemm("gemm_ref", { input_info("input1"), input_info("input2") }, data_types::f16, false, true, 1.0f, 0.0f, 4, 4),
                         permute("permute", input_info("gemm_ref"), {0, 2, 1, 3}),
                         reorder("reorder", input_info("permute"), format::bfyx, data_types::f32)
            );

            ov::intel_gpu::ImplementationDesc gemm_impl = { format::bfyx, std::string(""), impl_types::onednn };
            ExecutionConfig cfg{ ov::intel_gpu::queue_type(QueueTypes::in_order),
                                 ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"gemm_ref", gemm_impl} }),
                                 ov::intel_gpu::optimize_data(true),
                                 ov::intel_gpu::allow_new_shape_infer(true) };

            network network(engine, topology, cfg);
            network.set_input_data("input1", input1_mem);
            network.set_input_data("input2", input2_mem);

            auto outputs = network.execute();
            OPENVINO_ASSERT(outputs.size() == 1);
            OPENVINO_ASSERT(outputs.begin()->first == "reorder");

            auto inst = network.get_primitive("reorder");

            auto output_mem = outputs.at("reorder").get_memory();
            auto output_layout = outputs.at("reorder").get_layout();

            return engine.reinterpret_buffer(*output_mem, output_layout);
        };

        topology topology;
        topology.add(input_layout("input1", in1_layout),
                     input_layout("input2", in2_layout),
                     gemm("gemm", { input_info("input1"), input_info("input2") }, data_types::f16, false, true, 1.0f, 0.0f, 4, 4),
                     permute("permute", input_info("gemm"), {0, 2, 1, 3}),
                     reorder("reorder", input_info("permute"), format::bfyx, data_types::f32)
        );

        ov::intel_gpu::ImplementationDesc gemm_impl = { format::bfyx, std::string(""), impl_types::onednn };
        ExecutionConfig cfg{ ov::intel_gpu::queue_type(QueueTypes::in_order),
                             ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"gemm", gemm_impl} }),
                             ov::intel_gpu::optimize_data(true),
                             ov::intel_gpu::allow_new_shape_infer(true) };
        network network(engine, topology, cfg);
        network.set_input_data("input1", input1_mem);
        network.set_input_data("input2", input2_mem);

        auto outputs = network.execute();
        auto gemm_implementation = network.get_primitive("gemm")->get_impl();
        ASSERT_NE(gemm_implementation, nullptr);
        EXPECT_FALSE(gemm_implementation->is_dynamic());

        auto output_mem = outputs.at("reorder").get_memory();
        auto output_layout = outputs.at("reorder").get_layout();

        auto res = engine.reinterpret_buffer(*output_mem, output_layout);

        auto ref_res = get_ref_results();

        mem_lock<ov::float16, mem_lock_type::read> res_lock(res, get_test_stream());
        mem_lock<ov::float16, mem_lock_type::read> res_ref_lock(ref_res, get_test_stream());
        for (size_t i = 0; i < res->count(); i++) {
            ASSERT_EQ(res_lock[i], res_ref_lock[i]) << i;
        }

        // WA: Call wait_all() to wait for all queued kernels compilation finish
        network.get_program()->get_compilation_context().wait_all();
        auto outputs_onednn = network.execute();

        auto output_mem_onednn = outputs_onednn.at("reorder").get_memory();
        auto output_layout_onednn = outputs_onednn.at("reorder").get_layout();

        auto res_onednn = engine.reinterpret_buffer(*output_mem_onednn, output_layout_onednn);

        mem_lock<ov::float16, mem_lock_type::read> res_lock_onednn(res_onednn, get_test_stream());
        for (size_t i = 0; i < res->count(); i++) {
            ASSERT_EQ(res_lock_onednn[i], res_ref_lock[i]) << i;
        }

    }
};

TEST_F(gemm_onednn, impl_replacement_with_cldnn) {
    this->test_impl_replacement_with_cldnn(false);
}
TEST_F(gemm_onednn, impl_replacement_with_cldnn_cached) {
    this->test_impl_replacement_with_cldnn(true);
}

// Check gemm_onednn transpose_format() can accept transpose white list format (byfx/bxfy)
TEST_F(gemm_onednn, check_transpose_format_byfx) {
    this->test_check_transpose_format({0, 2, 1, 3});
}

TEST_F(gemm_onednn, check_transpose_format_bxfy) {
    this->test_check_transpose_format({0, 3, 1, 2});
}

TEST_F(gemm_onednn, dynamic_padding_all_dim) {
    this->test_dynamic_padding(false);
}

TEST_F(gemm_onednn, dynamic_padding_n_dim_only) {
    this->test_dynamic_padding(true);
}

TEST_F(gemm_onednn, dynamic_padding_input_transpose) {
    this->test_dynamic_padding_transpose();
}

TEST_F(gemm_onednn, dynamic_lower_spatial_padding_uses_ocl) {
    auto& engine = get_test_engine();

    if (!engine.get_device_info().supports_immad)
        GTEST_SKIP() << "oneDNN GEMM is not supported on this device";

    const ov::Shape input0_shape = {1, 1, 3, 4};
    const ov::Shape input1_shape = {1, 1, 4, 3};
    const padding input0_padding{{0, 0, 1, 0}, {0, 0, 0, 0}};
    const std::vector<ov::float16> input0_values{1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f, 10.f, 11.f, 12.f};
    const std::vector<ov::float16> input1_values{1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f};
    const std::vector<float> expected{1.f, 2.f, 3.f, 5.f, 6.f, 7.f, 9.f, 10.f, 11.f};

    topology topology;
    topology.add(input_layout("input0",
                              layout{{-1, -1, -1, -1}, data_types::f16, format::bfyx, input0_padding}),
                 input_layout("input1", layout{{-1, -1, -1, -1}, data_types::f16, format::bfyx}),
                 gemm("gemm", {input_info("input0"), input_info("input1")}, data_types::f16));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network network(engine, topology, config);
    auto input0 = engine.allocate_memory(
        layout{ov::PartialShape(input0_shape), data_types::f16, format::bfyx, input0_padding});
    auto input1 = engine.allocate_memory(layout{ov::PartialShape(input1_shape), data_types::f16, format::bfyx});
    {
        cldnn::mem_lock<ov::float16, mem_lock_type::write> input0_ptr(input0, get_test_stream());
        std::fill(input0_ptr.begin(), input0_ptr.end(), ov::float16{0.f});
        size_t value_index = 0;
        const auto& input0_layout = input0->get_layout();
        for (tensor::value_type y = 0; y < 3; ++y) {
            for (tensor::value_type x = 0; x < 4; ++x) {
                const auto offset = input0_layout.get_linear_offset(tensor{{0, 0, x, y}, 0});
                input0_ptr[offset] = input0_values[value_index++];
            }
        }
    }
    set_values(input1, input1_values);
    network.set_input_data("input0", input0);
    network.set_input_data("input1", input1);

    const auto execute_and_check = [&]() {
        auto outputs = network.execute();
        const auto output = outputs.at("gemm").get_memory();
        cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output, get_test_stream());
        ASSERT_EQ(output_ptr.size(), expected.size());
        for (size_t i = 0; i < expected.size(); ++i) {
            ASSERT_FLOAT_EQ(static_cast<float>(output_ptr[i]), expected[i]) << "Output index " << i;
        }
    };

    execute_and_check();
    network.get_program()->get_compilation_context().wait_all();
    execute_and_check();

    const auto impl = network.get_primitive("gemm")->get_impl();
    ASSERT_NE(impl, nullptr);
    ASSERT_EQ(impl->m_manager->get_impl_type(), impl_types::ocl);
}

TEST_F(gemm_onednn, dynamic_runtime_padding_falls_back_to_ocl) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad)
        GTEST_SKIP() << "oneDNN GEMM is not supported on this device";

    const ov::Shape input0_shape{1, 1, 3, 4};
    const ov::Shape input1_shape{1, 1, 4, 3};
    const ov::Shape bias_shape{1, 1, 3, 3};
    const padding lower_spatial_padding{{0, 0, 1, 0}, {0, 0, 0, 0}};
    const std::vector<ov::float16> input0_values{1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f, 10.f, 11.f, 12.f};
    const std::vector<ov::float16> input1_values{1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f};
    const std::vector<ov::float16> bias_values{1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f};
    for (const int padded_input : {0, 2}) {
        SCOPED_TRACE(padded_input == 0 ? "matrix input" : "bias");

        topology topology;
        topology.add(input_layout("input0",
                                  layout{{1, 1, ov::Dimension(1, 3), 4}, data_types::f16, format::bfyx}),
                     input_layout("input1", layout{ov::PartialShape(input1_shape), data_types::f16, format::bfyx}),
                     input_layout("bias", layout{{1, 1, ov::Dimension(1, 3), 3}, data_types::f16, format::bfyx}),
                     gemm("gemm",
                          {input_info("input0"), input_info("input1"), input_info("bias")},
                          data_types::f16,
                          false,
                          false,
                          1.f,
                          1.f,
                          4,
                          4));
        auto config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        config.set_property(ov::intel_gpu::use_onednn(true));
        auto network = get_network(engine, topology, config, get_test_stream_ptr(), false);

        const ov::Shape input0_initial_shape{1, 1, 2, 4};
        const ov::Shape bias_initial_shape{1, 1, 2, 3};
        auto input0_initial = engine.allocate_memory(
            layout{ov::PartialShape(input0_initial_shape), data_types::f16, format::bfyx});
        auto input0_target = engine.allocate_memory(
            layout{ov::PartialShape(input0_shape), data_types::f16, format::bfyx});
        auto input1 = engine.allocate_memory(layout{ov::PartialShape(input1_shape), data_types::f16, format::bfyx});
        auto bias_initial = engine.allocate_memory(
            layout{ov::PartialShape(bias_initial_shape), data_types::f16, format::bfyx});
        auto bias_target = engine.allocate_memory(
            layout{ov::PartialShape(bias_shape), data_types::f16, format::bfyx});
        set_values(input0_initial, std::vector<ov::float16>(input0_values.begin(), input0_values.begin() + 8));
        set_values(input0_target, input0_values);
        set_values(input1, input1_values);
        set_values(bias_initial, std::vector<ov::float16>(bias_values.begin(), bias_values.begin() + 6));
        set_values(bias_target, bias_values);
        network->set_input_data("input0", input0_initial);
        network->set_input_data("input1", input1);
        network->set_input_data("bias", bias_initial);

        const auto execute_and_read = [&]() {
            const auto outputs = network->execute();
            const auto output = outputs.at("gemm").get_memory();
            mem_lock<ov::float16, mem_lock_type::read> output_ptr(output, get_test_stream());
            std::vector<float> values(output_ptr.size());
            for (size_t i = 0; i < values.size(); ++i)
                values[i] = static_cast<float>(output_ptr[i]);
            return values;
        };

        execute_and_read();
        const auto& node = network->get_program()->get_node("gemm");
        const auto onednn_manager = node.type()->get_best_impl(impl_types::onednn, shape_types::static_shape);
        ASSERT_NE(onednn_manager, nullptr);
        auto padded_params = *network->get_primitive("gemm")->get_impl_params();
        padded_params.input_layouts[padded_input == 0 ? 0 : 2] =
            layout{ov::PartialShape(padded_input == 0 ? input0_shape : bias_shape),
                   data_types::f16,
                   format::bfyx,
                   lower_spatial_padding};
        EXPECT_FALSE(onednn_manager->support_shapes(padded_params));

        network->set_input_data("input0", input0_target);
        network->set_input_data("bias", bias_target);
        const auto expected = execute_and_read();

        network->set_input_data("input0", input0_initial);
        network->set_input_data("bias", bias_initial);
        execute_and_read();

        auto padded_memory = engine.allocate_memory(
            layout{ov::PartialShape(padded_input == 0 ? input0_shape : bias_shape),
                   data_types::f16,
                   format::bfyx,
                   lower_spatial_padding});
        const auto& padded_values = padded_input == 0 ? input0_values : bias_values;
        {
            mem_lock<ov::float16> padded_ptr(padded_memory, get_test_stream());
            std::fill(padded_ptr.begin(), padded_ptr.end(), ov::float16{0.f});
            const auto& padded_layout = padded_memory->get_layout();
            const size_t height = padded_input == 0 ? input0_shape[2] : bias_shape[2];
            const size_t width = padded_input == 0 ? input0_shape[3] : bias_shape[3];
            for (size_t y = 0; y < height; ++y) {
                for (size_t x = 0; x < width; ++x) {
                    const auto offset = padded_layout.get_linear_offset(
                        tensor{{0, 0, static_cast<tensor::value_type>(x), static_cast<tensor::value_type>(y)}, 0});
                    padded_ptr[offset] = padded_values[y * width + x];
                }
            }
        }
        network->set_input_data("input0", padded_input == 0 ? padded_memory : input0_target);
        network->set_input_data("bias", padded_input == 2 ? padded_memory : bias_target);

        const auto actual = execute_and_read();
        ASSERT_TRUE(network->get_primitive("gemm")->get_impl_params()->get_input_layout(padded_input == 0 ? 0 : 2).data_padding);
        ASSERT_EQ(actual.size(), expected.size());
        for (size_t i = 0; i < expected.size(); ++i)
            EXPECT_FLOAT_EQ(actual[i], expected[i]) << "at " << i;
        ASSERT_EQ(network->get_primitive("gemm")->get_impl()->m_manager->get_impl_type(), impl_types::ocl);
    }
}

TEST_F(gemm_onednn, static_upper_spatial_padding_uses_onednn) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "oneDNN GEMM is not supported on this device";
    }

    const ov::PartialShape matrix_shape{1, 1, 2, 2};
    const padding upper_x_padding{{0, 0, 0, 0}, {0, 0, 0, 1}};
    auto input = engine.allocate_memory(layout{matrix_shape, data_types::bf16, format::bfyx});
    auto weights = engine.allocate_memory(layout{matrix_shape, data_types::bf16, format::bfyx, upper_x_padding});
    set_values(input, std::vector<ov::bfloat16>{1.f, 2.f, 3.f, 4.f});
    {
        cldnn::mem_lock<ov::bfloat16, mem_lock_type::write> weights_ptr(weights, get_test_stream());
        std::fill(weights_ptr.begin(), weights_ptr.end(), ov::bfloat16{0.f});
        const auto& weights_layout = weights->get_layout();
        const std::vector<ov::bfloat16> logical_weights{1.f, 0.f, 0.f, 1.f};
        size_t value_index = 0;
        for (tensor::value_type y = 0; y < 2; ++y) {
            for (tensor::value_type x = 0; x < 2; ++x) {
                const auto offset = weights_layout.get_linear_offset(tensor{{0, 0, x, y}, 0});
                weights_ptr[offset] = logical_weights[value_index++];
            }
        }
    }

    topology topology(input_layout("input", layout{matrix_shape, data_types::bf16, format::bfyx}),
                      data("weights", weights),
                      gemm("gemm",
                           {input_info("input"), input_info("weights")},
                           data_types::bf16,
                           false,
                           false,
                           1.0f,
                           0.0f,
                           4,
                           4));
    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::use_onednn(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);
    network.set_input_data("input", input);

    auto outputs = network.execute();
    const auto impl = network.get_primitive("gemm")->get_impl();
    ASSERT_NE(impl, nullptr);
    ASSERT_EQ(impl->m_manager->get_impl_type(), impl_types::onednn);

    const auto output = outputs.at("gemm").get_memory();
    cldnn::mem_lock<ov::bfloat16, mem_lock_type::read> output_ptr(output, get_test_stream());
    const std::vector<float> expected{1.f, 2.f, 3.f, 4.f};
    ASSERT_EQ(output_ptr.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        ASSERT_FLOAT_EQ(static_cast<float>(output_ptr[i]), expected[i]) << "Output index " << i;
    }
}

TEST_F(gemm_onednn, static_upper_spatial_padding_with_byxf_is_rejected_by_onednn) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "oneDNN GEMM is not supported on this device";
    }

    const ov::PartialShape matrix_shape{1, 1, 2, 2};
    const padding upper_x_padding{{0, 0, 0, 0}, {0, 0, 0, 1}};
    topology topology(input_layout("input", layout{matrix_shape, data_types::f16, format::byxf}),
                      input_layout("weights", layout{matrix_shape, data_types::f16, format::byxf, upper_x_padding}),
                      gemm("gemm", {input_info("input"), input_info("weights")}, data_types::f16, false, false, 1.f, 0.f, 4, 4));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::use_onednn(true));
    auto prog = program::build_program(engine, topology, config, false, true);
    const auto& node = prog->get_node("gemm");

    const onednn::GemmImplementationManager manager(shape_types::static_shape);
    EXPECT_FALSE(manager.validate_impl(node));
    EXPECT_FALSE(node.can_use(impl_types::onednn));
}

TEST_F(gemm_onednn, static_upper_spatial_padding_with_rank_mismatch_uses_ocl) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "oneDNN GEMM is not supported on this device";
    }

    const ov::PartialShape input_shape{1, 1, 1, 2, 2};
    const ov::PartialShape weights_shape{1, 1, 2, 2};
    const padding upper_x_padding{{0, 0, 0, 0}, {0, 0, 0, 1}};
    const layout input_data_layout{input_shape, data_types::f16, format::bfzyx};
    const layout weights_layout{weights_shape, data_types::f16, format::bfyx, upper_x_padding};
    auto input = engine.allocate_memory(input_data_layout);
    auto weights = engine.allocate_memory(weights_layout);
    set_values(input, std::vector<ov::float16>{1.f, 2.f, 3.f, 4.f});
    {
        cldnn::mem_lock<ov::float16, cldnn::mem_lock_type::write> weights_ptr(weights, get_test_stream());
        std::fill(weights_ptr.begin(), weights_ptr.end(), ov::float16{0.f});
        for (tensor::value_type y = 0; y < 2; ++y) {
            for (tensor::value_type x = 0; x < 2; ++x) {
                const auto offset = weights_layout.get_linear_offset(tensor{{0, 0, x, y}, 0});
                weights_ptr[offset] = 1.f;
            }
        }
    }

    topology topology(input_layout("input", input_data_layout),
                      data("weights", weights),
                      gemm("gemm",
                           {input_info("input"), input_info("weights")},
                           data_types::f16,
                           false,
                           false,
                           1.f,
                           0.f,
                           5,
                           4));
    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::use_onednn(true));
    auto network = get_network(engine, topology, config, get_test_stream_ptr(), false);
    network->set_input_data("input", input);

    const auto outputs = network->execute();
    const auto impl = network->get_primitive("gemm")->get_impl();
    ASSERT_NE(impl, nullptr);
    EXPECT_EQ(impl->m_manager->get_impl_type(), impl_types::ocl);

    const auto output = outputs.at("gemm").get_memory();
    cldnn::mem_lock<ov::float16, cldnn::mem_lock_type::read> output_ptr(output, get_test_stream());
    const std::vector<float> expected{3.f, 3.f, 7.f, 7.f};
    ASSERT_EQ(output_ptr.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_FLOAT_EQ(static_cast<float>(output_ptr[i]), expected[i]) << "Output index " << i;
    }
}
TEST_F(gemm_onednn, static_lower_feature_and_upper_spatial_padding_uses_ocl) {
    auto& engine = get_test_engine();
    const auto& info = engine.get_device_info();
    if (!info.supports_immad || info.arch == gpu_arch::unknown) {
        GTEST_SKIP() << "oneDNN GEMM is not supported on this device";
    }

    const ov::PartialShape matrix_shape{1, 1, 2, 2};
    const padding mixed_padding{{0, 1, 0, 0}, {0, 0, 0, 1}};
    topology topology(
        input_layout("input", layout{matrix_shape, data_types::f16, format::bfyx}),
        input_layout("weights", layout{matrix_shape, data_types::f16, format::bfyx, mixed_padding}),
        gemm("gemm", {input_info("input"), input_info("weights")}, data_types::f16, false, false, 1.f, 0.f, 4, 4));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::use_onednn(true));
    auto prog = program::build_program(engine, topology, config, false, true);
    const auto& node = prog->get_node("gemm");

    const onednn::GemmImplementationManager manager(shape_types::static_shape);
    EXPECT_FALSE(manager.validate_impl(node));
    EXPECT_TRUE(node.can_use(impl_types::ocl));
}

template <typename gemm_params, typename input0_type, typename input1_type, typename input2_type, typename output_type, typename accumulator_type>
class GemmBaseOneDNNTest : public ::GemmBaseTest<gemm_params, input0_type, input1_type, input2_type, output_type, accumulator_type> {
public:
    virtual ov::intel_gpu::ImplementationDesc getImplementationDesc(gemm_params& p) {
        return { format::bfyx, "", impl_types::onednn };
    }

    void execute(gemm_params& p, bool is_caching_test = false) {
        auto& engine = get_test_engine();
        if (!engine.get_device_info().supports_immad)
            return;
        GemmBaseTest<gemm_params, input0_type, input1_type, input2_type, output_type, accumulator_type>::execute(p, is_caching_test);
    }
};

class gemm_int8_simple_tests_onednn : public ::GemmBaseOneDNNTest<gemm_base_test_params, int8_t, int8_t, float, float, int32_t> {};
TEST_P(gemm_int8_simple_tests_onednn, basic) { auto p = GetParam(); execute(p); }

INSTANTIATE_TEST_SUITE_P(gemm_gpu, gemm_int8_simple_tests_onednn, ::testing::ValuesIn(std::vector <gemm_base_test_params> {
    gemm_base_test_params{ CASE_GEMM_INT8_ONEDNN_1, "" },
    gemm_base_test_params{ CASE_GEMM_INT8_ONEDNN_2, "" },
    gemm_base_test_params{ CASE_GEMM_INT8_ONEDNN_3, "" },
    gemm_base_test_params{ CASE_GEMM_INT8_ONEDNN_4, "" },
}));

class gemm_uint8_simple_tests_onednn : public ::GemmBaseOneDNNTest<gemm_base_test_params, uint8_t, int8_t, float, float, int32_t> {};
TEST_P(gemm_uint8_simple_tests_onednn, basic) { auto p = GetParam(); execute(p); }

INSTANTIATE_TEST_SUITE_P(gemm_gpu, gemm_uint8_simple_tests_onednn, ::testing::ValuesIn(std::vector <gemm_base_test_params> {
    gemm_base_test_params{ CASE_GEMM_UINT8_ONEDNN_1, "" },
    gemm_base_test_params{ CASE_GEMM_UINT8_ONEDNN_2, "" },
    gemm_base_test_params{ CASE_GEMM_UINT8_ONEDNN_3, "" },
    gemm_base_test_params{ CASE_GEMM_UINT8_ONEDNN_4, "" },
}));

class gemm_fp16_simple_tests_onednn : public ::GemmBaseOneDNNTest<gemm_base_test_params, ov::float16, ov::float16, ov::float16, ov::float16, ov::float16> {};
TEST_P(gemm_fp16_simple_tests_onednn, basic) { auto p = GetParam(); execute(p); }

INSTANTIATE_TEST_SUITE_P(gemm_gpu, gemm_fp16_simple_tests_onednn, ::testing::ValuesIn(std::vector <gemm_base_test_params> {
    gemm_base_test_params{ CASE_GEMM_FP16_ONEDNN_1, "" },
    gemm_base_test_params{ CASE_GEMM_FP16_ONEDNN_2, "" },
    gemm_base_test_params{ CASE_GEMM_FP16_ONEDNN_3, "" },
    gemm_base_test_params{ CASE_GEMM_FP16_ONEDNN_4, "" },
}));

class gemm_fp32_simple_tests_onednn : public ::GemmBaseOneDNNTest<gemm_base_test_params, float, float, float, float, float> {};
TEST_P(gemm_fp32_simple_tests_onednn, basic) { auto p = GetParam(); execute(p); }

INSTANTIATE_TEST_SUITE_P(gemm_gpu, gemm_fp32_simple_tests_onednn, ::testing::ValuesIn(std::vector <gemm_base_test_params> {
    gemm_base_test_params{ CASE_GEMM_FP32_ONEDNN_1, "" },
    gemm_base_test_params{ CASE_GEMM_FP32_ONEDNN_2, "" },
    gemm_base_test_params{ CASE_GEMM_FP32_ONEDNN_3, "" },
    gemm_base_test_params{ CASE_GEMM_FP32_ONEDNN_4, "" },
}));

class gemm_int8_transposition_tests_onednn : public ::GemmBaseOneDNNTest<gemm_base_test_params, int8_t, int8_t, float, float, int32_t> {};
TEST_P(gemm_int8_transposition_tests_onednn, basic) { auto p = GetParam(); execute(p); }

INSTANTIATE_TEST_SUITE_P(gemm_gpu, gemm_int8_transposition_tests_onednn, ::testing::ValuesIn(std::vector <gemm_base_test_params> {
    gemm_base_test_params{ CASE_GEMM_INT8_NN_TRANSPOSITION_ONEDNN, "" },
    gemm_base_test_params{ CASE_GEMM_INT8_NT_TRANSPOSITION_ONEDNN, "" },
    gemm_base_test_params{ CASE_GEMM_INT8_TN_TRANSPOSITION_ONEDNN, "" },
    gemm_base_test_params{ CASE_GEMM_INT8_TT_TRANSPOSITION_ONEDNN, "" },

    gemm_base_test_params{ CASE_GEMM_INT8_NN_TRANSPOSITION_LEFTOVERS_ONEDNN, "" },
    gemm_base_test_params{ CASE_GEMM_INT8_NT_TRANSPOSITION_LEFTOVERS_ONEDNN, "" },
    gemm_base_test_params{ CASE_GEMM_INT8_TN_TRANSPOSITION_LEFTOVERS_ONEDNN, "" },
    gemm_base_test_params{ CASE_GEMM_INT8_TT_TRANSPOSITION_LEFTOVERS_ONEDNN, "" },
}));

class gemm_uint8_transposition_tests_onednn : public ::GemmBaseOneDNNTest<gemm_base_test_params, uint8_t, int8_t, float, float, int32_t> {};
TEST_P(gemm_uint8_transposition_tests_onednn, basic) { auto p = GetParam(); execute(p); }

INSTANTIATE_TEST_SUITE_P(gemm_gpu, gemm_uint8_transposition_tests_onednn, ::testing::ValuesIn(std::vector <gemm_base_test_params> {
    gemm_base_test_params{ CASE_GEMM_UINT8_NN_TRANSPOSITION_ONEDNN, "" },
    gemm_base_test_params{ CASE_GEMM_UINT8_NT_TRANSPOSITION_ONEDNN, "" },
    gemm_base_test_params{ CASE_GEMM_UINT8_TN_TRANSPOSITION_ONEDNN, "" },
    gemm_base_test_params{ CASE_GEMM_UINT8_TT_TRANSPOSITION_ONEDNN, "" },

    gemm_base_test_params{ CASE_GEMM_UINT8_NN_TRANSPOSITION_LEFTOVERS_ONEDNN, "" },
    gemm_base_test_params{ CASE_GEMM_UINT8_NT_TRANSPOSITION_LEFTOVERS_ONEDNN, "" },
    gemm_base_test_params{ CASE_GEMM_UINT8_TN_TRANSPOSITION_LEFTOVERS_ONEDNN, "" },
    gemm_base_test_params{ CASE_GEMM_UINT8_TT_TRANSPOSITION_LEFTOVERS_ONEDNN, "" },
}));

class gemm_fp16_transposition_tests_onednn : public ::GemmBaseOneDNNTest<gemm_base_test_params, ov::float16, ov::float16, ov::float16, ov::float16, ov::float16> {};
TEST_P(gemm_fp16_transposition_tests_onednn, basic) { auto p = GetParam(); execute(p); }

INSTANTIATE_TEST_SUITE_P(gemm_gpu, gemm_fp16_transposition_tests_onednn, ::testing::ValuesIn(std::vector <gemm_base_test_params> {
    gemm_base_test_params{ CASE_GEMM_FP16_NN_TRANSPOSITION_ONEDNN, "" },
    gemm_base_test_params{ CASE_GEMM_FP16_NT_TRANSPOSITION_ONEDNN, "" },
    gemm_base_test_params{ CASE_GEMM_FP16_TN_TRANSPOSITION_ONEDNN, "" },
    gemm_base_test_params{ CASE_GEMM_FP16_TT_TRANSPOSITION_ONEDNN, "" },
}));

class gemm_fp32_transposition_tests_onednn : public ::GemmBaseOneDNNTest<gemm_base_test_params, float, float, float, float, float> {};
TEST_P(gemm_fp32_transposition_tests_onednn, basic) { auto p = GetParam(); execute(p); }

INSTANTIATE_TEST_SUITE_P(gemm_gpu, gemm_fp32_transposition_tests_onednn, ::testing::ValuesIn(std::vector <gemm_base_test_params> {
    gemm_base_test_params{ CASE_GEMM_FP32_NN_TRANSPOSITION_ONEDNN, "" },
    gemm_base_test_params{ CASE_GEMM_FP32_NT_TRANSPOSITION_ONEDNN, "" },
    gemm_base_test_params{ CASE_GEMM_FP32_TN_TRANSPOSITION_ONEDNN, "" },
    gemm_base_test_params{ CASE_GEMM_FP32_TT_TRANSPOSITION_ONEDNN, "" },
}));

class gemm_int8_broadcasting_tests_onednn : public ::GemmBaseOneDNNTest<gemm_base_test_params, int8_t, int8_t, float, float, int32_t> {};
TEST_P(gemm_int8_broadcasting_tests_onednn, basic) { auto p = GetParam(); execute(p); }

INSTANTIATE_TEST_SUITE_P(gemm_gpu, gemm_int8_broadcasting_tests_onednn, ::testing::ValuesIn(std::vector <gemm_base_test_params> {
    gemm_base_test_params{ CASE_GEMM_INT8_BROADCASTING_ONEDNN_1, "" },
    gemm_base_test_params{ CASE_GEMM_INT8_BROADCASTING_ONEDNN_2, "" },
    gemm_base_test_params{ CASE_GEMM_INT8_BROADCASTING_ONEDNN_3, "" },
    gemm_base_test_params{ CASE_GEMM_INT8_BROADCASTING_ONEDNN_4, "" },
}));

class gemm_fp16_broadcasting_tests_onednn : public ::GemmBaseOneDNNTest<gemm_base_test_params, ov::float16, ov::float16, ov::float16, ov::float16, ov::float16> {};
TEST_P(gemm_fp16_broadcasting_tests_onednn, basic) { auto p = GetParam(); execute(p); }

INSTANTIATE_TEST_SUITE_P(gemm_gpu, gemm_fp16_broadcasting_tests_onednn, ::testing::ValuesIn(std::vector <gemm_base_test_params> {
    gemm_base_test_params{ CASE_GEMM_FP16_BROADCASTING_ONEDNN_1, "" },
    gemm_base_test_params{ CASE_GEMM_FP16_BROADCASTING_ONEDNN_2, "" },
    gemm_base_test_params{ CASE_GEMM_FP16_BROADCASTING_ONEDNN_3, "" },
    gemm_base_test_params{ CASE_GEMM_FP16_BROADCASTING_ONEDNN_4, "" },
}));

class gemm_fp32_broadcasting_tests_onednn : public ::GemmBaseOneDNNTest<gemm_base_test_params, float, float, float, float, int32_t> {};
TEST_P(gemm_fp32_broadcasting_tests_onednn, basic) { auto p = GetParam(); execute(p); }

INSTANTIATE_TEST_SUITE_P(gemm_gpu, gemm_fp32_broadcasting_tests_onednn, ::testing::ValuesIn(std::vector <gemm_base_test_params> {
    gemm_base_test_params{ CASE_GEMM_FP32_BROADCASTING_ONEDNN_1, "" },
    gemm_base_test_params{ CASE_GEMM_FP32_BROADCASTING_ONEDNN_2, "" },
    gemm_base_test_params{ CASE_GEMM_FP32_BROADCASTING_ONEDNN_3, "" },
    gemm_base_test_params{ CASE_GEMM_FP32_BROADCASTING_ONEDNN_4, "" },
}));

class gemm_int8_combo_tests_onednn : public ::GemmBaseOneDNNTest<gemm_base_test_params, int8_t, int8_t, float, float, int32_t> {};
TEST_P(gemm_int8_combo_tests_onednn, basic) { auto p = GetParam(); execute(p); }

INSTANTIATE_TEST_SUITE_P(gemm_gpu, gemm_int8_combo_tests_onednn, ::testing::ValuesIn(std::vector <gemm_base_test_params> {
    gemm_base_test_params{ CASE_GEMM_INT8_COMBO_ONEDNN_1, "" },
    gemm_base_test_params{ CASE_GEMM_INT8_COMBO_ONEDNN_2, "" },
    gemm_base_test_params{ CASE_GEMM_INT8_COMBO_ONEDNN_3, "" },
    gemm_base_test_params{ CASE_GEMM_INT8_COMBO_ONEDNN_4, "" },
}));

class gemm_uint8_combo_tests_onednn : public ::GemmBaseOneDNNTest<gemm_base_test_params, uint8_t, int8_t, float, float, int32_t> {};
TEST_P(gemm_uint8_combo_tests_onednn, basic) { auto p = GetParam(); execute(p); }

INSTANTIATE_TEST_SUITE_P(gemm_gpu, gemm_uint8_combo_tests_onednn, ::testing::ValuesIn(std::vector <gemm_base_test_params> {
    gemm_base_test_params{ CASE_GEMM_UINT8_COMBO_ONEDNN_1, "" },
    gemm_base_test_params{ CASE_GEMM_UINT8_COMBO_ONEDNN_2, "" },
    gemm_base_test_params{ CASE_GEMM_UINT8_COMBO_ONEDNN_3, "" },
    gemm_base_test_params{ CASE_GEMM_UINT8_COMBO_ONEDNN_4, "" },
}));

class gemm_fp16_combo_tests_onednn : public ::GemmBaseOneDNNTest<gemm_base_test_params, ov::float16, ov::float16, ov::float16, ov::float16, ov::float16> {};
TEST_P(gemm_fp16_combo_tests_onednn, basic) { auto p = GetParam(); execute(p); }

INSTANTIATE_TEST_SUITE_P(gemm_gpu, gemm_fp16_combo_tests_onednn, ::testing::ValuesIn(std::vector <gemm_base_test_params> {
    gemm_base_test_params{ CASE_GEMM_FP16_COMBO_ONEDNN_1, "" },
    gemm_base_test_params{ CASE_GEMM_FP16_COMBO_ONEDNN_2, "" },
    gemm_base_test_params{ CASE_GEMM_FP16_COMBO_ONEDNN_3, "" },
    gemm_base_test_params{ CASE_GEMM_FP16_COMBO_ONEDNN_4, "" },
}));

class gemm_fp32_combo_tests_onednn : public ::GemmBaseOneDNNTest<gemm_base_test_params, float, float, float, float, float> {};
TEST_P(gemm_fp32_combo_tests_onednn, basic) { auto p = GetParam(); execute(p); }

INSTANTIATE_TEST_SUITE_P(gemm_gpu, gemm_fp32_combo_tests_onednn, ::testing::ValuesIn(std::vector <gemm_base_test_params> {
    gemm_base_test_params{ CASE_GEMM_FP32_COMBO_ONEDNN_1, "" },
    gemm_base_test_params{ CASE_GEMM_FP32_COMBO_ONEDNN_2, "" },
    gemm_base_test_params{ CASE_GEMM_FP32_COMBO_ONEDNN_3, "" },
    gemm_base_test_params{ CASE_GEMM_FP32_COMBO_ONEDNN_4, "" },
}));

#endif // ENABLE_ONEDNN_FOR_GPU

class gemm_int8_transposition_tests : public ::GemmBaseTest<gemm_base_test_params, int8_t, uint8_t, float, float, int32_t> {};
TEST_P(gemm_int8_transposition_tests, basic) { auto p = GetParam(); execute(p); }

INSTANTIATE_TEST_SUITE_P(gemm_gpu, gemm_int8_transposition_tests, ::testing::ValuesIn(std::vector <gemm_base_test_params> {
    gemm_base_test_params{ CASE_GEMM_INT8_NN_TRANSPOSITION, "gemm_mmad_int8" },
    gemm_base_test_params{ CASE_GEMM_INT8_NT_TRANSPOSITION, "gemm_mmad_int8" },
    gemm_base_test_params{ CASE_GEMM_INT8_TN_TRANSPOSITION, "gemm_mmad_int8" },
    gemm_base_test_params{ CASE_GEMM_INT8_TT_TRANSPOSITION, "gemm_mmad_int8" },
}));

class gemm_int8_broadcast_tests : public ::GemmBaseTest<gemm_base_test_params, int8_t, uint8_t, float, float, int32_t> {};
TEST_P(gemm_int8_broadcast_tests, basic) { auto p = GetParam(); execute(p); }

INSTANTIATE_TEST_SUITE_P(gemm_gpu, gemm_int8_broadcast_tests, ::testing::ValuesIn(std::vector <gemm_base_test_params> {
    gemm_base_test_params{ CASE_GEMM_INT8_BROADCAST_1, "gemm_mmad_int8" },
    gemm_base_test_params{ CASE_GEMM_INT8_BROADCAST_2, "gemm_mmad_int8" },
    gemm_base_test_params{ CASE_GEMM_INT8_BROADCAST_3, "gemm_mmad_int8" },
    gemm_base_test_params{ CASE_GEMM_INT8_BROADCAST_4, "gemm_mmad_int8" },
}));

class gemm_int8_leftovers_tests : public ::GemmBaseTest<gemm_base_test_params, int8_t, uint8_t, float, float, int32_t> {};
TEST_P(gemm_int8_leftovers_tests, basic) { auto p = GetParam(); execute(p); }

INSTANTIATE_TEST_SUITE_P(gemm_gpu, gemm_int8_leftovers_tests, ::testing::ValuesIn(std::vector <gemm_base_test_params> {
    gemm_base_test_params{ CASE_GEMM_INT8_LEFTOVERS_1, "gemm_mmad_int8" },
    gemm_base_test_params{ CASE_GEMM_INT8_LEFTOVERS_2, "gemm_mmad_int8" },
    gemm_base_test_params{ CASE_GEMM_INT8_LEFTOVERS_3, "gemm_mmad_int8" },
    gemm_base_test_params{ CASE_GEMM_INT8_LEFTOVERS_4, "gemm_mmad_int8" },
    gemm_base_test_params{ CASE_GEMM_INT8_LEFTOVERS_5, "gemm_mmad_int8" },
    gemm_base_test_params{ CASE_GEMM_INT8_LEFTOVERS_6, "gemm_mmad_int8" },
    gemm_base_test_params{ CASE_GEMM_INT8_LEFTOVERS_7, "gemm_mmad_int8" },
    gemm_base_test_params{ CASE_GEMM_INT8_LEFTOVERS_8, "gemm_mmad_int8" },
    gemm_base_test_params{ CASE_GEMM_INT8_LEFTOVERS_9, "gemm_mmad_int8" },
    gemm_base_test_params{ CASE_GEMM_INT8_LEFTOVERS_10, "gemm_mmad_int8" },
    gemm_base_test_params{ CASE_GEMM_INT8_LEFTOVERS_11, "gemm_mmad_int8" },
    gemm_base_test_params{ CASE_GEMM_INT8_LEFTOVERS_12, "gemm_mmad_int8" },
}));

class gemm_int8_combo_tests : public ::GemmBaseTest<gemm_base_test_params, int8_t, uint8_t, float, float, int32_t> {};
TEST_P(gemm_int8_combo_tests, basic) { auto p = GetParam(); execute(p); }

INSTANTIATE_TEST_SUITE_P(gemm_gpu, gemm_int8_combo_tests, ::testing::ValuesIn(std::vector <gemm_base_test_params> {
    gemm_base_test_params{ CASE_GEMM_INT8_COMBO_1, "gemm_mmad_int8" },
    gemm_base_test_params{ CASE_GEMM_INT8_COMBO_2, "gemm_mmad_int8" },
    gemm_base_test_params{ CASE_GEMM_INT8_COMBO_3, "gemm_mmad_int8" },
    gemm_base_test_params{ CASE_GEMM_INT8_COMBO_4, "gemm_mmad_int8" },
}));

class gemm_int8_slm_combo_tests : public ::GemmBaseTest<gemm_base_test_params, int8_t, uint8_t, float, float, int32_t> {};
TEST_P(gemm_int8_slm_combo_tests, basic) { auto p = GetParam(); execute(p); }

INSTANTIATE_TEST_SUITE_P(gemm_gpu, gemm_int8_slm_combo_tests, ::testing::ValuesIn(std::vector <gemm_base_test_params> {
    gemm_base_test_params{ CASE_GEMM_INT8_SLM_COMBO_1, "gemm_mmad_int8_slm" },
    gemm_base_test_params{ CASE_GEMM_INT8_SLM_COMBO_2, "gemm_mmad_int8_slm" },
    gemm_base_test_params{ CASE_GEMM_INT8_SLM_COMBO_3, "gemm_mmad_int8_slm" },
    gemm_base_test_params{ CASE_GEMM_INT8_SLM_COMBO_4, "gemm_mmad_int8_slm" },
}));

class gemm_fp32_tiled_nn_tests : public ::GemmBaseTest<gemm_base_test_params, float, float, float, float, float> {};
TEST_P(gemm_fp32_tiled_nn_tests, basic) { auto p = GetParam(); execute(p); }

INSTANTIATE_TEST_SUITE_P(gemm_gpu, gemm_fp32_tiled_nn_tests, ::testing::ValuesIn(std::vector <gemm_base_test_params> {
    gemm_base_test_params{ CASE_GEMM_FP32_TILED_NN_1, "gemm_tiled_opt" },
    gemm_base_test_params{ CASE_GEMM_FP32_TILED_NN_2, "gemm_tiled_opt" },
    gemm_base_test_params{ CASE_GEMM_FP32_TILED_NN_3, "gemm_tiled_opt" },
    gemm_base_test_params{ CASE_GEMM_FP32_TILED_NN_4, "gemm_tiled_opt" },
}));

class gemm_fp32_tiled_nt_tests : public ::GemmBaseTest<gemm_base_test_params, float, float, float, float, float> {};
TEST_P(gemm_fp32_tiled_nt_tests, basic) { auto p = GetParam(); execute(p); }

INSTANTIATE_TEST_SUITE_P(gemm_gpu, gemm_fp32_tiled_nt_tests, ::testing::ValuesIn(std::vector <gemm_base_test_params> {
    gemm_base_test_params{ CASE_GEMM_FP32_TILED_NT_1, "gemm_tiled_opt" },
    gemm_base_test_params{ CASE_GEMM_FP32_TILED_NT_2, "gemm_tiled_opt" },
    gemm_base_test_params{ CASE_GEMM_FP32_TILED_NT_3, "gemm_tiled_opt" },
    gemm_base_test_params{ CASE_GEMM_FP32_TILED_NT_4, "gemm_tiled_opt" },
}));

class gemm_fp32_tiled_tn_tests : public ::GemmBaseTest<gemm_base_test_params, float, float, float, float, float> {};
TEST_P(gemm_fp32_tiled_tn_tests, basic) { auto p = GetParam(); execute(p); }

INSTANTIATE_TEST_SUITE_P(gemm_gpu, gemm_fp32_tiled_tn_tests, ::testing::ValuesIn(std::vector <gemm_base_test_params> {
    gemm_base_test_params{ CASE_GEMM_FP32_TILED_TN_1, "gemm_tiled_opt" },
    gemm_base_test_params{ CASE_GEMM_FP32_TILED_TN_2, "gemm_tiled_opt" },
    gemm_base_test_params{ CASE_GEMM_FP32_TILED_TN_3, "gemm_tiled_opt" },
    gemm_base_test_params{ CASE_GEMM_FP32_TILED_TN_4, "gemm_tiled_opt" },
}));

class gemm_fp32_tiled_tt_tests : public ::GemmBaseTest<gemm_base_test_params, float, float, float, float, float> {};
TEST_P(gemm_fp32_tiled_tt_tests, basic) { auto p = GetParam(); execute(p); }

INSTANTIATE_TEST_SUITE_P(gemm_gpu, gemm_fp32_tiled_tt_tests, ::testing::ValuesIn(std::vector <gemm_base_test_params> {
    gemm_base_test_params{ CASE_GEMM_FP32_TILED_TT_1, "gemm_tiled_opt" },
    gemm_base_test_params{ CASE_GEMM_FP32_TILED_TT_2, "gemm_tiled_opt" },
    gemm_base_test_params{ CASE_GEMM_FP32_TILED_TT_3, "gemm_tiled_opt" },
    gemm_base_test_params{ CASE_GEMM_FP32_TILED_TT_4, "gemm_tiled_opt" },
}));

class gemm_fp32_tiled_nn_broadcast_tests : public ::GemmBaseTest<gemm_base_test_params, float, float, float, float, float> {};
TEST_P(gemm_fp32_tiled_nn_broadcast_tests, basic) { auto p = GetParam(); execute(p); }

INSTANTIATE_TEST_SUITE_P(gemm_gpu, gemm_fp32_tiled_nn_broadcast_tests, ::testing::ValuesIn(std::vector <gemm_base_test_params> {
    gemm_base_test_params{ CASE_GEMM_FP32_TILED_NN_BROADCAST_1, "gemm_tiled_opt" },
    gemm_base_test_params{ CASE_GEMM_FP32_TILED_NN_BROADCAST_2, "gemm_tiled_opt" },
    gemm_base_test_params{ CASE_GEMM_FP32_TILED_NN_BROADCAST_3, "gemm_tiled_opt" },
    gemm_base_test_params{ CASE_GEMM_FP32_TILED_NN_BROADCAST_4, "gemm_tiled_opt" },
}));

class gemm_fp32_tiled_nn_unaligned_tests : public ::GemmBaseTest<gemm_base_test_params, float, float, float, float, float> {};
TEST_P(gemm_fp32_tiled_nn_unaligned_tests, basic) { auto p = GetParam(); execute(p); }

INSTANTIATE_TEST_SUITE_P(gemm_gpu, gemm_fp32_tiled_nn_unaligned_tests, ::testing::ValuesIn(std::vector <gemm_base_test_params> {
    gemm_base_test_params{ CASE_GEMM_FP32_TILED_NN_UNALIGNED_1, "gemm_tiled_opt" },
}));

class gemm_fp16_tiled_nn_tests : public ::GemmBaseTest<gemm_base_test_params, ov::float16, ov::float16, ov::float16, ov::float16, ov::float16> {};
TEST_P(gemm_fp16_tiled_nn_tests, basic) { auto p = GetParam(); execute(p); }

INSTANTIATE_TEST_SUITE_P(gemm_gpu, gemm_fp16_tiled_nn_tests, ::testing::ValuesIn(std::vector <gemm_base_test_params> {
    gemm_base_test_params{ CASE_GEMM_FP16_TILED_NN_1, "gemm_tiled_opt" },
    gemm_base_test_params{ CASE_GEMM_FP16_TILED_NN_2, "gemm_tiled_opt" },
    gemm_base_test_params{ CASE_GEMM_FP16_TILED_NN_3, "gemm_tiled_opt" },
    gemm_base_test_params{ CASE_GEMM_FP16_TILED_NN_4, "gemm_tiled_opt" },
}));

class gemm_fp16_tiled_nt_tests : public ::GemmBaseTest<gemm_base_test_params, ov::float16, ov::float16, ov::float16, ov::float16, ov::float16> {};
TEST_P(gemm_fp16_tiled_nt_tests, basic) { auto p = GetParam(); execute(p); }

INSTANTIATE_TEST_SUITE_P(gemm_gpu, gemm_fp16_tiled_nt_tests, ::testing::ValuesIn(std::vector <gemm_base_test_params> {
    gemm_base_test_params{ CASE_GEMM_FP16_TILED_NT_1, "gemm_tiled_opt" },
    gemm_base_test_params{ CASE_GEMM_FP16_TILED_NT_2, "gemm_tiled_opt" },
    gemm_base_test_params{ CASE_GEMM_FP16_TILED_NT_3, "gemm_tiled_opt" },
    gemm_base_test_params{ CASE_GEMM_FP16_TILED_NT_4, "gemm_tiled_opt" },
}));

class gemm_fp16_tiled_tn_tests : public ::GemmBaseTest<gemm_base_test_params, ov::float16, ov::float16, ov::float16, ov::float16, ov::float16> {};
TEST_P(gemm_fp16_tiled_tn_tests, basic) { auto p = GetParam(); execute(p); }

INSTANTIATE_TEST_SUITE_P(gemm_gpu, gemm_fp16_tiled_tn_tests, ::testing::ValuesIn(std::vector <gemm_base_test_params> {
    gemm_base_test_params{ CASE_GEMM_FP16_TILED_TN_1, "gemm_tiled_opt" },
    gemm_base_test_params{ CASE_GEMM_FP16_TILED_TN_2, "gemm_tiled_opt" },
    gemm_base_test_params{ CASE_GEMM_FP16_TILED_TN_3, "gemm_tiled_opt" },
    gemm_base_test_params{ CASE_GEMM_FP16_TILED_TN_4, "gemm_tiled_opt" },
}));

class gemm_fp16_tiled_tt_tests : public ::GemmBaseTest<gemm_base_test_params, ov::float16, ov::float16, ov::float16, ov::float16, ov::float16> {};
TEST_P(gemm_fp16_tiled_tt_tests, basic) { auto p = GetParam(); execute(p); }

INSTANTIATE_TEST_SUITE_P(gemm_gpu, gemm_fp16_tiled_tt_tests, ::testing::ValuesIn(std::vector <gemm_base_test_params> {
    gemm_base_test_params{ CASE_GEMM_FP16_TILED_TT_1, "gemm_tiled_opt" },
    gemm_base_test_params{ CASE_GEMM_FP16_TILED_TT_2, "gemm_tiled_opt" },
    gemm_base_test_params{ CASE_GEMM_FP16_TILED_TT_3, "gemm_tiled_opt" },
    gemm_base_test_params{ CASE_GEMM_FP16_TILED_TT_4, "gemm_tiled_opt" },
}));

class gemm_fp16_tiled_nn_broadcast_tests : public ::GemmBaseTest<gemm_base_test_params, ov::float16, ov::float16, ov::float16, ov::float16, ov::float16> {};
TEST_P(gemm_fp16_tiled_nn_broadcast_tests, basic) { auto p = GetParam(); execute(p); }

INSTANTIATE_TEST_SUITE_P(gemm_gpu, gemm_fp16_tiled_nn_broadcast_tests, ::testing::ValuesIn(std::vector <gemm_base_test_params> {
    gemm_base_test_params{ CASE_GEMM_FP16_TILED_NN_BROADCAST_1, "gemm_tiled_opt" },
    gemm_base_test_params{ CASE_GEMM_FP16_TILED_NN_BROADCAST_2, "gemm_tiled_opt" },
    gemm_base_test_params{ CASE_GEMM_FP16_TILED_NN_BROADCAST_3, "gemm_tiled_opt" },
    gemm_base_test_params{ CASE_GEMM_FP16_TILED_NN_BROADCAST_4, "gemm_tiled_opt" },
}));

#ifdef RUN_ALL_MODEL_CACHING_TESTS
TEST_P(GemmGPUTest, basic_cached) {
    ASSERT_NO_FATAL_FAILURE(test(true));
}

TEST_P(GemmGPUTestRandom, basic_cached) {
    ASSERT_NO_FATAL_FAILURE(test(true));
}

#ifdef ENABLE_ONEDNN_FOR_GPU
TEST_P(gemm_int8_simple_tests_onednn, basic_cached) { auto p = GetParam(); execute(p, true); }
TEST_P(gemm_uint8_simple_tests_onednn, basic_cached) { auto p = GetParam(); execute(p, true); }
TEST_P(gemm_fp16_simple_tests_onednn, basic_cached) { auto p = GetParam(); execute(p, true); }
TEST_P(gemm_fp32_simple_tests_onednn, basic_cached) { auto p = GetParam(); execute(p, true); }
TEST_P(gemm_int8_transposition_tests_onednn, basic_cached) { auto p = GetParam(); execute(p, true); }
TEST_P(gemm_uint8_transposition_tests_onednn, basic_cached) { auto p = GetParam(); execute(p, true); }
TEST_P(gemm_fp16_transposition_tests_onednn, basic_cached) { auto p = GetParam(); execute(p, true); }
TEST_P(gemm_fp32_transposition_tests_onednn, basic_cached) { auto p = GetParam(); execute(p, true); }
TEST_P(gemm_int8_broadcasting_tests_onednn, basic_cached) { auto p = GetParam(); execute(p, true); }
TEST_P(gemm_fp16_broadcasting_tests_onednn, basic_cached) { auto p = GetParam(); execute(p, true); }
TEST_P(gemm_fp32_broadcasting_tests_onednn, basic_cached) { auto p = GetParam(); execute(p, true); }
TEST_P(gemm_int8_combo_tests_onednn, basic_cached) { auto p = GetParam(); execute(p, true); }
TEST_P(gemm_uint8_combo_tests_onednn, basic_cached) { auto p = GetParam(); execute(p, true); }
TEST_P(gemm_fp16_combo_tests_onednn, basic_cached) { auto p = GetParam(); execute(p, true); }
TEST_P(gemm_fp32_combo_tests_onednn, basic_cached) { auto p = GetParam(); execute(p, true); }
#endif // ENABLE_ONEDNN_FOR_GPU

TEST_P(gemm_int8_transposition_tests, basic_cached) { auto p = GetParam(); execute(p, true); }
TEST_P(gemm_int8_broadcast_tests, basic_cached) { auto p = GetParam(); execute(p, true); }
TEST_P(gemm_int8_leftovers_tests, basic_cached) { auto p = GetParam(); execute(p, true); }
TEST_P(gemm_int8_combo_tests, basic_cached) { auto p = GetParam(); execute(p, true); }
TEST_P(gemm_int8_slm_combo_tests, basic_cached) { auto p = GetParam(); execute(p, true); }
TEST_P(gemm_fp32_tiled_nn_tests, basic_cached) { auto p = GetParam(); execute(p, true); }
TEST_P(gemm_fp32_tiled_nt_tests, basic_cached) { auto p = GetParam(); execute(p, true); }
TEST_P(gemm_fp32_tiled_tn_tests, basic_cached) { auto p = GetParam(); execute(p, true); }
TEST_P(gemm_fp32_tiled_tt_tests, basic_cached) { auto p = GetParam(); execute(p, true); }
TEST_P(gemm_fp32_tiled_nn_broadcast_tests, basic_cached) { auto p = GetParam(); execute(p, true); }
TEST_P(gemm_fp32_tiled_nn_unaligned_tests, basic_cached) { auto p = GetParam(); execute(p, true); }
TEST_P(gemm_fp16_tiled_nn_tests, basic_cached) { auto p = GetParam(); execute(p, true); }
TEST_P(gemm_fp16_tiled_nt_tests, basic_cached) { auto p = GetParam(); execute(p, true); }
TEST_P(gemm_fp16_tiled_tn_tests, basic_cached) { auto p = GetParam(); execute(p, true); }
TEST_P(gemm_fp16_tiled_tt_tests, basic_cached) { auto p = GetParam(); execute(p, true); }
TEST_P(gemm_fp16_tiled_nn_broadcast_tests, basic_cached) { auto p = GetParam(); execute(p); }

TEST_F(gemm_gpu_tests, dynamic_cached) {
    this->test_dynamic(true);
}

TEST_F(gemm_gpu_tests, dynamic_multi_inference_same_shape_cached) {
    this->test_dynamic_multi_inference_same_shape(true);
}

TEST_F(gemm_gpu_tests, dynamic_multi_inference_different_shape_cached) {
    this->test_dynamic_multi_inference_different_shape(true);
}
#endif // RUN_ALL_MODEL_CACHING_TESTS

TEST_F(gemm_gpu_tests, basic_bfyx_t2_inplace_crop_with_pad_cached) {
    this->test_basic_bfyx_t2_inplace_crop_with_pad(true);
}

TEST_F(gemm_gpu_tests, fp16_accumulator_accuracy) {
    // Test for FP16 accumulator accuracy fix (commit 685ccb196a)
    this->test_fp16_accumulator_accuracy(false);
}

TEST_F(gemm_gpu_tests, fp16_accumulator_accuracy_cached) {
    // Test for FP16 accumulator accuracy fix with caching
    this->test_fp16_accumulator_accuracy(true);
}

// FP16 K tile partial sums merged into a float running sum, on each path of the static gemm_tiled_opt kernel
TEST_F(gemm_gpu_tests, fp16_k_tile_accumulation_row_pairs) {
    // SIMD16 (batch > 1), TILE_N 32, M % 16 == 0: rows computed in pairs
    this->test_fp16_k_tile_accumulation_accuracy(/*batch*/2, /*M*/128, /*N*/128, /*K*/3072, false, false);
}

TEST_F(gemm_gpu_tests, fp16_k_tile_accumulation_row_pairs_input1_transposed) {
    // SIMD16 (transposed input1), TILE_N 32, M % 16 == 0: rows computed in pairs, B tile of a Y_LAST input1
    this->test_fp16_k_tile_accumulation_accuracy(/*batch*/1, /*M*/128, /*N*/128, /*K*/3072, false, true);
}

TEST_F(gemm_gpu_tests, fp16_k_tile_accumulation_n_tile_32_m_leftover) {
    // SIMD16, TILE_N 32, M % 16 != 0: rows computed one at a time
    this->test_fp16_k_tile_accumulation_accuracy(/*batch*/2, /*M*/136, /*N*/128, /*K*/3072, false, false);
}

TEST_F(gemm_gpu_tests, fp16_k_tile_accumulation_n_tile_16) {
    // SIMD16, TILE_N 16
    this->test_fp16_k_tile_accumulation_accuracy(/*batch*/2, /*M*/64, /*N*/64, /*K*/3072, false, false);
}

TEST_F(gemm_gpu_tests, fp16_k_tile_accumulation_simd8) {
    // SIMD8 (batch 1, no transposes, M, K and N aligned) where supported: K tiles of 8 products
    this->test_fp16_k_tile_accumulation_accuracy(/*batch*/1, /*M*/64, /*N*/64, /*K*/3072, false, false);
}

TEST_F(gemm_gpu_tests, fp16_k_tile_accumulation_input0_transposed) {
    // SIMD16, TILE_N 32, transposed input0 (TN)
    this->test_fp16_k_tile_accumulation_accuracy(/*batch*/1, /*M*/128, /*N*/128, /*K*/3072, true, false);
}

TEST_F(gemm_gpu_tests, fp16_k_tile_accumulation_both_transposed) {
    // SIMD16, TILE_N 32, transposed input0 and input1 (TT)
    this->test_fp16_k_tile_accumulation_accuracy(/*batch*/1, /*M*/128, /*N*/128, /*K*/3072, true, true);
}

TEST_F(gemm_gpu_tests, fp16_k_tile_accumulation_k_leftover) {
    // SIMD16, TILE_N 16, K % 16 == 2: static K leftover
    this->test_fp16_k_tile_accumulation_accuracy(/*batch*/1, /*M*/64, /*N*/64, /*K*/3074, false, false);
}

TEST_F(gemm_gpu_tests, fp16_k_tile_accumulation_k_leftover_input1_transposed) {
    // SIMD16, TILE_N 16, odd K (K % 16 == 9, A not read in blocks), transposed input1
    this->test_fp16_k_tile_accumulation_accuracy(/*batch*/1, /*M*/64, /*N*/64, /*K*/3081, false, true);
}

TEST_F(gemm_gpu_tests, fp16_k_tile_accumulation_n_unaligned) {
    // SIMD16, TILE_N 16, odd N (B rows not read in blocks, each lane loads its element): 8 N tiles, the last one with
    // 15 valid lanes, batch 2
    this->test_fp16_k_tile_accumulation_accuracy(/*batch*/2, /*M*/128, /*N*/127, /*K*/3072, false, false);
}

TEST_F(gemm_gpu_tests, fp16_k_tile_accumulation_n_unaligned_k_leftover) {
    // SIMD16, TILE_N 16, odd N and K % 16 == 9: the B rows of the static K leftover are loaded per lane too
    this->test_fp16_k_tile_accumulation_accuracy(/*batch*/2, /*M*/64, /*N*/127, /*K*/3081, false, false);
}

TEST_F(gemm_gpu_tests, fp16_k_tile_accumulation_n_unaligned_single_tile) {
    // SIMD16, TILE_N 16, odd N in a single N tile: lanes 13..15 are past N, K % 16 == 2
    this->test_fp16_k_tile_accumulation_accuracy(/*batch*/2, /*M*/64, /*N*/13, /*K*/3074, false, false);
}

// Small term after a large one in a K tile: 16 + 2^-10 - 16 in every 8 K. The FP16 partial sum 16 + 2^-10 rounds to 16,
// so each tile adds 0 instead of 2^-10: the output is 0 instead of K / 8 * 2^-10 = 0.375.
static float k_tile_cancellation_b(size_t k) {
    switch (k % 8) {
    case 0: return 16.0f;
    case 1: return 1.0f / 1024.0f;
    case 2: return -16.0f;
    default: return 0.0f;
    }
}

TEST_F(gemm_gpu_tests, fp16_k_tile_accumulation_limit_cancellation) {
    // Batch 1, M/N/K divisible by 8: SIMD8 when supported
    this->test_fp16_k_tile_accumulation_limit(/*batch*/1, /*M*/16, /*N*/16, /*K*/3072,
                                              [](size_t) { return 1.0f; }, k_tile_cancellation_b, /*exact*/0.375, /*expected*/0.0f);
}

TEST_F(gemm_gpu_tests, fp16_k_tile_accumulation_limit_cancellation_row_pairs) {
    // Batch 2, M/N 128: SIMD16 and TILE_N 32, rows computed in pairs
    this->test_fp16_k_tile_accumulation_limit(/*batch*/2, /*M*/128, /*N*/128, /*K*/3072,
                                              [](size_t) { return 1.0f; }, k_tile_cancellation_b, /*exact*/0.375, /*expected*/0.0f);
}

// Tile partial sum above 65504: 256 * (255 + 255 - 255) = 65280 fits in FP16, but the partial sum 2 * 65280 overflows,
// so the output is inf.
static float k_tile_overflow_a(size_t k) { return k < 3 ? 256.0f : 0.0f; }
static float k_tile_overflow_b(size_t k) { return k < 2 ? 255.0f : (k == 2 ? -255.0f : 0.0f); }

TEST_F(gemm_gpu_tests, fp16_k_tile_accumulation_limit_intermediate_overflow) {
    this->test_fp16_k_tile_accumulation_limit(/*batch*/1, /*M*/16, /*N*/16, /*K*/3072, k_tile_overflow_a, k_tile_overflow_b,
                                              /*exact*/65280.0, /*expected*/std::numeric_limits<float>::infinity());
}

TEST_F(gemm_gpu_tests, fp16_k_tile_accumulation_limit_intermediate_overflow_row_pairs) {
    this->test_fp16_k_tile_accumulation_limit(/*batch*/2, /*M*/128, /*N*/128, /*K*/3072, k_tile_overflow_a, k_tile_overflow_b,
                                              /*exact*/65280.0, /*expected*/std::numeric_limits<float>::infinity());
}

TEST_F(gemm_gpu_tests, fp16_k_tile_accumulation_limit_product_underflow) {
    // Products below 2^-24: 1e-4 x 1e-4 (the former inputs of fp16_accumulator_accuracy) rounds to 0 in an FP16 partial
    // sum, so the output is 0 instead of 4096 * 1e-8 = 4.1e-5.
    this->test_fp16_k_tile_accumulation_limit(/*batch*/1, /*M*/16, /*N*/16, /*K*/4096, [](size_t) { return 0.0001f; },
                                              [](size_t) { return 0.0001f; }, /*exact*/4.097e-5, /*expected*/0.0f);
}

TEST_F(gemm_gpu_tests, transpose_matmul_dynamic_4d_cached) {
    this->test_transpose_matmul_f16(4, true, true, /*BMKN*/{19, 37, 23, 29}, /*input0_order*/{0, 2, 3, 1}, /*input1_order*/{1, 2, 3, 0});
}

#ifndef ENABLE_ONEDNN_FOR_GPU
// Disable onednn test because onednn does not support format_tag::cbda, format_tag::badc.
TEST_F(gemm_gpu_tests, transpose_matmul_transpose_dynamic_4d_cached) {
    this->test_transpose_matmul_transpose(4, true, true);
}
#endif

#ifdef ENABLE_ONEDNN_FOR_GPU
// Smoke test: cldnn::grouped_matmul (2D x 3D case of GroupedMatMul-17) via onednn.
// Compared against ov::reference::grouped_matmul_2d_3d.
TEST(grouped_matmul_gpu_tests, smoke_2d_3d_f16) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad)
        GTEST_SKIP() << "grouped_matmul onednn impl requires XMX/DPAS support (Xe-HPG+)";

    // Small shapes to keep the smoke test cheap.
    constexpr size_t G = 3;    // number of experts
    constexpr size_t K = 128;  // hidden size (multiple of 16 for onednn tile)
    constexpr size_t N = 64;   // output features

    // Token distribution across experts: [4, 0, 6] -> total 10 rows.
    const std::vector<int32_t> tokens_per_expert = {4, 0, 6};
    const size_t total_tokens = std::accumulate(tokens_per_expert.begin(), tokens_per_expert.end(), size_t{0});

    // Cumulative end-offsets: [4, 4, 10].
    std::vector<int32_t> offsets(G);
    offsets[0] = tokens_per_expert[0];
    for (size_t i = 1; i < G; ++i)
        offsets[i] = offsets[i - 1] + tokens_per_expert[i];

    tests::random_generator rg("grouped_matmul_smoke");
    auto mat_a_f32 = rg.generate_random_1d<float>(total_tokens * K, -0.5f, 0.5f);
    auto mat_b_f32 = rg.generate_random_1d<float>(G * N * K, -0.5f, 0.5f);

    std::vector<ov::float16> mat_a_f16(mat_a_f32.size());
    std::vector<ov::float16> mat_b_f16(mat_b_f32.size());
    for (size_t i = 0; i < mat_a_f32.size(); ++i) mat_a_f16[i] = ov::float16(mat_a_f32[i]);
    for (size_t i = 0; i < mat_b_f32.size(); ++i) mat_b_f16[i] = ov::float16(mat_b_f32[i]);

    // Allocate device memory.
    auto mat_a_mem = engine.allocate_memory({ov::PartialShape{static_cast<int64_t>(total_tokens), K},
                                             data_types::f16, format::bfyx});
    auto mat_b_mem = engine.allocate_memory({ov::PartialShape{G, N, K}, data_types::f16, format::bfyx});
    auto off_mem   = engine.allocate_memory({ov::PartialShape{G}, data_types::i32, format::bfyx});

    set_values(mat_a_mem, mat_a_f16);
    set_values(mat_b_mem, mat_b_f16);
    set_values(off_mem, offsets);

    // Dynamic input layouts: total_tokens and G are unknown at compile time.
    layout mat_a_dyn_layout{ov::PartialShape{-1, static_cast<int64_t>(K)}, data_types::f16, format::bfyx};
    layout offsets_dyn_layout{ov::PartialShape{-1}, data_types::i32, format::bfyx};

    topology tp;
    tp.add(input_layout("mat_a", mat_a_dyn_layout));
    tp.add(data("mat_b", mat_b_mem));
    tp.add(input_layout("offsets", offsets_dyn_layout));
    tp.add(grouped_matmul("gmm",
                          {input_info("mat_a"), input_info("mat_b"), input_info("offsets")},
                          data_types::f16));
    tp.add(reorder("output", input_info("gmm"), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    network net(engine, tp, config);
    net.set_input_data("mat_a", mat_a_mem);
    net.set_input_data("offsets", off_mem);
    auto out_mem = net.execute().at("output").get_memory();
    cldnn::mem_lock<float> out_ptr(out_mem, get_test_stream());
    std::vector<float> gpu_out(out_ptr.begin(), out_ptr.end());

    // Reference computed on f16 inputs to match GPU accumulation precision profile.
    std::vector<ov::float16> ref_out_f16(total_tokens * N, ov::float16(0.f));
    ov::reference::grouped_matmul_2d_3d<ov::float16, int32_t>(mat_a_f16.data(),
                                                              mat_b_f16.data(),
                                                              offsets.data(),
                                                              ref_out_f16.data(),
                                                              ov::Shape{total_tokens, K},
                                                              ov::Shape{G, N, K});
    std::vector<float> ref_out(ref_out_f16.size());
    for (size_t i = 0; i < ref_out_f16.size(); ++i) ref_out[i] = static_cast<float>(ref_out_f16[i]);

    ASSERT_EQ(gpu_out.size(), ref_out.size());
    // f16 GEMM accumulation over K -> relative tolerance ~ few percent.
    for (size_t i = 0; i < gpu_out.size(); ++i) {
        const float diff = std::abs(gpu_out[i] - ref_out[i]);
        const float tol = 0.05f * std::max(1.f, std::abs(ref_out[i]));
        ASSERT_LE(diff, tol) << "mismatch at i=" << i << ": gpu=" << gpu_out[i] << ", ref=" << ref_out[i];
    }
}
#endif  // ENABLE_ONEDNN_FOR_GPU
} // namespace
