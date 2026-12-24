// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "test_utils/test_utils.h"
#include "random_generator.hpp"

#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/deconvolution.hpp>
#include <intel_gpu/primitives/crop.hpp>
#include <intel_gpu/primitives/eltwise.hpp>
#include <intel_gpu/primitives/reorder.hpp>
#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/permute.hpp>

#include "deconvolution_inst.h"
#include "intel_gpu/runtime/compilation_context.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/group_conv.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/runtime/core.hpp"

#if defined(ENABLE_ONEDNN_FOR_GPU) && defined(OV_GPU_VENDOR_NVIDIA)
#include "activation_inst.h"
#include "impls/onednn/deconvolution_onednn.hpp"
#include "primitive_inst.h"
#include "program_wrapper.h"
#include "registry/implementation_manager.hpp"
#endif

using namespace cldnn;
using namespace ::tests;

#if defined(ENABLE_ONEDNN_FOR_GPU) && defined(OV_GPU_VENDOR_NVIDIA)
class deconvolution_gpu_onednn_nvidia : public testing::TestWithParam<std::tuple<data_types, bool>> {};

TEST_P(deconvolution_gpu_onednn_nvidia, numerical_execution_and_cache_restore) {
    auto& engine = get_test_engine();
    const auto dtype = std::get<0>(GetParam());
    const bool cached = std::get<1>(GetParam());
    const layout input_layout_desc{dtype, format::bfyx, {1, 1, 2, 2}};
    auto input = engine.allocate_memory(input_layout_desc);
    auto weights = engine.allocate_memory({dtype, format::oiyx, {1, 1, 2, 2}});
    if (dtype == data_types::f32) {
        set_values(input, std::vector<float>{1, 2, 3, 4});
        set_values(weights, std::vector<float>{1, 2, 3, 4});
    } else {
        set_values(input, std::vector<ov::float16>{1, 2, 3, 4});
        set_values(weights, std::vector<ov::float16>{1, 2, 3, 4});
    }

    topology topology(input_layout("input", input_layout_desc),
                      data("weights", weights),
                      deconvolution("deconv", input_info("input"), "weights", "", {2, 2}));
    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::use_onednn(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    auto net = get_network(engine, topology, config, get_test_stream_ptr(), cached);

    const auto* impl = net->get_primitive("deconv")->get_impl();
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->m_manager, nullptr);
    ASSERT_EQ(impl->m_manager->get_impl_type(), impl_types::onednn);

    net->set_input_data("input", input);
    auto outputs = net->execute();
    auto output = outputs.at("deconv").get_memory();
    ASSERT_EQ(output->get_layout().data_type, dtype);
    ASSERT_EQ(output->get_layout().get_partial_shape(), (ov::PartialShape{1, 1, 4, 4}));

    const std::vector<float> expected{1, 2, 2, 4, 3, 4, 6, 8, 3, 6, 4, 8, 9, 12, 12, 16};
    if (dtype == data_types::f32) {
        cldnn::mem_lock<float, mem_lock_type::read> values(output, get_test_stream());
        for (size_t i = 0; i < expected.size(); ++i) {
            EXPECT_FLOAT_EQ(values[i], expected[i]) << "Output index " << i;
        }
    } else {
        cldnn::mem_lock<ov::float16, mem_lock_type::read> values(output, get_test_stream());
        for (size_t i = 0; i < expected.size(); ++i) {
            EXPECT_FLOAT_EQ(static_cast<float>(values[i]), expected[i]) << "Output index " << i;
        }
    }
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         deconvolution_gpu_onednn_nvidia,
                         testing::Combine(testing::Values(data_types::f32, data_types::f16), testing::Bool()));
#endif

#if defined(ENABLE_ONEDNN_FOR_GPU) && defined(OV_GPU_VENDOR_NVIDIA)
namespace {

class deconvolution_gpu_onednn_nvidia_validation : public testing::Test {
protected:
    deconvolution_gpu_onednn_nvidia_validation() : _program(get_test_engine(), config()) {}

    void SetUp() override {
        layout input_desc{ov::PartialShape{1, 1, 2, 2}, data_types::f32, format::bfyx};
        layout output_desc{ov::PartialShape{1, 1, 4, 4}, data_types::f32, format::bfyx};
        auto& input = _program.get_or_create(std::make_shared<input_layout>("input", input_desc));
        auto& weights = _program.get_or_create(std::make_shared<input_layout>("weights", input_desc));
        _desc = std::make_shared<deconvolution>("deconv", input_info("input"), "weights", "", ov::Strides{2, 2});
        _deconv = &_program.get_or_create(_desc).as<deconvolution>();
        program_wrapper::add_connection(_program, input, *_deconv);
        program_wrapper::add_connection(_program, weights, *_deconv);
        // Initialize dependencies before the output so lazy shape inference cannot invalidate it.
        input.set_output_layout(input_desc, false);
        weights.set_output_layout(input_desc, false);
        _deconv->set_output_layout(output_desc, false);
    }

    static ExecutionConfig config() {
        auto cfg = get_test_default_config(get_test_engine());
        cfg.set_user_property(ov::intel_gpu::use_onednn(true));
        return cfg;
    }

    bool is_supported() const {
        // Forced implementation selection bypasses this guard. Check eligibility directly.
        return _manager.validate_impl(*_deconv);
    }

    static void set_type(program_node& node, data_types dtype) {
        auto node_layout = node.get_output_layout();
        node_layout.data_type = dtype;
        node.set_output_layout(node_layout, false);
    }

    static void set_format(program_node& node, format fmt) {
        auto node_layout = node.get_output_layout();
        node_layout.format = fmt;
        node.set_output_layout(node_layout, false);
    }

    void set_all_types(data_types dtype) {
        set_type(_deconv->get_dependency(0), dtype);
        set_type(_deconv->get_dependency(1), dtype);
        set_type(*_deconv, dtype);
    }

    // An empty program provides nodes/configuration without network compilation or a kernel cache.
    // These tests require neither NVIDIA kernel compilation nor lazy kernel-builder initialization.
    program _program;
    std::shared_ptr<deconvolution> _desc;
    deconvolution_node* _deconv = nullptr;
    onednn::DeconvolutionImplementationManager _manager{shape_types::static_shape};
};

TEST_F(deconvolution_gpu_onednn_nvidia_validation, accepts_plain_fp32) {
    EXPECT_TRUE(is_supported());
}

TEST_F(deconvolution_gpu_onednn_nvidia_validation, accepts_plain_fp16) {
    set_all_types(data_types::f16);
    EXPECT_TRUE(is_supported());
}

TEST_F(deconvolution_gpu_onednn_nvidia_validation, accepts_plain_bf16) {
    // Validate advertised support only; no BF16 instructions are executed on the device.
    set_all_types(data_types::bf16);
    EXPECT_TRUE(is_supported());
}

TEST_F(deconvolution_gpu_onednn_nvidia_validation, accepts_plain_byxf) {
    ASSERT_TRUE(is_supported());
    set_format(_deconv->get_dependency(0), format::byxf);
    set_format(*_deconv, format::byxf);
    EXPECT_TRUE(is_supported());
}

TEST_F(deconvolution_gpu_onednn_nvidia_validation, rejects_disabled_onednn) {
    ASSERT_TRUE(is_supported());
    program_wrapper::update_configs_properties(_program, {ov::intel_gpu::use_onednn(false)});
    EXPECT_FALSE(is_supported());
}

TEST_F(deconvolution_gpu_onednn_nvidia_validation, rejects_blocked_input) {
    ASSERT_TRUE(is_supported());
    set_format(_deconv->get_dependency(0), format::b_fs_yx_fsv16);
    EXPECT_FALSE(is_supported());
}

TEST_F(deconvolution_gpu_onednn_nvidia_validation, rejects_blocked_output) {
    ASSERT_TRUE(is_supported());
    set_format(*_deconv, format::b_fs_yx_fsv16);
    EXPECT_FALSE(is_supported());
}

TEST_F(deconvolution_gpu_onednn_nvidia_validation, rejects_3d_spatial) {
    ASSERT_TRUE(is_supported());
    _desc->stride = {2, 2, 2};
    _desc->pad = {0, 0, 0};
    _desc->dilations = {1, 1, 1};
    _desc->pads_begin = {0, 0, 0};
    _desc->pads_end = {0, 0, 0};
    _desc->out_padding = {0, 0, 0};
    layout input_desc{ov::PartialShape{1, 1, 2, 2, 2}, data_types::f32, format::bfzyx};
    _deconv->get_dependency(0).set_output_layout(input_desc, false);
    _deconv->get_dependency(1).set_output_layout(input_desc, false);
    layout output_desc{ov::PartialShape{1, 1, 4, 4, 4}, data_types::f32, format::bfzyx};
    _deconv->set_output_layout(output_desc, false);
    EXPECT_FALSE(is_supported());
}

TEST_F(deconvolution_gpu_onednn_nvidia_validation, rejects_mixed_input_type) {
    ASSERT_TRUE(is_supported());
    set_type(_deconv->get_dependency(0), data_types::f16);
    EXPECT_FALSE(is_supported());
}

TEST_F(deconvolution_gpu_onednn_nvidia_validation, rejects_mixed_weights_type) {
    ASSERT_TRUE(is_supported());
    set_type(_deconv->get_dependency(1), data_types::f16);
    EXPECT_FALSE(is_supported());
}

TEST_F(deconvolution_gpu_onednn_nvidia_validation, rejects_mixed_output_type) {
    ASSERT_TRUE(is_supported());
    set_type(*_deconv, data_types::f16);
    EXPECT_FALSE(is_supported());
}

TEST_F(deconvolution_gpu_onednn_nvidia_validation, rejects_int8) {
    ASSERT_TRUE(is_supported());
    set_all_types(data_types::i8);
    EXPECT_FALSE(is_supported());
}

TEST_F(deconvolution_gpu_onednn_nvidia_validation, rejects_quantized_output) {
    ASSERT_TRUE(is_supported());
    set_type(*_deconv, data_types::u8);
    EXPECT_FALSE(is_supported());
}

TEST_F(deconvolution_gpu_onednn_nvidia_validation, rejects_groups) {
    ASSERT_TRUE(is_supported());
    _desc->groups = 2;
    EXPECT_FALSE(is_supported());
}

TEST_F(deconvolution_gpu_onednn_nvidia_validation, rejects_fused_activation) {
    ASSERT_TRUE(is_supported());
    auto desc = std::make_shared<activation>("relu", input_info("deconv"), activation_func::relu);
    auto output_layout = _deconv->get_output_layout();
    auto& fused_node = _program.get_or_create(desc);
    fused_node.set_output_layout(output_layout, false);
    fused_primitive_desc fused(desc);
    fused.input_layout = output_layout;
    fused.output_layouts = {output_layout};
    fused.f_param = fused_node.get_fuse_params();
    ASSERT_NE(fused.f_param, nullptr);
    _deconv->add_fused_primitive(fused);
    EXPECT_FALSE(is_supported());
}

}  // namespace

#endif

template <typename InputT>
struct deconvolution_traits {
    using accumulator_type = InputT;
};

template <>
struct deconvolution_traits<uint8_t> {
    using accumulator_type = int;
};

template <>
struct deconvolution_traits<int8_t> {
    using accumulator_type = int;
};

template <>
struct deconvolution_traits<ov::float16> {
    using accumulator_type = float;
};

template<typename T>
T kahan_summation(std::vector<T> &input) {
    T sum = 0;
    T c = 0;
    for (T x : input) {
        T y = x - c;
        T t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    return sum;
}

template <typename InputT, typename WeightsT, typename OutputT, typename AccumulatorT = typename deconvolution_traits<InputT>::accumulator_type>
VVVF<OutputT> reference_deconvolution(
    const VVVVF<InputT>& input,    // fyx dimensions order
    const VVVVF<WeightsT>& weights,
    float bias,
    ov::Strides stride,
    ov::CoordinateDiff offset,
    size_t input_f_start
) {
    auto ifm = weights.size();
    int64_t filter_z = static_cast<int64_t>(weights[0].size());
    int64_t filter_y = static_cast<int64_t>(weights[0][0].size());
    int64_t filter_x = static_cast<int64_t>(weights[0][0][0].size());

    int64_t in_z = static_cast<int64_t>(input[0].size());
    int64_t in_y = static_cast<int64_t>(input[0][0].size());
    int64_t in_x = static_cast<int64_t>(input[0][0][0].size());

    int64_t offset_x = offset.size() >= 1 ? -offset[offset.size() - 1] : 0;
    int64_t offset_y = offset.size() >= 2 ? -offset[offset.size() - 2] : 0;
    int64_t offset_z = offset.size() >= 3 ? -offset[offset.size() - 3] : 0;

    int64_t stride_x = stride.size() >= 1 ? stride[stride.size() - 1] : 1;
    int64_t stride_y = stride.size() >= 2 ? stride[stride.size() - 2] : 1;
    int64_t stride_z = stride.size() >= 3 ? stride[stride.size() - 3] : 1;

    int64_t out_x = 2 * offset_x + (in_x - 1) * stride_x + filter_x;
    int64_t out_y = 2 * offset_y + (in_y - 1) * stride_y + filter_y;
    int64_t out_z = 2 * offset_z + (in_z - 1) * stride_z + filter_z;
    VVVF<OutputT> output(static_cast<size_t>(out_z), VVF<OutputT>(static_cast<size_t>(out_y), VF<OutputT>(static_cast<size_t>(out_x))));

    for (int oz = 0; oz < out_z; ++oz) {
        for (int oy = 0; oy < out_y; ++oy) {
            for (int ox = 0; ox < out_x; ++ox) {
                VF<AccumulatorT> values;
                for (int fz = 0; fz < filter_z; ++fz) {
                    int iz = oz - filter_z + 1 - offset_z + fz;
                    if (iz < 0 || iz >= in_z * stride_z || iz % stride_z != 0)
                        continue;
                    iz = iz / stride_z;

                    for (int fy = 0; fy < filter_y; ++fy) {
                        int iy = oy - filter_y + 1 - offset_y + fy;
                        if (iy < 0 || iy >= in_y * stride_y || iy % stride_y != 0)
                            continue;
                        iy = iy / stride_y;

                        for (int fx = 0; fx < filter_x; ++fx) {
                            int ix = ox - filter_x + 1 - offset_x + fx;
                            if (ix < 0 || ix >= in_x * stride_x || ix % stride_x != 0)
                                continue;
                            ix = ix / stride_x;

                            for (size_t ifi = 0; ifi < ifm; ++ifi) {
                                auto in_val = input[input_f_start + ifi][iz][iy][ix];
                                auto wei_val = weights[ifi][filter_z - fz - 1][filter_y - fy - 1][filter_x - fx - 1];
                                values.push_back(static_cast<AccumulatorT>(in_val) * static_cast<AccumulatorT>(wei_val));
                            }
                        }
                    }
                }
                output[oz][oy][ox] = static_cast<OutputT>(kahan_summation<AccumulatorT>(values)) + static_cast<OutputT>(bias);
            }
        }
    }
    return output;
}

template <cldnn::format::type input>
struct deconvolution_input {
   static const cldnn::format::type input_layout_format = input;
};

template <typename TypeInput>
struct deconvolution_basic : public testing::Test {
protected:
    static const cldnn::format::type input_layout_format = TypeInput::input_layout_format;
};

using deconvolution_types = testing::Types<deconvolution_input<cldnn::format::bfyx>,
                                           deconvolution_input<cldnn::format::yxfb>,
                                           deconvolution_input<cldnn::format::b_fs_yx_fsv32>,
                                           deconvolution_input<cldnn::format::b_fs_yx_fsv16>,
                                           deconvolution_input<cldnn::format::bs_fs_yx_bsv32_fsv16>,
                                           deconvolution_input<cldnn::format::bs_fs_yx_bsv16_fsv16>,
                                           deconvolution_input<cldnn::format::bs_fs_yx_bsv32_fsv32>>;

TYPED_TEST_SUITE(deconvolution_basic, deconvolution_types);

TYPED_TEST(deconvolution_basic, basic_wsiz2x2_in2x2x1x1_nopad) {
    //  Filter : 2x2
    //  Input  : 2x2
    //  Output : 3x3
    //
    //  Input:
    //  8  0.5
    //  6  9
    //
    //  Filter
    //  -2   0.5
    //   3.5 1.5
    //
    //  Bias
    //  2
    //
    //  Output:
    //  -14    5     2.25
    //   18    0.75  7.25
    //   23    42.5  15.5

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::yxfb, { 1, 1, 2, 2 } });
    auto weights = engine.allocate_memory({ data_types::f32, format::oiyx, { 1, 1, 2, 2 } });
    auto biases = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 1, 1, 1 } });

    set_values(input, { 8.f, 0.5f, 6.f, 9.f });
    set_values(weights, { -2.0f, 0.5f, 3.5f, 1.5f });
    set_values(biases, { 2.0f });

    topology topology(
        input_layout("input", input->get_layout()),
        reorder("reordered_input", input_info("input"), this->input_layout_format, data_types::f32),
        data("weights", weights),
        data("biases", biases),
        deconvolution("deconv", input_info("reordered_input"), { "weights" }, { "biases" }, { 1,1 }),
        reorder("plane_output", input_info("deconv"), format::bfyx, cldnn::data_types::f32)
    );

    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "plane_output");

    auto output_prim = outputs.begin()->second.get_memory();

    cldnn::mem_lock<float> output_ptr (output_prim, get_test_stream());

    std::vector<float> expected_output_vec = {
        -14.f, 5.f, 2.25f,
        18.f, 0.75f, 7.25f,
        23.f, 42.5f, 15.5f
    };

    for (unsigned int i = 0; i < expected_output_vec.size(); i++)
    {
        ASSERT_FLOAT_EQ(expected_output_vec[i], output_ptr[i]);
    }
}

TYPED_TEST(deconvolution_basic, no_bias_basic_wsiz2x2_in2x2x1x1_nopad) {
    //  Filter : 2x2
    //  Input  : 2x2
    //  Output : 3x3
    //
    //  Input:
    //  8  0.5
    //  6  9
    //
    //  Filter
    //  -2   0.5
    //   3.5 1.5
    //
    //  no bias
    //
    //
    //  Output:
    //  -14    5     2.25
    //   18    0.75  7.25
    //   23    42.5  15.5

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::yxfb,{ 1, 1, 2, 2 } });
    auto weights = engine.allocate_memory({ data_types::f32, format::oiyx,{ 1, 1, 2, 2 } });

    set_values(input, { 8.f, 0.5f, 6.f, 9.f });
    set_values(weights, { -2.0f, 0.5f, 3.5f, 1.5f });

    topology topology(
        input_layout("input", input->get_layout()),
        reorder("reordered_input", input_info("input"), this->input_layout_format, data_types::f32),
        data("weights", weights),
        deconvolution("deconv", input_info("reordered_input"), { "weights" }),
        reorder("plane_output", input_info("deconv"), format::bfyx, data_types::f32)
    );

    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "plane_output");

    auto output_prim = outputs.begin()->second.get_memory();

    cldnn::mem_lock<float> output_ptr (output_prim, get_test_stream());

    std::vector<float> expected_output_vec = {
        -16.f, 3.f, 0.25f,
        16.f, -1.25f, 5.25f,
        21.f, 40.5f, 13.5f
    };

    for (unsigned int i = 0; i < expected_output_vec.size(); i++)
    {
        ASSERT_FLOAT_EQ(expected_output_vec[i], output_ptr[i]);
    }
}


TYPED_TEST(deconvolution_basic, no_bias_basic_wsiz2x2_in2x2x1x1_nopad_exclude_fused_mem_dep) {
    //  Filter : 2x2
    //  Input  : 2x2
    //  Output : 3x3
    //
    //  Input:
    //  8  0.5
    //  6  9
    //
    //  Filter
    //  -2   0.5
    //   3.5 1.5
    //
    //  no bias
    //
    //
    //  Output:
    // -16.f, 3.f, 0.25f,
    // 16.f, -1.25f, 5.25f,
    // 21.f, 40.5f, 13.5f

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::yxfb,{ 1, 1, 2, 2 } });
    auto weights = engine.allocate_memory({ data_types::f32, format::oiyx,{ 1, 1, 2, 2 } });
    auto elt_input = engine.allocate_memory({ data_types::f32, format::yxfb,{ 9, 1, 1, 1 } });
    auto in_layout = layout(ov::PartialShape::dynamic(4), data_types::f32, format::yxfb);

    set_values(input, { 8.f, 0.5f, 6.f, 9.f });
    set_values(weights, { -2.0f, 0.5f, 3.5f, 1.5f });
    set_values(elt_input, { 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f });

    topology topology(
        input_layout("input", in_layout),
        input_layout("elt_input", elt_input->get_layout()),
        reorder("reordered_input", input_info("input"), this->input_layout_format, data_types::f32),
        reorder("reordered_elt_input", input_info("elt_input"), format::bfyx, data_types::f32),
        data("weights", weights),
        deconvolution("deconv", input_info("reordered_input"), { "weights" }),
        eltwise("elt_scale", { input_info("deconv"), input_info("reordered_elt_input") }, eltwise_mode::prod),
        reorder("plane_output", input_info("elt_scale"), format::bfyx, data_types::f32)
    );

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));

    network network(engine, topology, config);
    network.set_input_data("input", input);
    network.set_input_data("elt_input", elt_input);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "plane_output");

    auto output_prim = outputs.begin()->second.get_memory();

    cldnn::mem_lock<float> output_ptr (output_prim, get_test_stream());

    std::vector<float> expected_output_vec = {
        -16.f, 3.f, 0.25f,
        16.f, -1.25f, 5.25f,
        21.f, 40.5f, 13.5f
    };

    for (unsigned int i = 0; i < expected_output_vec.size(); i++)
    {
        ASSERT_FLOAT_EQ(expected_output_vec[i], output_ptr[i]);
    }
}

TEST(deconvolution_f32_fw_gpu, dynamic_byxf_wsiz2x2_in2x2x2x1_stride2_nopad) {
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ ov::PartialShape{ 1, 2, 2, 2 }, data_types::f32, format::byxf });
    auto weights = engine.allocate_memory({ ov::PartialShape{ 1, 2, 2, 2 }, data_types::f32, format::oiyx });
    auto biases = engine.allocate_memory({ ov::PartialShape{ 1, 1, 1, 1 }, data_types::f32, format::bfyx });

    // byxf physical order: features are innermost
    set_values(input, { 8.f, 1.f, 0.5f, 2.f, 6.f, 3.f, 9.f, 4.f });
    set_values(weights, { -2.0f, 0.5f, 3.5f, 1.5f, 1.f, 0.f, 0.f, 1.f });
    set_values(biases, { 1.0f });

    topology topology(
        input_layout("input", { ov::PartialShape{ ov::Dimension::dynamic(), 2, 2, 2 }, data_types::f32, format::byxf }),
        data("weights", weights),
        data("biases", biases),
        deconvolution("deconv", input_info("input"), { "weights" }, { "biases" }, { 2, 2 }),
        reorder("plane_output", input_info("deconv"), format::bfyx, cldnn::data_types::f32)
    );

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);
    network.set_input_data("input", input);

    auto outputs = network.execute();

    auto output_prim = outputs.at("plane_output").get_memory();
    ASSERT_EQ(output_prim->get_layout().get_partial_shape(), (ov::PartialShape{ 1, 1, 4, 4 }));

    cldnn::mem_lock<float> output_ptr (output_prim, get_test_stream());

    std::vector<float> expected_output_vec = {
        -14.f, 5.f, 2.f, 1.25f,
        29.f, 14.f, 2.75f, 3.75f,
        -8.f, 4.f, -13.f, 5.5f,
        22.f, 13.f, 32.5f, 18.5f
    };

    ASSERT_EQ(output_ptr.size(), expected_output_vec.size());
    for (unsigned int i = 0; i < expected_output_vec.size(); i++)
    {
        ASSERT_FLOAT_EQ(expected_output_vec[i], output_ptr[i]);
    }
}

TEST(deconvolution_f32_fw_gpu, dynamic_byxf_wsiz2x2_in2x2x2x1_stride2_nopad_bias_add) {
    // Same as dynamic_byxf_wsiz2x2_in2x2x2x1_stride2_nopad with the bias as an Add, which becomes the deconvolution bias
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ ov::PartialShape{ 1, 2, 2, 2 }, data_types::f32, format::byxf });
    auto weights = engine.allocate_memory({ ov::PartialShape{ 1, 2, 2, 2 }, data_types::f32, format::oiyx });
    auto biases = engine.allocate_memory({ ov::PartialShape{ 1, 1, 1, 1 }, data_types::f32, format::bfyx });

    set_values(input, { 8.f, 1.f, 0.5f, 2.f, 6.f, 3.f, 9.f, 4.f });
    set_values(weights, { -2.0f, 0.5f, 3.5f, 1.5f, 1.f, 0.f, 0.f, 1.f });
    set_values(biases, { 1.0f });

    topology topology(
        input_layout("input", { ov::PartialShape{ ov::Dimension::dynamic(), 2, 2, 2 }, data_types::f32, format::byxf }),
        data("weights", weights),
        data("biases", biases),
        deconvolution("deconv", input_info("input"), "weights", ov::Strides{ 2, 2 }),
        eltwise("bias_add", { input_info("deconv"), input_info("biases") }, eltwise_mode::sum),
        reorder("plane_output", input_info("bias_add"), format::bfyx, cldnn::data_types::f32)
    );

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);
    network.set_input_data("input", input);

    auto outputs = network.execute();

    auto output_prim = outputs.at("plane_output").get_memory();
    ASSERT_EQ(output_prim->get_layout().get_partial_shape(), (ov::PartialShape{ 1, 1, 4, 4 }));

    cldnn::mem_lock<float> output_ptr (output_prim, get_test_stream());

    std::vector<float> expected_output_vec = {
        -14.f, 5.f, 2.f, 1.25f,
        29.f, 14.f, 2.75f, 3.75f,
        -8.f, 4.f, -13.f, 5.5f,
        22.f, 13.f, 32.5f, 18.5f
    };

    ASSERT_EQ(output_ptr.size(), expected_output_vec.size());
    for (unsigned int i = 0; i < expected_output_vec.size(); i++)
    {
        ASSERT_FLOAT_EQ(expected_output_vec[i], output_ptr[i]);
    }
}

TYPED_TEST(deconvolution_basic, basic_wsiz2x2_in2x2x1x1_nopad_bfyx) {    //  Filter : 2x2
    //  Input  : 2x2
    //  Output : 3x3
    //
    //  Input:
    //  8  0.5
    //  6  9
    //
    //  Filter
    //  -2   0.5
    //   3.5 1.5
    //
    //  Bias
    //  2
    //
    //  Output:
    //  -14    5     2.25
    //   18    0.75  7.25
    //   23    42.5  15.5

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::yxfb, { 1, 1, 2, 2 } });
    auto weights = engine.allocate_memory({ data_types::f32, format::oiyx, { 1, 1, 2, 2 } });
    auto biases = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 1, 1, 1 } });

    set_values(input, { 8.f, 0.5f, 6.f, 9.f });
    set_values(weights, { -2.0f, 0.5f, 3.5f, 1.5f });
    set_values(biases, { 2.0f });

    topology topology(
        input_layout("input", input->get_layout()),
        reorder("reordered_input", input_info("input"), this->input_layout_format, data_types::f32),
        data("weights", weights),
        data("biases", biases),
        deconvolution("deconv", input_info("reordered_input"), { "weights" }, { "biases" }, { 1,1 }),
        reorder("plane_output", input_info("deconv"), format::bfyx, cldnn::data_types::f32)
    );

    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "plane_output");

    auto output_prim = outputs.begin()->second.get_memory();

    cldnn::mem_lock<float> output_ptr (output_prim, get_test_stream());

    std::vector<float> expected_output_vec = {
        -14.f, 5.f, 2.25f,
        18.f, 0.75f, 7.25f,
        23.f, 42.5f, 15.5f
    };

    for (unsigned int i = 0; i < expected_output_vec.size(); i++)
    {
        ASSERT_FLOAT_EQ(expected_output_vec[i], output_ptr[i]);
    }
}

TYPED_TEST(deconvolution_basic, basic_wsiz2x2_in2x2x1x1_pad1) {
    //  Filter : 2x2
    //  Input  : 2x2
    //  Output : 1x1
    //  Pad    : 1x1
    //
    //  Input:
    //  8  0.5
    //  6  9
    //
    //  Filter
    //  -2   0.5
    //   3.5 1.5
    //
    //  Bias
    //  2
    //
    //  Output:
    //  0.75

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::yxfb, { 1, 1, 2, 2 } });
    auto weights = engine.allocate_memory({ data_types::f32, format::oiyx, { 1, 1, 2, 2 } });
    auto biases = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 1, 1, 1 } });

    set_values(input, { 8.f, 0.5f, 6.f, 9.f });
    set_values(weights, { -2.0f, 0.5f, 3.5f, 1.5f });
    set_values(biases, { 2.0f });

    topology topology(
        input_layout("input", input->get_layout()),
        reorder("reordered_input", input_info("input"), this->input_layout_format, data_types::f32),
        data("weights", weights),
        data("biases", biases),
        deconvolution("deconv", input_info("reordered_input"), { "weights" }, { "biases" }, { 1, 1 }, { 1, 1}),
        reorder("plane_output", input_info("deconv"), format::bfyx, cldnn::data_types::f32)
    );

    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);

    auto outputs = network.execute();

    auto output_prim = outputs.at("plane_output").get_memory();

    cldnn::mem_lock<float> output_ptr (output_prim, get_test_stream());

    ASSERT_FLOAT_EQ(0.75f, output_ptr[0]);
}

TYPED_TEST(deconvolution_basic, basic_wsiz2x2_in2x2x1x1_stride2_nopad) {
    //  Filter : 2x2
    //  Input  : 2x2
    //  Output : 1x1
    //  Stride : 2x2
    //
    //  Input:
    //  8  0.5
    //  6  9
    //
    //  Filter
    //  -2   0.5
    //   3.5 1.5
    //
    //  Bias
    //  1
    //
    //  Output:
    //  0.75

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::yxfb, { 1, 1, 2, 2 } });
    auto weights = engine.allocate_memory({ data_types::f32, format::oiyx, { 1, 1, 2, 2 } });
    auto biases = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 1, 1, 1 } });

    set_values(input, { 8.f, 0.5f, 6.f, 9.f });
    set_values(weights, { -2.0f, 0.5f, 3.5f, 1.5f });
    set_values(biases, { 1.0f });

    topology topology(
        input_layout("input", input->get_layout()),
        reorder("reordered_input", input_info("input"), this->input_layout_format, data_types::f32),
        data("weights", weights),
        data("biases", biases),
        deconvolution("deconv", input_info("reordered_input"), { "weights" }, { "biases" }, { 2,2 }),
        reorder("plane_output", input_info("deconv"), format::bfyx, cldnn::data_types::f32)
    );

    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);

    auto outputs = network.execute();

    auto output_prim = outputs.at("plane_output").get_memory();

    cldnn::mem_lock<float> output_ptr (output_prim, get_test_stream());

    std::vector<float> expected_output_vec = {
        -15.f, 5.f, 0.f, 1.25f,
        29.f, 13.f, 2.75f, 1.75,
        -11.f, 4.f, -17.f, 5.5f,
        22.f, 10.f, 32.5f, 14.5f
    };

    for (unsigned int i = 0; i < expected_output_vec.size(); i++)
    {
        ASSERT_FLOAT_EQ(expected_output_vec[i], output_ptr[i]);
    }
}

TYPED_TEST(deconvolution_basic, basic_wsiz2x2_in2x2x1x1_stride4_pad2) {
    //  Filter : 3x3
    //  Input  : 2x2
    //  Output : 1x1
    //  Stride : 4x4
    //  Pad    : 2x2
    //
    //  Input:
    //  8  0.5
    //  6  9
    //
    //  Filter
    //  -2   0.5   1
    //   3.5 1.5   2
    //   3   4     5
    //
    //  Bias
    //  0
    //
    //  Output:
    //  40   0    1.5
    //  0    0    0
    //  6    0   -18

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::yxfb, { 1, 1, 2, 2 } });
    auto weights = engine.allocate_memory({ data_types::f32, format::oiyx, { 1, 1, 3, 3 } });
    auto biases = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 1, 1, 1 } });

    set_values(input, { 8.f, 0.5f, 6.f, 9.f });
    set_values(weights, { -2.0f, 0.5f, 1.f, 3.5f, 1.5f, 2.f, 3.f, 4.f, 5.f });
    set_values(biases, { 0.0f });

    topology topology(
        input_layout("input", input->get_layout()),
        reorder("reordered_input", input_info("input"), this->input_layout_format, data_types::f32),
        data("weights", weights),
        data("biases", biases),
        deconvolution("deconv", input_info("reordered_input"), { "weights" }, { "biases" }, {4, 4 }, { 2, 2 }),
        reorder("plane_output", input_info("deconv"), format::bfyx, cldnn::data_types::f32)
    );

    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);

    auto outputs = network.execute();

    auto output_prim = outputs.at("plane_output").get_memory();

    cldnn::mem_lock<float> output_ptr (output_prim, get_test_stream());

    std::vector<float> expected_output_vec = {
        40.f, 0.f, 1.5f,
        0.f, 0.f, 0.f,
        6.f, 0.f, -18.f
    };

    for (unsigned int i = 0; i < expected_output_vec.size(); i++)
    {
        ASSERT_FLOAT_EQ(expected_output_vec[i], output_ptr[i]);
    }
}

TYPED_TEST(deconvolution_basic, basic_wsiz2x2_in2x2x1x2_stride2_pad1) {
    //  Filter : 2x2
    //  Input  : 2x2x1x2
    //  Output : 2x2x1x2
    //  Stride : 2x2
    //  Pad    : 1x1
    //
    //  Input:
    //  8  0.5    1   3
    //  6  9      2   4
    //
    //  Filter
    //  -2   2
    //   7  -0.5
    //
    //  Bias
    //  1
    //
    //  Output:
    //  -3    4.5    0.5   22
    //   13  -17     5    -7

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::yxfb, { 2, 1, 2, 2 } });
    auto weights = engine.allocate_memory({ data_types::f32, format::oiyx, { 1, 1, 2, 2 } });
    auto biases = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 1, 1, 1 } });

    set_values(input, { 8.f, 1.f, 0.5f, 3.f, 6.f, 2.f, 9.f, 4.f });
    set_values(weights, { -2.f, 2.f, 7.f, -0.5f });
    set_values(biases, { 1.0f });

    topology topology(
        input_layout("input", input->get_layout()),
        reorder("reordered_input", input_info("input"), this->input_layout_format, data_types::f32),
        data("weights", weights),
        data("biases", biases),
        deconvolution("deconv", input_info("reordered_input"), { "weights" }, { "biases" }, { 2, 2 }, { 1, 1 }),
        reorder("plane_output", input_info("deconv"), format::yxfb, cldnn::data_types::f32)
    );

    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);

    auto outputs = network.execute();

    auto output_prim = outputs.at("plane_output").get_memory();

    cldnn::mem_lock<float> output_ptr (output_prim, get_test_stream());

    std::vector<float> expected_output_vec = {
        -3.f, 0.5f, 4.5f, 22.f,
        13.f, 5.f, -17.f, -7.f
    };

    for (unsigned int i = 0; i < expected_output_vec.size(); i++)
    {
        ASSERT_FLOAT_EQ(expected_output_vec[i], output_ptr[i]);
    }
}

TYPED_TEST(deconvolution_basic, basic_wsiz2x2x2_in2x2x1x1_stride2_pad1) {
    //  Filter : 2x2
    //  Input  : 2x2x1x1
    //  Output : 2x2x1x1
    //  Stride : 2x2
    //  Pad    : 1x1
    //
    //  Input:
    //  8  0.5
    //  6  9
    //
    //  Filter
    //  f0:-2   2
    //  f0: 7  -0.5
    //  f1:-2   2
    //  f1: 7  -0.5
    //
    //  Bias
    //  1  5
    //
    //  Output:
    //  f0: -3   4.5
    //  f0: 13   -17
    //  f1: 1    8.5
    //  f1: 17 - 13

    auto& engine = get_test_engine();
    ov::intel_gpu::ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));

    auto input = engine.allocate_memory({ data_types::f32, format::yxfb, { 1, 1, 2, 2 } });
    auto weights = engine.allocate_memory({ data_types::f32, format::yxio, { 2, 1, 2, 2 } });
    auto biases = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 2, 1, 1 } });

    set_values(input, { 8.f, 0.5f, 6.f, 9.f });
    set_values(weights, { -2.f, -2.f, 2.f, 2.f, 7.f, 7.f, -0.5f, -0.5f });
    set_values(biases, { 1.0f, 5.0f });

    topology topology(
        input_layout("input", input->get_layout()),
        reorder("reordered_input", input_info("input"), this->input_layout_format, data_types::f32),
        data("weights", weights),
        data("biases", biases),
        deconvolution("deconv", input_info("reordered_input"), { "weights" }, { "biases" }, { 2, 2 }, { 1, 1 }),
        reorder("plane_output", input_info("deconv"), format::yxfb, cldnn::data_types::f32)
    );

    network network(engine, topology, config);
    network.set_input_data("input", input);

    auto outputs = network.execute();

    auto output_prim = outputs.at("plane_output").get_memory();

    cldnn::mem_lock<float> output_ptr (output_prim, get_test_stream());

    std::vector<float> expected_output_vec = {
        -3.f, 1.f, 4.5f, 8.5f,
        13.f, 17.f, -17.f, -13.f
    };

    for (unsigned int i = 0; i < expected_output_vec.size(); i++)
    {
        ASSERT_FLOAT_EQ(expected_output_vec[i], output_ptr[i]);
    }
}

TYPED_TEST(deconvolution_basic, basic_wsiz2x2_in2x2x1x2_bfyx_stride2_pad1) {
    //  Filter : 2x2
    //  Input  : 2x2x1x2
    //  Output : 2x2x1x2
    //  Stride : 2x2
    //  Pad    : 1x1
    //
    //  Input:
    //  8  0.5    1   3
    //  6  9      2   4
    //
    //  Filter
    //  -2   2
    //   7  -0.5
    //
    //  Bias
    //  1
    //
    //  Output:
    //  -3    4.5    0.5   22
    //   13  -17     5    -7

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 1, 2, 2 } });
    auto weights = engine.allocate_memory({ data_types::f32, format::oiyx, { 1, 1, 2, 2 } });
    auto biases = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 1, 1, 1 } });

    set_values(input, { 8.f, 0.5f, 6.f, 9.f, 1.f, 3.f, 2.f, 4.f });
    set_values(weights, { -2.f, 2.f, 7.f, -0.5f });
    set_values(biases, { 1.0f });

    topology topology(
        input_layout("input", input->get_layout()),
        reorder("reordered_input", input_info("input"), this->input_layout_format, data_types::f32),
        data("weights", weights),
        data("biases", biases),
        deconvolution("deconv", input_info("reordered_input"), { "weights" }, { "biases" }, { 2, 2 }, { 1, 1 }),
        reorder("plane_output", input_info("deconv"), format::bfyx, cldnn::data_types::f32)
    );

    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);

    auto outputs = network.execute();

    auto output_prim = outputs.at("plane_output").get_memory();

    cldnn::mem_lock<float> output_ptr (output_prim, get_test_stream());

    std::vector<float> expected_output_vec = {
        -3.f, 4.5f, 13.f, -17.f,
        .5f, 22.f, 5.f, -7.f
    };

    for (unsigned int i = 0; i < expected_output_vec.size(); i++)
    {
        ASSERT_FLOAT_EQ(expected_output_vec[i], output_ptr[i]);
    }
}

TEST(deconvolution_f32_fw_gpu, basic_wsiz2x2_in2x2x1x2_bfyx_stride2_pad1_input_padding) {
    //  Filter : 2x2
    //  Input  : 2x2x1x2
    //  Output : 2x2x1x2
    //  Stride : 2x2
    //  Out Padding   : 1x1
    //  Input Padding : 2x1 (with reorder)
    //
    //  Input:
    //  8  0.5    1   3
    //  6  9      2   4
    //
    //  Filter
    //  -2   2
    //   7  -0.5
    //
    //  Bias
    //  1
    //
    //  Output:
    //  -3    4.5    0.5   22
    //   13  -17     5    -7

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::bfyx,{ 2, 1, 2, 2 } });
    auto weights = engine.allocate_memory({ data_types::f32, format::oiyx,{ 1, 1, 2, 2 } });
    auto biases = engine.allocate_memory({ data_types::f32, format::bfyx,{ 1, 1, 1, 1 } });

    set_values(input, { 8.f, 0.5f, 6.f, 9.f, 1.f, 3.f, 2.f, 4.f });
    set_values(weights, { -2.f, 2.f, 7.f, -0.5f });
    set_values(biases, { 1.0f });

    topology topology(
        input_layout("input", input->get_layout()),
        reorder("reorder", input_info("input"), input->get_layout().with_padding(padding{ { 0, 0, 1, 2 }, 0 })),
        data("weights", weights),
        data("biases", biases),
        deconvolution("deconv", input_info("reorder"), { "weights" }, { "biases" }, { 2, 2 }, { 1, 1 })
    );

    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "deconv");

    auto output_prim = outputs.begin()->second.get_memory();

    cldnn::mem_lock<float> output_ptr (output_prim, get_test_stream());

    std::vector<float> expected_output_vec = {
        -3.f, 4.5f, 13.f, -17.f,
        .5f, 22.f, 5.f, -7.f
    };

    for (unsigned int i = 0; i < expected_output_vec.size(); i++)
    {
        ASSERT_FLOAT_EQ(expected_output_vec[i], output_ptr[i]);
    }
}

TEST(deconvolution_f32_fw_gpu, basic_wsiz2x2x2_in2x2x1x1_stride2_pad1_input_padding) {
    //  Filter : 2x2
    //  Input  : 2x2x1x1
    //  Output : 2x2x1x1
    //  Stride : 2x2
    //  Out Padding   : 1x1
    //  Input Padding : 2x1 (with reorder)
    //
    //  Input:
    //  8  0.5
    //  6  9
    //
    //  Filter
    //  f0:-2   2
    //  f0: 7  -0.5
    //  f1:-2   2
    //  f1: 7  -0.5
    //
    //  Bias
    //  1  5
    //
    //  Output:
    //  f0: -3   4.5
    //  f0: 13   -17
    //  f1: 1    8.5
    //  f1: 17 - 13

    auto& engine = get_test_engine();
    ov::intel_gpu::ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));

    auto input = engine.allocate_memory({ data_types::f32, format::yxfb,{ 1, 1, 2, 2 } });
    auto weights = engine.allocate_memory({ data_types::f32, format::yxio,{ 2, 1, 2, 2 } });
    auto biases = engine.allocate_memory({ data_types::f32, format::bfyx,{ 1, 2, 1, 1 } });

    set_values(input, { 8.f, 0.5f, 6.f, 9.f });
    set_values(weights, { -2.f, -2.f, 2.f, 2.f, 7.f, 7.f, -0.5f, -0.5f });
    set_values(biases, { 1.0f, 5.0f });

    topology topology(
        input_layout("input", input->get_layout()),
        reorder("reorder", input_info("input"), input->get_layout().with_padding(padding{ { 0, 0, 1, 2 }, 0 })),
        data("weights", weights),
        data("biases", biases),
        deconvolution("deconv", input_info("reorder"), { "weights" }, { "biases" }, { 2, 2 }, { 1, 1 })
    );

    network network(engine, topology, config);
    network.set_input_data("input", input);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "deconv");

    auto output_prim = outputs.begin()->second.get_memory();

    cldnn::mem_lock<float> output_ptr (output_prim, get_test_stream());

    std::vector<float> expected_output_vec = {
        -3.f, 1.f, 4.5f, 8.5f,
        13.f, 17.f, -17.f, -13.f
    };

    for (unsigned int i = 0; i < expected_output_vec.size(); i++)
    {
        ASSERT_FLOAT_EQ(expected_output_vec[i], output_ptr[i]);
    }
}

TYPED_TEST(deconvolution_basic, basic_wsiz2x2_in2x2x1x2_bfyx_yxfb_stride2_pad1) {
    //  Filter : 2x2
    //  Input  : 2x2x1x2
    //  Output : 2x2x1x2
    //  Stride : 2x2
    //  Pad    : 1x1
    //
    //  Input:
    //  8  0.5    1   3
    //  6  9      2   4
    //
    //  Filter
    //  -2   2
    //   7  -0.5
    //
    //  Bias
    //  1
    //
    //  Output:
    //  -3    4.5    0.5   22
    //   13  -17     5    -7

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 1, 2, 2 } });
    auto weights = engine.allocate_memory({ data_types::f32, format::oiyx, { 1, 1, 2, 2 } });
    auto biases = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 1, 1, 1 } });

    set_values(input, { 8.f, 0.5f, 6.f, 9.f, 1.f, 3.f, 2.f, 4.f });
    set_values(weights, { -2.f, 2.f, 7.f, -0.5f });
    set_values(biases, { 1.0f });

    topology topology(
        input_layout("input", input->get_layout()),
        reorder("reordered_input", input_info("input"), this->input_layout_format, data_types::f32),
        data("weights", weights),
        data("biases", biases),
        deconvolution("deconv", input_info("reordered_input"), { "weights" }, { "biases" }, { 2, 2 }, { 1, 1 }),
        reorder("plane_output", input_info("deconv"), format::bfyx, cldnn::data_types::f32)
    );

    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);

    auto outputs = network.execute();


    auto output_prim = outputs.at("plane_output").get_memory();

    cldnn::mem_lock<float> output_ptr (output_prim, get_test_stream());

    std::vector<float> expected_output_vec = {
        -3.f, 4.5f, 13.f, -17.f,
        .5f, 22.f, 5.f, -7.f
    };

    for (unsigned int i = 0; i < expected_output_vec.size(); i++)
    {
        ASSERT_FLOAT_EQ(expected_output_vec[i], output_ptr[i]);
    }
}

TYPED_TEST(deconvolution_basic, basic_f16_wsiz2x2_in2x2x1x2_bfyx_yxfb_stride2_pad1) {
    //  Filter : 2x2
    //  Input  : 2x2x1x2
    //  Output : 2x2x1x2
    //  Stride : 2x2
    //  Pad    : 1x1
    //
    //  Input:
    //  8  0.5    1   3
    //  6  9      2   4
    //
    //  Filter
    //  -2   2
    //   7  -0.5
    //
    //  Bias
    //  1
    //
    //  Output:
    //  -3    4.5    0.5   22
    //   13  -17     5    -7

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f16, format::bfyx,{ 2, 1, 2, 2 } });
    auto weights = engine.allocate_memory({ data_types::f32, format::oiyx,{ 1, 1, 2, 2 } });
    auto biases = engine.allocate_memory({ data_types::f32, format::bfyx,{ 1, 1, 1, 1 } });

    ov::intel_gpu::ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));

    set_values(input, { ov::float16(8.f), ov::float16(0.5f),
                        ov::float16(6.f), ov::float16(9.f),

                        ov::float16(1.f), ov::float16(3.f),
                        ov::float16(2.f), ov::float16(4.f) });
    set_values(weights, { -2.f, 2.f,
                          7.f, -0.5f});
    set_values(biases, { 1.0f });

    topology topology(
        input_layout("input", input->get_layout()),
        reorder("reordered_input", input_info("input"), this->input_layout_format, data_types::f16),
        data("weights", weights),
        data("biases", biases),
        deconvolution("deconv", input_info("reordered_input"), { "weights" }, { "biases" }, { 2, 2 }, { 1, 1 }),
        reorder("plane_output", input_info("deconv"), format::bfyx, cldnn::data_types::f16)
    );

    network network(engine, topology, config);
    network.set_input_data("input", input);

    auto outputs = network.execute();

    auto output_prim = outputs.at("plane_output").get_memory();

    cldnn::mem_lock<uint16_t> output_ptr (output_prim, get_test_stream());

    std::vector<float> expected_output_vec = {
        -3.f, 4.5f, 13.f, -17.f,
        .5f, 22.f, 5.f, -7.f
    };

    for (unsigned int i = 0; i < expected_output_vec.size(); i++)
    {
        ASSERT_FLOAT_EQ(expected_output_vec[i], half_to_float(output_ptr[i]));
    }
}

TYPED_TEST(deconvolution_basic, basic_wsiz2x2_in1x2x2x2_bfyx_stride2_pad1_split2) {
    //  Filter : 2x2x2x2
    //  Input  : 2x2x1x2
    //  Output : 2x2x1x2
    //  Stride : 2x2
    //  Pad    : 1x1
    //
    //  Input:
    //  8  0.5    1   3
    //  6  9      2   4
    //
    //  Filter1
    //  -2   2
    //   7  -0.5
    //
    //  Bias
    //  1
    //
    //  Filter2
    //  -4   1
    //  -9  -7
    //
    //  Bias
    //  -1
    //
    //  Output:
    //  -3    4.5    -8   -28
    //   13  -17     1    -17

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::bfyx,{ 1, 2, 2, 2 } });
    auto weights = engine.allocate_memory({ data_types::f32, format::goiyx, tensor(group(2), batch(1), feature(1), spatial(2, 2)) });
    auto biases = engine.allocate_memory({ data_types::f32, format::bfyx,{ 1, 2, 1, 1 } });

    set_values(input, { 8.f, 0.5f, 6.f, 9.f, 1.f, 3.f, 2.f, 4.f });
    set_values(weights, { -2.f, 2.f, 7.f, -0.5f, -4.f, 1.f, -9.f, -7.f });
    set_values(biases, { 1.0f, -1.0f });

    topology topology(
        input_layout("input", input->get_layout()),
        reorder("reordered_input", input_info("input"), this->input_layout_format, data_types::f32),
        data("weights", weights),
        data("biases", biases),
        deconvolution("deconv", input_info("reordered_input"), { "weights" }, { "biases" }, 2, { 2, 2 }, { 1, 1 }),
        reorder("plane_output", input_info("deconv"), format::bfyx, cldnn::data_types::f32)
    );

    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);

    auto outputs = network.execute();

    auto output_prim = outputs.at("plane_output").get_memory();

    cldnn::mem_lock<float> output_ptr (output_prim, get_test_stream());

    std::vector<float> expected_output_vec = {
        -3.f, 4.5f, 13.f, -17.f,
        -8.f, -28.f, 1.f, -17.f
    };

    for (unsigned int i = 0; i < expected_output_vec.size(); i++)
    {
        ASSERT_FLOAT_EQ(expected_output_vec[i], output_ptr[i]);
    }
}

TYPED_TEST(deconvolution_basic, basic_wsiz2x2_in1x2x2x2_bfyx_stride2_pad1_group2) {
    //  data is similar as in basic_wsiz2x2_in1x2x2x2_bfyx_stride2_pad1_split2

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::bfyx,{ 1, 2, 2, 2 } });
    auto weights = engine.allocate_memory({ data_types::f32, format::goiyx, tensor(group(2), batch(1), feature(1), spatial(2, 2)) });
    auto biases = engine.allocate_memory({ data_types::f32, format::bfyx,{ 1, 2, 1, 1 } });

    set_values(input, { 8.f, 0.5f, 6.f, 9.f, 1.f, 3.f, 2.f, 4.f });
    set_values(weights, {
        -2.f, 2.f, 7.f, -0.5f,
        -4.f, 1.f, -9.f, -7.f
    });
    set_values(biases, { 1.0f, -1.0f });

    topology topology(
        input_layout("input", input->get_layout()),
        reorder("reordered_input", input_info("input"), this->input_layout_format, data_types::f32),
        data("weights", weights),
        data("biases", biases),
        deconvolution("deconv", input_info("reordered_input"), { "weights" }, { "biases" }, 2, { 2, 2 }, { 1, 1 }),
        reorder("plane_output", input_info("deconv"), format::bfyx, cldnn::data_types::f32)
    );

    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);

    auto outputs = network.execute();

    auto output_prim = outputs.begin()->second.get_memory();

    cldnn::mem_lock<float> output_ptr (output_prim, get_test_stream());

    std::vector<float> expected_output_vec = {
        -3.f, 4.5f, 13.f, -17.f,
        -8.f, -28.f, 1.f, -17.f
    };

    for (unsigned int i = 0; i < expected_output_vec.size(); i++)
    {
        ASSERT_FLOAT_EQ(expected_output_vec[i], output_ptr[i]);
    }
}

TYPED_TEST(deconvolution_basic, basic_wsiz2x2_in1x2x2x2_bfyx_stride2_pad1_group16) {
    //  Test for depthwise separable optimization, there are 16 joined weights and biases (group 16)
    //  data is similar as in basic_wsiz2x2_in1x2x2x2_bfyx_stride2_pad1_split2_depthwise_sep_opt

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::bfyx,{ 1, 16, 2, 2 } });
    set_values(input,
    { 8.f, 0.5f, 6.f, 9.f, 1.f, 3.f, 2.f, 4.f,
        8.f, 0.5f, 6.f, 9.f, 1.f, 3.f, 2.f, 4.f,
        8.f, 0.5f, 6.f, 9.f, 1.f, 3.f, 2.f, 4.f,
        8.f, 0.5f, 6.f, 9.f, 1.f, 3.f, 2.f, 4.f,
        8.f, 0.5f, 6.f, 9.f, 1.f, 3.f, 2.f, 4.f,
        8.f, 0.5f, 6.f, 9.f, 1.f, 3.f, 2.f, 4.f,
        8.f, 0.5f, 6.f, 9.f, 1.f, 3.f, 2.f, 4.f,
        8.f, 0.5f, 6.f, 9.f, 1.f, 3.f, 2.f, 4.f
    });

    topology topology(input_layout("input", input->get_layout()));

    std::vector<primitive_id> weights_vec;
    std::vector<primitive_id> bias_vec;

    auto weights = engine.allocate_memory({ data_types::f32, format::goiyx, tensor(group(16), batch(1), feature(1), spatial(2, 2)) });
    auto biases = engine.allocate_memory({ data_types::f32, format::bfyx,{ 1, 16, 1, 1 } });

    set_values(weights,
        {
            -2.f, 2.f, 7.f, -0.5f,
            -4.f, 1.f, -9.f, -7.f,
            -2.f, 2.f, 7.f, -0.5f,
            -4.f, 1.f, -9.f, -7.f,
            -2.f, 2.f, 7.f, -0.5f,
            -4.f, 1.f, -9.f, -7.f,
            -2.f, 2.f, 7.f, -0.5f,
            -4.f, 1.f, -9.f, -7.f,
            -2.f, 2.f, 7.f, -0.5f,
            -4.f, 1.f, -9.f, -7.f,
            -2.f, 2.f, 7.f, -0.5f,
            -4.f, 1.f, -9.f, -7.f,
            -2.f, 2.f, 7.f, -0.5f,
            -4.f, 1.f, -9.f, -7.f,
            -2.f, 2.f, 7.f, -0.5f,
            -4.f, 1.f, -9.f, -7.f
        }
    );
    set_values(biases, { 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f });
    topology.add(
        data("weights", weights),
        data("bias", biases)
    );

    topology.add(
        reorder("reordered_input", input_info("input"), this->input_layout_format, data_types::f32),
        deconvolution("deconv", input_info("reordered_input"), { "weights" }, { "bias" }, 16, { 2, 2 }, { 1, 1 }),
        reorder("plane_output", input_info("deconv"), format::bfyx, cldnn::data_types::f32));

    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);

    auto outputs = network.execute();

    auto output_prim = outputs.at("plane_output").get_memory();

    cldnn::mem_lock<float> output_ptr (output_prim, get_test_stream());

    std::vector<float> expected_output_vec = {
        -3.f, 4.5f, 13.f, -17.f, -8.f, -28.f, 1.f, -17.f,
        -3.f, 4.5f, 13.f, -17.f, -8.f, -28.f, 1.f, -17.f,
        -3.f, 4.5f, 13.f, -17.f, -8.f, -28.f, 1.f, -17.f,
        -3.f, 4.5f, 13.f, -17.f, -8.f, -28.f, 1.f, -17.f,
        -3.f, 4.5f, 13.f, -17.f, -8.f, -28.f, 1.f, -17.f,
        -3.f, 4.5f, 13.f, -17.f, -8.f, -28.f, 1.f, -17.f,
        -3.f, 4.5f, 13.f, -17.f, -8.f, -28.f, 1.f, -17.f,
        -3.f, 4.5f, 13.f, -17.f, -8.f, -28.f, 1.f, -17.f,
    };

    for (unsigned int i = 0; i < expected_output_vec.size(); i++)
    {
        ASSERT_FLOAT_EQ(expected_output_vec[i], output_ptr[i]);
    }
}

TYPED_TEST(deconvolution_basic, basic_wsiz2x2_in1x2x2x2_bfyx_stride2_pad1_group16_ofm2) {
    //  Test for depthwise separable optimization, there are 16 joined weights and biases (group 16)
    //  data is similar as in basic_wsiz2x2_in1x2x2x2_bfyx_stride2_pad1_split2_depthwise_sep_opt_ofm2

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::bfyx,{ 1, 16, 2, 2 } });
    set_values(input,
    { 8.f, 0.5f, 6.f, 9.f, 1.f, 3.f, 2.f, 4.f,
        8.f, 0.5f, 6.f, 9.f, 1.f, 3.f, 2.f, 4.f,
        8.f, 0.5f, 6.f, 9.f, 1.f, 3.f, 2.f, 4.f,
        8.f, 0.5f, 6.f, 9.f, 1.f, 3.f, 2.f, 4.f,
        8.f, 0.5f, 6.f, 9.f, 1.f, 3.f, 2.f, 4.f,
        8.f, 0.5f, 6.f, 9.f, 1.f, 3.f, 2.f, 4.f,
        8.f, 0.5f, 6.f, 9.f, 1.f, 3.f, 2.f, 4.f,
        8.f, 0.5f, 6.f, 9.f, 1.f, 3.f, 2.f, 4.f
    });

    topology topology(input_layout("input", input->get_layout()));

    std::vector<primitive_id> weights_vec;
    std::vector<primitive_id> bias_vec;

    auto weights = engine.allocate_memory({ data_types::f32, format::goiyx, tensor(group(16), batch(2), feature(1), spatial(2, 2)) });
    auto biases = engine.allocate_memory({ data_types::f32, format::bfyx,{ 1, 32, 1, 1 } });

    set_values(weights,
        {
            -2.f, 2.f, 7.f, -0.5f, -2.f, 2.f, 7.f, -0.5f,
            -4.f, 1.f, -9.f, -7.f, -4.f, 1.f, -9.f, -7.f,
            -2.f, 2.f, 7.f, -0.5f, -2.f, 2.f, 7.f, -0.5f,
            -4.f, 1.f, -9.f, -7.f, -4.f, 1.f, -9.f, -7.f,
            -2.f, 2.f, 7.f, -0.5f, -2.f, 2.f, 7.f, -0.5f,
            -4.f, 1.f, -9.f, -7.f, -4.f, 1.f, -9.f, -7.f,
            -2.f, 2.f, 7.f, -0.5f, -2.f, 2.f, 7.f, -0.5f,
            -4.f, 1.f, -9.f, -7.f, -4.f, 1.f, -9.f, -7.f,
            -2.f, 2.f, 7.f, -0.5f, -2.f, 2.f, 7.f, -0.5f,
            -4.f, 1.f, -9.f, -7.f, -4.f, 1.f, -9.f, -7.f,
            -2.f, 2.f, 7.f, -0.5f, -2.f, 2.f, 7.f, -0.5f,
            -4.f, 1.f, -9.f, -7.f, -4.f, 1.f, -9.f, -7.f,
            -2.f, 2.f, 7.f, -0.5f, -2.f, 2.f, 7.f, -0.5f,
            -4.f, 1.f, -9.f, -7.f, -4.f, 1.f, -9.f, -7.f,
            -2.f, 2.f, 7.f, -0.5f, -2.f, 2.f, 7.f, -0.5f,
            -4.f, 1.f, -9.f, -7.f, -4.f, 1.f, -9.f, -7.f,
        }
    );

    set_values(biases,
        {
            1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f,
            1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f
        }
    );

    topology.add(
        data("weights", weights),
        data("bias", biases)
    );

    topology.add(
        reorder("reordered_input", input_info("input"), this->input_layout_format, data_types::f32),
        deconvolution("deconv", input_info("reordered_input"), { "weights" }, { "bias" }, 16, { 2, 2 }, { 1, 1 }),
        reorder("plane_output", input_info("deconv"), format::bfyx, cldnn::data_types::f32));

    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);

    auto outputs = network.execute();

    auto output_prim = outputs.at("plane_output").get_memory();

    cldnn::mem_lock<float> output_ptr (output_prim, get_test_stream());

    std::vector<float> expected_output_vec = {
        -3.f, 4.5f, 13.f, -17.f,-3.f, 4.5f, 13.f, -17.f, -8.f, -28.f, 1.f, -17.f, -8.f, -28.f, 1.f, -17.f,
        -3.f, 4.5f, 13.f, -17.f,-3.f, 4.5f, 13.f, -17.f, -8.f, -28.f, 1.f, -17.f, -8.f, -28.f, 1.f, -17.f,
        -3.f, 4.5f, 13.f, -17.f,-3.f, 4.5f, 13.f, -17.f, -8.f, -28.f, 1.f, -17.f, -8.f, -28.f, 1.f, -17.f,
        -3.f, 4.5f, 13.f, -17.f,-3.f, 4.5f, 13.f, -17.f, -8.f, -28.f, 1.f, -17.f, -8.f, -28.f, 1.f, -17.f,
        -3.f, 4.5f, 13.f, -17.f,-3.f, 4.5f, 13.f, -17.f, -8.f, -28.f, 1.f, -17.f, -8.f, -28.f, 1.f, -17.f,
        -3.f, 4.5f, 13.f, -17.f,-3.f, 4.5f, 13.f, -17.f, -8.f, -28.f, 1.f, -17.f, -8.f, -28.f, 1.f, -17.f,
        -3.f, 4.5f, 13.f, -17.f,-3.f, 4.5f, 13.f, -17.f, -8.f, -28.f, 1.f, -17.f, -8.f, -28.f, 1.f, -17.f,
        -3.f, 4.5f, 13.f, -17.f,-3.f, 4.5f, 13.f, -17.f, -8.f, -28.f, 1.f, -17.f, -8.f, -28.f, 1.f, -17.f,
    };

    for (unsigned int i = 0; i < expected_output_vec.size(); i++)
    {
        ASSERT_FLOAT_EQ(expected_output_vec[i], output_ptr[i]);
    }
}

TYPED_TEST(deconvolution_basic, basic_wsiz2x2_in1x6x1x1_bfyx_stride2_pad1_group2_ofm3) {
    //  data is similar as in basic_wsiz2x2_in1x6x1x1_bfyx_stride2_pad1_split2_ofm3

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::bfyx,{ 1, 4, 1, 1 } });
    auto weights = engine.allocate_memory({ data_types::f32, format::goiyx, tensor(group(2), batch(3), feature(2), spatial(1, 1)) });
    auto biases = engine.allocate_memory({ data_types::f32, format::bfyx,{ 1, 6, 1, 1 } });

    set_values(input, {
        1.5f, 0.5f, 2.0f, -1.0f
    });
    set_values(weights, {
        -2.0f, 1.0f, 1.0f, 3.0f, 0.5f, 8.0f,
        4.0f, -4.0f, 2.0f, 0.5f, -0.5f, 3.0f
    });
    set_values(biases, {
        1.0f, 5.0f, 3.0f,
        -1.0f, 2.5f, 2.0f
    });

    topology topology(
        input_layout("input", input->get_layout()),
        data("weights", weights),
        data("biases", biases),
        reorder("reordered_input", input_info("input"), this->input_layout_format, data_types::f32),
        deconvolution("deconv", input_info("reordered_input"), { "weights" }, { "biases" }, 2, { 1, 1 }, { 0, 0 }),
        reorder("plane_output", input_info("deconv"), format::bfyx, cldnn::data_types::f32)
    );

    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);

    auto outputs = network.execute();

    auto output_prim = outputs.at("plane_output").get_memory();

    cldnn::mem_lock<float> output_ptr (output_prim, get_test_stream());

    std::vector<float> expected_output_vec = {
        -1.5f, 8.0f, 7.75f, 11.0f, 6.0f, -2.0f
    };
    for (unsigned int i = 0; i < expected_output_vec.size(); i++)
    {
        ASSERT_FLOAT_EQ(expected_output_vec[i], output_ptr[i]);
    }
}

template<typename  DeconvolutionInput>
class deconvolution_basic_3d : public deconvolution_basic<DeconvolutionInput> {

};

using deconvolution_3d_types = testing::Types<deconvolution_input<cldnn::format::bfzyx>,
                                           deconvolution_input<cldnn::format::b_fs_zyx_fsv32>,
                                           deconvolution_input<cldnn::format::b_fs_zyx_fsv16>,
                                           deconvolution_input<cldnn::format::bs_fs_zyx_bsv32_fsv16>,
                                           deconvolution_input<cldnn::format::bs_fs_zyx_bsv16_fsv16>,
                                           deconvolution_input<cldnn::format::bs_fs_zyx_bsv16_fsv32>,
                                           deconvolution_input<cldnn::format::bs_fs_zyx_bsv32_fsv32>>;

TYPED_TEST_SUITE(deconvolution_basic_3d, deconvolution_3d_types);

TYPED_TEST(deconvolution_basic_3d, basic3D_wsiz2x2x1_in1x1x2x2x1_nopad) {
    //  Filter : 2x2x1
    //  Input  : 2x2x1
    //  Output : 3x3x1
    //
    //  Input:
    //  8  0.5
    //  6  9
    //
    //  Filter
    //  -2   0.5
    //   3.5 1.5
    //
    //  Bias
    //  2
    //
    //  Output:
    //  -14    5     2.25
    //   18    0.75  7.25
    //   23    42.5  15.5

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::bfzyx,{ 1, 1, 2, 2, 1 } });
    auto weights = engine.allocate_memory({ data_types::f32, format::oizyx,{ 1, 1, 2, 2, 1 } });
    auto biases = engine.allocate_memory({ data_types::f32, format::bfzyx,{ 1, 1, 1, 1, 1 } });

    set_values(input, { 8.f, 0.5f, 6.f, 9.f });
    set_values(weights, { -2.0f, 0.5f, 3.5f, 1.5f });
    set_values(biases, { 2.0f });

    topology topology(
        input_layout("input", input->get_layout()),
        data("weights", weights),
        data("biases", biases),
        reorder("reordered_input", input_info("input"), this->input_layout_format, data_types::f32),
        deconvolution("deconv", input_info("reordered_input"), { "weights" }, { "biases" }, { 1,1,1 }, {0, 0, 0}),
        reorder("plane_output", input_info("deconv"), format::bfzyx, cldnn::data_types::f32)
    );

    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);

    auto outputs = network.execute();


    auto output_prim = outputs.at("plane_output").get_memory();

    cldnn::mem_lock<float> output_ptr (output_prim, get_test_stream());

    std::vector<float> expected_output_vec = {
        -14.f, 5.f, 2.25f,
        18.f, 0.75f, 7.25f,
        23.f, 42.5f, 15.5f
    };

    for (unsigned int i = 0; i < expected_output_vec.size(); i++)
    {
        ASSERT_FLOAT_EQ(expected_output_vec[i], output_ptr[i]);
    }
}

TYPED_TEST(deconvolution_basic_3d, basic3D_wsiz3x3x3_in1x1x4x4x4_nopad) {
    //  Filter : 3x3x3
    //  Input  : 3x3x3
    //  Output : 6x6x6
    //
    //  Input:
    //  1  1  1  1
    //  1  1  1  1
    //  1  1  1  1
    //  1  1  1  1
    //
    //  1  1  1  1
    //  1  1  1  1
    //  1  1  1  1
    //  1  1  1  1
    //
    //  1  1  1  1
    //  1  1  1  1
    //  1  1  1  1
    //  1  1  1  1
    //
    //  1  1  1  1
    //  1  1  1  1
    //  1  1  1  1
    //  1  1  1  1
    //
    //
    //  Filter
    //  1  1  1
    //  1  1  1
    //  1  1  1
    //
    //  1  1  1
    //  1  1  1
    //  1  1  1
    //
    //  1  1  1
    //  1  1  1
    //  1  1  1
    //
    //
    //  Output:
    //
    //  1  2  3  3  2  1
    //  2  4  6  6  4  2
    //  3  6  9  9  6  3
    //  3  6  9  9  6  3
    //  2  4  6  6  4  2
    //  1  2  3  3  2  1
    //
    //  2   4   6   6   4  2
    //  4   8  12  12   8  4
    //  6  12  18  18  12  6
    //  6  12  18  18  12  6
    //  4   8  12  12   8  4
    //  2   4   6   6   4  2
    //
    //  3   6   9   9   6  3
    //  6  12  18  18  12  6
    //  9  18  27  27  18  9
    //  9  18  27  27  18  9
    //  6  12  18  18  12  6
    //  3   6   9   9   6  3
    //
    //  3   6   9   9   6  3
    //  6  12  18  18  12  6
    //  9  18  27  27  18  9
    //  9  18  27  27  18  9
    //  6  12  18  18  12  6
    //  3   6   9   9   6  3
    //
    //  2   4   6   6   4  2
    //  4   8  12  12   8  4
    //  6  12  18  18  12  6
    //  6  12  18  18  12  6
    //  4   8  12  12   8  4
    //  2   4   6   6   4  2
    //
    //  1  2  3  3  2  1
    //  2  4  6  6  4  2
    //  3  6  9  9  6  3
    //  3  6  9  9  6  3
    //  2  4  6  6  4  2
    //  1  2  3  3  2  1
    //

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::bfzyx,{ 1, 1, 4, 4, 4 } });
    auto weights = engine.allocate_memory({ data_types::f32, format::oizyx,{ 1, 1, 3, 3, 3 } });

    set_values(input,
    {
        1.0f, 1.0f, 1.0f, 1.0f,
        1.0f, 1.0f, 1.0f, 1.0f,
        1.0f, 1.0f, 1.0f, 1.0f,
        1.0f, 1.0f, 1.0f, 1.0f,
        1.0f, 1.0f, 1.0f, 1.0f,
        1.0f, 1.0f, 1.0f, 1.0f,
        1.0f, 1.0f, 1.0f, 1.0f,
        1.0f, 1.0f, 1.0f, 1.0f,
        1.0f, 1.0f, 1.0f, 1.0f,
        1.0f, 1.0f, 1.0f, 1.0f,
        1.0f, 1.0f, 1.0f, 1.0f,
        1.0f, 1.0f, 1.0f, 1.0f,
        1.0f, 1.0f, 1.0f, 1.0f,
        1.0f, 1.0f, 1.0f, 1.0f,
        1.0f, 1.0f, 1.0f, 1.0f,
        1.0f, 1.0f, 1.0f, 1.0f
    });
    set_values(weights, {
        1.0f,  1.0f, 1.0f,
        1.0f,  1.0f, 1.0f,
        1.0f,  1.0f, 1.0f,
        1.0f,  1.0f, 1.0f,
        1.0f,  1.0f, 1.0f,
        1.0f,  1.0f, 1.0f,
        1.0f,  1.0f, 1.0f,
        1.0f,  1.0f, 1.0f,
        1.0f,  1.0f, 1.0f
    });

    topology topology(
        input_layout("input", input->get_layout()),
        data("weights", weights),
        reorder("reordered_input", input_info("input"), this->input_layout_format, data_types::f32),
        deconvolution("deconv", input_info("reordered_input"), "weights", ov::Strides{1, 1, 1}, {0, 0, 0}),
        reorder("plane_output", input_info("deconv"), format::bfzyx, cldnn::data_types::f32)
    );

    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);

    auto outputs = network.execute();

    auto output_prim = outputs.at("plane_output").get_memory();

    cldnn::mem_lock<float> output_ptr (output_prim, get_test_stream());

    std::vector<float> expected_output_vec = {
        1.0f, 2.0f, 3.0f, 3.0f, 2.0f, 1.0f,
        2.0f, 4.0f, 6.0f, 6.0f, 4.0f, 2.0f,
        3.0f, 6.0f, 9.0f, 9.0f, 6.0f, 3.0f,
        3.0f, 6.0f, 9.0f, 9.0f, 6.0f, 3.0f,
        2.0f, 4.0f, 6.0f, 6.0f, 4.0f, 2.0f,
        1.0f, 2.0f, 3.0f, 3.0f, 2.0f, 1.0f,

        2.0f, 4.0f, 6.0f, 6.0f, 4.0f, 2.0f,
        4.0f, 8.0f, 12.0f, 12.0f, 8.0f, 4.0f,
        6.0f, 12.0f, 18.0f, 18.0f, 12.0f, 6.0f,
        6.0f, 12.0f, 18.0f, 18.0f, 12.0f, 6.0f,
        4.0f, 8.0f, 12.0f, 12.0f, 8.0f, 4.0f,
        2.0f, 4.0f, 6.0f, 6.0f, 4.0f, 2.0f,

        3.0f, 6.0f, 9.0f, 9.0f, 6.0f, 3.0f,
        6.0f, 12.0f, 18.0f, 18.0f, 12.0f, 6.0f,
        9.0f, 18.0f, 27.0f, 27.0f, 18.0f, 9.0f,
        9.0f, 18.0f, 27.0f, 27.0f, 18.0f, 9.0f,
        6.0f, 12.0f, 18.0f, 18.0f, 12.0f, 6.0f,
        3.0f, 6.0f, 9.0f, 9.0f, 6.0f, 3.0f,

        3.0f, 6.0f, 9.0f, 9.0f, 6.0f, 3.0f,
        6.0f, 12.0f, 18.0f, 18.0f, 12.0f, 6.0f,
        9.0f, 18.0f, 27.0f, 27.0f, 18.0f, 9.0f,
        9.0f, 18.0f, 27.0f, 27.0f, 18.0f, 9.0f,
        6.0f, 12.0f, 18.0f, 18.0f, 12.0f, 6.0f,
        3.0f, 6.0f, 9.0f, 9.0f, 6.0f, 3.0f,

        2.0f, 4.0f, 6.0f, 6.0f, 4.0f, 2.0f,
        4.0f, 8.0f, 12.0f, 12.0f, 8.0f, 4.0f,
        6.0f, 12.0f, 18.0f, 18.0f, 12.0f, 6.0f,
        6.0f, 12.0f, 18.0f, 18.0f, 12.0f, 6.0f,
        4.0f, 8.0f, 12.0f, 12.0f, 8.0f, 4.0f,
        2.0f, 4.0f, 6.0f, 6.0f, 4.0f, 2.0f,

        1.0f, 2.0f, 3.0f, 3.0f, 2.0f, 1.0f,
        2.0f, 4.0f, 6.0f, 6.0f, 4.0f, 2.0f,
        3.0f, 6.0f, 9.0f, 9.0f, 6.0f, 3.0f,
        3.0f, 6.0f, 9.0f, 9.0f, 6.0f, 3.0f,
        2.0f, 4.0f, 6.0f, 6.0f, 4.0f, 2.0f,
        1.0f, 2.0f, 3.0f, 3.0f, 2.0f, 1.0f,
    };

    for (unsigned int i = 0; i < expected_output_vec.size(); i++)
    {
        ASSERT_FLOAT_EQ(expected_output_vec[i], output_ptr[i]);
    }
}

TYPED_TEST(deconvolution_basic_3d, basic3D_wsiz2x2x2_in1x1x2x2x2_stride2_nopad) {
    //  Filter : 2x2x2
    //  Input  : 2x2x2
    //  Output : 1x1
    //  Stride : 2x2x2
    //
    //  Input:
    //  8  0.5
    //  6  9
    //  8  0.5
    //  6  9
    //
    //  Filter
    //  -2   0.5
    //   3.5 1.5
    //  -2   0.5
    //   3.5 1.5
    //

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::bfzyx,{ 1, 1, 2, 2, 2 } });
    auto weights = engine.allocate_memory({ data_types::f32, format::oizyx,{ 1, 1, 2, 2, 2 } });

    set_values(input, { 8.f, 0.5f, 6.f, 9.f, 8.f, 0.5f, 6.f, 9.f });
    set_values(weights, { -2.0f, 0.5f, 3.5f, 1.5f, -2.0f, 0.5f, 3.5f, 1.5f });

    topology topology(
        input_layout("input", input->get_layout()),
        data("weights", weights),
        reorder("reordered_input", input_info("input"), this->input_layout_format, data_types::f32),
        deconvolution("deconv", input_info("reordered_input"), "weights", ov::Strides{ 2,2,2 }, {0, 0, 0}),
        reorder("plane_output", input_info("deconv"), format::bfzyx, cldnn::data_types::f32)
    );

    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);

    auto outputs = network.execute();

    auto output_prim = outputs.at("plane_output").get_memory();
    cldnn::mem_lock<float> output_ptr (output_prim, get_test_stream());

    std::vector<float> expected_output_vec = {
        -16.f, 4.f, -1.f, 0.25f,
        28.f, 12.f, 1.75f, 0.75f,
        -12.f, 3.f, -18.f, 4.5f,
        21.f, 9.f, 31.5f, 13.5f,
        -16.f, 4.f, -1.f, 0.25f,
        28.f, 12.f, 1.75f, 0.75f,
        -12.f, 3.f, -18.f, 4.5f,
        21.f, 9.f, 31.5f, 13.5f,
        -16.f, 4.f, -1.f, 0.25f,
        28.f, 12.f, 1.75f, 0.75f,
        -12.f, 3.f, -18.f, 4.5f,
        21.f, 9.f, 31.5f, 13.5f,
        -16.f, 4.f, -1.f, 0.25f,
        28.f, 12.f, 1.75f, 0.75f,
        -12.f, 3.f, -18.f, 4.5f,
        21.f, 9.f, 31.5f, 13.5f
    };

    for (unsigned int i = 0; i < expected_output_vec.size(); i++)
    {
        ASSERT_FLOAT_EQ(expected_output_vec[i], output_ptr[i]);
    }
}

TYPED_TEST(deconvolution_basic_3d, basic3D_wsiz2x2x2_in1x1x2x2x2_stride2_pad1) {
    //  Filter : 2x2x2
    //  Input  : 2x2x2
    //  Output : 1x1
    //  Stride : 2x2x2
    //
    //  Input:
    //  8  0.5
    //  6  9
    //  8  0.5
    //  6  9
    //
    //  Filter
    //  -2   0.5
    //   3.5 1.5
    //  -2   0.5
    //   3.5 1.5
    //
    //  Output:
    //  12 1.75
    //   3 -18
    //  12 1.75
    //   3 -18

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::bfzyx,{ 1, 1, 2, 2, 2 } });
    auto weights = engine.allocate_memory({ data_types::f32, format::oizyx,{ 1, 1, 2, 2, 2 } });

    set_values(input, { 8.f, 0.5f, 6.f, 9.f, 8.f, 0.5f, 6.f, 9.f });
    set_values(weights, { -2.0f, 0.5f, 3.5f, 1.5f, -2.0f, 0.5f, 3.5f, 1.5f });

    topology topology(
        input_layout("input", input->get_layout()),
        data("weights", weights),
        reorder("reordered_input", input_info("input"), this->input_layout_format, data_types::f32),
        deconvolution("deconv", input_info("reordered_input"), "weights", ov::Strides{ 2,2,2 }, { 1, 1, 1 }),
        reorder("plane_output", input_info("deconv"), format::bfzyx, cldnn::data_types::f32)
    );

    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);

    auto outputs = network.execute();

    auto output_prim = outputs.at("plane_output").get_memory();
    cldnn::mem_lock<float> output_ptr (output_prim, get_test_stream());

    std::vector<float> expected_output_vec = {
        12.f, 1.75f, 3.f, -18.f,
        12.f, 1.75f, 3.f, -18.f
    };

    for (unsigned int i = 0; i < expected_output_vec.size(); i++)
    {
        ASSERT_FLOAT_EQ(expected_output_vec[i], output_ptr[i]);
    }

}

TYPED_TEST(deconvolution_basic, basic_f16_k9x9_s2x2_pad4x4) {
    //  Filter : 1x32x9x9
    //  Input  : 1x32x16x16
    //  Stride : 2x2
    //  Pad    : 4x4
    tests::random_generator rg(GET_SUITE_NAME);
    auto& engine = get_test_engine();

    VVVVF<ov::float16> input_rnd = rg.generate_random_4d<ov::float16>(1, 32, 16, 16, -2, 2);
    VF<ov::float16> input_rnd_vec = flatten_4d<ov::float16>(format::bfyx, input_rnd);
    VVVVF<ov::float16> filter_rnd = rg.generate_random_4d<ov::float16>(1, 32, 9, 9, -1, 1);
    VF<ov::float16> filter_rnd_vec = flatten_4d<ov::float16>(format::bfyx, filter_rnd);
    VF<ov::float16> bias_rnd = rg.generate_random_1d<ov::float16>(1, -1, 1);
    VF<float> filter_rnd_f32_vec, bias_f32_rnd;

    for (unsigned int i = 0; i < filter_rnd_vec.size(); i++)
        filter_rnd_f32_vec.push_back(float(filter_rnd_vec[i]));

    for (unsigned int i = 0; i < bias_rnd.size(); i++)
        bias_f32_rnd.push_back(float(bias_rnd[i]));

    auto input = engine.allocate_memory({ data_types::f16, format::bfyx, { 1, 32, 16, 16 } });
    auto weights = engine.allocate_memory({ data_types::f16, format::oiyx, { 1, 32, 9, 9 } });
    auto biases = engine.allocate_memory({ data_types::f16, format::bfyx, { 1, 1, 1, 1 } });
    auto weights_f32 = engine.allocate_memory({ data_types::f32, format::oiyx, { 1, 32, 9, 9 } });
    auto biases_f32 = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 1, 1, 1 } });

    set_values(input, input_rnd_vec);
    set_values(weights, filter_rnd_vec);
    set_values(biases, bias_rnd);
    set_values(weights_f32, filter_rnd_f32_vec);
    set_values(biases_f32, bias_f32_rnd);

    topology topology_ref(
        input_layout("input", input->get_layout()),
        reorder("reordered_input", input_info("input"), this->input_layout_format, data_types::f16),
        data("weights", weights),
        data("biases", biases),
        deconvolution("deconv", input_info("reordered_input"), { "weights" }, { "biases" }, { 2, 2 }, { 4, 4 }, { 1, 1 }, tensor{ 1, 1, 32, 32 }),
        reorder("plane_output", input_info("deconv"), format::bfyx, cldnn::data_types::f16)
    );

    network network_ref(engine, topology_ref, get_test_default_config(engine));
    network_ref.set_input_data("input", input);

    auto outputs_ref = network_ref.execute();
    auto output_ref_prim = outputs_ref.at("plane_output").get_memory();
    cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ref_ptr(output_ref_prim, get_test_stream());

    std::vector<ov::float16> output_vec_ref;
    for (unsigned int i = 0; i < output_ref_prim->get_layout().count(); i++) {
        output_vec_ref.push_back(output_ref_ptr[i]);
    }

    topology topology_act(
        input_layout("input_act", input->get_layout()),
        data("weights_f32", weights_f32),
        data("biases_f32", biases_f32),
        deconvolution("deconv_act", input_info("input_act"), { "weights_f32" }, { "biases_f32" }, { 2, 2 }, { 4, 4 }),
        reorder("out", input_info("deconv_act"), format::bfyx, data_types::f16)
    );

    ov::intel_gpu::ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network_act(engine, topology_act, config);
    network_act.set_input_data("input_act", input);

    auto outputs_act = network_act.execute();
    ASSERT_EQ(outputs_act.size(), size_t(1));
    ASSERT_EQ(outputs_act.begin()->first, "out");
    auto output_act_prim = outputs_act.begin()->second.get_memory();
    cldnn::mem_lock<ov::float16, mem_lock_type::read> output_act_ptr(output_act_prim, get_test_stream());

    std::vector<float> output_vec;
    for (unsigned int i = 0; i < output_act_prim->get_layout().count(); i++) {
        float x = float_round(output_act_ptr[i]), y = float_round(output_vec_ref[i]);
        ASSERT_NEAR(x, y, 1e-0f);
    }
}

TEST(deconvolution_f32_fw_gpu, basic_wsiz2x2_in2x2x1x2_b_fs_yx_fsv16_stride2_pad1) {
    //  Filter : 2x2
    //  Input  : 2x2x1x2
    //  Output : 2x2x1x2
    //  Stride : 2x2
    //  Pad    : 1x1
    //
    //  Input:
    //  8  0.5    1   3
    //  6  9      2   4
    //
    //  Filter
    //  -2   2
    //   7  -0.5
    //
    //  Bias
    //  1
    //
    //  Output:
    //  -3    4.5    0.5   22
    //   13  -17     5    -7

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 1, 2, 2 } });
    auto weights = engine.allocate_memory({ data_types::f32, format::yxio, { 1, 1, 2, 2 } });
    auto biases = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 1, 1, 1 } });

    set_values(input, { 8.f, 0.5f, 6.f, 9.f, 1.f, 3.f, 2.f, 4.f });
    set_values(weights, { -2.f, 2.f, 7.f, -0.5f });
    set_values(biases, { 1.0f });

    topology topology(
            input_layout("input", input->get_layout()),
            data("weights", weights),
            data("biases", biases),
            deconvolution("deconv", input_info("input"), { "weights" }, { "biases" }, { 2, 2 }, { 1, 1 }),
            reorder("out", input_info("deconv"), format::bfyx, data_types::f32)
    );

    ov::intel_gpu::ExecutionConfig config = get_test_default_config(engine);
    ov::intel_gpu::ImplementationDesc impl = { format::b_fs_yx_fsv16, "" };
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"deconv", impl} }));

    network network(engine, topology, config);
    network.set_input_data("input", input);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "out");

    auto output_prim = outputs.begin()->second.get_memory();

    cldnn::mem_lock<float> output_ptr (output_prim, get_test_stream());

    std::vector<float> expected_output_vec = {
            -3.f, 4.5f, 13.f, -17.f,
            .5f, 22.f, 5.f, -7.f
    };

    for (unsigned int i = 0; i < expected_output_vec.size(); i++) {
        ASSERT_FLOAT_EQ(expected_output_vec[i], output_ptr[i]);
    }
}

TEST(deconvolution_f16_fw_gpu, basic_wsiz2x2_in2x2x1x2_b_fs_yx_fsv16_stride2_pad1) {
    //  Filter : 2x2
    //  Input  : 2x2x1x2
    //  Output : 2x2x1x2
    //  Stride : 2x2
    //  Pad    : 1x1
    //
    //  Input:
    //  8  0.5    1   3
    //  6  9      2   4
    //
    //  Filter
    //  -2   2
    //   7  -0.5
    //
    //  Bias
    //  1
    //
    //  Output:
    //  -3    4.5    0.5   22
    //   13  -17     5    -7

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f16, format::bfyx,{ 2, 1, 2, 2 } });
    auto weights = engine.allocate_memory({ data_types::f16, format::oiyx,{ 1, 1, 2, 2 } });
    auto biases = engine.allocate_memory({ data_types::f16, format::bfyx,{ 1, 1, 1, 1 } });

    set_values(input, { ov::float16(8.f), ov::float16(0.5f),
                        ov::float16(6.f), ov::float16(9.f),

                        ov::float16(1.f), ov::float16(3.f),
                        ov::float16(2.f), ov::float16(4.f) });
    set_values(weights, { ov::float16(-2.f), ov::float16(2.f),
                          ov::float16(7.f), ov::float16(-0.5f)});
    set_values(biases, { ov::float16(1.0f) });

    topology topology(
            input_layout("input", input->get_layout()),
            data("weights", weights),
            data("biases", biases),
            deconvolution("deconv", input_info("input"), { "weights" }, { "biases" }, { 2, 2 }, { 1, 1 }),
            reorder("out", input_info("deconv"), format::bfyx, data_types::f16)
    );

    ov::intel_gpu::ExecutionConfig config = get_test_default_config(engine);
    ov::intel_gpu::ImplementationDesc impl = { format::b_fs_yx_fsv16, "" };
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"deconv", impl} }));

    network network(engine, topology, config);
    network.set_input_data("input", input);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "out");

    auto output_prim = outputs.begin()->second.get_memory();

    cldnn::mem_lock<uint16_t> output_ptr (output_prim, get_test_stream());

    std::vector<float> expected_output_vec = {
            -3.f, 4.5f, 13.f, -17.f,
            .5f, 22.f, 5.f, -7.f
    };

    for (unsigned int i = 0; i < expected_output_vec.size(); i++) {
        ASSERT_FLOAT_EQ(expected_output_vec[i], half_to_float(output_ptr[i]));
    }
}

TEST(deconvolution_f32_fw_gpu, basic_wsiz2x2_in1x2x2x2_b_fs_yx_fsv16_stride2_pad1_group2) {
    //  data is similar as in basic_wsiz2x2_in1x2x2x2_bfyx_stride2_pad1_split2
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::bfyx,{ 1, 2, 2, 2 } });
    auto weights = engine.allocate_memory({ data_types::f32, format::goiyx, tensor(group(2), batch(1), feature(1), spatial(2, 2)) });
    auto biases = engine.allocate_memory({ data_types::f32, format::bfyx,{ 1, 2, 1, 1 } });

    set_values(input, { 8.f, 0.5f, 6.f, 9.f, 1.f, 3.f, 2.f, 4.f });
    set_values(weights, {
            -2.f, 2.f, 7.f, -0.5f,
            -4.f, 1.f, -9.f, -7.f
    });
    set_values(biases, { 1.0f, -1.0f });

    topology topology(
            input_layout("input", input->get_layout()),
            data("weights", weights),
            data("biases", biases),
            deconvolution("deconv", input_info("input"), { "weights" }, { "biases" }, 2, { 2, 2 }, { 1, 1 }),
            reorder("out", input_info("deconv"), format::bfyx, data_types::f32)
    );

    ov::intel_gpu::ExecutionConfig config = get_test_default_config(engine);
    ov::intel_gpu::ImplementationDesc impl = { format::b_fs_yx_fsv16, "" };
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"deconv", impl} }));

    network network(engine, topology, config);
    network.set_input_data("input", input);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "out");

    auto output_prim = outputs.begin()->second.get_memory();

    cldnn::mem_lock<float> output_ptr (output_prim, get_test_stream());

    std::vector<float> expected_output_vec = {
            -3.f, 4.5f, 13.f, -17.f,
            -8.f, -28.f, 1.f, -17.f
    };

    for (unsigned int i = 0; i < expected_output_vec.size(); i++) {
        ASSERT_FLOAT_EQ(expected_output_vec[i], output_ptr[i]);
    }
}

TEST(deconvolution_f32_fw_gpu, basic_wsiz2x2_in1x2x2x2_b_fs_yx_fsv16_stride2_pad1_b_fs_yx_fsv16_dw) {
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::bfyx,{ 1, 2, 2, 2 } });
    auto weights = engine.allocate_memory({ data_types::f32, format::goiyx, tensor(group(2), batch(1), feature(1), spatial(2, 2)) });
    auto biases = engine.allocate_memory({ data_types::f32, format::bfyx,{ 1, 2, 1, 1 } });

    set_values(input, { 8.f, 0.5f, 6.f, 9.f, 1.f, 3.f, 2.f, 4.f });
    set_values(weights, {
            -2.f, 2.f, 7.f, -0.5f,
            -4.f, 1.f, -9.f, -7.f
    });
    set_values(biases, { 0.0f, 0.0f });

    topology topology(
            input_layout("input", input->get_layout()),
            data("weights", weights),
            data("biases", biases),
            deconvolution("deconv", input_info("input"), { "weights" }, { "biases" }, 2, { 2, 2 }, { 1, 1 }),
            reorder("out", input_info("deconv"), format::bfyx, data_types::f32)
    );

    ov::intel_gpu::ExecutionConfig config = get_test_default_config(engine);
    ov::intel_gpu::ImplementationDesc impl = { format::b_fs_yx_fsv16, "" };
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"deconv", impl} }));

    network network(engine, topology, config);
    network.set_input_data("input", input);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "out");

    auto output_prim = outputs.begin()->second.get_memory();

    cldnn::mem_lock<float> output_ptr (output_prim, get_test_stream());

    std::vector<float> expected_output_vec = {
            -4.f, 3.5f, 12.f, -18.f,
            -7.f, -27.f, 2.f, -16.f
    };

    for (unsigned int i = 0; i < expected_output_vec.size(); i++) {
        ASSERT_FLOAT_EQ(expected_output_vec[i], output_ptr[i]);
    }
}

TEST(deconvolution_f32_fw_gpu, basic_wsiz2x2_in2x2x1x1_nopad_b_fs_yx_fsv16_dw) {
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::bfyx,{ 1, 2, 2, 2 } });
    auto weights = engine.allocate_memory({ data_types::f32, format::goiyx, tensor(group(2), batch(1), feature(1), spatial(2, 2)) });
    auto biases = engine.allocate_memory({ data_types::f32, format::bfyx,{ 1, 2, 1, 1 } });

    set_values(input, { 8.f, 0.5f, 6.f, 9.f,  8.f, 0.5f, 6.f, 9.f });
    set_values(weights, { -2.0f, 0.5f, 3.5f, 1.5f,  -2.0f, 0.5f, 3.5f, 1.5f });
    set_values(biases, { 2.0f, 2.0f });

    topology topology(
            input_layout("input", input->get_layout()),
            data("weights", weights),
            data("biases", biases),
            reorder("input_fsv16", input_info("input"), format::b_fs_yx_fsv16, data_types::f32),
            deconvolution("deconv", input_info("input_fsv16"), { "weights" }, { "biases" }, 2, { 1, 1 }, { 0, 0 }),
            reorder("out", input_info("deconv"), format::bfyx, data_types::f32)
    );

    ov::intel_gpu::ExecutionConfig config = get_test_default_config(engine);
    ov::intel_gpu::ImplementationDesc impl = { format::b_fs_yx_fsv16, "" };
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"deconv", impl} }));

    network network(engine, topology, config);
    network.set_input_data("input", input);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "out");

    auto output_prim = outputs.begin()->second.get_memory();

    cldnn::mem_lock<float> output_ptr (output_prim, get_test_stream());

    std::vector<float> expected_output_vec = {
            -14.f, 5.f, 2.25f,
            18.f, 0.75f, 7.25f,
            23.f, 42.5f, 15.5f,

            -14.f, 5.f, 2.25f,
            18.f, 0.75f, 7.25f,
            23.f, 42.5f, 15.5f
    };

    for (unsigned int i = 0; i < expected_output_vec.size(); i++)
    {
        ASSERT_FLOAT_EQ(expected_output_vec[i], output_ptr[i]);
    }
}

TEST(deconvolution_f32_fw_gpu, basic_wsiz2x2_in2x2x1x1_pad1_b_fs_yx_fsv16_dw) {
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 2, 2, 2 } });
    auto weights = engine.allocate_memory({ data_types::f32, format::goiyx, tensor(group(2), batch(1), feature(1), spatial(2, 2)) });
    auto biases = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 2, 1, 1 } });

    set_values(input, { 8.f, 0.5f, 6.f, 9.f,
                        8.f, 0.5f, 6.f, 9.f});
    set_values(weights, { -2.0f, 0.5f, 3.5f, 1.5f,
                          -2.0f, 0.5f, 3.5f, 1.5f});
    set_values(biases, { 2.0f, 2.0f });

    topology topology(
            input_layout("input", input->get_layout()),
            data("weights", weights),
            data("biases", biases),
            reorder("input_fsv16", input_info("input"), format::b_fs_yx_fsv16, data_types::f32),
            deconvolution("deconv", input_info("input_fsv16"), { "weights" }, { "biases" }, 2, { 1, 1 }, { 1, 1 }),
            reorder("out", input_info("deconv"), format::bfyx, data_types::f32)
    );

    ov::intel_gpu::ExecutionConfig config = get_test_default_config(engine);
    ov::intel_gpu::ImplementationDesc impl = { format::b_fs_yx_fsv16, "" };
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"deconv", impl} }));

    network network(engine, topology, config);
    network.set_input_data("input", input);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "out");

    auto output_prim = outputs.begin()->second.get_memory();

    cldnn::mem_lock<float> output_ptr (output_prim, get_test_stream());

    ASSERT_FLOAT_EQ(0.75f, output_ptr[0]);
    ASSERT_FLOAT_EQ(0.75f, output_ptr[1]);
}


TEST(deconvolution_f32_fw_gpu, basic_wsiz2x2_in2x2x1x1_stride2_nopad_b_fs_yx_fsv16_dw) {
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 2, 2, 2 } });
    auto weights = engine.allocate_memory({ data_types::f32, format::goiyx, tensor(group(2), batch(1), feature(1), spatial(2, 2)) });
    auto biases = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 2, 1, 1 } });

    set_values(input, { 8.f, 0.5f, 6.f, 9.f,
                        8.f, 0.5f, 6.f, 9.f});
    set_values(weights, { -2.0f, 0.5f, 3.5f, 1.5f,
                          -2.0f, 0.5f, 3.5f, 1.5f});
    set_values(biases, { 1.0f, 1.0f });

    topology topology(
        input_layout("input", input->get_layout()),
        data("weights", weights),
        data("biases", biases),
        deconvolution("deconv", input_info("input"), { "weights" }, { "biases" }, 2, { 2,2 }),
        reorder("out", input_info("deconv"), format::bfyx, data_types::f32)
    );

    ov::intel_gpu::ExecutionConfig config = get_test_default_config(engine);
    ov::intel_gpu::ImplementationDesc impl = { format::b_fs_yx_fsv16, "" };
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"deconv", impl} }));

    network network(engine, topology, config);
    network.set_input_data("input", input);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "out");

    auto output_prim = outputs.begin()->second.get_memory();

    cldnn::mem_lock<float> output_ptr (output_prim, get_test_stream());

    std::vector<float> expected_output_vec = {
        -15.f, 5.f, 0.f, 1.25f,
        29.f, 13.f, 2.75f, 1.75,
        -11.f, 4.f, -17.f, 5.5f,
        22.f, 10.f, 32.5f, 14.5f,


        -15.f, 5.f, 0.f, 1.25f,
        29.f, 13.f, 2.75f, 1.75,
        -11.f, 4.f, -17.f, 5.5f,
        22.f, 10.f, 32.5f, 14.5f
    };

    for (unsigned int i = 0; i < expected_output_vec.size(); i++)
    {
        ASSERT_FLOAT_EQ(expected_output_vec[i], output_ptr[i]);
    }
}

TEST(deconvolution_f32_fw_gpu, basic_wsiz2x2_in2x2x1x1_stride4_pad2_b_fs_yx_fsv16_dw) {
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 2, 2, 2 } });
    auto weights = engine.allocate_memory({ data_types::f32, format::goiyx, tensor(group(2), batch(1), feature(1), spatial(3, 3)) });
    auto biases = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 2, 1, 1 } });

    set_values(input, { 8.f, 0.5f, 6.f, 9.f,
                        8.f, 0.5f, 6.f, 9.f});
    set_values(weights, { -2.0f, 0.5f, 1.f, 3.5f, 1.5f, 2.f, 3.f, 4.f, 5.f,
                          -2.0f, 0.5f, 1.f, 3.5f, 1.5f, 2.f, 3.f, 4.f, 5.f});
    set_values(biases, { 0.0f, 0.0f });

    topology topology(
            input_layout("input", input->get_layout()),
            data("weights", weights),
            data("biases", biases),
            deconvolution("deconv", input_info("input"), { "weights" }, { "biases" }, 2, { 4, 4 }, { 2, 2 }),
            reorder("out", input_info("deconv"), format::bfyx, data_types::f32)
    );

    ov::intel_gpu::ExecutionConfig config = get_test_default_config(engine);
    ov::intel_gpu::ImplementationDesc impl = { format::b_fs_yx_fsv16, "" };
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"deconv", impl} }));

    network network(engine, topology, config);
    network.set_input_data("input", input);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "out");

    auto output_prim = outputs.begin()->second.get_memory();

    cldnn::mem_lock<float> output_ptr (output_prim, get_test_stream());

    std::vector<float> expected_output_vec = {
            40.f, 0.f, 1.5f,
            0.f, 0.f, 0.f,
            6.f, 0.f, -18.f,

            40.f, 0.f, 1.5f,
            0.f, 0.f, 0.f,
            6.f, 0.f, -18.f
    };

    for (unsigned int i = 0; i < expected_output_vec.size(); i++)
    {
        ASSERT_FLOAT_EQ(expected_output_vec[i], output_ptr[i]);
    }
}

TEST(deconvolution_f32_fw_gpu, basic_wsiz2x2_in2x2x1x1_stride4_pad2_b_fs_yx_fsv16_dw_batch2) {
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 2, 2, 2 } });
    auto weights = engine.allocate_memory({ data_types::f32, format::goiyx, tensor(group(2), batch(1), feature(1), spatial(3, 3)) });
    auto biases = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 2, 1, 1 } });

    set_values(input, { 8.f, 0.5f, 6.f, 9.f,
                        8.f, 0.5f, 6.f, 9.f,

                        8.f, 0.5f, 6.f, 9.f,
                        8.f, 0.5f, 6.f, 9.f});
    set_values(weights, { -2.0f, 0.5f, 1.f, 3.5f, 1.5f, 2.f, 3.f, 4.f, 5.f,
                          -2.0f, 0.5f, 1.f, 3.5f, 1.5f, 2.f, 3.f, 4.f, 5.f});
    set_values(biases, { 0.0f, 0.0f });

    topology topology(
            input_layout("input", input->get_layout()),
            data("weights", weights),
            data("biases", biases),
            deconvolution("deconv", input_info("input"), { "weights" }, { "biases" }, 2, { 4, 4 }, { 2, 2 }),
            reorder("out", input_info("deconv"), format::bfyx, data_types::f32)
    );

    ov::intel_gpu::ExecutionConfig config = get_test_default_config(engine);
    ov::intel_gpu::ImplementationDesc impl = { format::b_fs_yx_fsv16, "" };
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"deconv", impl} }));

    network network(engine, topology, config);
    network.set_input_data("input", input);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "out");

    auto output_prim = outputs.begin()->second.get_memory();

    cldnn::mem_lock<float> output_ptr (output_prim, get_test_stream());

    std::vector<float> expected_output_vec = {
            40.f, 0.f, 1.5f,
            0.f, 0.f, 0.f,
            6.f, 0.f, -18.f,

            40.f, 0.f, 1.5f,
            0.f, 0.f, 0.f,
            6.f, 0.f, -18.f,



            40.f, 0.f, 1.5f,
            0.f, 0.f, 0.f,
            6.f, 0.f, -18.f,

            40.f, 0.f, 1.5f,
            0.f, 0.f, 0.f,
            6.f, 0.f, -18.f
    };

    for (unsigned int i = 0; i < expected_output_vec.size(); i++)
    {
        ASSERT_FLOAT_EQ(expected_output_vec[i], output_ptr[i]);
    }
}

TEST(deconvolution_f32_fw_gpu, bs_fs_zyx_bsv16_fsv16_wsiz2x2x2_in1x1x2x2x2_stride2_nopad) {
    //  Batch : 32
    //  Filter : 2x2x2
    //  Input  : 2x2x2
    //  Output : 1x1
    //  Stride : 2x2x2
    //
    //  Input:
    //  8  0.5
    //  6  9
    //  8  0.5
    //  6  9
    //
    //  Filter
    //  -2   0.5
    //   3.5 1.5
    //  -2   0.5
    //   3.5 1.5
    //

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::bfzyx,{ 32, 1, 2, 2, 2 } });
    auto weights = engine.allocate_memory({ data_types::f32, format::oizyx,{ 1, 1, 2, 2, 2 } });

    std::vector<float> input_single_batch = { 8.f, 0.5f, 6.f, 9.f, 8.f, 0.5f, 6.f, 9.f };
    std::vector<float> input_batched;
    for (size_t i = 0; i < 32; i++) {
        for (size_t j = 0; j < 8; j++) {
            input_batched.push_back(input_single_batch[j]);
        }
    }

    set_values(input, input_batched);
    set_values(weights, { -2.0f, 0.5f, 3.5f, 1.5f, -2.0f, 0.5f, 3.5f, 1.5f });

    topology topology(
            input_layout("input", input->get_layout()),
            data("weights", weights),
            deconvolution("deconv", input_info("input"), "weights", ov::Strides{ 2,2,2 }, { 1, 1, 1 }),
            reorder("out", input_info("deconv"), format::bfzyx, data_types::f32)
    );

    ov::intel_gpu::ExecutionConfig config = get_test_default_config(engine);
    ov::intel_gpu::ImplementationDesc impl = { format::bs_fs_zyx_bsv16_fsv16, "" };
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"deconv", impl} }));

    network network(engine, topology, config);
    network.set_input_data("input", input);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "out");

    auto output_prim = outputs.begin()->second.get_memory();
    cldnn::mem_lock<float> output_ptr (output_prim, get_test_stream());

    std::vector<float> expected_output_vec = {
            12.f, 1.75f, 3.f, -18.f,
            12.f, 1.75f, 3.f, -18.f
    };

    for (size_t b = 0; b < 32; b++) {
        for (size_t i = 0; i < expected_output_vec.size(); i++) {
            ASSERT_FLOAT_EQ(expected_output_vec[i], output_ptr[b*expected_output_vec.size() + i]) << " b = " << b << " i = " << i;
        }
    }
}

template <typename T>
void test_deconvolution_f16_fw_gpu_basic_wsiz2x2_in1x2x2x2_fs_b_yx_fsv32_stride1_pad1_replace_to_conv(bool is_caching_test) {
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f16, format::bfyx,{ 2, 1, 2, 2 } });
    auto weights = engine.allocate_memory({ data_types::f16, format::bfyx,{ 2, 1, 2, 2 } });
    auto biases = engine.allocate_memory({ data_types::f16, format::bfyx,{ 1, 2, 1, 1 } });

    set_values(input, { ov::float16(8.f), ov::float16(0.5f), ov::float16(6.f), ov::float16(9.f),
                        ov::float16(1.f), ov::float16(3.f), ov::float16(2.f), ov::float16(4.f)
                        });
    set_values(weights, {
            ov::float16(-2.f), ov::float16(2.f), ov::float16(7.f), ov::float16(-0.5f),
            ov::float16(-4.f), ov::float16(1.f), ov::float16(-9.f), ov::float16(-7.f)
    });
    set_values(biases, { ov::float16(1.0f), ov::float16(-1.0f) });

    topology topology(
            input_layout("input", input->get_layout()),
            reorder("reorder", input_info("input"), format::fs_b_yx_fsv32, data_types::f16),
            data("weights", weights),
            data("biases", biases),
            deconvolution("deconv", input_info("reorder"), { "weights" }, { "biases" }, 1, { 1, 1 }, { 0, 0 }),
            reorder("out", input_info("deconv"), format::bfyx, data_types::f32)
    );

    ov::intel_gpu::ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));

    cldnn::network::ptr network = get_network(engine, topology, config, get_test_stream_ptr(), is_caching_test);

    network->set_input_data("input", input);

    auto outputs = network->execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "out");

    auto output_prim = outputs.begin()->second.get_memory();

    cldnn::mem_lock<T> output_ptr (output_prim, get_test_stream());

    std::vector<T> expected_output_vec = {
            -15.f, 16.f, 2.f, 45.f, -5.5f, 18.75f, 43.f, 61.f, -3.5f,
            -33.f, 5.f, -0.5f, -97.f, -91.5f, 4.5f, -55.f, -124.f, -64.f,
            -1.f, -3.f, 7.f, 4.f, 17.5f, 7.5f, 15.f, 28.f, -1.f,
            -5.f, -12.f, 2.f, -18.f, -49.f, -18.f, -19.f, -51.f, -29.f,
    };
    ASSERT_EQ(expected_output_vec.size(), output_prim->count());

    for (size_t i = 0; i < expected_output_vec.size(); i++) {
        ASSERT_FLOAT_EQ(expected_output_vec[i], output_ptr[i]) << " index=" << i;
    }
}

TEST(deconvolution_f16_fw_gpu, basic_wsiz2x2_in1x2x2x2_fs_b_yx_fsv32_stride1_pad1_replace_to_conv) {
    test_deconvolution_f16_fw_gpu_basic_wsiz2x2_in1x2x2x2_fs_b_yx_fsv32_stride1_pad1_replace_to_conv<float>(false);
}

TEST(export_import_deconvolution_f16_fw_gpu, basic_wsiz2x2_in1x2x2x2_fs_b_yx_fsv32_stride1_pad1_replace_to_conv) {
    test_deconvolution_f16_fw_gpu_basic_wsiz2x2_in1x2x2x2_fs_b_yx_fsv32_stride1_pad1_replace_to_conv<float>(true);
}

// A stride-1 deconvolution is replaced by a convolution with transposed (180-degree rotated) weights. When the weights
// are not constant, the rotation has to happen in the weights reorder executed at runtime.
static void test_deconvolution_stride1_runtime_weights_replace_to_conv(impl_types impl_type, uint32_t groups) {
    auto& engine = get_test_engine();
    if (impl_type == impl_types::onednn && !engine.get_device_info().supports_immad) {
        GTEST_SKIP();
    }

    const int64_t ifm = 8, ofm = 16, in_size = 5, k = 3, pad = 1;
    const int64_t ifm_g = ifm / groups, ofm_g = ofm / groups;
    const int64_t out_size = in_size - 1 - 2 * pad + k;

    layout in_layout{ov::PartialShape{1, ifm, in_size, in_size}, data_types::f16, format::bfyx};
    layout weights_layout = groups == 1 ? layout{ov::PartialShape{ofm, ifm, k, k}, data_types::f16, format::bfyx}
                                        : layout{ov::PartialShape{groups, ofm_g, ifm_g, k, k}, data_types::f16, format::bfzyx};

    tests::random_generator rg(GET_SUITE_NAME);
    auto input_data = rg.generate_random_1d<ov::float16>(in_layout.count(), -1, 1);
    auto weights_data = rg.generate_random_1d<ov::float16>(weights_layout.count(), -1, 1);
    auto input = engine.allocate_memory(in_layout);
    auto weights = engine.allocate_memory(weights_layout);
    set_values(input, input_data);
    set_values(weights, weights_data);

    topology topology(input_layout("input", in_layout),
                      input_layout("weights", weights_layout),
                      deconvolution("deconv", input_info("input"), "weights", "", groups, {1, 1}, {pad, pad}, {1, 1},
                                    tensor(1, ofm, out_size, out_size), groups > 1),
                      reorder("out", input_info("deconv"), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    ov::intel_gpu::ImplementationDesc deconv_impl = {format::bfyx, "", impl_type};
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"deconv", deconv_impl}}));

    network network(engine, topology, config);
    auto deconv_inst = network.get_primitive("deconv");
    ASSERT_TRUE(deconv_inst->get_node().is_type<convolution>());
    ASSERT_EQ(deconv_inst->get_impl()->is_onednn(), impl_type == impl_types::onednn);

    network.set_input_data("input", input);
    network.set_input_data("weights", weights);
    auto outputs = network.execute();
    auto output = outputs.at("out").get_memory();
    ASSERT_EQ(output->get_layout().get_shape(), ov::Shape({1, static_cast<size_t>(ofm), static_cast<size_t>(out_size), static_cast<size_t>(out_size)}));
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    // out[g * ofm_g + o][y][x] += in[g * ifm_g + i][iy][ix] * w[g][o][i][ky][kx], where y = iy - pad + ky
    std::vector<float> expected(output->count(), 0.f);
    for (int64_t g = 0; g < groups; g++) {
        for (int64_t o = 0; o < ofm_g; o++) {
            for (int64_t i = 0; i < ifm_g; i++) {
                for (int64_t iy = 0; iy < in_size; iy++) {
                    for (int64_t ix = 0; ix < in_size; ix++) {
                        for (int64_t ky = 0; ky < k; ky++) {
                            for (int64_t kx = 0; kx < k; kx++) {
                                const int64_t y = iy - pad + ky;
                                const int64_t x = ix - pad + kx;
                                if (y < 0 || y >= out_size || x < 0 || x >= out_size) {
                                    continue;
                                }
                                const auto in_val = static_cast<float>(input_data[((g * ifm_g + i) * in_size + iy) * in_size + ix]);
                                const auto w_val = static_cast<float>(weights_data[(((g * ofm_g + o) * ifm_g + i) * k + ky) * k + kx]);
                                expected[((g * ofm_g + o) * out_size + y) * out_size + x] += in_val * w_val;
                            }
                        }
                    }
                }
            }
        }
    }

    for (size_t i = 0; i < expected.size(); i++) {
        ASSERT_NEAR(expected[i], output_ptr[i], 2e-2f) << "i = " << i;
    }
}

// A convolution and a stride-1 deconvolution sharing weights need separate weights reorders: only the convolution
// that replaces the deconvolution needs the weights rotated. The layers are chained in both orders, so that each of
// them is the first one to get its weights reorder.
static void test_deconvolution_stride1_weights_shared_with_conv(impl_types impl_type, bool constant_weights, bool deconv_first) {
    auto& engine = get_test_engine();
    if (impl_type == impl_types::onednn && !engine.get_device_info().supports_immad) {
        GTEST_SKIP();
    }

    // Both layers keep the shape, so the second one can read the output of the first one
    const int64_t fm = 16, size = 5, k = 3, pad = 1;
    layout in_layout{ov::PartialShape{1, fm, size, size}, data_types::f16, format::bfyx};
    layout weights_layout{ov::PartialShape{fm, fm, k, k}, data_types::f16, format::bfyx};

    tests::random_generator rg(GET_SUITE_NAME);
    // Inputs from {-1, 0, 1} and weights from {-0.25, 0, 0.25} keep every partial sum of both layers a multiple of 1/16
    // well below 128, which f16 represents exactly. The OCL kernels accumulate in f16, so with finer values the result
    // of the second layer would depend on the kernel the device selects and on its accumulation order.
    auto input_data = rg.generate_random_1d<ov::float16>(in_layout.count(), -1, 1, 1);
    auto weights_data = rg.generate_random_1d<ov::float16>(weights_layout.count(), -0.25, 0.25, 4);
    auto input = engine.allocate_memory(in_layout);
    auto weights = engine.allocate_memory(weights_layout);
    set_values(input, input_data);
    set_values(weights, weights_data);

    const primitive_id first = deconv_first ? "deconv" : "conv";
    const primitive_id second = deconv_first ? "conv" : "deconv";
    topology topology(input_layout("input", in_layout));
    if (constant_weights) {
        topology.add(data("weights", weights));
    } else {
        topology.add(input_layout("weights", weights_layout));
    }
    for (const auto& [id, in] : {std::make_pair(first, input_info("input")), std::make_pair(second, input_info(first))}) {
        if (id == "deconv") {
            topology.add(deconvolution(id, in, "weights", "", 1, {1, 1}, {pad, pad}, {1, 1}, tensor(1, fm, size, size), false));
        } else {
            topology.add(convolution(id, in, "weights", "", 1, {1, 1}, {1, 1}, {pad, pad}, {pad, pad}, false));
        }
        topology.add(reorder(id + "_out", input_info(id), format::bfyx, data_types::f32));
    }

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    ov::intel_gpu::ImplementationDesc impl = {format::bfyx, "", impl_type};
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"conv", impl}, {"deconv", impl}}));

    network network(engine, topology, config);
    ASSERT_TRUE(network.get_primitive("deconv")->get_node().is_type<convolution>());
    for (const auto& id : {first, second}) {
        ASSERT_EQ(network.get_primitive(id)->get_impl()->is_onednn(), impl_type == impl_types::onednn) << id;
    }

    network.set_input_data("input", input);
    if (!constant_weights) {
        network.set_input_data("weights", weights);
    }
    auto outputs = network.execute();
    auto read_output = [&](const primitive_id& id) {
        auto output = outputs.at(id + "_out").get_memory();
        cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());
        return std::vector<float>(output_ptr.data(), output_ptr.data() + output->count());
    };

    // The convolution computes out[o][y][x] += in[i][y - pad + ky][x - pad + kx] * w[o][i][ky][kx], and the
    // deconvolution out[o][y - pad + ky][x - pad + kx] += in[i][y][x] * w[o][i][ky][kx].
    auto reference = [&](const std::vector<float>& in, bool deconv) {
        std::vector<float> out(in.size(), 0.f);
        for (int64_t o = 0; o < fm; o++) {
            for (int64_t i = 0; i < fm; i++) {
                for (int64_t y = 0; y < size; y++) {
                    for (int64_t x = 0; x < size; x++) {
                        for (int64_t ky = 0; ky < k; ky++) {
                            for (int64_t kx = 0; kx < k; kx++) {
                                const int64_t sy = y - pad + ky;
                                const int64_t sx = x - pad + kx;
                                if (sy < 0 || sy >= size || sx < 0 || sx >= size) {
                                    continue;
                                }
                                const auto w_val = static_cast<float>(weights_data[((o * fm + i) * k + ky) * k + kx]);
                                if (deconv) {
                                    out[(o * size + sy) * size + sx] += in[(i * size + y) * size + x] * w_val;
                                } else {
                                    out[(o * size + y) * size + x] += in[(i * size + sy) * size + sx] * w_val;
                                }
                            }
                        }
                    }
                }
            }
        }
        return out;
    };

    // The second layer is checked against the output of the first one, so the f16 error of the first one doesn't add up
    const std::vector<float> input_f32(input_data.begin(), input_data.end());
    const auto first_output = read_output(first);
    const auto second_output = read_output(second);
    const auto first_expected = reference(input_f32, deconv_first);
    const auto second_expected = reference(first_output, !deconv_first);
    for (size_t i = 0; i < first_expected.size(); i++) {
        ASSERT_NEAR(first_expected[i], first_output[i], 2e-2f) << first << ": i = " << i;
        ASSERT_NEAR(second_expected[i], second_output[i], 2e-2f) << second << ": i = " << i;
    }
}

TEST(deconvolution_f16_fw_gpu, stride1_runtime_weights_replace_to_conv) {
    test_deconvolution_stride1_runtime_weights_replace_to_conv(impl_types::ocl, 1);
}

TEST(deconvolution_f16_fw_gpu, stride1_runtime_grouped_weights_replace_to_conv) {
    test_deconvolution_stride1_runtime_weights_replace_to_conv(impl_types::ocl, 2);
}

TEST(deconvolution_f16_fw_gpu, stride1_runtime_weights_shared_conv_first) {
    test_deconvolution_stride1_weights_shared_with_conv(impl_types::ocl, false, false);
}

TEST(deconvolution_f16_fw_gpu, stride1_runtime_weights_shared_deconv_first) {
    test_deconvolution_stride1_weights_shared_with_conv(impl_types::ocl, false, true);
}

TEST(deconvolution_f16_fw_gpu, stride1_const_weights_shared_conv_first) {
    test_deconvolution_stride1_weights_shared_with_conv(impl_types::ocl, true, false);
}

TEST(deconvolution_f16_fw_gpu, stride1_const_weights_shared_deconv_first) {
    test_deconvolution_stride1_weights_shared_with_conv(impl_types::ocl, true, true);
}

#ifdef ENABLE_ONEDNN_FOR_GPU
TEST(deconvolution_gpu_onednn, stride1_runtime_weights_replace_to_conv) {
    test_deconvolution_stride1_runtime_weights_replace_to_conv(impl_types::onednn, 1);
}

TEST(deconvolution_gpu_onednn, stride1_runtime_grouped_weights_replace_to_conv) {
    test_deconvolution_stride1_runtime_weights_replace_to_conv(impl_types::onednn, 2);
}

TEST(deconvolution_gpu_onednn, stride1_runtime_weights_shared_conv_first) {
    test_deconvolution_stride1_weights_shared_with_conv(impl_types::onednn, false, false);
}

TEST(deconvolution_gpu_onednn, stride1_runtime_weights_shared_deconv_first) {
    test_deconvolution_stride1_weights_shared_with_conv(impl_types::onednn, false, true);
}

TEST(deconvolution_gpu_onednn, stride1_const_weights_shared_conv_first) {
    test_deconvolution_stride1_weights_shared_with_conv(impl_types::onednn, true, false);
}

TEST(deconvolution_gpu_onednn, stride1_const_weights_shared_deconv_first) {
    test_deconvolution_stride1_weights_shared_with_conv(impl_types::onednn, true, true);
}
#endif  // ENABLE_ONEDNN_FOR_GPU

struct deconvolution_random_test_params {
    data_types input_type;
    format::type input_format;
    tensor input_size;
    data_types weights_type;
    format::type weights_format;
    tensor weights_size;
    ov::Strides strides;
    ov::CoordinateDiff pad;
    bool with_bias;
    data_types output_type;
    ov::intel_gpu::ImplementationDesc deconv_desc;

    static std::string print_params(const testing::TestParamInfo<deconvolution_random_test_params>& param_info) {
        auto& param = param_info.param;
        auto to_string_neg = [](int64_t v) {
            if (v >= 0) {
                return std::to_string(v);
            } else {
                return "m" + std::to_string(-v);
            }
        };

        auto print_tensor = [&](const tensor& size) {
            return to_string_neg(size.batch[0]) + "x" +
                to_string_neg(size.feature[0]) + "x" +
                to_string_neg(size.spatial[0]) + "x" +
                to_string_neg(size.spatial[1]) + "x" +
                to_string_neg(size.spatial[2]);
        };

        auto print_strides = [&](const ov::Strides& s) {
            std::string res = to_string_neg(s[0]);
            for (size_t i = 1; i < s.size(); i++) {
                res += "x" + to_string_neg(s[i]);
            }
            return res;
        };

        auto print_coord = [&](const ov::CoordinateDiff& cd) {
            std::string res = to_string_neg(cd[0]);
            for (size_t i = 1; i < cd.size(); i++) {
                res += "x" + to_string_neg(cd[i]);
            }
            return res;
        };

        // construct a readable name
        return "in_" + dt_to_str(param.input_type) +
            "_" + fmt_to_str(param.input_format) +
            "_" + print_tensor(param.input_size) +
            "_wei_" + dt_to_str(param.weights_type) +
            "_" + fmt_to_str(param.weights_format) +
            "_" + print_tensor(param.weights_size) +
            (param.with_bias ? "_bias" : "") +
            "_s_" + print_strides(param.strides) +
            "_off_" + print_coord(param.pad) +
            "_out_" + dt_to_str(param.output_type) +
            (!param.deconv_desc.kernel_name.empty() ? "_kernel_" + param.deconv_desc.kernel_name : "") +
            (param.deconv_desc.output_format != format::any ? "_fmt_" + fmt_to_str(param.deconv_desc.output_format) : "");
    }
};

template <typename T>
struct typed_comparator {
    static ::testing::AssertionResult compare(const char* lhs_expr, const char* rhs_expr, T ref, T val) {
        return ::testing::internal::EqHelper::Compare(lhs_expr, rhs_expr, ref, val);
    }
};

template <>
struct typed_comparator<float> {
    static ::testing::AssertionResult compare(const char* lhs_expr, const char* rhs_expr, float ref, float val) {
        return ::testing::internal::CmpHelperFloatingPointEQ<float>(lhs_expr, rhs_expr, ref, val);
    }
};

template <>
struct typed_comparator<ov::float16> {
    static ::testing::AssertionResult compare(const char* lhs_expr, const char* rhs_expr, ov::float16 ref, ov::float16 val) {
        double abs_error = std::abs(0.05 * (double)ref);
        return ::testing::internal::DoubleNearPredFormat(lhs_expr, rhs_expr, "5 percent", (double)ref, (double)val, abs_error);
    }
};

template <typename T>
struct type_test_ranges {
    static constexpr int min = -1;
    static constexpr int max = 1;
};

template <>
struct type_test_ranges<uint8_t> {
    static constexpr int min = 0;
    static constexpr int max = 255;
};

template <>
struct type_test_ranges<int8_t> {
    static constexpr int min = -127;
    static constexpr int max = 127;
};

#define TYPED_ASSERT_EQ(ref, val)                                                       \
    ASSERT_PRED_FORMAT2(typed_comparator<decltype(ref)>::compare, ref, val)

#define TYPED_EXPECT_EQ(ref, val)                                                       \
    EXPECT_PRED_FORMAT2(typed_comparator<decltype(ref)>::compare, ref, val)

template <typename InputT, typename WeightsT, typename OutputT>
class deconvolution_random_test_base {
public:
    template <typename T>
    void set_memory(cldnn::memory::ptr mem, const VVVVVF<T>& data) {
        cldnn::mem_lock<T> ptr(mem, get_test_stream());

        auto b = data.size();
        auto f = data[0].size();
        auto z = data[0][0].size();
        auto y = data[0][0][0].size();
        auto x = data[0][0][0][0].size();

        for (size_t bi = 0; bi < b; ++bi) {
            for (size_t fi = 0; fi < f; ++fi) {
                for (size_t zi = 0; zi < z; ++zi) {
                    for (size_t yi = 0; yi < y; ++yi) {
                        for (size_t xi = 0; xi < x; ++xi) {
                            auto coords = cldnn::tensor(batch(bi), feature(fi), spatial(xi, yi, zi, 0));
                            auto offset = mem->get_layout().get_linear_offset(coords);
                            ptr[offset] = data[bi][fi][zi][yi][xi];
                        }
                    }
                }
            }
        }
    }

    template <typename T>
    void set_memory_weights(cldnn::memory::ptr mem, const VVVVVVF<T>& data) {
        cldnn::mem_lock<T> ptr(mem, get_test_stream());

        auto g = data.size();
        auto b = data[0].size();
        auto f = data[0][0].size();
        auto z = data[0][0][0].size();
        auto y = data[0][0][0][0].size();
        auto x = data[0][0][0][0][0].size();

        for (size_t gi = 0; gi < g; ++gi) {
            for (size_t bi = 0; bi < b; ++bi) {
                for (size_t fi = 0; fi < f; ++fi) {
                    for (size_t zi = 0; zi < z; ++zi) {
                        for (size_t yi = 0; yi < y; ++yi) {
                            for (size_t xi = 0; xi < x; ++xi) {
                                auto coords = cldnn::tensor(group(gi), batch(bi), feature(fi), spatial(xi, yi, zi, 0));
                                auto offset = mem->get_layout().get_linear_offset(coords);
                                ptr[offset] = data[gi][bi][fi][zi][yi][xi];
                            }
                        }
                    }
                }
            }
        }
    }

    void run(cldnn::engine& eng, const deconvolution_random_test_params& params, ExecutionConfig config, tests::random_generator& rg) {
        uint32_t groups = params.weights_size.group[0];
        size_t ifm = params.weights_size.feature[0];
        size_t ofm = params.weights_size.batch[0];

        auto input_data = rg.generate_random_5d<InputT>(params.input_size.batch[0],
                                                        params.input_size.feature[0],
                                                        params.input_size.spatial[2],
                                                        params.input_size.spatial[1],
                                                        params.input_size.spatial[0],
                                                        type_test_ranges<InputT>::min,
                                                        type_test_ranges<InputT>::max);
        auto weights_data = rg.generate_random_6d<WeightsT>(params.weights_size.group[0],
                                                            params.weights_size.batch[0],
                                                            params.weights_size.feature[0],
                                                            params.weights_size.spatial[2],
                                                            params.weights_size.spatial[1],
                                                            params.weights_size.spatial[0],
                                                            type_test_ranges<WeightsT>::min,
                                                            type_test_ranges<WeightsT>::max);

        auto in_layout = cldnn::layout(ov::element::from<InputT>(), params.input_format, params.input_size);
        auto wei_layout = cldnn::layout(ov::element::from<WeightsT>(), params.weights_format, params.weights_size);

        auto wei_mem = eng.allocate_memory(wei_layout);
        auto in_mem = eng.allocate_memory(in_layout);

        this->set_memory_weights(wei_mem, weights_data);
        this->set_memory(in_mem, input_data);

        auto topo = cldnn::topology(
            cldnn::input_layout("input", in_layout),
            cldnn::data("weights", wei_mem)
        );

        VF<OutputT> bias_data;

        if (params.with_bias) {
            auto bias_size = cldnn::tensor(feature(params.weights_size.batch[0] * params.weights_size.group[0]));
            auto bias_lay = cldnn::layout(ov::element::from<OutputT>(), cldnn::format::bfyx, bias_size);
            auto bias_mem = eng.allocate_memory(bias_lay);
            bias_data = rg.generate_random_1d<OutputT>(bias_lay.feature(), -1, 1);
            set_values(bias_mem, bias_data);
            topo.add(cldnn::data("bias", bias_mem));
            topo.add(cldnn::deconvolution("deconv", input_info("input"), { "weights" }, { "bias" }, groups, params.strides, params.pad));
        } else {
            topo.add(cldnn::deconvolution("deconv", input_info("input"), { "weights" }, groups, params.strides, params.pad));
        }

        // turn off optimizer to check blocked format without reordering to plane format
        if (params.deconv_desc.output_format == cldnn::format::any && !format::is_simple_data_format(in_layout.format))  {
            config.set_property(ov::intel_gpu::optimize_data(false));
        }

        if (!params.deconv_desc.kernel_name.empty() || params.deconv_desc.output_format != cldnn::format::any) {
            config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ { "deconv", params.deconv_desc } }));
        }

        cldnn::network net(eng, topo, config);
        net.set_input_data("input", in_mem);

        auto result = net.execute();

        std::string kernel;
        for (auto i : net.get_primitives_info()) {
            if (i.original_id == "deconv")
                kernel = i.kernel_id;
        }

        auto out_mem = result.at("deconv").get_memory();

        // Compare results
        {
            cldnn::mem_lock<OutputT, mem_lock_type::read> ptr(out_mem, get_test_stream());

            auto b = static_cast<size_t>(out_mem->get_layout().batch());
            auto of = static_cast<size_t>(out_mem->get_layout().feature());

            for (size_t bi = 0; bi < b; ++bi) {
                for (size_t fi = 0; fi < of; ++fi) {
                    size_t group = fi / ofm;
                    auto reference = reference_deconvolution<InputT, WeightsT, OutputT>(
                        input_data[bi],
                        weights_data[group][fi % ofm],
                        bias_data.empty() ? 0.f : static_cast<float>(bias_data[fi]),
                        params.strides,
                        params.pad,
                        group * ifm);

                    ASSERT_EQ(reference.size(), out_mem->get_layout().spatial(2));
                    ASSERT_EQ(reference[0].size(), out_mem->get_layout().spatial(1));
                    ASSERT_EQ(reference[0][0].size(), out_mem->get_layout().spatial(0));
                    // check that reordering not happened
                    if (!format::is_simple_data_format(in_layout.format)) {
                        ASSERT_FALSE(format::is_simple_data_format(out_mem->get_layout().format));
                    }
                    for (size_t zi = 0; zi < reference.size(); zi++) {
                        for (size_t yi = 0; yi < reference[0].size(); yi++) {
                            for (size_t xi = 0; xi < reference[0][0].size(); xi++) {
                                auto ref_val = reference[zi][yi][xi];
                                auto out_coords = cldnn::tensor(batch(bi), feature(fi), spatial(xi, yi, zi, 0));
                                auto out_offset = out_mem->get_layout().get_linear_offset(out_coords);
                                auto out_val = ptr[out_offset];
                                TYPED_ASSERT_EQ(ref_val, out_val)
                                    << "at b=" << bi << ", f=" << fi << ", z=" << zi << ", y=" << yi << ", x=" << xi << std::endl
                                    << "  kernel: " << kernel;
                            }
                        }
                    }
                }
            }
        }
    }
};

#undef TYPED_ASSERT_EQ
#undef TYPED_EXPECT_EQ

class deconvolution_random_test : public testing::TestWithParam<deconvolution_random_test_params> {
protected:
    void SetUp() override {
        rg.set_seed(GET_SUITE_NAME);
        config.set_property(ov::intel_gpu::optimize_data(true));
    }

    void run() {
        auto params = GetParam();
        switch (params.input_type) {
        case data_types::f32:
            run_typed_in<float>();
            break;
        case data_types::f16:
            run_typed_in<ov::float16>();
            break;
        case data_types::i8:
            run_typed_in<int8_t>();
            break;
        case data_types::u8:
            run_typed_in<uint8_t>();
            break;
        default:
            break;
        }
    }

    tests::random_generator rg;
    ov::intel_gpu::ExecutionConfig config = get_test_default_config(get_test_engine());

private:
    template <typename InputT, typename WeightsT, typename OutputT>
    void run_typed() {
        auto& params = GetParam();
        deconvolution_random_test_base<InputT, WeightsT, OutputT> test;
        test.run(get_test_engine(), params, config, rg);
    }

    template <typename InputT, typename WeightsT>
    void run_typed_in_wei() {
        auto& params = GetParam();
        switch (params.output_type) {
        case data_types::f32:
            run_typed<InputT, WeightsT, float>();
            break;
        case data_types::f16:
            run_typed<InputT, WeightsT, ov::float16>();
            break;
        default:
            break;
        }
    }

    template <typename InputT>
    void run_typed_in() {
        auto& params = GetParam();
        switch (params.weights_type) {
        case data_types::f32:
            run_typed_in_wei<InputT, float>();
            break;
        case data_types::f16:
            run_typed_in_wei<InputT, ov::float16>();
            break;
        case data_types::i8:
            run_typed_in_wei<InputT, int8_t>();
            break;
        case data_types::u8:
            run_typed_in_wei<InputT, uint8_t>();
            break;
        default:
            break;
        }
    }
};

class deconvolution_random_test_params_generator : public std::vector<deconvolution_random_test_params> {
public:
    using self = deconvolution_random_test_params_generator;
    self& add(const deconvolution_random_test_params& params) {
        push_back(params);
        return *this;
    }

    self& add_smoke_2d(data_types in_dt, data_types wei_dt, data_types out_dt, format::type in_fmt, format::type out_fmt) {
        std::vector<int> batches = { 1, 2 };
        for (auto b : batches) {
            // 1x1
            push_back(deconvolution_random_test_params{in_dt, in_fmt, {b, 15, 7, 7}, wei_dt, format::oiyx, {15, 15, 1, 1}, {1, 1}, {0, 0}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""} });
            push_back(deconvolution_random_test_params{in_dt, in_fmt, {b, 15, 7, 7}, wei_dt, format::oiyx, {15, 15, 1, 1}, {2, 2}, {0, 0}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""} });
            // 3x3
            push_back(deconvolution_random_test_params{in_dt, in_fmt, {b, 15, 7, 7}, wei_dt, format::oiyx, {15, 15, 3, 3}, {1, 1}, {1, 1}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""}});
            push_back(deconvolution_random_test_params{in_dt, in_fmt, {b, 15, 7, 7}, wei_dt, format::oiyx, {15, 15, 3, 3}, {2, 2}, {1, 1}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""}});
            // Grouped
            push_back(deconvolution_random_test_params{in_dt, in_fmt, {b, 8, 7, 7}, wei_dt, format::goiyx, tensor(group(2), batch(16), feature(4), spatial(1, 1)), {1, 1}, {0, 0}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""}});
            push_back(deconvolution_random_test_params{in_dt, in_fmt, {b, 8, 7, 7}, wei_dt, format::goiyx, tensor(group(2), batch(16), feature(4), spatial(1, 1)), {2, 2}, {0, 0}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""}});
            push_back(deconvolution_random_test_params{in_dt, in_fmt, {b, 8, 7, 7}, wei_dt, format::goiyx, tensor(group(2), batch(16), feature(4), spatial(3, 3)), {1, 1}, {1, 1}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""}});
            push_back(deconvolution_random_test_params{in_dt, in_fmt, {b, 8, 7, 7}, wei_dt, format::goiyx, tensor(group(2), batch(16), feature(4), spatial(3, 3)), {2, 2}, {1, 1}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""}});
            // Depthwise
            push_back(deconvolution_random_test_params{in_dt, in_fmt, {b, 16, 7, 7}, wei_dt, format::goiyx, tensor(group(16), spatial(1, 1)), {1, 1}, {0, 0}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""}});
            push_back(deconvolution_random_test_params{in_dt, in_fmt, {b, 16, 7, 7}, wei_dt, format::goiyx, tensor(group(16), spatial(1, 1)), {2, 2}, {0, 0}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""}});
            push_back(deconvolution_random_test_params{in_dt, in_fmt, {b, 16, 7, 7}, wei_dt, format::goiyx, tensor(group(16), spatial(3, 3)), {1, 1}, {1, 1}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""}});
            push_back(deconvolution_random_test_params{in_dt, in_fmt, {b, 16, 7, 7}, wei_dt, format::goiyx, tensor(group(16), spatial(3, 3)), {2, 2}, {1, 1}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""}});
        }
        return *this;
    }

    self& add_smoke_3d(data_types in_dt, data_types wei_dt, data_types out_dt, format::type in_fmt, format::type out_fmt) {
        // Batch 2 is only needed for layouts with a 16-wide batch block (bs_fs_zyx_bsv16_*): it is the only
        // case with a partial batch block of more than one item (batch 1 has a single item, 16 and 32 are
        // full blocks). For other layouts batches 16 and 32 already cover multi-batch indexing.
        const bool has_bsv16_block = in_fmt == format::bs_fs_zyx_bsv16_fsv16 || in_fmt == format::bs_fs_zyx_bsv16_fsv32;
        std::vector<int> batches = has_bsv16_block ? std::vector<int>{ 1, 2, 16, 32 } : std::vector<int>{ 1, 16, 32 };
        for (auto b : batches) {
            // 1x1
            push_back(deconvolution_random_test_params{ in_dt, in_fmt, {b, 15, 7, 7, 7}, wei_dt, format::oizyx, {15, 15, 1, 1, 1}, {1, 1, 1}, {0, 0, 0}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""} });
            push_back(deconvolution_random_test_params{ in_dt, in_fmt, {b, 15, 7, 7, 7}, wei_dt, format::oizyx, {15, 15, 1, 1, 1}, {2, 2, 2}, {0, 0, 0}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""} });
            // 3x3
            push_back(deconvolution_random_test_params{in_dt, in_fmt, {b, 15, 7, 7, 7}, wei_dt, format::oizyx, {15, 15, 3, 3, 3}, {1, 1, 1}, {1, 1, 1}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""}});
            push_back(deconvolution_random_test_params{in_dt, in_fmt, {b, 15, 7, 7, 7}, wei_dt, format::oizyx, {15, 15, 3, 3, 3}, {2, 2, 2}, {1, 1, 1}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""}});
            // Grouped
            push_back(deconvolution_random_test_params{in_dt, in_fmt, {b, 8, 7, 7, 7}, wei_dt, format::goizyx, tensor(group(2), batch(16), feature(4), spatial(1, 1, 1)), {1, 1, 1}, {0, 0, 0}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""}});
            push_back(deconvolution_random_test_params{in_dt, in_fmt, {b, 8, 7, 7, 7}, wei_dt, format::goizyx, tensor(group(2), batch(16), feature(4), spatial(1, 1, 1)), {2, 2, 2}, {0, 0, 0}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""}});
            push_back(deconvolution_random_test_params{in_dt, in_fmt, {b, 8, 7, 7, 7}, wei_dt, format::goizyx, tensor(group(2), batch(16), feature(4), spatial(3, 3, 3)), {1, 1, 1}, {1, 1, 1}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""}});
            push_back(deconvolution_random_test_params{in_dt, in_fmt, {b, 8, 7, 7, 7}, wei_dt, format::goizyx, tensor(group(2), batch(16), feature(4), spatial(3, 3, 3)), {2, 2, 2}, {1, 1, 1}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""}});
            // Depthwise
            push_back(deconvolution_random_test_params{in_dt, in_fmt, {b, 16, 7, 7, 7}, wei_dt, format::goizyx, tensor(group(16), spatial(1, 1, 1)), {1, 1, 1}, {0, 0, 0}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""}});
            push_back(deconvolution_random_test_params{in_dt, in_fmt, {b, 16, 7, 7, 7}, wei_dt, format::goizyx, tensor(group(16), spatial(1, 1, 1)), {2, 2, 2}, {0, 0, 0}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""}});
            push_back(deconvolution_random_test_params{in_dt, in_fmt, {b, 16, 7, 7, 7}, wei_dt, format::goizyx, tensor(group(16), spatial(3, 3, 3)), {1, 1, 1}, {1, 1, 1}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""}});
            push_back(deconvolution_random_test_params{in_dt, in_fmt, {b, 16, 7, 7, 7}, wei_dt, format::goizyx, tensor(group(16), spatial(3, 3, 3)), {2, 2, 2}, {1, 1, 1}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""}});
        }
        return *this;
    }

    self& add_extra_2d(data_types in_dt, data_types wei_dt, data_types out_dt, format::type in_fmt, format::type out_fmt) {
        std::vector<int> batches = { 1, 2, 16 };
        for (auto b : batches) {
            // 1x1
            push_back(deconvolution_random_test_params{ in_dt, in_fmt, {b, 31, 19, 17}, wei_dt, format::oiyx, {41, 31, 1, 1}, {1, 1}, {0, 0}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""} });
            push_back(deconvolution_random_test_params{ in_dt, in_fmt, {b, 31, 19, 17}, wei_dt, format::oiyx, {41, 31, 1, 1}, {2, 2}, {0, 0}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""} });
            // 3x3
            push_back(deconvolution_random_test_params{in_dt, in_fmt, {b, 31, 19, 17}, wei_dt, format::oiyx, {41, 31, 3, 3}, {1, 1}, {1, 1}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""}});
            push_back(deconvolution_random_test_params{in_dt, in_fmt, {b, 31, 19, 17}, wei_dt, format::oiyx, {41, 31, 3, 3}, {2, 2}, {1, 1}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""}});
            // Asymmetric weights
            push_back(deconvolution_random_test_params{in_dt, in_fmt, {b, 31, 19, 17}, wei_dt, format::oiyx, {41, 31, 3, 2}, {1, 1}, {1, 0}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""}});
            push_back(deconvolution_random_test_params{in_dt, in_fmt, {b, 31, 19, 17}, wei_dt, format::oiyx, {41, 31, 3, 2}, {2, 2}, {1, 0}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""}});
            // Uneven groups
            push_back(deconvolution_random_test_params{in_dt, in_fmt, {b, 27, 19, 17}, wei_dt, format::goiyx, tensor(group(3), batch(7), feature(9), spatial(1, 1)), {1, 1}, {0, 0}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""}});
            push_back(deconvolution_random_test_params{in_dt, in_fmt, {b, 27, 19, 17}, wei_dt, format::goiyx, tensor(group(3), batch(7), feature(9), spatial(1, 1)), {2, 2}, {0, 0}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""}});
            push_back(deconvolution_random_test_params{in_dt, in_fmt, {b, 27, 19, 17}, wei_dt, format::goiyx, tensor(group(3), batch(7), feature(9), spatial(3, 3)), {1, 1}, {1, 1}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""}});
            push_back(deconvolution_random_test_params{in_dt, in_fmt, {b, 27, 19, 17}, wei_dt, format::goiyx, tensor(group(3), batch(7), feature(9), spatial(3, 3)), {2, 2}, {1, 1}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""}});
        }
        return *this;
    }

    self& add_extra_3d(data_types in_dt, data_types wei_dt, data_types out_dt, format::type in_fmt, format::type out_fmt) {
        std::vector<int> batches = { 1, 2, 16 };
        for (auto b : batches) {
            // 1x1
            push_back(deconvolution_random_test_params{ in_dt, in_fmt, {b, 31, 19, 17, 11}, wei_dt, format::oizyx, {41, 31, 1, 1, 1}, {1, 1, 1}, {0, 0, 0}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""} });
            push_back(deconvolution_random_test_params{ in_dt, in_fmt, {b, 31, 19, 17, 11}, wei_dt, format::oizyx, {41, 31, 1, 1, 1}, {2, 2, 2}, {0, 0, 0}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""} });
            // 3x3
            push_back(deconvolution_random_test_params{ in_dt, in_fmt, {b, 31, 19, 17, 11}, wei_dt, format::oizyx, {41, 31, 3, 3, 3}, {1, 1, 1}, {1, 1, 1}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""} });
            push_back(deconvolution_random_test_params{ in_dt, in_fmt, {b, 31, 19, 17, 11}, wei_dt, format::oizyx, {41, 31, 3, 3, 3}, {2, 2, 2}, {1, 1, 1}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""} });
            // Asymmetric weights
            push_back(deconvolution_random_test_params{ in_dt, in_fmt, {b, 31, 19, 17, 11}, wei_dt, format::oizyx, {41, 31, 3, 2, 4}, {1, 1, 1}, {2, 1, 0}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""} });
            push_back(deconvolution_random_test_params{ in_dt, in_fmt, {b, 31, 19, 17, 11}, wei_dt, format::oizyx, {41, 31, 3, 2, 4}, {2, 2, 2}, {2, 1, 0}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""} });
            // Uneven groups
            push_back(deconvolution_random_test_params{ in_dt, in_fmt, {b, 27, 19, 17, 11}, wei_dt, format::goizyx, tensor(group(3), batch(7), feature(9), spatial(1, 1, 1)), {1, 1, 1}, {0, 0, 0}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""} });
            push_back(deconvolution_random_test_params{ in_dt, in_fmt, {b, 27, 19, 17, 11}, wei_dt, format::goizyx, tensor(group(3), batch(7), feature(9), spatial(1, 1, 1)), {2, 2, 2}, {0, 0, 0}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""} });
            push_back(deconvolution_random_test_params{ in_dt, in_fmt, {b, 27, 19, 17, 11}, wei_dt, format::goizyx, tensor(group(3), batch(7), feature(9), spatial(3, 3, 3)), {1, 1, 1}, {1, 1, 1}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""} });
            push_back(deconvolution_random_test_params{ in_dt, in_fmt, {b, 27, 19, 17, 11}, wei_dt, format::goizyx, tensor(group(3), batch(7), feature(9), spatial(3, 3, 3)), {2, 2, 2}, {1, 1, 1}, true, out_dt, ov::intel_gpu::ImplementationDesc{out_fmt, ""} });
        }
        return *this;
    }

    self& add_all_2d(data_types in_dt, data_types wei_dt, data_types out_dt, format::type in_fmt, format::type out_fmt) {
        return add_smoke_2d(in_dt, wei_dt, out_dt, in_fmt, out_fmt)
            .add_extra_2d(in_dt, wei_dt, out_dt, in_fmt, out_fmt);
    }

    self& add_all_3d(data_types in_dt, data_types wei_dt, data_types out_dt, format::type in_fmt, format::type out_fmt) {
        return add_smoke_3d(in_dt, wei_dt, out_dt, in_fmt, out_fmt)
            .add_extra_3d(in_dt, wei_dt, out_dt, in_fmt, out_fmt);
    }
};

TEST_P(deconvolution_random_test, basic) {
    run();
}

INSTANTIATE_TEST_SUITE_P(smoke, deconvolution_random_test, testing::ValuesIn(
    deconvolution_random_test_params_generator()
    .add_smoke_2d(data_types::f32, data_types::f32, data_types::f32, format::bfyx, format::any)
    .add_smoke_3d(data_types::f32, data_types::f32, data_types::f32, format::bfzyx, format::any)
    .add_smoke_2d(data_types::f32, data_types::f32, data_types::f32, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16)
    .add_smoke_2d(data_types::f32, data_types::f32, data_types::f32, format::b_fs_yx_fsv32, format::b_fs_yx_fsv32)
    .add_smoke_2d(data_types::f32, data_types::f32, data_types::f32, format::bs_fs_yx_bsv16_fsv16, format::any)
    .add_smoke_2d(data_types::f32, data_types::f32, data_types::f32, format::bs_fs_yx_bsv32_fsv16, format::any)
    .add_smoke_2d(data_types::f32, data_types::f32, data_types::f32, format::bs_fs_yx_bsv32_fsv32, format::any)

    .add_smoke_3d(data_types::f32, data_types::f32, data_types::f32, format::b_fs_zyx_fsv16, format::b_fs_zyx_fsv16)
    .add_smoke_3d(data_types::f32, data_types::f32, data_types::f32, format::b_fs_zyx_fsv32, format::any)
    .add_smoke_3d(data_types::f32, data_types::f32, data_types::f32, format::bs_fs_zyx_bsv16_fsv16, format::any)
    .add_smoke_3d(data_types::f32, data_types::f32, data_types::f32, format::bs_fs_zyx_bsv16_fsv32, format::any)
    .add_smoke_3d(data_types::f32, data_types::f32, data_types::f32, format::bs_fs_zyx_bsv32_fsv16, format::any)
    .add_smoke_3d(data_types::f32, data_types::f32, data_types::f32, format::bs_fs_zyx_bsv32_fsv32, format::any)

    .add_smoke_2d(data_types::f16, data_types::f16, data_types::f16, format::bfyx, format::any)
    .add_smoke_3d(data_types::f16, data_types::f16, data_types::f16, format::bfzyx, format::any)
    .add_smoke_2d(data_types::f16, data_types::f16, data_types::f16, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16)
    .add_smoke_2d(data_types::f16, data_types::f16, data_types::f16, format::b_fs_yx_fsv32, format::b_fs_yx_fsv32)
    .add_smoke_2d(data_types::f16, data_types::f16, data_types::f16, format::bs_fs_yx_bsv16_fsv16, format::any)
    .add_smoke_2d(data_types::f16, data_types::f16, data_types::f16, format::bs_fs_yx_bsv32_fsv16, format::any)
    .add_smoke_2d(data_types::f16, data_types::f16, data_types::f16, format::bs_fs_yx_bsv32_fsv32, format::any)

    .add_smoke_3d(data_types::f16, data_types::f16, data_types::f16, format::b_fs_zyx_fsv16, format::b_fs_zyx_fsv16)
    .add_smoke_3d(data_types::f16, data_types::f16, data_types::f16, format::b_fs_zyx_fsv32, format::any)
    .add_smoke_3d(data_types::f16, data_types::f16, data_types::f16, format::bs_fs_zyx_bsv16_fsv16, format::any)
    .add_smoke_3d(data_types::f16, data_types::f16, data_types::f16, format::bs_fs_zyx_bsv16_fsv32, format::any)
    .add_smoke_3d(data_types::f16, data_types::f16, data_types::f16, format::bs_fs_zyx_bsv32_fsv16, format::any)
    .add_smoke_3d(data_types::f16, data_types::f16, data_types::f16, format::bs_fs_zyx_bsv32_fsv32, format::any)

    .add_smoke_2d(data_types::i8, data_types::i8, data_types::f32, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16)
    .add_smoke_2d(data_types::i8, data_types::i8, data_types::i8, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16)
    .add_smoke_2d(data_types::i8, data_types::i8, data_types::i8, format::b_fs_yx_fsv32, format::b_fs_yx_fsv32)
    .add_smoke_2d(data_types::i8, data_types::i8, data_types::i8, format::bs_fs_yx_bsv16_fsv16, format::any)
    .add_smoke_2d(data_types::i8, data_types::i8, data_types::i8, format::bs_fs_yx_bsv32_fsv16, format::any)
    .add_smoke_2d(data_types::i8, data_types::i8, data_types::i8, format::bs_fs_yx_bsv32_fsv32, format::any)

    .add_smoke_3d(data_types::i8, data_types::i8, data_types::f32, format::b_fs_zyx_fsv16, format::b_fs_zyx_fsv16)
    .add_smoke_3d(data_types::i8, data_types::i8, data_types::i8, format::b_fs_zyx_fsv16, format::b_fs_zyx_fsv16)
    .add_smoke_3d(data_types::i8, data_types::i8, data_types::i8, format::b_fs_zyx_fsv32, format::b_fs_zyx_fsv32)
    .add_smoke_3d(data_types::i8, data_types::i8, data_types::i8, format::bs_fs_zyx_bsv16_fsv16, format::any)
    .add_smoke_3d(data_types::i8, data_types::i8, data_types::i8, format::bs_fs_zyx_bsv16_fsv32, format::any)
    .add_smoke_3d(data_types::i8, data_types::i8, data_types::i8, format::bs_fs_zyx_bsv32_fsv16, format::any)
    .add_smoke_3d(data_types::i8, data_types::i8, data_types::i8, format::bs_fs_zyx_bsv32_fsv32, format::any)
), deconvolution_random_test_params::print_params);

INSTANTIATE_TEST_SUITE_P(DISABLED_extended, deconvolution_random_test, testing::ValuesIn(
    deconvolution_random_test_params_generator()
    .add_extra_2d(data_types::f32, data_types::f32, data_types::f32, format::bfyx, format::any)
    .add_extra_3d(data_types::f32, data_types::f32, data_types::f32, format::bfzyx, format::any)
    .add_extra_2d(data_types::f32, data_types::f32, data_types::f32, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16)
    .add_extra_3d(data_types::f32, data_types::f32, data_types::f32, format::b_fs_zyx_fsv16, format::b_fs_zyx_fsv16)

    .add_extra_2d(data_types::f16, data_types::f16, data_types::f16, format::bfyx, format::any)
    .add_extra_3d(data_types::f16, data_types::f16, data_types::f16, format::bfzyx, format::any)
    .add_extra_2d(data_types::f16, data_types::f16, data_types::f16, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16)
    .add_extra_3d(data_types::f16, data_types::f16, data_types::f16, format::b_fs_zyx_fsv16, format::b_fs_zyx_fsv16)

    .add_extra_2d(data_types::i8, data_types::i8, data_types::f32, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16)
    .add_all_2d(data_types::u8, data_types::i8, data_types::f32, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16)
    .add_extra_3d(data_types::i8, data_types::i8, data_types::f32, format::b_fs_zyx_fsv16, format::b_fs_zyx_fsv16)
    .add_all_3d(data_types::u8, data_types::i8, data_types::f32, format::b_fs_zyx_fsv16, format::b_fs_zyx_fsv16)

    .add_all_2d(data_types::i8, data_types::i8, data_types::f32, format::bs_fs_yx_bsv16_fsv16, format::bs_fs_yx_bsv16_fsv16)
    .add_all_2d(data_types::u8, data_types::i8, data_types::f32, format::bs_fs_yx_bsv16_fsv16, format::bs_fs_yx_bsv16_fsv16)
    .add_all_3d(data_types::i8, data_types::i8, data_types::f32, format::bs_fs_zyx_bsv16_fsv16, format::bs_fs_zyx_bsv16_fsv16)
    .add_all_3d(data_types::u8, data_types::i8, data_types::f32, format::bs_fs_zyx_bsv16_fsv16, format::bs_fs_zyx_bsv16_fsv16)
), deconvolution_random_test_params::print_params);

// A GroupConvolutionBackpropData with one spatial axis gives the deconvolution primitive 4D grouped weights
// ([g, o, i, x]). The plugin swaps I and O of the original [g, i, o, x] weights with a permute, which is optimized into
// a byfx view of the weights. The graph is built the way the plugin builds it for a dynamic op, a static op with new
// shape inference, and a static op with legacy shape inference (2D vectors and a user-defined output size).
enum class deconvolution_1d_grouped_mode { dynamic, static_new_shape_infer, static_legacy };

struct deconvolution_1d_grouped_test_params {
    uint32_t groups;
    size_t in_features;
    size_t out_features;
    size_t kernel;
    size_t stride;
    ptrdiff_t pad_begin;
    ptrdiff_t pad_end;
    ptrdiff_t out_padding;
    deconvolution_1d_grouped_mode mode;
    bool permute_weights;
};

class deconvolution_1d_grouped_gpu : public testing::TestWithParam<deconvolution_1d_grouped_test_params> {};

TEST_P(deconvolution_1d_grouped_gpu, ref_comparison) {
    auto& engine = get_test_engine();
    const auto p = GetParam();
    const size_t in_len = 11;
    const size_t ifm_per_group = p.in_features / p.groups;
    const size_t ofm_per_group = p.out_features / p.groups;
    const size_t out_len = (in_len - 1) * p.stride - p.pad_begin - p.pad_end + p.kernel + p.out_padding;

    tests::random_generator rg(GET_SUITE_NAME);
    auto input_data = rg.generate_random_1d<float>(p.in_features * in_len, -1, 1);
    auto weights_data = rg.generate_random_1d<float>(p.groups * ofm_per_group * ifm_per_group * p.kernel, -1, 1);
    auto bias_data = rg.generate_random_1d<float>(p.out_features, -1, 1);

    const ov::PartialShape input_pshape{1, static_cast<int64_t>(p.in_features), static_cast<int64_t>(in_len)};
    const layout input_mem_layout{input_pshape, data_types::f32, format::bfyx};
    // Stored as [g, i, o, x] when the permute swaps I and O, as [g, o, i, x] otherwise
    const size_t stored_dim1 = p.permute_weights ? ifm_per_group : ofm_per_group;
    const size_t stored_dim2 = p.permute_weights ? ofm_per_group : ifm_per_group;
    const ov::PartialShape weights_pshape{static_cast<int64_t>(p.groups),
                                          static_cast<int64_t>(stored_dim1),
                                          static_cast<int64_t>(stored_dim2),
                                          static_cast<int64_t>(p.kernel)};
    const layout weights_layout{weights_pshape, data_types::f32, format::bfyx};
    const layout bias_layout{ov::PartialShape{1, static_cast<int64_t>(p.out_features), 1}, data_types::f32, format::bfyx};

    auto input_mem = engine.allocate_memory(input_mem_layout);
    auto weights_mem = engine.allocate_memory(weights_layout);
    auto bias_mem = engine.allocate_memory(bias_layout);
    set_values(input_mem, input_data);
    set_values(weights_mem, weights_data);
    set_values(bias_mem, bias_data);

    const bool dynamic = p.mode == deconvolution_1d_grouped_mode::dynamic;
    const bool legacy = p.mode == deconvolution_1d_grouped_mode::static_legacy;
    const layout input_layout_desc{dynamic ? ov::PartialShape{1, static_cast<int64_t>(p.in_features), -1} : input_pshape, data_types::f32, format::bfyx};

    std::shared_ptr<deconvolution> deconv_prim;
    if (legacy) {
        deconv_prim = std::make_shared<deconvolution>(
            "deconv",
            input_info("input"),
            "weights",
            "bias",
            p.groups,
            ov::Strides{p.stride, 1},
            ov::CoordinateDiff{p.pad_begin, 0},
            ov::Strides{1, 1},
            tensor(batch(1), feature(static_cast<tensor::value_type>(p.out_features)), spatial(1, static_cast<tensor::value_type>(out_len))),
            true);
        deconv_prim->pads_begin = ov::CoordinateDiff{p.pad_begin, 0};
        deconv_prim->pads_end = ov::CoordinateDiff{p.pad_end};
        deconv_prim->out_padding = ov::CoordinateDiff{p.out_padding};
    } else {
        deconv_prim = std::make_shared<deconvolution>("deconv",
                                                      input_info("input"),
                                                      "weights",
                                                      "bias",
                                                      p.groups,
                                                      ov::Strides{p.stride},
                                                      ov::CoordinateDiff{p.pad_begin},
                                                      ov::Strides{1},
                                                      ov::CoordinateDiff{p.pad_begin},
                                                      ov::CoordinateDiff{p.pad_end},
                                                      ov::CoordinateDiff{p.out_padding},
                                                      true);
    }

    topology topology;
    topology.add(input_layout("input", input_layout_desc));
    if (p.permute_weights) {
        topology.add(data("weights_gioy", weights_mem));
        topology.add(permute("weights", input_info("weights_gioy"), {0, 2, 1, 3}));
    } else {
        topology.add(data("weights", weights_mem));
    }
    topology.add(data("bias", bias_mem));
    topology.add(*deconv_prim);
    topology.add(reorder("output", input_info("deconv"), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(!legacy));
    network network(engine, topology, config);
    network.set_input_data("input", input_mem);
    auto outputs = network.execute();

    auto output_mem = outputs.at("output").get_memory();
    ASSERT_EQ(output_mem->count(), p.out_features * out_len);
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_mem, get_test_stream());

    for (size_t g = 0; g < p.groups; g++) {
        for (size_t o = 0; o < ofm_per_group; o++) {
            const size_t out_f = g * ofm_per_group + o;
            for (size_t ox = 0; ox < out_len; ox++) {
                double expected = bias_data[out_f];
                for (size_t i = 0; i < ifm_per_group; i++) {
                    for (size_t ix = 0; ix < in_len; ix++) {
                        for (size_t k = 0; k < p.kernel; k++) {
                            if (static_cast<ptrdiff_t>(ix * p.stride + k) - p.pad_begin != static_cast<ptrdiff_t>(ox)) {
                                continue;
                            }
                            const size_t w_idx = p.permute_weights ? ((g * ifm_per_group + i) * ofm_per_group + o) * p.kernel + k
                                                                   : ((g * ofm_per_group + o) * ifm_per_group + i) * p.kernel + k;
                            expected += static_cast<double>(input_data[(g * ifm_per_group + i) * in_len + ix]) * weights_data[w_idx];
                        }
                    }
                }
                ASSERT_NEAR(expected, output_ptr[out_f * out_len + ox], 1e-4) << "f = " << out_f << ", x = " << ox;
            }
        }
    }
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         deconvolution_1d_grouped_gpu,
                         testing::ValuesIn([] {
                             std::vector<deconvolution_1d_grouped_test_params> params;
                             for (auto mode : {deconvolution_1d_grouped_mode::dynamic,
                                               deconvolution_1d_grouped_mode::static_new_shape_infer,
                                               deconvolution_1d_grouped_mode::static_legacy}) {
                                 for (bool permute_weights : {false, true}) {
                                     // groups, in, out, kernel, stride, pad begin, pad end, output padding
                                     params.push_back({16, 16, 16, 3, 2, 1, 1, 1, mode, permute_weights});  // depthwise upsampling by 2
                                     params.push_back({2, 16, 8, 3, 2, 1, 1, 1, mode, permute_weights});
                                     params.push_back({16, 16, 16, 3, 1, 1, 1, 0, mode, permute_weights});
                                     params.push_back({16, 16, 16, 3, 1, 0, 0, 0, mode, permute_weights});
                                     params.push_back({4, 16, 32, 4, 2, 1, 1, 0, mode, permute_weights});
                                     // a single group
                                     params.push_back({1, 16, 8, 3, 2, 1, 1, 1, mode, permute_weights});
                                     params.push_back({1, 16, 16, 3, 1, 0, 0, 0, mode, permute_weights});
                                     params.push_back({1, 1, 1, 3, 1, 0, 0, 0, mode, permute_weights});  // the reproducer of #39884
                                 }
                             }
                             return params;
                         }()),
                         [](const testing::TestParamInfo<deconvolution_1d_grouped_test_params>& info) {
                             const auto& p = info.param;
                             const char* mode = p.mode == deconvolution_1d_grouped_mode::dynamic                  ? "dynamic"
                                                : p.mode == deconvolution_1d_grouped_mode::static_new_shape_infer ? "static_new_shape_infer"
                                                                                                                  : "static_legacy";
                             std::stringstream ss;
                             ss << mode << (p.permute_weights ? "_permuted" : "") << "_g" << p.groups << "_in" << p.in_features << "_out" << p.out_features
                                << "_k" << p.kernel << "_s" << p.stride << "_pb" << p.pad_begin << "_pe" << p.pad_end << "_op" << p.out_padding;
                             return ss.str();
                         });

using deconvolution_dynamic_auto_pad_params = std::tuple<ov::op::PadType,  // auto_pad
                                                         size_t,           // kernel size
                                                         size_t,           // stride
                                                         bool,             // output spatial shape is a runtime input
                                                         impl_types>;

// SAME_UPPER/SAME_LOWER pads depend on the input and output spatial dims. If the spatial dims are dynamic, the pads
// are calculated at runtime and must be the same as the pads of a static ov::op::v1::ConvolutionBackpropData.
class deconvolution_dynamic_auto_pad_test : public testing::TestWithParam<deconvolution_dynamic_auto_pad_params> {
public:
    static std::string print_params(const testing::TestParamInfo<deconvolution_dynamic_auto_pad_params>& info) {
        const auto& [auto_pad, kernel, stride, runtime_output_shape, impl_type] = info.param;
        std::ostringstream name;
        name << auto_pad << "_k" << kernel << "_s" << stride << (runtime_output_shape ? "_runtime" : "_const")
             << "_output_shape_" << (impl_type == impl_types::onednn ? "onednn" : "ocl");
        return name.str();
    }
};

TEST_P(deconvolution_dynamic_auto_pad_test, same_as_static_with_explicit_pads) {
    auto& engine = get_test_engine();
    const auto& [auto_pad, kernel, stride, runtime_output_shape, impl_type] = GetParam();
    if (impl_type == impl_types::onednn && !engine.get_device_info().supports_immad) {
        GTEST_SKIP();
    }

    const auto data_type = impl_type == impl_types::onednn ? data_types::f16 : data_types::f32;
    const int64_t ifm = 8;
    const int64_t ofm = 16;
    const auto k = static_cast<int64_t>(kernel);
    const auto s = static_cast<int64_t>(stride);
    const ov::Strides strides{stride, stride};
    const ov::Strides dilations{1, 1};
    const ov::CoordinateDiff zero_pads{0, 0};
    // The output spatial shape is the same for both inputs, so the pads change with the input spatial dims
    const std::vector<int64_t> output_spatial_shape{6 * s + 1, 6 * s + 2};
    const std::vector<ov::PartialShape> input_shapes{{1, ifm, 7, 7}, {1, ifm, 6, 9}};

    tests::random_generator rg(GET_SUITE_NAME);
    auto allocate_random_memory = [&](const layout& l) {
        auto mem = engine.allocate_memory(l);
        auto values = rg.generate_random_1d<float>(l.count(), -1, 1);
        if (l.data_type == data_types::f16) {
            set_values(mem, std::vector<ov::float16>(values.begin(), values.end()));
        } else {
            set_values(mem, values);
        }
        return mem;
    };
    auto weights_mem = allocate_random_memory(layout{ov::PartialShape{ofm, ifm, k, k}, data_type, format::oiyx});

    auto create_topology = [&](const layout& in_layout,
                               ov::op::PadType pad_type,
                               const ov::CoordinateDiff& pads_begin,
                               const ov::CoordinateDiff& pads_end,
                               bool output_shape_input) {
        auto deconv_prim = deconvolution("deconv", input_info("input"), "weights", "", 1, strides, pads_begin, dilations,
                                         pads_begin, pads_end, zero_pads, false);
        deconv_prim.auto_pad = pad_type;
        topology topology(input_layout("input", in_layout), data("weights", weights_mem));
        if (output_shape_input) {
            topology.add(input_layout("output_shape", layout{ov::PartialShape{2}, data_types::i64, format::bfyx}));
            deconv_prim.output_shape_id = input_info("output_shape");
        } else {
            deconv_prim.output_partial_shape = ov::PartialShape{output_spatial_shape[0], output_spatial_shape[1]};
        }
        topology.add(deconv_prim);
        topology.add(reorder("output", input_info("deconv"), format::bfyx, data_types::f32));
        return topology;
    };

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    ov::intel_gpu::ImplementationDesc deconv_impl = {format::bfyx, "", impl_type};
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"deconv", deconv_impl}}));

    const layout dynamic_layout{ov::PartialShape{1, ifm, -1, -1}, data_type, format::bfyx};
    network network_dynamic(engine, create_topology(dynamic_layout, auto_pad, zero_pads, zero_pads, runtime_output_shape), config);

    for (const auto& input_shape : input_shapes) {
        const auto filters = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{ifm, ofm, k, k});
        const auto ref_op = std::make_shared<ov::op::v1::ConvolutionBackpropData>(
            std::make_shared<ov::op::v0::Parameter>(ov::element::f32, input_shape),
            filters,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, output_spatial_shape),
            strides,
            zero_pads,
            zero_pads,
            dilations,
            auto_pad);

        const layout static_layout{input_shape, data_type, format::bfyx};
        auto input_mem = allocate_random_memory(static_layout);
        network network_static(engine,
                               create_topology(static_layout, ov::op::PadType::EXPLICIT, ref_op->get_pads_begin(), ref_op->get_pads_end(), false),
                               config);
        network_static.set_input_data("input", input_mem);
        auto output_static = network_static.execute().at("output").get_memory();

        network_dynamic.set_input_data("input", input_mem);
        if (runtime_output_shape) {
            auto output_shape_mem = engine.allocate_memory(layout{ov::PartialShape{2}, data_types::i64, format::bfyx});
            set_values(output_shape_mem, output_spatial_shape);
            network_dynamic.set_input_data("output_shape", output_shape_mem);
        }
        auto output_dynamic = network_dynamic.execute().at("output").get_memory();

        const ov::PartialShape expected_shape{1, ofm, output_spatial_shape[0], output_spatial_shape[1]};
        ASSERT_EQ(output_static->get_layout().get_partial_shape(), expected_shape);
        ASSERT_EQ(output_dynamic->get_layout().get_partial_shape(), expected_shape);

        const float tolerance = data_type == data_types::f16 ? 1e-2f : 1e-5f;
        cldnn::mem_lock<float, mem_lock_type::read> static_ptr(output_static, get_test_stream());
        cldnn::mem_lock<float, mem_lock_type::read> dynamic_ptr(output_dynamic, get_test_stream());
        for (size_t i = 0; i < output_static->count(); ++i) {
            ASSERT_NEAR(static_ptr[i], dynamic_ptr[i], tolerance)
                << "i = " << i << ", input shape " << input_shape << ", pads_begin " << ref_op->get_pads_begin();
        }
    }
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         deconvolution_dynamic_auto_pad_test,
                         testing::Combine(testing::Values(ov::op::PadType::SAME_UPPER, ov::op::PadType::SAME_LOWER),
                                          testing::Values(3, 4),
                                          testing::Values(1, 2),
                                          testing::Bool(),
                                          testing::Values(impl_types::ocl)),
                         deconvolution_dynamic_auto_pad_test::print_params);

#ifdef ENABLE_ONEDNN_FOR_GPU
INSTANTIATE_TEST_SUITE_P(smoke_onednn,
                         deconvolution_dynamic_auto_pad_test,
                         testing::Combine(testing::Values(ov::op::PadType::SAME_UPPER, ov::op::PadType::SAME_LOWER),
                                          testing::Values(3, 4),
                                          testing::Values(1, 2),
                                          testing::Bool(),
                                          testing::Values(impl_types::onednn)),
                         deconvolution_dynamic_auto_pad_test::print_params);


TEST(deconvolution_f32_fw_gpu_onednn, basic_wsiz2x2_in2x2x1x1_stride2_nopad) {
    //  Filter : 1x1
    //  Input  : 2x2
    //  Output : 4x4
    //  Stride : 2x2

    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad)
        return;

    auto input = engine.allocate_memory({ data_types::f32, format::yxfb, { 1, 1, 2, 2 } });
    auto weights = engine.allocate_memory({ data_types::f32, format::oiyx, { 1, 1, 2, 2 } });
    auto biases = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 1, 1, 1 } });

    set_values(input, { 8.f, 0.5f, 6.f, 9.f });
    set_values(weights, { -2.0f, 0.5f, 3.5f, 1.5f });
    set_values(biases, { 1.0f });

    topology topology(
        input_layout("input", input->get_layout()),
        data("weights", weights),
        data("biases", biases),
        deconvolution("deconv", input_info("input"), { "weights" }, { "biases" }, { 2,2 })
    );

    ov::intel_gpu::ImplementationDesc conv_impl = { format::yxfb, "", impl_types::onednn };

    ExecutionConfig cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    cfg.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"deconv", conv_impl} }));
    network network(engine, topology, cfg);
    network.set_input_data("input", input);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "deconv");

    auto output_prim = outputs.begin()->second.get_memory();

    cldnn::mem_lock<float> output_ptr (output_prim, get_test_stream());

    std::vector<float> expected_output_vec = {
        -15.f, 5.f, 0.f, 1.25f,
        29.f, 13.f, 2.75f, 1.75,
        -11.f, 4.f, -17.f, 5.5f,
        22.f, 10.f, 32.5f, 14.5f
    };

    for (unsigned int i = 0; i < expected_output_vec.size(); i++)
    {
        ASSERT_FLOAT_EQ(expected_output_vec[i], output_ptr[i]);
    }
}

TEST(deconvolution_gpu_onednn, spatial_1d) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad)
        return;

    tests::random_generator rg(GET_SUITE_NAME);
    ov::PartialShape input_pshape = {1, 16, 6};
    ov::PartialShape weights_pshape = {16, 16, 3};
    layout in_layout{ ov::PartialShape::dynamic(input_pshape.size()), data_types::f16, format::bfyx };
    layout weights_layout{ weights_pshape, data_types::f16, format::bfyx };

    auto weights_data = rg.generate_random_1d<ov::float16>(weights_layout.count(), -1, 1);
    auto weights_mem = engine.allocate_memory(weights_layout);
    set_values(weights_mem, weights_data);

    auto create_topology =[&]() {
        topology topology;
        topology.add(input_layout("input", in_layout));
        topology.add(data("weights", weights_mem));
        topology.add(deconvolution("deconv",
                                   input_info("input"),
                                   { "weights" },
                                   1,
                                   ov::Strides{1},
                                   ov::CoordinateDiff{0},
                                   ov::Strides{1}));
        topology.add(reorder("reorder", input_info("deconv"), format::bfyx, data_types::f32));
        return topology;
    };

    auto topology_test_blocked = create_topology();
    auto topology_test_planar = create_topology();
    auto topology_ref = create_topology();

    ExecutionConfig config_test_blocked = get_test_default_config(engine);
    ov::intel_gpu::ImplementationDesc deconv_impl_test_blocked = { format::b_fs_yx_fsv16, "", impl_types::onednn };
    config_test_blocked.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ { "deconv", deconv_impl_test_blocked } }));
    config_test_blocked.set_property(ov::intel_gpu::optimize_data(true));
    config_test_blocked.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    ExecutionConfig config_test_planar = get_test_default_config(engine);
    ov::intel_gpu::ImplementationDesc deconv_impl_test_planar = { format::bfyx, "", impl_types::onednn };
    config_test_planar.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ { "deconv", deconv_impl_test_planar } }));
    config_test_planar.set_property(ov::intel_gpu::optimize_data(true));
    config_test_planar.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    ExecutionConfig config_ref = get_test_default_config(engine);
    ov::intel_gpu::ImplementationDesc deconv_impl_ref = { format::bfyx, "", impl_types::ocl };
    config_ref.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{ "deconv", deconv_impl_ref } }));
    config_ref.set_property(ov::intel_gpu::optimize_data(true));
    config_ref.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    network network_test_blocked(engine, topology_test_blocked, config_test_blocked);
    network network_test_planar(engine, topology_test_planar, config_test_planar);
    network network_ref(engine, topology_ref, config_ref);

    auto input_data = rg.generate_random_1d<ov::float16>(input_pshape.size(), -1, 1);
    auto input_mem = engine.allocate_memory({ input_pshape, data_types::f16, format::bfyx });
    set_values(input_mem, input_data);

    network_test_blocked.set_input_data("input", input_mem);
    network_test_planar.set_input_data("input", input_mem);
    network_ref.set_input_data("input", input_mem);

    auto outputs_test_blocked = network_test_blocked.execute();
    auto outputs_test_planar = network_test_planar.execute();
    auto outputs_ref = network_ref.execute();

    ASSERT_EQ(outputs_test_blocked.size(), size_t(1));
    ASSERT_EQ(outputs_test_blocked.begin()->first, "reorder");
    ASSERT_EQ(outputs_test_planar.size(), size_t(1));
    ASSERT_EQ(outputs_test_planar.begin()->first, "reorder");
    ASSERT_EQ(outputs_ref.size(), size_t(1));
    ASSERT_EQ(outputs_ref.begin()->first, "reorder");

    auto output_memory_test_blocked = outputs_test_blocked.at("reorder").get_memory();
    auto output_layout_test_blocked = output_memory_test_blocked->get_layout();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr_test_blocked(output_memory_test_blocked, get_test_stream());

    auto output_memory_test_planar = outputs_test_planar.at("reorder").get_memory();
    auto output_layout_test_planar = output_memory_test_planar->get_layout();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr_test_planar(output_memory_test_planar, get_test_stream());

    auto output_memory_ref = outputs_ref.at("reorder").get_memory();
    auto output_layout_ref = output_memory_ref->get_layout();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr_ref(output_memory_ref, get_test_stream());

    ov::PartialShape expected_shape = {1, 16, 8};
    ASSERT_EQ(output_layout_test_blocked.get_partial_shape(), expected_shape);
    ASSERT_EQ(output_layout_test_planar.get_partial_shape(), expected_shape);
    ASSERT_EQ(output_layout_ref.get_partial_shape(), expected_shape);

    for (size_t i = 0; i < output_memory_ref->count(); i++) {
        ASSERT_EQ(output_ptr_ref.data()[i], output_ptr_test_blocked.data()[i]);
        ASSERT_EQ(output_ptr_ref.data()[i], output_ptr_test_planar.data()[i]);
    }
}

TEST(deconvolution_gpu_onednn, spatial_1d_static_not_reference_impl) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad)
        return;

    tests::random_generator rg(GET_SUITE_NAME);
    ov::PartialShape input_pshape = {1, 32, 20};
    ov::PartialShape weights_pshape = {16, 32, 4};
    layout in_layout{ input_pshape, data_types::f16, format::bfyx };
    layout weights_layout{ weights_pshape, data_types::f16, format::bfyx };

    auto weights_data = rg.generate_random_1d<ov::float16>(weights_layout.count(), -1, 1);
    auto weights_mem = engine.allocate_memory(weights_layout);
    set_values(weights_mem, weights_data);

    auto create_topology = [&]() {
        topology topology;
        topology.add(input_layout("input", in_layout));
        topology.add(data("weights", weights_mem));
        topology.add(deconvolution("deconv",
                                   input_info("input"),
                                   { "weights" },
                                   1,
                                   ov::Strides{2},
                                   ov::CoordinateDiff{0},
                                   ov::Strides{1}));
        topology.add(reorder("reorder", input_info("deconv"), format::bfyx, data_types::f32));
        return topology;
    };

    auto topology_test = create_topology();
    auto topology_ref = create_topology();

    ExecutionConfig config_test = get_test_default_config(engine);
    ov::intel_gpu::ImplementationDesc deconv_impl_test = { format::any, "", impl_types::onednn };
    config_test.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ { "deconv", deconv_impl_test } }));
    config_test.set_property(ov::intel_gpu::optimize_data(true));
    config_test.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    ExecutionConfig config_ref = get_test_default_config(engine);
    ov::intel_gpu::ImplementationDesc deconv_impl_ref = { format::bfyx, "", impl_types::ocl };
    config_ref.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ { "deconv", deconv_impl_ref } }));
    config_ref.set_property(ov::intel_gpu::optimize_data(true));
    config_ref.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    network network_test(engine, topology_test, config_test);
    network network_ref(engine, topology_ref, config_ref);

    // A static 1D deconvolution keeps plain 3D activations, while its weights layout is left to oneDNN. Pinning the weights
    // to a plain layout leaves only oneDNN's reference implementation.
    auto deconv_impl = network_test.get_primitive("deconv")->get_impl();
    ASSERT_NE(deconv_impl, nullptr);
    ASSERT_TRUE(deconv_impl->is_onednn());
    const auto impl_info = network_test.get_implementation_info("deconv");
    ASSERT_EQ(impl_info.find("ref"), std::string::npos) << impl_info;

    auto input_data = rg.generate_random_1d<ov::float16>(in_layout.count(), -1, 1);
    auto input_mem = engine.allocate_memory(in_layout);
    set_values(input_mem, input_data);

    network_test.set_input_data("input", input_mem);
    network_ref.set_input_data("input", input_mem);

    auto outputs_test = network_test.execute();
    auto outputs_ref = network_ref.execute();

    auto output_memory_test = outputs_test.at("reorder").get_memory();
    auto output_memory_ref = outputs_ref.at("reorder").get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr_test(output_memory_test, get_test_stream());
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr_ref(output_memory_ref, get_test_stream());

    ov::PartialShape expected_shape = {1, 16, 42};
    ASSERT_EQ(output_memory_test->get_layout().get_partial_shape(), expected_shape);
    ASSERT_EQ(output_memory_ref->get_layout().get_partial_shape(), expected_shape);

    for (size_t i = 0; i < output_memory_ref->count(); i++) {
        ASSERT_NEAR(output_ptr_ref.data()[i], output_ptr_test.data()[i], 1e-1f) << "i = " << i;
    }
}

TEST(deconvolution_gpu_onednn, input_b_fs_zyx_fsv16_output_bfzyx_stride2_nopad) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad)
        return;

    auto input = engine.allocate_memory({ data_types::f32, format::b_fs_zyx_fsv16, { 1, 16, 4, 4, 4 } });
    auto weights = engine.allocate_memory({ data_types::f32, format::bfzyx, { 8, 16, 3, 3, 3 } });
    auto biases = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 8, 1, 1 } });

    tests::random_generator rg(GET_SUITE_NAME);
    auto input_data = rg.generate_random_1d<float>(input->count(), -1.0f, 1.0f);
    auto weights_data = rg.generate_random_1d<float>(weights->count(), -0.5f, 0.5f);
    auto bias_data = rg.generate_random_1d<float>(biases->count(), -0.1f, 0.1f, 256);

    set_values(input, input_data);
    set_values(weights, weights_data);
    set_values(biases, bias_data);

    auto create_topology =[&]() {
        topology topology;
        topology.add(input_layout("input", input->get_layout()));
        topology.add(data("weights", weights));
        topology.add(data("biases", biases));
        topology.add(deconvolution("deconv", input_info("input"), { "weights" }, { "biases" }, { 2, 2, 2 }, { 0, 0, 0 }));
        topology.add(activation("activation", input_info("deconv"), activation_func::relu_negative_slope, { 0.1f, 0.0f }));
        topology.add(reorder("output", input_info("activation"), format::bfzyx, data_types::f32));
        return topology;
    };

    auto topology_test = create_topology();
    auto topology_ref = create_topology();

    ov::intel_gpu::ImplementationDesc impl_test = { format::bzyxf, std::string(""), impl_types::onednn };
    ov::intel_gpu::ImplementationDesc impl_ref = { format::bfzyx, std::string(""), impl_types::ocl };

    ExecutionConfig cfg_test = get_test_default_config(engine);
    cfg_test.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"deconv", impl_test} }));
    cfg_test.set_property(ov::intel_gpu::optimize_data(true));

    ExecutionConfig cfg_ref = get_test_default_config(engine);
    cfg_ref.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"deconv", impl_ref} }));
    cfg_ref.set_property(ov::intel_gpu::optimize_data(true));

    network network_test(engine, topology_test, cfg_test);
    network network_ref(engine, topology_ref, cfg_ref);

    network_test.set_input_data("input", input);
    network_ref.set_input_data("input", input);

    auto outputs_test = network_test.execute();
    auto outputs_ref = network_ref.execute();

    ASSERT_EQ(outputs_test.size(), size_t(1));
    ASSERT_EQ(outputs_test.begin()->first, "output");
    ASSERT_EQ(outputs_ref.size(), size_t(1));
    ASSERT_EQ(outputs_ref.begin()->first, "output");

    auto output_memory_test = outputs_test.begin()->second.get_memory();
    auto output_memory_ref = outputs_ref.begin()->second.get_memory();

    cldnn::mem_lock<float, mem_lock_type::read> output_ptr_test(output_memory_test, get_test_stream());
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr_ref(output_memory_ref, get_test_stream());

    for (size_t i = 0; i < output_memory_ref->count(); i++) {
        ASSERT_FLOAT_EQ(output_ptr_test[i], output_ptr_ref[i]);
    }
}
#endif

namespace {
struct deconv_dynamic_params {
    data_types dt;
    format::type fmt;
    uint32_t groups;
    int64_t in_f;
    int64_t out_f;
    std::vector<size_t> kernel;
    std::vector<size_t> stride;
    std::vector<ptrdiff_t> pads_begin;
    std::vector<ptrdiff_t> pads_end;
    std::vector<ptrdiff_t> out_padding;
    std::vector<ov::Shape> shapes;
    bool expect_shape_agnostic;
    std::string expected_kernel;
    impl_types forced_impl = impl_types::any;
    bool is_caching_test = false;
};

template <typename T>
void set_random_values(memory::ptr mem, tests::random_generator& rg) {
    set_values(mem, rg.generate_random_1d<T>(mem->count(), -1, 1));
}

// One dynamic network runs every shape; each result must match a network compiled for that static shape. A new shape runs the
// shape-agnostic impl and queues a static impl in the background, which the same shape runs once it is compiled.
void test_deconv_dynamic_vs_static(const deconv_dynamic_params& p, tests::random_generator& rg) {
    auto& engine = get_test_engine();
    const bool grouped = p.groups > 1;
    const size_t spatial_rank = p.kernel.size();

    ov::Shape w_shape = grouped ? ov::Shape{p.groups, static_cast<size_t>(p.out_f) / p.groups, static_cast<size_t>(p.in_f) / p.groups}
                                : ov::Shape{static_cast<size_t>(p.out_f), static_cast<size_t>(p.in_f)};
    w_shape.insert(w_shape.end(), p.kernel.begin(), p.kernel.end());
    auto weights = engine.allocate_memory(layout{ov::PartialShape(w_shape), p.dt, format::get_default_format(w_shape.size())});
    ov::Shape bias_shape(spatial_rank + 2, 1);
    bias_shape[1] = static_cast<size_t>(p.out_f);
    auto bias = engine.allocate_memory(layout{ov::PartialShape(bias_shape), p.dt, format::get_default_format(bias_shape.size())});
    if (p.dt == data_types::f16) {
        set_random_values<ov::float16>(weights, rg);
        set_random_values<ov::float16>(bias, rg);
    } else {
        set_random_values<float>(weights, rg);
        set_random_values<float>(bias, rg);
    }

    auto create_topology = [&](const ov::PartialShape& in_shape) {
        const ov::CoordinateDiff pads_begin(p.pads_begin.begin(), p.pads_begin.end());
        topology topology;
        topology.add(input_layout("input", layout{in_shape, data_types::f32, format::get_default_format(in_shape.size())}));
        topology.add(reorder("cast", input_info("input"), format::get_default_format(in_shape.size()), p.dt));
        topology.add(data("weights", weights));
        topology.add(data("bias", bias));
        topology.add(deconvolution("deconv", input_info("cast"), "weights", "", p.groups, ov::Strides(p.stride), pads_begin,
                                   ov::Strides(spatial_rank, 1), pads_begin, ov::CoordinateDiff(p.pads_end.begin(), p.pads_end.end()),
                                   ov::CoordinateDiff(p.out_padding.begin(), p.out_padding.end()), grouped));
        topology.add(eltwise("bias_add", {input_info("deconv"), input_info("bias")}, eltwise_mode::sum));
        topology.add(reorder("out", input_info("bias_add"), format::get_default_format(in_shape.size()), data_types::f32));
        return topology;
    };

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    // impl_types::any only pins the format, so the shape-agnostic impl still goes through its validator; a forced impl type skips it.
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"deconv", {p.fmt, "", p.forced_impl}}}));

    ov::PartialShape dyn_shape(p.shapes.front());
    for (size_t i = 2; i < dyn_shape.size(); ++i) {
        dyn_shape[i] = ov::Dimension::dynamic();
    }
    // With is_caching_test the dynamic network is exported to a blob and imported from it, as with the model cache.
    auto topology_dyn = create_topology(dyn_shape);
    auto net_dyn = get_network(engine, topology_dyn, config, get_test_stream_ptr(), p.is_caching_test);
    const float tolerance = p.dt == data_types::f16 ? 2e-2f : 1e-4f;
    std::vector<ov::Shape> seen_shapes;
    for (const auto& shape : p.shapes) {
        auto input = engine.allocate_memory(layout{ov::PartialShape(shape), data_types::f32, format::get_default_format(shape.size())});
        set_random_values<float>(input, rg);

        network net_static(engine, create_topology(ov::PartialShape(shape)), config);
        net_static.set_input_data("input", input);
        auto out_static = net_static.execute().at("out").get_memory();

        auto run_dynamic = [&](bool expect_shape_agnostic) {
            net_dyn->set_input_data("input", input);
            auto outputs_dyn = net_dyn->execute();
            auto impl = net_dyn->get_primitive("deconv")->get_impl();
            ASSERT_NE(impl, nullptr);
            ASSERT_EQ(impl->is_dynamic(), expect_shape_agnostic) << "shape " << shape;
            if (expect_shape_agnostic) {
                ASSERT_EQ(impl->get_kernel_name(), p.expected_kernel);
            }

            // The dynamic network may reuse a larger buffer, so take the shape from the output, not from its memory.
            ASSERT_EQ(outputs_dyn.at("out").get_layout().get_partial_shape(), out_static->get_layout().get_partial_shape());
            cldnn::mem_lock<float, mem_lock_type::read> dyn_ptr(outputs_dyn.at("out").get_memory(), get_test_stream());
            cldnn::mem_lock<float, mem_lock_type::read> static_ptr(out_static, get_test_stream());
            for (size_t i = 0; i < out_static->count(); ++i) {
                ASSERT_NEAR(dyn_ptr[i], static_ptr[i], tolerance * std::max(1.0f, std::abs(static_ptr[i]))) << "shape " << shape << ", i = " << i;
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

const std::vector<ov::Shape> deconv_shapes_1d_c24 = {{1, 24, 5}, {1, 24, 9}, {1, 24, 3}, {1, 24, 5}};
const std::vector<ov::Shape> deconv_shapes_1d_c40 = {{1, 40, 5}, {1, 40, 9}, {1, 40, 3}, {1, 40, 5}};
}  // namespace

// Depthwise 1D upsampling as in Kokoro: kernel 3, stride 2, pad 1, output padding 1.
TEST(deconvolution_gpu_dynamic, shape_agnostic_grouped_1d_bfyx_f32) {
    tests::random_generator rg(GET_SUITE_NAME);
    test_deconv_dynamic_vs_static({data_types::f32, format::bfyx, 24, 24, 24, {3}, {2}, {1}, {1}, {1},
                                   deconv_shapes_1d_c24, true, "deconvolution_gpu_ref"}, rg);
}

TEST(deconvolution_gpu_dynamic, shape_agnostic_grouped_1d_fsv16_f16) {
    tests::random_generator rg(GET_SUITE_NAME);
    test_deconv_dynamic_vs_static({data_types::f16, format::b_fs_yx_fsv16, 40, 40, 40, {3}, {2}, {1}, {1}, {1},
                                   deconv_shapes_1d_c40, true, "deconvolution_gpu_ref"}, rg);
}

// Pure depthwise: with static shapes the blocked depthwise kernel would be used instead.
TEST(deconvolution_gpu_dynamic, shape_agnostic_depthwise_2d_fsv16_f32) {
    tests::random_generator rg(GET_SUITE_NAME);
    test_deconv_dynamic_vs_static({data_types::f32, format::b_fs_yx_fsv16, 16, 16, 16, {4, 4}, {2, 2}, {1, 1}, {1, 1}, {0, 0},
                                   {{1, 16, 4, 6}, {1, 16, 7, 3}, {1, 16, 4, 6}}, true, "deconvolution_gpu_ref"}, rg);
}

// Non-grouped f32 deconvolutions are not taken by oneDNN; the blocked kernel serves them when only Y is dynamic.
TEST(deconvolution_gpu_dynamic, shape_agnostic_1d_fsv16_f32_stride2) {
    tests::random_generator rg(GET_SUITE_NAME);
    test_deconv_dynamic_vs_static({data_types::f32, format::b_fs_yx_fsv16, 1, 40, 24, {4}, {2}, {1}, {1}, {0},
                                   deconv_shapes_1d_c40, true, "gen9_common_conv_bwd_data"}, rg);
}

// The model cache stores neither kernel params nor the dispatch callback: the impl restores the callback on load and rebuilds the
// params on its first run.
TEST(deconvolution_gpu_dynamic, shape_agnostic_grouped_1d_bfyx_f32_cached) {
    tests::random_generator rg(GET_SUITE_NAME);
    test_deconv_dynamic_vs_static({data_types::f32, format::bfyx, 24, 24, 24, {3}, {2}, {1}, {1}, {1},
                                   deconv_shapes_1d_c24, true, "deconvolution_gpu_ref", impl_types::any, true}, rg);
}

TEST(deconvolution_gpu_dynamic, shape_agnostic_1d_fsv16_f32_stride2_cached) {
    tests::random_generator rg(GET_SUITE_NAME);
    test_deconv_dynamic_vs_static({data_types::f32, format::b_fs_yx_fsv16, 1, 40, 24, {4}, {2}, {1}, {1}, {0},
                                   deconv_shapes_1d_c40, true, "gen9_common_conv_bwd_data", impl_types::any, true}, rg);
}

TEST(deconvolution_gpu_dynamic, shape_agnostic_1d_fsv16_f32_stride6) {
    tests::random_generator rg(GET_SUITE_NAME);
    test_deconv_dynamic_vs_static({data_types::f32, format::b_fs_yx_fsv16, 1, 24, 32, {12}, {6}, {3}, {3}, {0},
                                   deconv_shapes_1d_c24, true, "gen9_common_conv_bwd_data"}, rg);
}

TEST(deconvolution_gpu_dynamic, non_grouped_planar_uses_static_impl) {
    tests::random_generator rg(GET_SUITE_NAME);
    test_deconv_dynamic_vs_static({data_types::f32, format::bfyx, 1, 24, 16, {4}, {2}, {1}, {1}, {0},
                                   deconv_shapes_1d_c24, false, ""}, rg);
}

TEST(deconvolution_gpu_dynamic, non_grouped_2d_dynamic_x_uses_static_impl) {
    tests::random_generator rg(GET_SUITE_NAME);
    test_deconv_dynamic_vs_static({data_types::f32, format::b_fs_yx_fsv16, 1, 16, 16, {3, 3}, {2, 2}, {1, 1}, {1, 1}, {0, 0},
                                   {{1, 16, 4, 6}, {1, 16, 7, 3}}, false, ""}, rg);
}

// SAME_UPPER pads change with the runtime spatial dims (see deconvolution_dynamic_auto_pad_test), but a shape-agnostic kernel
// has its pads in the JIT, so a grouped deconvolution with them keeps the per-shape static impl.
TEST(deconvolution_gpu_dynamic, grouped_same_upper_uses_static_impl) {
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);
    const int64_t channels = 16;
    const ov::Strides strides{2, 2};
    const ov::Strides dilations{1, 1};
    const ov::CoordinateDiff zero_pads{0, 0};
    const std::vector<int64_t> output_spatial_shape{13, 14};

    const ov::Shape w_shape{static_cast<size_t>(channels), 1, 1, 3, 3};
    auto weights = engine.allocate_memory(layout{ov::PartialShape(w_shape), data_types::f32, format::get_default_format(w_shape.size())});
    set_random_values<float>(weights, rg);

    auto create_topology = [&](const layout& in_layout, ov::op::PadType pad_type, const ov::CoordinateDiff& pads_begin,
                               const ov::CoordinateDiff& pads_end) {
        auto deconv_prim = deconvolution("deconv", input_info("input"), "weights", "", static_cast<uint32_t>(channels), strides, pads_begin,
                                         dilations, pads_begin, pads_end, zero_pads, true);
        deconv_prim.auto_pad = pad_type;
        deconv_prim.output_partial_shape = ov::PartialShape{output_spatial_shape[0], output_spatial_shape[1]};
        topology topology(input_layout("input", in_layout), data("weights", weights));
        topology.add(deconv_prim);
        topology.add(reorder("output", input_info("deconv"), format::bfyx, data_types::f32));
        return topology;
    };

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    // impl_types::any only pins the format, so the node validators still run.
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"deconv", {format::bfyx, "", impl_types::any}}}));

    network net_dyn(engine, create_topology(layout{ov::PartialShape{1, channels, -1, -1}, data_types::f32, format::bfyx},
                                            ov::op::PadType::SAME_UPPER, zero_pads, zero_pads), config);
    for (const auto& input_shape : {ov::Shape{1, 16, 7, 7}, ov::Shape{1, 16, 6, 9}}) {
        const auto ref_op = std::make_shared<ov::op::v1::GroupConvolutionBackpropData>(
            std::make_shared<ov::op::v0::Parameter>(ov::element::f32, input_shape),
            std::make_shared<ov::op::v0::Parameter>(ov::element::f32, w_shape),
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, output_spatial_shape),
            strides, zero_pads, zero_pads, dilations, ov::op::PadType::SAME_UPPER);
        auto input = engine.allocate_memory(layout{ov::PartialShape(input_shape), data_types::f32, format::bfyx});
        set_random_values<float>(input, rg);

        network net_static(engine, create_topology(layout{ov::PartialShape(input_shape), data_types::f32, format::bfyx},
                                                   ov::op::PadType::EXPLICIT, ref_op->get_pads_begin(), ref_op->get_pads_end()), config);
        net_static.set_input_data("input", input);
        auto out_static = net_static.execute().at("output").get_memory();

        net_dyn.set_input_data("input", input);
        auto out_dyn = net_dyn.execute().at("output").get_memory();
        auto impl = net_dyn.get_primitive("deconv")->get_impl();
        ASSERT_NE(impl, nullptr);
        ASSERT_FALSE(impl->is_dynamic()) << "shape " << input_shape;

        ASSERT_EQ(out_dyn->get_layout().get_partial_shape(), out_static->get_layout().get_partial_shape());
        cldnn::mem_lock<float, mem_lock_type::read> dyn_ptr(out_dyn, get_test_stream());
        cldnn::mem_lock<float, mem_lock_type::read> static_ptr(out_static, get_test_stream());
        for (size_t i = 0; i < out_static->count(); ++i) {
            ASSERT_NEAR(dyn_ptr[i], static_ptr[i], 1e-5f) << "shape " << input_shape << ", i = " << i << ", pads_begin " << ref_op->get_pads_begin();
        }
    }
}

// A forced impl type skips the validators, so the dynamic factory gets a rank-5 node that the shape-agnostic kernels reject and must
// not cache a kernel built for the first shape.
TEST(deconvolution_gpu_dynamic, forced_ocl_3d_uses_static_impl) {
    tests::random_generator rg(GET_SUITE_NAME);
    test_deconv_dynamic_vs_static({data_types::f32, format::bfzyx, 1, 8, 8, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}, {0, 0, 0},
                                   {{1, 8, 3, 4, 5}, {1, 8, 5, 3, 4}, {1, 8, 3, 4, 5}}, false, "", impl_types::ocl}, rg);
}

// Runtime weights may change their shape (only the groups count has to be static), but the shape-agnostic kernels have the filter
// dims in the JIT, so a grouped deconvolution with dynamic weights keeps the per-shape static impl.
static void test_grouped_deconv_dynamic_weights(impl_types impl_type, tests::random_generator& rg) {
    auto& engine = get_test_engine();
    const int64_t channels = 16;
    auto create_topology = [&](const ov::PartialShape& in_shape, const ov::PartialShape& w_shape) {
        topology topology(input_layout("input", layout{in_shape, data_types::f32, format::bfyx}),
                          input_layout("weights", layout{w_shape, data_types::f32, format::bfzyx}));
        topology.add(deconvolution("deconv", input_info("input"), "weights", "", static_cast<uint32_t>(channels), ov::Strides{2, 2},
                                   ov::CoordinateDiff{0, 0}, ov::Strides{1, 1}, ov::CoordinateDiff{0, 0}, ov::CoordinateDiff{0, 0},
                                   ov::CoordinateDiff{0, 0}, true));
        topology.add(reorder("output", input_info("deconv"), format::bfyx, data_types::f32));
        return topology;
    };

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"deconv", {format::bfyx, "", impl_type}}}));

    network net_dyn(engine, create_topology({1, channels, -1, -1}, {channels, 1, 1, -1, -1}), config);
    const std::vector<std::pair<ov::Shape, ov::Shape>> shapes = {{{1, 16, 5, 6}, {16, 1, 1, 3, 3}},
                                                                 {{1, 16, 5, 6}, {16, 1, 1, 5, 5}},
                                                                 {{1, 16, 4, 7}, {16, 1, 1, 3, 3}}};
    for (const auto& [in_shape, w_shape] : shapes) {
        auto input = engine.allocate_memory(layout{ov::PartialShape(in_shape), data_types::f32, format::bfyx});
        auto weights = engine.allocate_memory(layout{ov::PartialShape(w_shape), data_types::f32, format::bfzyx});
        set_random_values<float>(input, rg);
        set_random_values<float>(weights, rg);

        network net_static(engine, create_topology(ov::PartialShape(in_shape), ov::PartialShape(w_shape)), config);
        net_static.set_input_data("input", input);
        net_static.set_input_data("weights", weights);
        auto out_static = net_static.execute().at("output").get_memory();

        net_dyn.set_input_data("input", input);
        net_dyn.set_input_data("weights", weights);
        auto out_dyn = net_dyn.execute().at("output").get_memory();
        auto impl = net_dyn.get_primitive("deconv")->get_impl();
        ASSERT_NE(impl, nullptr);
        ASSERT_FALSE(impl->is_dynamic()) << "input " << in_shape << ", weights " << w_shape;

        ASSERT_EQ(out_dyn->get_layout().get_partial_shape(), out_static->get_layout().get_partial_shape());
        cldnn::mem_lock<float, mem_lock_type::read> dyn_ptr(out_dyn, get_test_stream());
        cldnn::mem_lock<float, mem_lock_type::read> static_ptr(out_static, get_test_stream());
        for (size_t i = 0; i < out_static->count(); ++i) {
            ASSERT_NEAR(dyn_ptr[i], static_ptr[i], 1e-5f) << "input " << in_shape << ", weights " << w_shape << ", i = " << i;
        }
    }
}

TEST(deconvolution_gpu_dynamic, grouped_dynamic_weights_uses_static_impl) {
    tests::random_generator rg(GET_SUITE_NAME);
    test_grouped_deconv_dynamic_weights(impl_types::any, rg);
}

TEST(deconvolution_gpu_dynamic, grouped_dynamic_weights_forced_ocl_uses_static_impl) {
    tests::random_generator rg(GET_SUITE_NAME);
    test_grouped_deconv_dynamic_weights(impl_types::ocl, rg);
}

// A static GroupConvolutionBackpropData in a model compiled with new shape inference (here because of the dynamic Relu
// branch) keeps its strides, pads and output_shape, as ConvolutionBackpropData does. The legacy conversion extended 1D
// attributes to 2D, which failed the shape inference, and ignored the output_shape input. On XMX devices, f16 also
// covers the oneDNN check that leaves 1D grouped deconvolutions to the OCL kernel.
TEST(deconvolution_gpu_plugin, static_group_backprop_data_with_new_shape_infer) {
    using GroupDeconv = ov::op::v1::GroupConvolutionBackpropData;
    struct group_deconv_case {
        size_t groups;
        size_t in_per_group;
        size_t out_per_group;
        ov::Shape in_spatial;
        ov::Shape kernel;
        size_t stride;  // in every spatial dimension, as are pad and out_padding
        size_t pad;     // pads_begin and pads_end
        size_t out_padding;
        ov::Shape output_shape;  // values of the output_shape input, no such input if empty
    };
    const std::vector<group_deconv_case> test_cases = {
        // 1D, failed to compile with "Strides should be defined for all and only spatial dimensions"
        {8, 1, 1, {10}, {3}, 2, 1, 1, {}},  // depthwise upsampling by 2, e.g. the AdainResBlk1d pool of Kokoro TTS
        {2, 2, 3, {10}, {4}, 2, 1, 0, {}},  // two input and three output channels per group
        {1, 1, 1, {10}, {3}, 1, 0, 0, {}},  // a single group, the reproducer of #39884
        // 2D and 3D with output_shape, which was ignored: [1, 4, 15, 19] instead of [1, 4, 13, 17]
        {2, 2, 2, {7, 9}, {3, 3}, 2, 0, 0, {13, 17}},
        {2, 2, 2, {4, 5, 6}, {3, 3, 3}, 2, 0, 0, {7, 9, 11}},
    };
    tests::random_generator rg(GET_SUITE_NAME);
    ov::Core core;
    const auto device_name = get_engine_gpu_device_name();  // the device selected by --device_suffix
    for (const auto precision : {ov::element::f32, ov::element::f16}) {
        for (const auto& p : test_cases) {
            const size_t rank = p.in_spatial.size();
            const size_t in_f = p.groups * p.in_per_group;
            const size_t out_f = p.groups * p.out_per_group;
            ov::Shape out_spatial = p.output_shape;
            if (out_spatial.empty()) {
                for (size_t d = 0; d < rank; ++d) {
                    out_spatial.push_back((p.in_spatial[d] - 1) * p.stride + p.kernel[d] + p.out_padding - 2 * p.pad);
                }
            }
            ov::Shape in_shape{1, in_f};
            in_shape.insert(in_shape.end(), p.in_spatial.begin(), p.in_spatial.end());
            ov::Shape out_shape{1, out_f};
            out_shape.insert(out_shape.end(), out_spatial.begin(), out_spatial.end());
            // GroupConvolutionBackpropData weights are [G, C_in / G, C_out / G, spatial]
            ov::Shape w_shape{p.groups, p.in_per_group, p.out_per_group};
            w_shape.insert(w_shape.end(), p.kernel.begin(), p.kernel.end());

            const auto w_data = rg.generate_random_1d<float>(ov::shape_size(w_shape), -1, 1);
            auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, in_shape);
            auto weights = ov::op::v0::Constant::create(ov::element::f32, w_shape, w_data);
            const ov::Strides strides(rank, p.stride);
            const ov::Strides dilations(rank, 1);
            const ov::CoordinateDiff pads(rank, static_cast<std::ptrdiff_t>(p.pad));
            const ov::CoordinateDiff out_padding(rank, static_cast<std::ptrdiff_t>(p.out_padding));
            std::shared_ptr<ov::Node> deconv;
            if (p.output_shape.empty()) {
                deconv = std::make_shared<GroupDeconv>(data, weights, strides, pads, pads, dilations, ov::op::PadType::EXPLICIT, out_padding);
            } else {
                auto output_shape = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{rank}, p.output_shape);
                deconv = std::make_shared<GroupDeconv>(data, weights, output_shape, strides, pads, pads, dilations, ov::op::PadType::EXPLICIT, out_padding);
            }
            auto dyn_data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1});
            auto relu = std::make_shared<ov::op::v0::Relu>(dyn_data);
            auto model = std::make_shared<ov::Model>(ov::OutputVector{deconv, relu}, ov::ParameterVector{data, dyn_data});

            auto req = core.compile_model(model, device_name, ov::hint::inference_precision(precision)).create_infer_request();
            const auto in_data = rg.generate_random_1d<float>(ov::shape_size(in_shape), -1, 1);
            ov::Tensor input(ov::element::f32, in_shape);
            std::copy(in_data.begin(), in_data.end(), input.data<float>());
            ov::Tensor dyn_input(ov::element::f32, ov::Shape{1, 4});
            std::fill_n(dyn_input.data<float>(), dyn_input.get_size(), 1.f);
            req.set_input_tensor(0, input);
            req.set_input_tensor(1, dyn_input);
            req.infer();

            // Reference: input point i and kernel point k add to output point i * stride + k - pad, if it is inside out_spatial
            const size_t in_size = ov::shape_size(p.in_spatial);
            const size_t k_size = ov::shape_size(p.kernel);
            const size_t out_size = ov::shape_size(out_spatial);
            auto out_offset = [&](size_t i, size_t k) -> int64_t {  // -1 if outside
                int64_t offset = 0;
                int64_t step = 1;
                for (size_t d = rank; d-- > 0;) {
                    const int64_t o = static_cast<int64_t>(i % p.in_spatial[d] * p.stride + k % p.kernel[d]) - static_cast<int64_t>(p.pad);
                    if (o < 0 || o >= static_cast<int64_t>(out_spatial[d])) {
                        return -1;
                    }
                    offset += o * step;
                    step *= static_cast<int64_t>(out_spatial[d]);
                    i /= p.in_spatial[d];
                    k /= p.kernel[d];
                }
                return offset;
            };
            std::vector<float> ref(out_f * out_size, 0.f);
            for (size_t g = 0; g < p.groups; ++g) {
                for (size_t ic = 0; ic < p.in_per_group; ++ic) {
                    for (size_t oc = 0; oc < p.out_per_group; ++oc) {
                        for (size_t i = 0; i < in_size; ++i) {
                            for (size_t k = 0; k < k_size; ++k) {
                                const int64_t o = out_offset(i, k);
                                if (o < 0) {
                                    continue;
                                }
                                const float x = in_data[(g * p.in_per_group + ic) * in_size + i];
                                const float w = w_data[((g * p.in_per_group + ic) * p.out_per_group + oc) * k_size + k];
                                ref[(g * p.out_per_group + oc) * out_size + static_cast<size_t>(o)] += x * w;
                            }
                        }
                    }
                }
            }
            const auto output = req.get_output_tensor(0);
            ASSERT_EQ(output.get_shape(), out_shape) << precision << ", input " << in_shape;
            const float* out_ptr = output.data<float>();
            const float tolerance = precision == ov::element::f16 ? 2e-2f : 1e-4f;
            for (size_t i = 0; i < ref.size(); ++i) {
                ASSERT_NEAR(out_ptr[i], ref[i], tolerance) << precision << ", input " << in_shape << ", c = " << i / out_size << ", offset " << i % out_size;
            }
        }
    }
}
