// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "test_utils.h"
#include "fusion_test_common.hpp"
#include "primitive_inst.h"
#include "intel_gpu/runtime/compilation_context.hpp"

#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/quantize.hpp>
#include <intel_gpu/primitives/eltwise.hpp>
#include <intel_gpu/primitives/fully_connected.hpp>
#include <intel_gpu/primitives/swiglu.hpp>
#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/crop.hpp>
#include <intel_gpu/primitives/dynamic_quantize.hpp>

#include <cmath>
#include <functional>

using namespace cldnn;
using namespace ::tests;

namespace {
struct fully_connected_test_params {
    ov::PartialShape in_shape;
    ov::PartialShape out_shape;
    ov::PartialShape weights_shape;
    data_types data_type;
    format input_format;
    data_types weights_type;
    format weights_format;
    data_types default_type;
    format default_format;
    size_t expected_fused_primitives;
    size_t expected_not_fused_primitives;
};

class FullyConnectedFusingTest : public ::BaseFusingTest<fully_connected_test_params> {
public:

    void execute(fully_connected_test_params& p, bool is_dynamic = false) {
        cfg_not_fused.set_property(ov::intel_gpu::allow_new_shape_infer(is_dynamic));
        cfg_fused.set_property(ov::intel_gpu::allow_new_shape_infer(is_dynamic));
        auto input_prim = this->get_mem(get_input_layout(p));
        network network_not_fused(this->engine, this->topology_non_fused, this->cfg_not_fused);
        network network_fused(this->engine, this->topology_fused, this->cfg_fused);
        network_fused.set_input_data("input", input_prim);
        network_not_fused.set_input_data("input", input_prim);

        this->compare(network_not_fused, network_fused, p);
    }

    layout get_input_layout(fully_connected_test_params& p) {
        return layout{ p.in_shape, p.data_type, p.input_format,};
    }

    layout get_per_channel_layout(fully_connected_test_params& p) {
        return layout{ ov::PartialShape{1, p.out_shape[1]}, p.default_type, p.default_format };
    }

    size_t get_output_dim_size(fully_connected_test_params& p) {
        return p.out_shape.size();
    }

    layout get_weights_layout(fully_connected_test_params& p) {
        return layout{ p.weights_shape, p.weights_type, p.weights_format };
    }

    size_t get_input_weights_rank(fully_connected_test_params& p) {
        return p.weights_shape.size();
    }

    layout get_bias_layout(fully_connected_test_params& p) {
        auto bias_shape = p.out_shape.size() == 3 ? ov::PartialShape{1, 1, p.out_shape[2]} : ov::PartialShape{1, p.out_shape[1]};
        return layout{ bias_shape, p.default_type, p.default_format };
    }

    layout get_scale_layout(fully_connected_test_params& p, size_t group_size = 1) {
        if (p.weights_type == data_types::u8 || p.weights_type == data_types::i8 || p.weights_type == data_types::u4 || p.weights_type == data_types::i4) {
            auto scale_shape = p.out_shape.size() == 3 ? ov::PartialShape{p.out_shape[2]} : ov::PartialShape{p.out_shape[1]};
            return layout{ scale_shape, p.default_type, p.default_format };
        } else {
            auto groups_num = p.in_shape.size() == 3 ? p.in_shape[2] / group_size : p.in_shape[1] / group_size;
            auto scale_shape = p.out_shape.size() == 3 ? ov::PartialShape{p.out_shape[2], groups_num} : ov::PartialShape{p.out_shape[1], groups_num};
            return layout{ scale_shape, p.default_type, p.default_format };
        }
    }
};


#ifdef ENABLE_ONEDNN_FOR_GPU
class FullyConnectedFusingTestOneDNN : public BaseFusingTest<fully_connected_test_params> {
protected:
    std::unordered_map<std::string, layout> extra_inputs;

public:
    void execute(fully_connected_test_params& p, bool is_caching_test = false, bool is_dynamic = false) {
        // Onednn post operation has issue in a machine that does not support imad.
        if (!engine.get_device_info().supports_immad)
            GTEST_SKIP();

        auto input_prim = p.data_type == data_types::u8 ? get_mem(get_input_layout(p), 0, 10) : get_mem(get_input_layout(p), -1, 1);

        auto impl_forcing = cfg_fused.get_force_implementations();
        auto forcing_format = p.input_format;
        for (auto& forcing : impl_forcing)
            if (forcing.first == "fc_prim")
                forcing_format = forcing.second.output_format;

        ov::intel_gpu::ImplementationDesc fc_impl = { forcing_format, "", impl_types::onednn };
        cfg_fused.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ { "fc_prim", fc_impl } }));
        cfg_fused.set_property(ov::intel_gpu::allow_new_shape_infer(is_dynamic));

        network::ptr network_not_fused = get_network(this->engine, this->topology_non_fused, cfg_not_fused, get_test_stream_ptr(cfg_not_fused), is_caching_test);
        network::ptr network_fused = get_network(this->engine, this->topology_fused, cfg_fused, get_test_stream_ptr(cfg_fused), is_caching_test);
        network_fused->set_input_data("input", input_prim);
        network_not_fused->set_input_data("input", input_prim);

        for (const auto& [input_id, data_layout] : extra_inputs) {
            auto data_mem = get_mem(data_layout, -1, 1);
            network_fused->set_input_data(input_id, data_mem);
            network_not_fused->set_input_data(input_id, data_mem);
        }

        compare(*network_not_fused, *network_fused, p);
    }

    layout get_input_layout(fully_connected_test_params& p) {
        return layout{ p.in_shape, p.data_type, p.input_format,};
    }

    layout get_per_channel_layout(fully_connected_test_params& p) {
        ov::PartialShape pshape = {1, p.out_shape[1]};
        if (p.out_shape.size() >= 3)
            pshape.push_back(1);
        if (p.out_shape.size() == 4)
            pshape.push_back(1);
        return layout{ pshape, p.default_type, p.default_format };
    }

    size_t get_output_dim_size(fully_connected_test_params& p) {
        return p.out_shape.size();
    }

    layout get_weights_layout(fully_connected_test_params& p) {
        return layout{ p.weights_shape, p.weights_type, p.weights_format };
    }

    size_t get_input_weights_rank(fully_connected_test_params& p) {
        return p.weights_shape.size();
    }

    layout get_bias_layout(fully_connected_test_params& p) {
        auto bias_shape = p.out_shape.size() == 3 ? ov::PartialShape{1, 1, p.out_shape[2]} : ov::PartialShape{1, p.out_shape[1]};
        return layout{ bias_shape, p.default_type, p.default_format };
    }

    layout get_scale_layout(fully_connected_test_params& p, size_t group_size = 1) {
        if (p.weights_type == data_types::u8 || p.weights_type == data_types::i8) {
            auto scale_shape = p.out_shape.size() == 3 ? ov::PartialShape{p.out_shape[2]} : ov::PartialShape{p.out_shape[1]};
            return layout{ scale_shape, p.default_type, p.default_format };
        } else {
            auto groups_num = p.in_shape.size() == 3 ? p.in_shape[2] / group_size : p.in_shape[1] / group_size;
            auto scale_shape = p.out_shape.size() == 3 ? ov::PartialShape{p.out_shape[2], groups_num} : ov::PartialShape{p.out_shape[1], groups_num};
            return layout{ scale_shape, p.default_type, p.default_format };
        }
    }

    layout get_output_layout(fully_connected_test_params& p) {
        return layout{ p.out_shape, p.data_type, p.input_format };
    }
};
#endif  // ENABLE_ONEDNN_FOR_GPU

}  // namespace

// in_shape; out_shape; kernel;  data_type; input_format; weights_type; weights_format; default_type; default_format;
#define CASE_FC_FP32_1 { 1, 3 }, { 1, 4 }, { 4, 3 }, data_types::f32, format::bfyx, data_types::f32, format::oiyx, data_types::f32, format::bfyx
#define CASE_FC_FP32_2 { 2, 3 }, { 2, 4 }, { 4, 3 }, data_types::f32, format::yxfb, data_types::f32, format::oiyx, data_types::f32, format::bfyx
#define CASE_FC_FP32_3 { 2, 32 }, { 2, 16 }, { 16, 32 }, data_types::f32, format::bfyx, data_types::i8, format::oiyx, data_types::f32, format::bfyx
#define CASE_FC_FP32_4 { 2, 32 }, { 2, 16 }, { 16, 32 }, data_types::f32, format::bfyx, data_types::f32, format::oiyx, data_types::f32, format::bfyx
#define CASE_FC_FP32_3D_1 { 5, 3, 3 }, { 5, 3, 5 }, { 5, 3 }, data_types::f32, format::bfyx, data_types::f32, format::oiyx, data_types::f32, format::bfyx
#define CASE_FC_FP32_3D_2 { 2, 1, 1 }, { 2, 1, 32 }, { 32, 1 }, data_types::f32, format::bfyx, data_types::f32, format::oiyx, data_types::f32, format::bfyx
#define CASE_FC_FP32_3D_3 { 2, 32, 32 }, { 2, 32, 16 }, { 16, 32 }, data_types::f32, format::bfyx, data_types::f32, format::oiyx, data_types::f32, format::bfyx
#define CASE_FC_FP32_3D_4 { 1, 32, 32 }, { 1, 32, 16 }, { 16, 32 }, data_types::f32, format::bfyx, data_types::f32, format::oiyx, data_types::f32, format::bfyx

#define DYN_CASE_FC_FP32_3D_1 { 5, 3, 3 }, { 5, 3, 5 }, { 5, 3 }, data_types::f32, format::bfyx, data_types::f32, format::oiyx, data_types::f32, format::bfyx
#define DYN_CASE_FC_FP32_3D_2 { 2, 1, 1 }, { 2, 1, 32 }, { 32, 1 }, data_types::f32, format::bfyx, data_types::f32, format::oiyx, data_types::f32, format::bfyx
#define DYN_CASE_FC_FP32_3D_3 { 2, 32, 32 }, { 2, 32, 16 }, { 16, 32 }, data_types::f32, format::bfyx, data_types::f32, format::oiyx, data_types::f32, format::bfyx

#define CASE_FC_U8S8_1 { 1, 3 }, { 1, 4 }, { 4, 3 }, data_types::u8, format::bfyx, data_types::i8, format::oiyx, data_types::f32, format::bfyx
#define CASE_FC_U8S8_2 { 2, 3 }, { 2, 4 }, { 4, 3 }, data_types::u8, format::b_fs_yx_fsv4, data_types::i8, format::oiyx, data_types::f32, format::bfyx
#define CASE_FC_U8S8_3 { 2, 32 }, { 2, 16 }, { 16, 32 }, data_types::u8, format::b_fs_yx_fsv4, data_types::i8, format::oiyx, data_types::f32, format::bfyx
#define CASE_FC_U8S8_4 { 1, 3 }, { 1, 3 }, { 3, 3 }, data_types::u8, format::bfyx, data_types::i8, format::oiyx, data_types::f32, format::bfyx
#define CASE_FC_U8S8_3D_1 { 2, 32, 3 }, { 2, 32, 16 }, { 16, 3 }, data_types::u8, format::bfyx, data_types::i8, format::oiyx, data_types::f32, format::bfyx
#define CASE_FC_U8S8_3D_2 { 1, 1, 3 }, { 1, 1, 32 }, { 32, 3 }, data_types::u8, format::bfyx, data_types::i8, format::oiyx, data_types::f32, format::bfyx
#define CASE_FC_U8S8_3D_3 { 2, 3, 1 }, { 2, 3, 15 }, { 15, 1 }, data_types::u8, format::bfyx, data_types::i8, format::oiyx, data_types::f32, format::bfyx
#define CASE_FC_U8S8_3D_4 { 1, 512, 1024 }, { 1, 384, 1024 }, { 1024, 1024 }, data_types::u8, format::bfyx, data_types::i8, format::oiyx, data_types::f32, format::bfyx

#define CASE_FC_S8U8_FP16_1 { 2, 32 }, { 2, 16 }, { 16, 32 }, data_types::i8, format::bfyx, data_types::u8, format::oiyx, data_types::f16, format::bfyx
#define CASE_FC_S8U8_FP16_2 { 2, 32, 3 }, { 2, 32, 16 }, { 16, 3 }, data_types::i8, format::bfyx, data_types::u8, format::oiyx, data_types::f16, format::bfyx

#define CASE_FC_FP16_1 { 1, 3 }, { 1, 4 }, { 4, 3 }, data_types::f16, format::bfyx, data_types::f16, format::oiyx, data_types::f32, format::bfyx
#define CASE_FC_FP16_2 { 2, 3 }, { 2, 4 }, { 4, 3 }, data_types::f16, format::bfyx, data_types::f16, format::oiyx, data_types::f32, format::bfyx
#define CASE_FC_FP16_3 { 2, 32 }, { 2, 16 }, { 16, 32 }, data_types::f16, format::bfyx, data_types::f16, format::oiyx, data_types::f32, format::bfyx
#define CASE_FC_FP16_4 { 128, 76 }, { 128, 768 }, { 768, 76 }, data_types::f16, format::bfyx, data_types::f16, format::oiyx, data_types::f32, format::bfyx
#define CASE_FC_FP16_5 { 1, 128, 76 }, { 1, 128, 768 }, { 768, 76 }, data_types::f16, format::bfyx, data_types::f16, format::oiyx, data_types::f32, format::bfyx
#define CASE_FC_FP16_6 { 2, 1, 76 }, { 2, 1, 768 }, { 768, 76 }, data_types::f16, format::bfyx, data_types::f16, format::oiyx, data_types::f32, format::bfyx
#define CASE_FC_FP16_7 { 2, 128, 76 }, { 2, 128, 768 }, { 768, 76 }, data_types::f16, format::bfyx, data_types::f16, format::oiyx, data_types::f32, format::bfyx
#define CASE_FC_FP16_3D_1 { 2, 32, 3 }, { 2, 32, 16 }, { 16, 3 }, data_types::f16, format::bfyx, data_types::f16, format::oiyx, data_types::f32, format::bfyx
#define CASE_FC_FP16_3D_2 { 1, 1, 3 }, { 1, 1, 32 }, { 32, 3 }, data_types::f16, format::bfyx, data_types::f16, format::oiyx, data_types::f32, format::bfyx

#define DYN_CASE_FC_FP16_5 { 1, 128, 76 }, { 1, 128, 768 }, { 768, 76 }, data_types::f16, format::bfyx, data_types::f16, format::oiyx, data_types::f32, format::bfyx
#define DYN_CASE_FC_FP16_6 { 2, 1, 76 }, { 2, 1, 768 }, { 768, 76 }, data_types::f16, format::bfyx, data_types::f16, format::oiyx, data_types::f32, format::bfyx
#define DYN_CASE_FC_FP16_7 { 2, 128, 76 }, { 2, 128, 768 }, { 768, 76 }, data_types::f16, format::bfyx, data_types::f16, format::oiyx, data_types::f32, format::bfyx
#define DYN_CASE_FC_FP16_3D_1 { 2, 32, 3 }, { 2, 32, 16 }, { 16, 3 }, data_types::f16, format::bfyx, data_types::f16, format::oiyx, data_types::f32, format::bfyx
#define DYN_CASE_FC_FP16_3D_2 { 1, 1, 3 }, { 1, 1, 32 }, { 32, 3 }, data_types::f16, format::bfyx, data_types::f16, format::oiyx, data_types::f32, format::bfyx

#define DYN_CASE_FC_FP16_4D_1 { 1, 1, 1, 1344 }, { 1, 1, 1, 512 }, { 512, 1344 }, data_types::f16, format::bfyx, data_types::f16, format::oiyx, data_types::f16, format::bfyx


#define CASE_FC_FP16_INT4_COMP_1 { 1, 128 }, { 1, 128 }, { 128, 128 }, data_types::f16, format::bfyx, data_types::u4, format::oiyx, data_types::f16, format::bfyx
#define CASE_FC_FP16_INT4_COMP_3D_1 { 1, 1, 128 }, { 1, 1, 128 }, { 128, 128 }, data_types::f16, format::bfyx, data_types::i4, format::oiyx, data_types::f16, format::bfyx
#define CASE_FC_FP16_INT4_COMP_3D_2 { 1, 32, 128 }, { 1, 32, 128 }, { 128, 128 }, data_types::f16, format::bfyx, data_types::i4, format::oiyx, data_types::f16, format::bfyx
#define CASE_FC_FP16_INT4_COMP_3D_3 { 1, 96, 128}, { 1, 96, 128}, { 128, 128 }, data_types::f16, format::bfyx, data_types::i4, format::oiyx, data_types::f16, format::bfyx

#define CASE_FC_FP16_INT8_COMP_1 { 1, 128 }, { 1, 128 }, { 128, 128 }, data_types::f16, format::bfyx, data_types::u8, format::oiyx, data_types::f16, format::bfyx
#define CASE_FC_FP16_3D_INT8_COMP_1 { 2, 32, 4 }, { 2, 32, 16 }, { 16, 4 }, data_types::f16, format::bfyx, data_types::u8, format::oiyx, data_types::f16, format::bfyx

#define CASE_FC_FP16_INT4_SWIGLU_1 { 1, 64 }, { 1, 64 }, { 64, 64 }, data_types::f16, format::bfyx, data_types::u4, format::oiyx, data_types::f16, format::bfyx
#define CASE_FC_FP16_INT4_SWIGLU_2 { 1, 64}, { 1, 128 }, { 128, 64 }, data_types::f16, format::bfyx, data_types::u4, format::oiyx, data_types::f16, format::bfyx
#define CASE_FC_FP16_INT4_SWIGLU_3 { 1, 320 }, { 1, 128 }, { 128, 320 }, data_types::f16, format::bfyx, data_types::u4, format::oiyx, data_types::f16, format::bfyx
#define CASE_FC_FP16_INT4_SWIGLU_4 { 8, 1, 64}, { 8, 1, 128 }, { 128, 64 }, data_types::f16, format::bfyx, data_types::u4, format::oiyx, data_types::f16, format::bfyx

/* ----------------------------------------------------------------------------------------------------- */
/* ---------------------------------------- FC cases --------------------------------------------------- */
/* ----------------------------------------------------------------------------------------------------- */
class fc_fp32_activation : public FullyConnectedFusingTest {};
TEST_P(fc_fp32_activation, basic) {
    // TODO: Fix me, refer PR(#15873)
    if (engine.get_device_info().supports_immad)
        return;
    auto p = GetParam();
    create_topologies(
        input_layout("input", get_input_layout(p)),
        data("weights", get_mem(get_weights_layout(p))),
        data("bias", get_mem(get_bias_layout(p))),
        fully_connected("fc_prim", input_info("input"), "weights", "bias", get_output_dim_size(p), get_input_weights_rank(p)),
        activation("activation", input_info("fc_prim"), activation_func::abs),
        reorder("reorder_bfyx", input_info("activation"), p.default_format, data_types::f32)
    );

    tolerance = 1e-5f;
    execute(p);
}
INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_fp32_activation, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    fully_connected_test_params{ CASE_FC_FP32_1, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP32_2, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP32_3, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP32_3D_1, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP32_3D_2, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP32_3D_3, 2, 3 },
}));

class fc_fp32_activation_dynamic : public FullyConnectedFusingTest {};
TEST_P(fc_fp32_activation_dynamic, basic) {
    auto p = GetParam();
    auto test_input_layout = get_input_layout(p);
    auto dynamic_input_layout = layout{ov::PartialShape::dynamic(test_input_layout.get_partial_shape().size()), test_input_layout.data_type, test_input_layout.format};
    create_topologies(
        input_layout("input", dynamic_input_layout),
        data("weights", get_mem(get_weights_layout(p))),
        data("bias", get_mem(get_bias_layout(p))),
        fully_connected("fc_prim", input_info("input"), "weights", "bias", get_output_dim_size(p), get_input_weights_rank(p)),
        activation("activation", input_info("fc_prim"), activation_func::abs),
        reorder("reorder_bfyx", input_info("activation"), p.default_format, data_types::f32)
    );

    tolerance = 1e-5f;
    execute(p, true);
}
INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_fp32_activation_dynamic, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    fully_connected_test_params{ CASE_FC_FP32_1, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP32_2, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP32_3, 2, 3 },
    fully_connected_test_params{ DYN_CASE_FC_FP32_3D_1, 2, 3 },
    fully_connected_test_params{ DYN_CASE_FC_FP32_3D_2, 2, 3 },
    fully_connected_test_params{ DYN_CASE_FC_FP32_3D_3, 2, 3 },
}));

class fc_fp32_bias : public FullyConnectedFusingTest {};
TEST_P(fc_fp32_bias, basic) {
    // TODO: Fix me, refer PR(#15873)
    if (engine.get_device_info().supports_immad)
        return;
    auto p = GetParam();
    create_topologies(
        input_layout("input", get_input_layout(p)),
        data("weights", get_mem(get_weights_layout(p))),
        data("bias", get_mem(get_bias_layout(p))),
        fully_connected("fc_prim", input_info("input"), "weights", "", get_output_dim_size(p), get_input_weights_rank(p)),
        eltwise("bias_add", { input_info("fc_prim"), input_info("bias") }, eltwise_mode::sum),
        reorder("reorder_bfyx", input_info("bias_add"), p.default_format, data_types::f32)
    );

    tolerance = 1e-5f;
    execute(p);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_fp32_bias, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    fully_connected_test_params{ CASE_FC_FP32_1, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP32_2, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP32_3, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP32_3D_1, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP32_3D_2, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP32_3D_3, 2, 3 },
}));

class fc_fp32_bias_dynamic : public FullyConnectedFusingTest {};
TEST_P(fc_fp32_bias_dynamic, basic) {
    auto p = GetParam();
    auto test_input_layout = get_input_layout(p);
    auto dynamic_input_layout = layout{ov::PartialShape::dynamic(test_input_layout.get_partial_shape().rank()), test_input_layout.data_type, test_input_layout.format};
    create_topologies(
        input_layout("input", dynamic_input_layout),
        data("weights", get_mem(get_weights_layout(p))),
        data("bias", get_mem(get_bias_layout(p))),
        fully_connected("fc_prim", input_info("input"), "weights", "", get_output_dim_size(p), get_input_weights_rank(p)),
        eltwise("bias_add", { input_info("fc_prim"), input_info("bias") }, eltwise_mode::sum),
        reorder("reorder_bfyx", input_info("bias_add"), p.default_format, data_types::f32)
    );

    tolerance = 1e-5f;
    execute(p, true);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_fp32_bias_dynamic, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    fully_connected_test_params{ CASE_FC_FP32_1, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP32_2, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP32_3, 2, 3 },
    fully_connected_test_params{ DYN_CASE_FC_FP32_3D_1, 2, 3 },
    fully_connected_test_params{ DYN_CASE_FC_FP32_3D_2, 2, 3 },
    fully_connected_test_params{ DYN_CASE_FC_FP32_3D_3, 2, 3 },
}));

class fc_compressed_int8_bias_dynamic : public FullyConnectedFusingTest {};
TEST_P(fc_compressed_int8_bias_dynamic, basic) {
    auto p = GetParam();
    auto test_input_layout = get_input_layout(p);
    auto dynamic_input_layout = layout{ov::PartialShape::dynamic(test_input_layout.get_partial_shape().rank()), test_input_layout.data_type, test_input_layout.format};
    auto supports_immad = this->engine.get_device_info().supports_immad;

    auto dcomp_zp_mem = engine.allocate_memory({ {1, 1, 1, 1}, data_types::f32, format::bfyx });
    set_values(dcomp_zp_mem, {8.0f});

    auto dcomp_zp_name = supports_immad ? "dcomp_zp" : "";

    auto fc_prim = fully_connected("fc_prim", input_info("input"), "weights", "", "scale", dcomp_zp_name, data_types::f16, get_output_dim_size(p), get_input_weights_rank(p));

    fc_prim.decompression_zero_point_scalar = 8.0f;

    create_topologies(
        input_layout("input", dynamic_input_layout),
        data("weights", get_mem(get_weights_layout(p))),
        data("scale", get_mem(get_scale_layout(p, 128))),
        data("bias", get_mem(get_bias_layout(p))),
        data("dcomp_zp", dcomp_zp_mem),
        fc_prim,
        eltwise("bias_add", { input_info("fc_prim"), input_info("bias") }, eltwise_mode::sum),
        reorder("reorder_bfyx", input_info("bias_add"), p.default_format, data_types::f32)
    );

    tolerance = 1.0f;
    execute(p, true);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_compressed_int8_bias_dynamic, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    fully_connected_test_params{ CASE_FC_FP16_INT4_COMP_1, 2, 3 },
}));

class fc_int8_eltwise_dynamic_residual : public FullyConnectedFusingTest {};
TEST_P(fc_int8_eltwise_dynamic_residual, basic) {
    // The basic purpose of this test is to check crash in fake aligned shape check
    if (engine.get_device_info().supports_immad)
        return;
    auto p = GetParam();
    auto test_input_layout = get_input_layout(p);
    auto dynamic_input_layout = layout{ov::PartialShape::dynamic(test_input_layout.get_partial_shape().rank()), test_input_layout.data_type, test_input_layout.format};
    create_topologies(
        input_layout("input", dynamic_input_layout),
        data("weight", get_mem(get_weights_layout(p))),
        reorder("reorder", input_info("input"), p.default_format, data_types::i8),
        eltwise("mul", { input_info("reorder"), input_info("input") }, eltwise_mode::div),
        fully_connected("fc", input_info("mul"), "weight", "", data_types::i8, get_output_dim_size(p), get_input_weights_rank(p)),
        eltwise("add", { input_info("fc"), input_info("reorder") }, eltwise_mode::sum),
        reorder("reorder_bfyx", input_info("add"), p.default_format, data_types::f32)
    );

    tolerance = 1e-5f;
    execute(p, true);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_int8_eltwise_dynamic_residual, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    fully_connected_test_params{ CASE_FC_U8S8_4, 3, 4 },
}));


class fc_int8_eltwise : public FullyConnectedFusingTest {};
TEST_P(fc_int8_eltwise, basic) {
    auto p = GetParam();
    create_topologies(
        input_layout("input", get_input_layout(p)),
        data("weights", get_mem(get_weights_layout(p))),
        data("bias", get_mem(get_bias_layout(p))),
        data("eltwise_data", get_mem(get_per_channel_layout(p), 1, 9)),
        fully_connected("fc_prim", input_info("input"), "weights", "bias", get_output_dim_size(p), get_input_weights_rank(p)),
        eltwise("eltwise", { input_info("fc_prim"), input_info("eltwise_data") }, eltwise_mode::sum),
        reorder("reorder_bfyx", input_info("eltwise"), p.default_format, data_types::f32)
    );

    tolerance = default_tolerance(p.data_type);
    execute(p);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_int8_eltwise, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    fully_connected_test_params{ CASE_FC_U8S8_1, 2, 3 },
    fully_connected_test_params{ CASE_FC_U8S8_2, 2, 3 },
    fully_connected_test_params{ CASE_FC_U8S8_3, 2, 3 },
}));


class fc_int8_quantize_u8_input_range : public FullyConnectedFusingTest {};
TEST_P(fc_int8_quantize_u8_input_range, input_range_quantization) {
    auto p = GetParam();
    create_topologies(
        input_layout("input", get_input_layout(p)),
        data("weights", get_mem(get_weights_layout(p))),
        data("in_lo", get_mem(get_single_element_layout(p), 0.0f)),
        data("in_hi", get_mem(get_single_element_layout(p), 2400.0f)),
        data("out_lo", get_mem(get_per_channel_layout(p), -100.f, 0)),
        data("out_hi", get_mem(get_per_channel_layout(p), 1, 100.f)),
        fully_connected("fc_prim", input_info("input"), "weights", "", data_types::f32, get_output_dim_size(p), get_input_weights_rank(p)),
        quantize("quantize", input_info("fc_prim"), input_info("in_lo"), input_info("in_hi"),
                 input_info("out_lo"), input_info("out_hi"), 256, data_types::u8),
        reorder("reorder_bfyx", input_info("quantize"), p.default_format, data_types::f32)
    );

    tolerance = 1.f;
    execute(p);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_int8_quantize_u8_input_range, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    fully_connected_test_params{ CASE_FC_U8S8_1, 2, 3 },
    fully_connected_test_params{ CASE_FC_U8S8_3D_1, 2, 3 },
}));

class fc_int8_quantize_u8 : public FullyConnectedFusingTest {};
TEST_P(fc_int8_quantize_u8, basic) {
    auto p = GetParam();
    create_topologies(
        input_layout("input", get_input_layout(p)),
        data("weights", get_mem(get_weights_layout(p))),
        data("bias", get_mem(get_bias_layout(p))),
        data("in_lo", get_mem(get_per_channel_layout(p), min_random, 0)),
        data("in_hi", get_mem(get_per_channel_layout(p), 1, max_random)),
        data("out_lo", get_mem(get_single_element_layout(p), 0)),
        data("out_hi", get_mem(get_single_element_layout(p), 255)),
        fully_connected("fc_prim", input_info("input"), "weights", "bias", data_types::f32, get_output_dim_size(p), get_input_weights_rank(p)),
        quantize("quantize", input_info("fc_prim"), input_info("in_lo"), input_info("in_hi"),
                 input_info("out_lo"), input_info("out_hi"), 256, data_types::u8),
        reorder("reorder_bfyx", input_info("quantize"), p.default_format, data_types::f32)
    );

    tolerance = 1.f;
    execute(p);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_int8_quantize_u8, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    fully_connected_test_params{ CASE_FC_U8S8_1, 2, 3 },
    fully_connected_test_params{ CASE_FC_U8S8_2, 2, 3 },
    fully_connected_test_params{ CASE_FC_U8S8_3, 2, 3 },
    fully_connected_test_params{ CASE_FC_U8S8_3D_1, 2, 3 },
    fully_connected_test_params{ CASE_FC_U8S8_3D_2, 2, 3 },
    fully_connected_test_params{ CASE_FC_U8S8_3D_3, 2, 3 },
}));

class fc_int8_eltwise_quantize_i8 : public FullyConnectedFusingTest {};
TEST_P(fc_int8_eltwise_quantize_i8, basic) {
    auto p = GetParam();
    create_topologies(
        input_layout("input", get_input_layout(p)),
        data("weights", get_mem(get_weights_layout(p))),
        data("bias", get_mem(get_bias_layout(p))),
        data("in_lo", get_mem(get_per_channel_layout(p), min_random, 0)),
        data("in_hi", get_mem(get_per_channel_layout(p), 1, max_random)),
        data("out_lo", get_mem(get_single_element_layout(p), -127)),
        data("out_hi", get_mem(get_single_element_layout(p), 127)),
        data("eltwise_data", get_mem(get_per_channel_layout(p), 1.0f / get_weights_layout(p).count() / 255)),
        fully_connected("fc_prim", input_info("input"), "weights", "bias", data_types::f32, get_output_dim_size(p), get_input_weights_rank(p)),
        eltwise("eltwise", { input_info("fc_prim"), input_info("eltwise_data") }, eltwise_mode::prod),
        quantize("quantize", input_info("eltwise"), input_info("in_lo"), input_info("in_hi"),
                 input_info("out_lo"), input_info("out_hi"), 255, data_types::i8),
        reorder("reorder_bfyx", input_info("quantize"), p.default_format, data_types::f32)
    );

    tolerance = 1e-5f;
    execute(p);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_int8_eltwise_quantize_i8, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    fully_connected_test_params{ CASE_FC_U8S8_1, 2, 4 },
    fully_connected_test_params{ CASE_FC_U8S8_2, 2, 4 },
    fully_connected_test_params{ CASE_FC_U8S8_3, 2, 4 },
    fully_connected_test_params{ CASE_FC_U8S8_3D_1, 2, 4 },
    fully_connected_test_params{ CASE_FC_U8S8_3D_2, 2, 4 },
    fully_connected_test_params{ CASE_FC_U8S8_3D_3, 2, 4 },
}));

class fc_int8_eltwise_quantize_i8_dynamic : public FullyConnectedFusingTest {};

TEST_P(fc_int8_eltwise_quantize_i8_dynamic, basic) {
    auto p = GetParam();

    auto test_input_layout = get_input_layout(p);
    auto input_layout_dyn = layout{ov::PartialShape::dynamic(test_input_layout.get_partial_shape().size()), test_input_layout.data_type, test_input_layout.format};

    create_topologies(
        input_layout("input", input_layout_dyn),
        data("weights", get_mem(get_weights_layout(p))),
        data("bias", get_mem(get_bias_layout(p))),
        data("in_lo", get_mem(get_per_channel_layout(p), min_random, 0)),
        data("in_hi", get_mem(get_per_channel_layout(p), 1, max_random)),
        data("out_lo", get_mem(get_single_element_layout(p), -127)),
        data("out_hi", get_mem(get_single_element_layout(p), 127)),
        data("eltwise_data", get_mem(get_per_channel_layout(p), 1.0f / get_weights_layout(p).count() / 255)),
        fully_connected("fc_prim", input_info("input"), "weights", "bias", data_types::f32, get_output_dim_size(p), get_input_weights_rank(p)),
        eltwise("eltwise", { input_info("fc_prim"), input_info("eltwise_data") }, eltwise_mode::prod),
        quantize("quantize", input_info("eltwise"), input_info("in_lo"), input_info("in_hi"),
                 input_info("out_lo"), input_info("out_hi"), 255, data_types::i8),
        reorder("reorder_bfyx", input_info("quantize"), p.default_format, data_types::f32)
    );

    bool is_dynamic = true;
    cfg_not_fused.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    cfg_fused.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    tolerance = 1e-5f;
    execute(p, is_dynamic);
}


INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_int8_eltwise_quantize_i8_dynamic, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    fully_connected_test_params{ CASE_FC_U8S8_1, 2, 4 },
    fully_connected_test_params{ CASE_FC_U8S8_3D_2, 2, 4 },
}));


class fc_int8_eltwise_activation_quantize_i8 : public FullyConnectedFusingTest {};
TEST_P(fc_int8_eltwise_activation_quantize_i8, basic) {
    // TODO: Fix me, refer PR(#15873)
    if (engine.get_device_info().supports_immad)
        return;
    auto p = GetParam();
    create_topologies(
        input_layout("input", get_input_layout(p)),
        data("weights", get_mem(get_weights_layout(p))),
        data("bias", get_mem(get_bias_layout(p))),
        data("in_lo", get_mem(get_per_channel_layout(p), min_random, 0)),
        data("in_hi", get_mem(get_per_channel_layout(p), 1, max_random)),
        data("out_lo", get_mem(get_single_element_layout(p), -127)),
        data("out_hi", get_mem(get_single_element_layout(p), 127)),
        data("eltwise_data", get_mem(get_per_channel_layout(p), 1.0f / get_weights_layout(p).count() / 255)),
        fully_connected("fc_prim", input_info("input"), "weights", "bias", data_types::f32, get_output_dim_size(p), get_input_weights_rank(p)),
        eltwise("eltwise", { input_info("fc_prim"), input_info("eltwise_data") }, eltwise_mode::prod),
        activation("activation_eltwise", input_info("eltwise"), activation_func::exp),
        quantize("quantize", input_info("activation_eltwise"), input_info("in_lo"), input_info("in_hi"),
                 input_info("out_lo"), input_info("out_hi"), 255, data_types::i8),
        reorder("reorder_bfyx", input_info("quantize"), p.default_format, data_types::f32)
    );

    tolerance = 1e-5f;
    execute(p);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_int8_eltwise_activation_quantize_i8, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    fully_connected_test_params{ CASE_FC_U8S8_1, 2, 5 },
    fully_connected_test_params{ CASE_FC_U8S8_2, 2, 5 },
    fully_connected_test_params{ CASE_FC_U8S8_3, 2, 5 },

    fully_connected_test_params{ CASE_FC_U8S8_3D_1, 2, 5 },
    fully_connected_test_params{ CASE_FC_U8S8_3D_2, 2, 5 },
    fully_connected_test_params{ CASE_FC_U8S8_3D_3, 2, 5 },

    fully_connected_test_params{ CASE_FC_FP32_3D_1, 3, 5 },
    fully_connected_test_params{ CASE_FC_FP32_3D_2, 3, 5 },
    fully_connected_test_params{ CASE_FC_FP32_3D_3, 3, 5 },
}));

#ifdef ENABLE_ONEDNN_FOR_GPU

// FC onednn sum case
class fc_int8_inputs_fused_fp32_sum : public FullyConnectedFusingTestOneDNN {
public:
    void run_test(bool is_caching_test = false) {
        auto p = GetParam();
        auto shift_layout = layout{ ov::PartialShape{p.weights_shape[0]}, p.default_type, p.default_format };

        create_topologies(
            input_layout("input", get_input_layout(p)),
            data("weights", get_mem(get_weights_layout(p))),
            data("bias", get_mem(get_bias_layout(p))),
            data("shift_data", get_mem(shift_layout, 1)),
            fully_connected("fc_prim", input_info("input"), "weights", "bias", cldnn::data_types::f32, get_output_dim_size(p), get_input_weights_rank(p)),
            eltwise("shift", { input_info("fc_prim"), input_info("shift_data") }, eltwise_mode::sum, cldnn::data_types::f32),
            crop("crop", input_info("shift"), get_output_layout(p).get_tensor(), { 0, 0, 0, 0 }),
            reorder("reorder_bfyx", input_info("crop"), p.default_format, data_types::f32)
        );

        tolerance = 1.f;
        execute(p, is_caching_test);
    }
};

TEST_P(fc_int8_inputs_fused_fp32_sum, basic) {
    run_test(false);
}

TEST_P(fc_int8_inputs_fused_fp32_sum, basic_cached) {
    run_test(true);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_int8_inputs_fused_fp32_sum, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    // OneDNN has issue with small shapes - ticket 7064
    // fully_connected_test_params{ CASE_FC_U8S8_3D_1, 2, 4 },
    // fully_connected_test_params{ CASE_FC_U8S8_3D_2, 2, 4 },
    fully_connected_test_params{ CASE_FC_U8S8_3D_4, 2, 4 },
}));


class fc_fp16_eltwise_add : public FullyConnectedFusingTestOneDNN {
public:
    void run_test(bool is_caching_test = false) {
        auto p = GetParam();
        create_topologies(
            input_layout("input", get_input_layout(p)),
            data("weights", get_mem(get_weights_layout(p), -1, 1)),
            data("bias", get_mem(get_bias_layout(p), -2, 2)),
            data("eltwise_data", get_mem(get_per_channel_layout(p), 1, 9)),
            fully_connected("fc_prim", input_info("input"), "weights", "bias", get_output_dim_size(p)),
            eltwise("eltwise", { input_info("fc_prim"), input_info("eltwise_data") }, eltwise_mode::sum),
            reorder("reorder_bfyx", input_info("eltwise"), p.default_format, data_types::f32)
        );

        tolerance = 1e-2f;
        execute(p, is_caching_test);
    }
};

TEST_P(fc_fp16_eltwise_add, basic) {
    run_test(false);
}

TEST_P(fc_fp16_eltwise_add, basic_cached) {
    run_test(true);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_fp16_eltwise_add, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    fully_connected_test_params{ CASE_FC_FP16_1, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP16_2, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP16_3, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP16_4, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP16_5, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP16_6, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP16_7, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP16_3D_1, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP16_3D_2, 2, 3 },
}));

class fc_fp16_eltwise_add_full_tensor : public FullyConnectedFusingTestOneDNN {
public:
    void run_test(bool is_caching_test = false) {
        auto p = GetParam();
        create_topologies(
            input_layout("input", get_input_layout(p)),
            input_layout("input2", get_output_layout(p)),
            data("weights", get_mem(get_weights_layout(p), -1, 1)),
            data("bias", get_mem(get_bias_layout(p), -2, 2)),
            activation("activation", input_info("input2"), activation_func::relu),
            fully_connected("fc_prim", input_info("input"), "weights", "bias", get_output_dim_size(p)),
            eltwise("eltwise", { input_info("fc_prim"), input_info("activation") }, eltwise_mode::sum),
            reorder("reorder_bfyx", input_info("eltwise"), p.default_format, data_types::f16)
        );

        extra_inputs["input2"] = get_output_layout(p);

        tolerance = 1e-2f;
        execute(p, is_caching_test);
    }
};

TEST_P(fc_fp16_eltwise_add_full_tensor, basic) {
    run_test(false);
}

TEST_P(fc_fp16_eltwise_add_full_tensor, basic_cached) {
    run_test(true);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_fp16_eltwise_add_full_tensor, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    fully_connected_test_params{ CASE_FC_FP16_2, 4, 5 },
    fully_connected_test_params{ CASE_FC_FP16_3D_1, 4, 5 },
}));

class fc_fp16_eltwise_add_dynamic : public FullyConnectedFusingTestOneDNN {};
TEST_P(fc_fp16_eltwise_add_dynamic, basic) {
    auto p = GetParam();
    auto test_input_layout = get_input_layout(p);
    auto dynamic_input_layout = layout{ov::PartialShape::dynamic(test_input_layout.get_partial_shape().size()), test_input_layout.data_type, test_input_layout.format};
    create_topologies(
        input_layout("input", dynamic_input_layout),
        data("weights", get_mem(get_weights_layout(p))),
        data("bias", get_mem(get_bias_layout(p))),
        data("eltwise_data", get_mem(get_per_channel_layout(p), 1, 9)),
        fully_connected("fc_prim", input_info("input"), "weights", "bias", get_output_dim_size(p)),
        eltwise("eltwise", { input_info("fc_prim"), input_info("eltwise_data") }, eltwise_mode::sum),
        reorder("reorder_bfyx", input_info("eltwise"), p.default_format, data_types::f32)
    );

    bool is_dynamic = true;
    cfg_not_fused.set_property(ov::intel_gpu::allow_new_shape_infer(is_dynamic));
    tolerance = 1e-2f;
    execute(p, false, is_dynamic);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_fp16_eltwise_add_dynamic, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    fully_connected_test_params{ CASE_FC_FP16_3, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP16_4, 2, 3 }
}));

class fc_fp16_eltwise_prod_unfused_dynamic : public FullyConnectedFusingTestOneDNN {};
TEST_P(fc_fp16_eltwise_prod_unfused_dynamic, basic) {
    auto p = GetParam();
    auto test_input_layout = get_input_layout(p);
    auto dynamic_input_layout = layout{ov::PartialShape::dynamic(test_input_layout.get_partial_shape().size()), test_input_layout.data_type, test_input_layout.format};
    auto data_layout = layout{ ov::PartialShape{p.out_shape[0], 1}, p.default_type, p.default_format };
    create_topologies(
        input_layout("input", dynamic_input_layout),
        data("weights", get_mem(get_weights_layout(p), -1, 1)),
        data("bias", get_mem(get_bias_layout(p), -2, 2)),
        data("eltwise_data", get_mem(data_layout, -1, 1)),
        fully_connected("fc_prim", input_info("input"), "weights", "bias", get_output_dim_size(p)),
        eltwise("eltwise", { input_info("fc_prim"), input_info("eltwise_data") }, eltwise_mode::prod),
        reorder("reorder_bfyx", input_info("eltwise"), p.default_format, data_types::f32)
    );

    bool is_dynamic = true;
    cfg_not_fused.set_property(ov::intel_gpu::allow_new_shape_infer(is_dynamic));
    tolerance = 0.5f;
    execute(p, false, is_dynamic);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_fp16_eltwise_prod_unfused_dynamic, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    fully_connected_test_params{ CASE_FC_FP16_3, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP16_4, 2, 3 }
}));

class fc_compressed_int8_bias_eltwise_quantize_u8_onednn : public FullyConnectedFusingTestOneDNN {};
TEST_P(fc_compressed_int8_bias_eltwise_quantize_u8_onednn, basic) {
    auto p = GetParam();
    auto test_input_layout = get_input_layout(p);

    auto supports_immad = engine.get_device_info().supports_immad;
    auto dcomp_zp_name = supports_immad ? "dcomp_zp" : "";

    auto fc_prim = fully_connected("fc_prim", input_info("input"), "weights", "", "scale", dcomp_zp_name, data_types::f16, get_output_dim_size(p), get_input_weights_rank(p));
    fc_prim.decompression_zero_point_scalar = 8.0f;

    // onednn FC supports scalar ZP for int4 compressed weight.
    auto dcomp_zp_layout = layout{ {1, 1, 1, 1}, data_types::u8, format::bfyx };

    create_topologies(
        input_layout("input", get_input_layout(p)),
        data("weights", get_mem(get_weights_layout(p))),
        data("scale", get_mem(get_scale_layout(p, 128))),
        data("bias", get_mem(get_bias_layout(p))),
        data("dcomp_zp", get_mem(dcomp_zp_layout, 8.0f)),
        data("eltwise_data", get_mem(get_per_channel_layout(p), 1, 9)),
        data("in_lo", get_mem(get_per_channel_layout(p), -2, -2)),
        data("in_hi", get_mem(get_per_channel_layout(p), 2, 2)),
        data("out_lo", get_mem(get_single_element_layout(p), 0)),
        data("out_hi", get_mem(get_single_element_layout(p), 255)),
        fc_prim,
        eltwise("bias_add", { input_info("fc_prim"), input_info("bias") }, eltwise_mode::sum),
        eltwise("eltwise", { input_info("bias_add"), input_info("eltwise_data") }, eltwise_mode::sum),
        quantize("quantize", input_info("eltwise"), input_info("in_lo"), input_info("in_hi"),
                 input_info("out_lo"), input_info("out_hi"), 256, data_types::u8),
        reorder("reorder_bfyx", input_info("quantize"), p.default_format, data_types::f32)
    );

    bool is_dynamic = false;
    cfg_not_fused.set_property(ov::intel_gpu::allow_new_shape_infer(is_dynamic));
    cfg_not_fused.set_property(ov::hint::dynamic_quantization_group_size(0));
    tolerance = 1.0f;
    execute(p, false, is_dynamic);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_compressed_int8_bias_eltwise_quantize_u8_onednn, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    fully_connected_test_params{ CASE_FC_FP16_INT8_COMP_1, 2, 5 },
    fully_connected_test_params{ CASE_FC_FP16_3D_INT8_COMP_1, 2, 5 },
}));

class fc_compressed_dyn_quan_and_quantized : public FullyConnectedFusingTestOneDNN {};
TEST_P(fc_compressed_dyn_quan_and_quantized, basic) {
    auto p = GetParam();
    auto test_input_layout = get_input_layout(p);

    if (!engine.get_device_info().supports_immad)
        return;

    auto fc_prim_fused = fully_connected("fc_prim", input_info("dyn_quan", 0), "weights", "", "scale", "", input_info("dyn_quan", 1), input_info("", 0), input_info("", 0), data_types::f16, get_output_dim_size(p), get_input_weights_rank(p));
    auto fc_prim_unfused = fully_connected("fc_prim", input_info("input"), "weights", "", "scale", "", data_types::f16, get_output_dim_size(p), get_input_weights_rank(p));
    auto weights = data("weights", get_mem(get_weights_layout(p)));
    auto scale = data("scale", get_mem(get_scale_layout(p, 128), 0.05f));
    auto in_lo = data("in_lo", get_mem(get_per_channel_layout(p), -200.f));
    auto in_hi = data("in_hi", get_mem(get_per_channel_layout(p), 200.f));
    auto out_lo = data("out_lo", get_mem(get_single_element_layout(p), 0));
    auto out_hi = data("out_hi", get_mem(get_single_element_layout(p), 255));

    fc_prim_fused.decompression_zero_point_scalar = 8.0f;
    fc_prim_unfused.decompression_zero_point_scalar = 8.0f;

    ov::op::internal::DynamicQuantize::Attributes dyn_quan_attr;
    dyn_quan_attr.group_sizes = std::vector<uint64_t>(get_output_dim_size(p) - 1, 1);
    dyn_quan_attr.group_sizes.emplace_back(get_input_layout(p).feature()); // per-token quantization
    dyn_quan_attr.scale_dt = ov::element::f16;
    dyn_quan_attr.quantization_dt = ov::element::i8;

    topology_fused.add(
        input_layout("input", get_input_layout(p)),
        weights, scale, in_lo, in_hi, out_lo, out_hi,
        dynamic_quantize("dyn_quan", input_info("input"), dyn_quan_attr, 2),
        fc_prim_fused,
        quantize("quantize", input_info("fc_prim"), input_info("in_lo"), input_info("in_hi"),
                 input_info("out_lo"), input_info("out_hi"), 256, data_types::u8),
        reorder("reorder_bfyx", input_info("quantize"), p.default_format, data_types::f32)
    );

    // Non-fused does not have dyn_quan because it will use cldnn FC
    topology_non_fused.add(
        input_layout("input", get_input_layout(p)),
        weights, scale, in_lo, in_hi, out_lo, out_hi,
        fc_prim_unfused,
        quantize("quantize", input_info("fc_prim"), input_info("in_lo"), input_info("in_hi"),
                 input_info("out_lo"), input_info("out_hi"), 256, data_types::u8),
        reorder("reorder_bfyx", input_info("quantize"), p.default_format, data_types::f32)
    );


    cfg_not_fused.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    cfg_fused.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    tolerance = 10.0f;  // tolerance is OK to be high because it is supposed to have high error due to dyn_quan
    execute(p, false, true);
}

#define CASE_FC_FP16_INT8_COMP_DYN_QUAN { 64, 128 }, { 64, 128 }, { 128, 128 }, data_types::f16, format::bfyx, data_types::u8, format::oiyx, data_types::f16, format::bfyx
INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_compressed_dyn_quan_and_quantized, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    fully_connected_test_params{ CASE_FC_FP16_INT8_COMP_DYN_QUAN, 3, 3 },
}));

class fc_compressed_dyn_quan_aligned_outputs : public FullyConnectedFusingTestOneDNN {};
TEST_P(fc_compressed_dyn_quan_aligned_outputs, precomputed_reduction) {
    auto p = GetParam();
    if (!engine.get_device_info().supports_immad)
        GTEST_SKIP();

    auto input_mem = get_mem(get_input_layout(p), -1, 1);
    auto weights = data("weights", get_mem(get_weights_layout(p)));
    auto scale = data("scale", get_mem(get_scale_layout(p, 128), 0.05f));

    dynamic_quantize::Attributes attrs;
    attrs.group_sizes = {1, 128};
    attrs.quantization_dt = data_types::i8;
    attrs.scale_dt = data_types::f16;
    attrs.precomputed_reduction = true;
    attrs.precomputed_reduction_dt = data_types::i32;

    auto fc = fully_connected("fc_prim", input_info("dyn_quan", 0), "weights", "", "scale", "",
                              input_info("dyn_quan", 1), input_info(""), input_info(""),
                              data_types::f16, 2, 2);
    fc.decompression_zero_point_scalar = 8.0f;

    topology topology(input_layout("input", layout{ov::PartialShape{-1, 128}, data_types::f16, format::bfyx}),
                      weights, scale, dynamic_quantize("dyn_quan", input_info("input"), attrs, 2, 128), fc,
                      reorder("reduction", input_info("dyn_quan", 2), layout{ov::PartialShape{97, 1}, data_types::i32, format::bfyx}));
    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    ov::intel_gpu::ImplementationDesc fc_impl = {format::bfyx, "", impl_types::onednn};
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"fc_prim", fc_impl}}));

    auto network = get_network(engine, topology, config, get_test_stream_ptr(config), false);
    network->set_input_data("input", input_mem);
    network->execute();

    auto fc_inst = network->get_primitive("fc_prim");
    auto dq_inst = network->get_primitive("dyn_quan");
    const auto aligned_input = fc_inst->get_node().type()->get_fake_aligned_params(*fc_inst->get_impl_params()).input_layouts[0];
    const auto aligned_rows = aligned_input.get_shape()[0];
    ASSERT_GT(aligned_rows, 97);
    ASSERT_FALSE(dq_inst->can_be_optimized());
    ASSERT_NE(dq_inst->output_memory_ptr(1), nullptr);
    ASSERT_NE(dq_inst->output_memory_ptr(2), nullptr);
    EXPECT_GE(dq_inst->output_memory_ptr(1)->size(), aligned_rows * sizeof(ov::float16));
    EXPECT_GE(dq_inst->output_memory_ptr(2)->size(), aligned_rows * sizeof(int32_t));
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_compressed_dyn_quan_aligned_outputs, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    fully_connected_test_params{ {97, 128}, {97, 128}, {128, 128}, data_types::f16, format::bfyx,
                                 data_types::u8, format::oiyx, data_types::f16, format::bfyx, 0, 0 },
}));

class fc_compressed_int8_bias_dynamic_onednn : public FullyConnectedFusingTestOneDNN {};
TEST_P(fc_compressed_int8_bias_dynamic_onednn, basic) {
    auto p = GetParam();
    auto test_input_layout = get_input_layout(p);
    auto dynamic_input_layout = layout{ov::PartialShape::dynamic(test_input_layout.get_partial_shape().rank()), test_input_layout.data_type, test_input_layout.format};

    auto supports_immad = engine.get_device_info().supports_immad;
    auto dcomp_zp_name = supports_immad ? "dcomp_zp" : "";

    auto fc_prim = fully_connected("fc_prim", input_info("input"), "weights", "", "scale", dcomp_zp_name, data_types::f16, get_output_dim_size(p), get_input_weights_rank(p));
    fc_prim.decompression_zero_point_scalar = 8.0f;

    // onednn FC supports scalar ZP for int4 compressed weight.
    auto dcomp_zp_layout = layout{ {1, 1, 1, 1}, data_types::u8, format::bfyx };

    create_topologies(
        input_layout("input", dynamic_input_layout),
        data("weights", get_mem(get_weights_layout(p))),
        data("scale", get_mem(get_scale_layout(p, 128))),
        data("bias", get_mem(get_bias_layout(p))),
        data("dcomp_zp", get_mem(dcomp_zp_layout, 8.0f)),
        fc_prim,
        eltwise("bias_add", { input_info("fc_prim"), input_info("bias") }, eltwise_mode::sum),
        reorder("reorder_bfyx", input_info("bias_add"), p.default_format, data_types::f32)
    );

    bool is_dynamic = true;
    cfg_not_fused.set_property(ov::intel_gpu::allow_new_shape_infer(is_dynamic));
    cfg_not_fused.set_property(ov::hint::dynamic_quantization_group_size(0));
    tolerance = 1.0f;
    execute(p, false, is_dynamic);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_compressed_int8_bias_dynamic_onednn, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    fully_connected_test_params{ CASE_FC_FP16_INT4_COMP_1, 2, 3 },
}));

class fc_compressed_int8_bias_prod_unfused_dynamic_onednn : public FullyConnectedFusingTestOneDNN {};
TEST_P(fc_compressed_int8_bias_prod_unfused_dynamic_onednn, basic) {
    // Unfusion will happen because of this mul_data_shape
    auto p = GetParam();
    auto test_input_layout = get_input_layout(p);
    auto feature_len = test_input_layout.get_partial_shape()[-1].get_length();   // This is per-token quantization. feature_len == group_size
    auto dynamic_input_layout = layout{ov::PartialShape::dynamic(test_input_layout.get_partial_shape().rank()), test_input_layout.data_type, test_input_layout.format};

    ov::PartialShape mul_data_partial_shape;
    mul_data_partial_shape.emplace_back(2);
    for (size_t i = 0; i < p.in_shape.size() - 1; i++)
        mul_data_partial_shape.emplace_back(1);

    auto mul_data_shape = layout{ mul_data_partial_shape, p.default_type, p.default_format };

    auto dcomp_zp_name = "";
    auto dyn_quan_precompute = input_info("", 0);

    auto fc_prim = fully_connected("fc_prim", input_info("input"), "weights", "", "scale", dcomp_zp_name, data_types::f16, get_output_dim_size(p), get_input_weights_rank(p));
    auto fc_prim_dyn_quan = fully_connected("fc_prim", input_info("dyn_quan", 0), "weights", "", "scale", dcomp_zp_name, input_info("dyn_quan", 1), input_info(""), dyn_quan_precompute, data_types::f16, get_output_dim_size(p), get_input_weights_rank(p));

    auto dcomp_zp_layout = layout{ {1, 1}, data_types::u8, format::bfyx };

    auto weights = data("weights", get_mem(get_weights_layout(p)));
    auto scale = data("scale", get_mem(get_scale_layout(p, feature_len)));
    auto dcomp_zp = data("dcomp_zp", get_mem(dcomp_zp_layout, 8.0f));
    auto mul_data = data("mul_data", get_mem(mul_data_shape, -2, 2));

    dynamic_quantize::Attributes dq_config;
    dq_config.quantization_dt = data_types::i8;
    dq_config.scale_dt = data_types::f16;
    dq_config.group_sizes = std::vector<uint64_t>(p.in_shape.size() - 1, 1);
    dq_config.group_sizes.push_back(feature_len);

    topology_non_fused.add(
        input_layout("input", dynamic_input_layout),
        weights,
        scale,
        dcomp_zp,
        mul_data,
        fc_prim,
        eltwise("mul", { input_info("fc_prim"), input_info("mul_data") }, eltwise_mode::prod),
        reorder("reorder_bfyx", input_info("mul"), p.default_format, data_types::f32)
    );

    topology_fused.add(
        input_layout("input", dynamic_input_layout),
        weights,
        scale,
        dcomp_zp,
        mul_data,
        // The input layout keeps every dimension dynamic, so the innermost length has to be passed
        // explicitly, otherwise the opt kernel cannot tell how many elements a group spans
        dynamic_quantize("dyn_quan", input_info("input"), dq_config, 3, feature_len),
        fc_prim_dyn_quan,
        eltwise("mul", { input_info("fc_prim"), input_info("mul_data") }, eltwise_mode::prod),
        reorder("reorder_bfyx", input_info("mul"), p.default_format, data_types::f32)
    );

    bool is_dynamic = true;
    cfg_fused.set_property(ov::intel_gpu::allow_new_shape_infer(is_dynamic));
    cfg_not_fused.set_property(ov::intel_gpu::allow_new_shape_infer(is_dynamic));
    tolerance = 1.0f;
    execute(p, false, is_dynamic);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_compressed_int8_bias_prod_unfused_dynamic_onednn, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    fully_connected_test_params{ CASE_FC_FP16_INT4_COMP_3D_1, 2, 3 },   // dyn_quan is skipeed at runtime
    fully_connected_test_params{ CASE_FC_FP16_INT4_COMP_3D_2, 2, 3 },   // dyn_quan is skipped at runtime
    fully_connected_test_params{ CASE_FC_FP16_INT4_COMP_3D_3, 3, 3 },   // dyn_quan is not skipped
}));

class fc_fp16_eltwise_sub : public FullyConnectedFusingTestOneDNN {
public:
    void run_test(bool is_caching_test = false) {
        auto p = GetParam();
        create_topologies(
            input_layout("input", get_input_layout(p)),
            data("weights", get_mem(get_weights_layout(p))),
            data("bias", get_mem(get_bias_layout(p))),
            data("eltwise_data", get_mem(get_per_channel_layout(p), 1, 9)),
            fully_connected("fc_prim", input_info("input"), "weights", "bias", get_output_dim_size(p)),
            eltwise("eltwise", { input_info("fc_prim"), input_info("eltwise_data") }, eltwise_mode::sub),
            reorder("reorder_bfyx", input_info("eltwise"), p.default_format, data_types::f32)
        );

        tolerance = 1e-1f;
        execute(p, is_caching_test);
    }
};

TEST_P(fc_fp16_eltwise_sub, basic) {
    run_test(false);
}

TEST_P(fc_fp16_eltwise_sub, basic_cached) {
    run_test(true);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_fp16_eltwise_sub, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    fully_connected_test_params{ CASE_FC_FP16_1, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP16_2, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP16_3, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP16_3D_1, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP16_3D_2, 2, 3 },
}));

class fc_fp16_eltwise_prod : public FullyConnectedFusingTestOneDNN {
public:
    void run_test(bool is_caching_test = false) {
        auto p = GetParam();
        create_topologies(
            input_layout("input", get_input_layout(p)),
            data("weights", get_mem(get_weights_layout(p))),
            data("bias", get_mem(get_bias_layout(p))),
            data("eltwise_data", get_mem(get_per_channel_layout(p), 1, 9)),
            fully_connected("fc_prim", input_info("input"), "weights", "bias", get_output_dim_size(p)),
            eltwise("eltwise", { input_info("fc_prim"), input_info("eltwise_data") }, eltwise_mode::prod),
            reorder("reorder_bfyx", input_info("eltwise"), p.default_format, data_types::f32)
        );

        tolerance = 1e-1f;
        execute(p, is_caching_test);
    }
};

TEST_P(fc_fp16_eltwise_prod, basic) {
    run_test(false);
}

TEST_P(fc_fp16_eltwise_prod, basic_cached) {
    run_test(true);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_fp16_eltwise_prod, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    fully_connected_test_params{ CASE_FC_FP16_1, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP16_2, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP16_3, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP16_3D_1, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP16_3D_2, 2, 3 },
}));

class fc_fp16_eltwise_sum : public FullyConnectedFusingTestOneDNN {
public:
    void run_test(bool is_caching_test = false) {
        auto p = GetParam();
        create_topologies(
            input_layout("input", get_input_layout(p)),
            data("weights", get_mem(get_weights_layout(p))),
            data("bias", get_mem(get_bias_layout(p))),
            data("eltwise_data", get_mem(get_output_layout(p))),
            fully_connected("fc_prim", input_info("input"), "weights", "bias", get_output_dim_size(p)),
            eltwise("sum", { input_info("fc_prim"), input_info("eltwise_data") }, eltwise_mode::sum),
            reorder("reorder_bfyx", input_info("sum"), p.default_format, data_types::f32)
        );

        tolerance = 1e-1f;
        execute(p, is_caching_test);
    }
};

TEST_P(fc_fp16_eltwise_sum, basic) {
    run_test(false);
}

TEST_P(fc_fp16_eltwise_sum, basic_cached) {
    run_test(true);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_fp16_eltwise_sum, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    fully_connected_test_params{ CASE_FC_FP16_1, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP16_2, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP16_3, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP16_3D_1, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP16_3D_2, 2, 3 },
}));

class fc_fp32_activation_prelu_per_oc : public FullyConnectedFusingTestOneDNN {};
TEST_P(fc_fp32_activation_prelu_per_oc, basic) {
    auto p = GetParam();
    create_topologies(
        input_layout("input", get_input_layout(p)),
        data("weights", get_mem(get_weights_layout(p))),
        data("bias", get_mem(get_bias_layout(p))),
        data("prelu_slope", get_mem(get_bias_layout(p))), // 1d slope
        fully_connected("fc_prim", input_info("input"), "weights", "bias", get_output_dim_size(p), get_input_weights_rank(p)),
        activation("activation", input_info("fc_prim"), "prelu_slope", activation_func::relu_negative_slope),
        reorder("reorder_bfyx", input_info("activation"), p.default_format, data_types::f32)
    );

    tolerance = 1e-5f;
    execute(p);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_fp32_activation_prelu_per_oc, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    fully_connected_test_params{ CASE_FC_FP32_1, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP32_4, 2, 3 }
}));

class fc_fp32_activation_prelu_common : public FullyConnectedFusingTestOneDNN {};
TEST_P(fc_fp32_activation_prelu_common, basic) {
    auto p = GetParam();
    create_topologies(
        input_layout("input", get_input_layout(p)),
        data("weights", get_mem(get_weights_layout(p))),
        data("bias", get_mem(get_bias_layout(p))),
        data("prelu_slope", get_mem(layout{ {1}, p.default_type, p.default_format })), // scalar slope
        fully_connected("fc_prim", input_info("input"), "weights", "bias", get_output_dim_size(p), get_input_weights_rank(p)),
        activation("activation", input_info("fc_prim"), "prelu_slope", activation_func::relu_negative_slope),
        reorder("reorder_bfyx", input_info("activation"), p.default_format, data_types::f32)
    );

    tolerance = 1e-5f;
    execute(p);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_fp32_activation_prelu_common, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    fully_connected_test_params{ CASE_FC_FP32_4, 2, 3 }
}));

class fc_fp32_activation_prelu_3d : public FullyConnectedFusingTestOneDNN {};
TEST_P(fc_fp32_activation_prelu_3d, basic) {
    auto p = GetParam();
    // auto bias_shape = p.out_shape.size() == 3 ? ov::PartialShape{1, p.out_shape[1], 1} : ov::PartialShape{1, p.out_shape[1]};
    // auto bias_layout = layout{ bias_shape, p.default_type, p.default_format };
    // auto prelu_shape = ov::PartialShape{p.out_shape[1]};
    // auto prelu_layout = layout{prelu_shape, p.default_type, p.default_format};
    create_topologies(
        input_layout("input", get_input_layout(p)),
        data("weights", get_mem(get_weights_layout(p))),
        data("bias", get_mem(get_bias_layout(p))),
        data("data", get_mem(get_bias_layout(p))),
        fully_connected("fc_prim", input_info("input"), "weights", "bias", get_output_dim_size(p), get_input_weights_rank(p)),
        activation("activation", input_info("fc_prim"), "data", activation_func::relu_negative_slope),
        reorder("reorder_bfyx", input_info("activation"), p.default_format, data_types::f32)
    );

    tolerance = 1e-5f;
    execute(p);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_fp32_activation_prelu_3d, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    fully_connected_test_params{ CASE_FC_FP32_3D_1, 2, 3 }
}));

class fc_fp32_activation_relu : public FullyConnectedFusingTestOneDNN {};
TEST_P(fc_fp32_activation_relu, basic) {
    auto p = GetParam();
    create_topologies(
        input_layout("input", get_input_layout(p)),
        data("weights", get_mem(get_weights_layout(p))),
        data("bias", get_mem(get_bias_layout(p))),
        fully_connected("fc_prim", input_info("input"), "weights", "bias", get_output_dim_size(p), get_input_weights_rank(p)),
        activation("activation", input_info("fc_prim"), activation_func::relu_negative_slope),
        reorder("reorder_bfyx", input_info("activation"), p.default_format, data_types::f32)
    );

    tolerance = 1e-5f;
    execute(p);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_fp32_activation_relu, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    fully_connected_test_params{ CASE_FC_FP32_1, 2, 3 }
}));

class fc_fp16_eltwise_prod_mul_inplace_basic : public FullyConnectedFusingTestOneDNN {};
TEST_P(fc_fp16_eltwise_prod_mul_inplace_basic, matches_unfused_reference) {
    auto p = GetParam();
    create_topologies(
        input_layout("input", get_input_layout(p)),
        input_layout("extra_mul", get_output_layout(p)),
        data("weights", get_mem(get_weights_layout(p))),
        fully_connected("fc_prim", input_info("input"), "weights", "", get_output_dim_size(p)),
        eltwise("mul", {input_info("fc_prim"), input_info("extra_mul")}, eltwise_mode::prod),
        reorder("reorder_bfyx", input_info("mul"), p.default_format, data_types::f16));

    extra_inputs["extra_mul"] = get_output_layout(p);
    tolerance = 1e-2f;
    execute(p);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_fp16_eltwise_prod_mul_inplace_basic, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    fully_connected_test_params{ CASE_FC_FP16_2, 3, 4 },
    fully_connected_test_params{ CASE_FC_FP16_3, 3, 4 },
    fully_connected_test_params{ CASE_FC_FP16_3D_1, 3, 4 },
}));

class fc_s8_u8_fp16_eltwise_prod_mul_inplace : public FullyConnectedFusingTestOneDNN {
public:
    layout get_output_layout(fully_connected_test_params& p) {
        return layout{ p.out_shape, p.default_type, p.default_format };
    }
};

TEST_P(fc_s8_u8_fp16_eltwise_prod_mul_inplace, matches_unfused_reference) {
    auto p = GetParam();
    create_topologies(
        input_layout("input", get_input_layout(p)),
        input_layout("extra_mul", get_output_layout(p)),
        data("weights", get_mem(get_weights_layout(p))),
        fully_connected("fc_prim", input_info("input"), "weights", "", data_types::f16, get_output_dim_size(p), get_input_weights_rank(p)),
        eltwise("mul", {input_info("fc_prim"), input_info("extra_mul")}, eltwise_mode::prod),
        reorder("reorder_bfyx", input_info("mul"), p.default_format, data_types::f16));
    extra_inputs["extra_mul"] = get_output_layout(p);
    tolerance = 1e-2f;
    execute(p);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_s8_u8_fp16_eltwise_prod_mul_inplace, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    fully_connected_test_params{ CASE_FC_S8U8_FP16_1, 3, 4 },
    fully_connected_test_params{ CASE_FC_S8U8_FP16_2, 3, 4 },
}));

class fc_fp16_eltwise_prod_mul_mul_inplace : public FullyConnectedFusingTestOneDNN {};
TEST_P(fc_fp16_eltwise_prod_mul_mul_inplace, matches_unfused_reference) {
    auto p = GetParam();
    create_topologies(
        input_layout("input", get_input_layout(p)),
        input_layout("extra_mul1", get_output_layout(p)),
        input_layout("extra_mul2", get_output_layout(p)),
        data("weights", get_mem(get_weights_layout(p))),
        fully_connected("fc_prim", input_info("input"), "weights", "", get_output_dim_size(p)),
        eltwise("mul1", {input_info("fc_prim"), input_info("extra_mul1")}, eltwise_mode::prod),
        eltwise("mul2", {input_info("mul1"), input_info("extra_mul2")}, eltwise_mode::prod),
        reorder("reorder_bfyx", input_info("mul2"), p.default_format, data_types::f16));

    extra_inputs["extra_mul1"] = get_output_layout(p);
    extra_inputs["extra_mul2"] = get_output_layout(p);
    tolerance = 1e-2f;
    execute(p);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_fp16_eltwise_prod_mul_mul_inplace, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    fully_connected_test_params{ CASE_FC_FP16_3, 4, 6 },
}));
#endif

class fc_fp16_eltwise_add_ocl_dynamic : public FullyConnectedFusingTest {
public:
    void run_test() {
        auto p = GetParam();
        auto test_input_layout = get_input_layout(p);
        auto dynamic_input_layout = layout{ov::PartialShape::dynamic(test_input_layout.get_partial_shape().size()), test_input_layout.data_type, test_input_layout.format};
        auto eltwise_data_shape = p.out_shape.size() == 3 ? ov::PartialShape{1, 1, p.out_shape[2]} : ov::PartialShape{1, p.out_shape[1]};
        auto eltwise_data_layout = layout{eltwise_data_shape, p.default_type, p.default_format};
        create_topologies(
            input_layout("input", dynamic_input_layout),
            data("weights", get_mem(get_weights_layout(p))),
            data("bias", get_mem(get_bias_layout(p))),
            data("eltwise_data", get_mem(eltwise_data_layout, 1, 9)),
            fully_connected("fc_prim", input_info("input"), "weights", "bias", get_output_dim_size(p)),
            eltwise("eltwise", { input_info("fc_prim"), input_info("eltwise_data") }, eltwise_mode::sum),
            reorder("reorder_bfyx", input_info("eltwise"), p.default_format, data_types::f32)
        );

        tolerance = 1e-2f;
        execute(p, true);
    }
};

TEST_P(fc_fp16_eltwise_add_ocl_dynamic, basic) {
    if (engine.get_device_info().supports_immad)
        return;
    run_test();
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_fp16_eltwise_add_ocl_dynamic, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    fully_connected_test_params{ CASE_FC_FP16_1, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP16_2, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP16_3, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP16_4, 2, 3 },
    fully_connected_test_params{ DYN_CASE_FC_FP16_5, 2, 3 },
    fully_connected_test_params{ DYN_CASE_FC_FP16_6, 2, 3 },
    fully_connected_test_params{ DYN_CASE_FC_FP16_7, 2, 3 },
    fully_connected_test_params{ DYN_CASE_FC_FP16_3D_1, 2, 3 },
    fully_connected_test_params{ DYN_CASE_FC_FP16_3D_2, 2, 3 },
}));

class fc_fp16_swiglu_ocl : public FullyConnectedFusingTest {
protected:
    void run_test(bool is_dynamic, bool is_per_channel_quan) {
        auto p = GetParam();
        auto test_input_layout = get_input_layout(p);
        auto dynamic_input_layout =
            layout{ov::PartialShape::dynamic(test_input_layout.get_partial_shape().size()), test_input_layout.data_type, test_input_layout.format};
        int64_t swiglu_length = p.weights_shape[0].get_length()/2;
        auto fc_prim = fully_connected("fc_prim",
                                       input_info("input"),
                                       "weights",
                                       "",
                                       "scale",
                                       "",
                                       data_types::f16,
                                       get_output_dim_size(p),
                                       get_input_weights_rank(p));
        fc_prim.decompression_zero_point_scalar = 8.0f;
        auto group_size = is_per_channel_quan ? (p.in_shape.size() == 3 ? p.in_shape[2].get_length() : p.in_shape[1].get_length()) : 64;
        auto groups_num = p.in_shape.size() == 3 ? p.in_shape[2] / group_size : p.in_shape[1] / group_size;
        auto scale_shape = p.out_shape.size() == 3 ? ov::PartialShape{p.out_shape[2], groups_num} : ov::PartialShape{p.out_shape[1], groups_num};

        create_topologies(input_layout("input", is_dynamic ? dynamic_input_layout : test_input_layout),
                          data("weights", get_mem(get_weights_layout(p))),
                          data("scale", get_mem(layout{scale_shape, p.default_type, p.default_format}, 0.1)),
                          fc_prim,
                          swiglu("swiglu",
                                 input_info("fc_prim"),
                                 -1,
                                 swiglu_length,
                                 ov::op::internal::GLU::GluType::Swish,
                                 0,
                                 tensor()),
                          reorder("reorder_bfyx", input_info("swiglu"), p.default_format, data_types::f32));

        tolerance = 1.0f;
        execute(p, is_dynamic);
    }
};

TEST_P(fc_fp16_swiglu_ocl, basic_static) {
    if (engine.get_device_info().supports_immad)
        return;

    if (engine.get_device_info().execution_units_count < 128)
        return;
    run_test(false, false);
}

TEST_P(fc_fp16_swiglu_ocl, per_channel_quan_static) {
    if (engine.get_device_info().supports_immad)
        return;

    if (engine.get_device_info().execution_units_count < 128)
        return;
    run_test(false, true);
}

TEST_P(fc_fp16_swiglu_ocl, basic_dynamic) {
    if (engine.get_device_info().supports_immad)
        return;

    if (engine.get_device_info().execution_units_count < 128)
        return;
    run_test(true, false);
}

TEST_P(fc_fp16_swiglu_ocl, per_channel_quan_dynamic) {
    if (engine.get_device_info().supports_immad)
        return;

    if (engine.get_device_info().execution_units_count < 128)
        return;
    run_test(true, true);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_fp16_swiglu_ocl, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    fully_connected_test_params{ CASE_FC_FP16_INT4_SWIGLU_1, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP16_INT4_SWIGLU_2, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP16_INT4_SWIGLU_3, 2, 3 },
    fully_connected_test_params{ CASE_FC_FP16_INT4_SWIGLU_4, 2, 3 },
}));


class fc_imad_int8_eltwise_add_ocl_dynamic : public FullyConnectedFusingTest {
public:
    void run_test() {
        auto p = GetParam();
        auto test_input_layout = get_input_layout(p);

        auto dyn_input_pshape = ov::PartialShape::dynamic(test_input_layout.get_partial_shape().size());
        dyn_input_pshape[p.in_shape.size() - 1] = p.in_shape[p.in_shape.size() - 1];
        auto dynamic_input_layout = layout{dyn_input_pshape, test_input_layout.data_type, test_input_layout.format};

        auto eltwise_data_shape = p.out_shape.size() == 3 ? ov::PartialShape{1, 1, p.out_shape[2]} : ov::PartialShape{1, p.out_shape[1]};
        auto eltwise_data_layout = layout{eltwise_data_shape, p.default_type, p.default_format};

        create_topologies(
            input_layout("input", dynamic_input_layout),
            data("weights", get_mem(get_weights_layout(p))),
            data("bias", get_mem(get_bias_layout(p))),
            data("eltwise_data", get_mem(eltwise_data_layout, 1, 9)),
            fully_connected("fc_prim", input_info("input"), "weights", "bias", get_output_dim_size(p)),
            eltwise("eltwise", { input_info("fc_prim"), input_info("eltwise_data") }, eltwise_mode::sum),
            reorder("reorder_bfyx", input_info("eltwise"), p.default_format, data_types::f32)
        );

        ov::intel_gpu::ImplementationDesc fc_impl = { p.input_format, "fully_connected_gpu_imad", impl_types::ocl };
        cfg_fused.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ { "fc_prim", fc_impl } }));

        tolerance = default_tolerance(p.data_type);
        execute(p, true);
    }
};

TEST_P(fc_imad_int8_eltwise_add_ocl_dynamic, basic) {
    if (engine.get_device_info().supports_immad)
        return;
    run_test();
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_imad_int8_eltwise_add_ocl_dynamic, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    fully_connected_test_params{ CASE_FC_U8S8_1, 2, 3 },
    fully_connected_test_params{ CASE_FC_U8S8_4, 2, 3 },
}));

class fc_fp16_fuse_bias_and_find_eltwise_4d : public FullyConnectedFusingTest {
public:
    void run_test() {
        auto p = GetParam();
        auto test_input_layout = get_input_layout(p);
        auto in_layout = layout{ ov::PartialShape::dynamic(test_input_layout.get_partial_shape().size()),
                                 test_input_layout.data_type,
                                 test_input_layout.format };
        auto data_layout = layout{ p.out_shape, p.default_type, p.default_format };
        auto weight = layout{ { 29, 512 }, data_types::f16, format::bfyx };
        auto bias = layout{ { 1, 1, 1, 29 }, data_types::f16, format::bfyx };

        create_topologies(
            input_layout("input", in_layout),
            data("weights", get_mem(get_weights_layout(p))),
            data("data", get_mem(data_layout, 1, 9)),
            fully_connected("fc_prim", input_info("input"), "weights"),
            eltwise("add", { input_info("fc_prim"), input_info("data") }, eltwise_mode::sum),
            activation("relu", input_info("add"), activation_func::relu),
            reorder("reorder", input_info("relu"), p.default_format, data_types::f16)
        );

        tolerance = 1e-2f;
        execute(p, true);
    }
};

TEST_P(fc_fp16_fuse_bias_and_find_eltwise_4d, basic) {
    if (engine.get_device_info().supports_immad)
        return;
    run_test();
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_fp16_fuse_bias_and_find_eltwise_4d, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    fully_connected_test_params{ DYN_CASE_FC_FP16_4D_1, 2, 4 },
}));

// Verify that a chain exceeding the oneDNN post-op cap still produces numerically
// identical output. With the check moved to validate_impl, ALL post-ops fuse into
// the node, but validate_impl rejects the oneDNN impl when > 32 post-ops are present,
// causing the node to fall back to OCL which handles them all correctly.
#ifdef ENABLE_ONEDNN_FOR_GPU
class fc_fp16_eltwise_sum_post_op_cap : public FullyConnectedFusingTestOneDNN {
public:
    void run_test(int num_activations) {
        auto p = GetParam();

        if (!engine.get_device_info().supports_immad)
            GTEST_SKIP();

        static constexpr int num_post_ops = 33;
        const int num_sums = num_post_ops - num_activations;

        auto w_mem = get_mem(get_weights_layout(p), -1, 1);
        auto b_mem = get_mem(get_bias_layout(p), -2, 2);

        for (auto* topo : {&topology_fused, &topology_non_fused}) {
            topo->add(input_layout("input", get_input_layout(p)));
            topo->add(data("weights", w_mem));
            topo->add(data("bias", b_mem));
            topo->add(fully_connected("fc_prim", input_info("input"), "weights", "bias", get_output_dim_size(p)));
        }

        std::string prev = "fc_prim";
        for (int i = 0; i < num_activations; i++) {
            auto name = "activation_" + std::to_string(i);
            for (auto* topo : {&topology_fused, &topology_non_fused})
                topo->add(activation(name, input_info(prev), activation_func::relu));
            prev = name;
        }

        for (int i = 0; i < num_sums; i++) {
            auto dname = "sum_data_" + std::to_string(i);
            auto ename = "sum_" + std::to_string(i);
            auto d_mem = get_mem(get_per_channel_layout(p), 1, 9);
            for (auto* topo : {&topology_fused, &topology_non_fused}) {
                topo->add(data(dname, d_mem));
                topo->add(eltwise(ename, {input_info(prev), input_info(dname)}, eltwise_mode::sum));
            }
            prev = ename;
        }

        for (auto* topo : {&topology_fused, &topology_non_fused})
            topo->add(reorder("reorder_bfyx", input_info(prev), p.default_format, data_types::f32));

        auto input_prim = get_mem(get_input_layout(p), -1, 1);
        network network_not_fused(engine, topology_non_fused, cfg_not_fused);
        network network_fused(engine, topology_fused, cfg_fused);
        network_fused.set_input_data("input", input_prim);
        network_not_fused.set_input_data("input", input_prim);

        // All post-ops fuse into fc_prim. When the count exceeds the oneDNN cap,
        // validate_impl rejects the oneDNN impl so fc_prim runs on OCL, which still
        // produces the correct result (verified against the non-fused reference below).
        auto primitives_info = network_fused.get_primitives_info();
        auto fc_info = std::find_if(primitives_info.begin(), primitives_info.end(), [](const primitive_info& info) {
            return info.original_id == "fc_prim";
        });
        ASSERT_NE(fc_info, primitives_info.end());
        ASSERT_EQ(fc_info->c_fused_ids.size(), size_t(num_post_ops));
        for (int i = 0; i < num_activations; i++) {
            auto name = "activation_" + std::to_string(i);
            ASSERT_NE(std::find(fc_info->c_fused_ids.begin(), fc_info->c_fused_ids.end(), name), fc_info->c_fused_ids.end());
        }
        for (int i = 0; i < num_sums; i++) {
            auto name = "sum_" + std::to_string(i);
            ASSERT_NE(std::find(fc_info->c_fused_ids.begin(), fc_info->c_fused_ids.end(), name), fc_info->c_fused_ids.end());
        }

        auto outputs_ref = network_not_fused.execute();
        auto outputs_opt = network_fused.execute();

        ASSERT_EQ(outputs_ref.size(), size_t(1));
        ASSERT_EQ(outputs_opt.size(), size_t(1));
        auto val_ref = get_output_values_to_float(network_not_fused, outputs_ref.begin()->second);
        std::vector<float> val_opt;
        ASSERT_NO_THROW(val_opt = get_output_values_to_float(network_fused, outputs_opt.begin()->second));
        ASSERT_EQ(val_ref.size(), val_opt.size());
        for (size_t i = 0; i < val_ref.size(); i++)
            ASSERT_NEAR(val_ref[i], val_opt[i], 0.5f);
    }
};

TEST_P(fc_fp16_eltwise_sum_post_op_cap, basic) {
    run_test(0);
}

TEST_P(fc_fp16_eltwise_sum_post_op_cap, activation_chain) {
    run_test(4);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_fp16_eltwise_sum_post_op_cap, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    fully_connected_test_params{ CASE_FC_FP16_1, 0, 0 },
}));
#endif  // ENABLE_ONEDNN_FOR_GPU

/* ----------------------------------------------------------------------------------------------------- */
/* --------------------------------------- 4D FC cases ------------------------------------------------- */
/* ----------------------------------------------------------------------------------------------------- */
// OCL FC computes an FC with input_size > 3 on a 2D [B*H*W, N] view of its output, so fused op peers must be folded to 2D too.
#define CASE_FC_I8S8_4D_1 { 1, 4, 4, 32 }, { 1, 4, 4, 16 }, { 16, 32 }, data_types::i8, format::bfyx, data_types::i8, format::oiyx, data_types::f32, format::bfyx
#define CASE_FC_I8S8_4D_2 { 2, 3, 5, 64 }, { 2, 3, 5, 48 }, { 48, 64 }, data_types::i8, format::bfyx, data_types::i8, format::oiyx, data_types::f32, format::bfyx

namespace {
class FullyConnected4DFusingTest : public FullyConnectedFusingTest {
public:
    // Adds "input" (static, or dynamic [?, ?, ?, ?]), "weights" and "fc_prim" to both topologies
    void add_fc(fully_connected_test_params& p, bool dynamic) {
        auto in_layout = get_input_layout(p);
        if (dynamic) {
            in_layout.set_partial_shape(ov::PartialShape::dynamic(4));
        }
        create_topologies(input_layout("input", in_layout),
                          data("weights", get_mem(get_weights_layout(p))),
                          fully_connected("fc_prim", input_info("input"), "weights", "", p.default_type, get_output_dim_size(p), get_input_weights_rank(p)));
    }

    // Adds a quantize of "in_id" with the given input range layout and a per-tensor output range
    void add_quantize(fully_connected_test_params& p, const std::string& in_id, const layout& range_layout) {
        create_topologies(
            data("in_lo", get_mem(range_layout, -200000, -50000)),
            data("in_hi", get_mem(range_layout, 50000, 200000)),
            data("out_lo", get_mem(get_single_element_layout(p), -127)),
            data("out_hi", get_mem(get_single_element_layout(p), 127)),
            quantize("quantize", input_info(in_id), input_info("in_lo"), input_info("in_hi"), input_info("out_lo"), input_info("out_hi"), 255, data_types::i8));
    }

    void add_output(fully_connected_test_params& p, const std::string& in_id) {
        create_topologies(reorder("reorder_bfyx", input_info(in_id), p.default_format, data_types::f32));
    }

    void force_ocl_fc() {
        ov::intel_gpu::ImplementationDesc fc_impl = {format::bfyx, "", impl_types::ocl};
        cfg_fused.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"fc_prim", fc_impl}}));
    }

    // [1, 1, 1, N]: broadcasts along all leading dims
    layout get_per_channel_4d_layout(fully_connected_test_params& p) {
        return layout{ov::PartialShape{1, 1, 1, p.out_shape[3]}, p.default_type, p.default_format};
    }

    // [1, H, 1, N]: broadcasts along only part of the leading dims, so it can't be folded to 2D
    layout get_partial_broadcast_4d_layout(fully_connected_test_params& p) {
        return layout{ov::PartialShape{1, p.out_shape[1], 1, p.out_shape[3]}, p.default_type, p.default_format};
    }

    // in_shape, then a shape with other H and W, then in_shape again
    std::vector<ov::PartialShape> get_dynamic_input_shapes(fully_connected_test_params& p) {
        return {p.in_shape, ov::PartialShape{p.in_shape[0], 7, 3, p.in_shape[3]}, p.in_shape};
    }

    // Builds the fused network only and checks that fc_prim has no fused ops after prepare_primitive_fusing
    void check_not_fused() {
        if (engine.get_device_info().supports_immad) {
            // On XMX devices FC prefers oneDNN, which doesn't need the 2D view, so these peers are fused there
            GTEST_SKIP();
        }
        cfg_fused.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        network network_fused(engine, topology_fused, cfg_fused);
        ASSERT_TRUE(network_fused.get_primitive("fc_prim")->get_impl_params()->fused_desc.empty());
    }

    // Runs both networks on each input shape in turn, compares the outputs and checks that fc_prim runs with its fused ops.
    // Set the fields below for the checks done on each run.
    void execute_dynamic(fully_connected_test_params& p, const std::vector<ov::PartialShape>& in_shapes, bool expect_unfused_subgraph = false) {
        if (engine.get_device_info().supports_immad) {
            // On XMX devices FC runs on oneDNN, which doesn't need the 2D view. Only the not fused network, which can't use
            // oneDNN at build time, would get the shape-agnostic OCL FC there, and it would then switch to a static oneDNN impl,
            // which gives wrong results for any rank (a separate issue).
            GTEST_SKIP();
        }
        cfg_not_fused.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        cfg_fused.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        network network_not_fused(engine, topology_non_fused, cfg_not_fused);
        network network_fused(engine, topology_fused, cfg_fused);
        const float rel_tolerance = 2e-3f;

        for (const auto& in_shape : in_shapes) {
            for (size_t run = 0; run < (check_static_switch ? 2 : 1); ++run) {
                SCOPED_TRACE("input shape " + in_shape.to_string() + ", run " + std::to_string(run));
                auto input_mem = get_mem(layout{in_shape, p.data_type, p.input_format});
                network_fused.set_input_data("input", input_mem);
                network_not_fused.set_input_data("input", input_mem);
                if (get_peer_shape) {
                    auto peer_mem = get_mem(layout{get_peer_shape(in_shape), p.default_type, p.default_format}, -10, 10);
                    network_fused.set_input_data("peer", peer_mem);
                    network_not_fused.set_input_data("peer", peer_mem);
                }
                auto outputs_ref = network_not_fused.execute();
                auto outputs_fused = network_fused.execute();

                // The output memory may be larger than the output, e.g. when it was allocated for a larger shape before
                const size_t out_count = ov::shape_size(in_shape.to_shape()) / p.in_shape[3].get_length() * p.out_shape[3].get_length();
                auto val_ref = get_output_values_to_float(network_not_fused, outputs_ref.begin()->second, out_count);
                auto val_opt = get_output_values_to_float(network_fused, outputs_fused.begin()->second, out_count);
                ASSERT_EQ(val_ref.size(), out_count);
                ASSERT_EQ(val_opt.size(), out_count);
                for (size_t i = 0; i < out_count; i++) {
                    ASSERT_NEAR(val_ref[i], val_opt[i], std::max(tolerance, std::fabs(val_ref[i]) * rel_tolerance)) << "i = " << i;
                }

                auto fc_inst = network_fused.get_primitive("fc_prim");
                ASSERT_FALSE(fc_inst->get_impl_params()->fused_desc.empty());
                ASSERT_EQ(fc_inst->has_unfused_subgraph(), expect_unfused_subgraph);
                if (!expect_unfused_subgraph) {
                    ASSERT_NE(fc_inst->get_impl(), nullptr);
                    ASSERT_EQ(fc_inst->get_impl()->get_kernel_name(), "fully_connected_gpu_bf_tiled");
                }
                if (check_static_switch) {
                    // A new shape runs the shape-agnostic impl first, and the static impl compiled in the background next
                    ASSERT_EQ(fc_inst->get_impl()->is_dynamic(), run == 0);
                    network_fused.get_program()->get_compilation_context().wait_all();
                }
            }
        }
    }

    // Runs each input shape twice and checks the switch from the shape-agnostic impl to the static impl
    bool check_static_switch = false;
    // Shape of the dynamic "peer" input for an input shape, if the topology has one
    std::function<ov::PartialShape(const ov::PartialShape&)> get_peer_shape;
};
}  // namespace

// Static 4D FC with a static OCL impl
class fc_int8_eltwise_4d : public FullyConnected4DFusingTest {};
TEST_P(fc_int8_eltwise_4d, full_tensor_sum) {
    auto p = GetParam();
    add_fc(p, false);
    create_topologies(data("eltwise_data", get_mem(layout{p.out_shape, p.default_type, p.default_format}, -100, 100)),
                      eltwise("eltwise", {input_info("fc_prim"), input_info("eltwise_data")}, eltwise_mode::sum));
    add_output(p, "eltwise");
    force_ocl_fc();
    tolerance = 1e-5f;
    execute(p);
}

TEST_P(fc_int8_eltwise_4d, partial_broadcast_prod_not_fused) {
    auto p = GetParam();
    add_fc(p, false);
    create_topologies(data("eltwise_data", get_mem(get_partial_broadcast_4d_layout(p), 1, 9)),
                      eltwise("eltwise", {input_info("fc_prim"), input_info("eltwise_data")}, eltwise_mode::prod));
    add_output(p, "eltwise");
    force_ocl_fc();
    tolerance = 1e-5f;
    p.expected_fused_primitives = p.expected_not_fused_primitives;
    execute(p);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_int8_eltwise_4d, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    fully_connected_test_params{ CASE_FC_I8S8_4D_1, 2, 3 },
    fully_connected_test_params{ CASE_FC_I8S8_4D_2, 2, 3 },
}));

// An activation param is a fused op peer like an eltwise input
class fc_int8_activation_4d : public FullyConnected4DFusingTest {};
TEST_P(fc_int8_activation_4d, partial_broadcast_slope_not_fused) {
    auto p = GetParam();
    add_fc(p, false);
    create_topologies(data("slope", get_mem(get_partial_broadcast_4d_layout(p), 0, 1)),
                      activation("activation", input_info("fc_prim"), "slope", activation_func::relu_negative_slope));
    add_output(p, "activation");
    force_ocl_fc();
    tolerance = 1e-5f;
    p.expected_fused_primitives = p.expected_not_fused_primitives;
    execute(p);
}

// prepare_buffer_fusing runs after prepare_primitive_fusing and would make the crop in place, which pads the fused slope
// along H so that the 2D fused op view can't describe it. The crop must then stay out of place instead of rejecting the
// model: the fusion is kept and the network compiles and runs.
TEST_P(fc_int8_activation_4d, full_tensor_slope_padded_peer_stays_out_of_place) {
    auto p = GetParam();
    const auto& out = p.out_shape;
    const int64_t h = out[1].get_length();
    add_fc(p, false);
    create_topologies(input_layout("slope_src", layout{ov::PartialShape{out[0], 2 * h, out[2], out[3]}, p.default_type, p.default_format}),
                      crop("crop", input_info("slope_src"), tensor(out[0].get_length(), h, out[3].get_length(), out[2].get_length()), tensor(0, h, 0, 0)),
                      activation("activation", input_info("fc_prim"), "crop", activation_func::relu_negative_slope));
    add_output(p, "activation");
    force_ocl_fc();
    cfg_fused.set_property(ov::intel_gpu::allow_new_shape_infer(false));
    cfg_not_fused.set_property(ov::intel_gpu::allow_new_shape_infer(false));

    network network_fused(engine, topology_fused, cfg_fused);

    network network_not_fused(engine, topology_non_fused, cfg_not_fused);
    auto input_prim = get_mem(get_input_layout(p));
    auto slope_prim = get_mem(layout{ov::PartialShape{out[0], 2 * h, out[2], out[3]}, p.default_type, p.default_format}, 0, 1);
    network_fused.set_input_data("input", input_prim);
    network_fused.set_input_data("slope_src", slope_prim);
    network_not_fused.set_input_data("input", input_prim);
    network_not_fused.set_input_data("slope_src", slope_prim);

    auto outputs_ref = network_not_fused.execute();
    auto outputs_fused = network_fused.execute();

    // The activation still has the FC as its fused predecessor, and the crop it reads stayed out of place. Both are looked
    // up by type because optimization can rename the FC (e.g. when the output reorder is fused into it), and by running
    // first because network::get_primitive() only creates instances that are in the processing order.
    program_node* fc_node = nullptr;
    program_node* crop_node = nullptr;
    for (auto& n : network_fused.get_program()->get_processing_order()) {
        if (n->is_type<fully_connected>())
            fc_node = n;
        else if (n->is_type<crop>())
            crop_node = n;
    }
    ASSERT_NE(fc_node, nullptr) << "no fully_connected node left in the fused graph";
    ASSERT_NE(crop_node, nullptr) << "no crop node left in the fused graph";
    ASSERT_FALSE(fc_node->get_fused_primitives().empty()) << "the FC lost its fused activation";
    ASSERT_FALSE(network_fused.get_primitive(fc_node->id())->can_be_optimized());
    ASSERT_FALSE(network_fused.get_primitive(crop_node->id())->can_be_optimized())
        << "the crop was made in place, so the FC would read a padded fused op peer";

    const size_t out_count = ov::shape_size(out.to_shape());
    auto val_ref = get_output_values_to_float(network_not_fused, outputs_ref.begin()->second, out_count);
    auto val_opt = get_output_values_to_float(network_fused, outputs_fused.begin()->second, out_count);
    ASSERT_EQ(val_ref.size(), out_count);
    ASSERT_EQ(val_opt.size(), out_count);
    for (size_t i = 0; i < out_count; i++) {
        ASSERT_NEAR(val_ref[i], val_opt[i], std::max(tolerance, std::fabs(val_ref[i]) * 2e-3f)) << "i = " << i;
    }
}

// A slope that is also a concat input keeps the concat out of place
TEST_P(fc_int8_activation_4d, full_tensor_slope_concat_input_stays_out_of_place) {
    auto p = GetParam();
    const auto& out = p.out_shape;
    const layout slope_layout{out, p.default_type, p.default_format};
    add_fc(p, false);
    create_topologies(input_layout("slope_src", slope_layout),
                      input_layout("other_src", slope_layout),
                      activation("slope", input_info("slope_src"), activation_func::abs),
                      activation("other", input_info("other_src"), activation_func::abs),
                      concatenation("concat", {input_info("slope"), input_info("other")}, 1),
                      reorder("concat_out", input_info("concat"), p.default_format, data_types::f32),
                      activation("activation", input_info("fc_prim"), "slope", activation_func::relu_negative_slope));
    add_output(p, "activation");
    force_ocl_fc();
    cfg_fused.set_property(ov::intel_gpu::allow_new_shape_infer(false));
    cfg_not_fused.set_property(ov::intel_gpu::allow_new_shape_infer(false));

    network network_fused(engine, topology_fused, cfg_fused);
    network network_not_fused(engine, topology_non_fused, cfg_not_fused);
    auto input_prim = get_mem(get_input_layout(p));
    auto slope_prim = get_mem(slope_layout, 0, 1);
    auto other_prim = get_mem(slope_layout, 0, 1);
    for (auto* net : {&network_fused, &network_not_fused}) {
        net->set_input_data("input", input_prim);
        net->set_input_data("slope_src", slope_prim);
        net->set_input_data("other_src", other_prim);
    }

    auto outputs_ref = network_not_fused.execute();
    auto outputs_fused = network_fused.execute();

    program_node* fc_node = nullptr;
    program_node* concat_node = nullptr;
    for (auto& n : network_fused.get_program()->get_processing_order()) {
        if (n->is_type<fully_connected>())
            fc_node = n;
        else if (n->is_type<concatenation>())
            concat_node = n;
    }
    ASSERT_NE(fc_node, nullptr) << "no fully_connected node left in the fused graph";
    ASSERT_NE(concat_node, nullptr) << "no concatenation node left in the fused graph";
    ASSERT_FALSE(fc_node->get_fused_primitives().empty()) << "the FC lost its fused activation";
    ASSERT_FALSE(concat_node->can_be_optimized()) << "the concat was made in place, so the FC would read a padded fused op peer";

    const size_t out_count = ov::shape_size(out.to_shape());
    auto val_ref = get_output_values_to_float(network_not_fused, outputs_ref.at("reorder_bfyx"), out_count);
    auto val_opt = get_output_values_to_float(network_fused, outputs_fused.at("reorder_bfyx"), out_count);
    ASSERT_EQ(val_ref.size(), out_count);
    ASSERT_EQ(val_opt.size(), out_count);
    for (size_t i = 0; i < out_count; i++) {
        ASSERT_NEAR(val_ref[i], val_opt[i], std::max(tolerance, std::fabs(val_ref[i]) * 2e-3f)) << "i = " << i;
    }
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_int8_activation_4d, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    fully_connected_test_params{ CASE_FC_I8S8_4D_1, 2, 3 },
    fully_connected_test_params{ CASE_FC_I8S8_4D_2, 2, 3 },
}));

class fc_int8_eltwise_quantize_4d : public FullyConnected4DFusingTest {};
TEST_P(fc_int8_eltwise_quantize_4d, per_channel_prod_per_channel_range) {
    auto p = GetParam();
    add_fc(p, false);
    create_topologies(data("eltwise_data", get_mem(get_per_channel_4d_layout(p), 1, 9)),
                      eltwise("eltwise", {input_info("fc_prim"), input_info("eltwise_data")}, eltwise_mode::prod));
    add_quantize(p, "eltwise", get_per_channel_4d_layout(p));
    add_output(p, "quantize");
    force_ocl_fc();
    tolerance = 1.f;
    execute(p);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_int8_eltwise_quantize_4d, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    fully_connected_test_params{ CASE_FC_I8S8_4D_1, 2, 4 },
    fully_connected_test_params{ CASE_FC_I8S8_4D_2, 2, 4 },
}));

class fc_int8_quantize_4d : public FullyConnected4DFusingTest {};
TEST_P(fc_int8_quantize_4d, partial_broadcast_range_not_fused) {
    auto p = GetParam();
    add_fc(p, false);
    add_quantize(p, "fc_prim", get_partial_broadcast_4d_layout(p));
    add_output(p, "quantize");
    force_ocl_fc();
    tolerance = 1.f;
    p.expected_fused_primitives = p.expected_not_fused_primitives;
    execute(p);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_int8_quantize_4d, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    fully_connected_test_params{ CASE_FC_I8S8_4D_1, 2, 3 },
    fully_connected_test_params{ CASE_FC_I8S8_4D_2, 2, 3 },
}));

#define CASE_FC_FP16_4D_1 { 1, 4, 4, 32 }, { 1, 4, 4, 16 }, { 16, 32 }, data_types::f16, format::bfyx, data_types::f16, format::oiyx, data_types::f16, format::bfyx

// Dynamic 4D FC with the shape-agnostic OCL impl, which runs fused ops on the 2D view of its output
class fc_fp_eltwise_4d_dynamic : public FullyConnected4DFusingTest {
public:
    fc_fp_eltwise_4d_dynamic() {
        tolerance = 2e-2f;
    }

    // fc_prim + eltwise with the "eltwise_data" constant of the given layout
    void create_const_peer_topologies(fully_connected_test_params& p, const layout& peer_layout, eltwise_mode mode) {
        add_fc(p, true);
        create_topologies(data("eltwise_data", get_mem(peer_layout, 1, 9)), eltwise("eltwise", {input_info("fc_prim"), input_info("eltwise_data")}, mode));
    }
};

// Shapes with different numbers of rows after fake alignment, so that each of them compiles its own static impl
TEST_P(fc_fp_eltwise_4d_dynamic, per_channel_prod_gelu_static_switch) {
    auto p = GetParam();
    create_const_peer_topologies(p, get_per_channel_4d_layout(p), eltwise_mode::prod);
    create_topologies(activation("activation", input_info("eltwise"), activation_func::gelu));
    add_output(p, "activation");
    check_static_switch = true;
    execute_dynamic(p, {ov::PartialShape{1, 4, 4, p.in_shape[3]}, ov::PartialShape{2, 3, 5, p.in_shape[3]}});
}

// Whether the peer fits the output isn't known for a dynamic output, so it isn't fused
TEST_P(fc_fp_eltwise_4d_dynamic, partial_broadcast_prod_not_fused) {
    auto p = GetParam();
    create_const_peer_topologies(p, get_partial_broadcast_4d_layout(p), eltwise_mode::prod);
    add_output(p, "eltwise");
    check_not_fused();
}

// The OCL FC canonicalizes a rank 1 [N] peer to [N, 1, 1, 1], which doesn't match its numpy broadcast to [1, 1, 1, N]
TEST_P(fc_fp_eltwise_4d_dynamic, rank_mismatch_peer_not_fused) {
    auto p = GetParam();
    create_const_peer_topologies(p, layout{ov::PartialShape{p.out_shape[3]}, p.default_type, p.default_format}, eltwise_mode::prod);
    add_output(p, "eltwise");
    check_not_fused();
}

// A dynamic peer isn't fused: it may broadcast along only part of the leading dims at runtime, e.g. [B, 1, 1, N] for B > 1
TEST_P(fc_fp_eltwise_4d_dynamic, dynamic_peer_not_fused) {
    auto p = GetParam();
    add_fc(p, true);
    create_topologies(input_layout("peer", layout{ov::PartialShape::dynamic(4), p.default_type, p.default_format}),
                      eltwise("eltwise", {input_info("fc_prim"), input_info("peer")}, eltwise_mode::sum));
    add_output(p, "eltwise");
    check_not_fused();
}

// prepare_buffer_fusing runs after prepare_primitive_fusing and would make the crop in place, which pads the fused
// [1, 1, 1, N] peer along H. The 2D view can't describe that, so the crop stays out of place and the shape-agnostic FC
// keeps running with its fused op instead of falling back to the unfused subgraph.
TEST_P(fc_fp_eltwise_4d_dynamic, per_channel_padded_peer_stays_out_of_place) {
    auto p = GetParam();
    const int64_t n = p.out_shape[3].get_length();
    add_fc(p, true);
    create_topologies(input_layout("peer", layout{ov::PartialShape{1, 2, 1, n}, p.default_type, p.default_format}),
                      crop("crop", input_info("peer"), tensor(1, 1, n, 1), tensor(0, 1, 0, 0)),
                      eltwise("eltwise", {input_info("fc_prim"), input_info("crop")}, eltwise_mode::sum));
    add_output(p, "eltwise");
    get_peer_shape = [n](const ov::PartialShape&) {
        return ov::PartialShape{1, 2, 1, n};
    };
    execute_dynamic(p, get_dynamic_input_shapes(p), /*expect_unfused_subgraph=*/false);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_fp_eltwise_4d_dynamic, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    fully_connected_test_params{ CASE_FC_FP16_4D_1, 2, 3 },
}));
