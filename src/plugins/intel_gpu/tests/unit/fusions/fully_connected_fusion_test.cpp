// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <cmath>
#include <intel_gpu/primitives/activation.hpp>
#include <intel_gpu/primitives/crop.hpp>
#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/dynamic_quantize.hpp>
#include <intel_gpu/primitives/eltwise.hpp>
#include <intel_gpu/primitives/fully_connected.hpp>
#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/quantize.hpp>
#include <intel_gpu/primitives/swiglu.hpp>
#include <intel_gpu/runtime/experimental_mixed_swiglu.hpp>
#include <limits>

#include "fully_connected_inst.h"
#include "fully_connected/fully_connected_kernel_swiglu_mixed.h"
#include "fusion_test_common.hpp"
#include "intel_gpu/op/fully_connected.hpp"
#include "kernel_base.h"
#include "openvino/opsets/opset13.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "plugin/transformations/convert_matmul_to_fc.hpp"
#include "plugin/transformations/experimental_mixed_swiglu.hpp"
#include "primitive_inst.h"
#include "swiglu/swiglu_kernel_base.h"
#include "test_utils.h"
#include "transformations/rt_info/disable_precision_conversion.hpp"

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
        // One shift per output feature; legacy shape infer would broadcast a 1D [N] constant along the batch
        auto shift_layout = get_bias_layout(p);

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

// The dependency of the prod is a private, single-reader activation, so the binary_mul_inplace alias stays legal here (the tests
// above feed the prod with an input_layout directly, which the binary_mul_inplace rules turn into a plain binary_mul).
class fc_fp16_eltwise_prod_mul_inplace_private_dep : public FullyConnectedFusingTestOneDNN {};
TEST_P(fc_fp16_eltwise_prod_mul_inplace_private_dep, matches_unfused_reference) {
    auto p = GetParam();
    create_topologies(
        input_layout("input", get_input_layout(p)),
        input_layout("extra_mul_in", get_output_layout(p)),
        data("weights", get_mem(get_weights_layout(p))),
        activation("extra_mul", input_info("extra_mul_in"), activation_func::abs),
        fully_connected("fc_prim", input_info("input"), "weights", "", get_output_dim_size(p)),
        eltwise("mul", {input_info("fc_prim"), input_info("extra_mul")}, eltwise_mode::prod),
        reorder("reorder_bfyx", input_info("mul"), p.default_format, data_types::f16));

    extra_inputs["extra_mul_in"] = get_output_layout(p);
    tolerance = 1e-2f;
    execute(p);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, fc_fp16_eltwise_prod_mul_inplace_private_dep, ::testing::ValuesIn(std::vector<fully_connected_test_params>{
    fully_connected_test_params{ CASE_FC_FP16_3, 4, 5 },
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

TEST(smoke_fully_connected_mixed_swiglu, static_decode_both_gate_orders) {
    auto& engine = get_test_engine();
    if (!ov::intel_gpu::experimental_mixed_swiglu_supported(engine.get_device_info())) {
        GTEST_SKIP() << "Required FP16 and subgroup features are unavailable";
    }

    constexpr size_t width = 64;
    constexpr size_t rows = 128;
    std::vector<float> input_data(width);
    std::vector<ov::float16> weight_data(rows * width);
    for (size_t i = 0; i < weight_data.size(); ++i) {
        weight_data[i] = ov::float16(static_cast<float>(static_cast<int>(i % 13) - 6) * 0.02F);
    }
    const padding producer_padding({0, 0, 1, 2}, {0, 0, 2, 1});
    for (size_t variant = 0; variant < 16; ++variant) {
        const auto gate_index = variant % 2;
        const bool logical_shapes = variant % 4 >= 2;
        const bool profiling = variant % 8 >= 4;
        const auto queue = variant >= 8 ? ov::intel_gpu::QueueTypes::out_of_order : ov::intel_gpu::QueueTypes::in_order;
        SCOPED_TRACE(::testing::Message() << "gate_index=" << gate_index << " logical_shapes=" << logical_shapes << " profiling=" << profiling
                                          << " out_of_order=" << (variant >= 8));
        auto input_layout_value = logical_shapes ? layout{ov::PartialShape{1, 1, width}, data_types::f32, format::bfyx}
                                                 : layout{data_types::f32, format::bfyx, tensor(1, 1, 1, width)};
        auto weight_layout_value = logical_shapes ? layout{ov::PartialShape{rows, width}, data_types::f16, format::bfyx}
                                                  : layout{data_types::f16, format::bfyx, tensor(rows, width, 1, 1)};
        auto input = engine.allocate_memory(input_layout_value);
        auto weights = engine.allocate_memory(weight_layout_value);
        set_values(input, input_data);
        set_values(weights, weight_data);
        auto make_graph = [&] {
            topology graph;
            graph.add(input_layout("input", input->get_layout()));
            graph.add(data("weights", weights));
            activation producer("producer", input_info("input"), activation_func::relu);
            producer.output_paddings = {producer_padding};
            graph.add(producer);
            graph.add(fully_connected("fc", input_info("producer"), "weights", "", data_types::f32, 3, 2));
            graph.add(swiglu("swiglu", input_info("fc"), 2, rows / 2, ov::op::internal::GLU::GluType::Swish, gate_index, tensor(1, 1, 1, rows / 2)));
            graph.add(reorder("output", input_info("swiglu"), format::bfyx, data_types::f32));
            return graph;
        };
        auto reference_graph = make_graph();
        auto fused_graph = make_graph();

        auto reference_config = get_test_default_config(engine);
        reference_config.set_property(ov::intel_gpu::optimize_data(true));
        reference_config.set_property(ov::intel_gpu::allow_new_shape_infer(logical_shapes));
        reference_config.set_property(ov::enable_profiling(profiling));
        reference_config.set_property(ov::intel_gpu::queue_type(queue));
        if (queue == ov::intel_gpu::QueueTypes::out_of_order) {
            // oneDNN forces an in-order queue unless explicitly disabled.
            reference_config.set_user_property(ov::intel_gpu::use_onednn(false));
        }
        auto fused_config = reference_config;
        fused_config.set_property(ov::intel_gpu::enable_experimental_mixed_swiglu(true));
        network reference(engine, reference_graph, reference_config);
        network fused(engine, fused_graph, fused_config);
        reference.set_input_data("input", input);
        fused.set_input_data("input", input);
        EXPECT_EQ(fused.get_stream().get_queue_type(), queue);
        EXPECT_FALSE(fused.get_primitive("producer")->can_be_optimized());
        const auto primitives = fused.get_primitives_info();
        const auto mixed = std::find_if(primitives.begin(), primitives.end(), [](const primitive_info& info) {
            return info.kernel_id.find("fully_connected_gpu_swiglu_mixed") != std::string::npos;
        });
        ASSERT_NE(mixed, primitives.end());
        EXPECT_EQ(fused.get_primitive(mixed->original_id)->input_memory().get_layout().data_padding, producer_padding);
        for (size_t trial = 0; trial < 3; ++trial) {
            for (size_t i = 0; i < input_data.size(); ++i) {
                input_data[i] = static_cast<float>(static_cast<int>((i + trial) % 9) - 4) * 0.1F;
            }
            set_values(input, input_data);
            const auto ref_outputs = reference.execute();
            const auto fused_outputs = fused.execute();
            ASSERT_EQ(ref_outputs.size(), size_t{1});
            ASSERT_EQ(fused_outputs.size(), size_t{1});
            const auto ref = get_output_values_to_float(reference, ref_outputs.begin()->second);
            const auto actual = get_output_values_to_float(fused, fused_outputs.begin()->second);
            ASSERT_EQ(actual.size(), rows / 2);
            ASSERT_EQ(actual.size(), ref.size());
            for (size_t i = 0; i < actual.size(); ++i) {
                EXPECT_NEAR(actual[i], ref[i], 2e-4F);
            }
        }
        auto uses_mixed_kernel = [](network& net) {
            const auto primitives = net.get_primitives_info();
            return std::any_of(primitives.begin(), primitives.end(), [](const primitive_info& info) {
                return info.kernel_id.find("fully_connected_gpu_swiglu_mixed") != std::string::npos;
            });
        };
        EXPECT_TRUE(uses_mixed_kernel(fused));
        EXPECT_FALSE(uses_mixed_kernel(reference));
    }
}

TEST(smoke_fully_connected_mixed_swiglu, nonfinite_gate_values) {
    auto& engine = get_test_engine();
    if (!ov::intel_gpu::experimental_mixed_swiglu_supported(engine.get_device_info())) {
        GTEST_SKIP() << "Required FP16 and subgroup features are unavailable";
    }

    constexpr size_t width = 64;
    constexpr size_t outputs = 4;
    auto input = engine.allocate_memory({data_types::f32, format::bfyx, tensor(1, 1, 1, width)});
    auto weights = engine.allocate_memory({data_types::f16, format::bfyx, tensor(outputs * 2, width, 1, 1)});
    set_values(input, std::vector<float>(width, 1.0F));
    std::vector<ov::float16> weight_data(outputs * 2 * width, ov::float16(0.0F));
    const auto infinity = std::numeric_limits<float>::infinity();
    weight_data[0] = ov::float16(infinity);
    weight_data[width] = ov::float16(-infinity);
    weight_data[2 * width] = ov::float16(std::numeric_limits<float>::quiet_NaN());
    for (size_t i = 0; i < outputs; ++i) {
        weight_data[(outputs + i) * width] = ov::float16(1.0F);
    }
    set_values(weights, weight_data);

    topology graph;
    graph.add(input_layout("input", input->get_layout()));
    graph.add(data("weights", weights));
    graph.add(fully_connected("fc", input_info("input"), "weights", "", data_types::f32, 3, 2));
    graph.add(swiglu("swiglu", input_info("fc"), 2, outputs, ov::op::internal::GLU::GluType::Swish, 0, tensor(1, 1, 1, outputs)));
    graph.add(reorder("output", input_info("swiglu"), format::bfyx, data_types::f32));
    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::enable_experimental_mixed_swiglu(true));
    network fused(engine, graph, config);
    fused.set_input_data("input", input);
    const auto result = fused.execute();
    ASSERT_EQ(result.size(), size_t{1});
    const auto actual = get_output_values_to_float(fused, result.begin()->second);
    ASSERT_EQ(actual.size(), outputs);
    EXPECT_TRUE(std::isinf(actual[0]) && actual[0] > 0);
    EXPECT_TRUE(std::isnan(actual[1]));
    EXPECT_TRUE(std::isnan(actual[2]));
    EXPECT_EQ(actual[3], 0.0F);
    const auto primitives = fused.get_primitives_info();
    EXPECT_TRUE(std::any_of(primitives.begin(), primitives.end(), [](const primitive_info& info) {
        return info.kernel_id.find("fully_connected_gpu_swiglu_mixed") != std::string::npos;
    }));
}

TEST(smoke_fully_connected_mixed_swiglu, padded_weights_and_output) {
    auto& engine = get_test_engine();
    if (!ov::intel_gpu::experimental_mixed_swiglu_supported(engine.get_device_info())) {
        GTEST_SKIP() << "Required FP16 and subgroup features are unavailable";
    }

    constexpr size_t width = 64;
    const padding weight_padding({1, 1, 1, 2}, {1, 2, 2, 1});
    const padding output_padding({0, 0, 1, 2}, {0, 0, 2, 1});
    for (size_t outputs : {size_t{1}, size_t{7}}) {
        for (size_t gate_index : {size_t{0}, size_t{1}}) {
            SCOPED_TRACE(::testing::Message() << "outputs=" << outputs << " gate=" << gate_index);
            const layout weight_layout(ov::PartialShape{static_cast<int64_t>(2 * outputs), width}, data_types::f16, format::bfyx, weight_padding);
            auto input = engine.allocate_memory({data_types::f32, format::bfyx, tensor(1, 1, 1, width)});
            auto weights = engine.allocate_memory(weight_layout);
            std::vector<ov::float16> logical_weights(2 * outputs * width);
            std::vector<ov::float16> physical_weights(weight_layout.get_linear_size(), ov::float16(std::numeric_limits<float>::quiet_NaN()));
            for (size_t row = 0; row < 2 * outputs; ++row) {
                for (size_t col = 0; col < width; ++col) {
                    const auto value = ov::float16(static_cast<float>(static_cast<int>((row * width + col) % 13) - 6) * 0.02F);
                    logical_weights[row * width + col] = value;
                    tensor position(0);
                    position.batch[0] = static_cast<int32_t>(row);
                    position.feature[0] = static_cast<int32_t>(col);
                    physical_weights[weight_layout.get_linear_offset(position)] = value;
                }
            }
            set_values(weights, physical_weights);
            topology graph;
            graph.add(input_layout("input", input->get_layout()));
            graph.add(data("weights", weights));
            graph.add(fully_connected("fc", input_info("input"), "weights", "", data_types::f32, 3, 2));
            swiglu
                glu("swiglu", input_info("fc"), 2, outputs, ov::op::internal::GLU::GluType::Swish, gate_index, tensor(1, 1, 1, static_cast<int32_t>(outputs)));
            glu.output_paddings = {output_padding};
            graph.add(glu);
            graph.add(reorder("output", input_info("swiglu"), format::bfyx, data_types::f32));
            auto config = get_test_default_config(engine);
            config.set_property(ov::intel_gpu::optimize_data(true));
            config.set_property(ov::intel_gpu::enable_experimental_mixed_swiglu(true));
            network fused(engine, graph, config);
            fused.set_input_data("input", input);
            const auto primitives = fused.get_primitives_info();
            const auto mixed = std::find_if(primitives.begin(), primitives.end(), [](const primitive_info& info) {
                return info.kernel_id.find("fully_connected_gpu_swiglu_mixed") != std::string::npos;
            });
            ASSERT_NE(mixed, primitives.end());
            const auto fc = std::dynamic_pointer_cast<fully_connected_inst>(fused.get_primitive(mixed->original_id));
            ASSERT_NE(fc, nullptr);
            EXPECT_EQ(fc->weights_memory()->get_layout().data_padding, weight_padding);
            EXPECT_EQ(fc->output_memory().get_layout().data_padding, output_padding);
            for (size_t trial = 0; trial < 3; ++trial) {
                std::vector<float> values(width);
                for (size_t col = 0; col < width; ++col) {
                    values[col] = static_cast<float>(static_cast<int>((col + trial) % 9) - 4) * 0.1F;
                }
                set_values(input, values);
                const auto result = fused.execute();
                ASSERT_EQ(result.size(), size_t{1});
                const auto actual = get_output_values_to_float(fused, result.begin()->second);
                ASSERT_EQ(actual.size(), outputs);
                for (size_t row = 0; row < outputs; ++row) {
                    double gate = 0.0;
                    double up = 0.0;
                    for (size_t col = 0; col < width; ++col) {
                        gate += static_cast<double>(logical_weights[(gate_index * outputs + row) * width + col]) * values[col];
                        up += static_cast<double>(logical_weights[((1 - gate_index) * outputs + row) * width + col]) * values[col];
                    }
                    ASSERT_TRUE(std::isfinite(actual[row]));
                    EXPECT_NEAR(actual[row], gate / (1.0 + std::exp(-gate)) * up, 2e-6);
                }
            }
        }
    }
}

TEST(smoke_fully_connected_mixed_swiglu, reordered_weights_fusion_and_decline) {
    auto& engine = get_test_engine();
    if (!ov::intel_gpu::experimental_mixed_swiglu_supported(engine.get_device_info())) {
        GTEST_SKIP() << "Required FP16 and subgroup features are unavailable";
    }

    for (const auto& [width, outputs, should_fuse] : std::vector<std::tuple<size_t, size_t, bool>>{{64, 7, true}, {544, 127, false}}) {
        SCOPED_TRACE(::testing::Message() << "width=" << width << " outputs=" << outputs);
        const padding output_padding({0, 0, 1, 2}, {0, 0, 2, 1});
        const layout weight_layout(ov::PartialShape{static_cast<int64_t>(2 * outputs), static_cast<int64_t>(width)}, data_types::f16, format::fbyx);
        auto weights = engine.allocate_memory(weight_layout);
        auto input = engine.allocate_memory({data_types::f32, format::bfyx, tensor(1, 1, 1, static_cast<int32_t>(width))});
        std::vector<ov::float16> physical_weights(weight_layout.get_linear_size());
        std::vector<ov::float16> logical_weights(2 * outputs * width);
        for (size_t row = 0; row < 2 * outputs; ++row) {
            for (size_t col = 0; col < width; ++col) {
                const auto value = ov::float16(static_cast<float>(static_cast<int>((row + col) % 9) - 4) * 0.01F);
                logical_weights[row * width + col] = value;
                tensor position(0);
                position.batch[0] = static_cast<int32_t>(row);
                position.feature[0] = static_cast<int32_t>(col);
                physical_weights[weight_layout.get_linear_offset(position)] = value;
            }
        }
        set_values(weights, physical_weights);
        std::vector<float> input_values(width);
        for (size_t col = 0; col < width; ++col) {
            input_values[col] = static_cast<float>(static_cast<int>(col % 7) - 3) * 0.1F;
        }
        set_values(input, input_values);

        topology graph;
        graph.add(input_layout("input", input->get_layout()));
        graph.add(data("weights", weights));
        graph.add(fully_connected("fc", input_info("input"), "weights", "", data_types::f32, 3, 2));
        swiglu glu("swiglu", input_info("fc"), 2, outputs, ov::op::internal::GLU::GluType::Swish, 0, tensor(1, 1, 1, static_cast<int32_t>(outputs)));
        glu.output_paddings = {output_padding};
        graph.add(glu);
        graph.add(reorder("output", input_info("swiglu"), format::bfyx, data_types::f32));
        auto config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(true));
        config.set_property(ov::intel_gpu::enable_experimental_mixed_swiglu(true));
        network net(engine, graph, config);
        net.set_input_data("input", input);
        const auto primitives = net.get_primitives_info();
        const auto mixed = std::find_if(primitives.begin(), primitives.end(), [](const primitive_info& info) {
            return info.kernel_id.find("fully_connected_gpu_swiglu_mixed") != std::string::npos;
        });
        ASSERT_EQ(mixed != primitives.end(), should_fuse);
        if (should_fuse) {
            const auto fc = std::dynamic_pointer_cast<fully_connected_inst>(net.get_primitive(mixed->original_id));
            ASSERT_NE(fc, nullptr);
            EXPECT_NE(fc->weights_memory()->get_layout().format, weight_layout.format);
            EXPECT_EQ(fc->output_memory().get_layout().data_padding, output_padding);
        } else {
            const auto fc = std::find_if(primitives.begin(), primitives.end(), [](const primitive_info& info) {
                return info.original_id == "fc";
            });
            ASSERT_NE(fc, primitives.end());
            EXPECT_FALSE(fc->kernel_id.empty());
            EXPECT_NE(net.get_primitive("swiglu"), nullptr);
        }
        const auto result = net.execute();
        ASSERT_EQ(result.size(), size_t{1});
        const auto actual = get_output_values_to_float(net, result.begin()->second);
        ASSERT_EQ(actual.size(), outputs);
        for (size_t row = 0; row < outputs; ++row) {
            double gate = 0.0;
            double up = 0.0;
            for (size_t col = 0; col < width; ++col) {
                gate += static_cast<double>(logical_weights[row * width + col]) * input_values[col];
                up += static_cast<double>(logical_weights[(outputs + row) * width + col]) * input_values[col];
            }
            EXPECT_NEAR(actual[row], gate / (1.0 + std::exp(-gate)) * up, 2e-6);
        }
    }
}

TEST(smoke_fully_connected_mixed_swiglu, respects_forced_fc_implementation) {
    auto& engine = get_test_engine();
    if (!ov::intel_gpu::experimental_mixed_swiglu_supported(engine.get_device_info())) {
        GTEST_SKIP() << "Required FP16 and subgroup features are unavailable";
    }

    constexpr size_t width = 64;
    constexpr size_t outputs = 64;
    auto input = engine.allocate_memory({data_types::f32, format::bfyx, tensor(1, 1, 1, width)});
    auto weights = engine.allocate_memory({data_types::f16, format::bfyx, tensor(2 * outputs, width, 1, 1)});
    std::vector<float> input_data(width);
    std::vector<ov::float16> weight_data(2 * outputs * width);
    for (size_t i = 0; i < width; ++i) {
        input_data[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * 0.1F;
    }
    for (size_t i = 0; i < weight_data.size(); ++i) {
        weight_data[i] = ov::float16(static_cast<float>(static_cast<int>((i * 3 + i / width) % 13) - 6) * 0.02F);
    }
    set_values(input, input_data);
    set_values(weights, weight_data);
    std::vector<std::tuple<bool, std::string, format::type, impl_types, bool>> cases{
        {false, "fully_connected_gpu_bf_tiled", format::bfyx, impl_types::ocl, false},
        {true, "fully_connected_gpu_bf_tiled", format::bfyx, impl_types::ocl, false},
        {true, "fully_connected_gpu_swiglu_mixed", format::bfyx, impl_types::ocl, true},
        {true, "", format::bfyx, impl_types::ocl, true},
        {true, "", format::byxf, impl_types::ocl, false}};
#ifdef ENABLE_ONEDNN_FOR_GPU
    if (engine.get_device_info().supports_immad) {
        cases.emplace_back(true, "", format::bfyx, impl_types::onednn, false);
    }
#endif
    for (const auto& [enabled, kernel, output_format, impl_type, fused] : cases) {
        for (size_t gate_index : {size_t{0}, size_t{1}}) {
            SCOPED_TRACE(::testing::Message() << "enabled=" << enabled << " kernel=" << kernel << " format=" << output_format << " impl=" << impl_type
                                              << " gate=" << gate_index);
            topology graph;
            graph.add(input_layout("input", input->get_layout()));
            graph.add(data("weights", weights));
            graph.add(fully_connected("fc", input_info("input"), "weights", "", data_types::f32, 3, 2));
            graph.add(swiglu("swiglu", input_info("fc"), 2, outputs, ov::op::internal::GLU::GluType::Swish, gate_index, tensor(1, 1, 1, outputs)));
            graph.add(reorder("output", input_info("swiglu"), format::bfyx, data_types::f32));
            auto config = get_test_default_config(engine);
            config.set_property(ov::intel_gpu::optimize_data(true));
            config.set_property(ov::intel_gpu::enable_experimental_mixed_swiglu(enabled));
            ov::intel_gpu::ImplementationDesc impl = {output_format, kernel, impl_type};
            config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"fc", impl}}));
            network net(engine, graph, config);
            net.set_input_data("input", input);
            const auto primitives = net.get_primitives_info();
            ASSERT_TRUE(std::any_of(primitives.begin(), primitives.end(), [&](const primitive_info& info) {
                return !info.kernel_id.empty() &&
                       (kernel.empty() ? info.original_id == "fc" || (fused && info.kernel_id.find("fully_connected_gpu_swiglu_mixed") != std::string::npos)
                                       : info.kernel_id.find(kernel) != std::string::npos);
            }));
            EXPECT_EQ(std::any_of(primitives.begin(),
                                  primitives.end(),
                                  [](const primitive_info& info) {
                                      return info.kernel_id.find("swiglu_gpu") != std::string::npos;
                                  }),
                      !fused);
            const auto result = net.execute();
            ASSERT_EQ(result.size(), size_t{1});
            const auto actual = get_output_values_to_float(net, result.begin()->second);
            ASSERT_EQ(actual.size(), outputs);
            for (size_t row = 0; row < outputs; ++row) {
                double gate = 0.0;
                double up = 0.0;
                for (size_t col = 0; col < width; ++col) {
                    gate += static_cast<double>(weight_data[(gate_index * outputs + row) * width + col]) * input_data[col];
                    up += static_cast<double>(weight_data[((1 - gate_index) * outputs + row) * width + col]) * input_data[col];
                }
                EXPECT_NEAR(actual[row], gate / (1.0 + std::exp(-gate)) * up, 2e-6);
            }
        }
    }
}

TEST(smoke_fully_connected_mixed_swiglu, selector_respects_graph_shape_boundaries) {
    struct TestKernel : kernel_selector::FullyConnected_swiglu_mixed {
        using FullyConnected_swiglu_mixed::Validate;
    } kernel;
    namespace ks = kernel_selector;
    for (const auto& test :
         std::vector<std::tuple<size_t, size_t, bool>>{{512, 127, true}, {544, 127, false}, {544, 128, true}, {65536, 32767, true}, {65536, 32768, false}}) {
        const auto [width, outputs, expected] = test;
        SCOPED_TRACE(::testing::Message() << "width=" << width << " outputs=" << outputs);
        ks::fully_connected_params params;
        params.inputs[0] = ks::DataTensor(std::vector<size_t>{1, width, 1, 1}, ks::Datatype::F32, ks::DataLayout::bfyx);
        params.outputs[0] = ks::DataTensor(std::vector<size_t>{1, outputs, 1, 1}, ks::Datatype::F32, ks::DataLayout::bfyx);
        params.weights = ks::WeightsTensor(std::vector<size_t>{1, 1, width, 2 * outputs}, ks::WeightsType::F16, ks::WeightsLayout::oiyx);
        params.engineInfo.supportedSimdSizes = {32};
        ks::fused_operation_desc op{};
        op.op_params =
            std::make_shared<ks::swiglu_fuse_params>(2, outputs, 0, std::numeric_limits<float>::lowest(), std::numeric_limits<float>::max(), 1.0F, 0.0F);
        params.fused_ops.push_back(op);
        EXPECT_EQ(kernel.Validate(params), expected);
    }
}

TEST(smoke_fully_connected_mixed_swiglu, final_layout_selects_index_width) {
    if (sizeof(size_t) <= sizeof(uint32_t)) {
        GTEST_SKIP() << "Synthetic layouts require 64-bit host sizes";
    }
    struct TestKernel : kernel_selector::FullyConnected_swiglu_mixed {
        using FullyConnected_swiglu_mixed::GetJitConstants;
        using FullyConnected_swiglu_mixed::SetDefault;
    } kernel;
    namespace ks = kernel_selector;
    constexpr size_t width = 64;
    constexpr size_t outputs = 16;
    constexpr size_t max_index = std::numeric_limits<uint32_t>::max();
    ks::fully_connected_params base;
    base.engineInfo.supportedSimdSizes = {32};
    base.engineInfo.maxWorkGroupSize = 32;
    base.inputs[0] = ks::DataTensor(std::vector<size_t>{1, width, 1, 1}, ks::Datatype::F32, ks::DataLayout::bfyx);
    base.outputs[0] = ks::DataTensor(std::vector<size_t>{1, outputs, 1, 1}, ks::Datatype::F32, ks::DataLayout::bfyx);
    base.weights = ks::WeightsTensor(std::vector<size_t>{1, 1, width, 2 * outputs}, ks::WeightsType::F16, ks::WeightsLayout::oiyx);
    ks::fused_operation_desc op{};
    op.op_params = std::make_shared<ks::swiglu_fuse_params>(2, outputs, 0, std::numeric_limits<float>::lowest(), std::numeric_limits<float>::max(), 1.0F, 0.0F);
    base.fused_ops.push_back(op);

    const auto wide_index = [&](const ks::fully_connected_params& params) {
        const auto definitions = kernel.GetJitConstants(params, kernel.SetDefault(params)).GetDefinitions();
        const auto it = std::find_if(definitions.begin(), definitions.end(), [](const auto& entry) {
            return entry.first == "SWIGLU_WIDE_INDEX";
        });
        EXPECT_NE(it, definitions.end());
        return it != definitions.end() && it->second == "1";
    };

    EXPECT_FALSE(wide_index(base));
    for (const bool overflow : {false, true}) {
        const auto delta = static_cast<size_t>(overflow);
        auto params = base;
        params.inputs[0] = ks::DataTensor(base.inputs[0].GetDims(), ks::Datatype::F32, ks::DataLayout::bfyx, max_index - (width - 1) + delta);
        EXPECT_EQ(wide_index(params), overflow) << "input offset";
        params = base;
        params.outputs[0] = ks::DataTensor(base.outputs[0].GetDims(), ks::Datatype::F32, ks::DataLayout::bfyx, max_index - (outputs - 1) + delta);
        EXPECT_EQ(wide_index(params), overflow) << "output offset";
        params = base;
        params.weights =
            ks::WeightsTensor(base.weights.GetDims(), ks::WeightsType::F16, ks::WeightsLayout::oiyx, max_index - (2 * outputs * width - 1) + delta);
        EXPECT_EQ(wide_index(params), overflow) << "weight offset";
    }

    for (const bool overflow : {false, true}) {
        const auto delta = static_cast<size_t>(overflow);
        auto params = base;
        auto input_dims = base.inputs[0].GetDims();
        input_dims[1].pitch = 17;
        input_dims[2].pitch = input_dims[3].pitch = width * input_dims[1].pitch;
        params.inputs[0] = ks::DataTensor(input_dims, ks::Datatype::F32, ks::DataLayout::bfyx, max_index - (width - 1) * input_dims[1].pitch + delta);
        EXPECT_EQ(wide_index(params), overflow) << "input offset and pitch";

        params = base;
        auto output_dims = base.outputs[0].GetDims();
        output_dims[1].pitch = 19;
        output_dims[2].pitch = output_dims[3].pitch = outputs * output_dims[1].pitch;
        params.outputs[0] = ks::DataTensor(output_dims, ks::Datatype::F32, ks::DataLayout::bfyx, max_index - (outputs - 1) * output_dims[1].pitch + delta);
        EXPECT_EQ(wide_index(params), overflow) << "output offset and pitch";

        params = base;
        auto weight_dims = base.weights.GetDims();
        weight_dims[2].pitch = 3;
        weight_dims[3].pitch = width * weight_dims[2].pitch;
        const auto last_weight = (width - 1) * weight_dims[2].pitch + (2 * outputs - 1) * weight_dims[3].pitch;
        params.weights = ks::WeightsTensor(weight_dims, ks::WeightsType::F16, ks::WeightsLayout::oiyx, max_index - last_weight + delta);
        EXPECT_EQ(wide_index(params), overflow) << "weight offset and combined pitches";
    }

    auto params = base;
    auto dims = base.weights.GetDims();
    dims[3].pitch = max_index / (2 * outputs - 1);
    params.weights = ks::WeightsTensor(dims, ks::WeightsType::F16, ks::WeightsLayout::oiyx);
    EXPECT_TRUE(wide_index(params)) << "combined weight pitch terms";
    params = base;
    dims = base.inputs[0].GetDims();
    dims[1].pitch = size_t{1} << 26;
    dims[1].pad.before = 1;
    dims[2].pitch = dims[3].pitch = dims[1].pitch * (width + 1);
    params.inputs[0] = ks::DataTensor(dims, ks::Datatype::F32, ks::DataLayout::bfyx);
    EXPECT_TRUE(wide_index(params)) << "input padding and pitch";

    params = base;
    const auto alternate = base.weights.TransformIgnorePadding(ks::WeightsLayout::ioyx, ks::WeightsType::F16);
    params.weights = ks::WeightsTensor(alternate.GetDims(), ks::WeightsType::F16, ks::WeightsLayout::ioyx, max_index);
    ASSERT_TRUE(wide_index(params));
    const auto kernels = kernel.GetKernelsData(params);
    ASSERT_EQ(kernels.size(), 1);
    ASSERT_TRUE(kernels[0].weightsReorderParams.is_initialized);
    const auto& final_params = static_cast<const ks::fully_connected_params&>(*kernels[0].params);
    EXPECT_EQ(final_params.weights.GetLayout(), ks::WeightsLayout::oiyx);
    EXPECT_FALSE(wide_index(final_params));
    ASSERT_EQ(kernels[0].kernels.size(), 1);
    ASSERT_TRUE(kernels[0].kernels[0].code.kernelString);
    EXPECT_NE(kernels[0].kernels[0].code.kernelString->jit.find("#define SWIGLU_WIDE_INDEX 0"), std::string::npos);
}

TEST(smoke_fully_connected_mixed_swiglu, wide_index_kernel_compiles) {
    auto& engine = get_test_engine();
    if (sizeof(size_t) <= sizeof(uint32_t) || !ov::intel_gpu::experimental_mixed_swiglu_supported(engine.get_device_info())) {
        GTEST_SKIP() << "Requires 64-bit host sizes and mixed SwiGLU device features";
    }

    namespace ks = kernel_selector;
    constexpr size_t width = 64;
    constexpr size_t outputs = 16;
    ks::fully_connected_params params;
    params.engineInfo.supportedSimdSizes = {32};
    params.engineInfo.maxWorkGroupSize = 32;
    const ks::DataTensor input(std::vector<size_t>{1, width, 1, 1}, ks::Datatype::F32, ks::DataLayout::bfyx);
    params.inputs[0] = ks::DataTensor(input.GetDims(), ks::Datatype::F32, ks::DataLayout::bfyx, std::numeric_limits<uint32_t>::max() - (width - 2));
    params.outputs[0] = ks::DataTensor(std::vector<size_t>{1, outputs, 1, 1}, ks::Datatype::F32, ks::DataLayout::bfyx);
    params.weights = ks::WeightsTensor(std::vector<size_t>{1, 1, width, 2 * outputs}, ks::WeightsType::F16, ks::WeightsLayout::oiyx);
    ks::fused_operation_desc op{};
    op.op_params = std::make_shared<ks::swiglu_fuse_params>(2, outputs, 0, std::numeric_limits<float>::lowest(), std::numeric_limits<float>::max(), 1.0F, 0.0F);
    params.fused_ops.push_back(op);

    ks::FullyConnected_swiglu_mixed kernel;
    const auto kernels = kernel.GetKernelsData(params);
    ASSERT_EQ(kernels.size(), 1);
    ASSERT_EQ(kernels[0].kernels.size(), 1);
    const auto source = kernels[0].kernels[0].code.kernelString;
    ASSERT_TRUE(source);
    ASSERT_NE(source->jit.find("#define SWIGLU_WIDE_INDEX 1"), std::string::npos);

    const auto config = get_test_default_config(engine);
    auto prog = std::make_shared<program>(engine, config);
    kernel_impl_params dummy_params;
    dummy_params.prog = prog.get();
    kernels_cache cache(engine, config, 0, program::make_task_executor(config), ks::KernelBase::get_db().get_batch_headers());
    cache.add_kernels_source(dummy_params, {source}, false);
    ASSERT_NO_THROW(cache.build_all());
    EXPECT_EQ(cache.get_kernels(dummy_params).size(), 1);
}

TEST(smoke_fully_connected_mixed_swiglu, registered_pipeline_selection_and_fallbacks) {
    if (!ov::intel_gpu::experimental_mixed_swiglu_supported(get_test_engine().get_device_info())) {
        GTEST_SKIP() << "Required FP16 and subgroup features are unavailable";
    }

    namespace ops = ov::opset13;
    enum class Case {
        plain,
        dynamic_island,
        dynamic_input,
        bias,
        shared_projection,
        shared_split,
        shared_swish,
        beta,
        width,
        f32_weights,
        short_reduction,
        narrow_long_reduction,
        below_output_threshold,
        output_threshold
    };
    ov::Core core;
    for (const auto test_case : {Case::plain,
                                 Case::dynamic_island,
                                 Case::dynamic_input,
                                 Case::bias,
                                 Case::shared_projection,
                                 Case::shared_split,
                                 Case::shared_swish,
                                 Case::beta,
                                 Case::width,
                                 Case::f32_weights,
                                 Case::short_reduction,
                                 Case::narrow_long_reduction,
                                 Case::below_output_threshold,
                                 Case::output_threshold}) {
        for (size_t gate_index : {size_t{0}, size_t{1}}) {
            for (bool enabled : {false, true}) {
                SCOPED_TRACE(::testing::Message() << "case=" << static_cast<int>(test_case) << " gate=" << gate_index << " enabled=" << enabled);
                size_t width = test_case == Case::width ? 65 : 64;
                size_t outputs = 7;
                if (test_case == Case::short_reduction) {
                    width = 512;
                    outputs = 1;
                } else if (test_case == Case::narrow_long_reduction || test_case == Case::below_output_threshold || test_case == Case::output_threshold) {
                    width = 2048;
                    outputs = 128;
                    if (test_case == Case::narrow_long_reduction) {
                        outputs = 1;
                    } else if (test_case == Case::below_output_threshold) {
                        outputs = 127;
                    }
                }
                const bool dynamic = test_case == Case::dynamic_input || test_case == Case::dynamic_island;
                const float beta = test_case == Case::beta ? 0.5F : 1.0F;
                const auto width_dim = static_cast<int64_t>(width);
                auto input =
                    std::make_shared<ops::Parameter>(ov::element::f32, dynamic ? ov::PartialShape{-1, -1, width_dim} : ov::PartialShape{1, 1, width_dim});
                ov::Output<ov::Node> activation = input;
                if (test_case == Case::dynamic_island) {
                    activation =
                        std::make_shared<ops::Reshape>(input, ops::Constant::create<int64_t>(ov::element::i64, ov::Shape{3}, {1, 1, width_dim}), false);
                }
                std::vector<ov::float16> half_weights(2 * outputs * width);
                for (size_t i = 0; i < half_weights.size(); ++i) {
                    half_weights[i] = ov::float16(static_cast<float>(static_cast<int>(i % 13) - 6) * 0.02F);
                }
                std::vector<float> weights(half_weights.begin(), half_weights.end());
                ov::Output<ov::Node> weight_node;
                if (test_case == Case::f32_weights) {
                    weight_node = ops::Constant::create(ov::element::f32, ov::Shape{2 * outputs, width}, weights);
                } else {
                    weight_node =
                        std::make_shared<ops::Convert>(ops::Constant::create(ov::element::f16, ov::Shape{2 * outputs, width}, half_weights), ov::element::f32);
                }
                auto projection = std::make_shared<ops::MatMul>(activation, weight_node, false, true);
                ov::Output<ov::Node> projected = projection;
                if (test_case == Case::bias) {
                    projected = std::make_shared<ops::Add>(projection, ops::Constant::create(ov::element::f32, ov::Shape{2 * outputs}, {0.125F}));
                }
                auto split = std::make_shared<ops::VariadicSplit>(projected,
                                                                  ops::Constant::create(ov::element::i64, ov::Shape{}, {-1}),
                                                                  ops::Constant::create(ov::element::i64, ov::Shape{2}, {outputs, outputs}));
                auto swish = std::make_shared<ops::Swish>(split->output(gate_index), ops::Constant::create(ov::element::f32, ov::Shape{}, {beta}));
                auto product = std::make_shared<ops::Multiply>(swish, split->output(1 - gate_index));
                ov::OutputVector results{product};
                if (test_case == Case::shared_projection) {
                    results.push_back(projection);
                } else if (test_case == Case::shared_split) {
                    results.push_back(split->output(0));
                } else if (test_case == Case::shared_swish) {
                    results.push_back(swish);
                }
                auto model = std::make_shared<ov::Model>(results, ov::ParameterVector{input});
                if (test_case == Case::shared_swish) {
                    EXPECT_FALSE(ov::intel_gpu::is_experimental_mixed_swiglu(projection));
                }
                auto compiled = core.compile_model(model,
                                                   "GPU",
                                                   ov::hint::inference_precision(ov::element::f32),
                                                   ov::enable_profiling(true),
                                                   ov::intel_gpu::enable_experimental_mixed_swiglu(enabled));
                EXPECT_EQ(compiled.input().get_partial_shape(), input->get_partial_shape());
                auto request = compiled.create_infer_request();
                ov::Tensor data(ov::element::f32, {1, 1, width});
                for (size_t trial = 0; trial < 3; ++trial) {
                    for (size_t i = 0; i < width; ++i) {
                        data.data<float>()[i] = static_cast<float>(static_cast<int>((i + trial) % 9) - 4) * 0.1F;
                    }
                    request.set_input_tensor(data);
                    request.infer();
                    const auto actual = request.get_output_tensor(0);
                    ASSERT_EQ(actual.get_size(), outputs);
                    if (test_case == Case::shared_swish) {
                        ASSERT_EQ(request.get_output_tensor(1).get_size(), outputs);
                    }
                    for (size_t row = 0; row < outputs; ++row) {
                        double gate = test_case == Case::bias ? 0.125 : 0.0;
                        double up = gate;
                        for (size_t col = 0; col < width; ++col) {
                            gate += static_cast<double>(weights[(gate_index * outputs + row) * width + col]) * data.data<float>()[col];
                            up += static_cast<double>(weights[((1 - gate_index) * outputs + row) * width + col]) * data.data<float>()[col];
                        }
                        const auto expected = gate / (1.0 + std::exp(-beta * gate)) * up;
                        EXPECT_TRUE(std::isfinite(actual.data<const float>()[row]));
                        EXPECT_NEAR(actual.data<const float>()[row], expected, 2e-6);
                        if (test_case == Case::shared_swish) {
                            EXPECT_NEAR(request.get_output_tensor(1).data<const float>()[row], gate / (1.0 + std::exp(-gate)), 2e-6);
                        }
                    }
                    size_t fused = 0;
                    for (const auto& info : request.get_profiling_info()) {
                        if (info.status == ov::ProfilingInfo::Status::EXECUTED &&
                            info.exec_type.find("fully_connected_gpu_swiglu_mixed") != std::string::npos) {
                            ++fused;
                        }
                    }
                    const bool eligible = test_case == Case::plain || test_case == Case::dynamic_island || test_case == Case::short_reduction ||
                                          test_case == Case::output_threshold;
                    EXPECT_EQ(fused, static_cast<size_t>(enabled && eligible));
                }
                if (test_case == Case::f32_weights) {
                    bool found_fc = false;
                    for (const auto& node : compiled.get_runtime_model()->get_ordered_ops()) {
                        const auto& info = node->get_rt_info();
                        const auto type = info.find(ov::exec_model_info::LAYER_TYPE);
                        if (type != info.end() && type->second.as<std::string>() == "FullyConnected") {
                            found_fc = true;
                            EXPECT_EQ(info.find("weights_precision"), info.end());
                        }
                    }
                    EXPECT_TRUE(found_fc);
                }
            }
        }
    }
}

TEST(smoke_fully_connected_mixed_swiglu, marked_projection_with_unfused_fc_output) {
    if (!ov::intel_gpu::experimental_mixed_swiglu_supported(get_test_engine().get_device_info())) {
        GTEST_SKIP() << "Required FP16 and subgroup features are unavailable";
    }

    namespace ops = ov::opset13;
    constexpr size_t width = 64;
    constexpr size_t outputs = 7;
    std::vector<ov::float16> weights(2 * outputs * width);
    for (size_t i = 0; i < weights.size(); ++i) {
        weights[i] = ov::float16(static_cast<float>(static_cast<int>(i % 13) - 6) * 0.02F);
    }
    auto input = std::make_shared<ops::Parameter>(ov::element::f32, ov::Shape{1, 1, width});
    auto constant = ops::Constant::create(ov::element::f16, ov::Shape{2 * outputs, width}, weights);
    auto convert = std::make_shared<ops::Convert>(constant, ov::element::f32);
    auto matmul = std::make_shared<ops::MatMul>(input, convert, false, true);
    matmul->set_friendly_name("projection");
    auto split = std::make_shared<ops::VariadicSplit>(matmul,
                                                      ops::Constant::create(ov::element::i64, ov::Shape{}, {-1}),
                                                      ops::Constant::create(ov::element::i64, ov::Shape{2}, {outputs, outputs}));
    auto swish = std::make_shared<ops::Swish>(split->output(0));
    auto product = std::make_shared<ops::Multiply>(swish, split->output(1));
    auto model = std::make_shared<ov::Model>(ov::OutputVector{product}, ov::ParameterVector{input});
    ASSERT_TRUE(ov::intel_gpu::is_experimental_mixed_swiglu(matmul));
    matmul->get_rt_info()[ov::intel_gpu::experimental_mixed_swiglu_marker] = true;
    ov::pass::Manager manager;
    manager.register_pass<ov::intel_gpu::ConvertMatMulToFullyConnected>(false, true);
    manager.run_passes(model);
    std::shared_ptr<ov::intel_gpu::op::FullyConnected> fc;
    for (const auto& node : model->get_ops()) {
        if (auto candidate = ov::as_type_ptr<ov::intel_gpu::op::FullyConnected>(node)) {
            fc = candidate;
        }
    }
    ASSERT_NE(fc, nullptr);
    ASSERT_EQ(fc->get_input_element_type(1), ov::element::f16);
    // The test resumes from an intermediate graph, so preserve its weights through Core's earlier precision pass.
    ov::disable_conversion(fc->get_input_node_shared_ptr(1), ov::element::f16, ov::element::f32);
    model->add_results({std::make_shared<ops::Result>(fc)});

    ov::Core core;
    auto compiled = core.compile_model(model,
                                       "GPU",
                                       ov::hint::inference_precision(ov::element::f32),
                                       ov::num_streams(1),
                                       ov::enable_profiling(true),
                                       ov::intel_gpu::enable_experimental_mixed_swiglu(true));
    auto request = compiled.create_infer_request();
    ov::Tensor data(ov::element::f32, {1, 1, width});
    for (size_t i = 0; i < width; ++i) {
        data.data<float>()[i] = static_cast<float>(static_cast<int>(i % 9) - 4) * 0.1F;
    }
    request.set_input_tensor(data);
    request.infer();
    const auto projection = request.get_output_tensor(1);
    const auto actual = request.get_output_tensor(0);
    ASSERT_EQ(projection.get_size(), 2 * outputs);
    ASSERT_EQ(actual.get_size(), outputs);
    std::vector<double> expected(2 * outputs, 0.0);
    for (size_t row = 0; row < expected.size(); ++row) {
        for (size_t col = 0; col < width; ++col) {
            expected[row] += static_cast<double>(weights[row * width + col]) * data.data<float>()[col];
        }
        EXPECT_NEAR(projection.data<const float>()[row], expected[row], 2e-6);
    }
    for (size_t row = 0; row < outputs; ++row) {
        EXPECT_NEAR(actual.data<const float>()[row], expected[row] / (1.0 + std::exp(-expected[row])) * expected[row + outputs], 2e-6);
    }
    bool executed_fc = false;
    bool executed_swiglu = false;
    for (const auto& info : request.get_profiling_info()) {
        if (info.status == ov::ProfilingInfo::Status::EXECUTED) {
            EXPECT_EQ(info.exec_type.find("fully_connected_gpu_swiglu_mixed"), std::string::npos);
            executed_fc |= info.node_name.find("projection") != std::string::npos;
            executed_swiglu |= info.exec_type.find("swiglu_gpu") != std::string::npos;
        }
    }
    EXPECT_TRUE(executed_fc);
    EXPECT_TRUE(executed_swiglu);

    std::shared_ptr<ov::Node> runtime_fc;
    std::shared_ptr<ov::Node> runtime_swiglu;
    for (const auto& node : compiled.get_runtime_model()->get_ordered_ops()) {
        const auto& info = node->get_rt_info();
        const auto layer_type = info.find(ov::exec_model_info::LAYER_TYPE);
        if (layer_type == info.end()) {
            continue;
        }
        if (layer_type->second.as<std::string>() == "FullyConnected") {
            ASSERT_EQ(runtime_fc, nullptr);
            runtime_fc = node;
        } else if (layer_type->second.as<std::string>() == "swiglu") {
            ASSERT_EQ(runtime_swiglu, nullptr);
            runtime_swiglu = node;
        }
    }
    ASSERT_NE(runtime_fc, nullptr);
    ASSERT_NE(runtime_swiglu, nullptr);
    const auto& fc_info = runtime_fc->get_rt_info();
    ASSERT_NE(fc_info.find("weights_precision"), fc_info.end());
    EXPECT_EQ(fc_info.at("weights_precision").as<std::string>(), "f16") << fc_info.at(ov::exec_model_info::IMPL_TYPE).as<std::string>();
    ASSERT_EQ(runtime_swiglu->get_input_size(), 1);
    EXPECT_EQ(runtime_swiglu->get_input_node_shared_ptr(0), runtime_fc);
}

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
