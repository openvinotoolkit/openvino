// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fusion_test_common.hpp"

#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/quantize.hpp>
#include <intel_gpu/primitives/eltwise.hpp>
#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/deconvolution.hpp>

#include <cmath>

using namespace cldnn;
using namespace ::tests;

namespace {

struct deconv_test_params {
    tensor in_shape;
    tensor out_shape;
    tensor kernel;
    ov::Strides stride;
    ov::CoordinateDiff pad;
    ov::Strides dilation;
    uint32_t groups;
    data_types data_type;
    format input_format;
    data_types weights_type;
    format weights_format;
    data_types default_type;
    format default_format;
    size_t expected_fused_primitives;
    size_t expected_fused_primitives_onednn;
    size_t expected_not_fused_primitives;
};

struct deconv_eltw_test_params {
    tensor in_shape;
    tensor out_shape;
    tensor eltw_shape;
    tensor kernel;
    ov::Strides stride;
    ov::CoordinateDiff pad;
    ov::Strides dilation;
    uint32_t groups;
    data_types data_type;
    format input_format;
    data_types weights_type;
    format weights_format;
    data_types default_type;
    format default_format;
    size_t expected_fused_primitives;
    size_t expected_fused_primitives_onednn;
    size_t expected_not_fused_primitives;
};

struct deconv_new_shape_infer_test_params {
    ov::PartialShape in_shape;
    ov::PartialShape out_shape;
    ov::PartialShape kernel;
    ov::Strides stride;
    ov::CoordinateDiff pad;
    ov::Strides dilation;
    uint32_t groups;
    data_types data_type;
    format input_format;
    data_types weights_type;
    format weights_format;
    data_types default_type;
    format default_format;
    size_t expected_fused_primitives;
    size_t expected_fused_primitives_onednn;
    size_t expected_not_fused_primitives;
};

class DeconvolutionFusingTest : public ::BaseFusingTest<deconv_test_params> {
public:
    void execute(deconv_test_params& p, bool is_caching_test = false) {
        execute(p, get_mem(get_input_layout(p)), is_caching_test);
    }
    void execute(deconv_test_params& p, cldnn::memory::ptr input_prim, bool is_caching_test = false) {
        if (engine.get_device_info().supports_immad)
            p.expected_fused_primitives = p.expected_fused_primitives_onednn;

        network::ptr network_not_fused = get_network(this->engine, this->topology_non_fused, cfg_not_fused, get_test_stream_ptr(cfg_not_fused), is_caching_test);
        network::ptr network_fused = get_network(this->engine, this->topology_fused, cfg_fused, get_test_stream_ptr(cfg_fused), is_caching_test);
        network_fused->set_input_data("input", input_prim);
        network_not_fused->set_input_data("input", input_prim);

        compare(*network_not_fused, *network_fused, p);
        auto find_conv = [](primitive_info& p) -> bool {
            if (p.original_id == "deconv")
                return true;
            return false;
        };

        auto pi_fused = network_fused->get_primitives_info();
        auto info_fused = std::find_if(pi_fused.begin(), pi_fused.end(), find_conv);
        if (info_fused != pi_fused.end())
            std::cout << "kernel: " << info_fused->kernel_id << std::endl;
    }

    layout get_input_layout(deconv_test_params& p) {
        auto pad = p.pad;
        std::vector<ov::Dimension::value_type> pad_ = { 0, 0, pad[1], pad[0] };
        return layout{ p.data_type, p.input_format, p.in_shape, padding{ pad_ } };
    }

    layout get_per_channel_layout(deconv_test_params& p) {
        return layout{ p.default_type, p.default_format, tensor{1, p.out_shape.feature[0], 1, 1} };
    }
};

class DeconvolutionFusingNewShapeInferTest : public ::BaseFusingTest<deconv_new_shape_infer_test_params> {
public:
    void SetUp() override {
        rg.set_seed(GET_SUITE_NAME);
        cfg_fused = get_test_default_config(engine);
        cfg_not_fused = get_test_default_config(engine);

        cfg_fused.set_property(ov::intel_gpu::optimize_data(true));
        cfg_fused.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        cfg_not_fused.set_property(ov::intel_gpu::optimize_data(false));
        cfg_not_fused.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        cfg_not_fused.set_property(ov::intel_gpu::allow_static_input_reorder(true));
    }

    void execute(deconv_new_shape_infer_test_params& p, bool is_caching_test = false) {
        execute(p, get_mem(get_input_layout(p)), is_caching_test);
    }
    void execute(deconv_new_shape_infer_test_params& p, cldnn::memory::ptr input_prim, bool is_caching_test = false) {
        if (engine.get_device_info().supports_immad)
            p.expected_fused_primitives = p.expected_fused_primitives_onednn;

        network::ptr network_not_fused = get_network(this->engine, this->topology_non_fused, cfg_not_fused, get_test_stream_ptr(cfg_not_fused), is_caching_test);
        network::ptr network_fused = get_network(this->engine, this->topology_fused, cfg_fused, get_test_stream_ptr(cfg_fused), is_caching_test);
        network_fused->set_input_data("input", input_prim);
        network_not_fused->set_input_data("input", input_prim);

        compare(*network_not_fused, *network_fused, p);
        auto find_conv = [](primitive_info& p) -> bool {
            if (p.original_id == "deconv")
                return true;
            return false;
        };

        auto pi_fused = network_fused->get_primitives_info();
        auto info_fused = std::find_if(pi_fused.begin(), pi_fused.end(), find_conv);
        if (info_fused != pi_fused.end())
            std::cout << "kernel: " << info_fused->kernel_id << std::endl;
    }

    layout get_input_layout(deconv_new_shape_infer_test_params& p) {
        auto pad = p.pad;
        std::vector<ov::Dimension::value_type> pad_ = { 0, 0, pad[0] };
        return layout{ p.in_shape, p.data_type, p.input_format, padding{ pad_ } };
    }

    layout get_weights_layout(deconv_new_shape_infer_test_params& p) {
        return layout{ p.kernel, p.weights_type, p.weights_format };
    }

    layout get_bias_layout(deconv_new_shape_infer_test_params& p) {
        return layout{ ov::PartialShape{1, static_cast<int64_t>(p.out_shape.get_shape().at(1)), 1}, p.default_type, format::bfyx };
    }
};

class ConvEltwTest : public ::BaseFusingTest<deconv_eltw_test_params> {
public:

    void execute(deconv_eltw_test_params& p) {
        if (engine.get_device_info().supports_immad)
            p.expected_fused_primitives = p.expected_fused_primitives_onednn;

        auto input_prim = get_mem(get_input_layout(p));
        network network_not_fused(this->engine, this->topology_non_fused, cfg_not_fused);
        network network_fused(this->engine, this->topology_fused, cfg_fused);
        network_fused.set_input_data("input", input_prim);
        network_not_fused.set_input_data("input", input_prim);

        compare(network_not_fused, network_fused, p);
        auto find_prim = [](primitive_info& p) -> bool {
            // Add more ids when needed
            if (p.original_id == "deconv_prim")
                return true;
            return false;
        };

        auto pi_fused = network_fused.get_primitives_info();
        auto info_fused = std::find_if(pi_fused.begin(), pi_fused.end(), find_prim);
        if (info_fused != pi_fused.end())
            std::cout << "kernel: " << info_fused->kernel_id << std::endl;
    }

    layout get_input_layout(deconv_eltw_test_params& p) {
        auto pad = p.pad;
        std::vector<ov::Dimension::value_type> pad_ = { 0, 0, pad[1], pad[0] };
        return layout{ p.data_type, p.input_format, p.in_shape, padding{ pad_ } };
    }

    layout get_per_channel_layout(deconv_eltw_test_params& p) {
        return layout{ p.default_type, p.default_format, tensor{ 1, p.out_shape.feature[0], 1, 1 } };
    }
};
}  // namespace

/* ----------------------------------------------------------------------------------------------------- */
/* --------------------------------------- Deconvolution cases ----------------------------------------- */
/* ----------------------------------------------------------------------------------------------------- */

// in_shape; out_shape; kernel; stride; pad; dilation; groups; data_type; input_format; weights_type; weights_format; default_type; default_format;
#define CASE_DECONV_FP32_1 { 1, 15, 4, 5 }, { 1, 30, 6, 7 }, { 1, 1, 3, 3 }, { 1, 1 }, { 0, 0 }, { 1, 1 }, 1, data_types::f32, format::bfyx, data_types::f32, format::oiyx, data_types::f32, format::bfyx
#define CASE_DECONV_FP32_2 { 1, 16, 4, 5 }, { 1, 32, 6, 7 }, { 1, 1, 3, 3 }, { 1, 1 }, { 0, 0 }, { 1, 1 }, 1, data_types::f32, format::b_fs_yx_fsv16, data_types::f32, format::is_os_yx_isv16_osv16, data_types::f32, format::bfyx
#define CASE_DECONV_FP32_3 { 1, 16, 4, 5 }, { 1, 32, 4, 5 }, { 1, 1, 1, 1 }, { 1, 1 }, { 0, 0 }, { 1, 1 }, 1, data_types::f32, format::b_fs_yx_fsv16, data_types::f32, format::is_os_yx_isv16_osv16, data_types::f32, format::bfyx
#define CASE_DECONV_FP32_4 { 1, 32, 4, 5 }, { 1, 32, 4, 5 }, { 1, 1, 3, 3 }, { 1, 1 }, { 1, 1 }, { 1, 1 }, 32, data_types::f32, format::b_fs_yx_fsv16, data_types::f32,  format::gs_oiyx_gsv16, data_types::f32, format::bfyx
#define CASE_DECONV_FP32_5 { 1, 15, 4, 5 }, { 1, 30, 9, 11 }, { 1, 1, 3, 3 }, { 2, 2 }, { 0, 0 }, { 1, 1 }, 1, data_types::f32, format::bfyx, data_types::f32, format::oiyx, data_types::f32, format::bfyx
#define CASE_DECONV_FP32_6 { 1, 16, 4, 5 }, { 1, 32, 9, 11 }, { 1, 1, 3, 3 }, { 2, 2 }, { 0, 0 }, { 1, 1 }, 1, data_types::f32, format::b_fs_yx_fsv16, data_types::f32, format::is_os_yx_isv16_osv16, data_types::f32, format::bfyx
#define CASE_DECONV_FP32_7 { 1, 16, 4, 5 }, { 1, 32, 7, 9 }, { 1, 1, 1, 1 }, { 2, 2 }, { 0, 0 }, { 1, 1 }, 1, data_types::f32, format::b_fs_yx_fsv16, data_types::f32, format::is_os_yx_isv16_osv16, data_types::f32, format::bfyx
#define CASE_DECONV_FP32_8 { 1, 32, 4, 5 }, { 1, 32, 7, 9 }, { 1, 1, 3, 3 }, { 2, 2 }, { 1, 1 }, { 1, 1 }, 32, data_types::f32, format::b_fs_yx_fsv16, data_types::f32,  format::gs_oiyx_gsv16, data_types::f32, format::bfyx

// 1D deconv
#define CASE_DECONV_1D_FP32_1 { 1, 512, 1500 }, { 1, 256, 12008 }, { 256, 512, 16 }, { 8 }, { 0 }, { 1 }, 1, data_types::f32, format::bfyx, data_types::f32, format::oiyx, data_types::f32, format::bfyx

#define CASE_DECONV_FP16_1 { 1, 15, 4, 5 }, { 1, 30, 6, 7 }, { 1, 1, 3, 3 }, { 1, 1 }, { 0, 0 }, { 1, 1 }, 1, data_types::f16, format::bfyx, data_types::f16, format::oiyx, data_types::f16, format::bfyx
#define CASE_DECONV_FP16_2 { 1, 16, 4, 5 }, { 1, 32, 6, 7 }, { 1, 1, 3, 3 }, { 1, 1 }, { 0, 0 }, { 1, 1 }, 1, data_types::f16, format::b_fs_yx_fsv16, data_types::f16, format::is_os_yx_isv16_osv16, data_types::f16, format::bfyx
#define CASE_DECONV_FP16_3 { 1, 16, 4, 5 }, { 1, 32, 4, 5 }, { 1, 1, 1, 1 }, { 1, 1 }, { 0, 0 }, { 1, 1 }, 1, data_types::f16, format::b_fs_yx_fsv16, data_types::f16, format::is_os_yx_isv16_osv16, data_types::f16, format::bfyx
#define CASE_DECONV_FP16_4 { 1, 32, 4, 5 }, { 1, 32, 4, 5 }, { 1, 1, 3, 3 }, { 1, 1 }, { 1, 1 }, { 1, 1 }, 32, data_types::f16, format::b_fs_yx_fsv16, data_types::f16,  format::gs_oiyx_gsv16, data_types::f16, format::bfyx
#define CASE_DECONV_FP16_5 { 1, 15, 4, 5 }, { 1, 30, 9, 11 }, { 1, 1, 3, 3 }, { 2, 2 }, { 0, 0 }, { 1, 1 }, 1, data_types::f16, format::bfyx, data_types::f16, format::oiyx, data_types::f16, format::bfyx
#define CASE_DECONV_FP16_6 { 1, 16, 4, 5 }, { 1, 32, 9, 11 }, { 1, 1, 3, 3 }, { 2, 2 }, { 0, 0 }, { 1, 1 }, 1, data_types::f16, format::b_fs_yx_fsv16, data_types::f16, format::is_os_yx_isv16_osv16, data_types::f16, format::bfyx
#define CASE_DECONV_FP16_7 { 1, 16, 4, 5 }, { 1, 32, 7, 9 }, { 1, 1, 1, 1 }, { 2, 2 }, { 0, 0 }, { 1, 1 }, 1, data_types::f16, format::b_fs_yx_fsv16, data_types::f16, format::is_os_yx_isv16_osv16, data_types::f16, format::bfyx
#define CASE_DECONV_FP16_8 { 1, 32, 4, 5 }, { 1, 32, 7, 9 }, { 1, 1, 3, 3 }, { 2, 2 }, { 1, 1 }, { 1, 1 }, 32, data_types::f16, format::b_fs_yx_fsv16, data_types::f16,  format::gs_oiyx_gsv16, data_types::f16, format::bfyx
// 1D deconv when the size of x axis is 1
#define CASE_DECONV_FP16_9 { 1, 768, 1, 302 }, { 1, 384, 1, 1212 }, { 1, 1, 1, 8 }, { 4, 1 }, { 0, 0 }, { 1, 1 }, 1, data_types::f16, format::bfyx, data_types::f16,  format::oiyx, data_types::f16, format::bfyx

#define CASE_DECONV_S8S8_1 { 1, 15, 4, 5 }, { 1, 30, 6, 7 }, { 1, 1, 3, 3 }, { 1, 1 }, { 0, 0 }, { 1, 1 }, 1, data_types::i8, format::bfyx, data_types::i8, format::oiyx, data_types::f32, format::bfyx
#define CASE_DECONV_S8S8_2 { 1, 16, 4, 5 }, { 1, 32, 6, 7 }, { 1, 1, 3, 3 }, { 1, 1 }, { 0, 0 }, { 1, 1 }, 1, data_types::i8, format::b_fs_yx_fsv16, data_types::i8, format::oiyx, data_types::f32, format::bfyx
#define CASE_DECONV_S8S8_3 { 1, 16, 4, 5 }, { 1, 32, 4, 5 }, { 1, 1, 1, 1 }, { 1, 1 }, { 0, 0 }, { 1, 1 }, 1, data_types::i8, format::b_fs_yx_fsv16, data_types::i8, format::oiyx, data_types::f32, format::bfyx
#define CASE_DECONV_S8S8_4 { 1, 32, 4, 5 }, { 1, 32, 4, 5 }, { 1, 1, 3, 3 }, { 1, 1 }, { 1, 1 }, { 1, 1 }, 32, data_types::i8, format::b_fs_yx_fsv16, data_types::i8,  format::goiyx, data_types::f32, format::bfyx
#define CASE_DECONV_S8S8_5 { 1, 15, 4, 5 }, { 1, 30, 9, 11 }, { 1, 1, 3, 3 }, { 2, 2 }, { 0, 0 }, { 1, 1 }, 1, data_types::i8, format::bfyx, data_types::i8, format::oiyx, data_types::f32, format::bfyx
#define CASE_DECONV_S8S8_6 { 1, 16, 4, 5 }, { 1, 32, 9, 11 }, { 1, 1, 3, 3 }, { 2, 2 }, { 0, 0 }, { 1, 1 }, 1, data_types::i8, format::b_fs_yx_fsv16, data_types::i8, format::oiyx, data_types::f32, format::bfyx
#define CASE_DECONV_S8S8_7 { 1, 16, 4, 5 }, { 1, 32, 7, 9 }, { 1, 1, 1, 1 }, { 2, 2 }, { 0, 0 }, { 1, 1 }, 1, data_types::i8, format::b_fs_yx_fsv16, data_types::i8, format::oiyx, data_types::f32, format::bfyx
#define CASE_DECONV_S8S8_8 { 1, 32, 4, 5 }, { 1, 32, 7, 9 }, { 1, 1, 3, 3 }, { 2, 2 }, { 1, 1 }, { 1, 1 }, 32, data_types::i8, format::b_fs_yx_fsv16, data_types::i8,  format::goiyx, data_types::f32, format::bfyx

#define CASE_DECONV_U8S8_1 { 1, 15, 4, 5 }, { 1, 30, 6, 7 }, { 1, 1, 3, 3 }, { 1, 1 }, { 0, 0 }, { 1, 1 }, 1, data_types::u8, format::bfyx, data_types::i8, format::oiyx, data_types::f32, format::bfyx
#define CASE_DECONV_U8S8_2 { 1, 16, 4, 5 }, { 1, 32, 6, 7 }, { 1, 1, 3, 3 }, { 1, 1 }, { 0, 0 }, { 1, 1 }, 1, data_types::u8, format::b_fs_yx_fsv16, data_types::i8, format::oiyx, data_types::f32, format::bfyx
#define CASE_DECONV_U8S8_3 { 1, 16, 4, 5 }, { 1, 32, 4, 5 }, { 1, 1, 1, 1 }, { 1, 1 }, { 0, 0 }, { 1, 1 }, 1, data_types::u8, format::b_fs_yx_fsv16, data_types::i8, format::oiyx, data_types::f32, format::bfyx
#define CASE_DECONV_U8S8_4 { 1, 32, 4, 5 }, { 1, 32, 4, 5 }, { 1, 1, 3, 3 }, { 1, 1 }, { 1, 1 }, { 1, 1 }, 32, data_types::u8, format::b_fs_yx_fsv16, data_types::i8,  format::goiyx, data_types::f32, format::bfyx
#define CASE_DECONV_U8S8_5 { 1, 15, 4, 5 }, { 1, 30, 9, 11 }, { 1, 1, 3, 3 }, { 2, 2 }, { 0, 0 }, { 1, 1 }, 1, data_types::u8, format::bfyx, data_types::i8, format::oiyx, data_types::f32, format::bfyx
#define CASE_DECONV_U8S8_6 { 1, 16, 4, 5 }, { 1, 32, 9, 11 }, { 1, 1, 3, 3 }, { 2, 2 }, { 0, 0 }, { 1, 1 }, 1, data_types::u8, format::b_fs_yx_fsv16, data_types::i8, format::oiyx, data_types::f32, format::bfyx
#define CASE_DECONV_U8S8_7 { 1, 16, 4, 5 }, { 1, 32, 7, 9 }, { 1, 1, 1, 1 }, { 2, 2 }, { 0, 0 }, { 1, 1 }, 1, data_types::u8, format::b_fs_yx_fsv16, data_types::i8, format::oiyx, data_types::f32, format::bfyx
#define CASE_DECONV_U8S8_8 { 1, 32, 4, 5 }, { 1, 32, 7, 9 }, { 1, 1, 3, 3 }, { 2, 2 }, { 1, 1 }, { 1, 1 }, 32, data_types::u8, format::b_fs_yx_fsv16, data_types::i8,  format::goiyx, data_types::f32, format::bfyx


// 3D
// in_shape; out_shape; kernel; stride; pad; dilation; groups; data_type; input_format; weights_type; weights_format; default_type; default_format;
#define CASE_DECONV_FP32_3D_1 { 1, 15, 4, 5, 3 }, { 1, 30, 6, 7, 5 }, { 1, 1, 3, 3, 3 }, { 1, 1, 1 }, { 0, 0, 0 }, { 1, 1, 1 }, 1, data_types::f32, format::bfzyx, data_types::f32, format::oizyx, data_types::f32, format::bfzyx
#define CASE_DECONV_FP32_3D_2 { 1, 16, 4, 5, 3 }, { 1, 32, 6, 7, 5 }, { 1, 1, 3, 3, 3 }, { 1, 1, 1 }, { 0, 0, 0 }, { 1, 1, 1 }, 1, data_types::f32, format::b_fs_zyx_fsv16, data_types::f32, format::is_os_zyx_isv16_osv16, data_types::f32, format::bfzyx
#define CASE_DECONV_FP32_3D_3 { 1, 16, 4, 5, 3 }, { 1, 32, 4, 5, 3 }, { 1, 1, 1, 1, 1 }, { 1, 1, 1 }, { 0, 0, 0 }, { 1, 1, 1 }, 1, data_types::f32, format::b_fs_zyx_fsv16, data_types::f32, format::is_os_zyx_isv16_osv16, data_types::f32, format::bfzyx
#define CASE_DECONV_FP32_3D_4 { 1, 32, 4, 5, 3 }, { 1, 32, 4, 5, 3 }, { 1, 1, 3, 3, 3 }, { 1, 1, 1 }, { 1, 1, 1 }, { 1, 1, 1 }, 32, data_types::f32, format::b_fs_zyx_fsv16, data_types::f32,  format::gs_oizyx_gsv16, data_types::f32, format::bfzyx
#define CASE_DECONV_FP32_3D_5 { 1, 15, 4, 5, 3 }, { 1, 30, 9, 11, 7 }, { 1, 1, 3, 3, 3 }, { 2, 2, 2 }, { 0, 0, 0 }, { 1, 1, 1 }, 1, data_types::f32, format::bfzyx, data_types::f32, format::oizyx, data_types::f32, format::bfzyx
#define CASE_DECONV_FP32_3D_6 { 1, 16, 4, 5, 3 }, { 1, 32, 9, 11, 7 }, { 1, 1, 3, 3, 3 }, { 2, 2, 2 }, { 0, 0, 0 }, { 1, 1, 1 }, 1, data_types::f32, format::b_fs_zyx_fsv16, data_types::f32, format::is_os_zyx_isv16_osv16, data_types::f32, format::bfzyx
#define CASE_DECONV_FP32_3D_7 { 1, 16, 4, 5, 3 }, { 1, 32, 7, 9, 5 }, { 1, 1, 1, 1, 1 }, { 2, 2, 2 }, { 0, 0, 0 }, { 1, 1, 1 }, 1, data_types::f32, format::b_fs_zyx_fsv16, data_types::f32, format::is_os_zyx_isv16_osv16, data_types::f32, format::bfzyx
#define CASE_DECONV_FP32_3D_8 { 1, 32, 4, 5, 3 }, { 1, 32, 7, 9, 5 }, { 1, 1, 3, 3, 3 }, { 2, 2, 2 }, { 1, 1, 1 }, { 1, 1, 1 }, 32, data_types::f32, format::b_fs_zyx_fsv16, data_types::f32,  format::gs_oizyx_gsv16, data_types::f32, format::bfzyx
#define CASE_DECONV_FP32_3D_9 { 16, 16, 4, 5, 3 }, { 16, 32, 7, 9, 5 }, { 1, 1, 1, 1, 1 }, { 2, 2, 2 }, { 0, 0, 0 }, { 1, 1, 1 }, 1, data_types::f32, format::bs_fs_zyx_bsv16_fsv16, data_types::f32, format::is_os_zyx_isv16_osv16, data_types::f32, format::bfzyx

#define CASE_DECONV_FP16_3D_1 { 1, 15, 4, 5, 3 }, { 1, 30, 6, 7, 5 }, { 1, 1, 3, 3, 3 }, { 1, 1, 1 }, { 0, 0, 0 }, { 1, 1, 1 }, 1, data_types::f16, format::bfzyx, data_types::f16, format::oizyx, data_types::f16, format::bfzyx
#define CASE_DECONV_FP16_3D_2 { 1, 16, 4, 5, 3 }, { 1, 32, 6, 7, 5 }, { 1, 1, 3, 3, 3 }, { 1, 1, 1 }, { 0, 0, 0 }, { 1, 1, 1 }, 1, data_types::f16, format::b_fs_zyx_fsv16, data_types::f16, format::is_os_zyx_isv16_osv16, data_types::f16, format::bfzyx
#define CASE_DECONV_FP16_3D_3 { 1, 16, 4, 5, 3 }, { 1, 32, 4, 5, 3 }, { 1, 1, 1, 1, 1 }, { 1, 1, 1 }, { 0, 0, 0 }, { 1, 1, 1 }, 1, data_types::f16, format::b_fs_zyx_fsv16, data_types::f16, format::is_os_zyx_isv16_osv16, data_types::f16, format::bfzyx
#define CASE_DECONV_FP16_3D_4 { 1, 32, 4, 5, 3 }, { 1, 32, 4, 5, 3 }, { 1, 1, 3, 3, 3 }, { 1, 1, 1 }, { 1, 1, 1 }, { 1, 1, 1 }, 32, data_types::f16, format::b_fs_zyx_fsv16, data_types::f16,  format::gs_oizyx_gsv16, data_types::f16, format::bfzyx
#define CASE_DECONV_FP16_3D_5 { 1, 15, 4, 5, 3 }, { 1, 30, 9, 11, 7 }, { 1, 1, 3, 3, 3 }, { 2, 2, 2 }, { 0, 0, 0 }, { 1, 1, 1 }, 1, data_types::f16, format::bfzyx, data_types::f16, format::oizyx, data_types::f16, format::bfzyx
#define CASE_DECONV_FP16_3D_6 { 1, 16, 4, 5, 3 }, { 1, 32, 9, 11, 7 }, { 1, 1, 3, 3, 3 }, { 2, 2, 2 }, { 0, 0, 0 }, { 1, 1, 1 }, 1, data_types::f16, format::b_fs_zyx_fsv16, data_types::f16, format::is_os_zyx_isv16_osv16, data_types::f16, format::bfzyx
#define CASE_DECONV_FP16_3D_7 { 1, 16, 4, 5, 3 }, { 1, 32, 7, 9, 5 }, { 1, 1, 1, 1, 1 }, { 2, 2, 2 }, { 0, 0, 0 }, { 1, 1, 1 }, 1, data_types::f16, format::b_fs_zyx_fsv16, data_types::f16, format::is_os_zyx_isv16_osv16, data_types::f16, format::bfzyx
#define CASE_DECONV_FP16_3D_8 { 1, 32, 4, 5, 3 }, { 1, 32, 7, 9, 5 }, { 1, 1, 3, 3, 3 }, { 2, 2, 2 }, { 1, 1, 1 }, { 1, 1, 1 }, 32, data_types::f16, format::b_fs_zyx_fsv16, data_types::f16,  format::gs_oizyx_gsv16, data_types::f16, format::bfzyx
#define CASE_DECONV_FP16_3D_9 { 16, 16, 4, 5, 3 }, { 16, 32, 7, 9, 5 }, { 1, 1, 1, 1, 1 }, { 2, 2, 2 }, { 0, 0, 0 }, { 1, 1, 1 }, 1, data_types::f16, format::bs_fs_zyx_bsv16_fsv16, data_types::f16, format::is_os_zyx_isv16_osv16, data_types::f16, format::bfzyx

#define CASE_DECONV_S8S8_3D_1 { 1, 15, 4, 5, 3 }, { 1, 30, 6, 7, 5 }, { 1, 1, 3, 3, 3 }, { 1, 1, 1 }, { 0, 0, 0 }, { 1, 1, 1 }, 1, data_types::i8, format::bfzyx, data_types::i8, format::oizyx, data_types::f32, format::bfzyx
#define CASE_DECONV_S8S8_3D_2 { 1, 16, 4, 5, 3 }, { 1, 32, 6, 7, 5 }, { 1, 1, 3, 3, 3 }, { 1, 1, 1 }, { 0, 0, 0 }, { 1, 1, 1 }, 1, data_types::i8, format::b_fs_zyx_fsv16, data_types::i8, format::oizyx, data_types::f32, format::bfzyx
#define CASE_DECONV_S8S8_3D_3 { 1, 16, 4, 5, 3 }, { 1, 32, 4, 5, 3 }, { 1, 1, 1, 1, 1 }, { 1, 1, 1 }, { 0, 0, 0 }, { 1, 1, 1 }, 1, data_types::i8, format::b_fs_zyx_fsv16, data_types::i8, format::oizyx, data_types::f32, format::bfzyx
#define CASE_DECONV_S8S8_3D_4 { 1, 32, 4, 5, 3 }, { 1, 32, 4, 5, 3 }, { 1, 1, 3, 3, 3 }, { 1, 1, 1 }, { 1, 1, 1 }, { 1, 1, 1 }, 32, data_types::i8, format::b_fs_zyx_fsv16, data_types::i8,  format::goizyx, data_types::f32, format::bfzyx
#define CASE_DECONV_S8S8_3D_5 { 1, 15, 4, 5, 3 }, { 1, 30, 9, 11, 7 }, { 1, 1, 3, 3, 3 }, { 2, 2, 2 }, { 0, 0, 0 }, { 1, 1, 1 }, 1, data_types::i8, format::bfzyx, data_types::i8, format::oizyx, data_types::f32, format::bfzyx
#define CASE_DECONV_S8S8_3D_6 { 1, 16, 4, 5, 3 }, { 1, 32, 9, 11, 7 }, { 1, 1, 3, 3, 3 }, { 2, 2, 2 }, { 0, 0, 0 }, { 1, 1, 1 }, 1, data_types::i8, format::b_fs_zyx_fsv16, data_types::i8, format::oizyx, data_types::f32, format::bfzyx
#define CASE_DECONV_S8S8_3D_7 { 1, 16, 4, 5, 3 }, { 1, 32, 7, 9, 5 }, { 1, 1, 1, 1, 1 }, { 2, 2, 2 }, { 0, 0, 0 }, { 1, 1, 1 }, 1, data_types::i8, format::b_fs_zyx_fsv16, data_types::i8, format::oizyx, data_types::f32, format::bfzyx
#define CASE_DECONV_S8S8_3D_8 { 1, 32, 4, 5, 3 }, { 1, 32, 7, 9, 5 }, { 1, 1, 3, 3, 3 }, { 2, 2, 2 }, { 1, 1, 1 }, { 1, 1, 1 }, 32, data_types::i8, format::b_fs_zyx_fsv16, data_types::i8,  format::goizyx, data_types::f32, format::bfzyx

#define CASE_DECONV_U8S8_3D_1 { 1, 15, 4, 5, 3 }, { 1, 30, 6, 7, 5 }, { 1, 1, 3, 3, 3 }, { 1, 1, 1 }, { 0, 0, 0 }, { 1, 1, 1 }, 1, data_types::u8, format::bfzyx, data_types::i8, format::oizyx, data_types::f32, format::bfzyx
#define CASE_DECONV_U8S8_3D_2 { 1, 16, 4, 5, 3 }, { 1, 32, 6, 7, 5 }, { 1, 1, 3, 3, 3 }, { 1, 1, 1 }, { 0, 0, 0 }, { 1, 1, 1 }, 1, data_types::u8, format::b_fs_zyx_fsv16, data_types::i8, format::oizyx, data_types::f32, format::bfzyx
#define CASE_DECONV_U8S8_3D_3 { 1, 16, 4, 5, 3 }, { 1, 32, 4, 5, 3 }, { 1, 1, 1, 1, 1 }, { 1, 1, 1 }, { 0, 0, 0 }, { 1, 1, 1 }, 1, data_types::u8, format::b_fs_zyx_fsv16, data_types::i8, format::oizyx, data_types::f32, format::bfzyx
#define CASE_DECONV_U8S8_3D_4 { 1, 32, 4, 5, 3 }, { 1, 32, 4, 5, 3 }, { 1, 1, 3, 3, 3 }, { 1, 1, 1 }, { 1, 1, 1 }, { 1, 1, 1 }, 32, data_types::u8, format::b_fs_zyx_fsv16, data_types::i8,  format::goizyx, data_types::f32, format::bfzyx
#define CASE_DECONV_U8S8_3D_5 { 1, 15, 4, 5, 3 }, { 1, 30, 9, 11, 7 }, { 1, 1, 3, 3, 3 }, { 2, 2, 2 }, { 0, 0, 0 }, { 1, 1, 1 }, 1, data_types::u8, format::bfzyx, data_types::i8, format::oizyx, data_types::f32, format::bfzyx
#define CASE_DECONV_U8S8_3D_6 { 1, 16, 4, 5, 3 }, { 1, 32, 9, 11, 7 }, { 1, 1, 3, 3, 3 }, { 2, 2, 2 }, { 0, 0, 0 }, { 1, 1, 1 }, 1, data_types::u8, format::b_fs_zyx_fsv16, data_types::i8, format::oizyx, data_types::f32, format::bfzyx
#define CASE_DECONV_U8S8_3D_7 { 1, 16, 4, 5, 3 }, { 1, 32, 7, 9, 5 }, { 1, 1, 1, 1, 1 }, { 2, 2, 2 }, { 0, 0, 0 }, { 1, 1, 1 }, 1, data_types::u8, format::b_fs_zyx_fsv16, data_types::i8, format::oizyx, data_types::f32, format::bfzyx
#define CASE_DECONV_U8S8_3D_8 { 1, 32, 4, 5, 3 }, { 1, 32, 7, 9, 5 }, { 1, 1, 3, 3, 3 }, { 2, 2, 2 }, { 1, 1, 1 }, { 1, 1, 1 }, 32, data_types::u8, format::b_fs_zyx_fsv16, data_types::i8,  format::goizyx, data_types::f32, format::bfzyx

#define CASE_DECONV_ELTW_FP32_1 { 1, 16, 4, 5 }, { 1, 32, 6, 7 }, { 1, 32, 1, 1 }, { 1, 1, 3, 3 }, { 1, 1 }, { 0, 0 }, { 1, 1 }, 1, data_types::f32, format::b_fs_yx_fsv16, data_types::f32, format::oiyx, data_types::f32, format::bfyx
#define CASE_DECONV_ELTW_FP32_2 { 1, 16, 4, 5 }, { 1, 32, 6, 7 }, { 1, 1, 1, 1 }, { 1, 1, 3, 3 }, { 1, 1 }, { 0, 0 }, { 1, 1 }, 1, data_types::f32, format::b_fs_yx_fsv16, data_types::f32, format::os_is_yx_isv16_osv16, data_types::f32, format::bfyx
#define CASE_DECONV_ELTW_FP32_3 { 1, 16, 4, 5 }, { 1, 32, 4, 5 }, { 1, 1, 1, 1 }, { 1, 1, 1, 1 }, { 1, 1 }, { 0, 0 }, { 1, 1 }, 1, data_types::f32, format::b_fs_yx_fsv16, data_types::f32, format::is_os_yx_isv16_osv16, data_types::f32, format::bfyx
#define CASE_DECONV_ELTW_FP32_4 { 1, 15, 4, 5, 3 }, { 1, 30, 6, 7, 5 }, { 1, 1, 6, 7, 5 }, { 1, 1, 3, 3, 3 }, { 1, 1, 1 }, { 0, 0, 0 }, { 1, 1, 1 }, 1, data_types::f32, format::bfzyx, data_types::f32, format::oizyx, data_types::f32, format::bfzyx
#define CASE_DECONV_ELTW_FP32_5 { 1, 15, 4, 5, 4 }, { 1, 30, 6, 7, 6 }, { 1, 30, 6, 1, 6 }, { 1, 1, 3, 3, 3 }, { 1, 1, 1 }, { 0, 0, 0 }, { 1, 1, 1 }, 1, data_types::f32, format::bfzyx, data_types::f32, format::oizyx, data_types::f32, format::bfzyx
#define CASE_DECONV_ELTW_FP32_6 { 1, 32, 2, 2, 2 }, { 1, 16, 4, 4, 4 }, { 1, 16, 1, 4, 1 }, { 1, 1, 3, 3, 3 }, { 1, 1, 1 }, { 0, 0, 0 }, { 1, 1, 1 }, 1, data_types::f32, format::b_fs_zyx_fsv16, data_types::f32, format::os_is_zyx_isv16_osv16, data_types::f32, format::bfzyx
#define CASE_DECONV_ELTW_FP32_7 { 1, 16, 3, 5 }, { 1, 32, 5, 7 }, { 1, 32, 1, 7 }, { 1, 1, 3, 3 }, { 1, 1 }, { 0, 0 }, { 1, 1 }, 1, data_types::f32, format::b_fs_yx_fsv16, data_types::f32, format::os_is_yx_isv16_osv16, data_types::f32, format::bfyx
#define CASE_DECONV_ELTW_FP32_8 { 1, 32, 4, 5 }, { 1, 32, 7, 9 }, { 1, 32, 1, 1 }, { 1, 1, 3, 3 }, { 2, 2 }, { 1, 1 }, { 1, 1 }, 32, data_types::f32, format::b_fs_yx_fsv16, data_types::f32,  format::gs_oiyx_gsv16, data_types::f32, format::bfyx

#define CASE_DECONV_ELTW_i8_1 { 1, 16, 3, 5 }, { 1, 32, 5, 7 }, { 1, 32, 5, 1 }, { 1, 1, 3, 3 }, { 1, 1 }, { 0, 0 }, { 1, 1 }, 1, data_types::i8, format::b_fs_yx_fsv16, data_types::i8, format::os_is_yx_osv16_isv16, data_types::f32, format::bfyx
#define CASE_DECONV_ELTW_i8_2 { 1, 32, 4, 5, 3 }, { 1, 32, 6, 7, 5 }, { 1, 32, 1, 1, 1 }, { 1, 1, 3, 3, 3 }, { 2, 2, 2 }, { 1, 1, 1 }, { 1, 1, 1 }, 32, data_types::u8, format::b_fs_zyx_fsv16, data_types::i8,  format::goizyx, data_types::f32, format::bfzyx
#define CASE_DECONV_ELTW_i8_3 { 1, 5, 5, 5, 5 }, { 1, 5, 5, 5, 5 }, { 1, 1, 1, 1, 1 }, { 1, 1, 1, 1, 1 }, { 1, 1, 1 }, { 0, 0, 0 }, { 1, 1, 1 }, 1, data_types::i8, format::bfzyx, data_types::i8, format::oizyx, data_types::f32, format::bfzyx
#define CASE_DECONV_ELTW_i8_4 { 1, 16, 1, 4 }, { 1, 16, 1, 6 }, { 1, 16, 1, 1 }, { 1, 1, 3, 3 }, { 1, 1 }, { 0, 0 }, { 1, 1 }, 1, data_types::i8, format::b_fs_yx_fsv16, data_types::i8, format::os_is_yx_osv16_isv16, data_types::f32, format::bfyx
#define CASE_DECONV_ELTW_i8_5 { 1, 16, 2, 4 }, { 1, 16, 4, 6 }, { 1, 16, 4, 1 }, { 1, 1, 3, 3 }, { 1, 1 }, { 0, 0 }, { 1, 1 }, 1, data_types::i8, format::b_fs_yx_fsv16, data_types::i8, format::os_is_yx_osv16_isv16, data_types::f32, format::bfyx

class deconv_actv : public DeconvolutionFusingTest {};
TEST_P(deconv_actv, basic) {
    auto p = GetParam();
    create_topologies(
        input_layout("input", get_input_layout(p)),
        data("weights", get_mem(get_weights_layout(p))),
        deconvolution("deconv", input_info("input"), "weights", p.groups, p.stride, p.pad),
        activation("act", input_info("deconv"), activation_func::relu),
        reorder("out", input_info("act"), p.default_format, data_types::f32)
    );

    if (engine.get_device_info().supports_immad &&
        p.default_type == data_types::f16 &&
        p.weights_format == format::is_os_yx_isv16_osv16) {
        GTEST_SKIP(); // Issue: 94154
    }

    // Need much higher tolerance because of deconvolution -> convolution optimization
    tolerance = 1.f;
    execute(p);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, deconv_actv, ::testing::ValuesIn(std::vector<deconv_test_params>{
    deconv_test_params{ CASE_DECONV_FP32_1, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_FP32_2, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_FP32_3, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_FP32_4, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_FP32_5, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_FP32_6, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_FP32_7, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_FP32_8, 2, 2, 3 },

    deconv_test_params{ CASE_DECONV_FP16_1, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_FP16_2, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_FP16_3, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_FP16_4, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_FP16_5, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_FP16_6, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_FP16_7, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_FP16_8, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_FP16_9, 2, 2, 3 },

    deconv_test_params{ CASE_DECONV_U8S8_1, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_U8S8_2, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_U8S8_3, 2, 2, 3 },
    // Here and below this test case and CASE_DECONV_S8S8_4 are commented because they fail for z_pad=0 which is unexpected
    // deconv_test_params{ CASE_DECONV_U8S8_4, 2, 3 },
    deconv_test_params{ CASE_DECONV_U8S8_5, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_U8S8_6, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_U8S8_7, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_U8S8_8, 2, 2, 3 },

    deconv_test_params{ CASE_DECONV_S8S8_1, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_S8S8_2, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_S8S8_3, 2, 2, 3 },
    // deconv_test_params{ CASE_DECONV_S8S8_4, 2, 3 },
    deconv_test_params{ CASE_DECONV_S8S8_5, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_S8S8_6, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_S8S8_7, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_S8S8_8, 2, 2, 3 },

    deconv_test_params{ CASE_DECONV_FP32_3D_1, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_FP32_3D_2, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_FP32_3D_3, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_FP32_3D_4, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_FP32_3D_5, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_FP32_3D_6, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_FP32_3D_7, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_FP32_3D_8, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_FP32_3D_9, 2, 2, 3 },

    deconv_test_params{ CASE_DECONV_FP16_3D_1, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_FP16_3D_2, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_FP16_3D_3, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_FP16_3D_4, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_FP16_3D_5, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_FP16_3D_6, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_FP16_3D_7, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_FP16_3D_8, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_FP16_3D_9, 2, 2, 3 },

    deconv_test_params{ CASE_DECONV_U8S8_3D_1, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_U8S8_3D_2, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_U8S8_3D_3, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_U8S8_3D_4, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_U8S8_3D_5, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_U8S8_3D_6, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_U8S8_3D_7, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_U8S8_3D_8, 2, 2, 3 },

    deconv_test_params{ CASE_DECONV_S8S8_3D_1, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_S8S8_3D_2, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_S8S8_3D_3, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_S8S8_3D_4, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_S8S8_3D_5, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_S8S8_3D_6, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_S8S8_3D_7, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_S8S8_3D_8, 2, 2, 3 },
}));


class deconv_bias : public DeconvolutionFusingTest {};
TEST_P(deconv_bias, basic) {
    auto p = GetParam();
    create_topologies(
        input_layout("input", get_input_layout(p)),
        data("weights", get_mem(get_weights_layout(p))),
        data("bias", get_mem(get_bias_layout(p))),
        deconvolution("deconv", input_info("input"), { "weights" }, p.groups, p.stride, p.pad),
        eltwise("bias_add", { input_info("deconv"), input_info("bias") }, eltwise_mode::sum),
        reorder("out", input_info("bias_add"), p.default_format, data_types::f32)
    );

    if (engine.get_device_info().supports_immad &&
        p.default_type == data_types::f16 &&
        p.weights_format == format::is_os_yx_isv16_osv16) {
        GTEST_SKIP(); // Issue: 94154
    }

    // Need much higher tolerance because of deconvolution -> convolution optimization
    tolerance = 1.f;
    execute(p);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, deconv_bias, ::testing::ValuesIn(std::vector<deconv_test_params>{
    deconv_test_params{ CASE_DECONV_FP32_1, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_FP32_2, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_FP32_3, 2, 2, 3 },

    deconv_test_params{ CASE_DECONV_FP16_1, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_FP16_2, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_FP16_3, 2, 2, 3 },

    deconv_test_params{ CASE_DECONV_U8S8_1, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_U8S8_2, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_U8S8_3, 2, 2, 3 },

    deconv_test_params{ CASE_DECONV_S8S8_1, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_S8S8_2, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_S8S8_3, 2, 2, 3 },

    deconv_test_params{ CASE_DECONV_FP32_3D_1, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_FP32_3D_2, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_FP32_3D_3, 2, 2, 3 },

    deconv_test_params{ CASE_DECONV_FP16_3D_1, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_FP16_3D_2, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_FP16_3D_3, 2, 2, 3 },

    deconv_test_params{ CASE_DECONV_U8S8_3D_1, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_U8S8_3D_2, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_U8S8_3D_3, 2, 2, 3 },

    deconv_test_params{ CASE_DECONV_S8S8_3D_1, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_S8S8_3D_2, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_S8S8_3D_3, 2, 2, 3 },
}));

class deconv_bias_1d : public DeconvolutionFusingNewShapeInferTest {};
TEST_P(deconv_bias_1d, basic) {
    auto p = GetParam();
    create_topologies(
        input_layout("input", get_input_layout(p)),
        data("weights", get_mem(get_weights_layout(p))),
        data("bias", get_mem(get_bias_layout(p))),
        deconvolution("deconv", input_info("input"), { "weights" }, p.groups, p.stride, p.pad, p.dilation),
        eltwise("bias_add", { input_info("deconv"), input_info("bias") }, eltwise_mode::sum),
        reorder("out", input_info("bias_add"), p.default_format, data_types::f32)
    );

    if (engine.get_device_info().supports_immad &&
        p.default_type == data_types::f16 &&
        p.weights_format == format::is_os_yx_isv16_osv16) {
        GTEST_SKIP(); // Issue: 94154
    }

    // Need much higher tolerance because of deconvolution -> convolution optimization
    tolerance = 1.f;
    execute(p);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, deconv_bias_1d, ::testing::ValuesIn(std::vector<deconv_new_shape_infer_test_params>{
    deconv_new_shape_infer_test_params{ CASE_DECONV_1D_FP32_1, 2, 2, 3 },
}));

class deconv_scale : public DeconvolutionFusingTest {};
TEST_P(deconv_scale, basic) {
    auto p = GetParam();
    create_topologies(
        input_layout("input", get_input_layout(p)),
        data("weights", get_mem(get_weights_layout(p), -4, 4)),
        data("scale_data", get_mem(get_per_channel_layout(p), 1.0f/p.kernel.count())),
        deconvolution("deconv", input_info("input"), { "weights" }, p.groups, p.stride, p.pad),
        eltwise("scale", { input_info("deconv"), input_info("scale_data") }, eltwise_mode::prod),
        reorder("out", input_info("scale"), p.default_format, data_types::f32)
    );

    tolerance = default_tolerance(p.data_type);
    execute(p, get_mem(get_input_layout(p), 0, 16));
}

TEST_P(deconv_scale, fp16_scale_out) {
    auto p = GetParam();
    create_topologies(
        input_layout("input", get_input_layout(p)),
        data("weights", get_mem(get_weights_layout(p), -4, 4)),
        data("scale_data", get_mem(get_per_channel_layout(p), 1.0f/p.kernel.count())),
        deconvolution("deconv", input_info("input"), { "weights" }, p.groups, p.stride, p.pad),
        eltwise("scale", { input_info("deconv"), input_info("scale_data") }, eltwise_mode::prod, data_types::f16),
        reorder("out", input_info("scale"), p.default_format, data_types::f32)
    );

    tolerance = default_tolerance(p.data_type);
    execute(p, get_mem(get_input_layout(p), 0, 16));
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, deconv_scale, ::testing::ValuesIn(std::vector<deconv_test_params>{
    deconv_test_params{ CASE_DECONV_U8S8_1, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_U8S8_2, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_U8S8_3, 2, 2, 3 },
    // deconv_test_params{ CASE_DECONV_U8S8_4, 2, 3 },
    deconv_test_params{ CASE_DECONV_U8S8_5, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_U8S8_6, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_U8S8_7, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_U8S8_8, 2, 2, 3 },

    deconv_test_params{ CASE_DECONV_S8S8_1, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_S8S8_2, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_S8S8_3, 2, 2, 3 },
    // deconv_test_params{ CASE_DECONV_S8S8_4, 2, 3 },
    deconv_test_params{ CASE_DECONV_S8S8_5, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_S8S8_6, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_S8S8_7, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_S8S8_8, 2, 2, 3 },

    deconv_test_params{ CASE_DECONV_U8S8_3D_1, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_U8S8_3D_2, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_U8S8_3D_3, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_U8S8_3D_4, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_U8S8_3D_5, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_U8S8_3D_6, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_U8S8_3D_7, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_U8S8_3D_8, 2, 2, 3 },

    deconv_test_params{ CASE_DECONV_S8S8_3D_1, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_S8S8_3D_2, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_S8S8_3D_3, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_S8S8_3D_4, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_S8S8_3D_5, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_S8S8_3D_6, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_S8S8_3D_7, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_S8S8_3D_8, 2, 2, 3 },
}));

class deconv_actv_eltw_actv : public DeconvolutionFusingTest {
public:
    void run_test(bool is_caching_test = false) {
        auto p = GetParam();
        create_topologies(
            input_layout("input", get_input_layout(p)),
            data("weights", get_mem(get_weights_layout(p))),
            data("eltw_data", get_mem(get_output_layout(p))),
            deconvolution("deconv", input_info("input"), { "weights" }, p.groups, p.stride, p.pad),
            activation("act1", input_info("deconv"), activation_func::relu),
            eltwise("eltw", { input_info("act1"), input_info("eltw_data") }, eltwise_mode::sum),
            activation("act2", input_info("eltw"), activation_func::relu),
            reorder("out", input_info("act2"), p.default_format, data_types::f32)
        );

        if (engine.get_device_info().supports_immad &&
            p.default_type == data_types::f16 &&
            p.weights_format == format::is_os_yx_isv16_osv16) {
            GTEST_SKIP(); // Issue: 94154
        }

        // Need much higher tolerance because of deconvolution -> convolution optimization
        tolerance = 1.f;
        execute(p, is_caching_test);
    }
};

TEST_P(deconv_actv_eltw_actv, basic) {
    run_test();
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, deconv_actv_eltw_actv, ::testing::ValuesIn(std::vector<deconv_test_params>{
    // Some fusings disabled under deconvolution -> convolution optimization
    deconv_test_params{ CASE_DECONV_FP32_1, 3, 2, 5 },
    deconv_test_params{ CASE_DECONV_FP32_2, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_FP32_3, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_FP32_4, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_FP32_5, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_FP32_6, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_FP32_7, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_FP32_8, 2, 2, 5 },

    deconv_test_params{ CASE_DECONV_FP16_1, 3, 2, 5 },
    deconv_test_params{ CASE_DECONV_FP16_2, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_FP16_3, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_FP16_4, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_FP16_5, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_FP16_6, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_FP16_7, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_FP16_8, 2, 2, 5 },

    deconv_test_params{ CASE_DECONV_U8S8_1, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_U8S8_2, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_U8S8_3, 2, 2, 5 },
    // deconv_test_params{ CASE_DECONV_U8S8_4, 2, 5 },
    deconv_test_params{ CASE_DECONV_U8S8_5, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_U8S8_6, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_U8S8_7, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_U8S8_8, 2, 2, 5 },

    deconv_test_params{ CASE_DECONV_S8S8_1, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_S8S8_2, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_S8S8_3, 2, 2, 5 },
    // deconv_test_params{ CASE_DECONV_S8S8_4, 2, 5 },
    deconv_test_params{ CASE_DECONV_S8S8_5, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_S8S8_6, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_S8S8_7, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_S8S8_8, 2, 2, 5 },

    deconv_test_params{ CASE_DECONV_FP32_3D_1, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_FP32_3D_2, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_FP32_3D_3, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_FP32_3D_4, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_FP32_3D_5, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_FP32_3D_6, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_FP32_3D_7, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_FP32_3D_8, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_FP32_3D_9, 2, 2, 5 },

    deconv_test_params{ CASE_DECONV_FP16_3D_1, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_FP16_3D_2, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_FP16_3D_3, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_FP16_3D_4, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_FP16_3D_5, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_FP16_3D_6, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_FP16_3D_7, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_FP16_3D_8, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_FP16_3D_9, 2, 2, 5 },

    deconv_test_params{ CASE_DECONV_U8S8_3D_1, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_U8S8_3D_2, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_U8S8_3D_3, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_U8S8_3D_4, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_U8S8_3D_5, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_U8S8_3D_6, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_U8S8_3D_7, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_U8S8_3D_8, 2, 2, 5 },

    deconv_test_params{ CASE_DECONV_S8S8_3D_1, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_S8S8_3D_2, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_S8S8_3D_3, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_S8S8_3D_4, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_S8S8_3D_5, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_S8S8_3D_6, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_S8S8_3D_7, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_S8S8_3D_8, 2, 2, 5 },
}));

// Export/import of the compiled network does not depend on shape, stride or padding, so the cached variant
// keeps one case per data type / input format / weights format / groups combination.
class deconv_actv_eltw_actv_cached : public deconv_actv_eltw_actv {};
TEST_P(deconv_actv_eltw_actv_cached, basic) {
    run_test(true);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, deconv_actv_eltw_actv_cached, ::testing::ValuesIn(std::vector<deconv_test_params>{
    deconv_test_params{ CASE_DECONV_FP32_1, 3, 2, 5 },
    deconv_test_params{ CASE_DECONV_FP32_2, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_FP32_4, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_FP16_1, 3, 2, 5 },
    deconv_test_params{ CASE_DECONV_FP16_2, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_FP16_4, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_U8S8_1, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_U8S8_2, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_U8S8_8, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_S8S8_1, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_S8S8_2, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_S8S8_8, 2, 2, 5 },

    deconv_test_params{ CASE_DECONV_FP32_3D_1, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_FP32_3D_2, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_FP32_3D_4, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_FP32_3D_9, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_FP16_3D_1, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_FP16_3D_2, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_FP16_3D_4, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_FP16_3D_9, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_U8S8_3D_1, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_U8S8_3D_2, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_U8S8_3D_4, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_S8S8_3D_1, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_S8S8_3D_2, 2, 2, 5 },
    deconv_test_params{ CASE_DECONV_S8S8_3D_4, 2, 2, 5 },
}));

class deconv_scale_actv_quant_i8 : public DeconvolutionFusingTest {};
TEST_P(deconv_scale_actv_quant_i8, basic) {
    auto p = GetParam();
    create_topologies(
        input_layout("input", get_input_layout(p)),
        data("weights", get_mem(get_weights_layout(p))),
        data("scale_data", get_mem(get_per_channel_layout(p), 1.f/p.kernel.count())),
        data("in_lo", get_mem(get_per_channel_layout(p), min_random, 0)),
        data("in_hi", get_mem(get_per_channel_layout(p), 1, max_random)),
        data("out_lo", get_mem(get_single_element_layout(p), -127)),
        data("out_hi", get_mem(get_single_element_layout(p), 127)),
        deconvolution("deconv", input_info("input"), { "weights" }, p.groups, p.stride, p.pad),
        eltwise("scale", { input_info("deconv"), input_info("scale_data") }, eltwise_mode::prod),
        activation("actv", input_info("scale"), activation_func::softsign),
        quantize("quant", input_info("actv"), input_info("in_lo"), input_info("in_hi"),
                 input_info("out_lo"), input_info("out_hi"), 255, data_types::i8),
        reorder("out", input_info("quant"), p.default_format, data_types::f32)
    );
    // Activation won't be fused because onednn doesn't support softsign activation
    if (engine.get_device_info().supports_immad)
        p.expected_fused_primitives++;

    if (engine.get_device_info().supports_immad &&
        p.default_type == data_types::f16 &&
        p.weights_format == format::is_os_yx_isv16_osv16) {
        GTEST_SKIP(); // Issue: 94154
    }

    tolerance = 1.f;
    execute(p);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, deconv_scale_actv_quant_i8, ::testing::ValuesIn(std::vector<deconv_test_params>{
    deconv_test_params{ CASE_DECONV_FP32_1, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_FP32_2, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_FP32_3, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_FP32_4, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_FP32_5, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_FP32_6, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_FP32_7, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_FP32_8, 2, 3, 5 },

    deconv_test_params{ CASE_DECONV_FP16_1, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_FP16_2, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_FP16_3, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_FP16_4, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_FP16_5, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_FP16_6, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_FP16_7, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_FP16_8, 2, 3, 5 },

    deconv_test_params{ CASE_DECONV_U8S8_1, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_U8S8_2, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_U8S8_3, 2, 3, 5 },
    // deconv_test_params{ CASE_DECONV_U8S8_4, 2, 5 },
    deconv_test_params{ CASE_DECONV_U8S8_5, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_U8S8_6, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_U8S8_7, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_U8S8_8, 2, 3, 5 },

    deconv_test_params{ CASE_DECONV_S8S8_1, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_S8S8_2, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_S8S8_3, 2, 3, 5 },
    // deconv_test_params{ CASE_DECONV_S8S8_4, 2, 5 },
    deconv_test_params{ CASE_DECONV_S8S8_5, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_S8S8_6, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_S8S8_7, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_S8S8_8, 2, 3, 5 },

    deconv_test_params{ CASE_DECONV_FP32_3D_1, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_FP32_3D_2, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_FP32_3D_3, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_FP32_3D_4, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_FP32_3D_5, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_FP32_3D_6, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_FP32_3D_7, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_FP32_3D_8, 2, 3, 5 },
    // FIXME no quantize implementation for bs_fs_yx_bsv16_fsv16 format AND add_required_reorders pass completely ruins data types
    // add_required_reorders pass tries to reorder everything to output type if no format exists, this ruins fp32 -> int8 quantize
    //deconv_test_params{ CASE_DECONV_FP32_3D_9, 3, 3, 5 },

    deconv_test_params{ CASE_DECONV_FP16_3D_1, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_FP16_3D_2, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_FP16_3D_3, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_FP16_3D_4, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_FP16_3D_5, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_FP16_3D_6, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_FP16_3D_7, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_FP16_3D_8, 2, 3, 5 },
    //deconv_test_params{ CASE_DECONV_FP16_3D_9, 3, 3, 5 },

    deconv_test_params{ CASE_DECONV_U8S8_3D_1, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_U8S8_3D_2, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_U8S8_3D_3, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_U8S8_3D_4, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_U8S8_3D_5, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_U8S8_3D_6, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_U8S8_3D_7, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_U8S8_3D_8, 2, 3, 5 },

    deconv_test_params{ CASE_DECONV_S8S8_3D_1, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_S8S8_3D_2, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_S8S8_3D_3, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_S8S8_3D_4, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_S8S8_3D_5, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_S8S8_3D_6, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_S8S8_3D_7, 2, 3, 5 },
    deconv_test_params{ CASE_DECONV_S8S8_3D_8, 2, 3, 5 },
}));

class deconv_scale_actv_quant_u8_eltw_scale_actv_quant_i8 : public DeconvolutionFusingTest {};
TEST_P(deconv_scale_actv_quant_u8_eltw_scale_actv_quant_i8, basic) {
    auto p = GetParam();
    create_topologies(
        input_layout("input", get_input_layout(p)),
        data("weights", get_mem(get_weights_layout(p))),
        data("scale1_data", get_mem(get_per_channel_layout(p), 1.f / p.kernel.count())),
        data("in1_lo", get_mem(get_per_channel_layout(p), 0)),
        data("in1_hi", get_mem(get_per_channel_layout(p), 1, max_random)),
        data("out1_lo", get_mem(get_single_element_layout(p), 0)),
        data("out1_hi", get_mem(get_single_element_layout(p), 255)),
        data("eltw_data", get_mem(layout(p.default_type, p.input_format, p.out_shape))),
        data("scale2_data", get_mem(get_per_channel_layout(p), 1.f / p.kernel.count())),
        data("in2_lo", get_mem(get_per_channel_layout(p), min_random, 0)),
        data("in2_hi", get_mem(get_per_channel_layout(p), 1, max_random)),
        data("out2_lo", get_mem(get_single_element_layout(p), -127)),
        data("out2_hi", get_mem(get_single_element_layout(p), 127)),
        deconvolution("deconv", input_info("input"), { "weights" }, p.groups, p.stride, p.pad),
        eltwise("scale1", { input_info("deconv"), input_info("scale1_data") }, eltwise_mode::prod),
        activation("actv1", input_info("scale1"), activation_func::relu),
        quantize("quant1", input_info("actv1"), input_info("in1_lo"), input_info("in1_hi"),
                 input_info("out1_lo"), input_info("out1_hi"), 256, data_types::u8),
        eltwise("eltw", { input_info("quant1"), input_info("eltw_data") }, eltwise_mode::sum, p.default_type),
        eltwise("scale2", { input_info("eltw"), input_info("scale2_data") }, eltwise_mode::prod),
        activation("actv2", input_info("scale2"), activation_func::relu),
        quantize("quant2", input_info("actv2"), input_info("in2_lo"), input_info("in2_hi"),
                 input_info("out2_lo"), input_info("out2_hi"), 255, data_types::i8),
        reorder("out", input_info("quant2"), p.default_format, data_types::f32)
    );

    if (engine.get_device_info().supports_immad &&
        p.default_type == data_types::f16 &&
        (p.weights_format == format::is_os_yx_isv16_osv16 ||
         p.weights_format == format::is_os_zyx_isv16_osv16)) {
        GTEST_SKIP(); // Issue: 94154
    }

    tolerance = 3.0f;
    execute(p);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, deconv_scale_actv_quant_u8_eltw_scale_actv_quant_i8, ::testing::ValuesIn(std::vector<deconv_test_params>{
    deconv_test_params{ CASE_DECONV_FP32_1, 2, 4, 9 },
    deconv_test_params{ CASE_DECONV_FP32_2, 2, 4, 9 },
    // deconv_test_params{ CASE_DECONV_FP32_3, 2, 9 },
    deconv_test_params{ CASE_DECONV_FP32_4, 2, 4, 9 },
    deconv_test_params{ CASE_DECONV_FP32_5, 2, 4, 9 },
    deconv_test_params{ CASE_DECONV_FP32_6, 2, 4, 9 },
    deconv_test_params{ CASE_DECONV_FP32_7, 2, 4, 9 },
    deconv_test_params{ CASE_DECONV_FP32_8, 2, 4, 9 },

    deconv_test_params{ CASE_DECONV_FP16_1, 2, 4, 9 },
    deconv_test_params{ CASE_DECONV_FP16_2, 2, 4, 9 },
    deconv_test_params{ CASE_DECONV_FP16_3, 2, 4, 9 },
    deconv_test_params{ CASE_DECONV_FP16_4, 2, 4, 9 },
    deconv_test_params{ CASE_DECONV_FP16_5, 2, 4, 9 },
    deconv_test_params{ CASE_DECONV_FP16_6, 2, 4, 9 },
    deconv_test_params{ CASE_DECONV_FP16_7, 2, 4, 9 },
    deconv_test_params{ CASE_DECONV_FP16_8, 2, 4, 9 },

    deconv_test_params{ CASE_DECONV_U8S8_1, 2, 2, 9 },
    deconv_test_params{ CASE_DECONV_U8S8_2, 2, 2, 9 },
    deconv_test_params{ CASE_DECONV_U8S8_3, 2, 2, 9 },
    // deconv_test_params{ CASE_DECONV_U8S8_4, 2, 9 },
    deconv_test_params{ CASE_DECONV_U8S8_5, 2, 2, 9 },
    deconv_test_params{ CASE_DECONV_U8S8_6, 2, 2, 9 },
    deconv_test_params{ CASE_DECONV_U8S8_7, 2, 2, 9 },
    deconv_test_params{ CASE_DECONV_U8S8_8, 2, 2, 9 },

    deconv_test_params{ CASE_DECONV_S8S8_1, 2, 2, 9 },
    deconv_test_params{ CASE_DECONV_S8S8_2, 2, 2, 9 },
    deconv_test_params{ CASE_DECONV_S8S8_3, 2, 2, 9 },
    // deconv_test_params{ CASE_DECONV_S8S8_4, 2, 9 },
    deconv_test_params{ CASE_DECONV_S8S8_5, 2, 2, 9 },
    deconv_test_params{ CASE_DECONV_S8S8_6, 2, 2, 9 },
    deconv_test_params{ CASE_DECONV_S8S8_7, 2, 2, 9 },
    deconv_test_params{ CASE_DECONV_S8S8_8, 2, 2, 9 },

    deconv_test_params{ CASE_DECONV_FP32_3D_1, 2, 4, 9 },
    // deconv_test_params{ CASE_DECONV_FP32_3D_2, 2, 9 },
    // Commented out due to sporadic CI failures
    // deconv_test_params{ CASE_DECONV_FP32_3D_3, 2, 9 },
    deconv_test_params{ CASE_DECONV_FP32_3D_4, 2, 4, 9 },
    deconv_test_params{ CASE_DECONV_FP32_3D_5, 2, 4, 9 },
    deconv_test_params{ CASE_DECONV_FP32_3D_6, 2, 4, 9 },
    // deconv_test_params{ CASE_DECONV_FP32_3D_7, 2, 9 },
    deconv_test_params{ CASE_DECONV_FP32_3D_8, 2, 4, 9 },
    // deconv_test_params{ CASE_DECONV_FP32_3D_9, 6, 9 },

    deconv_test_params{ CASE_DECONV_FP16_3D_1, 2, 4, 9 },
    deconv_test_params{ CASE_DECONV_FP16_3D_2, 2, 4, 9 },
    deconv_test_params{ CASE_DECONV_FP16_3D_3, 2, 4, 9 },
    deconv_test_params{ CASE_DECONV_FP16_3D_4, 2, 4, 9 },
    deconv_test_params{ CASE_DECONV_FP16_3D_5, 2, 4, 9 },
    deconv_test_params{ CASE_DECONV_FP16_3D_6, 2, 4, 9 },
    deconv_test_params{ CASE_DECONV_FP16_3D_7, 2, 4, 9 },
    deconv_test_params{ CASE_DECONV_FP16_3D_8, 2, 4, 9 },
    // deconv_test_params{ CASE_DECONV_FP16_3D_9, 6, 9 },

    deconv_test_params{ CASE_DECONV_U8S8_3D_1, 2, 2, 9 },
    deconv_test_params{ CASE_DECONV_U8S8_3D_2, 2, 2, 9 },
    deconv_test_params{ CASE_DECONV_U8S8_3D_3, 2, 2, 9 },
    deconv_test_params{ CASE_DECONV_U8S8_3D_4, 2, 2, 9 },
    deconv_test_params{ CASE_DECONV_U8S8_3D_5, 2, 2, 9 },
    deconv_test_params{ CASE_DECONV_U8S8_3D_6, 2, 2, 9 },
    deconv_test_params{ CASE_DECONV_U8S8_3D_7, 2, 2, 9 },
    deconv_test_params{ CASE_DECONV_U8S8_3D_8, 2, 2, 9 },

    deconv_test_params{ CASE_DECONV_S8S8_3D_1, 2, 2, 9 },
    deconv_test_params{ CASE_DECONV_S8S8_3D_2, 2, 2, 9 },
    deconv_test_params{ CASE_DECONV_S8S8_3D_3, 2, 2, 9 },
    deconv_test_params{ CASE_DECONV_S8S8_3D_4, 2, 2, 9 },
    deconv_test_params{ CASE_DECONV_S8S8_3D_5, 2, 2, 9 },
    deconv_test_params{ CASE_DECONV_S8S8_3D_6, 2, 2, 9 },
    deconv_test_params{ CASE_DECONV_S8S8_3D_7, 2, 2, 9 },
    deconv_test_params{ CASE_DECONV_S8S8_3D_8, 2, 2, 9 },
}));

class deconv_scale_activation_quantize_i8_eltwise_quantize_u8 : public ConvEltwTest {};
TEST_P(deconv_scale_activation_quantize_i8_eltwise_quantize_u8, basic) {
    auto p = GetParam();
    create_topologies(
        input_layout("input", get_input_layout(p)),
        data("weights", get_mem(get_weights_layout(p))),
        deconvolution("deconv_prim", input_info("input"), { "weights" }, p.groups, p.stride, p.pad),
        data("scale_data", get_mem(get_per_channel_layout(p), 1.f / p.kernel.count())),
        eltwise("scale", { input_info("deconv_prim"), input_info("scale_data") }, eltwise_mode::prod),
        activation("activation", input_info("scale"), activation_func::relu),
        data("in_low", get_mem(get_per_channel_layout(p), min_random, 0)),
        data("in_high", get_mem(get_per_channel_layout(p), 1, max_random)),
        data("out_low", get_mem(get_single_element_layout(p), -127)),
        data("out_high", get_mem(get_single_element_layout(p), 127)),
        quantize("quant", input_info("activation"), input_info("in_low"), input_info("in_high"),
                 input_info("out_low"), input_info("out_high"), 255, data_types::i8),
        data("eltwise_data", get_mem(layout{ p.data_type, p.input_format, p.eltw_shape })),
        eltwise("eltw", { input_info("quant"), input_info("eltwise_data") }, eltwise_mode::sum, p.default_type),
        data("in_low2", get_mem(get_per_channel_layout(p), min_random, 0)),
        data("in_high2", get_mem(get_per_channel_layout(p), 1, max_random)),
        data("out_low2", get_mem(get_single_element_layout(p), 0)),
        data("out_high2", get_mem(get_single_element_layout(p), 255)),
        quantize("quant2", input_info("eltw"), input_info("in_low2"), input_info("in_high2"),
                 input_info("out_low2"), input_info("out_high2"), 256, data_types::u8),
        reorder("reorder_bfyx", input_info("quant2"), p.default_format, data_types::f32)
    );

    ov::intel_gpu::ImplementationDesc gemmv_impl = { cldnn::format::type::any, "", impl_types::ocl };
    cfg_fused.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ { "deconv_prim", gemmv_impl } }));

    tolerance = 1.f;
    execute(p);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, deconv_scale_activation_quantize_i8_eltwise_quantize_u8, ::testing::ValuesIn(std::vector<deconv_eltw_test_params>{
    deconv_eltw_test_params{ CASE_DECONV_ELTW_FP32_1, 2, 4, 7 },
    deconv_eltw_test_params{ CASE_DECONV_ELTW_FP32_2, 2, 4, 7 },
    deconv_eltw_test_params{ CASE_DECONV_ELTW_FP32_3, 2, 4, 7 },
    deconv_eltw_test_params{ CASE_DECONV_ELTW_FP32_4, 2, 4, 7 },
    deconv_eltw_test_params{ CASE_DECONV_ELTW_FP32_5, 2, 4, 7 },
    deconv_eltw_test_params{ CASE_DECONV_ELTW_FP32_6, 2, 4, 7 },
    deconv_eltw_test_params{ CASE_DECONV_ELTW_FP32_7, 2, 4, 7 },
    deconv_eltw_test_params{ CASE_DECONV_ELTW_FP32_8, 2, 4, 7 },

    deconv_eltw_test_params{ CASE_DECONV_ELTW_i8_1, 2, 2, 7 },
    deconv_eltw_test_params{ CASE_DECONV_ELTW_i8_2, 2, 2, 7 },
    deconv_eltw_test_params{ CASE_DECONV_ELTW_i8_3, 2, 2, 7 },
    deconv_eltw_test_params{ CASE_DECONV_ELTW_i8_4, 2, 2, 7 },
    deconv_eltw_test_params{ CASE_DECONV_ELTW_i8_5, 2, 2, 7 },

}));

class deconv_activation_eltwise_diff_sizes : public ConvEltwTest {};
TEST_P(deconv_activation_eltwise_diff_sizes, basic) {
    auto p = GetParam();
    create_topologies(
        input_layout("input", get_input_layout(p)),
        data("weights", get_mem(get_weights_layout(p))),
        data("eltwise_data", get_mem(layout{ p.data_type, p.input_format, p.eltw_shape })),
        deconvolution("deconv_prim", input_info("input"), { "weights" }, p.groups, p.stride, p.pad),
        activation("activation", input_info("deconv_prim"), activation_func::relu),
        eltwise("sum", { input_info("activation"), input_info("eltwise_data") }, eltwise_mode::sum, p.default_type),
        reorder("reorder_bfyx", input_info("sum"), p.default_format, data_types::f32)
    );

    tolerance = 1e-5f;
    execute(p);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, deconv_activation_eltwise_diff_sizes, ::testing::ValuesIn(std::vector<deconv_eltw_test_params>{
    deconv_eltw_test_params{ CASE_DECONV_ELTW_FP32_1, 2, 2, 4 },
    deconv_eltw_test_params{ CASE_DECONV_ELTW_FP32_2, 2, 2, 4 },
    deconv_eltw_test_params{ CASE_DECONV_ELTW_FP32_3, 2, 2, 4 },
    deconv_eltw_test_params{ CASE_DECONV_ELTW_FP32_4, 2, 2, 4 },
    deconv_eltw_test_params{ CASE_DECONV_ELTW_FP32_5, 2, 2, 4 },
    deconv_eltw_test_params{ CASE_DECONV_ELTW_FP32_6, 2, 2, 4 },
    deconv_eltw_test_params{ CASE_DECONV_ELTW_FP32_7, 2, 2, 4 },
    deconv_eltw_test_params{ CASE_DECONV_ELTW_FP32_8, 2, 2, 4 },

    deconv_eltw_test_params{ CASE_DECONV_ELTW_i8_1, 2, 2, 4 },
    deconv_eltw_test_params{ CASE_DECONV_ELTW_i8_2, 2, 2, 4 },
    deconv_eltw_test_params{ CASE_DECONV_ELTW_i8_3, 2, 2, 4 },
    deconv_eltw_test_params{ CASE_DECONV_ELTW_i8_4, 2, 2, 4 },
    deconv_eltw_test_params{ CASE_DECONV_ELTW_i8_5, 2, 2, 4 },
}));

/* ----------------------------------------------------------------------------------------------------- */
/* -------- Prevent quantize fusion into oneDNN deconv for float->int8 narrowing ----------------------- */
/* ----------------------------------------------------------------------------------------------------- */

// Checks: executed primitive count after fusion pass (static shape).
//  - On OCL path  : quantize fuses into deconv → expected_fused = 2 (deconv+reorder)
//  - On oneDNN path: quantize must NOT fuse   → expected_fused = 3 (deconv+quant+reorder)
//  - Without any fusion                       → expected_not_fused = 3
// Why: oneDNN deconv uses conv backward-data internally, which cannot produce int8
// output (f16→u8). Fusing quantize forces u8 output → oneDNN falls back to ocl:ref.
class deconv_quantize_u8_onednn_prevent_fuse : public DeconvolutionFusingTest {};
TEST_P(deconv_quantize_u8_onednn_prevent_fuse, basic) {
    auto p = GetParam();
    create_topologies(
        input_layout("input", get_input_layout(p)),
        data("weights", get_mem(get_weights_layout(p))),
        data("in_lo", get_mem(get_per_channel_layout(p), min_random, 0)),
        data("in_hi", get_mem(get_per_channel_layout(p), 1, max_random)),
        data("out_lo", get_mem(get_single_element_layout(p), 0)),
        data("out_hi", get_mem(get_single_element_layout(p), 255)),
        deconvolution("deconv", input_info("input"), { "weights" }, p.groups, p.stride, p.pad),
        quantize("quant", input_info("deconv"), input_info("in_lo"), input_info("in_hi"),
                 input_info("out_lo"), input_info("out_hi"), 256, data_types::u8),
        reorder("out", input_info("quant"), p.default_format, data_types::f32)
    );

    tolerance = 1.f;
    execute(p);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, deconv_quantize_u8_onednn_prevent_fuse, ::testing::ValuesIn(std::vector<deconv_test_params>{
    // On oneDNN, quantize should NOT fuse (float->int8 narrowing is blocked).
    // expected_fused=2 (OCL: fused), expected_fused_onednn=3 (oneDNN: NOT fused), expected_not_fused=3
    // 2D cases
    deconv_test_params{ CASE_DECONV_FP16_2, 2, 3, 3 },
    deconv_test_params{ CASE_DECONV_FP16_5, 2, 3, 3 },
    deconv_test_params{ CASE_DECONV_FP16_6, 2, 3, 3 },
    // 3D cases (b_fs_zyx_fsv16, stride=2)
    deconv_test_params{ CASE_DECONV_FP16_3D_2, 2, 3, 3 },
    deconv_test_params{ CASE_DECONV_FP16_3D_5, 2, 3, 3 },
    deconv_test_params{ CASE_DECONV_FP16_3D_6, 2, 3, 3 },
}));

// Checks: executed primitive count — positive counter-test (static shape).
//  - On both OCL and oneDNN: quantize fuses → expected_fused = 2 (deconv+reorder)
//  - Without fusion                         → expected_not_fused = 3
// Why: int8→u8 narrowing IS supported by oneDNN deconv, so fusion is correct.
// Ensures the FIX_B guard does not over-block valid int8-to-int8 fusion.
class deconv_i8_quantize_u8_still_fuses : public DeconvolutionFusingTest {};
TEST_P(deconv_i8_quantize_u8_still_fuses, basic) {
    auto p = GetParam();
    create_topologies(
        input_layout("input", get_input_layout(p)),
        data("weights", get_mem(get_weights_layout(p))),
        data("in_lo", get_mem(get_per_channel_layout(p), min_random, 0)),
        data("in_hi", get_mem(get_per_channel_layout(p), 1, max_random)),
        data("out_lo", get_mem(get_single_element_layout(p), 0)),
        data("out_hi", get_mem(get_single_element_layout(p), 255)),
        deconvolution("deconv", input_info("input"), { "weights" }, p.groups, p.stride, p.pad),
        quantize("quant", input_info("deconv"), input_info("in_lo"), input_info("in_hi"),
                 input_info("out_lo"), input_info("out_hi"), 256, data_types::u8),
        reorder("out", input_info("quant"), p.default_format, data_types::f32)
    );

    tolerance = 1.f;
    execute(p);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, deconv_i8_quantize_u8_still_fuses, ::testing::ValuesIn(std::vector<deconv_test_params>{
    // int8 input → u8 output via quantize should still fuse on both OCL and oneDNN.
    // expected_fused=2, expected_fused_onednn=2, expected_not_fused=3
    deconv_test_params{ CASE_DECONV_U8S8_2, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_U8S8_5, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_S8S8_2, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_S8S8_5, 2, 2, 3 },
    // 3D
    deconv_test_params{ CASE_DECONV_U8S8_3D_2, 2, 2, 3 },
    deconv_test_params{ CASE_DECONV_S8S8_3D_2, 2, 2, 3 },
}));
