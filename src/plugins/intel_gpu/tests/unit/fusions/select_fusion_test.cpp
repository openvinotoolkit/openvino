// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cmath>
#include <intel_gpu/primitives/activation.hpp>
#include <intel_gpu/primitives/convolution.hpp>
#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/eltwise.hpp>
#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/permute.hpp>
#include <intel_gpu/primitives/reorder.hpp>
#include <intel_gpu/primitives/resample.hpp>
#include <intel_gpu/primitives/select.hpp>

#include "fusion_test_common.hpp"
#include "select_inst.h"
#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;

namespace {
struct select_test_params {
    ov::Shape input_shape;
    ov::Shape mask_shape;
    data_types input_type;
    data_types output_type;
    format input_format;
    format output_format;
    size_t expected_fused_primitives;
    size_t expected_not_fused_primitives;
};

class SelectFusingTest : public ::BaseFusingTest<select_test_params> {
public:
    void execute(select_test_params& p, bool count_reorder = false) {
        cfg_not_fused.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        cfg_fused.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        cfg_fused.set_property(ov::intel_gpu::optimize_data(true));
 
        tests::random_generator rg;
        auto mask_mem   = get_mem(get_mask_layout(p), 0, 1);
        auto input1_mem = get_mem(get_input_layout(p));
        auto input2_mem = get_mem(get_input_layout(p));

        network network_not_fused(this->engine, this->topology_non_fused, cfg_not_fused);
        network network_fused(this->engine, this->topology_fused, cfg_fused);

        auto inputs = network_fused.get_input_ids();
        network_fused.set_input_data("mask", mask_mem);
        network_fused.set_input_data("input1", input1_mem);
        network_fused.set_input_data("input2", input2_mem);
        network_not_fused.set_input_data("mask", mask_mem);
        network_not_fused.set_input_data("input1", input1_mem);
        network_not_fused.set_input_data("input2", input2_mem);
        compare(network_not_fused, network_fused, p, count_reorder);
    }

    layout get_input_layout(select_test_params& p) {
        return layout{ p.input_shape, p.input_type, p.input_format };
    }
    layout get_mask_layout(select_test_params& p) {
        return layout{ p.mask_shape, data_types::i8, p.input_format };
    }
};
}  // namespace

#define CASE_SELECT_FP32_TO_I8_0  {2, 16, 4, 4}, {2, 16, 4, 4},  data_types::f32, data_types::i8,  format::bfyx, format::bfyx
#define CASE_SELECT_FP32_TO_U8_0  {2, 16, 4, 4}, {2, 16, 4, 4},  data_types::f32, data_types::u8,  format::bfyx, format::bfyx
#define CASE_SELECT_FP32_TO_F16_0 {2, 16, 17, 4}, {2, 16, 1, 4}, data_types::f32, data_types::f16, format::bfyx, format::bfyx
#define CASE_SELECT_FP32_TO_BF16_0 {2, 16, 17, 4}, {2, 16, 1, 4}, data_types::f32, data_types::bf16, format::bfyx, format::bfyx
#define CASE_SELECT_FP16_TO_I8_0  {2, 16, 4, 4}, {2, 16, 4, 4},  data_types::f16, data_types::i8,  format::bfyx, format::bfyx
#define CASE_SELECT_FP16_TO_U8_0  {2, 16, 4, 4}, {2, 16, 4, 4},  data_types::f16, data_types::u8,  format::bfyx, format::bfyx
#define CASE_SELECT_FP16_TO_I8_1  {2, 16, 4, 4}, {2, 16, 4, 4},  data_types::f16, data_types::i8,  format::bfyx, format::bfzyx
#define CASE_SELECT_FP16_TO_U8_1  {2, 16, 4, 4}, {2, 16, 4, 4},  data_types::f16, data_types::u8,  format::bfyx, format::bfzyx
#define CASE_SELECT_BF16_TO_I8_0  {2, 16, 4, 4}, {2, 16, 4, 4},  data_types::bf16, data_types::i8,  format::bfyx, format::bfyx
#define CASE_SELECT_BF16_TO_U8_0  {2, 16, 4, 4}, {2, 16, 4, 4},  data_types::bf16, data_types::u8,  format::bfyx, format::bfyx
#define CASE_SELECT_BF16_TO_I8_1  {2, 16, 4, 4}, {2, 16, 4, 4},  data_types::bf16, data_types::i8,  format::bfyx, format::bfzyx
#define CASE_SELECT_BF16_TO_U8_1  {2, 16, 4, 4}, {2, 16, 4, 4},  data_types::bf16, data_types::u8,  format::bfyx, format::bfzyx

class select_reorder_fusion : public SelectFusingTest {};
TEST_P(select_reorder_fusion, basic) {
    auto p = GetParam();
    create_topologies(
        cldnn::input_layout("mask", get_mask_layout(p)),
        cldnn::input_layout("input1", get_input_layout(p)),
        cldnn::input_layout("input2", get_input_layout(p)),
        cldnn::reorder("mask_convert", input_info("mask"), p.input_format, p.input_type),
        cldnn::select("select", input_info("input1"), input_info("input2"), input_info("mask_convert")),
        cldnn::reorder("out", input_info("select"), p.output_format, p.output_type, std::vector<float>(), cldnn::reorder_mean_mode::subtract, cldnn::padding(), true)
    );
    tolerance = 1e-5f;
    execute(p, true);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, select_reorder_fusion, ::testing::ValuesIn(std::vector<select_test_params>{
    select_test_params{ CASE_SELECT_FP32_TO_F16_0, 5, 6},
    select_test_params{ CASE_SELECT_FP32_TO_BF16_0, 5, 6},
    select_test_params{ CASE_SELECT_FP32_TO_I8_0, 5, 6},
    select_test_params{ CASE_SELECT_FP32_TO_U8_0, 5, 6},
    select_test_params{ CASE_SELECT_FP16_TO_I8_0, 5, 6},
    select_test_params{ CASE_SELECT_FP16_TO_U8_0, 5, 6},
    select_test_params{ CASE_SELECT_BF16_TO_I8_0, 5, 6},
    select_test_params{ CASE_SELECT_BF16_TO_U8_0, 5, 6},
    select_test_params{ CASE_SELECT_FP16_TO_I8_1, 6, 6}, // reorder should not be fused
    select_test_params{ CASE_SELECT_FP16_TO_U8_1, 6, 6},
    select_test_params{ CASE_SELECT_BF16_TO_I8_1, 6, 6}, // reorder should not be fused
    select_test_params{ CASE_SELECT_BF16_TO_U8_1, 6, 6},
}));

class select_reorder_fusion_dynamic : public SelectFusingTest {};
TEST_P(select_reorder_fusion_dynamic, basic) {
    auto p = GetParam();
    create_topologies(
        cldnn::input_layout("mask", layout{ ov::PartialShape::dynamic(p.mask_shape.size()), data_types::i8, p.input_format }),
        cldnn::input_layout("input1", layout {ov::PartialShape::dynamic(p.input_shape.size()), p.input_type, p.input_format }),
        cldnn::input_layout("input2", layout {ov::PartialShape::dynamic(p.input_shape.size()), p.input_type, p.input_format }),
        cldnn::reorder("mask_convert", input_info("mask"), p.input_format, p.input_type),
        cldnn::select("select", input_info("input1"), input_info("input2"), input_info("mask_convert")),
        cldnn::reorder("out", input_info("select"), p.output_format, p.output_type, std::vector<float>(), cldnn::reorder_mean_mode::subtract, cldnn::padding(), true)
    );
    tolerance = 1e-5f;
    execute(p, true);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, select_reorder_fusion_dynamic, ::testing::ValuesIn(std::vector<select_test_params>{
    select_test_params{ CASE_SELECT_FP32_TO_F16_0, 5, 6},
    select_test_params{ CASE_SELECT_FP32_TO_BF16_0, 5, 6},
    select_test_params{ CASE_SELECT_FP32_TO_I8_0, 5, 6},
    select_test_params{ CASE_SELECT_FP16_TO_I8_0, 5, 6},
    select_test_params{ CASE_SELECT_BF16_TO_I8_0, 5, 6},
    select_test_params{ CASE_SELECT_FP16_TO_I8_1, 6, 6}, // reorder should not be fused
    select_test_params{ CASE_SELECT_BF16_TO_I8_1, 6, 6}, // reorder should not be fused
}));

namespace {
struct select_eltwise_test_params {
    ov::Shape input_shape;
    ov::Shape mask_shape;
    data_types data_type;
    data_types mask_type;
    format input_format;
    size_t expected_fused_primitives;
    size_t expected_not_fused_primitives;
};

class SelectEltwiseFusingTest : public ::BaseFusingTest<select_eltwise_test_params> {
public:
    void execute(select_eltwise_test_params& p, bool count_reorder = false) {
        cfg_not_fused.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        cfg_fused.set_property(ov::intel_gpu::allow_new_shape_infer(true));

        auto mask_mem = get_mem(get_mask_layout(p), 0, 1);
        auto input1_mem = get_mem(get_input_layout(p));
        auto input2_mem = get_mem(get_input_layout(p));

        network network_not_fused(this->engine, this->topology_non_fused, cfg_not_fused);
        network network_fused(this->engine, this->topology_fused, cfg_fused);
        for (auto* net : {&network_not_fused, &network_fused}) {
            net->set_input_data("mask", mask_mem);
            net->set_input_data("input1", input1_mem);
            net->set_input_data("input2", input2_mem);
        }
        compare(network_not_fused, network_fused, p, count_reorder);
    }

    layout get_input_layout(select_eltwise_test_params& p, bool is_dynamic = false) {
        return layout{ is_dynamic ? ov::PartialShape::dynamic(p.input_shape.size()) : ov::PartialShape(p.input_shape), p.data_type, p.input_format };
    }
    layout get_mask_layout(select_eltwise_test_params& p, bool is_dynamic = false) {
        return layout{ is_dynamic ? ov::PartialShape::dynamic(p.mask_shape.size()) : ov::PartialShape(p.mask_shape), p.mask_type, p.input_format };
    }
    layout get_scalar_layout(select_eltwise_test_params& p) {
        return layout{ ov::PartialShape(ov::Shape(p.input_shape.size(), 1)), p.data_type, p.input_format };
    }
    layout get_per_channel_layout(select_eltwise_test_params& p) {
        ov::Shape shape(p.input_shape.size(), 1);
        shape[1] = p.input_shape[1];
        return layout{ ov::PartialShape(shape), p.data_type, p.input_format };
    }
    float get_tolerance(select_eltwise_test_params& p) {
        switch (p.data_type) {
            case data_types::f16:  return 4e-3f;
            case data_types::bf16: return 3e-2f;
            default:               return 1e-5f;
        }
    }
};
}  // namespace

// input shape, mask shape, data type, mask type, format
#define CASE_SELECT_ELTW_F16_0  {2, 16, 17, 4}, {2, 16, 17, 4}, data_types::f16, data_types::i8, format::bfyx
#define CASE_SELECT_ELTW_F16_1  {2, 16, 17, 4}, {2, 1, 17, 4},  data_types::f16, data_types::u8, format::bfyx
#define CASE_SELECT_ELTW_F16_2  {1, 4, 15, 15}, {1, 1, 15, 15}, data_types::f16, data_types::u8, format::bfyx
#define CASE_SELECT_ELTW_F32_0  {2, 16, 17, 4}, {2, 16, 1, 4},  data_types::f32, data_types::i8, format::bfyx
#define CASE_SELECT_ELTW_BF16_0 {2, 16, 17, 4}, {2, 16, 1, 4},  data_types::bf16, data_types::i8, format::bfyx
#define CASE_SELECT_ELTW_F16_5D {2, 16, 3, 5, 4}, {2, 1, 3, 5, 4}, data_types::f16, data_types::u8, format::bfzyx

// select -> multiply by a scalar constant, the pattern ActivationsScaling leaves before an attention P x V MatMul.
class select_eltwise_scale : public SelectEltwiseFusingTest {};
TEST_P(select_eltwise_scale, basic) {
    auto p = GetParam();
    create_topologies(
        input_layout("mask", get_mask_layout(p)),
        input_layout("input1", get_input_layout(p)),
        input_layout("input2", get_input_layout(p)),
        cldnn::select("select", input_info("mask"), input_info("input1"), input_info("input2")),
        data("scale_data", get_mem(get_scalar_layout(p), 0.25f)),
        eltwise("scale", { input_info("select"), input_info("scale_data") }, eltwise_mode::prod, p.data_type),
        reorder("out", input_info("scale"), p.input_format, data_types::f32)
    );
    tolerance = get_tolerance(p);
    execute(p);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, select_eltwise_scale, ::testing::ValuesIn(std::vector<select_eltwise_test_params>{
    select_eltwise_test_params{ CASE_SELECT_ELTW_F16_0, 4, 5 },
    select_eltwise_test_params{ CASE_SELECT_ELTW_F16_1, 4, 5 },
    select_eltwise_test_params{ CASE_SELECT_ELTW_F16_2, 4, 5 },
    select_eltwise_test_params{ CASE_SELECT_ELTW_F32_0, 4, 5 },
    select_eltwise_test_params{ CASE_SELECT_ELTW_BF16_0, 4, 5 },
    select_eltwise_test_params{ CASE_SELECT_ELTW_F16_5D, 4, 5 },
}));

// select -> multiply by per-channel data -> add full-shape data: checks the indexing of the fused inputs.
class select_eltwise_scale_sum : public SelectEltwiseFusingTest {};
TEST_P(select_eltwise_scale_sum, basic) {
    auto p = GetParam();
    create_topologies(
        input_layout("mask", get_mask_layout(p)),
        input_layout("input1", get_input_layout(p)),
        input_layout("input2", get_input_layout(p)),
        cldnn::select("select", input_info("mask"), input_info("input1"), input_info("input2")),
        data("scale_data", get_mem(get_per_channel_layout(p), -2, 2)),
        eltwise("scale", { input_info("select"), input_info("scale_data") }, eltwise_mode::prod, p.data_type),
        data("sum_data", get_mem(get_input_layout(p))),
        eltwise("sum", { input_info("scale"), input_info("sum_data") }, eltwise_mode::sum, p.data_type),
        reorder("out", input_info("sum"), p.input_format, data_types::f32)
    );
    tolerance = get_tolerance(p);
    execute(p);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, select_eltwise_scale_sum, ::testing::ValuesIn(std::vector<select_eltwise_test_params>{
    select_eltwise_test_params{ CASE_SELECT_ELTW_F16_0, 4, 6 },
    select_eltwise_test_params{ CASE_SELECT_ELTW_F16_1, 4, 6 },
    select_eltwise_test_params{ CASE_SELECT_ELTW_F32_0, 4, 6 },
    select_eltwise_test_params{ CASE_SELECT_ELTW_BF16_0, 4, 6 },
    select_eltwise_test_params{ CASE_SELECT_ELTW_F16_5D, 4, 6 },
}));

class select_eltwise_scale_dynamic : public SelectEltwiseFusingTest {};
TEST_P(select_eltwise_scale_dynamic, basic) {
    auto p = GetParam();
    create_topologies(
        input_layout("mask", get_mask_layout(p, true)),
        input_layout("input1", get_input_layout(p, true)),
        input_layout("input2", get_input_layout(p, true)),
        cldnn::select("select", input_info("mask"), input_info("input1"), input_info("input2")),
        data("scale_data", get_mem(get_scalar_layout(p), 0.25f)),
        eltwise("scale", { input_info("select"), input_info("scale_data") }, eltwise_mode::prod, p.data_type),
        reorder("out", input_info("scale"), p.input_format, data_types::f32)
    );
    tolerance = get_tolerance(p);
    execute(p);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, select_eltwise_scale_dynamic, ::testing::ValuesIn(std::vector<select_eltwise_test_params>{
    select_eltwise_test_params{ CASE_SELECT_ELTW_F16_0, 4, 5 },
    select_eltwise_test_params{ CASE_SELECT_ELTW_F16_1, 4, 5 },
    select_eltwise_test_params{ CASE_SELECT_ELTW_F16_2, 4, 5 },
    select_eltwise_test_params{ CASE_SELECT_ELTW_F32_0, 4, 5 },
    select_eltwise_test_params{ CASE_SELECT_ELTW_BF16_0, 4, 5 },
    select_eltwise_test_params{ CASE_SELECT_ELTW_F16_5D, 4, 5 },
}));

class select_eltwise_scale_sum_dynamic : public SelectEltwiseFusingTest {};
TEST_P(select_eltwise_scale_sum_dynamic, basic) {
    auto p = GetParam();
    create_topologies(
        input_layout("mask", get_mask_layout(p, true)),
        input_layout("input1", get_input_layout(p, true)),
        input_layout("input2", get_input_layout(p, true)),
        cldnn::select("select", input_info("mask"), input_info("input1"), input_info("input2")),
        data("scale_data", get_mem(get_per_channel_layout(p), -2, 2)),
        eltwise("scale", { input_info("select"), input_info("scale_data") }, eltwise_mode::prod, p.data_type),
        data("sum_data", get_mem(get_input_layout(p))),
        eltwise("sum", { input_info("scale"), input_info("sum_data") }, eltwise_mode::sum, p.data_type),
        reorder("out", input_info("sum"), p.input_format, data_types::f32)
    );
    tolerance = get_tolerance(p);
    execute(p);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, select_eltwise_scale_sum_dynamic, ::testing::ValuesIn(std::vector<select_eltwise_test_params>{
    select_eltwise_test_params{ CASE_SELECT_ELTW_F16_0, 4, 6 },
    select_eltwise_test_params{ CASE_SELECT_ELTW_F32_0, 4, 6 },
    select_eltwise_test_params{ CASE_SELECT_ELTW_F16_5D, 4, 6 },
}));

// A floating-point to integral Convert (truncating reorder) after the fused eltwise must stay a separate reorder:
// the scaled values leave the i8 range, where truncation wraps.
class select_eltwise_scale_truncate_reorder : public SelectEltwiseFusingTest {};
TEST_P(select_eltwise_scale_truncate_reorder, basic) {
    auto p = GetParam();
    create_topologies(
        input_layout("mask", get_mask_layout(p)),
        input_layout("input1", get_input_layout(p)),
        input_layout("input2", get_input_layout(p)),
        cldnn::select("select", input_info("mask"), input_info("input1"), input_info("input2")),
        data("scale_data", get_mem(get_scalar_layout(p), 200.0f)),
        eltwise("scale", { input_info("select"), input_info("scale_data") }, eltwise_mode::prod, p.data_type),
        reorder("out", input_info("scale"), p.input_format, data_types::i8, std::vector<float>(), cldnn::reorder_mean_mode::subtract, cldnn::padding(), true)
    );
    tolerance = 0.0f;
    execute(p, true);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, select_eltwise_scale_truncate_reorder, ::testing::ValuesIn(std::vector<select_eltwise_test_params>{
    select_eltwise_test_params{ CASE_SELECT_ELTW_F16_0, 5, 6 },
    select_eltwise_test_params{ CASE_SELECT_ELTW_F32_0, 5, 6 },
}));

namespace {
template <typename T>
void verify_integer_select_post_op_fused(data_types data_type,
                                         eltwise_mode mode,
                                         const std::vector<T>& lhs_values,
                                         const std::vector<T>& peer_values,
                                         float expected) {
    auto& engine = get_test_engine();
    const layout data_layout{ov::Shape{1, 1, 1, 2}, data_type, format::bfyx};
    const layout mask_layout{ov::Shape{1, 1, 1, 2}, data_types::i8, format::bfyx};
    auto mask = engine.allocate_memory(mask_layout);
    auto lhs = engine.allocate_memory(data_layout);
    auto other = engine.allocate_memory(data_layout);
    auto peer = engine.allocate_memory(data_layout);
    set_values(mask, std::vector<int8_t>{1, 0});
    set_values(lhs, lhs_values);
    set_values(other, std::vector<T>(2, static_cast<T>(0)));
    set_values(peer, peer_values);

    topology topology(input_layout("mask", mask_layout),
                      input_layout("lhs", data_layout),
                      input_layout("other", data_layout),
                      input_layout("peer", data_layout),
                      cldnn::select("select", input_info("mask"), input_info("lhs"), input_info("other")),
                      eltwise("arithmetic", {input_info("select"), input_info("peer")}, mode, data_type),
                      reorder("out", input_info("arithmetic"), format::bfyx, data_types::f32));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network net(engine, topology, config);
    net.set_input_data("mask", mask);
    net.set_input_data("lhs", lhs);
    net.set_input_data("other", other);
    net.set_input_data("peer", peer);

    const auto primitive_infos = net.get_primitives_info();
    const auto select_info = std::find_if(primitive_infos.begin(), primitive_infos.end(), [](const primitive_info& info) {
        return info.original_id == "select";
    });
    ASSERT_NE(select_info, primitive_infos.end());
    EXPECT_NE(std::find(select_info->c_fused_ids.begin(), select_info->c_fused_ids.end(), "arithmetic"), select_info->c_fused_ids.end());

    const auto outputs = net.execute();
    const auto values = get_output_values_to_float(net, outputs.at("out"));
    ASSERT_FALSE(values.empty());
    EXPECT_FLOAT_EQ(values[0], expected);
}

void verify_integer_select_division(bool python_division, float expected) {
    auto& engine = get_test_engine();
    const layout data_layout{ov::Shape{1, 1, 1, 1}, data_types::i32, format::bfyx};
    const layout mask_layout{ov::Shape{1, 1, 1, 1}, data_types::i8, format::bfyx};
    auto mask = engine.allocate_memory(mask_layout);
    auto lhs = engine.allocate_memory(data_layout);
    auto other = engine.allocate_memory(data_layout);
    auto peer = engine.allocate_memory(data_layout);
    set_values(mask, std::vector<int8_t>{1});
    set_values(lhs, std::vector<int32_t>{-5});
    set_values(other, std::vector<int32_t>{0});
    set_values(peer, std::vector<int32_t>{2});

    topology topology(input_layout("mask", mask_layout),
                      input_layout("lhs", data_layout),
                      input_layout("other", data_layout),
                      input_layout("peer", data_layout),
                      cldnn::select("select", input_info("mask"), input_info("lhs"), input_info("other")),
                      eltwise("arithmetic",
                              {input_info("select"), input_info("peer")},
                              eltwise_mode::div,
                              std::vector<float>{},
                              data_types::i32,
                              ov::op::AutoBroadcastSpec(),
                              python_division),
                      reorder("out", input_info("arithmetic"), format::bfyx, data_types::f32));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network net(engine, topology, config);
    net.set_input_data("mask", mask);
    net.set_input_data("lhs", lhs);
    net.set_input_data("other", other);
    net.set_input_data("peer", peer);

    const auto primitive_infos = net.get_primitives_info();
    const auto select_info = std::find_if(primitive_infos.begin(), primitive_infos.end(), [](const primitive_info& info) {
        return info.original_id == "select";
    });
    ASSERT_NE(select_info, primitive_infos.end());
    EXPECT_NE(std::find(select_info->c_fused_ids.begin(), select_info->c_fused_ids.end(), "arithmetic"), select_info->c_fused_ids.end());

    const auto outputs = net.execute();
    const auto values = get_output_values_to_float(net, outputs.at("out"));
    ASSERT_FALSE(values.empty());
    EXPECT_FLOAT_EQ(values[0], expected);
}
}  // namespace

TEST(select_eltwise_fusion_regression, i32_sub_keeps_integer_precision) {
    verify_integer_select_post_op_fused(data_types::i32, eltwise_mode::sub, std::vector<int32_t>{16777217, 0}, std::vector<int32_t>{16777216, 0}, 1.0f);
}

TEST(select_eltwise_fusion_regression, i8_sum_keeps_wrapping) {
    verify_integer_select_post_op_fused(data_types::i8, eltwise_mode::sum, std::vector<int8_t>{100, 0}, std::vector<int8_t>{100, 0}, -56.0f);
}

TEST(select_eltwise_fusion_regression, i64_output_sum_is_not_fused_into_select) {
    auto& engine = get_test_engine();
    const layout select_layout{ov::Shape{1, 1, 1, 1}, data_types::i32, format::bfyx};
    const layout mask_layout{ov::Shape{1, 1, 1, 1}, data_types::i8, format::bfyx};
    const layout peer_layout{ov::Shape{1, 1, 1, 1}, data_types::i64, format::bfyx};
    auto mask = engine.allocate_memory(mask_layout);
    auto lhs = engine.allocate_memory(select_layout);
    auto other = engine.allocate_memory(select_layout);
    auto peer = engine.allocate_memory(peer_layout);
    set_values(mask, std::vector<int8_t>{1});
    set_values(lhs, std::vector<int32_t>{3});
    set_values(other, std::vector<int32_t>{0});
    set_values(peer, std::vector<int64_t>{2});

    topology topology(input_layout("mask", mask_layout),
                      input_layout("lhs", select_layout),
                      input_layout("other", select_layout),
                      input_layout("peer", peer_layout),
                      cldnn::select("select", input_info("mask"), input_info("lhs"), input_info("other")),
                      eltwise("arithmetic", {input_info("select"), input_info("peer")}, eltwise_mode::sum, data_types::i64),
                      reorder("out", input_info("arithmetic"), format::bfyx, data_types::f32));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network net(engine, topology, config);
    net.set_input_data("mask", mask);
    net.set_input_data("lhs", lhs);
    net.set_input_data("other", other);
    net.set_input_data("peer", peer);

    const auto primitive_infos = net.get_primitives_info();
    const auto select_info = std::find_if(primitive_infos.begin(), primitive_infos.end(), [](const primitive_info& info) {
        return info.original_id == "select";
    });
    ASSERT_NE(select_info, primitive_infos.end());
    EXPECT_EQ(std::find(select_info->c_fused_ids.begin(), select_info->c_fused_ids.end(), "arithmetic"), select_info->c_fused_ids.end());

    const auto outputs = net.execute();
    const auto values = get_output_values_to_float(net, outputs.at("out"));
    ASSERT_FALSE(values.empty());
    EXPECT_FLOAT_EQ(values[0], 5.0f);
}

TEST(select_eltwise_fusion_regression, rank_changing_broadcast_is_not_fused_into_select) {
    auto& engine = get_test_engine();
    const layout select_layout{ov::Shape{1, 1, 2, 2}, data_types::f32, format::bfyx};
    const layout mask_layout{ov::Shape{1, 1, 2, 2}, data_types::i8, format::bfyx};
    const layout peer_layout{ov::Shape{1, 1, 1, 2, 2}, data_types::f32, format::bfzyx};
    auto mask = engine.allocate_memory(mask_layout);
    auto lhs = engine.allocate_memory(select_layout);
    auto other = engine.allocate_memory(select_layout);
    auto peer = engine.allocate_memory(peer_layout);
    set_values(mask, std::vector<int8_t>(4, 1));
    set_values(lhs, std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f});
    set_values(other, std::vector<float>(4, 0.0f));
    set_values(peer, std::vector<float>{10.0f, 20.0f, 30.0f, 40.0f});

    topology topology(input_layout("mask", mask_layout),
                      input_layout("lhs", select_layout),
                      input_layout("other", select_layout),
                      input_layout("peer", peer_layout),
                      cldnn::select("select", input_info("mask"), input_info("lhs"), input_info("other")),
                      eltwise("arithmetic", {input_info("select"), input_info("peer")}, eltwise_mode::sum, data_types::f32),
                      reorder("out", input_info("arithmetic"), format::bfzyx, data_types::f32));

    auto ref_config = get_test_default_config(engine);
    auto fused_config = get_test_default_config(engine);
    ref_config.set_property(ov::intel_gpu::optimize_data(false));
    fused_config.set_property(ov::intel_gpu::optimize_data(true));
    ref_config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    fused_config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network ref(engine, topology, ref_config);
    network fused(engine, topology, fused_config);
    for (auto* net : {&ref, &fused}) {
        net->set_input_data("mask", mask);
        net->set_input_data("lhs", lhs);
        net->set_input_data("other", other);
        net->set_input_data("peer", peer);
    }

    const auto primitive_infos = fused.get_primitives_info();
    const auto select_info = std::find_if(primitive_infos.begin(), primitive_infos.end(), [](const primitive_info& info) {
        return info.original_id == "select";
    });
    ASSERT_NE(select_info, primitive_infos.end());
    EXPECT_EQ(std::find(select_info->c_fused_ids.begin(), select_info->c_fused_ids.end(), "arithmetic"), select_info->c_fused_ids.end());
    EXPECT_EQ(ref.get_primitive("out")->get_output_layout().get_partial_shape(), ov::PartialShape({1, 1, 1, 2, 2}));
    EXPECT_EQ(fused.get_primitive("out")->get_output_layout().get_partial_shape(), ov::PartialShape({1, 1, 1, 2, 2}));

    const auto ref_outputs = ref.execute();
    const auto fused_outputs = fused.execute();
    const auto ref_values = get_output_values_to_float(ref, ref_outputs.at("out"));
    const auto fused_values = get_output_values_to_float(fused, fused_outputs.at("out"));
    EXPECT_EQ(fused_values, ref_values);
}

TEST(select_eltwise_fusion_regression, legacy_mixed_rank_peer_is_not_fused_into_select) {
    auto& engine = get_test_engine();
    const layout select_layout{ov::Shape{1, 2, 2, 1, 1}, data_types::f32, format::bfzyx};
    const layout mask_layout{ov::Shape{1, 2, 2, 1, 1}, data_types::i8, format::bfzyx};
    const layout peer_layout{ov::Shape{1, 2, 1, 1}, data_types::f32, format::bfyx};
    auto mask = engine.allocate_memory(mask_layout);
    auto lhs = engine.allocate_memory(select_layout);
    auto other = engine.allocate_memory(select_layout);
    auto ref_peer = engine.allocate_memory(peer_layout);
    auto fused_peer = engine.allocate_memory(peer_layout);
    set_values(mask, std::vector<int8_t>(4, 1));
    set_values(lhs, std::vector<float>(4, 1.0f));
    set_values(other, std::vector<float>(4, 0.0f));
    set_values(ref_peer, std::vector<float>{2.0f, 3.0f});
    set_values(fused_peer, std::vector<float>{2.0f, 3.0f});

    topology ref_topology(input_layout("mask", mask_layout),
                          input_layout("lhs", select_layout),
                          input_layout("other", select_layout),
                          data("peer", ref_peer),
                          cldnn::select("select", input_info("mask"), input_info("lhs"), input_info("other")),
                          eltwise("arithmetic", {input_info("select"), input_info("peer")}, eltwise_mode::prod, data_types::f32),
                          reorder("out", input_info("arithmetic"), format::bfzyx, data_types::f32));
    topology fused_topology(input_layout("mask", mask_layout),
                            input_layout("lhs", select_layout),
                            input_layout("other", select_layout),
                            data("peer", fused_peer),
                            cldnn::select("select", input_info("mask"), input_info("lhs"), input_info("other")),
                            eltwise("arithmetic", {input_info("select"), input_info("peer")}, eltwise_mode::prod, data_types::f32),
                            reorder("out", input_info("arithmetic"), format::bfzyx, data_types::f32));

    auto ref_config = get_test_default_config(engine);
    auto fused_config = get_test_default_config(engine);
    ref_config.set_property(ov::intel_gpu::optimize_data(false));
    fused_config.set_property(ov::intel_gpu::optimize_data(true));
    ref_config.set_property(ov::intel_gpu::allow_new_shape_infer(false));
    fused_config.set_property(ov::intel_gpu::allow_new_shape_infer(false));
    network ref(engine, ref_topology, ref_config);
    network fused(engine, fused_topology, fused_config);
    for (auto* net : {&ref, &fused}) {
        net->set_input_data("mask", mask);
        net->set_input_data("lhs", lhs);
        net->set_input_data("other", other);
    }

    const auto primitive_infos = fused.get_primitives_info();
    const auto select_info = std::find_if(primitive_infos.begin(), primitive_infos.end(), [](const primitive_info& info) {
        return info.type_id == "select";
    });
    ASSERT_NE(select_info, primitive_infos.end());
    EXPECT_EQ(std::find(select_info->c_fused_ids.begin(), select_info->c_fused_ids.end(), "arithmetic"), select_info->c_fused_ids.end());

    const auto ref_outputs = ref.execute();
    const auto fused_outputs = fused.execute();
    const auto ref_values = get_output_values_to_float(ref, ref_outputs.at("out"));
    const auto fused_values = get_output_values_to_float(fused, fused_outputs.at("out"));
    EXPECT_EQ(ref_values, std::vector<float>({2.0f, 2.0f, 3.0f, 3.0f}));
    EXPECT_EQ(fused_values, ref_values);
}

TEST(select_eltwise_fusion_regression, i32_python_division_keeps_floor_semantics) {
    verify_integer_select_division(true, -3.0f);
}

TEST(select_eltwise_fusion_regression, i32_truncating_division_keeps_truncation) {
    verify_integer_select_division(false, -2.0f);
}

TEST(select_eltwise_fusion_regression, integer_chain_keeps_accumulator_type) {
    auto& engine = get_test_engine();
    const layout data_layout{ov::Shape{1, 1, 1, 1}, data_types::i32, format::bfyx};
    const layout mask_layout{ov::Shape{1, 1, 1, 1}, data_types::i8, format::bfyx};
    auto mask = engine.allocate_memory(mask_layout);
    auto lhs = engine.allocate_memory(data_layout);
    auto other = engine.allocate_memory(data_layout);
    auto add_peer = engine.allocate_memory(data_layout);
    auto sub_peer = engine.allocate_memory(data_layout);
    set_values(mask, std::vector<int8_t>{1});
    set_values(lhs, std::vector<int32_t>{16777216});
    set_values(other, std::vector<int32_t>{0});
    set_values(add_peer, std::vector<int32_t>{0});
    set_values(sub_peer, std::vector<int32_t>{16777217});

    topology topology(input_layout("mask", mask_layout),
                      input_layout("lhs", data_layout),
                      input_layout("other", data_layout),
                      input_layout("add_peer", data_layout),
                      input_layout("sub_peer", data_layout),
                      cldnn::select("select", input_info("mask"), input_info("lhs"), input_info("other")),
                      eltwise("add", {input_info("select"), input_info("add_peer")}, eltwise_mode::sum, data_types::i32),
                      eltwise("subtract", {input_info("add"), input_info("sub_peer")}, eltwise_mode::sub, data_types::i32),
                      reorder("out", input_info("subtract"), format::bfyx, data_types::f32));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network net(engine, topology, config);
    net.set_input_data("mask", mask);
    net.set_input_data("lhs", lhs);
    net.set_input_data("other", other);
    net.set_input_data("add_peer", add_peer);
    net.set_input_data("sub_peer", sub_peer);

    const auto primitive_infos = net.get_primitives_info();
    const auto select_info = std::find_if(primitive_infos.begin(), primitive_infos.end(), [](const primitive_info& info) {
        return info.original_id == "select";
    });
    ASSERT_NE(select_info, primitive_infos.end());
    EXPECT_NE(std::find(select_info->c_fused_ids.begin(), select_info->c_fused_ids.end(), "add"), select_info->c_fused_ids.end());
    EXPECT_NE(std::find(select_info->c_fused_ids.begin(), select_info->c_fused_ids.end(), "subtract"), select_info->c_fused_ids.end());

    const auto outputs = net.execute();
    const auto values = get_output_values_to_float(net, outputs.begin()->second);
    ASSERT_FALSE(values.empty());
    EXPECT_FLOAT_EQ(values[0], -1.0f);
}

TEST(select_eltwise_fusion_regression, weighted_sum_is_not_fused) {
    auto& engine = get_test_engine();
    const layout data_layout{ov::Shape{1, 1, 1, 1}, data_types::f32, format::bfyx};
    const layout mask_layout{ov::Shape{1, 1, 1, 1}, data_types::i8, format::bfyx};
    auto mask = engine.allocate_memory(mask_layout);
    auto lhs = engine.allocate_memory(data_layout);
    auto other = engine.allocate_memory(data_layout);
    auto peer = engine.allocate_memory(data_layout);
    set_values(mask, std::vector<int8_t>{1});
    set_values(lhs, std::vector<float>{6.0f});
    set_values(other, std::vector<float>{0.0f});
    set_values(peer, std::vector<float>{5.0f});

    topology topology(input_layout("mask", mask_layout),
                      input_layout("lhs", data_layout),
                      input_layout("other", data_layout),
                      input_layout("peer", data_layout),
                      cldnn::select("select", input_info("mask"), input_info("lhs"), input_info("other")),
                      eltwise("arithmetic", {input_info("select"), input_info("peer")}, eltwise_mode::sum, std::vector<float>{2.0f, 1.0f}, data_types::f32),
                      reorder("out", input_info("arithmetic"), format::bfyx, data_types::f16));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network net(engine, topology, config);
    net.set_input_data("mask", mask);
    net.set_input_data("lhs", lhs);
    net.set_input_data("other", other);
    net.set_input_data("peer", peer);

    const auto primitive_infos = net.get_primitives_info();
    const auto select_info = std::find_if(primitive_infos.begin(), primitive_infos.end(), [](const primitive_info& info) {
        return info.original_id == "select";
    });
    ASSERT_NE(select_info, primitive_infos.end());
    EXPECT_EQ(std::find(select_info->c_fused_ids.begin(), select_info->c_fused_ids.end(), "arithmetic"), select_info->c_fused_ids.end());

    const auto outputs = net.execute();
    const auto values = get_output_values_to_float(net, outputs.begin()->second);
    ASSERT_FALSE(values.empty());
    EXPECT_FLOAT_EQ(values[0], 17.0f);
}

TEST(select_eltwise_fusion_regression, weighted_sum_is_not_redirected_to_other_host) {
    auto& engine = get_test_engine();
    const layout select_layout{ov::Shape{1, 1, 2, 1}, data_types::f32, format::bfyx};
    const layout mask_layout{ov::Shape{1, 1, 2, 1}, data_types::i8, format::bfyx};
    const layout permute_input_layout{ov::Shape{1, 1, 1, 2}, data_types::f32, format::bfyx};
    auto mask = engine.allocate_memory(mask_layout);
    auto lhs = engine.allocate_memory(select_layout);
    auto other = engine.allocate_memory(select_layout);
    auto permute_input = engine.allocate_memory(permute_input_layout);
    set_values(mask, std::vector<int8_t>{1, 1});
    set_values(lhs, std::vector<float>{6.0f, 0.0f});
    set_values(other, std::vector<float>{0.0f, 0.0f});
    set_values(permute_input, std::vector<float>{5.0f, 0.0f});

    topology topology(
        input_layout("mask", mask_layout),
        input_layout("lhs", select_layout),
        input_layout("other", select_layout),
        input_layout("permute_input", permute_input_layout),
        permute("permute_host", input_info("permute_input"), {0, 1, 3, 2}),
        cldnn::select("select", input_info("mask"), input_info("lhs"), input_info("other")),
        eltwise("arithmetic", {input_info("select"), input_info("permute_host")}, eltwise_mode::sum, std::vector<float>{2.0f, 1.0f}, data_types::f32),
        activation("select_side", input_info("select"), activation_func::relu),
        reorder("out", input_info("arithmetic"), format::bfyx, data_types::f16));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network net(engine, topology, config);
    net.set_input_data("mask", mask);
    net.set_input_data("lhs", lhs);
    net.set_input_data("other", other);
    net.set_input_data("permute_input", permute_input);

    const auto primitive_infos = net.get_primitives_info();
    for (const auto& host_id : std::vector<primitive_id>{"select", "permute_host"}) {
        const auto host_info = std::find_if(primitive_infos.begin(), primitive_infos.end(), [&](const primitive_info& info) {
            return info.original_id == host_id;
        });
        ASSERT_NE(host_info, primitive_infos.end());
        EXPECT_EQ(std::find(host_info->c_fused_ids.begin(), host_info->c_fused_ids.end(), "arithmetic"), host_info->c_fused_ids.end());
    }

    const auto outputs = net.execute();
    const auto values = get_output_values_to_float(net, outputs.at("out"));
    ASSERT_FALSE(values.empty());
    EXPECT_FLOAT_EQ(values[0], 17.0f);
}

TEST(select_eltwise_fusion_regression, widened_output_keeps_input_accumulator) {
    auto& engine = get_test_engine();
    const layout data_layout{ov::Shape{1, 1, 1, 1}, data_types::f16, format::bfyx};
    const layout mask_layout{ov::Shape{1, 1, 1, 1}, data_types::i8, format::bfyx};
    auto mask = engine.allocate_memory(mask_layout);
    auto lhs = engine.allocate_memory(data_layout);
    auto other = engine.allocate_memory(data_layout);
    auto peer = engine.allocate_memory(data_layout);
    set_values(mask, std::vector<int8_t>{1});
    set_values(lhs, std::vector<ov::float16>{ov::float16(2048.0f)});
    set_values(other, std::vector<ov::float16>{ov::float16(0.0f)});
    set_values(peer, std::vector<ov::float16>{ov::float16(1.0f)});

    topology topology(input_layout("mask", mask_layout),
                      input_layout("lhs", data_layout),
                      input_layout("other", data_layout),
                      input_layout("peer", data_layout),
                      cldnn::select("select", input_info("mask"), input_info("lhs"), input_info("other")),
                      eltwise("arithmetic", {input_info("select"), input_info("peer")}, eltwise_mode::sum, data_types::f32),
                      activation("out", input_info("arithmetic"), activation_func::relu));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network net(engine, topology, config);
    net.set_input_data("mask", mask);
    net.set_input_data("lhs", lhs);
    net.set_input_data("other", other);
    net.set_input_data("peer", peer);

    const auto primitive_infos = net.get_primitives_info();
    const auto select_info = std::find_if(primitive_infos.begin(), primitive_infos.end(), [](const primitive_info& info) {
        return info.original_id == "select";
    });
    ASSERT_NE(select_info, primitive_infos.end());
    EXPECT_NE(std::find(select_info->c_fused_ids.begin(), select_info->c_fused_ids.end(), "arithmetic"), select_info->c_fused_ids.end());

    const auto outputs = net.execute();
    const auto values = get_output_values_to_float(net, outputs.begin()->second);
    ASSERT_FALSE(values.empty());
    EXPECT_FLOAT_EQ(values[0], 2048.0f);
}

TEST(select_eltwise_fusion_regression, eltwise_host_rounds_output_before_fused_post_op) {
    auto& engine = get_test_engine();
    const layout data_layout{ov::Shape{1, 1, 1, 1}, data_types::f32, format::bfyx};
    const layout peer_layout{ov::Shape{1, 1, 1, 1}, data_types::f16, format::bfyx};
    auto lhs = engine.allocate_memory(data_layout);
    auto rhs = engine.allocate_memory(data_layout);
    auto peer = engine.allocate_memory(peer_layout);
    set_values(lhs, std::vector<float>{2048.0f});
    set_values(rhs, std::vector<float>{1.0f});
    set_values(peer, std::vector<ov::float16>{ov::float16(2048.0f)});

    topology topology(input_layout("lhs", data_layout),
                      input_layout("rhs", data_layout),
                      input_layout("peer", peer_layout),
                      eltwise("eltwise_host", {input_info("lhs"), input_info("rhs")}, eltwise_mode::sum, data_types::f16),
                      eltwise("subtract", {input_info("eltwise_host"), input_info("peer")}, eltwise_mode::sub, data_types::f16),
                      reorder("out", input_info("subtract"), format::bfyx, data_types::f32));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network net(engine, topology, config);
    net.set_input_data("lhs", lhs);
    net.set_input_data("rhs", rhs);
    net.set_input_data("peer", peer);

    const auto primitive_infos = net.get_primitives_info();
    const auto host_info = std::find_if(primitive_infos.begin(), primitive_infos.end(), [](const primitive_info& info) {
        return info.original_id == "eltwise_host";
    });
    ASSERT_NE(host_info, primitive_infos.end());
    EXPECT_NE(std::find(host_info->c_fused_ids.begin(), host_info->c_fused_ids.end(), "subtract"), host_info->c_fused_ids.end());

    const auto outputs = net.execute();
    const auto values = get_output_values_to_float(net, outputs.begin()->second);
    ASSERT_FALSE(values.empty());
    EXPECT_FLOAT_EQ(values[0], 0.0f);
}

TEST(select_eltwise_fusion_regression, eltwise_host_preserves_native_i16_edge_type) {
    auto& engine = get_test_engine();
    const layout data_layout{ov::Shape{1, 1, 1, 1}, data_types::i16, format::bfyx};
    auto lhs = engine.allocate_memory(data_layout);
    auto rhs = engine.allocate_memory(data_layout);
    auto peer = engine.allocate_memory(data_layout);
    set_values(lhs, std::vector<int16_t>{-5});
    set_values(rhs, std::vector<int16_t>{0});
    set_values(peer, std::vector<int16_t>{2});

    topology topology(input_layout("lhs", data_layout),
                      input_layout("rhs", data_layout),
                      input_layout("peer", data_layout),
                      eltwise("eltwise_host", {input_info("lhs"), input_info("rhs")}, eltwise_mode::sum, data_types::i16),
                      eltwise("divide",
                              {input_info("eltwise_host"), input_info("peer")},
                              eltwise_mode::div,
                              std::vector<float>{},
                              data_types::i16,
                              ov::op::AutoBroadcastSpec(),
                              true),
                      reorder("out", input_info("divide"), format::bfyx, data_types::f32));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network net(engine, topology, config);
    net.set_input_data("lhs", lhs);
    net.set_input_data("rhs", rhs);
    net.set_input_data("peer", peer);

    const auto primitive_infos = net.get_primitives_info();
    const auto host_info = std::find_if(primitive_infos.begin(), primitive_infos.end(), [](const primitive_info& info) {
        return info.original_id == "eltwise_host";
    });
    ASSERT_NE(host_info, primitive_infos.end());
    EXPECT_NE(std::find(host_info->c_fused_ids.begin(), host_info->c_fused_ids.end(), "divide"), host_info->c_fused_ids.end());

    const auto outputs = net.execute();
    const auto values = get_output_values_to_float(net, outputs.begin()->second);
    ASSERT_FALSE(values.empty());
    EXPECT_FLOAT_EQ(values[0], -3.0f);
}

TEST(select_eltwise_fusion_regression, permute_host_vector_i64_python_division_compiles) {
    auto& engine = get_test_engine();
    const layout data_layout{ov::Shape{1, 4, 4, 4}, data_types::i64, format::bfyx};
    auto lhs = engine.allocate_memory(data_layout);
    auto peer = engine.allocate_memory(data_layout);
    set_values(lhs, std::vector<int64_t>(64, -5));
    set_values(peer, std::vector<int64_t>(64, 2));

    topology topology(input_layout("lhs", data_layout),
                      input_layout("peer", data_layout),
                      permute("permute_host", input_info("lhs"), {0, 2, 1, 3}),
                      eltwise("divide",
                              {input_info("permute_host"), input_info("peer")},
                              eltwise_mode::div,
                              std::vector<float>{},
                              data_types::f32,
                              ov::op::AutoBroadcastSpec(),
                              true),
                      reorder("out", input_info("divide"), format::bfyx, data_types::f32));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network net(engine, topology, config);
    net.set_input_data("lhs", lhs);
    net.set_input_data("peer", peer);

    const auto primitive_infos = net.get_primitives_info();
    const auto host_info = std::find_if(primitive_infos.begin(), primitive_infos.end(), [](const primitive_info& info) {
        return std::find(info.c_fused_ids.begin(), info.c_fused_ids.end(), "divide") != info.c_fused_ids.end();
    });
    ASSERT_NE(host_info, primitive_infos.end());
    EXPECT_EQ(host_info->type_id, "permute");
    EXPECT_NE(host_info->kernel_id.find("permute_f_y_axes"), std::string::npos);

    const auto outputs = net.execute();
    const auto values = get_output_values_to_float(net, outputs.begin()->second);
    ASSERT_EQ(values.size(), size_t(64));
    for (const auto value : values) {
        EXPECT_FLOAT_EQ(value, -3.0f);
    }
}

TEST(select_eltwise_fusion_regression, permute_host_vector_f16_to_bf16_output) {
    auto& engine = get_test_engine();
    const layout data_layout{ov::Shape{1, 4, 4, 4}, data_types::f16, format::bfyx};
    auto lhs = engine.allocate_memory(data_layout);
    auto peer = engine.allocate_memory(data_layout);
    set_values(lhs, std::vector<ov::float16>(64, ov::float16(0.00021266937255859375f)));
    set_values(peer, std::vector<ov::float16>(64, ov::float16(0.00013554096221923828f)));

    topology topology(input_layout("lhs", data_layout),
                      input_layout("peer", data_layout),
                      permute("permute_host", input_info("lhs"), {0, 2, 1, 3}),
                      eltwise("add", {input_info("permute_host"), input_info("peer")}, eltwise_mode::sum, data_types::bf16),
                      reorder("out", input_info("add"), format::bfyx, data_types::f32));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network net(engine, topology, config);
    net.set_input_data("lhs", lhs);
    net.set_input_data("peer", peer);

    const auto primitive_infos = net.get_primitives_info();
    const auto host_info = std::find_if(primitive_infos.begin(), primitive_infos.end(), [](const primitive_info& info) {
        return std::find(info.c_fused_ids.begin(), info.c_fused_ids.end(), "add") != info.c_fused_ids.end();
    });
    ASSERT_NE(host_info, primitive_infos.end());
    EXPECT_EQ(host_info->type_id, "permute");
    EXPECT_NE(host_info->kernel_id.find("permute_f_y_axes"), std::string::npos);

    const auto outputs = net.execute();
    const auto values = get_output_values_to_float(net, outputs.begin()->second);
    ASSERT_EQ(values.size(), size_t(64));
    for (const auto value : values) {
        EXPECT_FLOAT_EQ(value, 0.000347137451171875f);
    }
}

TEST(select_eltwise_fusion_regression, permute_host_bf16_to_f32_output_decodes_before_conversion) {
    auto& engine = get_test_engine();
    const layout data_layout{ov::Shape{1, 1, 1, 1}, data_types::bf16, format::bfyx};
    const layout peer_layout{ov::Shape{1, 1, 1, 1}, data_types::f32, format::bfyx};
    auto input = engine.allocate_memory(data_layout);
    auto peer = engine.allocate_memory(peer_layout);
    set_values(input, std::vector<ov::bfloat16>{ov::bfloat16(1.0f)});
    set_values(peer, std::vector<float>{1.0f});

    auto permute_host = permute("permute_host", input_info("input"), {0, 1, 2, 3});
    permute_host.output_data_types = {data_types::f32};
    topology topology(input_layout("input", data_layout),
                      input_layout("peer", peer_layout),
                      permute_host,
                      eltwise("add", {input_info("permute_host"), input_info("peer")}, eltwise_mode::sum, data_types::f32),
                      reorder("out", input_info("add"), format::bfyx, data_types::f32));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(
        ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"permute_host", ov::intel_gpu::ImplementationDesc{format::bfyx, "permute_ref"}}}));
    network net(engine, topology, config);
    net.set_input_data("input", input);
    net.set_input_data("peer", peer);

    const auto primitive_infos = net.get_primitives_info();
    const auto host_info = std::find_if(primitive_infos.begin(), primitive_infos.end(), [](const primitive_info& info) {
        return std::find(info.c_fused_ids.begin(), info.c_fused_ids.end(), "add") != info.c_fused_ids.end();
    });
    ASSERT_NE(host_info, primitive_infos.end());
    EXPECT_EQ(host_info->type_id, "permute");
    EXPECT_NE(host_info->kernel_id.find("permute_ref"), std::string::npos);

    const auto outputs = net.execute();
    const auto values = get_output_values_to_float(net, outputs.at("out"));
    ASSERT_FALSE(values.empty());
    EXPECT_FLOAT_EQ(values[0], 2.0f);
}

TEST(select_eltwise_fusion_regression, integer_interpolating_resample_post_op_is_not_fused) {
    auto& engine = get_test_engine();
    const layout data_layout{ov::Shape{1, 1, 1, 2}, data_types::i8, format::bfyx};
    const layout peer_layout{ov::Shape{1, 1, 1, 8}, data_types::i8, format::bfyx};
    auto input = engine.allocate_memory(data_layout);
    auto peer = engine.allocate_memory(peer_layout);
    set_values(input, std::vector<int8_t>{0, 3});
    set_values(peer, std::vector<int8_t>(8, 1));

    topology topology(input_layout("input", data_layout),
                      input_layout("peer", peer_layout),
                      resample("resample", input_info("input"), tensor{1, 1, 8, 1}, 1, resample::InterpolateOp::InterpolateMode::LINEAR_ONNX),
                      eltwise("subtract", {input_info("resample"), input_info("peer")}, eltwise_mode::sub, data_types::i8),
                      reorder("out", input_info("subtract"), format::bfyx, data_types::f32));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(false));
    network net(engine, topology, config);
    net.set_input_data("input", input);
    net.set_input_data("peer", peer);

    const auto primitive_infos = net.get_primitives_info();
    const auto resample_info = std::find_if(primitive_infos.begin(), primitive_infos.end(), [](const primitive_info& info) {
        return info.original_id == "resample";
    });
    ASSERT_NE(resample_info, primitive_infos.end());
    EXPECT_EQ(std::find(resample_info->c_fused_ids.begin(), resample_info->c_fused_ids.end(), "subtract"), resample_info->c_fused_ids.end());

    const auto outputs = net.execute();
    const auto values = get_output_values_to_float(net, outputs.at("out"));
    ASSERT_GT(values.size(), size_t(1));
    EXPECT_FLOAT_EQ(values[1], 0.0f);
}

TEST(select_eltwise_fusion_regression, branched_convolution_preserves_host_output_type) {
    auto& engine = get_test_engine();
    if (engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "The branched multi-user convolution path is specific to non-IMAD devices";
    }

    const layout conv_input_layout{ov::Shape{1, 17, 1, 1}, data_types::i8, format::bfyx};
    const layout weights_layout{ov::Shape{1, 17, 1, 1}, data_types::i8, format::bfyx};
    const layout output_layout{ov::Shape{1, 1, 1, 1}, data_types::f16, format::bfyx};
    auto input = engine.allocate_memory(conv_input_layout);
    auto weights = engine.allocate_memory(weights_layout);
    auto addend = engine.allocate_memory(output_layout);
    set_values(input, std::vector<int8_t>{127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 17});
    set_values(weights, std::vector<int8_t>(17, 1));
    set_values(addend, std::vector<ov::float16>{ov::float16(2.0f)});

    topology topology(input_layout("input", conv_input_layout),
                      data("weights", weights),
                      input_layout("addend", output_layout),
                      convolution("conv",
                                  input_info("input"),
                                  "weights",
                                  "",
                                  "",
                                  "",
                                  "",
                                  1,
                                  ov::Strides{1, 1},
                                  ov::Strides{1, 1},
                                  ov::CoordinateDiff{0, 0},
                                  ov::CoordinateDiff{0, 0},
                                  false,
                                  data_types::f16),
                      eltwise("add", {input_info("conv"), input_info("addend")}, eltwise_mode::sum, data_types::f16),
                      eltwise("subtract", {input_info("conv"), input_info("add")}, eltwise_mode::sub, data_types::f32),
                      reorder("out", input_info("subtract"), format::bfyx, data_types::f32));

    auto unfused_config = get_test_default_config(engine);
    auto fused_config = get_test_default_config(engine);
    unfused_config.set_property(ov::intel_gpu::optimize_data(false));
    fused_config.set_property(ov::intel_gpu::optimize_data(true));
    unfused_config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    fused_config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network unfused(engine, topology, unfused_config);
    network fused(engine, topology, fused_config);
    for (auto* net : {&unfused, &fused}) {
        net->set_input_data("input", input);
        net->set_input_data("addend", addend);
    }

    const auto primitive_infos = fused.get_primitives_info();
    const auto conv_info = std::find_if(primitive_infos.begin(), primitive_infos.end(), [](const primitive_info& info) {
        return info.original_id == "conv";
    });
    ASSERT_NE(conv_info, primitive_infos.end());
    EXPECT_NE(std::find(conv_info->c_fused_ids.begin(), conv_info->c_fused_ids.end(), "add"), conv_info->c_fused_ids.end());
    EXPECT_NE(std::find(conv_info->c_fused_ids.begin(), conv_info->c_fused_ids.end(), "subtract"), conv_info->c_fused_ids.end());

    const auto unfused_outputs = unfused.execute();
    const auto fused_outputs = fused.execute();
    const auto unfused_values = get_output_values_to_float(unfused, unfused_outputs.at("out"));
    const auto fused_values = get_output_values_to_float(fused, fused_outputs.at("out"));
    ASSERT_FALSE(unfused_values.empty());
    ASSERT_FALSE(fused_values.empty());
    EXPECT_FLOAT_EQ(fused_values[0], unfused_values[0]);
}

TEST(select_eltwise_fusion_regression, legacy_shape_infer_preserves_fused_output_type) {
    auto& engine = get_test_engine();
    const layout data_layout{ov::Shape{1, 1, 1, 1}, data_types::f32, format::bfyx};
    const layout mask_layout{ov::Shape{1, 1, 1, 1}, data_types::i8, format::bfyx};
    auto mask = engine.allocate_memory(mask_layout);
    auto lhs = engine.allocate_memory(data_layout);
    auto other = engine.allocate_memory(data_layout);
    auto peer = engine.allocate_memory(data_layout);
    set_values(mask, std::vector<int8_t>{1});
    set_values(lhs, std::vector<float>{1.25f});
    set_values(other, std::vector<float>{0.0f});
    set_values(peer, std::vector<float>{0.0f});

    topology topology(input_layout("mask", mask_layout),
                      input_layout("lhs", data_layout),
                      input_layout("other", data_layout),
                      input_layout("peer", data_layout),
                      cldnn::select("select", input_info("mask"), input_info("lhs"), input_info("other")),
                      eltwise("arithmetic", {input_info("select"), input_info("peer")}, eltwise_mode::sum, data_types::f16),
                      activation("out", input_info("arithmetic"), activation_func::relu));

    auto unfused_config = get_test_default_config(engine);
    auto fused_config = get_test_default_config(engine);
    unfused_config.set_property(ov::intel_gpu::optimize_data(false));
    fused_config.set_property(ov::intel_gpu::optimize_data(true));
    unfused_config.set_property(ov::intel_gpu::allow_new_shape_infer(false));
    fused_config.set_property(ov::intel_gpu::allow_new_shape_infer(false));
    network unfused(engine, topology, unfused_config);
    network fused(engine, topology, fused_config);
    for (auto* net : {&unfused, &fused}) {
        net->set_input_data("mask", mask);
        net->set_input_data("lhs", lhs);
        net->set_input_data("other", other);
        net->set_input_data("peer", peer);
    }

    const auto primitive_infos = fused.get_primitives_info();
    const auto select_info = std::find_if(primitive_infos.begin(), primitive_infos.end(), [](const primitive_info& info) {
        return info.original_id == "select";
    });
    ASSERT_NE(select_info, primitive_infos.end());
    EXPECT_NE(std::find(select_info->c_fused_ids.begin(), select_info->c_fused_ids.end(), "arithmetic"), select_info->c_fused_ids.end());
    EXPECT_EQ(unfused.get_primitive("out")->get_output_layout().data_type, data_types::f16);
    EXPECT_EQ(fused.get_primitive("select")->get_output_layout().data_type, data_types::f16);
    EXPECT_EQ(fused.get_primitive("out")->get_output_layout().data_type, data_types::f16);

    const auto unfused_outputs = unfused.execute();
    const auto fused_outputs = fused.execute();
    const auto unfused_values = get_output_values_to_float(unfused, unfused_outputs.begin()->second);
    const auto fused_values = get_output_values_to_float(fused, fused_outputs.begin()->second);
    ASSERT_FALSE(unfused_values.empty());
    ASSERT_FALSE(fused_values.empty());
    EXPECT_FLOAT_EQ(unfused_values[0], 1.25f);
    EXPECT_FLOAT_EQ(fused_values[0], 1.25f);
}
