// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "test_utils.h"
#include "fusion_test_common.hpp"

#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/select.hpp>
#include <intel_gpu/primitives/reorder.hpp>
#include <intel_gpu/primitives/eltwise.hpp>
#include <intel_gpu/primitives/activation.hpp>
#include <intel_gpu/primitives/crop.hpp>
#include <intel_gpu/primitives/reshape.hpp>
#include "select_inst.h"

#include <cmath>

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
#define CASE_SELECT_ELTW_F16_BYXF {2, 16, 17, 4}, {2, 1, 17, 4}, data_types::f16, data_types::u8, format::byxf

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

// ActivationsScaling inserts a rank-0 scale constant, which keeps its rank with the new shape inference.
class select_eltwise_rank0_scale : public SelectEltwiseFusingTest {
public:
    void run(select_eltwise_test_params& p, bool is_dynamic) {
        create_topologies(
            input_layout("mask", get_mask_layout(p, is_dynamic)),
            input_layout("input1", get_input_layout(p, is_dynamic)),
            input_layout("input2", get_input_layout(p, is_dynamic)),
            cldnn::select("select", input_info("mask"), input_info("input1"), input_info("input2")),
            data("scale_data", get_mem(layout{ ov::PartialShape{}, p.data_type, format::bfyx }, 0.25f)),
            eltwise("scale", { input_info("select"), input_info("scale_data") }, eltwise_mode::prod, p.data_type),
            reorder("out", input_info("scale"), p.input_format, data_types::f32)
        );
        tolerance = get_tolerance(p);
        execute(p);
    }
};
TEST_P(select_eltwise_rank0_scale, static_shape) {
    auto p = GetParam();
    run(p, false);
}
TEST_P(select_eltwise_rank0_scale, dynamic_shape) {
    auto p = GetParam();
    run(p, true);
}

INSTANTIATE_TEST_SUITE_P(fusings_gpu, select_eltwise_rank0_scale, ::testing::ValuesIn(std::vector<select_eltwise_test_params>{
    select_eltwise_test_params{ CASE_SELECT_ELTW_F16_0, 4, 5 },
    select_eltwise_test_params{ CASE_SELECT_ELTW_F16_5D, 4, 5 },
    select_eltwise_test_params{ CASE_SELECT_ELTW_F16_BYXF, 4, 5 },
}));

namespace {
bool is_fused_into_select(network& net, const primitive_id& fused_id) {
    const auto primitive_infos = net.get_primitives_info();
    const auto select_info = std::find_if(primitive_infos.begin(), primitive_infos.end(), [](const primitive_info& info) {
        return info.type_id == "select";
    });
    OPENVINO_ASSERT(select_info != primitive_infos.end(), "select is not found in the network");
    return std::find(select_info->c_fused_ids.begin(), select_info->c_fused_ids.end(), fused_id) != select_info->c_fused_ids.end();
}
}  // namespace

// The fused eltwise code computes in floating point, where 16777217 - 16777216 would be 0.
TEST(select_eltwise_fusion_regression, i32_post_op_is_not_fused) {
    auto& engine = get_test_engine();
    const layout data_layout{ov::Shape{1, 1, 1, 1}, data_types::i32, format::bfyx};
    const layout mask_layout{ov::Shape{1, 1, 1, 1}, data_types::i8, format::bfyx};
    auto mask = engine.allocate_memory(mask_layout);
    auto lhs = engine.allocate_memory(data_layout);
    auto other = engine.allocate_memory(data_layout);
    auto peer = engine.allocate_memory(data_layout);
    set_values(mask, std::vector<int8_t>{1});
    set_values(lhs, std::vector<int32_t>{16777217});
    set_values(other, std::vector<int32_t>{0});
    set_values(peer, std::vector<int32_t>{16777216});

    topology topology(input_layout("mask", mask_layout),
                      input_layout("lhs", data_layout),
                      input_layout("other", data_layout),
                      input_layout("peer", data_layout),
                      cldnn::select("select", input_info("mask"), input_info("lhs"), input_info("other")),
                      eltwise("arithmetic", {input_info("select"), input_info("peer")}, eltwise_mode::sub, data_types::i32),
                      reorder("out", input_info("arithmetic"), format::bfyx, data_types::f32));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network net(engine, topology, config);
    net.set_input_data("mask", mask);
    net.set_input_data("lhs", lhs);
    net.set_input_data("other", other);
    net.set_input_data("peer", peer);

    EXPECT_FALSE(is_fused_into_select(net, "arithmetic"));

    const auto outputs = net.execute();
    const auto values = get_output_values_to_float(net, outputs.begin()->second);
    ASSERT_FALSE(values.empty());
    EXPECT_FLOAT_EQ(values[0], 1.0f);
}

// The fused eltwise code ignores per-input coefficients.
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

    EXPECT_FALSE(is_fused_into_select(net, "arithmetic"));

    const auto outputs = net.execute();
    const auto values = get_output_values_to_float(net, outputs.begin()->second);
    ASSERT_FALSE(values.empty());
    EXPECT_FLOAT_EQ(values[0], 17.0f);
}

// Fusion must not change the select output type: an i64 select output is not supported by the select kernel.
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

    EXPECT_FALSE(is_fused_into_select(net, "arithmetic"));

    const auto outputs = net.execute();
    const auto values = get_output_values_to_float(net, outputs.begin()->second);
    ASSERT_FALSE(values.empty());
    EXPECT_FLOAT_EQ(values[0], 5.0f);
}

// A legacy select keeps its input type as output type, so a type-converting post-op must stay a separate eltwise.
TEST(select_eltwise_fusion_regression, type_converting_post_op_is_not_fused) {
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

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(false));
    network net(engine, topology, config);
    net.set_input_data("mask", mask);
    net.set_input_data("lhs", lhs);
    net.set_input_data("other", other);
    net.set_input_data("peer", peer);

    EXPECT_FALSE(is_fused_into_select(net, "arithmetic"));
    EXPECT_EQ(net.get_primitive("out")->get_output_layout().data_type, data_types::f16);

    const auto outputs = net.execute();
    const auto values = get_output_values_to_float(net, outputs.begin()->second);
    ASSERT_FALSE(values.empty());
    EXPECT_FLOAT_EQ(values[0], 1.25f);
}

// The select output shape is inferred from the select inputs only, so a rank-expanding broadcast would drop a dimension.
// The higher-rank peer is the first eltwise input, where the standalone eltwise keeps its layout.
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
                      eltwise("arithmetic", {input_info("peer"), input_info("select")}, eltwise_mode::sum, data_types::f32),
                      reorder("out", input_info("arithmetic"), format::bfzyx, data_types::f32));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network net(engine, topology, config);
    net.set_input_data("mask", mask);
    net.set_input_data("lhs", lhs);
    net.set_input_data("other", other);
    net.set_input_data("peer", peer);

    EXPECT_FALSE(is_fused_into_select(net, "arithmetic"));
    EXPECT_EQ(net.get_primitive("out")->get_output_layout().get_partial_shape(), ov::PartialShape({1, 1, 1, 2, 2}));

    const auto outputs = net.execute();
    const auto values = get_output_values_to_float(net, outputs.begin()->second);
    EXPECT_EQ(values, std::vector<float>({11.0f, 22.0f, 33.0f, 44.0f}));
}

// The select implementation extends fused inputs from the front, which shifts the feature axis of a lower-rank legacy peer.
TEST(select_eltwise_fusion_regression, legacy_mixed_rank_peer_is_not_fused_into_select) {
    auto& engine = get_test_engine();
    const layout select_layout{ov::Shape{1, 2, 2, 1, 1}, data_types::f32, format::bfzyx};
    const layout mask_layout{ov::Shape{1, 2, 2, 1, 1}, data_types::i8, format::bfzyx};
    const layout peer_layout{ov::Shape{1, 2, 1, 1}, data_types::f32, format::bfyx};
    auto mask = engine.allocate_memory(mask_layout);
    auto lhs = engine.allocate_memory(select_layout);
    auto other = engine.allocate_memory(select_layout);
    auto peer = engine.allocate_memory(peer_layout);
    set_values(mask, std::vector<int8_t>(4, 1));
    set_values(lhs, std::vector<float>(4, 1.0f));
    set_values(other, std::vector<float>(4, 0.0f));
    set_values(peer, std::vector<float>{2.0f, 3.0f});

    topology topology(input_layout("mask", mask_layout),
                      input_layout("lhs", select_layout),
                      input_layout("other", select_layout),
                      data("peer", peer),
                      cldnn::select("select", input_info("mask"), input_info("lhs"), input_info("other")),
                      eltwise("arithmetic", {input_info("select"), input_info("peer")}, eltwise_mode::prod, data_types::f32),
                      reorder("out", input_info("arithmetic"), format::bfzyx, data_types::f32));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(false));
    network net(engine, topology, config);
    net.set_input_data("mask", mask);
    net.set_input_data("lhs", lhs);
    net.set_input_data("other", other);

    EXPECT_FALSE(is_fused_into_select(net, "arithmetic"));

    const auto outputs = net.execute();
    const auto values = get_output_values_to_float(net, outputs.begin()->second);
    EXPECT_EQ(values, std::vector<float>({2.0f, 2.0f, 3.0f, 3.0f}));
}

// The select output shape is inferred from the select inputs only, so a broadcast that keeps the rank but widens a dimension
// must stay in a standalone eltwise. The peer {1,2,1,2} aligns to {1,1,2,1,2} and widens z from 1 to 2.
TEST(select_eltwise_fusion_regression, shape_changing_broadcast_is_not_fused_into_select) {
    auto& engine = get_test_engine();
    const layout select_layout{ov::Shape{1, 2, 1, 1, 2}, data_types::f32, format::bfzyx};
    const layout mask_layout{ov::Shape{1, 2, 1, 1, 2}, data_types::i8, format::bfzyx};
    const layout peer_layout{ov::Shape{1, 2, 1, 2}, data_types::f32, format::bfyx};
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
                      data("peer", peer),
                      cldnn::select("select", input_info("mask"), input_info("lhs"), input_info("other")),
                      eltwise("arithmetic", {input_info("select"), input_info("peer")}, eltwise_mode::sum, data_types::f32),
                      reorder("out", input_info("arithmetic"), format::bfzyx, data_types::f32));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network net(engine, topology, config);
    net.set_input_data("mask", mask);
    net.set_input_data("lhs", lhs);
    net.set_input_data("other", other);

    EXPECT_FALSE(is_fused_into_select(net, "arithmetic"));
    EXPECT_EQ(net.get_primitive("out")->get_output_layout().get_partial_shape(), ov::PartialShape({1, 2, 2, 1, 2}));

    const auto outputs = net.execute();
    const auto values = get_output_values_to_float(net, outputs.begin()->second);
    EXPECT_EQ(values, std::vector<float>({11.0f, 22.0f, 31.0f, 42.0f, 13.0f, 24.0f, 33.0f, 44.0f}));
}

// Reordering a lower-rank bfyx peer to match a byxf select pads the shape from the back ({2,2,2} -> {2,2,2,1}),
// while select extends fused inputs from the front ({1,2,2,2}), scrambling the peer axes.
TEST(select_eltwise_fusion_regression, byxf_lower_rank_peer_is_not_fused_into_select) {
    auto& engine = get_test_engine();
    const layout select_layout{ov::Shape{2, 2, 2, 2}, data_types::f32, format::byxf};
    const layout mask_layout{ov::Shape{2, 2, 2, 2}, data_types::i8, format::byxf};
    const layout peer_layout{ov::Shape{2, 2, 2}, data_types::f32, format::bfyx};
    auto mask = engine.allocate_memory(mask_layout);
    auto lhs = engine.allocate_memory(select_layout);
    auto other = engine.allocate_memory(select_layout);
    auto peer = engine.allocate_memory(peer_layout);
    set_values(mask, std::vector<int8_t>(16, 1));
    set_values(lhs, std::vector<float>(16, 0.0f));
    set_values(other, std::vector<float>(16, 0.0f));
    set_values(peer, std::vector<float>{0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f});

    topology topology(input_layout("mask", mask_layout),
                      input_layout("lhs", select_layout),
                      input_layout("other", select_layout),
                      data("peer", peer),
                      cldnn::select("select", input_info("mask"), input_info("lhs"), input_info("other")),
                      eltwise("arithmetic", {input_info("select"), input_info("peer")}, eltwise_mode::sum, data_types::f32),
                      reorder("out", input_info("arithmetic"), format::bfyx, data_types::f32));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network net(engine, topology, config);
    net.set_input_data("mask", mask);
    net.set_input_data("lhs", lhs);
    net.set_input_data("other", other);

    EXPECT_FALSE(is_fused_into_select(net, "arithmetic"));

    const auto outputs = net.execute();
    const auto values = get_output_values_to_float(net, outputs.begin()->second);
    EXPECT_EQ(values, std::vector<float>({0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f}));
}

// Same axis-alignment mismatch on the dynamic runtime-peer path via reorder_inputs (bfyx -> byxf).
TEST(select_eltwise_fusion_regression, dynamic_byxf_lower_rank_peer_is_not_fused_into_select) {
    auto& engine = get_test_engine();
    const layout dyn_select_layout{ov::PartialShape::dynamic(4), data_types::f32, format::byxf};
    const layout dyn_mask_layout{ov::PartialShape::dynamic(4), data_types::i8, format::byxf};
    const layout dyn_peer_layout{ov::PartialShape::dynamic(3), data_types::f32, format::bfyx};
    const layout select_layout{ov::Shape{2, 2, 2, 2}, data_types::f32, format::byxf};
    const layout mask_layout{ov::Shape{2, 2, 2, 2}, data_types::i8, format::byxf};
    const layout peer_layout{ov::Shape{2, 2, 2}, data_types::f32, format::bfyx};
    auto mask = engine.allocate_memory(mask_layout);
    auto lhs = engine.allocate_memory(select_layout);
    auto other = engine.allocate_memory(select_layout);
    auto peer = engine.allocate_memory(peer_layout);
    set_values(mask, std::vector<int8_t>(16, 1));
    set_values(lhs, std::vector<float>(16, 0.0f));
    set_values(other, std::vector<float>(16, 0.0f));
    set_values(peer, std::vector<float>{0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f});

    topology topology(input_layout("mask", dyn_mask_layout),
                      input_layout("lhs", dyn_select_layout),
                      input_layout("other", dyn_select_layout),
                      input_layout("peer", dyn_peer_layout),
                      cldnn::select("select", input_info("mask"), input_info("lhs"), input_info("other")),
                      eltwise("arithmetic", {input_info("select"), input_info("peer")}, eltwise_mode::sum, data_types::f32),
                      reorder("out", input_info("arithmetic"), format::bfyx, data_types::f32));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network net(engine, topology, config);
    net.set_input_data("mask", mask);
    net.set_input_data("lhs", lhs);
    net.set_input_data("other", other);
    net.set_input_data("peer", peer);

    EXPECT_FALSE(is_fused_into_select(net, "arithmetic"));

    const auto outputs = net.execute();
    const auto values = get_output_values_to_float(net, outputs.begin()->second);
    EXPECT_EQ(values, std::vector<float>({0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f}));
}

// Same axis-alignment mismatch for yxfb select with a 2D runtime peer ({2,2} -> {2,2,1,1} vs {1,1,2,2}).
TEST(select_eltwise_fusion_regression, yxfb_lower_rank_peer_is_not_fused_into_select) {
    auto& engine = get_test_engine();
    const layout select_layout{ov::Shape{2, 2, 2, 2}, data_types::f32, format::yxfb};
    const layout mask_layout{ov::Shape{2, 2, 2, 2}, data_types::i8, format::yxfb};
    const layout peer_layout{ov::Shape{2, 2}, data_types::f32, format::bfyx};
    auto mask = engine.allocate_memory(mask_layout);
    auto lhs = engine.allocate_memory(select_layout);
    auto other = engine.allocate_memory(select_layout);
    auto peer = engine.allocate_memory(peer_layout);
    set_values(mask, std::vector<int8_t>(16, 1));
    set_values(lhs, std::vector<float>(16, 0.0f));
    set_values(other, std::vector<float>(16, 0.0f));
    set_values(peer, std::vector<float>{10.0f, 20.0f, 30.0f, 40.0f});

    topology topology(input_layout("mask", mask_layout),
                      input_layout("lhs", select_layout),
                      input_layout("other", select_layout),
                      input_layout("peer", peer_layout),
                      cldnn::select("select", input_info("mask"), input_info("lhs"), input_info("other")),
                      eltwise("arithmetic", {input_info("select"), input_info("peer")}, eltwise_mode::sum, data_types::f32),
                      reorder("out", input_info("arithmetic"), format::bfyx, data_types::f32));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network net(engine, topology, config);
    net.set_input_data("mask", mask);
    net.set_input_data("lhs", lhs);
    net.set_input_data("other", other);
    net.set_input_data("peer", peer);

    EXPECT_FALSE(is_fused_into_select(net, "arithmetic"));

    const auto outputs = net.execute();
    const auto values = get_output_values_to_float(net, outputs.begin()->second);
    EXPECT_EQ(values, std::vector<float>({10.0f, 20.0f, 30.0f, 40.0f, 10.0f, 20.0f, 30.0f, 40.0f, 10.0f, 20.0f, 30.0f, 40.0f, 10.0f, 20.0f, 30.0f, 40.0f}));
}

namespace {
// Shared helper: build a f32 bfyx `Select -> eltwise(peer OP select)` topology where the Select
// operand is placed at the requested input index, run it optimized (fusion on) and unoptimized (reference),
// and report whether the arithmetic landed in Select's fused IDs together with both outputs.
struct select_operand_fusion_result {
    bool fused;
    std::vector<float> reference;
    std::vector<float> optimized;
};
select_operand_fusion_result run_select_eltwise_operand(cldnn::eltwise_mode mode, size_t select_operand_index) {
    auto& engine = get_test_engine();
    const layout val_layout{ov::Shape{1, 1, 1, 1}, data_types::f32, format::bfyx};
    const layout mask_layout{ov::Shape{1, 1, 1, 1}, data_types::i8, format::bfyx};
    auto mask = engine.allocate_memory(mask_layout);
    auto lhs = engine.allocate_memory(val_layout);
    auto other = engine.allocate_memory(val_layout);
    set_values(mask, std::vector<int8_t>{1});
    set_values(lhs, std::vector<float>{3.0f});    // selected value (mask == 1) -> select == 3
    set_values(other, std::vector<float>{0.0f});

    auto make_topology = [&]() {
        auto peer = engine.allocate_memory(val_layout);
        set_values(peer, std::vector<float>{12.0f});   // peer value
        std::vector<input_info> deps = {input_info("peer_data"), input_info("select")};
        if (select_operand_index == 0)
            deps = {input_info("select"), input_info("peer_data")};
        return topology(input_layout("mask", mask_layout), input_layout("lhs", val_layout), input_layout("other", val_layout),
                        data("peer_data", peer),
                        cldnn::select("select", input_info("mask"), input_info("lhs"), input_info("other")),
                        eltwise("arithmetic", deps, mode, data_types::f32),
                        reorder("out", input_info("arithmetic"), format::bfyx, data_types::f32));
    };
    auto run = [&](bool optimize) {
        auto topo = make_topology();
        auto config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(optimize));
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        network net(engine, topo, config);
        net.set_input_data("mask", mask);
        net.set_input_data("lhs", lhs);
        net.set_input_data("other", other);
        const bool fused = optimize && is_fused_into_select(net, "arithmetic");
        const auto outputs = net.execute();
        return std::make_pair(fused, get_output_values_to_float(net, outputs.begin()->second));
    };
    auto ref = run(false);
    auto opt = run(true);
    return {opt.first, ref.second, opt.second};
}
}  // namespace

// Select as the SECOND operand of a non-commutative op (peer - select) must fuse and match unfused.
TEST(select_eltwise_fusion_regression, select_second_operand_sub) {
    auto r = run_select_eltwise_operand(cldnn::eltwise_mode::sub, 1);   // 12 - 3 = 9
    EXPECT_TRUE(r.fused);
    ASSERT_FALSE(r.optimized.empty());
    ASSERT_FALSE(r.reference.empty());
    EXPECT_FLOAT_EQ(r.optimized[0], 9.0f);
    EXPECT_EQ(r.optimized, r.reference);
}

// Select as the SECOND operand of a non-commutative op (peer / select) must fuse and match unfused.
TEST(select_eltwise_fusion_regression, select_second_operand_div) {
    auto r = run_select_eltwise_operand(cldnn::eltwise_mode::div, 1);   // 12 / 3 = 4
    EXPECT_TRUE(r.fused);
    ASSERT_FALSE(r.optimized.empty());
    ASSERT_FALSE(r.reference.empty());
    EXPECT_FLOAT_EQ(r.optimized[0], 4.0f);
    EXPECT_EQ(r.optimized, r.reference);
}

// The FIRST-operand non-commutative case (select - peer, select / peer) must also fuse and match unfused.
TEST(select_eltwise_fusion_regression, select_first_operand_sub_div) {
    auto sub = run_select_eltwise_operand(cldnn::eltwise_mode::sub, 0);   // 3 - 12 = -9
    EXPECT_TRUE(sub.fused);
    ASSERT_FALSE(sub.optimized.empty());
    EXPECT_FLOAT_EQ(sub.optimized[0], -9.0f);
    EXPECT_EQ(sub.optimized, sub.reference);

    auto div = run_select_eltwise_operand(cldnn::eltwise_mode::div, 0);   // 3 / 12 = 0.25
    EXPECT_TRUE(div.fused);
    ASSERT_FALSE(div.optimized.empty());
    EXPECT_FLOAT_EQ(div.optimized[0], 0.25f);
    EXPECT_EQ(div.optimized, div.reference);
}

// A lower-rank, non-scalar bfyx peer must NOT fuse under the same-rank guard; EXPECT_FALSE(fused) is the
// real check here. For a bfyx host the front-extended peer already aligns with NumPy broadcasting, so the
// value comparison alone would not catch an axis scramble -- the byxf/yxfb regression tests cover that path.
TEST(select_eltwise_fusion_regression, lower_rank_nonscalar_peer_not_fused_bfyx) {
    auto& engine = get_test_engine();
    const layout sel_layout{ov::Shape{2, 16, 17, 4}, data_types::f32, format::bfyx};
    const layout mask_layout{ov::Shape{2, 16, 17, 4}, data_types::i8, format::bfyx};
    const layout peer_layout{ov::Shape{17, 4}, data_types::f32, format::bfyx};   // rank-2, non-scalar
    auto mask = engine.allocate_memory(mask_layout);
    auto lhs = engine.allocate_memory(sel_layout);
    auto other = engine.allocate_memory(sel_layout);
    std::vector<float> peer_vals;
    peer_vals.reserve(17 * 4);
    for (int y = 0; y < 17; ++y)
        for (int x = 0; x < 4; ++x)
            peer_vals.push_back(static_cast<float>(100 * y + x));   // asymmetric in y vs x
    auto peer = engine.allocate_memory(peer_layout);
    set_values(mask, std::vector<int8_t>(2 * 16 * 17 * 4, 1));
    set_values(lhs, std::vector<float>(2 * 16 * 17 * 4, 1.0f));     // select == 1
    set_values(other, std::vector<float>(2 * 16 * 17 * 4, 0.0f));
    set_values(peer, peer_vals);

    auto make_topology = [&]() {
        return topology(input_layout("mask", mask_layout), input_layout("lhs", sel_layout), input_layout("other", sel_layout),
                        input_layout("peer", peer_layout),
                        cldnn::select("select", input_info("mask"), input_info("lhs"), input_info("other")),
                        eltwise("arithmetic", {input_info("select"), input_info("peer")}, eltwise_mode::sum, data_types::f32),
                        reorder("out", input_info("arithmetic"), format::bfyx, data_types::f32));
    };
    auto run = [&](bool optimize) {
        auto topo = make_topology();
        auto config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(optimize));
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        network net(engine, topo, config);
        net.set_input_data("mask", mask);
        net.set_input_data("lhs", lhs);
        net.set_input_data("other", other);
        net.set_input_data("peer", peer);
        const bool fused = optimize && is_fused_into_select(net, "arithmetic");
        const auto outputs = net.execute();
        return std::make_pair(fused, get_output_values_to_float(net, outputs.begin()->second));
    };
    auto ref = run(false);
    auto opt = run(true);
    EXPECT_FALSE(opt.first);                        // lower-rank non-scalar peer is declined
    ASSERT_FALSE(opt.second.empty());
    EXPECT_EQ(opt.second, ref.second);              // fused-graph output matches unfused execution
}

// Boundary control: a same-rank, non-scalar spatial peer (broadcast over y, x) still fuses and matches
// unfused, confirming the guard declines only *lower-rank* peers, not same-rank non-scalar broadcast.
TEST(select_eltwise_fusion_regression, same_rank_nonscalar_peer_fused_bfyx) {
    auto& engine = get_test_engine();
    const layout sel_layout{ov::Shape{2, 16, 17, 4}, data_types::f32, format::bfyx};
    const layout mask_layout{ov::Shape{2, 16, 17, 4}, data_types::i8, format::bfyx};
    const layout peer_layout{ov::Shape{1, 1, 17, 4}, data_types::f32, format::bfyx};   // rank-4, non-scalar
    std::vector<float> peer_vals;
    peer_vals.reserve(17 * 4);
    for (int y = 0; y < 17; ++y)
        for (int x = 0; x < 4; ++x)
            peer_vals.push_back(static_cast<float>(100 * y + x));
    auto mask = engine.allocate_memory(mask_layout);
    auto lhs = engine.allocate_memory(sel_layout);
    auto other = engine.allocate_memory(sel_layout);
    auto peer = engine.allocate_memory(peer_layout);
    set_values(mask, std::vector<int8_t>(2 * 16 * 17 * 4, 1));
    set_values(lhs, std::vector<float>(2 * 16 * 17 * 4, 1.0f));
    set_values(other, std::vector<float>(2 * 16 * 17 * 4, 0.0f));
    set_values(peer, peer_vals);

    auto make_topology = [&]() {
        return topology(input_layout("mask", mask_layout), input_layout("lhs", sel_layout), input_layout("other", sel_layout),
                        input_layout("peer", peer_layout),
                        cldnn::select("select", input_info("mask"), input_info("lhs"), input_info("other")),
                        eltwise("arithmetic", {input_info("select"), input_info("peer")}, eltwise_mode::sum, data_types::f32),
                        reorder("out", input_info("arithmetic"), format::bfyx, data_types::f32));
    };
    auto run = [&](bool optimize) {
        auto topo = make_topology();
        auto config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(optimize));
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        network net(engine, topo, config);
        net.set_input_data("mask", mask);
        net.set_input_data("lhs", lhs);
        net.set_input_data("other", other);
        net.set_input_data("peer", peer);
        const bool fused = optimize && is_fused_into_select(net, "arithmetic");
        const auto outputs = net.execute();
        return std::make_pair(fused, get_output_values_to_float(net, outputs.begin()->second));
    };
    auto ref = run(false);
    auto opt = run(true);
    EXPECT_TRUE(opt.first);                         // same-rank non-scalar peer fuses
    ASSERT_FALSE(opt.second.empty());
    EXPECT_EQ(opt.second, ref.second);              // and matches unfused execution
}

TEST(select_eltwise_fusion_regression, dynamic_in_place_crop_peer_fused_into_select) {
    auto& engine = get_test_engine();
    const int64_t batch = 2;
    const int64_t seq = 5;
    const int64_t channels = 16;
    const int64_t chunks = 3;
    const layout proj_layout{ov::PartialShape{-1, chunks * channels}, data_types::f32, format::bfyx};
    const layout data_layout{ov::PartialShape{-1, -1, channels}, data_types::f32, format::bfyx};
    const layout mask_layout{ov::PartialShape{-1, -1, 1}, data_types::i8, format::bfyx};

    tests::random_generator rg(GET_SUITE_NAME);
    auto proj = engine.allocate_memory({ov::PartialShape{batch, chunks * channels}, data_types::f32, format::bfyx});
    auto x = engine.allocate_memory({ov::PartialShape{batch, seq, channels}, data_types::f32, format::bfyx});
    auto zeros = engine.allocate_memory({ov::PartialShape{batch, seq, channels}, data_types::f32, format::bfyx});
    auto res = engine.allocate_memory({ov::PartialShape{batch, seq, channels}, data_types::f32, format::bfyx});
    auto mask = engine.allocate_memory({ov::PartialShape{batch, seq, 1}, data_types::i8, format::bfyx});
    auto axis = engine.allocate_memory({ov::PartialShape{}, data_types::i64, format::bfyx});
    auto split_lengths = engine.allocate_memory({ov::PartialShape{chunks}, data_types::i64, format::bfyx});
    set_values(proj, rg.generate_random_1d<float>(batch * chunks * channels, -2, 2));
    set_values(x, rg.generate_random_1d<float>(batch * seq * channels, -2, 2));
    set_values(zeros, std::vector<float>(batch * seq * channels, 0.0f));
    set_values(res, rg.generate_random_1d<float>(batch * seq * channels, -2, 2));
    set_values(mask, std::vector<int8_t>{1, 1, 1, 1, 0, 1, 1, 1, 0, 0});
    set_values<int64_t>(axis, {1});
    set_values<int64_t>(split_lengths, std::vector<int64_t>(chunks, channels));

    for (int64_t chunk = 0; chunk < chunks; ++chunk) {
        auto run = [&](bool optimize) {
            topology topo(input_layout("proj", proj_layout),
                          input_layout("x", data_layout),
                          input_layout("zeros", data_layout),
                          input_layout("res", data_layout),
                          input_layout("mask", mask_layout),
                          data("axis", axis),
                          data("split_lengths", split_lengths),
                          activation("proj_act", input_info("proj"), activation_func::abs),
                          crop("gate", {input_info("proj_act"), input_info("axis"), input_info("split_lengths")}, cldnn::tensor(1), cldnn::tensor(0),
                               crop_ngraph_op_mode::variadic_split, static_cast<int>(chunk), 1),
                          reshape("gate_3d", input_info("gate"), true, std::vector<int64_t>{0, 1, channels}, ov::PartialShape{-1, 1, channels},
                                  cldnn::reshape::reshape_mode::base),
                          cldnn::select("select", input_info("mask"), input_info("x"), input_info("zeros")),
                          eltwise("gated", {input_info("gate_3d"), input_info("select")}, eltwise_mode::prod, data_types::f32),
                          eltwise("arithmetic", {input_info("res"), input_info("gated")}, eltwise_mode::sum, data_types::f32),
                          reorder("out", input_info("arithmetic"), format::bfyx, data_types::f32));
            auto config = get_test_default_config(engine);
            config.set_property(ov::intel_gpu::optimize_data(optimize));
            config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
            network net(engine, topo, config);
            net.set_input_data("proj", proj);
            net.set_input_data("x", x);
            net.set_input_data("zeros", zeros);
            net.set_input_data("res", res);
            net.set_input_data("mask", mask);
            const auto outputs = net.execute();
            const bool fused = optimize && is_fused_into_select(net, "gated");
            const bool in_place_crop = net.get_primitive("gate")->can_be_optimized();
            return std::make_tuple(fused, in_place_crop, get_output_values_to_float(net, outputs.at("out")));
        };
        const auto ref = run(false);
        const auto opt = run(true);
        EXPECT_TRUE(std::get<0>(opt)) << "chunk " << chunk;
        EXPECT_TRUE(std::get<1>(opt)) << "chunk " << chunk;
        const auto& expected = std::get<2>(ref);
        const auto& actual = std::get<2>(opt);
        ASSERT_EQ(expected.size(), actual.size());
        for (size_t i = 0; i < expected.size(); ++i) {
            ASSERT_NEAR(expected[i], actual[i], 1e-5f) << "chunk " << chunk << " index " << i;
        }
    }
}
