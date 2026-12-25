// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <string>
#include <vector>

#include "common_test_utils/ov_tensor_utils.hpp"
#include "custom/subgraph_tests/include/weights_from_const.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/variadic_split.hpp"

namespace ov {
namespace test {

struct QKVProjFusionParams {
    ov::test::InputShape inputShape;
    size_t hidden;
    size_t q_proj_size;
    size_t k_proj_size;
    size_t v_proj_size;
    bool use_dynamic_quant;
    // combined q/k/v weight followed by a VariadicSplit (QKVProjFusionPass2) instead of three MatMuls
    bool weights_combined = false;
    int64_t split_axis = -1;
    ov::element::Type split_lengths_type = ov::element::i32;
    // bf16: bf16 activations and bf16 weight Constants feeding the MatMuls directly, as vLLM models are converted
    ov::element::Type weight_type = ov::element::f32;
};

class QKVProjFusionTest : public testing::WithParamInterface<QKVProjFusionParams>,
                          public ov::test::SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<QKVProjFusionParams>& obj) {
        std::ostringstream result;
        result << "IS=" << ov::test::utils::partialShape2str({obj.param.inputShape.first}) << "_";
        result << "TS=";
        for (const auto& shape : obj.param.inputShape.second) {
            result << ov::test::utils::vec2str(shape);
            result << "_";
        }
        result << "hidden=" << obj.param.hidden << "_";
        result << "q_proj_size=" << obj.param.q_proj_size << "_";
        result << "k_proj_size=" << obj.param.k_proj_size << "_";
        result << "v_proj_size=" << obj.param.v_proj_size << "_";
        result << "use_dynamic_quant=" << obj.param.use_dynamic_quant << "_";
        if (obj.param.weights_combined) {
            result << "combined_axis=" << obj.param.split_axis << "_lengths=" << obj.param.split_lengths_type << "_";
        }
        result << "weight_type=" << obj.param.weight_type << "_";
        result << obj.index;
        return result.str();
    }

protected:
    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_CPU;

        auto& param = this->GetParam();

        configuration[ov::hint::inference_precision.name()] = "bf16";

        init_input_shapes({param.inputShape});

        const bool bf16_model = param.weight_type == ov::element::bf16;
        auto src = std::make_shared<ov::op::v0::Parameter>(bf16_model ? ov::element::bf16 : ov::element::f32,
                                                           inputDynamicShapes[0]);

        auto create_const = [&](size_t OC, size_t IC) -> std::shared_ptr<ov::Node> {
            if (param.use_dynamic_quant) {
                ov::test::utils::InputGenerateData in_data;
                // range [-128, +127]
                in_data.start_from = -128;
                in_data.range = 256;
                in_data.resolution = 256;
                auto tensor = ov::test::utils::create_and_fill_tensor(ov::element::i8, ov::Shape{OC, IC}, in_data);
                auto weight_const_i8 = std::make_shared<ov::op::v0::Constant>(tensor);
                auto weight_const_f32 = std::make_shared<ov::op::v0::Convert>(weight_const_i8, ov::element::f32);

                // range after dequantize, [-1, +1]
                in_data.start_from = 0;
                in_data.range = 1;
                in_data.resolution = 128;
                auto tensor_scale_per_oc = ov::test::utils::create_and_fill_tensor(ov::element::f32, ov::Shape{OC, 1}, in_data);
                auto scale_per_oc = std::make_shared<ov::op::v0::Constant>(tensor_scale_per_oc);

                auto weight_deq = std::make_shared<ov::op::v1::Multiply>(weight_const_f32, scale_per_oc);
                return weight_deq;
            }
            ov::test::utils::InputGenerateData in_data;
            in_data.start_from = -0.5;
            in_data.range = 1;
            in_data.resolution = 128;
            auto tensor = ov::test::utils::create_and_fill_tensor(param.weight_type, ov::Shape{OC, IC}, in_data);
            return std::make_shared<ov::op::v0::Constant>(tensor);
        };
        if (param.use_dynamic_quant)
            configuration.insert({ov::hint::dynamic_quantization_group_size.name(), std::numeric_limits<uint64_t>::max()});

        if (param.weights_combined) {
            auto qkv_proj_weight =
                create_const(param.q_proj_size + param.k_proj_size + param.v_proj_size, param.hidden);
            auto qkv_proj = std::make_shared<ov::op::v0::MatMul>(src, qkv_proj_weight, false, true);
            auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {param.split_axis});
            auto lengths = ov::op::v0::Constant::create(param.split_lengths_type,
                                                        ov::Shape{3},
                                                        {param.q_proj_size, param.k_proj_size, param.v_proj_size});
            auto qkv_split = std::make_shared<ov::op::v1::VariadicSplit>(qkv_proj, axis, lengths);
            function = std::make_shared<ov::Model>(qkv_split->outputs(), ov::ParameterVector{src});
            return;
        }

        auto q_proj_weight = create_const(param.q_proj_size, param.hidden);
        auto k_proj_weight = create_const(param.k_proj_size, param.hidden);
        auto v_proj_weight = create_const(param.v_proj_size, param.hidden);

        auto q_proj = std::make_shared<ov::op::v0::MatMul>(src, q_proj_weight, false, true);
        auto k_proj = std::make_shared<ov::op::v0::MatMul>(src, k_proj_weight, false, true);
        auto v_proj = std::make_shared<ov::op::v0::MatMul>(src, v_proj_weight, false, true);

        function = std::make_shared<ov::Model>(ov::OutputVector{q_proj, k_proj, v_proj}, ov::ParameterVector{src});
    }
    void check_results() {
        auto exec_model = compiledModel.get_runtime_model();

        int fused_node_found = 0;
        for (const auto& n : exec_model->get_ordered_ops()) {
            auto layer_type = n->get_rt_info().at(ov::exec_model_info::LAYER_TYPE).as<std::string>();
            if (layer_type == "QKVProjection")
                fused_node_found++;
        }
        ASSERT_EQ(fused_node_found, 1);
        if (GetParam().weight_type == ov::element::bf16)
            check_weights_from_const(exec_model, "QKVProjection", 1, GetParam().weights_combined ? 1 : 3);
    }
};

TEST_P(QKVProjFusionTest, CompareWithRefs) {
    if (!ov::with_cpu_x86_avx512_core_amx_bf16())
        GTEST_SKIP();
    run();
    check_results();
}

namespace {

static ov::test::InputShape ishape_llama2_7b{ov::PartialShape{-1, -1, 4096}, {ov::Shape{1, 8, 4096}, ov::Shape{5, 7, 4096}}};
static ov::test::InputShape ishape_qwen2_7b{ov::test::InputShape{ov::PartialShape{-1, -1, 3584}, {ov::Shape{1, 8, 3584}, ov::Shape{5, 7, 3584}}}};
// flattened [tokens, hidden] activations; 300 tokens > CACHE_BLK_M_SIZE also covers the row-block loop
static ov::test::InputShape ishape_llama2_7b_2d{ov::PartialShape{-1, 4096}, {ov::Shape{8, 4096}, ov::Shape{300, 4096}}};
static ov::test::InputShape ishape_qwen2_7b_2d{ov::PartialShape{-1, 3584}, {ov::Shape{8, 3584}, ov::Shape{300, 3584}}};
static ov::test::InputShape ishape_qwen2_7b_long{ov::PartialShape{-1, -1, 3584},
                                                 {ov::Shape{1, 300, 3584}, ov::Shape{2, 7, 3584}}};

const std::vector<QKVProjFusionParams> qkv_params = {
    // Llama-7B
    {ishape_llama2_7b,  4096, 4096, 4096, 4096, false},
    {ishape_llama2_7b,  4096, 4096, 4096, 4096, true},
    // Qwen2-7B: hidden_size_per_head:128, num_attention_heads:28, num_key_value_heads:4
    {ishape_qwen2_7b, 3584, 128 * 28, 128 * 4, 128 * 4, false},
    {ishape_qwen2_7b, 3584, 128 * 28, 128 * 4, 128 * 4, true},
    {ishape_qwen2_7b_long, 3584, 128 * 28, 128 * 4, 128 * 4, false},
    // rank-2 inputs
    {ishape_llama2_7b_2d, 4096, 4096, 4096, 4096, false},
    {ishape_qwen2_7b_2d, 3584, 128 * 28, 128 * 4, 128 * 4, false},
    {ishape_qwen2_7b_2d, 3584, 128 * 28, 128 * 4, 128 * 4, true},
    // combined q/k/v weight + VariadicSplit, split axis given as -1 or as the positive last axis
    {ishape_llama2_7b, 4096, 4096, 4096, 4096, false, true, -1, ov::element::i32},
    {ishape_qwen2_7b, 3584, 128 * 28, 128 * 4, 128 * 4, false, true, 2, ov::element::i64},
    {ishape_qwen2_7b, 3584, 128 * 28, 128 * 4, 128 * 4, true, true, -1, ov::element::i64},
    {ishape_qwen2_7b_2d, 3584, 128 * 28, 128 * 4, 128 * 4, false, true, 1, ov::element::i64},
    {ishape_qwen2_7b_2d, 3584, 128 * 28, 128 * 4, 128 * 4, false, true, -1, ov::element::i32},
    {ishape_qwen2_7b_2d, 3584, 128 * 28, 128 * 4, 128 * 4, true, true, 1, ov::element::i64},
    // bf16 weights without a Reorder
    {ishape_qwen2_7b, 3584, 128 * 28, 128 * 4, 128 * 4, false, false, -1, ov::element::i32, ov::element::bf16},
    {ishape_qwen2_7b_2d, 3584, 128 * 28, 128 * 4, 128 * 4, false, true, -1, ov::element::i64, ov::element::bf16},
};

INSTANTIATE_TEST_SUITE_P(smoke_QKVProjFusion,
                         QKVProjFusionTest,
                         ::testing::ValuesIn(qkv_params),
                         QKVProjFusionTest::getTestCaseName);

}  // namespace
}  // namespace test
}  // namespace ov
