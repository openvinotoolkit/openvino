// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <utility>

#include "common_test_utils/ov_tensor_utils.hpp"
#include "common_test_utils/test_enums.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"
#include "openvino/opsets/opset13_decl.hpp"
#include "transformations/op_conversions/scaled_dot_product_attention_decomposition.hpp"
#include "openvino/pass/manager.hpp"

#include "openvino/op/parameter.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/matmul.hpp"

#include "intel_gpu/runtime/execution_config.hpp"
#include "openvino/op/transpose.hpp"

namespace {
using ov::test::InputShape;

typedef std::tuple<ov::element::Type,                 // netPrecision
                   std::vector<InputShape>,           // shape
                   bool,                              // is_causal
                   bool,                              // has_attn
                   bool,                              // is_attn_const
                   bool,                              // has_scale
                   bool,                              // is_scale_const
                   std::vector<std::vector<int64_t>>, // input_transpose
                   bool                               // has_sink
                   > ScaledAttnGPUTestParams;

class ScaledAttnLayerGPUTest : public testing::WithParamInterface<ScaledAttnGPUTestParams>,
                               virtual public ov::test::SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<ScaledAttnGPUTestParams>& obj);

protected:
    void SetUp() override;
    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override;
    void transpose_prepare(std::vector<InputShape>& shapes, const std::vector<std::vector<int64_t>>& input_transpose);
    bool is_causal;
    bool has_attn;
    bool is_attn_const;
    bool has_scale;
    bool is_scale_const;
    bool has_sink;
};

std::string ScaledAttnLayerGPUTest::getTestCaseName(const testing::TestParamInfo<ScaledAttnGPUTestParams>& obj) {
    bool transpose_enable;
    const auto& [inType, inputShapes, is_causal, has_attn, is_attn_const, has_scale, is_scale_const, input_transpose, has_sink] = obj.param;

    transpose_enable = (input_transpose.size() != 0);
    std::ostringstream result;
    result << "netPRC=" << inType << "_";
    result << "IS=";
    for (const auto& inputShape : inputShapes) {
        result << ov::test::utils::partialShape2str({inputShape.first}) << "_";
    }
    result << "TS=";
    for (const auto& shapes : inputShapes) {
        for (const auto& shape : shapes.second) {
            result << ov::test::utils::vec2str(shape);
            result << "_";
        }
    }
    result << "is_causal=" << is_causal << "_";
    result << "has_attn=" << has_attn << "_";
    result << "is_attn_const=" << is_attn_const << "_";
    result << "has_scale=" << has_scale << "_";
    result << "is_scale_const=" << is_scale_const << "_";
    result << "with_transpose" << transpose_enable << "_";
    result << "has_sink=" << has_sink << "_";

    return result.str();
}

void ScaledAttnLayerGPUTest::SetUp() {
    targetDevice = ov::test::utils::DEVICE_GPU;

    const auto& [inType, _inputShapes, _is_causal, _has_attn, _is_attn_const, _has_scale, _is_scale_const, input_transpose, _has_sink] = this->GetParam();
    // The const flag of an absent input changes nothing, such cases duplicate the ones with the flag unset.
    if ((!_has_attn && _is_attn_const) || (!_has_scale && _is_scale_const))
        GTEST_SKIP();
    if (inType == ov::element::bf16) {
        const auto capabilities = core->get_property(targetDevice, ov::device::capabilities);
        if (std::find(capabilities.cbegin(), capabilities.cend(), ov::intel_gpu::capability::HW_MATMUL) == capabilities.cend())
            GTEST_SKIP();
        configuration.insert(ov::hint::inference_precision(ov::element::bf16));
    }

    is_causal = _is_causal;
    has_attn = _has_attn;
    is_attn_const = _is_attn_const;
    has_scale = _has_scale;
    is_scale_const = _is_scale_const;
    auto inputShapes = _inputShapes;
    has_sink = _has_sink;

    transpose_prepare(inputShapes, input_transpose);
    init_input_shapes(inputShapes);

    ov::ParameterVector inputParams;
    // q, k, v
    inputParams.push_back(std::make_shared<ov::op::v0::Parameter>(inType, inputDynamicShapes[0]));
    inputParams.push_back(std::make_shared<ov::op::v0::Parameter>(inType, inputDynamicShapes[1]));
    inputParams.push_back(std::make_shared<ov::op::v0::Parameter>(inType, inputDynamicShapes[2]));
    inputParams[0]->set_friendly_name("q");
    inputParams[1]->set_friendly_name("k");
    inputParams[2]->set_friendly_name("v");
    if (!has_attn && has_scale) {
        inputParams.push_back(std::make_shared<ov::op::v0::Parameter>(inType, ov::PartialShape{}));
        inputParams.back()->set_friendly_name("attention_mask");
        if (!is_scale_const) {
            inputParams.push_back(std::make_shared<ov::op::v0::Parameter>(inType, ov::PartialShape{1}));
            inputParams.back()->set_friendly_name("scale");
        }
    } else {
        if (has_attn && !is_attn_const) {
            inputParams.push_back(std::make_shared<ov::op::v0::Parameter>(inType, inputDynamicShapes[3]));
            inputParams.back()->set_friendly_name("attention_mask");
            if (has_scale && !is_scale_const) {
                inputParams.push_back(std::make_shared<ov::op::v0::Parameter>(inType, ov::PartialShape{1}));
                inputParams.back()->set_friendly_name("scale");
            }
        }
    }

    ov::OutputVector inputParams_transpose;
    for (size_t i = 0; i < inputParams.size(); i++) {
        inputParams_transpose.push_back(inputParams[i]);
    }
    if (has_attn && is_attn_const) {
        auto attn_const = std::make_shared<ov::op::v0::Constant>(inType, ov::Shape{}, 0.0f);
        attn_const->set_friendly_name("attention_mask");
        inputParams_transpose.push_back(attn_const);
        if (has_scale && !is_scale_const) {
            auto scale_param = std::make_shared<ov::op::v0::Parameter>(inType, ov::PartialShape{1});
            scale_param->set_friendly_name("scale");
            inputParams.push_back(scale_param);
            inputParams_transpose.push_back(scale_param);
        }
    } else if (has_sink && !has_attn) {
        // Add default mask when sink token exists and attention mask is not present
        auto attn_const = std::make_shared<ov::op::v0::Constant>(inType, ov::Shape{}, 0.0f);
        attn_const->set_friendly_name("attention_mask");
        inputParams_transpose.push_back(attn_const);
    }
    if (has_scale && is_scale_const) {
        auto scale_const = std::make_shared<ov::op::v0::Constant>(inType, ov::Shape({1}), 0.35f);
        scale_const->set_friendly_name("scale");
        inputParams_transpose.push_back(scale_const);
    } else if (has_sink && !has_scale) {
        // Add default scale when sink token exists and scale is not present
        auto scale_const = std::make_shared<ov::op::v0::Constant>(inType, ov::Shape({1}), 0.35f);
        scale_const->set_friendly_name("scale");
        inputParams_transpose.push_back(scale_const);
     }

    if (input_transpose.size() != 0) {
        auto rank = input_transpose[0].size();
        // deal with transpose.
        auto tranpose_a_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{rank}, input_transpose[0]);
        auto tranpose_a = std::make_shared<ov::op::v1::Transpose>(inputParams[0], tranpose_a_const);
        tranpose_a->set_friendly_name("tranpose_a");
        inputParams_transpose[0] = tranpose_a;

        auto tranpose_b_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{rank}, input_transpose[1]);
        auto tranpose_b = std::make_shared<ov::op::v1::Transpose>(inputParams[1], tranpose_b_const);
        tranpose_b->set_friendly_name("tranpose_b");
        inputParams_transpose[1] = tranpose_b;

        auto tranpose_c_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{rank}, input_transpose[2]);
        auto tranpose_c = std::make_shared<ov::op::v1::Transpose>(inputParams[2], tranpose_c_const);
        tranpose_c->set_friendly_name("tranpose_c");
        inputParams_transpose[2] = tranpose_c;
    }

    ov::OutputVector inputs;
    for (size_t i = 0; i < inputParams_transpose.size(); i++) {
        inputs.push_back(inputParams_transpose[i]);
    }
    if (has_sink) {
        size_t num_heads = inputDynamicShapes[0][1].get_length();
        ov::test::utils::InputGenerateData data(0, 5, 100);
        auto sink_tensor = ov::test::utils::create_and_fill_tensor(inType, ov::Shape{1, num_heads, 1, 1}, data);
        auto sink_const = std::make_shared<ov::op::v0::Constant>(sink_tensor);
        sink_const->set_friendly_name("sink");
        inputs.push_back(sink_const);
    }
    auto sdp = std::make_shared<ov::opset13::ScaledDotProductAttention>(inputs, is_causal);
    sdp->set_friendly_name("sdpa");

    auto output = std::make_shared<ov::op::v0::Result>(sdp->output(0));

    function = std::make_shared<ov::Model>(ov::OutputVector{output}, inputParams, "sdpa_model");

    functionRefs = function->clone();
    ov::pass::Manager manager;

    // Decompose ScaledDotProductAttention
    manager.register_pass<ov::pass::ScaledDotProductAttentionDecomposition>();
    manager.run_passes(functionRefs);

    auto it = std::find_if(inputShapes[1].second.begin(), inputShapes[1].second.end(), [&](const ov::Shape& shape){
        if (shape.empty()) {
            return false;
        }

        const auto rank = shape.size();
        const auto seq_idx = rank >= 2 ? rank - 2 : 0;
        const auto head_idx = rank - 1;
        return shape[0] >= 128 || shape[seq_idx] >= 384 || shape[head_idx] >= 128;
     });

    const auto k_last_dim_idx = inputShapes[1].first.rank().get_length() - 1;
    const auto v_last_dim_idx = inputShapes[2].first.rank().get_length() - 1;
    const auto& k_last_dim = inputShapes[1].first[k_last_dim_idx];
    const auto& v_last_dim = inputShapes[2].first[v_last_dim_idx];
    bool has_diff_head_size = k_last_dim != v_last_dim;

    bool has_long_seq = it != inputShapes[1].second.end();

    // [TODO] sdpa_micro has an accuracy issue to be fixed, use the has_non_pow2_head check as a workaround. (CVS-182520)
    // Let's remove this has_non_pow2_head check after the fix.
    bool has_non_pow2_head = (inputShapes[1].first.rank().get_length() == 4
        && k_last_dim.is_static()
        && ((k_last_dim.get_length() & (k_last_dim.get_length() - 1)) != 0));

    if (inType == ov::element::f16) {
        if (has_sink || (has_diff_head_size && !has_scale)) {
            abs_threshold = 0.1;
            rel_threshold = 0.1;
        } else if (has_long_seq || has_non_pow2_head) {
            abs_threshold = 0.025;
            rel_threshold = 0.025;
        } else {
            abs_threshold = 0.005;
            rel_threshold = 0.005;
        }
    } else if (inType == ov::element::bf16) {
        // bf16 has ~3 bits fewer mantissa than fp16, so loosen thresholds accordingly.
        if (has_sink || (has_diff_head_size && !has_scale)) {
            abs_threshold = 0.1;
            rel_threshold = 0.1;
        } else if (has_long_seq || has_non_pow2_head) {
            abs_threshold = 0.050;
            rel_threshold = 0.050;
        } else {
            abs_threshold = 0.025;
            rel_threshold = 0.025;
        }
    }
}

void ScaledAttnLayerGPUTest::transpose_prepare(std::vector<InputShape>& shapes,
    const std::vector<std::vector<int64_t>>& input_transpose) {
    auto transpose_pshape = [](InputShape& pshapes, const std::vector<int64_t>& order) {
        auto transposed_pshape = ov::PartialShape::dynamic(pshapes.first.rank());
        std::vector<ov::Shape> transposed_cshapes(pshapes.second);
        auto& pshape = pshapes.first;
        auto& cshape = pshapes.second;
        for (size_t i = 0; i < order.size(); i++) {
            transposed_pshape[i] = pshape[order[i]];
            for (size_t j = 0; j < cshape.size(); j++) {
                transposed_cshapes[j][i] = cshape[j][order[i]];
            }
        }

        for (size_t i = 0; i < order.size(); i++) {
            pshape[i] = transposed_pshape[i];
            for (size_t j = 0; j < cshape.size(); j++) {
                cshape[j][i] = transposed_cshapes[j][i];
            }
        }
    };

    if (shapes.empty()) {
        return;
    }

    if (input_transpose.empty()) {
        return;
    }

    for (size_t i = 0; i < input_transpose.size(); i++) {
        transpose_pshape(shapes[i], input_transpose[i]);
    }
}

void ScaledAttnLayerGPUTest::generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) {
    const auto& model_inputs = function->inputs();
    inputs.clear();
    std::vector<ov::Shape> shapes(3);
    {
        // Generate QKV
        for (int i = 0; i < 3; ++i) {
            shapes[i] = targetInputStaticShapes[i];
            ov::test::utils::InputGenerateData data(0, 8, 32);
            const auto elem_type = model_inputs[i].get_element_type();
            ov::Tensor data_tensor = ov::test::utils::create_and_fill_tensor(elem_type, shapes[i], data);
            inputs.insert({model_inputs[i].get_node_shared_ptr(), data_tensor});
        }
    }
    ov::test::utils::InputGenerateData attn_data(-1.0f, 2, 1);
    ov::test::utils::InputGenerateData scale_data(0.1f, 1, 10);
    if (!has_attn && has_scale) {
        shapes.push_back(ov::Shape{});
        ov::Tensor attn_tensor = ov::test::utils::create_and_fill_tensor(model_inputs[3].get_element_type(), shapes[3], attn_data);
        inputs.insert({model_inputs[3].get_node_shared_ptr(), attn_tensor});
        if (!is_scale_const) {
            shapes.push_back(ov::Shape{1});
            ov::Tensor scale_tensor = ov::test::utils::create_and_fill_tensor(model_inputs[4].get_element_type(), shapes[4], scale_data);
            inputs.insert({model_inputs[4].get_node_shared_ptr(), scale_tensor});
        }
    } else {
        int idx = 3;
        if (has_attn && !is_attn_const) {
            shapes.push_back(targetInputStaticShapes[3]);
            ov::Tensor attn_tensor = ov::test::utils::create_and_fill_tensor(model_inputs[idx].get_element_type(), shapes[idx], attn_data);
            inputs.insert({model_inputs[idx].get_node_shared_ptr(), attn_tensor});
            idx++;
        }
        if (has_scale && !is_scale_const) {
            shapes.push_back(ov::Shape{1});
            ov::Tensor scale_tensor = ov::test::utils::create_and_fill_tensor(model_inputs[idx].get_element_type(), shapes[idx], scale_data);
            inputs.insert({model_inputs[idx].get_node_shared_ptr(), scale_tensor});
        }
    }
}

TEST_P(ScaledAttnLayerGPUTest, CompareWithRefs) {
    run();
}
const std::vector<std::vector<InputShape>> dynamic_shapes_3D {
    {
        // q shape
        {ov::test::InputShape{ov::PartialShape{-1, -1, 80},
            {ov::Shape{16, 128, 80}, ov::Shape{16, 1, 80}, ov::Shape{2, 10, 80}}}
        },
        // k shape
        {ov::test::InputShape{ov::PartialShape{-1, -1, 80},
            {ov::Shape{16, 128, 80}, ov::Shape{16, 1, 80}, ov::Shape{2, 10, 80}}}
        },
        // v shape
        {ov::test::InputShape{ov::PartialShape{-1, -1, 80},
            {ov::Shape{16, 128, 80}, ov::Shape{16, 1, 80}, ov::Shape{2, 10, 80}}}
        },
        // attn shape
        {ov::test::InputShape{ov::PartialShape{-1, -1, -1},
            {ov::Shape{1, 128, 128}, ov::Shape{1, 1, 1}, ov::Shape{1, 10, 10}}}
        },
    },
};

const std::vector<std::vector<int64_t>> disable_transpose{};
const std::vector<std::vector<int64_t>> transpose_all_3D{{1, 0, 2}, {1, 0, 2}, {1, 0, 2}};
const auto dynamic_shape_params_3D = testing::Combine(testing::Values(ov::element::f16 /*, ov::element::f32 */),
                                                      testing::ValuesIn(dynamic_shapes_3D),
                                                      testing::Values(false),
                                                      testing::Values(true, false),
                                                      testing::Values(false),
                                                      testing::Values(true, false),
                                                      testing::Values(false),
                                                      testing::ValuesIn({disable_transpose, transpose_all_3D}),
                                                      testing::Values(false));

INSTANTIATE_TEST_SUITE_P(smoke_ScaledAttnDynamic3D_GPU,
                         ScaledAttnLayerGPUTest,
                         dynamic_shape_params_3D,
                         ScaledAttnLayerGPUTest::getTestCaseName);

const std::vector<std::vector<InputShape>> static_shapes_3D{
    // static shapes
    {
        // q shape
        {ov::test::InputShape{ov::PartialShape{16, 128, 80},
            {ov::Shape{16, 128, 80}}}
        },
        // k shape
        {ov::test::InputShape{ov::PartialShape{16, 128, 80},
            {ov::Shape{16, 128, 80}}}
        },
        // v shape
        {ov::test::InputShape{ov::PartialShape{16, 128, 80},
            {ov::Shape{16, 128, 80}}}
        },
        // attn shape: [B, 128, -128, L0+L1]
        {ov::test::InputShape{ov::PartialShape{128, 128},
            {ov::Shape{128, 128}}}
        },
    },
};

const auto static_shape_params_3D = testing::Combine(testing::Values(ov::element::f16),
                                                  testing::ValuesIn(static_shapes_3D),
                                                  testing::Values(true, false),
                                                  testing::Values(true, false),
                                                  testing::Values(true, false),
                                                  testing::Values(true, false),
                                                  testing::Values(true, false),
                                                  testing::ValuesIn({disable_transpose, transpose_all_3D}),
                                                  testing::Values(false));

INSTANTIATE_TEST_SUITE_P(smoke_ScaledAttnStatic3D_GPU,
                         ScaledAttnLayerGPUTest,
                         static_shape_params_3D,
                         ScaledAttnLayerGPUTest::getTestCaseName);


const std::vector<std::vector<InputShape>> static_shapes_4D{
    // static shapes
    {
        // q shape
        {ov::test::InputShape{ov::PartialShape{1, 16, 128, 80},
            {ov::Shape{1, 16, 128, 80}}}
        },
        // k shape
        {ov::test::InputShape{ov::PartialShape{1, 16, 128, 80},
            {ov::Shape{1, 16, 128, 80}}}
        },
        // v shape
        {ov::test::InputShape{ov::PartialShape{1, 16, 128, 80},
            {ov::Shape{1, 16, 128, 80}}}
        },
        // attn shape: [B, 128, -128, L0+L1]
        {ov::test::InputShape{ov::PartialShape{128, 128},
            {ov::Shape{128, 128}}}
        },
    },
};

const auto static_shape_params_4D_sink = testing::Combine(testing::Values(ov::element::f16),
                                                  testing::ValuesIn(static_shapes_4D),
                                                  testing::Values(false),
                                                  testing::Values(true),
                                                  testing::Values(false),
                                                  testing::Values(true),
                                                  testing::Values(false),
                                                  testing::ValuesIn({disable_transpose}),
                                                  testing::Values(true));

INSTANTIATE_TEST_SUITE_P(smoke_sink_ScaledAttnStatic4D_GPU,
                         ScaledAttnLayerGPUTest,
                         static_shape_params_4D_sink,
                         ScaledAttnLayerGPUTest::getTestCaseName);

const std::vector<std::vector<InputShape>> dynamic_shapes_4D {
    // normal case, shapes of q,k,v are same
    {
        // q shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 128},
            {ov::Shape{1, 8, 100, 128}, ov::Shape{1, 8, 1, 128}, ov::Shape{2, 8, 10, 128}}}
        },
        // k shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 128},
            {ov::Shape{1, 8, 100, 128}, ov::Shape{1, 8, 1, 128}, ov::Shape{2, 8, 10, 128}}}
        },
        // v shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 128},
            {ov::Shape{1, 8, 100, 128}, ov::Shape{1, 8, 1, 128}, ov::Shape{2, 8, 10, 128}}}
        },
        // attn shape: [B, 1, -1, L0+L1]
        {ov::test::InputShape{ov::PartialShape{-1, 1, -1, -1},
            {ov::Shape{1, 1, 100, 100}, ov::Shape{1, 1, 1, 1}, ov::Shape{2, 1, 10, 10}}}
        },
    },
    {
        // q shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 64},
            {ov::Shape{1, 8, 100, 64}, ov::Shape{1, 8, 1, 64}, ov::Shape{2, 8, 10, 64}}}
        },
        // k shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 64},
            {ov::Shape{1, 8, 100, 64}, ov::Shape{1, 8, 1, 64}, ov::Shape{2, 8, 10, 64}}}
        },
        // v shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 64},
            {ov::Shape{1, 8, 100, 64}, ov::Shape{1, 8, 1, 64}, ov::Shape{2, 8, 10, 64}}}
        },
        // attn shape: [B, 1, -1, L0+L1]
        {ov::test::InputShape{ov::PartialShape{-1, 1, -1, -1},
            {ov::Shape{1, 1, 100, 100}, ov::Shape{1, 1, 1, 1}, ov::Shape{2, 1, 10, 10}}}
        },
    },
    {
        // q shape
        {ov::test::InputShape{ov::PartialShape{-1, 5, -1, 128},
            {ov::Shape{2, 5, 100, 128}, ov::Shape{2, 5, 1, 128}, ov::Shape{2, 5, 387, 128}}}
        },
        // k shape
        {ov::test::InputShape{ov::PartialShape{-1, 5, -1, 128},
            {ov::Shape{2, 5, 100, 128}, ov::Shape{2, 5, 1, 128}, ov::Shape{2, 5, 387, 128}}}
        },
        // v shape
        {ov::test::InputShape{ov::PartialShape{-1, 5, -1, 128},
            {ov::Shape{2, 5, 100, 128}, ov::Shape{2, 5, 1, 128}, ov::Shape{2, 5, 387, 128}}}
        },
        // attn shape: [B, 1, -1, L0+L1]
        {ov::test::InputShape{ov::PartialShape{-1, 1, -1, -1},
            {ov::Shape{1, 1, 100, 100}, ov::Shape{1, 1, 1, 1}, ov::Shape{2, 1, 387, 387}}}
        },
    },
    // heads number of kv is 1, attn mask: [B, H, L1, L0+L1]
    {
        // q shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 128},
            {ov::Shape{1, 8, 100, 128}, ov::Shape{1, 8, 1, 128}, ov::Shape{2, 8, 10, 128}}}
        },
        // k shape
        {ov::test::InputShape{ov::PartialShape{-1, 1, -1, 128},
            {ov::Shape{1, 1, 100, 128}, ov::Shape{1, 1, 1, 128}, ov::Shape{2, 1, 10, 128}}}
        },
        // v shape
        {ov::test::InputShape{ov::PartialShape{-1, 1, -1, 128},
            {ov::Shape{1, 1, 100, 128}, ov::Shape{1, 1, 1, 128}, ov::Shape{2, 1, 10, 128}}}
        },
        // attn shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, -1},
            {ov::Shape{1, 8, 100, 100}, ov::Shape{1, 8, 1, 1}, ov::Shape{2, 8, 10, 10}}}
        },
    },
    // heads number of qkv is 1, attn mask: [B, H, L1, L0+L1]
    {
        // q shape
        {ov::test::InputShape{ov::PartialShape{-1, 1, -1, 80},
            {ov::Shape{16, 1, 128, 80}, ov::Shape{16, 1, 1, 80}, ov::Shape{2, 1, 10, 80}}}
        },
        // k shape
        {ov::test::InputShape{ov::PartialShape{-1, 1, -1, 80},
            {ov::Shape{16, 1, 128, 80}, ov::Shape{16, 1, 1, 80}, ov::Shape{2, 1, 10, 80}}}
        },
        // v shape
        {ov::test::InputShape{ov::PartialShape{-1, 1, -1, 80},
            {ov::Shape{16, 1, 128, 80}, ov::Shape{16, 1, 1, 80}, ov::Shape{2, 1, 10, 80}}}
        },
        // attn shape
        {ov::test::InputShape{ov::PartialShape{-1, 1, -1, -1},
            {ov::Shape{1, 1, 128, 128}, ov::Shape{1, 1, 1, 1}, ov::Shape{2, 1, 10, 10}}}
        },
    },
    // large head size
    {
        // q shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 256},
            {ov::Shape{1, 8, 7, 256}, ov::Shape{1, 8, 1, 256}, ov::Shape{2, 8, 10, 256}}}
        },
        // k shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 256},
            {ov::Shape{1, 8, 7, 256}, ov::Shape{1, 8, 1, 256}, ov::Shape{2, 8, 10, 256}}}
        },
        // v shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 256},
            {ov::Shape{1, 8, 7, 256}, ov::Shape{1, 8, 1, 256}, ov::Shape{2, 8, 10, 256}}}
        },
        // attn shape: [B, 1, -1, L0+L1]
        {ov::test::InputShape{ov::PartialShape{-1, 1, -1, -1},
            {ov::Shape{1, 1, 7, 7}, ov::Shape{1, 1, 1, 1}, ov::Shape{2, 1, 10, 10}}}
        },
    },
    {
        // q shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 512}, {ov::Shape{1, 8, 7, 512}, ov::Shape{1, 8, 1, 512}, ov::Shape{2, 8, 10, 512}}}},
        // k shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 512}, {ov::Shape{1, 8, 7, 512}, ov::Shape{1, 8, 1, 512}, ov::Shape{2, 8, 10, 512}}}},
        // v shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 512}, {ov::Shape{1, 8, 7, 512}, ov::Shape{1, 8, 1, 512}, ov::Shape{2, 8, 10, 512}}}},
        // attn shape: [B, 1, -1, L0+L1]
        {ov::test::InputShape{ov::PartialShape{-1, 1, -1, -1}, {ov::Shape{1, 1, 7, 7}, ov::Shape{1, 1, 1, 1}, ov::Shape{2, 1, 10, 10}}}},
    },
    {
        // q shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 486}, {ov::Shape{1, 8, 7, 486}, ov::Shape{1, 8, 1, 486}, ov::Shape{2, 8, 10, 486}}}},
        // k shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 486}, {ov::Shape{1, 8, 7, 486}, ov::Shape{1, 8, 1, 486}, ov::Shape{2, 8, 10, 486}}}},
        // v shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 486}, {ov::Shape{1, 8, 7, 486}, ov::Shape{1, 8, 1, 486}, ov::Shape{2, 8, 10, 486}}}},
        // attn shape: [B, 1, -1, L0+L1]
        {ov::test::InputShape{ov::PartialShape{-1, 1, -1, -1}, {ov::Shape{1, 1, 7, 7}, ov::Shape{1, 1, 1, 1}, ov::Shape{2, 1, 10, 10}}}},
    },
    // head size not aligned to 16
    {
        // q shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 72},
            {ov::Shape{1, 8, 100, 72}, ov::Shape{1, 8, 32, 72}, ov::Shape{1, 8, 1, 72}}}
        },
        // k shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 72},
            {ov::Shape{1, 8, 100, 72}, ov::Shape{1, 8, 32, 72}, ov::Shape{1, 8, 1, 72}}}
        },
        // v shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 72},
            {ov::Shape{1, 8, 100, 72}, ov::Shape{1, 8, 32, 72}, ov::Shape{1, 8, 1, 72}}}
        },
        // attn shape: [B, 1, -1, L0+L1]
        {ov::test::InputShape{ov::PartialShape{-1, 1, -1, -1},
            {ov::Shape{1, 1, 100, 100}, ov::Shape{1, 1, 32, 32}, ov::Shape{1, 1, 1, 1}}}
        },
    },
    // different head size
    {
        // q shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 128},
            {ov::Shape{1, 8, 100, 128}, ov::Shape{1, 8, 1, 128}, ov::Shape{2, 8, 10, 128}}}
        },
        // k shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 128},
            {ov::Shape{1, 8, 100, 128}, ov::Shape{1, 8, 1, 128}, ov::Shape{2, 8, 10, 128}}}
        },
        // v shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 64},
            {ov::Shape{1, 8, 100, 64}, ov::Shape{1, 8, 1, 64}, ov::Shape{2, 8, 10, 64}}}
        },
        // attn shape: [B, 1, -1, L0+L1]
        {ov::test::InputShape{ov::PartialShape{-1, 1, -1, -1},
            {ov::Shape{1, 1, 100, 100}, ov::Shape{1, 1, 1, 1}, ov::Shape{2, 1, 10, 10}}}
        },
    },
    {
        // q shape
        {ov::test::InputShape{ov::PartialShape{-1, 5, -1, 128},
            {ov::Shape{2, 5, 100, 128}, ov::Shape{2, 5, 1, 128}, ov::Shape{2, 5, 387, 128}}}
        },
        // k shape
        {ov::test::InputShape{ov::PartialShape{-1, 5, -1, 128},
            {ov::Shape{2, 5, 100, 128}, ov::Shape{2, 5, 1, 128}, ov::Shape{2, 5, 387, 128}}}
        },
        // v shape
        {ov::test::InputShape{ov::PartialShape{-1, 5, -1, 32},
            {ov::Shape{2, 5, 100, 32}, ov::Shape{2, 5, 1, 32}, ov::Shape{2, 5, 387, 32}}}
        },
        // attn shape: [B, 1, -1, L0+L1]
        {ov::test::InputShape{ov::PartialShape{-1, 1, -1, -1},
            {ov::Shape{1, 1, 100, 100}, ov::Shape{1, 1, 1, 1}, ov::Shape{2, 1, 387, 387}}}
        },
    },
    {
        // q shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 64},
            {ov::Shape{1, 8, 100, 64}, ov::Shape{1, 8, 1, 64}, ov::Shape{2, 8, 10, 64}}}
        },
        // k shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 64},
            {ov::Shape{1, 8, 100, 64}, ov::Shape{1, 8, 1, 64}, ov::Shape{2, 8, 10, 64}}}
        },
        // v shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 96},
            {ov::Shape{1, 8, 100, 96}, ov::Shape{1, 8, 1, 96}, ov::Shape{2, 8, 10, 96}}}
        },
        // attn shape: [B, 1, -1, L0+L1]
        {ov::test::InputShape{ov::PartialShape{-1, 1, -1, -1},
            {ov::Shape{1, 1, 100, 100}, ov::Shape{1, 1, 1, 1}, ov::Shape{2, 1, 10, 10}}}
        },
    },
    // single token
    {
        // q shape
        {ov::test::InputShape{ov::PartialShape{-1, 20, -1, 64},
            {ov::Shape{1, 20, 1, 64}, ov::Shape{1, 20, 1, 64}, ov::Shape{2, 20, 1, 64}}}
        },
        // k shape
        {ov::test::InputShape{ov::PartialShape{-1, 20, -1, 64},
            {ov::Shape{1, 20, 2, 64}, ov::Shape{1, 20, 10, 64}, ov::Shape{2, 20, 2, 64}}}
        },
        // v shape
        {ov::test::InputShape{ov::PartialShape{-1, 20, -1, 64},
            {ov::Shape{1, 20, 2, 64}, ov::Shape{1, 20, 10, 64}, ov::Shape{2, 20, 2, 64}}}
        },
        // attn shape: [B, 1, -1, L0+L1]
        {ov::test::InputShape{ov::PartialShape{-1, 1, -1, -1},
            {ov::Shape{1, 1, 1, 2}, ov::Shape{1, 1, 1, 10}, ov::Shape{2, 1, 1, 2}}}
        },
    },
    // 4D inputs, 2D mask
    {
        // q shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 64},
            {ov::Shape{1, 8, 245, 64}, ov::Shape{1, 8, 1, 64}, ov::Shape{2, 8, 10, 64}}}
        },
        // k shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 64},
            {ov::Shape{1, 8, 245, 64}, ov::Shape{1, 8, 1, 64}, ov::Shape{2, 8, 10, 64}}}
        },
        // v shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 64},
            {ov::Shape{1, 8, 245, 64}, ov::Shape{1, 8, 1, 64}, ov::Shape{2, 8, 10, 64}}}
        },
        // attn shape: [B, 1, -1, L0+L1]
        {ov::test::InputShape{ov::PartialShape{-1, -1},
            {ov::Shape{245, 245}, ov::Shape{1, 1}, ov::Shape{10, 10}}}
        },
    },
    {
        // q shape
        {ov::test::InputShape{ov::PartialShape{-1, 10, -1, 64},
            {ov::Shape{1, 10, 77, 64}}}
        },
        // k shape
        {ov::test::InputShape{ov::PartialShape{-1, 10, -1, 64},
            {ov::Shape{1, 10, 77, 64}}}
        },
        // v shape
        {ov::test::InputShape{ov::PartialShape{-1, 10, -1, 64},
            {ov::Shape{1, 10, 77, 64}}}
        },
        // attn shape: [B, 1, -1, L0+L1]
        {ov::test::InputShape{ov::PartialShape{77, 77},
            {ov::Shape{77, 77}}}
        },
    }
};

const std::vector<std::vector<int64_t>> transpose_value{{0, 1, 2, 3}, {0, 1, 2, 3}, {0, 2, 1, 3}};
const std::vector<std::vector<int64_t>> transpose_all_4D{{0, 2, 1, 3}, {0, 2, 1, 3}, {0, 2, 1, 3}};

const auto dynamic_shape_params_4D = [](const std::vector<ov::element::Type>& types,
                                        const std::vector<std::vector<InputShape>>& shapes) {
    return testing::Combine(testing::ValuesIn(types),
                            testing::ValuesIn(shapes),
                            testing::Values(true, false),
                            testing::Values(true, false),
                            testing::Values(true, false),
                            testing::Values(true, false),
                            testing::Values(true, false),
                            testing::ValuesIn({disable_transpose, transpose_value}),
                            testing::Values(false));
};

// Indices in dynamic_shapes_4D of the shape sets which are slow or similar to other ones: they run in the nightly job only.
const std::vector<size_t> nightly_only_shapes_4D_ids = {4, 6, 7, 9, 10, 11};

const auto split_shapes_4D = [] {
    std::pair<std::vector<std::vector<InputShape>>, std::vector<std::vector<InputShape>>> smoke_and_nightly;
    for (size_t i = 0; i < dynamic_shapes_4D.size(); i++) {
        const bool nightly_only = std::find(nightly_only_shapes_4D_ids.begin(), nightly_only_shapes_4D_ids.end(), i) !=
                                  nightly_only_shapes_4D_ids.end();
        (nightly_only ? smoke_and_nightly.second : smoke_and_nightly.first).push_back(dynamic_shapes_4D[i]);
    }
    return smoke_and_nightly;
}();

INSTANTIATE_TEST_SUITE_P(smoke_ScaledAttnDynamic4D_GPU,
                         ScaledAttnLayerGPUTest,
                         dynamic_shape_params_4D({ov::element::f16}, split_shapes_4D.first),
                         ScaledAttnLayerGPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(ScaledAttnDynamic4D_bf16_GPU,
                         ScaledAttnLayerGPUTest,
                         dynamic_shape_params_4D({ov::element::bf16}, dynamic_shapes_4D),
                         ScaledAttnLayerGPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(ScaledAttnDynamic4D_extra_shapes_GPU,
                         ScaledAttnLayerGPUTest,
                         dynamic_shape_params_4D({ov::element::f16}, split_shapes_4D.second),
                         ScaledAttnLayerGPUTest::getTestCaseName);


const std::vector<std::vector<InputShape>> dynamic_shapes_4D_sink {
    // normal case, shapes of q,k,v are same
    {
        // q shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 128},
            {ov::Shape{1, 8, 100, 128}, ov::Shape{1, 8, 1, 128}, ov::Shape{2, 8, 10, 128}}}
        },
        // k shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 128},
            {ov::Shape{1, 8, 100, 128}, ov::Shape{1, 8, 1, 128}, ov::Shape{2, 8, 10, 128}}}
        },
        // v shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 128},
            {ov::Shape{1, 8, 100, 128}, ov::Shape{1, 8, 1, 128}, ov::Shape{2, 8, 10, 128}}}
        },
        // attn shape: [B, 1, -1, L0+L1]
        {ov::test::InputShape{ov::PartialShape{-1, 1, -1, -1},
            {ov::Shape{1, 1, 100, 100}, ov::Shape{1, 1, 1, 1}, ov::Shape{2, 1, 10, 10}}}
        },
    },
    {
        // q shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 64},
            {ov::Shape{1, 8, 100, 64}, ov::Shape{1, 8, 1, 64}, ov::Shape{2, 8, 10, 64}}}
        },
        // k shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 64},
            {ov::Shape{1, 8, 100, 64}, ov::Shape{1, 8, 1, 64}, ov::Shape{2, 8, 10, 64}}}
        },
        // v shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 64},
            {ov::Shape{1, 8, 100, 64}, ov::Shape{1, 8, 1, 64}, ov::Shape{2, 8, 10, 64}}}
        },
        // attn shape: [B, 1, -1, L0+L1]
        {ov::test::InputShape{ov::PartialShape{-1, 1, -1, -1},
            {ov::Shape{1, 1, 100, 100}, ov::Shape{1, 1, 1, 1}, ov::Shape{2, 1, 10, 10}}}
        },
    },
    {
        // q shape
        {ov::test::InputShape{ov::PartialShape{-1, 5, -1, 128},
            {ov::Shape{2, 5, 100, 128}, ov::Shape{2, 5, 1, 128}, ov::Shape{2, 5, 387, 128}}}
        },
        // k shape
        {ov::test::InputShape{ov::PartialShape{-1, 5, -1, 128},
            {ov::Shape{2, 5, 100, 128}, ov::Shape{2, 5, 1, 128}, ov::Shape{2, 5, 387, 128}}}
        },
        // v shape
        {ov::test::InputShape{ov::PartialShape{-1, 5, -1, 128},
            {ov::Shape{2, 5, 100, 128}, ov::Shape{2, 5, 1, 128}, ov::Shape{2, 5, 387, 128}}}
        },
        // attn shape: [B, 1, -1, L0+L1]
        {ov::test::InputShape{ov::PartialShape{-1, 1, -1, -1},
            {ov::Shape{1, 1, 100, 100}, ov::Shape{1, 1, 1, 1}, ov::Shape{2, 1, 387, 387}}}
        },
    },
    // heads number of kv is 1, attn mask: [B, H, L1, L0+L1]
    {
        // q shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 128},
            {ov::Shape{1, 8, 100, 128}, ov::Shape{1, 8, 1, 128}, ov::Shape{2, 8, 10, 128}}}
        },
        // k shape
        {ov::test::InputShape{ov::PartialShape{-1, 1, -1, 128},
            {ov::Shape{1, 1, 100, 128}, ov::Shape{1, 1, 1, 128}, ov::Shape{2, 1, 10, 128}}}
        },
        // v shape
        {ov::test::InputShape{ov::PartialShape{-1, 1, -1, 128},
            {ov::Shape{1, 1, 100, 128}, ov::Shape{1, 1, 1, 128}, ov::Shape{2, 1, 10, 128}}}
        },
        // attn shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, -1},
            {ov::Shape{1, 8, 100, 100}, ov::Shape{1, 8, 1, 1}, ov::Shape{2, 8, 10, 10}}}
        },
    },
    // 4D inputs, 2D mask
    {
        // q shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 64},
            {ov::Shape{1, 8, 245, 64}, ov::Shape{1, 8, 1, 64}, ov::Shape{2, 8, 387, 64}}}
        },
        // k shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 64},
            {ov::Shape{1, 8, 245, 64}, ov::Shape{1, 8, 1, 64}, ov::Shape{2, 8, 387, 64}}}
        },
        // v shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 64},
            {ov::Shape{1, 8, 245, 64}, ov::Shape{1, 8, 1, 64}, ov::Shape{2, 8, 387, 64}}}
        },
        // attn shape: [B, 1, -1, L0+L1]
        {ov::test::InputShape{ov::PartialShape{-1, -1},
            {ov::Shape{245, 245}, ov::Shape{1, 1}, ov::Shape{387, 387}}}
        },
    },
    {
        // q shape
        {ov::test::InputShape{ov::PartialShape{-1, 10, -1, 64},
            {ov::Shape{1, 10, 77, 64}}}
        },
        // k shape
        {ov::test::InputShape{ov::PartialShape{-1, 10, -1, 64},
            {ov::Shape{1, 10, 77, 64}}}
        },
        // v shape
        {ov::test::InputShape{ov::PartialShape{-1, 10, -1, 64},
            {ov::Shape{1, 10, 77, 64}}}
        },
        // attn shape: [B, 1, -1, L0+L1]
        {ov::test::InputShape{ov::PartialShape{77, 77},
            {ov::Shape{77, 77}}}
        },
    }
};


const auto dynamic_shape_params_4D_sink = testing::Combine(testing::Values(ov::element::f16 /*, ov::element::f32 */),
                                                   testing::ValuesIn(dynamic_shapes_4D_sink),
                                                   testing::Values(false),
                                                   testing::Values(false),
                                                   testing::Values(true),
                                                   testing::Values(false),
                                                   testing::Values(true),
                                                   testing::ValuesIn({disable_transpose}),
                                                   testing::Values(true));

INSTANTIATE_TEST_SUITE_P(smoke_sink_ScaledAttnDynamic4D_GPU,
                         ScaledAttnLayerGPUTest,
                         dynamic_shape_params_4D_sink,
                         ScaledAttnLayerGPUTest::getTestCaseName);


const std::vector<std::vector<InputShape>> static_shapes{
    // static shapes
    {
        // q shape
        {ov::test::InputShape{ov::PartialShape{1, 8, 100, 128},
            {ov::Shape{1, 8, 100, 128}}}
        },
        // k shape
        {ov::test::InputShape{ov::PartialShape{1, 8, 100, 128},
            {ov::Shape{1, 8, 100, 128}}}
        },
        // v shape
        {ov::test::InputShape{ov::PartialShape{1, 8, 100, 128},
            {ov::Shape{1, 8, 100, 128}}}
        },
        // attn shape: [B, 1, -1, L0+L1]
        {ov::test::InputShape{ov::PartialShape{1, 1, 100, 100},
            {ov::Shape{1, 1, 100, 100}}}
        },
    },
    {
        // q shape
        {ov::test::InputShape{ov::PartialShape{1, 8, 64, 128},
            {ov::Shape{1, 8, 64, 128}}}
        },
        // k shape
        {ov::test::InputShape{ov::PartialShape{1, 8, 13, 128},
            {ov::Shape{1, 8, 13, 128}}}
        },
        // v shape
        {ov::test::InputShape{ov::PartialShape{1, 8, 13, 128},
            {ov::Shape{1, 8, 13, 128}}}
        },
        // attn shape: [B, 1, -1, L0+L1]
        {ov::test::InputShape{ov::PartialShape{1, 1, 64, 13},
            {ov::Shape{1, 1, 64, 13}}}
        },
    },
    {
        // q shape
        {ov::test::InputShape{ov::PartialShape{1, 8, 100, 72},
            {ov::Shape{1, 8, 100, 72}}}
        },
        // k shape
        {ov::test::InputShape{ov::PartialShape{1, 8, 100, 72},
            {ov::Shape{1, 8, 100, 72}}}
        },
        // v shape
        {ov::test::InputShape{ov::PartialShape{1, 8, 100, 72},
            {ov::Shape{1, 8, 100, 72}}}
        },
        // attn shape: [B, 1, -1, L0+L1]
        {ov::test::InputShape{ov::PartialShape{1, 1, 100, 100},
            {ov::Shape{1, 1, 100, 100}}}
        },
    },
    {
        // q shape
        {ov::test::InputShape{ov::PartialShape{1, 8, 1, 72},
            {ov::Shape{1, 8, 1, 72}}}
        },
        // k shape
        {ov::test::InputShape{ov::PartialShape{1, 8, 100, 72},
            {ov::Shape{1, 8, 100, 72}}}
        },
        // v shape
        {ov::test::InputShape{ov::PartialShape{1, 8, 100, 72},
            {ov::Shape{1, 8, 100, 72}}}
        },
        // attn shape: [B, 1, -1, L0+L1]
        {ov::test::InputShape{ov::PartialShape{1, 1, 1, 100},
            {ov::Shape{1, 1, 1, 100}}}
        },
    },
    {
        // q shape
        {ov::test::InputShape{ov::PartialShape{1, 10, 77, 64},
            {ov::Shape{1, 10, 77, 64}}}
        },
        // k shape
        {ov::test::InputShape{ov::PartialShape{1, 10, 77, 64},
            {ov::Shape{1, 10, 77, 64}}}
        },
        // v shape
        {ov::test::InputShape{ov::PartialShape{1, 10, 77, 64},
            {ov::Shape{1, 10, 77, 64}}}
        },
        // attn shape: [B, 1, -1, L0+L1]
        {ov::test::InputShape{ov::PartialShape{77, 77},
            {ov::Shape{77, 77}}}
        },
    },
    {
        // one query, unaligned k head != v head: no sdpa_ocl stage, so the static
        // single-token SDPA must fall back to the sdpa_opt multi-tokens kernel, whose S*V tail
        // (100 keys) must keep all V dims when only K is unaligned
        // q shape
        {ov::test::InputShape{ov::PartialShape{1, 8, 1, 72},
            {ov::Shape{1, 8, 1, 72}}}
        },
        // k shape
        {ov::test::InputShape{ov::PartialShape{1, 8, 100, 72},
            {ov::Shape{1, 8, 100, 72}}}
        },
        // v shape
        {ov::test::InputShape{ov::PartialShape{1, 8, 100, 64},
            {ov::Shape{1, 8, 100, 64}}}
        },
        // attn shape: [B, 1, -1, L0+L1]
        {ov::test::InputShape{ov::PartialShape{1, 1, 1, 100},
            {ov::Shape{1, 1, 1, 100}}}
        },
    },
};

const auto static_shape_params = testing::Combine(testing::Values(ov::element::f16, ov::element::bf16),
                                                  testing::ValuesIn(static_shapes),
                                                  testing::Values(true, false),
                                                  testing::Values(true, false),
                                                  testing::Values(false),
                                                  testing::Values(true, false),
                                                  testing::Values(false),
                                                  testing::ValuesIn({disable_transpose, transpose_all_4D}),
                                                  testing::Values(false));

INSTANTIATE_TEST_SUITE_P(smoke_ScaledAttnStatic_GPU,
                         ScaledAttnLayerGPUTest,
                         static_shape_params,
                         ScaledAttnLayerGPUTest::getTestCaseName);


// The graph and reference of ScaledAttnLayerGPUTest with Q/K/V in [-1, 1). The generator above draws them from
// [0, 8), which makes the softmax one-hot (the logits differ by hundreds), so a wrongly read runtime scale still
// picks the same key and cannot be seen. Here a scale that is off by a small factor changes the output.
//
// The resolution must not divide the head size (64): the generator is an LCG whose values repeat with period
// range * resolution when that is a power of two, so with 32 (period 64) every 64-element row of Q, K and V is the
// same sequence, all logits are equal, and the softmax ignores the scale. 31 gives a logit spread of ~14.
class ScaledAttnUnsaturatedGPUTest : public ScaledAttnLayerGPUTest {
protected:
    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        ScaledAttnLayerGPUTest::generate_inputs(targetInputStaticShapes);
        const auto& model_inputs = function->inputs();
        for (size_t i = 0; i < 3; ++i) {
            ov::test::utils::InputGenerateData data(-1, 2, 31, static_cast<int32_t>(i + 1));
            inputs[model_inputs[i].get_node_shared_ptr()] =
                ov::test::utils::create_and_fill_tensor(model_inputs[i].get_element_type(), targetInputStaticShapes[i], data);
        }
    }
};

TEST_P(ScaledAttnUnsaturatedGPUTest, CompareWithRefs) {
    run();
}

const std::vector<std::vector<InputShape>> unsaturated_shapes{
    // static: prefill-sized query
    {
        {ov::test::InputShape{ov::PartialShape{1, 8, 32, 64}, {ov::Shape{1, 8, 32, 64}}}},
        {ov::test::InputShape{ov::PartialShape{1, 8, 128, 64}, {ov::Shape{1, 8, 128, 64}}}},
        {ov::test::InputShape{ov::PartialShape{1, 8, 128, 64}, {ov::Shape{1, 8, 128, 64}}}},
        {ov::test::InputShape{ov::PartialShape{1, 1, 32, 128}, {ov::Shape{1, 1, 32, 128}}}},
    },
    // dynamic: a prefill-sized query, then a single token
    {
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 64}, {ov::Shape{1, 8, 100, 64}, ov::Shape{1, 8, 1, 64}}}},
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 64}, {ov::Shape{1, 8, 100, 64}, ov::Shape{1, 8, 1, 64}}}},
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 64}, {ov::Shape{1, 8, 100, 64}, ov::Shape{1, 8, 1, 64}}}},
        {ov::test::InputShape{ov::PartialShape{-1, 1, -1, -1}, {ov::Shape{1, 1, 100, 100}, ov::Shape{1, 1, 1, 1}}}},
    },
};

// A runtime scale in the model's own precision (f16 is the control), with and without a tensor mask.
INSTANTIATE_TEST_SUITE_P(smoke_ScaledAttnUnsaturatedRuntimeScale_GPU,
                         ScaledAttnUnsaturatedGPUTest,
                         testing::Combine(testing::Values(ov::element::f16, ov::element::bf16),
                                          testing::ValuesIn(unsaturated_shapes),
                                          testing::Values(false),
                                          testing::Values(true, false),
                                          testing::Values(false),
                                          testing::Values(true),
                                          testing::Values(false),
                                          testing::Values(disable_transpose),
                                          testing::Values(false)),
                         ScaledAttnLayerGPUTest::getTestCaseName);

} // namespace
