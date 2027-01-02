// Copyright (C) 2018-2027 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cstdlib>
#include <random>

#include "common_test_utils/ov_tensor_utils.hpp"
#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/coordinate_diff.hpp"
#include "openvino/core/strides.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/group_conv.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/softmax.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/opsets/opset13_decl.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"
#include "transformations/common_optimizations/sdpa_fusion.hpp"
#include "transformations/op_conversions/scaled_dot_product_attention_decomposition.hpp"
#include "intel_gpu/runtime/engine.hpp"
#include "openvino/runtime/intel_gpu/properties.hpp"
#include "openvino/op/scatter_update.hpp"
#include "openvino/op/variadic_split.hpp"

namespace {
enum class GQAMode {
    Default = 0,
    ConcatBasedBroadcast = 1,
    DirectBroadcast = 2,
};

// validate the batch axis padding of the DPAS SDPA kernel (sdpa_ocl on its lane).
class SDPA : virtual public ov::test::SubgraphBaseStaticTest,
             public testing::WithParamInterface<ov::element::Type> {
protected:
    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_GPU;
        {
            auto capabilities = core->get_property(ov::test::utils::DEVICE_GPU, ov::device::capabilities);
            if (std::find(capabilities.cbegin(), capabilities.cend(), ov::intel_gpu::capability::HW_MATMUL) == capabilities.cend())
                GTEST_SKIP();
        }
        auto inType = GetParam();  // Get data type from parameter
        if (inType == ov::element::bf16) {
            // Set GPU model input precision to BF16.
            configuration.insert(ov::hint::inference_precision(ov::element::bf16));
            // Convert bf16 to fp32 in the ref model for higher numerial precision.
            convert_precisions[ov::element::bf16] = ov::element::f32;
        }
        ov::Shape inputShape{3, 4, 8, 16};
        auto constant1 = ov::op::v0::Constant::create(ov::element::i32, {4}, {1, 4, 8, 16});
        auto constant2 = ov::op::v0::Constant::create(ov::element::i32, {4}, {1, 4, 8, 16});
        auto constant3 = ov::op::v0::Constant::create(ov::element::i32, {4}, {1, 4, 8, 16});
        auto input = std::make_shared<ov::op::v0::Parameter>(inType, inputShape);
        auto split_axis_op =
            std::make_shared<ov::op::v0::Constant>(ov::element::Type_t::i32, ov::Shape{}, std::vector<int64_t>{0});
        auto split = std::make_shared<ov::op::v1::Split>(input, split_axis_op, 3);

        auto reshape1 = std::make_shared<ov::op::v1::Reshape>(split->output(0), constant1, false);
        auto reshape2 = std::make_shared<ov::op::v1::Reshape>(split->output(1), constant2, false);
        auto reshape3 = std::make_shared<ov::op::v1::Reshape>(split->output(2), constant3, false);
        auto sdpa = std::make_shared<ov::opset13::ScaledDotProductAttention>(reshape1, reshape2, reshape3, false);
        sdpa->set_friendly_name("sdpa");

        auto output = std::make_shared<ov::op::v0::Result>(sdpa->output(0));
        function = std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{input}, "sdpa_model");

        functionRefs = function->clone();
        ov::pass::Manager manager;

        // Decompose ScaledDotProductAttention
        manager.register_pass<ov::pass::ScaledDotProductAttentionDecomposition>();
        manager.run_passes(functionRefs);

        // Set thresholds based on data type and sequence length
        bool has_long_seq = inputShape[2] >= 384 || inputShape[3] >= 128;
        if (inType == ov::element::f16) {
            abs_threshold = has_long_seq ? 0.025 : 0.005;
            rel_threshold = has_long_seq ? 0.025 : 0.005;
        } else if (inType == ov::element::bf16) {
            abs_threshold = has_long_seq ? 0.050 : 0.025;
            rel_threshold = has_long_seq ? 0.050 : 0.025;
        }
    }
};

// Instantiate parameterized tests for SDPA with different data types
INSTANTIATE_TEST_SUITE_P(
    smoke_SDPA_DataTypes,
    SDPA,
    ::testing::Values(
        ov::element::f16,
        ov::element::bf16
    ),
    [](const testing::TestParamInfo<ov::element::Type>& info) {
        return info.param.get_type_name();  // Test names: f16, bf16
    }
);

// Q/K/V as crop views of one fused QKV tensor, split on the HEAD axis, with a head size that is
// not a multiple of 64 and a full 2D [query x key] mask (16 heads x 72, mask [1,1,s,s]).
//
// Split on axis 2 of [b, s, 3H, D] makes each output an in-place view carrying padding on the head
// axis, so the per-head row pitch becomes (H + pad) * D rather than D: the padded layouts of the
// 2D-block-IO host gate (block2d_layout_fixup_ok in sdpa_ocl_utils.hpp). Nothing else in the suite
// builds a padded Q/K/V view at head_size % 64 != 0, so without this case that gate has no coverage.
//
// The Transpose([0,2,1,3]) is folded into the SDPA's transpose orders by TransposeSDPAFusion, which
// is what leaves the head axis INNER to the sequence axis in memory -- the arrangement that makes
// the padding multiply into the row pitch. A static shape here takes the same host-gate branch as
// dynamic (shape_info) padding.
//
// On the sdpa_ocl lane (paged_attention::sdpa_ocl_selected()) this covers sdpa_ocl; elsewhere the
// opt kernels run the same case.
class SDPASplitHeadsPaddedView : virtual public ov::test::SubgraphBaseStaticTest {
protected:
    static constexpr size_t batch = 1;
    static constexpr size_t seq_len = 256;   // 2 key tiles of 128, 8 query tiles of 32
    static constexpr size_t num_heads = 16;
    static constexpr size_t head_size = 72;  // 144 B row: % 16 == 0 but % 64 != 0

    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_GPU;
        {
            auto capabilities = core->get_property(ov::test::utils::DEVICE_GPU, ov::device::capabilities);
            if (std::find(capabilities.cbegin(), capabilities.cend(), ov::intel_gpu::capability::HW_MATMUL) == capabilities.cend())
                GTEST_SKIP();
        }
        inType = ov::element::f16;

        const auto qkv = std::make_shared<ov::op::v0::Parameter>(inType, ov::Shape{batch, seq_len, 3 * num_heads, head_size});
        const auto split_axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{2});
        const auto split = std::make_shared<ov::op::v1::Split>(qkv, split_axis, 3);

        // [b, s, H, D] -> [b, H, s, D]. One order constant per Transpose: TransposeSDPAMatcher takes an order with a single
        // consumer, and a shared one leaves three permutes that hand the SDPA dense Q/K/V.
        const auto order = [] {
            return ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, std::vector<int64_t>{0, 2, 1, 3});
        };
        const auto q = std::make_shared<ov::op::v1::Transpose>(split->output(0), order());
        const auto k = std::make_shared<ov::op::v1::Transpose>(split->output(1), order());
        const auto v = std::make_shared<ov::op::v1::Transpose>(split->output(2), order());

        // MSK_D2 > 1 && MSK_D3 > 1 -> the full 2D mask path (MASK_KIND 2).
        const auto mask = std::make_shared<ov::op::v0::Parameter>(inType, ov::Shape{1, 1, seq_len, seq_len});

        auto sdpa = std::make_shared<ov::opset13::ScaledDotProductAttention>(q, k, v, mask, false);
        sdpa->set_friendly_name("sdpa");

        auto output = std::make_shared<ov::op::v0::Result>(sdpa->output(0));
        function = std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{qkv, mask}, "sdpa_split_heads_padded_view");

        functionRefs = function->clone();
        ov::pass::Manager manager;
        manager.register_pass<ov::pass::ScaledDotProductAttentionDecomposition>();
        manager.run_passes(functionRefs);

        // Looser than the 8-token SDPA case above: this softmaxes over 256 keys in f16.
        abs_threshold = 0.02;
        rel_threshold = 0.02;
    }

    // Values in [-1, 1) keep the f16 softmax over 256 keys unsaturated, so the f16 reference has no near-ties to get wrong.
    // The resolution is not a power of two: range * resolution = 256 repeats the data every 256 elements, and a token pitch
    // that ignores the padding (16 * 72 instead of 48 * 72, 9 periods apart) would read the same values.
    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto& params = function->get_parameters();
        for (size_t i = 0; i < params.size(); ++i) {
            inputs.insert({params[i],
                           ov::test::utils::create_and_fill_tensor(inType,
                                                                  targetInputStaticShapes[i],
                                                                  ov::test::utils::InputGenerateData(-1, 2, 31, 1))});
        }
    }
};

TEST_F(SDPASplitHeadsPaddedView, smoke_Inference) {
    run();
}

// Validate that non-PA SDPA with f16/bf16 K/V inputs is not incorrectly blocked
// from using the DPAS kernel (sdpa_ocl) when KV_CACHE_PRECISION is globally set to u4.
// This simulates a Vision Encoder SDPA node running alongside a PA-based LLM
// that uses INT4 KV cache. The global config should not affect the Vision Encoder path.
class SDPAWithInt4KVCacheConfig : public SDPA {
protected:
    void SetUp() override {
        SDPA::SetUp();
        if (IsSkipped()) {
            return;
        }

        // Set INT4 KV cache precision config
        configuration.insert(ov::hint::kv_cache_precision(ov::element::u4));
    }
};

// Instantiate parameterized tests for SDPAWithInt4KVCacheConfig
INSTANTIATE_TEST_SUITE_P(
    smoke_SDPA_INT4Config_DataTypes,
    SDPAWithInt4KVCacheConfig,
    ::testing::Values(
        ov::element::f16,
        ov::element::bf16
    ),
    [](const testing::TestParamInfo<ov::element::Type>& info) {
        return info.param.get_type_name();  // Test names: f16, bf16
    }
);

class SDPAFusion : virtual public ov::test::SubgraphBaseStaticTest,
                   public testing::WithParamInterface<std::tuple<ov::element::Type,  // 0: data type
                                                                 ov::PartialShape,   // 1: query shape
                                                                 ov::Shape,          // 2: query reshape shape
                                                                 ov::PartialShape,   // 3: key shape
                                                                 ov::Shape,          // 4: key reshape shape
                                                                 ov::PartialShape,   // 5: value shape
                                                                 ov::Shape,          // 6: value reshape shape
                                                                 ov::PartialShape,   // 7: mask shape
                                                                 float,              // 8: scale value
                                                                 float,              // 9: abs_threshold
                                                                 float,              // 10 rel_threshold
                                                                 GQAMode>>           // 11: gqa_mode
{
protected:
    void create_model() {
        auto params = GetParam();
        targetDevice = ov::test::utils::DEVICE_GPU;
        inType = std::get<0>(params);
        if (inType == ov::element::bf16) {
            configuration.insert(ov::hint::inference_precision(ov::element::bf16));
        }
        bool reshape = false;

        const ov::PartialShape query_shape = std::get<1>(params);
        const ov::Shape query_reshape_shape = std::get<2>(params);
        const ov::PartialShape key_shape = std::get<3>(params);
        const ov::Shape key_reshape_shape = std::get<4>(params);
        const ov::PartialShape value_shape = std::get<5>(params);
        const ov::Shape value_reshape_shape = std::get<6>(params);
        const ov::PartialShape attention_mask_shape = std::get<7>(params);
        GQAMode gqa_mode = std::get<11>(params);

        const auto query = std::make_shared<ov::op::v0::Parameter>(inType, query_shape);
        std::shared_ptr<ov::op::v1::Reshape> query_reshaped;
        if (query_shape != query_reshape_shape) {
            const auto query_reshape_params = ov::op::v0::Constant::create(ov::element::i64,
                                                                           ov::Shape{query_reshape_shape.size()},
                                                                           query_reshape_shape);
            query_reshaped = std::make_shared<ov::op::v1::Reshape>(query, query_reshape_params, true);
            reshape = true;
        }

        const auto key = std::make_shared<ov::op::v0::Parameter>(inType, key_shape);
        std::shared_ptr<ov::op::v1::Reshape> key_reshaped;
        if (key_shape != key_reshape_shape) {
            const auto key_reshape_params =
                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{key_reshape_shape.size()}, key_reshape_shape);
            key_reshaped = std::make_shared<ov::op::v1::Reshape>(key, key_reshape_params, true);
            reshape = true;
        }

        const auto value = std::make_shared<ov::op::v0::Parameter>(inType, value_shape);
        std::shared_ptr<ov::op::v1::Reshape> value_reshaped;
        if (value_shape != value_reshape_shape) {
            const auto value_reshape_params = ov::op::v0::Constant::create(ov::element::i64,
                                                                           ov::Shape{value_reshape_shape.size()},
                                                                           value_reshape_shape);
            value_reshaped = std::make_shared<ov::op::v1::Reshape>(value, value_reshape_params, true);
            reshape = true;
        }

        std::shared_ptr<ov::Node> key_input = reshape ? std::static_pointer_cast<ov::Node>(key_reshaped) : std::static_pointer_cast<ov::Node>(key);
        std::shared_ptr<ov::Node> value_input = reshape ? std::static_pointer_cast<ov::Node>(value_reshaped) : std::static_pointer_cast<ov::Node>(value);

        ov::ParameterVector model_params = {query, key, value};

        if (gqa_mode == GQAMode::DirectBroadcast) {
            auto q_shape = query_shape.to_shape();              // [1, 8, 10, 256]
            auto k_shape = key_shape.to_shape();                // [1, 1, 10, 256]
            auto mask_shape = attention_mask_shape.to_shape();  // [10, 842]

            // Deduce past sequence length from the mask size
            size_t total_seq_len = mask_shape[1];                   // 842
            size_t current_seq_len = k_shape[2];                    // 10
            size_t past_seq_len = total_seq_len - current_seq_len;  // 832

            // Create past_key / past_value parameters dynamically
            ov::Shape past_shape = {k_shape[0], k_shape[1], past_seq_len, k_shape[3]};
            auto past_key = std::make_shared<ov::op::v0::Parameter>(inType, past_shape);
            auto past_value = std::make_shared<ov::op::v0::Parameter>(inType, past_shape);
            model_params.push_back(past_key);
            model_params.push_back(past_value);

            // 1. Concat
            auto concat_k = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{past_key, key_input}, 2);
            auto concat_v = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{past_value, value_input}, 2);

            // 2. Reshape to 5D -> [1, 1, 1, 842, 256]
            ov::Shape unsqueeze_shape = {q_shape[0], k_shape[1], 1, total_seq_len, k_shape[3]};
            auto reshape1_k_const = ov::op::v0::Constant::create(ov::element::i64, {unsqueeze_shape.size()}, unsqueeze_shape);
            auto reshape1_v_const = ov::op::v0::Constant::create(ov::element::i64, {unsqueeze_shape.size()}, unsqueeze_shape);
            auto reshape1_k = std::make_shared<ov::op::v1::Reshape>(concat_k, reshape1_k_const, true);
            auto reshape1_v = std::make_shared<ov::op::v1::Reshape>(concat_v, reshape1_v_const, true);

            // 3. Broadcast to match Query heads -> [1, 1, 8, 842, 256]
            ov::Shape broadcast_shape = {q_shape[0], k_shape[1], q_shape[1], total_seq_len, k_shape[3]};
            auto broadcast_k_const = ov::op::v0::Constant::create(ov::element::i64, {broadcast_shape.size()}, broadcast_shape);
            auto broadcast_v_const = ov::op::v0::Constant::create(ov::element::i64, {broadcast_shape.size()}, broadcast_shape);
            auto broadcast_k = std::make_shared<ov::op::v3::Broadcast>(reshape1_k, broadcast_k_const, ov::op::BroadcastType::BIDIRECTIONAL);
            auto broadcast_v = std::make_shared<ov::op::v3::Broadcast>(reshape1_v, broadcast_v_const, ov::op::BroadcastType::BIDIRECTIONAL);

            // 4. Reshape back to 4D -> [1, 8, 842, 256]
            ov::Shape reshape2_shape = {q_shape[0], q_shape[1], total_seq_len, k_shape[3]};
            auto reshape2_k_const = ov::op::v0::Constant::create(ov::element::i64, {reshape2_shape.size()}, reshape2_shape);
            auto reshape2_v_const = ov::op::v0::Constant::create(ov::element::i64, {reshape2_shape.size()}, reshape2_shape);
            key_input = std::make_shared<ov::op::v1::Reshape>(broadcast_k, reshape2_k_const, true);
            value_input = std::make_shared<ov::op::v1::Reshape>(broadcast_v, reshape2_v_const, true);
        } else if (gqa_mode == GQAMode::ConcatBasedBroadcast) {
            auto q_shape = query_shape.to_shape();
            auto k_shape = key_shape.to_shape();
            auto mask_shape = attention_mask_shape.to_shape();

            size_t total_seq_len = mask_shape[1] * 3;
            size_t current_seq_len = k_shape[2];
            size_t past_seq_len = total_seq_len - current_seq_len;

            ov::Shape kv_cache_shape = {k_shape[0], k_shape[1], total_seq_len, k_shape[3]};
            auto past_key = std::make_shared<ov::op::v0::Parameter>(inType, kv_cache_shape);
            auto past_value = std::make_shared<ov::op::v0::Parameter>(inType, kv_cache_shape);
            model_params.push_back(past_key);
            model_params.push_back(past_value);
            std::vector<int64_t> update_indices(current_seq_len);
            std::iota(update_indices.begin(), update_indices.end(), static_cast<int64_t>(past_seq_len));
            auto indices = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{current_seq_len}, update_indices);

            // in3: [1], axis=2 (sequence dimension)
            auto scatter_axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {2});

            auto scatter_k = std::make_shared<ov::op::v3::ScatterUpdate>(past_key, indices, key_input, scatter_axis);
            auto scatter_v = std::make_shared<ov::op::v3::ScatterUpdate>(past_value, indices, value_input, scatter_axis);
            // VariadicSplit signature:
            auto split_axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {2});
            // Deterministic lengths must sum to the split axis size (k_shape[1]).
            std::vector<int64_t> split_lengths_values = {static_cast<int64_t>(total_seq_len/3), static_cast<int64_t>(total_seq_len/3), static_cast<int64_t>(total_seq_len/3)};
            auto split_lengths = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, split_lengths_values);
            auto split_k = std::make_shared<ov::op::v1::VariadicSplit>(scatter_k, split_axis, split_lengths);
            auto split_v = std::make_shared<ov::op::v1::VariadicSplit>(scatter_v, split_axis, split_lengths);
            // Reshape 4D→5D
            std::vector<int64_t> reshape1_pattern = {static_cast<int64_t>(k_shape[0]),
                                                     static_cast<int64_t>(k_shape[1]),
                                                     1,
                                                     -1,
                                                     static_cast<int64_t>(k_shape[3])};
            auto reshape1_k_const = ov::op::v0::Constant::create(ov::element::i64, {reshape1_pattern.size()}, reshape1_pattern);
            auto reshape1_v_const = ov::op::v0::Constant::create(ov::element::i64, {reshape1_pattern.size()}, reshape1_pattern);
            auto reshape1_k = std::make_shared<ov::op::v1::Reshape>(split_k->output(0), reshape1_k_const, false);
            auto reshape1_v = std::make_shared<ov::op::v1::Reshape>(split_v->output(0), reshape1_v_const, false);

            size_t kv_num_head_factor = q_shape[1] / k_shape[1];
            ov::OutputVector concat_k_inputs(kv_num_head_factor, reshape1_k);
            ov::OutputVector concat_v_inputs(kv_num_head_factor, reshape1_v);
            auto concat_k = std::make_shared<ov::op::v0::Concat>(concat_k_inputs, 2);
            auto concat_v = std::make_shared<ov::op::v0::Concat>(concat_v_inputs, 2);

            std::vector<int64_t> reshape2_pattern = {static_cast<int64_t>(k_shape[0]), static_cast<int64_t>(q_shape[1]), -1, static_cast<int64_t>(k_shape[3])};
            auto reshape2_k_const = ov::op::v0::Constant::create(ov::element::i64, {reshape2_pattern.size()}, reshape2_pattern);
            auto reshape2_v_const = ov::op::v0::Constant::create(ov::element::i64, {reshape2_pattern.size()}, reshape2_pattern);
            key_input = std::make_shared<ov::op::v1::Reshape>(concat_k, reshape2_k_const, false);
            value_input = std::make_shared<ov::op::v1::Reshape>(concat_v, reshape2_v_const, false);
        }

        const auto mask = std::make_shared<ov::op::v0::Parameter>(inType, attention_mask_shape);
        model_params.push_back(mask);

        const auto scale_const = ov::op::v0::Constant::create(inType, {}, std::vector<float>{std::get<8>(params)});
        std::shared_ptr<ov::op::v0::MatMul> qk;
        if (reshape) {
            qk = std::make_shared<ov::op::v0::MatMul>(query_reshaped, key_input, false, true);
        } else {
            qk = std::make_shared<ov::op::v0::MatMul>(query, key_input, false, true);
        }

        const auto scaled_qk = std::make_shared<ov::op::v1::Multiply>(qk, scale_const);
        const auto mask_add = std::make_shared<ov::op::v1::Add>(scaled_qk, mask);
        const auto softmax = std::make_shared<ov::op::v8::Softmax>(mask_add, -1);
        std::shared_ptr<ov::op::v0::MatMul> qkv;
        std::shared_ptr<ov::op::v1::Reshape> qkv_reshaped;
        std::shared_ptr<ov::op::v0::Result> output;
        if (reshape) {
            qkv = std::make_shared<ov::op::v0::MatMul>(softmax, value_input, false, false);
            const auto qkv_reshape_params =
                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{query_shape.size()}, query_shape.to_shape());
            qkv_reshaped = std::make_shared<ov::op::v1::Reshape>(qkv, qkv_reshape_params, true);
            output = std::make_shared<ov::op::v0::Result>(qkv_reshaped->output(0));
        } else {
            qkv = std::make_shared<ov::op::v0::MatMul>(softmax, value_input, false, false);
            output = std::make_shared<ov::op::v0::Result>(qkv->output(0));
        }

        function = std::make_shared<ov::Model>(ov::OutputVector{output}, model_params, "sdpa_model");

        functionRefs = function->clone();

        abs_threshold = std::get<9>(params);
        rel_threshold = std::get<10>(params);
    }

    void check_results() {
        auto exec_model = compiledModel.get_runtime_model();
        int fused_node_found = 0;
        for (const auto& n : exec_model->get_ordered_ops()) {
            auto layer_type = n->get_rt_info().at(ov::exec_model_info::LAYER_TYPE).as<std::string>();
            if (layer_type == "scaled_dot_product_attention")
                fused_node_found++;
        }
        ASSERT_EQ(fused_node_found, 1);
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        auto itTargetShape = targetInputStaticShapes.begin();
        for (const auto& param : function->get_parameters()) {
            std::shared_ptr<ov::Node> inputNode = param;
            for (size_t i = 0; i < param->get_output_size(); i++) {
                for (const auto& node : param->get_output_target_inputs(i)) {
                    std::shared_ptr<ov::Node> nodePtr = node.get_node()->shared_from_this();
                    for (size_t port = 0; port < nodePtr->get_input_size(); ++port) {
                        if (nodePtr->get_input_node_ptr(port)->shared_from_this() == inputNode->shared_from_this()) {
                            const auto& tensor = ov::test::utils::create_and_fill_tensor(
                                inType,
                                *itTargetShape,
                                ov::test::utils::InputGenerateData(0, 8, 32, 1));
                            inputs.insert({param, tensor});
                            break;
                        }
                    }
                }
            }
            itTargetShape++;
        }
    }
};

TEST_P(SDPA, smoke_Inference) {
    run();
}

TEST_P(SDPAWithInt4KVCacheConfig, smoke_Inference) {
    run();
}

TEST_P(SDPAFusion, Inference) {
    create_model();
    // Without bf16 support the bf16 hint falls back to f32, and an f32 SDPA is decomposed.
    if (std::get<0>(GetParam()) == ov::element::bf16) {
        const auto capabilities = core->get_property(targetDevice, ov::device::capabilities);
        const auto bf16 = std::find(capabilities.cbegin(), capabilities.cend(), ov::device::capability::BF16);
        if (bf16 == capabilities.cend()) {
            GTEST_SKIP() << "Device does not support BF16";
        }
    }
    run();

    check_results();
}

INSTANTIATE_TEST_SUITE_P(SDPAFusionTests,
                         SDPAFusion,
                         ::testing::Values(std::make_tuple(ov::element::f16,
                                                            ov::PartialShape{10, 1024, 64},
                                                            ov::Shape{10, 1024, 64},
                                                            ov::PartialShape{10, 77, 64},
                                                            ov::Shape{10, 77, 64},
                                                            ov::PartialShape{10, 77, 64},
                                                            ov::Shape{10, 77, 64},
                                                            ov::PartialShape{1024, 77},
                                                            1.0f,
                                                            0.025f,
                                                            0.025f,
                                                            GQAMode::Default),
                                             std::make_tuple(ov::element::f16,
                                                             ov::PartialShape{1, 10, 1024, 64},
                                                             ov::Shape{10, 1024, 64},
                                                             ov::PartialShape{1, 10, 77, 64},
                                                             ov::Shape{10, 77, 64},
                                                             ov::PartialShape{1, 10, 77, 64},
                                                             ov::Shape{10, 77, 64},
                                                             ov::PartialShape{10, 1024, 77},
                                                             1.0f,
                                                             0.025f,
                                                             0.025f,
                                                             GQAMode::Default),
                                             std::make_tuple(ov::element::f16,
                                                             ov::PartialShape{1, 10, 1024, 64},
                                                             ov::Shape{10, 1024, 64},
                                                             ov::PartialShape{1, 10, 1024, 64},
                                                             ov::Shape{10, 1024, 64},
                                                             ov::PartialShape{1, 10, 1024, 64},
                                                             ov::Shape{10, 1024, 64},
                                                             ov::PartialShape{10, 1024, 1024},
                                                             1.0f,
                                                             0.025f,
                                                             0.025f,
                                                             GQAMode::Default),
                                             std::make_tuple(ov::element::f16,
                                                             ov::PartialShape{1, 10, 77, 64},
                                                             ov::Shape{10, 77, 64},
                                                             ov::PartialShape{1, 10, 77, 64},
                                                             ov::Shape{10, 77, 64},
                                                             ov::PartialShape{1, 10, 77, 64},
                                                             ov::Shape{10, 77, 64},
                                                             ov::PartialShape{77, 77},
                                                             1.0f,
                                                             0.025f,
                                                             0.025f,
                                                             GQAMode::Default),
                                             std::make_tuple(ov::element::f16,
                                                             ov::PartialShape{1, 10, 1024, 64},
                                                             ov::Shape{1, 10, 1024, 64},
                                                             ov::PartialShape{1, 10, 1024, 64},
                                                             ov::Shape{1, 10, 1024, 64},
                                                             ov::PartialShape{1, 10, 1024, 64},
                                                             ov::Shape{1, 10, 1024, 64},
                                                             ov::PartialShape{10, 1024, 1024},
                                                             1.0f,
                                                             0.025f,
                                                             0.025f,
                                                             GQAMode::Default),
                                             std::make_tuple(ov::element::f16,
                                                             ov::PartialShape{1, 8, 10, 256},
                                                             ov::Shape{1, 8, 10, 256},
                                                             ov::PartialShape{1, 1, 10, 256},
                                                             ov::Shape{1, 1, 10, 256},
                                                             ov::PartialShape{1, 1, 10, 256},
                                                             ov::Shape{1, 1, 10, 256},
                                                             ov::PartialShape{10, 842},
                                                             1.0f,
                                                             0.025f,
                                                             0.025f,
                                                             GQAMode::DirectBroadcast),
                                             std::make_tuple(ov::element::bf16,
                                                             ov::PartialShape{1, 10, 1024, 64},
                                                             ov::Shape{1, 10, 1024, 64},
                                                             ov::PartialShape{1, 10, 1024, 64},
                                                             ov::Shape{1, 10, 1024, 64},
                                                             ov::PartialShape{1, 10, 1024, 64},
                                                             ov::Shape{1, 10, 1024, 64},
                                                             ov::PartialShape{10, 1024, 1024},
                                                             1.0f,
                                                             0.1f,
                                                             0.1f,
                                                             GQAMode::Default),
                                             std::make_tuple(ov::element::bf16,
                                                             ov::PartialShape{1, 8, 10, 256},
                                                             ov::Shape{1, 8, 10, 256},
                                                             ov::PartialShape{1, 1, 10, 256},
                                                             ov::Shape{1, 1, 10, 256},
                                                             ov::PartialShape{1, 1, 10, 256},
                                                             ov::Shape{1, 1, 10, 256},
                                                             ov::PartialShape{10, 842},
                                                             1.0f,
                                                             0.1f,
                                                             0.1f,
                                                             GQAMode::DirectBroadcast)));

void fill_boolean_attention_mask(bool* data, const ov::Shape& mask_shape, std::mt19937& rng) {
    std::uniform_int_distribution<int> bit(0, 1);
    for (size_t i = 0; i < ov::shape_size(mask_shape); ++i)
        data[i] = static_cast<bool>(bit(rng));
    const auto rows = mask_shape[mask_shape.size() - 2];
    const auto cols = mask_shape[mask_shape.size() - 1];
    // sdpa_opt covers 256 keys per partition, so mask the whole first one on long KV.
    const auto masked_keys = (cols >= 512) ? size_t{256} : size_t{0};
    for (size_t i = 0; i < rows; ++i) {
        for (size_t k = 0; k < masked_keys; ++k)
            data[i * cols + k] = false;
        // Force one kept key per row: a fully masked row gives NaN on both devices, which
        // the comparator cannot match.
        data[i * cols + (cols - rows + i)] = true;
    }
}

// An SDPA carrying a boolean attention mask stays fused on GPU: the pass rewrites the mask into the
// additive form the SDPA kernels take. Accuracy is compared against functionRefs, the graph the test
// harness runs through the template/reference implementation.
class SDPABooleanMaskFusion : virtual public ov::test::SubgraphBaseStaticTest,
                              public testing::WithParamInterface<std::tuple<ov::element::Type,  // 0: scores type
                                                          ov::Shape,          // 1: boolean mask shape
                                                          size_t,             // 2: Q sequence length
                                                          size_t>>            // 3: KV sequence length
{
protected:
    const size_t heads = 4;
    // Below head size 64 the SDPA decomposition callback splits the node on non-XMX devices.
    const size_t head_size = 64;

    ov::Shape qkv_shape(size_t seq_len) const { return {1, heads, seq_len, head_size}; }

    void create_model() {
        const auto params = GetParam();
        const auto scores_type = std::get<0>(params);
        const auto mask_shape = std::get<1>(params);
        targetDevice = ov::test::utils::DEVICE_GPU;
        if (scores_type == ov::element::bf16) {
            configuration.insert(ov::hint::inference_precision(ov::element::bf16));
        }
        // inType is left dynamic on purpose: the base class would re-type every parameter with it,
        // which would destroy the boolean mask.
        const auto q_shape = qkv_shape(std::get<2>(params));
        const auto kv_shape = qkv_shape(std::get<3>(params));
        const auto query = std::make_shared<ov::op::v0::Parameter>(scores_type, q_shape);
        const auto key = std::make_shared<ov::op::v0::Parameter>(scores_type, kv_shape);
        const auto value = std::make_shared<ov::op::v0::Parameter>(scores_type, kv_shape);
        // A True entry keeps its score, matching Select(mask, 0, -inf) in the decomposition. The mask
        // broadcasts over batch and heads, so a rank-2 matrix is accepted as well.
        const auto mask = std::make_shared<ov::op::v0::Parameter>(ov::element::boolean, mask_shape);
        const auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(query, key, value, mask, false);

        function = std::make_shared<ov::Model>(ov::OutputVector{sdpa},
                                               ov::ParameterVector{query, key, value, mask},
                                               "sdpa_boolean_mask_model");
        functionRefs = function->clone();
        abs_threshold = (scores_type == ov::element::bf16) ? 0.1f : 0.025f;
        rel_threshold = abs_threshold;
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto mask_shape = std::get<1>(GetParam());
        std::mt19937 rng(1);
        for (const auto& param : function->get_parameters()) {
            if (param->get_output_element_type(0) == ov::element::boolean) {
                auto tensor = ov::Tensor{ov::element::boolean, mask_shape};
                fill_boolean_attention_mask(tensor.data<bool>(), mask_shape, rng);
                inputs.insert({param, tensor});
            } else {
                inputs.insert({param,
                               ov::test::utils::create_and_fill_tensor(param->get_output_element_type(0),
                                                                       param->get_output_shape(0),
                                                                       ov::test::utils::InputGenerateData(0, 8, 32, 1))});
            }
        }
    }
};

TEST_P(SDPABooleanMaskFusion, Inference) {
    create_model();
    if (std::get<0>(GetParam()) == ov::element::bf16) {
        const auto capabilities = core->get_property(targetDevice, ov::device::capabilities);
        const auto bf16 = std::find(capabilities.cbegin(), capabilities.cend(), ov::device::capability::BF16);
        if (bf16 == capabilities.cend())
            GTEST_SKIP() << "Device does not support BF16";
    }
    run();

    // The node is fused; a decomposed SDPA shows up as Gemm + SoftMax layers in the runtime graph.
    ov::test::CheckNumberOfNodesWithType(compiledModel, "scaled_dot_product_attention", 1);
    ov::test::CheckNumberOfNodesWithTypes(compiledModel, {"Gemm", "SoftMax"}, 0);
}

INSTANTIATE_TEST_SUITE_P(sdpaBooleanMaskFunctionalTests,
                         SDPABooleanMaskFusion,
                         ::testing::Values(std::make_tuple(ov::element::f16,
                                                           ov::Shape{1, 1, 8, 8},
                                                           size_t{8},
                                                           size_t{8}),
                                           std::make_tuple(ov::element::bf16,
                                                           ov::Shape{1, 1, 8, 8},
                                                           size_t{8},
                                                           size_t{8}),
                                           std::make_tuple(ov::element::f16,
                                                           ov::Shape{8, 8},
                                                           size_t{8},
                                                           size_t{8}),
                                           std::make_tuple(ov::element::bf16,
                                                           ov::Shape{8, 8},
                                                           size_t{8},
                                                           size_t{8}),
                                           std::make_tuple(ov::element::f16,
                                                           ov::Shape{1, 1, 1, 512},
                                                           size_t{1},
                                                           size_t{512})));

// Sinks the kernels cannot take (per-query, bf16) keep the boolean-mask decomposition.
std::vector<float> make_sink_values(const ov::Shape& sink_shape) {
    std::vector<float> values(ov::shape_size(sink_shape));
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = (i % 2 == 0 ? 1.f : -1.f) * 0.25f * static_cast<float>(i % 5 + 1);
    }
    return values;
}

class SDPABooleanMaskUnsupportedSink : virtual public ov::test::SubgraphBaseStaticTest {
protected:
    const size_t heads = 4;
    const size_t head_size = 64;
    size_t seq_len = 8;

    void create_model(const ov::element::Type& scores_et,
                      const ov::element::Type& sink_et,
                      const ov::Shape& sink_shape,
                      const std::vector<float>& sink_values) {
        targetDevice = ov::test::utils::DEVICE_GPU;
        if (scores_et == ov::element::bf16) {
            configuration.insert(ov::hint::inference_precision(ov::element::bf16));
        }
        const ov::Shape qkv_shape{1, heads, seq_len, head_size};
        const auto query = std::make_shared<ov::op::v0::Parameter>(scores_et, qkv_shape);
        const auto key = std::make_shared<ov::op::v0::Parameter>(scores_et, qkv_shape);
        const auto value = std::make_shared<ov::op::v0::Parameter>(scores_et, qkv_shape);
        const auto mask = std::make_shared<ov::op::v0::Parameter>(ov::element::boolean, ov::Shape{1, 1, seq_len, seq_len});
        const auto scale = ov::op::v0::Constant::create(scores_et, ov::Shape{}, std::vector<float>{0.125f});
        const auto sink = ov::op::v0::Constant::create(sink_et, sink_shape, sink_values);
        const auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(
            ov::OutputVector{query, key, value, mask, scale, sink}, false);

        function =
            std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{query, key, value, mask}, "sdpa_boolean_mask_unsupported_sink_model");
        functionRefs = function->clone();
        abs_threshold = (scores_et == ov::element::bf16) ? 0.1f : 0.025f;
        rel_threshold = abs_threshold;
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        std::mt19937 rng(1);
        const ov::Shape mask_shape{1, 1, seq_len, seq_len};
        for (const auto& param : function->get_parameters()) {
            if (param->get_output_element_type(0) == ov::element::boolean) {
                auto tensor = ov::Tensor{ov::element::boolean, mask_shape};
                fill_boolean_attention_mask(tensor.data<bool>(), mask_shape, rng);
                inputs.insert({param, tensor});
            } else {
                inputs.insert({param,
                               ov::test::utils::create_and_fill_tensor(param->get_output_element_type(0),
                                                                       param->get_output_shape(0),
                                                                       ov::test::utils::InputGenerateData(0, 8, 32, 1))});
            }
        }
    }
};

TEST_F(SDPABooleanMaskUnsupportedSink, PerQuerySink) {
    const ov::Shape sink_shape{1, heads, seq_len, 1};
    create_model(ov::element::f16, ov::element::f16, sink_shape, make_sink_values(sink_shape));
    run();

    ov::test::CheckNumberOfNodesWithType(compiledModel, "scaled_dot_product_attention", 0);
}

TEST_F(SDPABooleanMaskUnsupportedSink, SinkWithHeadCountElements) {
    // Per-query sink whose element count equals the head count.
    seq_len = heads;
    const ov::Shape sink_shape{1, 1, heads, 1};
    create_model(ov::element::f16, ov::element::f16, sink_shape, make_sink_values(sink_shape));
    run();

    ov::test::CheckNumberOfNodesWithType(compiledModel, "scaled_dot_product_attention", 0);
}

TEST_F(SDPABooleanMaskUnsupportedSink, BF16Sink) {
    const auto capabilities = core->get_property(ov::test::utils::DEVICE_GPU, ov::device::capabilities);
    const auto bf16 = std::find(capabilities.cbegin(), capabilities.cend(), ov::device::capability::BF16);
    if (bf16 == capabilities.cend()) {
        GTEST_SKIP() << "Device does not support BF16";
    }
    const ov::Shape sink_shape{1, heads, 1, 1};
    create_model(ov::element::bf16, ov::element::bf16, sink_shape, make_sink_values(sink_shape));
    run();

    ov::test::CheckNumberOfNodesWithType(compiledModel, "scaled_dot_product_attention", 0);
}

// GPU_ENABLE_SDPA_MICRO is not a public property, so sdpa_ocl is disabled through its environment knob.
class ScopedSdpaMicroDisabled {
public:
    ScopedSdpaMicroDisabled() {
        if (const char* value = std::getenv("OV_GPU_ENABLE_SDPA_MICRO")) {
            was_set = true;
            previous_value = value;
        }
        OPENVINO_ASSERT(set_value("0") == 0, "Failed to set OV_GPU_ENABLE_SDPA_MICRO");
    }

    ~ScopedSdpaMicroDisabled() {
        EXPECT_EQ(was_set ? set_value(previous_value.c_str()) : unset_value(), 0) << "Failed to restore OV_GPU_ENABLE_SDPA_MICRO";
    }

    ScopedSdpaMicroDisabled(const ScopedSdpaMicroDisabled&) = delete;
    ScopedSdpaMicroDisabled& operator=(const ScopedSdpaMicroDisabled&) = delete;

private:
    static int set_value(const char* value) {
#ifdef _WIN32
        return _putenv_s("OV_GPU_ENABLE_SDPA_MICRO", value);
#else
        return setenv("OV_GPU_ENABLE_SDPA_MICRO", value, 1);
#endif
    }

    static int unset_value() {
#ifdef _WIN32
        return _putenv_s("OV_GPU_ENABLE_SDPA_MICRO", "");
#else
        return unsetenv("OV_GPU_ENABLE_SDPA_MICRO");
#endif
    }

    bool was_set = false;
    std::string previous_value;
};

// Boolean mask and sink on a decode step over two sdpa_opt key partitions: the sink must be counted once (output 1/2).
class SDPABooleanMaskFusionSink : virtual public ov::test::SubgraphBaseStaticTest {
protected:
    const size_t heads = 4;
    const size_t head_size = 64;
    size_t seq_q = 1;
    size_t seq_kv = 512;

    void create_model() {
        targetDevice = ov::test::utils::DEVICE_GPU;
        const ov::Shape q_shape{1, heads, seq_q, head_size};
        const ov::Shape kv_shape{1, heads, seq_kv, head_size};
        const auto query = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, q_shape);
        const auto key = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, kv_shape);
        const auto value = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, kv_shape);
        const auto mask = std::make_shared<ov::op::v0::Parameter>(ov::element::boolean, ov::Shape{1, 1, seq_q, seq_kv});
        const ov::Shape sink_shape{1, heads, 1, 1};
        const auto sink = ov::op::v0::Constant::create(ov::element::f16, sink_shape,
                                                       std::vector<float>(ov::shape_size(sink_shape), 0.0f));
        const auto scale = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, std::vector<float>{0.125f});
        const auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(
            ov::OutputVector{query, key, value, mask, scale, sink}, false);

        function = std::make_shared<ov::Model>(ov::OutputVector{sdpa},
                                               ov::ParameterVector{query, key, value, mask},
                                               "sdpa_boolean_mask_sink_model");
        functionRefs = function->clone();
        abs_threshold = 0.025f;
        rel_threshold = abs_threshold;
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto& params = function->get_parameters();
        for (size_t i = 0; i < params.size(); ++i) {
            const auto et = params[i]->get_output_element_type(0);
            const auto shape = params[i]->get_output_shape(0);
            if (et == ov::element::boolean) {
                auto tensor = ov::Tensor{et, shape};
                // Keep only the last key.
                std::fill_n(tensor.data<bool>(), ov::shape_size(shape), false);
                tensor.data<bool>()[ov::shape_size(shape) - 1] = true;
                inputs.insert({params[i], tensor});
            } else {
                auto tensor = ov::Tensor{et, shape};
                // Q and K zero, V one: the softmax weights alone decide the output.
                std::fill_n(tensor.data<ov::float16>(), ov::shape_size(shape), ov::float16(i == 2 ? 1.0f : 0.0f));
                inputs.insert({params[i], tensor});
            }
        }
    }
};

TEST_F(SDPABooleanMaskFusionSink, DecodeWithPerHeadSink) {
    // Without XMX the plugin decomposes an SDPA with a sink.
    const auto capabilities = core->get_property(ov::test::utils::DEVICE_GPU, ov::device::capabilities);
    if (std::find(capabilities.cbegin(), capabilities.cend(), ov::intel_gpu::capability::HW_MATMUL) == capabilities.cend())
        GTEST_SKIP();
    create_model();
    const ScopedSdpaMicroDisabled sdpa_micro_disabled;
    run();

    ov::test::CheckNumberOfNodesWithType(compiledModel, "scaled_dot_product_attention", 1);
    ov::test::CheckNumberOfNodesWithTypes(compiledModel, {"Gemm", "SoftMax"}, 0);
}

}  // namespace
