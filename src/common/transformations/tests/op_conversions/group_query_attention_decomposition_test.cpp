// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/op_conversions/group_query_attention_decomposition.hpp"

#include <gtest/gtest.h>

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/greater.hpp"
#include "openvino/op/greater_eq.hpp"
#include "openvino/op/group_query_attention.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/pad.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/scatter_update.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/softmax.hpp"
#include "openvino/op/tanh.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/runtime/tensor.hpp"
#include "ov_ops/rms.hpp"
#include "ov_ops/rotary_positional_embeddings.hpp"
#include "transformations/common_optimizations/fuse_rotary_positional_embeddings.hpp"
#include "transformations/common_optimizations/rms_fusion.hpp"
#include "transformations/convert_precision.hpp"

using namespace ov;
using ov::op::internal::GroupQueryAttention;

// Graph-level tests for GroupQueryAttentionDecomposition: the internal op is replaced by a
// ScaledDotProductAttention-based decomposition, and each feature emits its expected structure
// (non-empty sliding-window cache -> ScatterUpdate; smooth_softmax / head_sink -> SDPA sink input). Numerical
// parity against ONNX Runtime is covered by the end-to-end tests in onnx_import_com_microsoft.
namespace {

constexpr int64_t NUM_HEADS = 2;
constexpr int64_t KV_NUM_HEADS = 1;
constexpr int64_t HEAD_SIZE = 16;

std::shared_ptr<op::v0::Constant> make_absent_optional_input() {
    // Optional ONNX inputs are represented as an empty tensor.
    return op::v0::Constant::create(element::dynamic, Shape{0}, {});
}

// Chainable so each test case reads as a one-liner without C++20 designated initializers.
struct GqaParams {
    std::string name;
    bool do_rotary = false;
    bool rotary_interleaved = false;
    int64_t rotary_dim = HEAD_SIZE;
    int64_t kv_cache_bit_width = 0;
    element::Type kv_type = element::f32;
    int64_t local_window_size = -1;
    bool sliding_window_cache = false;
    bool smooth_softmax = false;
    bool head_sink = false;
    bool causal = true;
    bool shared_kv = false;
    float scale = 0.f;
    float softcap = 0.0f;
    bool attention_bias = false;
    Dimension bias_kv_len = Dimension::dynamic();
    Dimension past_len = Dimension::dynamic();
    Dimension seq_len = 1;
    // Expected decomposed structure.
    size_t expected_sdpa_inputs = 4;  // q, k, v, mask (+scale, +sink when a sink is used)
    bool expects_scatter_update = false;

    explicit GqaParams(std::string n) : name(std::move(n)) {}
    GqaParams& rotary(bool interleaved = false, int64_t dim = HEAD_SIZE) {
        do_rotary = true;
        rotary_interleaved = interleaved;
        rotary_dim = dim;
        return *this;
    }
    GqaParams& quant(int64_t bits, element::Type t) {
        kv_cache_bit_width = bits;
        kv_type = t;
        return *this;
    }
    GqaParams& window(int64_t w) {
        local_window_size = w;
        return *this;
    }
    GqaParams& windowed_roll(int64_t w, const Dimension& capacity) {
        local_window_size = w;
        sliding_window_cache = true;
        past_len = capacity;
        expects_scatter_update = !capacity.is_static() || capacity.get_length() > 0;
        return *this;
    }
    GqaParams& sink_smooth() {
        smooth_softmax = true;
        expected_sdpa_inputs = 6;
        return *this;
    }
    GqaParams& sink_head() {
        head_sink = true;
        expected_sdpa_inputs = 6;
        return *this;
    }
    GqaParams& soft_cap(float cap) {
        softcap = cap;
        return *this;
    }
    GqaParams& shared() {
        shared_kv = true;
        return *this;
    }
    GqaParams& bidirectional() {
        causal = false;
        return *this;
    }
    // kv_len lets a case declare the bias narrower than the buffer it will be added against (e.g. a
    // static preallocated cache wider than total_sequence_length), reproducing a kv_len/bias-width mismatch.
    GqaParams& bias(const Dimension& kv_len = Dimension::dynamic()) {
        attention_bias = true;
        bias_kv_len = kv_len;
        return *this;
    }
    GqaParams& shape(const Dimension& seq, const Dimension& past) {
        seq_len = seq;
        past_len = past;
        expects_scatter_update = past.is_static() && past.get_length() > 0;
        return *this;
    }
};

std::shared_ptr<Model> make_gqa_model(const GqaParams& p) {
    const auto f32 = element::f32;
    const int64_t stored_head = p.kv_cache_bit_width == 4 ? HEAD_SIZE / 2 : HEAD_SIZE;  // 4-bit packs 2/byte
    const auto quant = p.kv_cache_bit_width == 0 ? op::internal::GroupQueryAttentionQuantType::NONE
                                                 : op::internal::GroupQueryAttentionQuantType::PER_TENSOR;

    OutputVector args;
    ParameterVector params;
    auto add = [&](const element::Type& et, const PartialShape& ps) {
        auto prm = std::make_shared<op::v0::Parameter>(et, ps);
        args.push_back(prm);
        params.push_back(prm);
    };
    auto pad_to = [&](size_t idx) {
        while (args.size() < idx)
            args.push_back(make_absent_optional_input());  // absent optional input
    };

    // The internal op receives Q/K/V already transposed to [batch, heads, seq, head_size] (the ONNX FE
    // splits the packed QKV before creating it).
    add(f32, PartialShape{1, NUM_HEADS, p.seq_len, HEAD_SIZE});  // 0: query
    const Dimension kv_seq = p.shared_kv ? Dimension(0) : p.seq_len;
    add(f32, PartialShape{1, KV_NUM_HEADS, kv_seq, HEAD_SIZE});              // 1: key
    add(f32, PartialShape{1, KV_NUM_HEADS, kv_seq, HEAD_SIZE});              // 2: value
    add(p.kv_type, PartialShape{1, KV_NUM_HEADS, p.past_len, stored_head});  // 3: past_key
    add(p.kv_type, PartialShape{1, KV_NUM_HEADS, p.past_len, stored_head});  // 4: past_value
    add(element::i32, PartialShape{1});                                      // 5: seqlens_k
    add(element::i32, PartialShape{});                                       // 6: total_sequence_length
    if (p.do_rotary) {
        add(f32, PartialShape{1, p.rotary_dim / 2});  // 7: cos_cache
        add(f32, PartialShape{1, p.rotary_dim / 2});  // 8: sin_cache
    }
    if (p.attention_bias) {
        pad_to(10);
        add(f32, PartialShape{1, NUM_HEADS, p.seq_len, p.bias_kv_len});  // 10: attention_bias
    }
    if (p.head_sink) {
        pad_to(11);
        add(f32, PartialShape{NUM_HEADS});  // 11: head_sink
    }
    if (p.kv_cache_bit_width != 0) {
        pad_to(12);
        add(element::f32, PartialShape{-1});  // 12: k_scale
        add(element::f32, PartialShape{-1});  // 13: v_scale
    }

    const auto gqa = std::make_shared<GroupQueryAttention>(args,
                                                           NUM_HEADS,
                                                           KV_NUM_HEADS,
                                                           p.scale,
                                                           p.do_rotary,
                                                           p.rotary_interleaved,
                                                           p.kv_cache_bit_width,
                                                           quant,
                                                           quant,
                                                           p.local_window_size,
                                                           p.sliding_window_cache,
                                                           p.smooth_softmax,
                                                           p.causal,
                                                           p.softcap);
    ResultVector results;
    for (size_t i = 0; i < gqa->get_output_size(); ++i)
        results.push_back(std::make_shared<op::v0::Result>(gqa->output(i)));
    return std::make_shared<Model>(results, params);
}

// Minimal 7-input GroupQueryAttention for exercising the op's own validation (validate_and_infer_types
// runs at construction). Only the validated attributes/shapes vary; the KV cache stays unquantized float.
std::shared_ptr<GroupQueryAttention> make_gqa_op(const Dimension& batch,
                                                 const Dimension& seq,
                                                 const Dimension& past,
                                                 int64_t local_window_size,
                                                 bool sliding_window_cache,
                                                 bool causal = true) {
    const auto f32 = element::f32;
    auto q = std::make_shared<op::v0::Parameter>(f32, PartialShape{batch, NUM_HEADS, seq, HEAD_SIZE});
    auto k = std::make_shared<op::v0::Parameter>(f32, PartialShape{batch, KV_NUM_HEADS, seq, HEAD_SIZE});
    auto v = std::make_shared<op::v0::Parameter>(f32, PartialShape{batch, KV_NUM_HEADS, seq, HEAD_SIZE});
    auto past_key = std::make_shared<op::v0::Parameter>(f32, PartialShape{batch, KV_NUM_HEADS, past, HEAD_SIZE});
    auto past_value = std::make_shared<op::v0::Parameter>(f32, PartialShape{batch, KV_NUM_HEADS, past, HEAD_SIZE});
    auto seqlens_k = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{batch});
    auto total_seq = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{});
    OutputVector args{q, k, v, past_key, past_value, seqlens_k, total_seq};
    return std::make_shared<GroupQueryAttention>(args,
                                                 NUM_HEADS,
                                                 KV_NUM_HEADS,
                                                 /*scale*/ 0.0f,
                                                 /*do_rotary*/ false,
                                                 /*rotary_interleaved*/ false,
                                                 /*kv_cache_bit_width*/ 0,
                                                 op::internal::GroupQueryAttentionQuantType::NONE,
                                                 op::internal::GroupQueryAttentionQuantType::NONE,
                                                 local_window_size,
                                                 sliding_window_cache,
                                                 /*smooth_softmax*/ false,
                                                 causal);
}

}  // namespace

class GroupQueryAttentionDecompositionTest : public testing::TestWithParam<GqaParams> {};

TEST_P(GroupQueryAttentionDecompositionTest, decomposes_to_sdpa) {
    const auto& p = GetParam();
    auto model = make_gqa_model(p);
    const auto present_key_shape_before = model->get_output_partial_shape(1);
    const auto present_value_shape_before = model->get_output_partial_shape(2);
    pass::Manager manager;
    manager.register_pass<pass::GroupQueryAttentionDecomposition>();
    manager.run_passes(model);

    if (p.name == "empty_past_windowed_cache") {
        const auto expected_shape = PartialShape{1, KV_NUM_HEADS, 1, HEAD_SIZE};
        EXPECT_EQ(present_key_shape_before, expected_shape);
        EXPECT_EQ(present_value_shape_before, expected_shape);
        EXPECT_EQ(model->get_output_partial_shape(1), present_key_shape_before);
        EXPECT_EQ(model->get_output_partial_shape(2), present_value_shape_before);
    }

    // The internal op is always replaced by exactly one ScaledDotProductAttention.
    EXPECT_EQ(count_ops_of_type<GroupQueryAttention>(model), 0u);
    EXPECT_EQ(count_ops_of_type<op::v13::ScaledDotProductAttention>(model), 1u);

    // The sink input (smooth_softmax / head_sink) shows up as extra SDPA inputs.
    for (const auto& op : model->get_ordered_ops()) {
        if (auto sdpa = as_type_ptr<op::v13::ScaledDotProductAttention>(op)) {
            EXPECT_EQ(sdpa->get_input_size(), p.expected_sdpa_inputs);
        }
    }

    // The non-empty windowed rolling / static-cache paths assemble the present buffer with a ScatterUpdate
    // along the sequence axis (2); other cache paths do not. (Partial rotary also emits an unrelated ScatterUpdate to
    // re-attach pass-through channels along the last (channel) axis - filter cache writes by scatter axis.)
    bool has_cache_scatter_update = false;
    for (const auto& op : model->get_ordered_ops()) {
        if (auto su = as_type_ptr<op::v3::ScatterUpdate>(op)) {
            auto axis_const = as_type_ptr<op::v0::Constant>(su->get_input_node_shared_ptr(3));
            if (axis_const && axis_const->cast_vector<int64_t>() == std::vector<int64_t>{2}) {
                has_cache_scatter_update = true;
                break;
            }
        }
    }
    EXPECT_EQ(has_cache_scatter_update, p.expects_scatter_update);
}

INSTANTIATE_TEST_SUITE_P(GroupQueryAttentionDecomposition,
                         GroupQueryAttentionDecompositionTest,
                         testing::Values(GqaParams{"causal_decode"},
                                         GqaParams{"prefill"}.shape(4, Dimension::dynamic()),
                                         GqaParams{"rotary"}.rotary(),
                                         GqaParams{"rotary_interleaved"}.rotary(/*interleaved*/ true),
                                         GqaParams{"partial_rotary"}.rotary(/*interleaved*/ false, HEAD_SIZE / 2),
                                         GqaParams{"partial_rotary_interleaved"}.rotary(/*interleaved*/ true,
                                                                                        HEAD_SIZE / 2),
                                         GqaParams{"empty_past"}.shape(1, 0),
                                         GqaParams{"static_past_scatter"}.shape(1, 8),
                                         GqaParams{"static_past_scatter_bias"}.shape(1, 8).bias(5),
                                         GqaParams{"sliding_window"}.window(2),
                                         GqaParams{"attention_bias"}.bias(),
                                         GqaParams{"sliding_window_bias"}.window(2).bias(),
                                         GqaParams{"smooth_softmax"}.sink_smooth(),
                                         GqaParams{"head_sink"}.sink_head(),
                                         GqaParams{"i8_per_tensor"}.quant(8, element::i8),
                                         GqaParams{"i4_per_tensor"}.quant(4, element::u8),
                                         GqaParams{"f8e4m3_per_tensor"}.quant(8, element::f8e4m3),
                                         GqaParams{"windowed_cache"}.windowed_roll(3, 4),
                                         GqaParams{"empty_past_windowed_cache"}.windowed_roll(3, 0),
                                         GqaParams{"bidirectional"}.bidirectional()),
                         [](const testing::TestParamInfo<GqaParams>& i) {
                             return i.param.name;
                         });

// --- Op-level validation (validate_and_infer_types) ------------------------------------------------
// These guard the assumptions the decomposition relies on. They must reject only what is provably
// unsupported from shapes/attributes alone, and must NOT reject the dynamic-shape configurations that
// CPU/GPU legitimately run (a dynamic sequence length or batch cannot be checked and stays enabled).

TEST(GroupQueryAttentionOpValidation, rejects_sliding_window_cache_without_window) {
    // sliding_window_cache requires a real window (local_window_size >= 1).
    OV_EXPECT_THROW(make_gqa_op(1, 1, 8, /*window*/ -1, /*swc*/ true),
                    ov::NodeValidationFailure,
                    testing::HasSubstr("sliding_window_cache requires local_window_size"));
}

TEST(GroupQueryAttentionOpValidation, rejects_local_window_size_zero) {
    // 0 is an empty attention (every query masks all keys) and is not a valid config.
    OV_EXPECT_THROW(make_gqa_op(1, 1, 8, /*window*/ 0, /*swc*/ false),
                    ov::NodeValidationFailure,
                    testing::HasSubstr("local_window_size must be -1"));
}

TEST(GroupQueryAttentionOpValidation, allows_static_multi_token_windowed_cache) {
    // A statically-known sequence_length > 1 with a windowed cache (e.g. a fixed-size prefill/context
    // graph) takes the same staging branch a dynamic sequence_length resolving to the same runtime value
    // would, so it is not rejected: whether a step crosses a window eviction is a runtime property
    // (derived from seqlens_k), not something decidable - or worth gating - from the static shape alone.
    EXPECT_NO_THROW(make_gqa_op(1, /*seq*/ 4, 8, /*window*/ 2, /*swc*/ true));
}

TEST(GroupQueryAttentionOpValidation, allows_static_batch_greater_than_one) {
    EXPECT_NO_THROW(make_gqa_op(/*batch*/ 2, 1, 8, /*window*/ -1, /*swc*/ false));
}

TEST(GroupQueryAttentionOpValidation, rejects_static_batch_greater_than_one_with_windowed_cache) {
    // The windowed cache's rolling arithmetic is single-batch.
    OV_EXPECT_THROW(make_gqa_op(/*batch*/ 2, 1, 8, /*window*/ 2, /*swc*/ true),
                    ov::NodeValidationFailure,
                    testing::HasSubstr("sliding_window_cache is only supported for batch_size == 1"));
}

TEST(GroupQueryAttentionOpValidation, allows_dynamic_sequence_with_windowed_cache) {
    // A dynamic sequence_length is left enabled: at runtime it is typically decode / fitting prefill,
    // which the decomposition handles correctly. Rejecting it would disable CPU/GPU dynamic shapes.
    EXPECT_NO_THROW(make_gqa_op(1, Dimension::dynamic(), 8, /*window*/ 2, /*swc*/ true));
}

TEST(GroupQueryAttentionOpValidation, allows_dynamic_batch) {
    // A dynamic batch dimension cannot be checked from shapes and stays enabled.
    EXPECT_NO_THROW(make_gqa_op(Dimension::dynamic(), 1, 8, /*window*/ -1, /*swc*/ false));
}

TEST(GroupQueryAttentionOpValidation, rejects_local_window_size_with_causal_false) {
    // causal=0 (bidirectional) is mutually exclusive with a sliding window, matching ONNX Runtime
    // (gqa_attention_base.h: causal_ || local_window_size_ == -1).
    OV_EXPECT_THROW(make_gqa_op(1, 1, 8, /*window*/ 2, /*swc*/ false, /*causal*/ false),
                    ov::NodeValidationFailure,
                    testing::HasSubstr("local_window_size requires causal=1"));
}

TEST(GroupQueryAttentionOpValidation, allows_bidirectional_without_window) {
    // causal=0 with the window disabled (the only combination the FE ever produces) must construct cleanly.
    EXPECT_NO_THROW(make_gqa_op(1, 4, 8, /*window*/ -1, /*swc*/ false, /*causal*/ false));
}

// --- Decomposed constant values -------------------------------------------------------------------
// The structural TEST_P above checks topology only; a wrong window boundary or a wrong sink value would
// still pass it. These assert the actual constants the decomposition emits for those two features.

namespace {
void decompose(const std::shared_ptr<Model>& model) {
    pass::Manager manager;
    manager.register_pass<pass::GroupQueryAttentionDecomposition>();
    manager.run_passes(model);
}

std::shared_ptr<op::v13::ScaledDotProductAttention> find_sdpa(const std::shared_ptr<Model>& model) {
    for (const auto& op : model->get_ordered_ops())
        if (auto sdpa = as_type_ptr<op::v13::ScaledDotProductAttention>(op))
            return sdpa;
    return nullptr;
}
}  // namespace

TEST(GroupQueryAttentionValues, sdpa_broadcasts_single_kv_head) {
    auto model = make_gqa_model(GqaParams{"multi_query"}.shape(1, 128));
    decompose(model);
    auto sdpa = find_sdpa(model);
    ASSERT_NE(sdpa, nullptr);
    EXPECT_EQ(sdpa->get_input_partial_shape(0)[1], Dimension(NUM_HEADS));
    for (const auto i : {1, 2}) {
        EXPECT_EQ(sdpa->get_input_partial_shape(i), (PartialShape{1, 1, 128, HEAD_SIZE}));
    }
}

TEST(GroupQueryAttentionValues, static_partial_rotary_fuses_prefix_and_suffix) {
    auto model = make_gqa_model(GqaParams{"partial"}.rotary(false, HEAD_SIZE / 2));
    decompose(model);
    EXPECT_EQ(count_ops_of_type<op::v3::ScatterUpdate>(model), 0u);
    pass::Manager fusion;
    fusion.register_pass<pass::RoPEFusion>();
    fusion.run_passes(model);
    EXPECT_EQ(count_ops_of_type<op::internal::RoPE>(model), 2u);
    EXPECT_EQ(count_ops_of_type<op::v1::VariadicSplit>(model), 0u);
    for (const auto& node : model->get_ordered_ops()) {
        if (const auto rope = as_type_ptr<op::internal::RoPE>(node)) {
            EXPECT_EQ(rope->get_config().rotary_ndims, static_cast<size_t>(HEAD_SIZE / 2));
            EXPECT_TRUE(is_type<op::v0::Parameter>(rope->get_input_node_ptr(0)));
        }
    }
}

namespace {
class ElideGQAMask : public pass::GroupQueryAttentionDecomposition {
    std::shared_ptr<Node> make_attention_mask(const Output<Node>&,
                                              const Output<Node>&,
                                              const Output<Node>&,
                                              const Output<Node>&,
                                              const element::Type&,
                                              bool,
                                              int64_t,
                                              const Output<Node>&,
                                              const Output<Node>&,
                                              bool,
                                              float,
                                              bool,
                                              const KVCacheMetadata&) override {
        return nullptr;
    }
};
}  // namespace

TEST(GroupQueryAttentionValues, elided_mask_keeps_explicit_scale_and_causal_attribute) {
    for (bool causal : {false, true}) {
        GqaParams params{"scale"};
        params.causal = causal;
        params.scale = 2.f;
        auto model = make_gqa_model(params);
        pass::Manager manager;
        manager.register_pass<ElideGQAMask>();
        manager.run_passes(model);
        auto sdpa = find_sdpa(model);
        ASSERT_NE(sdpa, nullptr);
        ASSERT_EQ(sdpa->get_input_size(), 5u);
        EXPECT_EQ(sdpa->get_causal(), causal);
        const auto mask = as_type_ptr<op::v0::Constant>(sdpa->get_input_node_shared_ptr(3));
        const auto scale = as_type_ptr<op::v0::Constant>(sdpa->get_input_node_shared_ptr(4));
        ASSERT_NE(mask, nullptr);
        ASSERT_NE(scale, nullptr);
        EXPECT_EQ(mask->get_shape(), Shape{});
        EXPECT_EQ(mask->cast_vector<float>(), std::vector<float>{0.f});
        EXPECT_EQ(scale->cast_vector<float>(), std::vector<float>{2.f});
    }
}

TEST(GroupQueryAttentionValues, padded_prefill_preserves_static_attention_shapes) {
    for (int64_t past : {0, 32}) {
        auto model = make_gqa_model(GqaParams{"static_prefill"}.shape(4, past));
        decompose(model);
        const auto sdpa = find_sdpa(model);
        ASSERT_NE(sdpa, nullptr);
        const auto cols = past ? past : 4;
        for (auto i : {1, 2}) {
            EXPECT_EQ(sdpa->get_input_partial_shape(i), (PartialShape{1, 1, cols, HEAD_SIZE}));
        }
        EXPECT_EQ(sdpa->get_input_partial_shape(3), (PartialShape{4, cols}));
    }
}

TEST(GroupQueryAttentionValues, inference_precision_does_not_move_padded_window) {
    for (bool lower_to_half : {false, true}) {
        auto model = make_gqa_model(GqaParams{"window"}.shape(4, 8).window(2));
        model->get_parameters()[5]->output(0).replace(op::v0::Constant::create(element::i32, {1}, {1}));
        pass::Manager manager;
        if (lower_to_half)
            manager.register_pass<pass::ConvertPrecision>(element::f32, element::f16);
        manager.register_pass<pass::GroupQueryAttentionDecomposition>();
        manager.run_passes(model);
        auto sdpa = find_sdpa(model);
        ASSERT_NE(sdpa, nullptr);
        ASSERT_EQ(sdpa->get_input_element_type(0), lower_to_half ? element::f16 : element::f32);
        const auto mask = ov::util::get_constant_from_source(sdpa->input_value(3));
        ASSERT_NE(mask, nullptr);
        ASSERT_EQ(mask->get_shape(), (Shape{4, 8}));
        const auto values = mask->cast_vector<float>();
        EXPECT_LT(values[2 * 8], -1000.f);  // Query 2 no longer sees key 0 in an FP32 model's window.
        EXPECT_EQ(values[2 * 8 + 1], 0.f);
    }
}

TEST(GroupQueryAttentionValues, sliding_window_boundary_uses_window_size_constant) {
    constexpr int64_t W = 5;
    auto model = make_gqa_model(GqaParams{"win"}.window(W));
    decompose(model);

    // The sliding-window band is the only GreaterEqual in the mask: too_old = GreaterEqual(distance, window),
    // where window is a scalar constant. A wrong boundary here would silently widen/narrow the window.
    std::shared_ptr<Node> greater_eq;
    for (const auto& op : model->get_ordered_ops())
        if (ov::is_type<op::v1::GreaterEqual>(op))
            greater_eq = op;
    ASSERT_NE(greater_eq, nullptr) << "sliding-window GreaterEqual band not found";
    auto window_const = as_type_ptr<op::v0::Constant>(greater_eq->get_input_node_shared_ptr(1));
    ASSERT_NE(window_const, nullptr) << "window boundary is not a constant";
    EXPECT_EQ(window_const->cast_vector<int64_t>(), std::vector<int64_t>{W});
}

TEST(GroupQueryAttentionValues, static_cache_scatter_index_unclamped) {
    // past_seqlen feeds the scatter index directly, with no Minimum clamp in the chain - bounds checking
    // for an out-of-range past_seqlen is ScatterUpdate's own responsibility, not this decomposition's.
    auto model = make_gqa_model(GqaParams{"static_scatter"}.shape(1, 8));
    decompose(model);

    std::shared_ptr<op::v3::ScatterUpdate> cache_scatter;
    for (const auto& op : model->get_ordered_ops()) {
        if (auto su = as_type_ptr<op::v3::ScatterUpdate>(op)) {
            if (ov::is_type<op::v0::Parameter>(su->get_input_node_shared_ptr(0))) {
                cache_scatter = su;
                break;
            }
        }
    }
    ASSERT_NE(cache_scatter, nullptr) << "static full-length cache ScatterUpdate not found";

    // indices = Range(0, S) + past_seqlen
    auto add = as_type_ptr<op::v1::Add>(cache_scatter->get_input_node_shared_ptr(1));
    ASSERT_NE(add, nullptr);
    for (size_t i = 0; i < add->get_input_size(); ++i)
        EXPECT_EQ(as_type_ptr<op::v1::Minimum>(add->get_input_node_shared_ptr(i)), nullptr)
            << "past_seqlen feeding the static-cache scatter index must no longer be clamped";
}

TEST(GroupQueryAttentionValues, smooth_softmax_sink_is_zero) {
    auto model = make_gqa_model(GqaParams{"smooth"}.sink_smooth());
    decompose(model);

    // smooth_softmax adds a zero logit to the softmax denominator: the SDPA sink input (6th) is a
    // Broadcast of a zero constant. A non-zero value here would bias every row's normalization.
    auto sdpa = find_sdpa(model);
    ASSERT_NE(sdpa, nullptr);
    ASSERT_EQ(sdpa->get_input_size(), 6u);
    auto sink_bcast = as_type_ptr<op::v3::Broadcast>(sdpa->get_input_node_shared_ptr(5));
    ASSERT_NE(sink_bcast, nullptr) << "smooth_softmax sink must be a Broadcast of a zero constant";
    auto zero_const = as_type_ptr<op::v0::Constant>(sink_bcast->get_input_node_shared_ptr(0));
    ASSERT_NE(zero_const, nullptr);
    const auto vals = zero_const->cast_vector<float>();
    ASSERT_EQ(vals.size(), 1u);
    EXPECT_FLOAT_EQ(vals[0], 0.0f);
}

TEST(GroupQueryAttentionValues, head_sink_reshapes_input_to_per_head_sink) {
    auto model = make_gqa_model(GqaParams{"hsink"}.sink_head());
    decompose(model);

    // head_sink provides a per-head logit: the SDPA sink input (6th) is the head_sink input reshaped to
    // the [1, num_heads, 1, 1] layout SDPA expects. A wrong target shape would misroute the per-head values.
    auto sdpa = find_sdpa(model);
    ASSERT_NE(sdpa, nullptr);
    ASSERT_EQ(sdpa->get_input_size(), 6u);
    auto sink_reshape = as_type_ptr<op::v1::Reshape>(sdpa->get_input_node_shared_ptr(5));
    ASSERT_NE(sink_reshape, nullptr) << "head_sink sink must be a Reshape of the head_sink input";
    auto shape_const = as_type_ptr<op::v0::Constant>(sink_reshape->get_input_node_shared_ptr(1));
    ASSERT_NE(shape_const, nullptr);
    EXPECT_EQ(shape_const->cast_vector<int64_t>(), (std::vector<int64_t>{1, -1, 1, 1}));
}

namespace {
// softcap > 0 replaces SDPA with the explicit chain softmax(cap * tanh(scale * QK^T / cap) + mask) * V.
void expect_softcap_chain(const std::shared_ptr<Model>& model, float cap) {
    EXPECT_EQ(find_sdpa(model), nullptr) << "softcap must not lower to SDPA (no logit-capping hook)";
    std::shared_ptr<op::v0::Tanh> tanh;
    size_t softmax_count = 0;
    for (const auto& n : model->get_ordered_ops()) {
        if (auto t = as_type_ptr<op::v0::Tanh>(n))
            tanh = t;
        softmax_count += is_type<op::v8::Softmax>(n) ? 1 : 0;
    }
    ASSERT_NE(tanh, nullptr);
    EXPECT_EQ(softmax_count, 1u);
    // cap * tanh(...): the Tanh output is multiplied by the softcap constant.
    bool scaled_by_cap = false;
    for (const auto& in : tanh->output(0).get_target_inputs()) {
        auto mul = as_type<op::v1::Multiply>(in.get_node());
        if (!mul)
            continue;
        for (size_t i = 0; i < 2; ++i) {
            auto c = as_type_ptr<op::v0::Constant>(mul->get_input_node_shared_ptr(i));
            if (c && c->cast_vector<float>() == std::vector<float>{cap})
                scaled_by_cap = true;
        }
    }
    EXPECT_TRUE(scaled_by_cap);
}
}  // namespace

TEST(GroupQueryAttentionValues, softcap_uses_explicit_tanh_chain) {
    auto model = make_gqa_model(GqaParams{"softcap"}.soft_cap(30.0f));
    decompose(model);
    expect_softcap_chain(model, 30.0f);
}

TEST(GroupQueryAttentionValues, softcap_with_head_sink_appends_sink_column) {
    auto model = make_gqa_model(GqaParams{"softcap_sink"}.soft_cap(50.0f).sink_head());
    decompose(model);
    expect_softcap_chain(model, 50.0f);
    // The sink joins the softmax as one extra column on the last axis, which is sliced off afterwards.
    bool sliced = false;
    for (const auto& n : model->get_ordered_ops()) {
        if (auto sm = as_type_ptr<op::v8::Softmax>(n)) {
            ASSERT_TRUE(is_type<op::v0::Concat>(sm->get_input_node_shared_ptr(0)));
            for (const auto& in : sm->output(0).get_target_inputs())
                sliced |= is_type<op::v8::Slice>(in.get_node());
        }
    }
    EXPECT_TRUE(sliced);
}

TEST(GroupQueryAttentionValues, shared_kv_attends_to_past_and_returns_it_as_present) {
    auto model = make_gqa_model(GqaParams{"shared_kv"}.shared().rotary());
    decompose(model);

    // present_key/present_value are the past parameters themselves (nothing appended).
    const auto& params = model->get_parameters();
    EXPECT_EQ(model->get_results()[1]->get_input_node_shared_ptr(0), params[3]);
    EXPECT_EQ(model->get_results()[2]->get_input_node_shared_ptr(0), params[4]);
    // Zero copy: attention reads the past directly (no Slice of the cache) and no Concat/ScatterUpdate cache
    // write is emitted; rows beyond `total` are hidden by the explicit mask instead.
    auto sdpa = find_sdpa(model);
    ASSERT_NE(sdpa, nullptr);
    ASSERT_GE(sdpa->get_input_size(), 4u) << "shared KV needs the explicit mask";
    for (const auto& n : model->get_ordered_ops()) {
        EXPECT_FALSE(is_type<op::v3::ScatterUpdate>(n)) << n;
    }
    for (const auto& past : {params[3], params[4]}) {
        for (const auto& in : past->output(0).get_target_inputs()) {
            EXPECT_FALSE(is_type<op::v8::Slice>(in.get_node())) << "past must not be sliced (copied)";
        }
    }
    // RoPE is applied to Q only: the (empty) key parameter has no consumers.
    EXPECT_TRUE(params[1]->output(0).get_target_inputs().empty());
}

TEST(GroupQueryAttentionValues, constant_empty_shared_kv_attends_to_existing_cache) {
    auto model = make_gqa_model(GqaParams{"shared_kv"}.shared().shape(1, 8));
    auto params = model->get_parameters();
    for (const auto& param : {params[1], params[2]}) {
        const auto empty = op::v0::Constant::create(element::f32, param->get_shape(), {});
        param->output(0).replace(empty);
        model->remove_parameter(param);
    }
    model->validate_nodes_and_infer_types();
    decompose(model);
    const auto sdpa = find_sdpa(model);
    ASSERT_NE(sdpa, nullptr);
    for (const auto i : {1, 2}) {
        EXPECT_EQ(sdpa->input_value(i), model->get_results()[i]->input_value(0));
    }
}

// An empty (0-row) past still has ORT's max(past_rows, total_sequence_length) capacity contract: total_sequence_length
// can pre-allocate present-cache headroom beyond the first chunk, so present must not stay sized to just the
// current chunk's S rows. A windowed cache is excluded (it keeps its own past_rows-only capacity rule).
TEST(GroupQueryAttentionValues, padded_query_empty_past_keeps_total_sequence_length_capacity) {
    const auto query = std::make_shared<op::v0::Parameter>(element::f32, Shape{1, 4, 2, 8});
    const auto key = std::make_shared<op::v0::Parameter>(element::f32, Shape{1, 2, 2, 8});
    const auto value = std::make_shared<op::v0::Parameter>(element::f32, Shape{1, 2, 2, 8});
    const auto empty_past = op::v0::Constant::create(element::f32, Shape{1, 2, 0, 8}, {});
    const auto seqlens_k = std::make_shared<op::v0::Parameter>(element::i32, Shape{1});
    const auto total_length = op::v0::Constant::create(element::i32, Shape{}, {10});
    const auto empty = op::v0::Constant::create(element::dynamic, Shape{0}, {});
    OutputVector args{query, key, value, empty_past, empty_past, seqlens_k, total_length};
    args.resize(16, empty);
    const auto query_seqlens = std::make_shared<op::v0::Parameter>(element::i32, Shape{1});
    args.push_back(query_seqlens);
    const auto gqa = std::make_shared<GroupQueryAttention>(args, 4, 2, 0.0f, false, false);
    ASSERT_TRUE(gqa->has_query_seqlens());
    const auto expected_shape = PartialShape{1, 2, 10, 8};
    EXPECT_EQ(gqa->get_output_partial_shape(1), expected_shape);
    EXPECT_EQ(gqa->get_output_partial_shape(2), expected_shape);

    auto model = std::make_shared<Model>(gqa->outputs(), ParameterVector{query, key, value, seqlens_k, query_seqlens});
    decompose(model);
    EXPECT_EQ(model->get_results()[1]->get_output_partial_shape(0), expected_shape);
    EXPECT_EQ(model->get_results()[2]->get_output_partial_shape(0), expected_shape);
}

namespace {
std::shared_ptr<Model> make_present_kv_model(op::internal::GroupQueryAttentionPresentKV present_kv,
                                             bool constant_total_length = false) {
    const auto query = std::make_shared<op::v0::Parameter>(element::f32, Shape{1, 4, 2, 8});
    const auto key = std::make_shared<op::v0::Parameter>(element::f32, Shape{1, 2, 2, 8});
    const auto value = std::make_shared<op::v0::Parameter>(element::f32, Shape{1, 2, 2, 8});
    const auto past_key = std::make_shared<op::v0::Parameter>(element::f32, Shape{1, 2, 5, 8});
    const auto past_value = std::make_shared<op::v0::Parameter>(element::f32, Shape{1, 2, 5, 8});
    const auto seqlens_k = std::make_shared<op::v0::Parameter>(element::i32, Shape{1});
    const auto total_length = std::make_shared<op::v0::Parameter>(element::i32, Shape{});
    const auto empty = op::v0::Constant::create(element::dynamic, Shape{0}, {});
    const Output<Node> total = constant_total_length
                                   ? Output<Node>(op::v0::Constant::create(element::i32, Shape{}, {7}))
                                   : Output<Node>(total_length);
    OutputVector args{query, key, value, past_key, past_value, seqlens_k, total};
    args.resize(16, empty);
    const auto gqa = std::make_shared<GroupQueryAttention>(args,
                                                           4,
                                                           2,
                                                           0.0f,
                                                           false,
                                                           false,
                                                           0,
                                                           op::internal::GroupQueryAttentionQuantType::NONE,
                                                           op::internal::GroupQueryAttentionQuantType::NONE,
                                                           -1,
                                                           false,
                                                           false,
                                                           true,
                                                           0.0f,
                                                           1e-6f,
                                                           op::internal::GroupQueryAttentionQKOutput::NONE,
                                                           present_kv);
    return std::make_shared<Model>(gqa->outputs(),
                                   ParameterVector{query, key, value, past_key, past_value, seqlens_k, total_length});
}
}  // namespace

TEST(GroupQueryAttentionValues, present_kv_mode_sizes_present) {
    using op::internal::GroupQueryAttentionPresentKV;
    auto growing = make_present_kv_model(GroupQueryAttentionPresentKV::GROWING);
    decompose(growing);
    EXPECT_EQ(growing->get_results()[1]->get_output_partial_shape(0), (PartialShape{1, 2, 7, 8}));
    EXPECT_EQ(growing->get_results()[2]->get_output_partial_shape(0), (PartialShape{1, 2, 7, 8}));
    EXPECT_EQ(count_ops_of_type<op::v12::Pad>(growing), 2u);

    auto runtime = make_present_kv_model(GroupQueryAttentionPresentKV::RUNTIME);
    decompose(runtime);
    EXPECT_TRUE(runtime->get_results()[1]->get_output_partial_shape(0)[2].is_dynamic());
    // Present is the padded past itself: one Pad per cache, no trimming copy.
    EXPECT_EQ(count_ops_of_type<op::v12::Pad>(runtime), 2u);
    EXPECT_TRUE(ov::is_type<op::v3::ScatterUpdate>(runtime->get_results()[1]->get_input_node_shared_ptr(0)));
}

// A Constant total_sequence_length folds the runtime headroom into a Constant pad and a static present.
TEST(GroupQueryAttentionValues, runtime_present_folds_constant_total_length) {
    auto model = make_present_kv_model(op::internal::GroupQueryAttentionPresentKV::RUNTIME, true);
    decompose(model);
    EXPECT_EQ(model->get_results()[1]->get_output_partial_shape(0), (PartialShape{1, 2, 7, 8}));
    for (const auto& node : model->get_ordered_ops()) {
        if (const auto pad = as_type_ptr<op::v12::Pad>(node)) {
            EXPECT_TRUE(ov::is_type<op::v0::Constant>(pad->input_value(2).get_node_shared_ptr()));
        }
    }
}

// Static batch 1 (scalar writer): same sanitization as the batched writer, present stays unsanitized.
TEST(GroupQueryAttentionValues, single_batch_present_growth_sanitizes_attention_inputs_only) {
    for (const auto mode :
         {op::internal::GroupQueryAttentionPresentKV::GROWING, op::internal::GroupQueryAttentionPresentKV::RUNTIME}) {
        auto model = make_present_kv_model(mode);
        decompose(model);
        const auto is_sanitize_select = [](const std::shared_ptr<Node>& node) {
            const auto select = as_type_ptr<op::v1::Select>(node);
            const auto zero_const =
                select ? as_type_ptr<op::v0::Constant>(select->get_input_node_shared_ptr(2)) : nullptr;
            return zero_const && zero_const->get_shape().empty();
        };
        bool found = false;
        for (const auto& op : model->get_ordered_ops()) {
            found |= is_sanitize_select(op);
        }
        EXPECT_TRUE(found);
        EXPECT_FALSE(is_sanitize_select(model->get_results()[1]->get_input_node_shared_ptr(0)));
        EXPECT_FALSE(is_sanitize_select(model->get_results()[2]->get_input_node_shared_ptr(0)));
    }
}

// NaN filler in the unused past rows must not reach attention (0 * NaN through the value product).
TEST(GroupQueryAttentionValues, single_batch_present_growth_ignores_nan_unused_rows) {
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    for (const auto mode :
         {op::internal::GroupQueryAttentionPresentKV::GROWING, op::internal::GroupQueryAttentionPresentKV::RUNTIME}) {
        auto model = make_present_kv_model(mode);
        decompose(model);
        // SDPA has no reference evaluate: check the K/V it consumes instead of its output.
        std::shared_ptr<Node> sdpa;
        for (const auto& op : model->get_ordered_ops()) {
            if (ov::is_type<op::v13::ScaledDotProductAttention>(op)) {
                sdpa = op;
            }
        }
        ASSERT_NE(sdpa, nullptr);
        model =
            std::make_shared<Model>(OutputVector{sdpa->input_value(1), sdpa->input_value(2)}, model->get_parameters());

        std::vector<float> q(1 * 4 * 2 * 8, 0.5f), kv(1 * 2 * 2 * 8, 0.25f), past(1 * 2 * 5 * 8, 0.1f);
        for (size_t head = 0; head < 2; ++head) {
            for (size_t row = 1; row < 5; ++row) {
                std::fill_n(past.begin() + (head * 5 + row) * 8, 8, nan);
            }
        }
        std::vector<int32_t> seqlens_k{2};
        int32_t total = 3;
        ov::TensorVector inputs{ov::Tensor(element::f32, Shape{1, 4, 2, 8}, q.data()),
                                ov::Tensor(element::f32, Shape{1, 2, 2, 8}, kv.data()),
                                ov::Tensor(element::f32, Shape{1, 2, 2, 8}, kv.data()),
                                ov::Tensor(element::f32, Shape{1, 2, 5, 8}, past.data()),
                                ov::Tensor(element::f32, Shape{1, 2, 5, 8}, past.data()),
                                ov::Tensor(element::i32, Shape{1}, seqlens_k.data()),
                                ov::Tensor(element::i32, Shape{}, &total)};
        ov::TensorVector outputs(model->get_output_size());
        ASSERT_TRUE(model->evaluate(outputs, inputs));
        for (const auto& output : outputs) {
            const auto* data = output.data<float>();
            for (size_t i = 0; i < output.get_size(); ++i) {
                ASSERT_TRUE(std::isfinite(data[i])) << "attention K/V must not carry NaN from unused cache rows";
            }
        }
    }
}

TEST(GroupQueryAttentionValues, present_kv_padding_has_expected_values_wiring_and_metadata) {
    using op::internal::GroupQueryAttentionPresentKV;
    for (const auto mode : {GroupQueryAttentionPresentKV::GROWING, GroupQueryAttentionPresentKV::RUNTIME}) {
        auto model = make_present_kv_model(mode);
        for (const auto& op : model->get_ordered_ops()) {
            if (ov::is_type<GroupQueryAttention>(op)) {
                op->get_rt_info()["gqa_test_marker"] = true;
            }
        }
        decompose(model);

        size_t pads = 0;
        for (const auto& op : model->get_ordered_ops()) {
            const auto pad = ov::as_type_ptr<op::v12::Pad>(op);
            if (!pad) {
                continue;
            }
            ++pads;
            EXPECT_EQ(pad->get_pad_mode(), op::PadMode::CONSTANT);
            EXPECT_TRUE(ov::is_type<op::v0::Parameter>(pad->get_input_node_shared_ptr(0)));
            const auto begin = ov::as_type_ptr<op::v0::Constant>(pad->get_input_node_shared_ptr(1));
            ASSERT_TRUE(begin);
            EXPECT_EQ(begin->cast_vector<int64_t>(), (std::vector<int64_t>{0, 0, 0, 0}));
            if (mode == GroupQueryAttentionPresentKV::GROWING) {
                const auto end = ov::as_type_ptr<op::v0::Constant>(pad->get_input_node_shared_ptr(2));
                ASSERT_TRUE(end);
                EXPECT_EQ(end->cast_vector<int64_t>(), (std::vector<int64_t>{0, 0, 2, 0}));
            } else {
                EXPECT_TRUE(ov::is_type<op::v0::Concat>(pad->get_input_node_shared_ptr(2)));
            }
            EXPECT_EQ(pad->get_rt_info().count("gqa_test_marker"), 1u);
        }
        EXPECT_EQ(pads, 2u);
    }
}

TEST(GroupQueryAttentionValues, absent_past_returns_current_kv_as_present) {
    const auto query = std::make_shared<op::v0::Parameter>(element::f32, Shape{1, 4, 3, 8});
    const auto key = std::make_shared<op::v0::Parameter>(element::f32, Shape{1, 2, 3, 8});
    const auto value = std::make_shared<op::v0::Parameter>(element::f32, Shape{1, 2, 3, 8});
    const auto empty_past = op::v0::Constant::create(element::f32, Shape{1, 2, 0, 8}, {});
    const auto seqlens_k = std::make_shared<op::v0::Parameter>(element::i32, Shape{1});
    const auto total_length = std::make_shared<op::v0::Parameter>(element::i32, Shape{1});
    const auto gqa = std::make_shared<GroupQueryAttention>(
        OutputVector{query, key, value, empty_past, empty_past, seqlens_k, total_length},
        4,
        2,
        0.0f,
        false,
        false);
    auto model = std::make_shared<Model>(gqa->outputs(), ParameterVector{query, key, value, seqlens_k, total_length});
    decompose(model);

    ASSERT_NE(find_sdpa(model), nullptr);
    EXPECT_EQ(model->get_results()[1]->get_input_node_shared_ptr(0), key);
    EXPECT_EQ(model->get_results()[2]->get_input_node_shared_ptr(0), value);
}

TEST(GroupQueryAttentionValues, absent_quantized_past_returns_quantized_current_kv) {
    const auto query = std::make_shared<op::v0::Parameter>(element::f32, Shape{1, 4, 3, 8});
    const auto key = std::make_shared<op::v0::Parameter>(element::f32, Shape{1, 2, 3, 8});
    const auto value = std::make_shared<op::v0::Parameter>(element::f32, Shape{1, 2, 3, 8});
    const auto empty_past = op::v0::Constant::create(element::i8, Shape{1, 2, 0, 8}, {});
    const auto seqlens_k = std::make_shared<op::v0::Parameter>(element::i32, Shape{1});
    const auto total_length = std::make_shared<op::v0::Parameter>(element::i32, Shape{1});
    const auto absent = op::v0::Constant::create(element::dynamic, Shape{0}, {});
    const auto k_scale = std::make_shared<op::v0::Parameter>(element::f32, Shape{});
    const auto v_scale = std::make_shared<op::v0::Parameter>(element::f32, Shape{});
    const auto per_tensor = op::internal::GroupQueryAttentionQuantType::PER_TENSOR;
    const auto gqa = std::make_shared<GroupQueryAttention>(OutputVector{query,
                                                                        key,
                                                                        value,
                                                                        empty_past,
                                                                        empty_past,
                                                                        seqlens_k,
                                                                        total_length,
                                                                        absent,
                                                                        absent,
                                                                        absent,
                                                                        absent,
                                                                        absent,
                                                                        k_scale,
                                                                        v_scale},
                                                           4,
                                                           2,
                                                           0.0f,
                                                           false,
                                                           false,
                                                           8,
                                                           per_tensor,
                                                           per_tensor);
    auto model = std::make_shared<Model>(gqa->outputs(),
                                         ParameterVector{query, key, value, seqlens_k, total_length, k_scale, v_scale});
    decompose(model);

    for (size_t port : {1, 2}) {
        const auto present = model->get_results()[port]->get_input_node_shared_ptr(0);
        EXPECT_TRUE(is_type<op::v0::Convert>(present)) << "present must be the quantized current K/V";
        EXPECT_EQ(present->get_output_element_type(0), element::i8);
        EXPECT_EQ(present->get_output_partial_shape(0), (PartialShape{1, 2, 3, 8}));
    }
}

TEST(GroupQueryAttentionValues, softcap_grouped_query_does_not_replicate_kv) {
    auto model = make_gqa_model(GqaParams{"softcap_gqa"}.soft_cap(30.0f).shape(1, Dimension::dynamic()));
    decompose(model);
    // NUM_HEADS / KV_NUM_HEADS = 2: query heads are grouped onto the KV heads by MatMul broadcasting, so no
    // Concat may replicate K/V (it would materialize G copies of the KV cache).
    size_t matmuls = 0;
    for (const auto& n : model->get_ordered_ops()) {
        if (const auto concat = as_type_ptr<op::v0::Concat>(n)) {
            const auto& in0 = concat->input_value(0);
            bool all_same = concat->get_input_size() > 1;
            for (size_t i = 1; i < concat->get_input_size(); ++i) {
                all_same &= concat->input_value(i) == in0;
            }
            EXPECT_FALSE(all_same) << "K/V head replication found: " << concat;
        }
        if (const auto mm = as_type_ptr<op::v0::MatMul>(n)) {
            ++matmuls;
            EXPECT_EQ(mm->get_output_partial_shape(0).rank().get_length(), 5) << "grouped [B, Nkv, G, S, *] MatMul";
        }
    }
    EXPECT_EQ(matmuls, 2u);
}

namespace {
size_t count_slices_of(const std::shared_ptr<Model>& model, const std::shared_ptr<Node>& source) {
    size_t n = 0;
    for (const auto& in : source->output(0).get_target_inputs()) {
        n += is_type<op::v8::Slice>(in.get_node()) ? 1 : 0;
    }
    return n;
}

// Packed QKV (the layout of production ORT GenAI / orca models): Q/K/V come from one split, so S_kv == S_q and the
// dynamic-kv-length handling must not alter the graph: cos/sin feed both RoPEs directly (no K-side Slice).
std::shared_ptr<Model> make_packed_rotary_gqa_model() {
    const auto f32 = element::f32;
    const auto qkv =
        std::make_shared<op::v0::Parameter>(f32, PartialShape{1, NUM_HEADS + 2 * KV_NUM_HEADS, -1, HEAD_SIZE});
    const auto split_lengths =
        op::v0::Constant::create(element::i64, Shape{3}, {NUM_HEADS, KV_NUM_HEADS, KV_NUM_HEADS});
    const auto split = std::make_shared<op::v1::VariadicSplit>(qkv,
                                                               op::v0::Constant::create(element::i64, Shape{}, {1}),
                                                               split_lengths);
    const auto past_k = std::make_shared<op::v0::Parameter>(f32, PartialShape{1, KV_NUM_HEADS, -1, HEAD_SIZE});
    const auto past_v = std::make_shared<op::v0::Parameter>(f32, PartialShape{1, KV_NUM_HEADS, -1, HEAD_SIZE});
    const auto seqlens = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{1});
    const auto total = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{});
    const auto cos = std::make_shared<op::v0::Parameter>(f32, PartialShape{-1, HEAD_SIZE / 2});
    const auto sin = std::make_shared<op::v0::Parameter>(f32, PartialShape{-1, HEAD_SIZE / 2});
    const auto gqa = std::make_shared<GroupQueryAttention>(
        OutputVector{split->output(0), split->output(1), split->output(2), past_k, past_v, seqlens, total, cos, sin},
        NUM_HEADS,
        KV_NUM_HEADS,
        0.0f,
        true,
        false);
    ResultVector results;
    for (size_t i = 0; i < gqa->get_output_size(); ++i)
        results.push_back(std::make_shared<op::v0::Result>(gqa->output(i)));
    return std::make_shared<Model>(results, ParameterVector{qkv, past_k, past_v, seqlens, total, cos, sin});
}
}  // namespace

TEST(GroupQueryAttentionValues, packed_qkv_keeps_query_length_cache_arithmetic) {
    auto model = make_packed_rotary_gqa_model();
    decompose(model);
    const auto& params = model->get_parameters();
    // Past: exactly one Slice each (keep total - S_q rows), as before.
    EXPECT_EQ(count_slices_of(model, params[1]), 1u);
    EXPECT_EQ(count_slices_of(model, params[2]), 1u);
    // cos/sin: gathered once and used by both RoPEs without a K-side Slice.
    for (const auto& op : model->get_ordered_ops()) {
        if (const auto gather = as_type_ptr<op::v8::Gather>(op)) {
            if (gather->get_input_node_shared_ptr(0) == params[5] ||
                gather->get_input_node_shared_ptr(0) == params[6]) {
                for (const auto& in : gather->output(0).get_target_inputs()) {
                    EXPECT_FALSE(is_type<op::v8::Slice>(in.get_node())) << "packed QKV must not slice cos/sin for K";
                }
            }
        }
    }
}

TEST(GroupQueryAttentionValues, bidirectional_mask_has_no_causal_comparison) {
    auto model = make_gqa_model(GqaParams{"bidir"}.bidirectional());
    decompose(model);

    // causal=0 must not emit the query-relative Greater(hori, vert) causal comparison; only the single
    // GreaterEqual against the total-length (past + current) threshold remains, and it does not depend
    // on the query row.
    EXPECT_EQ(count_ops_of_type<op::v1::Greater>(model), 0u);
    EXPECT_EQ(count_ops_of_type<op::v1::GreaterEqual>(model), 1u);
}

namespace {
// Packed QKV + RoPE with QK-Norm weights (Constants, as ONNX initializers are) at inputs 14/15.
std::shared_ptr<Model> make_packed_rotary_qk_norm_gqa_model(const element::Type& type) {
    const auto qkv =
        std::make_shared<op::v0::Parameter>(type, PartialShape{1, NUM_HEADS + 2 * KV_NUM_HEADS, -1, HEAD_SIZE});
    const auto split_lengths =
        op::v0::Constant::create(element::i64, Shape{3}, {NUM_HEADS, KV_NUM_HEADS, KV_NUM_HEADS});
    const auto split = std::make_shared<op::v1::VariadicSplit>(qkv,
                                                               op::v0::Constant::create(element::i64, Shape{}, {1}),
                                                               split_lengths);
    const auto past_k = std::make_shared<op::v0::Parameter>(type, PartialShape{1, KV_NUM_HEADS, -1, HEAD_SIZE});
    const auto past_v = std::make_shared<op::v0::Parameter>(type, PartialShape{1, KV_NUM_HEADS, -1, HEAD_SIZE});
    const auto seqlens = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{1});
    const auto total = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{});
    const auto cos = std::make_shared<op::v0::Parameter>(type, PartialShape{-1, HEAD_SIZE / 2});
    const auto sin = std::make_shared<op::v0::Parameter>(type, PartialShape{-1, HEAD_SIZE / 2});
    const auto empty = op::v0::Constant::create(element::dynamic, Shape{0}, {});
    const auto q_weight = op::v0::Constant::create(type, Shape{HEAD_SIZE}, {0.5f});
    const auto k_weight = op::v0::Constant::create(type, Shape{HEAD_SIZE}, {1.5f});
    const auto gqa = std::make_shared<GroupQueryAttention>(OutputVector{split->output(0),
                                                                        split->output(1),
                                                                        split->output(2),
                                                                        past_k,
                                                                        past_v,
                                                                        seqlens,
                                                                        total,
                                                                        cos,
                                                                        sin,
                                                                        empty,
                                                                        empty,
                                                                        empty,
                                                                        empty,
                                                                        empty,
                                                                        q_weight,
                                                                        k_weight},
                                                           NUM_HEADS,
                                                           KV_NUM_HEADS,
                                                           0.0f,
                                                           true,
                                                           false,
                                                           0,
                                                           op::internal::GroupQueryAttentionQuantType::NONE,
                                                           op::internal::GroupQueryAttentionQuantType::NONE,
                                                           -1,
                                                           false,
                                                           false,
                                                           true,
                                                           0.0f,
                                                           1e-5f);
    ResultVector results;
    for (size_t i = 0; i < gqa->get_output_size(); ++i)
        results.push_back(std::make_shared<op::v0::Result>(gqa->output(i)));
    return std::make_shared<Model>(results, ParameterVector{qkv, past_k, past_v, seqlens, total, cos, sin});
}

// The QK-Norm chain is emitted in the RMSFusion form, so plugins running RMSFusion after the decomposition get one
// fused RMS per Q and K (f32 compute; f16/bf16 inputs are upcast once, as ORT does), feeding RoPE rather than SDPA.
void check_qk_norm_fuses_to_rms(const element::Type& type) {
    auto model = make_packed_rotary_qk_norm_gqa_model(type);
    pass::Manager manager;
    manager.register_pass<pass::GroupQueryAttentionDecomposition>();
    manager.register_pass<pass::RMSFusion>(false);
    manager.run_passes(model);

    size_t rms_count = 0;
    for (const auto& op : model->get_ordered_ops()) {
        if (const auto rms = as_type_ptr<op::internal::RMS>(op)) {
            ++rms_count;
            EXPECT_EQ(rms->get_epsilon(), static_cast<double>(1e-5f));
            EXPECT_EQ(rms->get_output_element_type(0), element::f32);
            for (const auto& in : rms->output(0).get_target_inputs()) {
                const auto consumer = in.get_node();
                EXPECT_FALSE(is_type<op::v13::ScaledDotProductAttention>(consumer)) << "QK-Norm must precede RoPE";
                EXPECT_EQ(is_type<op::v0::Convert>(consumer), type != element::f32) << consumer;
            }
        }
    }
    EXPECT_EQ(rms_count, 2u);
    EXPECT_EQ(count_ops_of_type<op::v1::ReduceMean>(model), 0u);
}
}  // namespace

TEST(GroupQueryAttentionValues, qk_norm_fuses_to_rms_f32) {
    check_qk_norm_fuses_to_rms(element::f32);
}

TEST(GroupQueryAttentionValues, qk_norm_fuses_to_rms_f16) {
    check_qk_norm_fuses_to_rms(element::f16);
}

namespace {
std::shared_ptr<Model> make_qk_output_gqa_model(op::internal::GroupQueryAttentionQKOutput qk_output) {
    const auto f32 = element::f32;
    const auto q = std::make_shared<op::v0::Parameter>(f32, PartialShape{1, NUM_HEADS, -1, HEAD_SIZE});
    const auto k = std::make_shared<op::v0::Parameter>(f32, PartialShape{1, KV_NUM_HEADS, -1, HEAD_SIZE});
    const auto v = std::make_shared<op::v0::Parameter>(f32, PartialShape{1, KV_NUM_HEADS, -1, HEAD_SIZE});
    const auto past_k = std::make_shared<op::v0::Parameter>(f32, PartialShape{1, KV_NUM_HEADS, -1, HEAD_SIZE});
    const auto past_v = std::make_shared<op::v0::Parameter>(f32, PartialShape{1, KV_NUM_HEADS, -1, HEAD_SIZE});
    const auto seqlens = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{1});
    const auto total = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{});
    const auto gqa = std::make_shared<GroupQueryAttention>(OutputVector{q, k, v, past_k, past_v, seqlens, total},
                                                           NUM_HEADS,
                                                           KV_NUM_HEADS,
                                                           0.0f,
                                                           false,
                                                           false,
                                                           0,
                                                           op::internal::GroupQueryAttentionQuantType::NONE,
                                                           op::internal::GroupQueryAttentionQuantType::NONE,
                                                           -1,
                                                           false,
                                                           false,
                                                           true,
                                                           0.0f,
                                                           1e-6f,
                                                           qk_output);
    ResultVector results;
    for (size_t i = 0; i < gqa->get_output_size(); ++i)
        results.push_back(std::make_shared<op::v0::Result>(gqa->output(i)));
    return std::make_shared<Model>(results, ParameterVector{q, k, v, past_k, past_v, seqlens, total});
}
}  // namespace

// qk_output takes the explicit attention chain (one Q*K^T MatMul shared by the attention and the scores output,
// no SDPA, no KV replication) and exposes the scores sliced to total_sequence_length columns.
TEST(GroupQueryAttentionValues, qk_output_uses_explicit_attention_scores) {
    for (const auto mode : {op::internal::GroupQueryAttentionQKOutput::BEFORE_SOFTMAX,
                            op::internal::GroupQueryAttentionQKOutput::AFTER_SOFTMAX}) {
        auto model = make_qk_output_gqa_model(mode);
        decompose(model);
        EXPECT_EQ(count_ops_of_type<op::v13::ScaledDotProductAttention>(model), 0u);
        EXPECT_EQ(count_ops_of_type<op::v0::MatMul>(model), 2u);
        ASSERT_EQ(model->get_results().size(), 4u);
        const auto padded_scores = model->get_results()[3]->get_input_node_shared_ptr(0);
        ASSERT_TRUE(is_type<op::v0::Concat>(padded_scores)) << padded_scores;
        EXPECT_TRUE(is_type<op::v3::Broadcast>(padded_scores->get_input_node_shared_ptr(1)));
        const auto scores = padded_scores->get_input_node_shared_ptr(0);
        ASSERT_TRUE(is_type<op::v8::Slice>(scores)) << scores;
        const auto source = scores->get_input_node_shared_ptr(0);
        if (mode == op::internal::GroupQueryAttentionQKOutput::AFTER_SOFTMAX) {
            EXPECT_TRUE(is_type<op::v8::Softmax>(source)) << source;
        } else {
            EXPECT_TRUE(is_type<op::v1::Select>(source)) << source;
        }
    }
}

namespace {
// Decomposes a decode GQA with the given batch / past and counts the ops matching the predicate.
size_t count_decomposed_ops(const Dimension& batch,
                            const Dimension& past,
                            const std::function<bool(const std::shared_ptr<ov::Node>&)>& predicate) {
    const auto gqa = make_gqa_op(batch, 1, past, /*window*/ -1, /*swc*/ false);
    ResultVector results;
    for (size_t i = 0; i < gqa->get_output_size(); ++i)
        results.push_back(std::make_shared<op::v0::Result>(gqa->output(i)));
    ParameterVector params;
    for (const auto& in : gqa->input_values())
        params.push_back(as_type_ptr<op::v0::Parameter>(in.get_node_shared_ptr()));
    auto model = std::make_shared<Model>(results, params);
    decompose(model);
    size_t count = 0;
    for (const auto& op : model->get_ordered_ops())
        count += predicate(op) ? 1 : 0;
    return count;
}

// The batched cache write: ScatterUpdate over the cache viewed as [B * Nkv * L, D] rows.
bool is_flat_scatter_update(const std::shared_ptr<ov::Node>& op) {
    return is_type<op::v3::ScatterUpdate>(op) && op->get_input_partial_shape(0).rank() == 2;
}

// The single-batch static cache write: ScatterUpdate on the rank-4 cache along the sequence axis.
bool is_axis_scatter_update(const std::shared_ptr<ov::Node>& op) {
    return is_type<op::v3::ScatterUpdate>(op) && op->get_input_partial_shape(0).rank() == 4;
}
}  // namespace

// A static batch of 1 keeps the scalar-length graph (ScatterUpdate / Slice + Concat, which plugins and the NPU compiler
// pattern-match); any other batch writes each batch's rows with one flat ScatterUpdate per K/V.
TEST(GroupQueryAttentionValues, batch_one_keeps_scalar_cache_update) {
    for (const auto& past : {Dimension(8), Dimension::dynamic()}) {
        EXPECT_EQ(count_decomposed_ops(1, past, is_flat_scatter_update), 0u) << past;
    }
    EXPECT_EQ(count_decomposed_ops(1, 8, is_axis_scatter_update), 2u);
}

TEST(GroupQueryAttentionValues, batched_cache_update_is_per_batch) {
    for (const auto& batch : {Dimension(2), Dimension::dynamic()}) {
        for (const auto& past : {Dimension(8), Dimension::dynamic()}) {
            EXPECT_EQ(count_decomposed_ops(batch, past, is_flat_scatter_update), 2u) << batch << " " << past;
            EXPECT_EQ(count_decomposed_ops(batch, past, is_axis_scatter_update), 0u) << batch << " " << past;
        }
    }
}

// ORT sizes a growing cache's public present to max(past_rows, total_sequence_length) (CheckInputs in
// onnxruntime/contrib_ops/cpu/bert/group_query_attention_helper.h), not to the write window a padded chunk
// actually touches. A sliced present output would hide an undersized buffer, so this evaluates the raw
// (unsliced) decomposed graph with the exact P=3/S=4/Q=2/past_rows=5/total_sequence_length=10 scenario where the
// two differ (write end = 3 + 4 = 7, but ORT's declared capacity is max(5, 10) = 10), and checks both the
// resulting shape and that the unwritten past prefix survives untouched.
TEST(GroupQueryAttentionValues, padded_query_growing_cache_present_keeps_total_sequence_length_capacity) {
    const auto f32 = element::f32;
    constexpr int64_t S = 4;
    constexpr int64_t past_rows = 5;
    constexpr int64_t total_sequence_length = 10;
    constexpr int64_t kept_past = 3;  // P = max(total - Q, 0) = max((seqlens_k + 1) - query_seqlens, 0) = max(5-2,0)

    auto q = std::make_shared<op::v0::Parameter>(f32, PartialShape{Dimension::dynamic(), NUM_HEADS, S, HEAD_SIZE});
    auto k = std::make_shared<op::v0::Parameter>(f32, PartialShape{Dimension::dynamic(), KV_NUM_HEADS, S, HEAD_SIZE});
    auto v = std::make_shared<op::v0::Parameter>(f32, PartialShape{Dimension::dynamic(), KV_NUM_HEADS, S, HEAD_SIZE});
    auto past_key = std::make_shared<op::v0::Parameter>(
        f32,
        PartialShape{Dimension::dynamic(), KV_NUM_HEADS, Dimension::dynamic(), HEAD_SIZE});
    auto past_value = std::make_shared<op::v0::Parameter>(
        f32,
        PartialShape{Dimension::dynamic(), KV_NUM_HEADS, Dimension::dynamic(), HEAD_SIZE});
    auto seqlens_k = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{Dimension::dynamic()});
    auto total_seq = op::v0::Constant::create(element::i32, Shape{}, {total_sequence_length});
    const auto empty = op::v0::Constant::create(element::dynamic, Shape{0}, {});
    OutputVector args{q, k, v, past_key, past_value, seqlens_k, total_seq};
    args.resize(16, empty);
    auto query_seqlens = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{Dimension::dynamic()});
    args.push_back(query_seqlens);

    auto gqa = std::make_shared<GroupQueryAttention>(args,
                                                     NUM_HEADS,
                                                     KV_NUM_HEADS,
                                                     /*scale*/ 0.0f,
                                                     /*do_rotary*/ false,
                                                     /*rotary_interleaved*/ false);
    ASSERT_TRUE(gqa->has_query_seqlens());
    ASSERT_FALSE(gqa->has_static_kv_inputs());

    // Only present_key/present_value are checked, so only they are declared as Results: they don't depend on the
    // attention output, and Model::evaluate only evaluates a Result's ancestors.
    ResultVector results{std::make_shared<op::v0::Result>(gqa->output(1)),
                         std::make_shared<op::v0::Result>(gqa->output(2))};
    ParameterVector params{q, k, v, past_key, past_value, seqlens_k, query_seqlens};
    auto model = std::make_shared<Model>(results, params);
    decompose(model);

    const auto batch = Shape{1};
    const auto q_shape = Shape{1, static_cast<size_t>(NUM_HEADS), S, HEAD_SIZE};
    const auto kv_shape = Shape{1, static_cast<size_t>(KV_NUM_HEADS), S, HEAD_SIZE};
    const auto past_shape = Shape{1, static_cast<size_t>(KV_NUM_HEADS), past_rows, HEAD_SIZE};

    std::vector<float> q_data(shape_size(q_shape), 0.5f);
    std::vector<float> new_k_data(shape_size(kv_shape));
    std::vector<float> new_v_data(shape_size(kv_shape));
    for (int64_t row = 0; row < S; ++row)
        for (int64_t col = 0; col < HEAD_SIZE; ++col) {
            new_k_data[row * HEAD_SIZE + col] = 100.0f + static_cast<float>(row);
            new_v_data[row * HEAD_SIZE + col] = 200.0f + static_cast<float>(row);
        }
    std::vector<float> past_k_data(shape_size(past_shape));
    std::vector<float> past_v_data(shape_size(past_shape));
    for (int64_t row = 0; row < past_rows; ++row)
        for (int64_t col = 0; col < HEAD_SIZE; ++col) {
            past_k_data[row * HEAD_SIZE + col] = static_cast<float>(row);
            past_v_data[row * HEAD_SIZE + col] = static_cast<float>(row);
        }
    std::vector<int32_t> seqlens_k_data{4};
    std::vector<int32_t> query_seqlens_data{2};

    ov::TensorVector inputs{ov::Tensor(f32, q_shape, q_data.data()),
                            ov::Tensor(f32, kv_shape, new_k_data.data()),
                            ov::Tensor(f32, kv_shape, new_v_data.data()),
                            ov::Tensor(f32, past_shape, past_k_data.data()),
                            ov::Tensor(f32, past_shape, past_v_data.data()),
                            ov::Tensor(element::i32, batch, seqlens_k_data.data()),
                            ov::Tensor(element::i32, batch, query_seqlens_data.data())};
    ov::TensorVector outputs(model->get_output_size());
    ASSERT_TRUE(model->evaluate(outputs, inputs));

    const auto expected_present_shape = Shape{1, static_cast<size_t>(KV_NUM_HEADS), total_sequence_length, HEAD_SIZE};
    EXPECT_EQ(outputs[0].get_shape(), expected_present_shape)
        << "unsliced present_key must follow total_sequence_length";
    EXPECT_EQ(outputs[1].get_shape(), expected_present_shape)
        << "unsliced present_value must follow total_sequence_length";

    const auto* present_key = outputs[0].data<float>();
    const auto* present_value = outputs[1].data<float>();
    // Rows before the write window (the unwritten past prefix) must survive untouched.
    for (int64_t row = 0; row < kept_past; ++row) {
        EXPECT_FLOAT_EQ(present_key[row * HEAD_SIZE], static_cast<float>(row))
            << "past prefix row " << row << " clobbered";
        EXPECT_FLOAT_EQ(present_value[row * HEAD_SIZE], static_cast<float>(row))
            << "past prefix row " << row << " clobbered";
    }
    // [kept_past, total) must hold the valid rows of the new chunk, overwriting any stale past rows in the overlap
    // (the padded rows beyond total are unspecified).
    for (int64_t row = 0; row < query_seqlens_data[0]; ++row) {
        EXPECT_FLOAT_EQ(present_key[(kept_past + row) * HEAD_SIZE], 100.0f + static_cast<float>(row))
            << "new chunk row " << row << " not written at kept_past + row";
        EXPECT_FLOAT_EQ(present_value[(kept_past + row) * HEAD_SIZE], 200.0f + static_cast<float>(row))
            << "new chunk row " << row << " not written at kept_past + row";
    }
}

// Same scenario as above but with a statically-known batch of 1 for Q/K/V/past, which routes through the scalar
// construct_kvcache (ScatterUpdate/Slice+Concat) path instead of construct_batched_kvcache's flat per-batch
// ScatterUpdate -- a separate resize_kv_to_capacity call site the dynamic-batch test above never exercises.
TEST(GroupQueryAttentionValues, padded_query_growing_cache_present_keeps_total_sequence_length_capacity_static_batch) {
    const auto f32 = element::f32;
    constexpr int64_t S = 4;
    constexpr int64_t past_rows = 5;
    constexpr int64_t total_sequence_length = 10;
    constexpr int64_t kept_past = 3;  // P = max(total - Q, 0) = max((seqlens_k + 1) - query_seqlens, 0) = max(5-2,0)

    auto q = std::make_shared<op::v0::Parameter>(f32, PartialShape{1, NUM_HEADS, S, HEAD_SIZE});
    auto k = std::make_shared<op::v0::Parameter>(f32, PartialShape{1, KV_NUM_HEADS, S, HEAD_SIZE});
    auto v = std::make_shared<op::v0::Parameter>(f32, PartialShape{1, KV_NUM_HEADS, S, HEAD_SIZE});
    auto past_key =
        std::make_shared<op::v0::Parameter>(f32, PartialShape{1, KV_NUM_HEADS, Dimension::dynamic(), HEAD_SIZE});
    auto past_value =
        std::make_shared<op::v0::Parameter>(f32, PartialShape{1, KV_NUM_HEADS, Dimension::dynamic(), HEAD_SIZE});
    auto seqlens_k = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{1});
    auto total_seq = op::v0::Constant::create(element::i32, Shape{}, {total_sequence_length});
    const auto empty = op::v0::Constant::create(element::dynamic, Shape{0}, {});
    OutputVector args{q, k, v, past_key, past_value, seqlens_k, total_seq};
    args.resize(16, empty);
    auto query_seqlens = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{1});
    args.push_back(query_seqlens);

    auto gqa = std::make_shared<GroupQueryAttention>(args,
                                                     NUM_HEADS,
                                                     KV_NUM_HEADS,
                                                     /*scale*/ 0.0f,
                                                     /*do_rotary*/ false,
                                                     /*rotary_interleaved*/ false);
    ASSERT_TRUE(gqa->has_query_seqlens());
    ASSERT_FALSE(gqa->has_static_kv_inputs());

    ResultVector results{std::make_shared<op::v0::Result>(gqa->output(1)),
                         std::make_shared<op::v0::Result>(gqa->output(2))};
    ParameterVector params{q, k, v, past_key, past_value, seqlens_k, query_seqlens};
    auto model = std::make_shared<Model>(results, params);
    decompose(model);

    // A static batch of 1 must take the scalar cache-update path (no per-batch flat ScatterUpdate).
    size_t flat_scatter_count = 0;
    for (const auto& op : model->get_ordered_ops())
        flat_scatter_count += is_flat_scatter_update(op) ? 1 : 0;
    EXPECT_EQ(flat_scatter_count, 0u);

    const auto batch = Shape{1};
    const auto q_shape = Shape{1, static_cast<size_t>(NUM_HEADS), S, HEAD_SIZE};
    const auto kv_shape = Shape{1, static_cast<size_t>(KV_NUM_HEADS), S, HEAD_SIZE};
    const auto past_shape = Shape{1, static_cast<size_t>(KV_NUM_HEADS), past_rows, HEAD_SIZE};

    std::vector<float> q_data(shape_size(q_shape), 0.5f);
    std::vector<float> new_k_data(shape_size(kv_shape));
    std::vector<float> new_v_data(shape_size(kv_shape));
    for (int64_t row = 0; row < S; ++row)
        for (int64_t col = 0; col < HEAD_SIZE; ++col) {
            new_k_data[row * HEAD_SIZE + col] = 100.0f + static_cast<float>(row);
            new_v_data[row * HEAD_SIZE + col] = 200.0f + static_cast<float>(row);
        }
    std::vector<float> past_k_data(shape_size(past_shape));
    std::vector<float> past_v_data(shape_size(past_shape));
    for (int64_t row = 0; row < past_rows; ++row)
        for (int64_t col = 0; col < HEAD_SIZE; ++col) {
            past_k_data[row * HEAD_SIZE + col] = static_cast<float>(row);
            past_v_data[row * HEAD_SIZE + col] = static_cast<float>(row);
        }
    std::vector<int32_t> seqlens_k_data{4};
    std::vector<int32_t> query_seqlens_data{2};

    ov::TensorVector inputs{ov::Tensor(f32, q_shape, q_data.data()),
                            ov::Tensor(f32, kv_shape, new_k_data.data()),
                            ov::Tensor(f32, kv_shape, new_v_data.data()),
                            ov::Tensor(f32, past_shape, past_k_data.data()),
                            ov::Tensor(f32, past_shape, past_v_data.data()),
                            ov::Tensor(element::i32, batch, seqlens_k_data.data()),
                            ov::Tensor(element::i32, batch, query_seqlens_data.data())};
    ov::TensorVector outputs(model->get_output_size());
    ASSERT_TRUE(model->evaluate(outputs, inputs));

    const auto expected_present_shape = Shape{1, static_cast<size_t>(KV_NUM_HEADS), total_sequence_length, HEAD_SIZE};
    EXPECT_EQ(outputs[0].get_shape(), expected_present_shape)
        << "unsliced present_key must follow total_sequence_length";
    EXPECT_EQ(outputs[1].get_shape(), expected_present_shape)
        << "unsliced present_value must follow total_sequence_length";

    const auto* present_key = outputs[0].data<float>();
    const auto* present_value = outputs[1].data<float>();
    for (int64_t row = 0; row < kept_past; ++row) {
        EXPECT_FLOAT_EQ(present_key[row * HEAD_SIZE], static_cast<float>(row))
            << "past prefix row " << row << " clobbered";
        EXPECT_FLOAT_EQ(present_value[row * HEAD_SIZE], static_cast<float>(row))
            << "past prefix row " << row << " clobbered";
    }
    for (int64_t row = 0; row < query_seqlens_data[0]; ++row) {
        EXPECT_FLOAT_EQ(present_key[(kept_past + row) * HEAD_SIZE], 100.0f + static_cast<float>(row))
            << "new chunk row " << row << " not written at kept_past + row";
        EXPECT_FLOAT_EQ(present_value[(kept_past + row) * HEAD_SIZE], 200.0f + static_cast<float>(row))
            << "new chunk row " << row << " not written at kept_past + row";
    }
}

// qk_output is laid out over total_sequence_length too: a padded chunk's total_sequence_length can exceed the
// tight attention buffer the same way it can exceed the present cache, so the shared QK scores need the same
// zero-padded tail instead of Slice silently returning fewer columns than declared.
TEST(GroupQueryAttentionValues, padded_query_qk_output_keeps_total_sequence_length_capacity) {
    for (const auto mode : {op::internal::GroupQueryAttentionQKOutput::BEFORE_SOFTMAX,
                            op::internal::GroupQueryAttentionQKOutput::AFTER_SOFTMAX}) {
        const auto f32 = element::f32;
        constexpr int64_t S = 4;
        constexpr int64_t past_rows = 5;
        constexpr int64_t total_sequence_length = 10;
        constexpr int64_t attention_cols = 7;  // kept_past(3) + S(4): the tight attention buffer this step writes

        auto q = std::make_shared<op::v0::Parameter>(f32, PartialShape{Dimension::dynamic(), NUM_HEADS, S, HEAD_SIZE});
        auto k =
            std::make_shared<op::v0::Parameter>(f32, PartialShape{Dimension::dynamic(), KV_NUM_HEADS, S, HEAD_SIZE});
        auto v =
            std::make_shared<op::v0::Parameter>(f32, PartialShape{Dimension::dynamic(), KV_NUM_HEADS, S, HEAD_SIZE});
        auto past_key = std::make_shared<op::v0::Parameter>(
            f32,
            PartialShape{Dimension::dynamic(), KV_NUM_HEADS, Dimension::dynamic(), HEAD_SIZE});
        auto past_value = std::make_shared<op::v0::Parameter>(
            f32,
            PartialShape{Dimension::dynamic(), KV_NUM_HEADS, Dimension::dynamic(), HEAD_SIZE});
        auto seqlens_k = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{Dimension::dynamic()});
        auto total_seq = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{});
        const auto empty = op::v0::Constant::create(element::dynamic, Shape{0}, {});
        OutputVector args{q, k, v, past_key, past_value, seqlens_k, total_seq};
        args.resize(16, empty);
        auto query_seqlens = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{1});
        args.push_back(query_seqlens);

        auto gqa = std::make_shared<GroupQueryAttention>(args,
                                                         NUM_HEADS,
                                                         KV_NUM_HEADS,
                                                         /*scale*/ 0.0f,
                                                         /*do_rotary*/ false,
                                                         /*rotary_interleaved*/ false,
                                                         /*kv_cache_bit_width*/ 0,
                                                         op::internal::GroupQueryAttentionQuantType::NONE,
                                                         op::internal::GroupQueryAttentionQuantType::NONE,
                                                         /*local_window_size*/ -1,
                                                         /*sliding_window_cache*/ false,
                                                         /*smooth_softmax*/ false,
                                                         /*causal*/ true,
                                                         /*softcap*/ 0.0f,
                                                         /*qk_norm_epsilon*/ 1e-6f,
                                                         mode);
        ASSERT_TRUE(gqa->has_query_seqlens());

        // Only the QK scores output is checked, so only it is declared as a Result.
        ResultVector results{std::make_shared<op::v0::Result>(gqa->output(3))};
        ParameterVector params{q, k, v, past_key, past_value, seqlens_k, total_seq, query_seqlens};
        auto model = std::make_shared<Model>(results, params);
        decompose(model);

        const auto q_shape = Shape{1, static_cast<size_t>(NUM_HEADS), S, HEAD_SIZE};
        const auto kv_shape = Shape{1, static_cast<size_t>(KV_NUM_HEADS), S, HEAD_SIZE};
        const auto past_shape = Shape{1, static_cast<size_t>(KV_NUM_HEADS), past_rows, HEAD_SIZE};
        std::vector<float> q_data(shape_size(q_shape), 0.1f);
        std::vector<float> k_data(shape_size(kv_shape), 0.1f);
        std::vector<float> v_data(shape_size(kv_shape), 0.1f);
        std::vector<float> past_k_data(shape_size(past_shape), 0.1f);
        std::vector<float> past_v_data(shape_size(past_shape), 0.1f);
        std::vector<int32_t> seqlens_k_data{4};
        std::vector<int32_t> total_seq_data{total_sequence_length};
        std::vector<int32_t> query_seqlens_data{2};

        ov::TensorVector inputs{ov::Tensor(f32, q_shape, q_data.data()),
                                ov::Tensor(f32, kv_shape, k_data.data()),
                                ov::Tensor(f32, kv_shape, v_data.data()),
                                ov::Tensor(f32, past_shape, past_k_data.data()),
                                ov::Tensor(f32, past_shape, past_v_data.data()),
                                ov::Tensor(element::i32, Shape{1}, seqlens_k_data.data()),
                                ov::Tensor(element::i32, Shape{}, total_seq_data.data()),
                                ov::Tensor(element::i32, Shape{1}, query_seqlens_data.data())};
        ov::TensorVector outputs(1);
        ASSERT_TRUE(model->evaluate(outputs, inputs));

        const auto expected_shape = Shape{1, static_cast<size_t>(NUM_HEADS), S, total_sequence_length};
        EXPECT_EQ(outputs[0].get_shape(), expected_shape) << "qk_output must follow total_sequence_length";

        const auto* scores = outputs[0].data<float>();
        for (int64_t head = 0; head < NUM_HEADS; ++head) {
            for (int64_t row = 0; row < S; ++row) {
                for (int64_t col = attention_cols; col < total_sequence_length; ++col) {
                    const auto idx = ((head * S + row) * total_sequence_length) + col;
                    EXPECT_FLOAT_EQ(scores[idx], 0.0f)
                        << "qk_output column " << col << " beyond the attention buffer must be zero-padded";
                }
            }
        }
    }
}

// A preallocated cache with a dynamic batch is written in place: the decomposed present keeps the op's inferred
// capacity (no Concat growth).
TEST(GroupQueryAttentionValues, batched_fixed_capacity_cache_keeps_capacity) {
    const auto gqa = make_gqa_op(Dimension::dynamic(), 1, 8, /*window*/ -1, /*swc*/ false);
    const auto inferred_present = gqa->get_output_partial_shape(1);
    ASSERT_EQ(inferred_present[2], Dimension(8));
    ResultVector results;
    for (size_t i = 0; i < gqa->get_output_size(); ++i)
        results.push_back(std::make_shared<op::v0::Result>(gqa->output(i)));
    ParameterVector params;
    for (const auto& in : gqa->input_values())
        params.push_back(as_type_ptr<op::v0::Parameter>(in.get_node_shared_ptr()));
    auto model = std::make_shared<Model>(results, params);
    decompose(model);
    EXPECT_EQ(model->get_results()[1]->get_input_partial_shape(0), inferred_present);
    EXPECT_EQ(model->get_results()[2]->get_input_partial_shape(0), inferred_present);
    // A cache-growth Concat would join rank-4 [B, Nkv, L, D] tensors on the sequence axis (the rank-5 KV-head
    // replication Concat is unrelated).
    for (const auto& op : model->get_ordered_ops()) {
        if (const auto concat = as_type_ptr<op::v0::Concat>(op)) {
            EXPECT_FALSE(concat->get_output_partial_shape(0).rank() == 4 && concat->get_axis() == 2)
                << "fixed-capacity cache must not grow by Concat: " << concat;
        }
    }
}

// A fully static padded chunk (query_seqlens) whose total_sequence_length exceeds the declared fixed
// capacity must still grow to max(past_rows, total_sequence_length), with the scatter writing into the
// grown buffer (not past_key directly, which would run out of bounds) and the unwritten tail zeroed.
TEST(GroupQueryAttentionValues, padded_query_static_capacity_grows_and_sanitizes_unwritten_tail) {
    const auto f32 = element::f32;
    constexpr int64_t S = 4;
    constexpr int64_t past_rows = 8;
    constexpr int64_t total_sequence_length = 12;

    auto q = std::make_shared<op::v0::Parameter>(f32, PartialShape{1, NUM_HEADS, S, HEAD_SIZE});
    auto k = std::make_shared<op::v0::Parameter>(f32, PartialShape{1, KV_NUM_HEADS, S, HEAD_SIZE});
    auto v = std::make_shared<op::v0::Parameter>(f32, PartialShape{1, KV_NUM_HEADS, S, HEAD_SIZE});
    auto past_key = std::make_shared<op::v0::Parameter>(f32, PartialShape{1, KV_NUM_HEADS, past_rows, HEAD_SIZE});
    auto past_value = std::make_shared<op::v0::Parameter>(f32, PartialShape{1, KV_NUM_HEADS, past_rows, HEAD_SIZE});
    auto seqlens_k = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{1});
    auto total_seq = op::v0::Constant::create(element::i32, Shape{}, {total_sequence_length});
    const auto empty = op::v0::Constant::create(element::dynamic, Shape{0}, {});
    OutputVector args{q, k, v, past_key, past_value, seqlens_k, total_seq};
    args.resize(16, empty);
    auto query_seqlens = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{1});
    args.push_back(query_seqlens);

    auto gqa = std::make_shared<GroupQueryAttention>(args, NUM_HEADS, KV_NUM_HEADS, 0.0f, false, false);
    ASSERT_TRUE(gqa->has_query_seqlens());
    ASSERT_TRUE(gqa->has_static_kv_inputs());
    ASSERT_EQ(gqa->get_output_partial_shape(1), (PartialShape{1, KV_NUM_HEADS, total_sequence_length, HEAD_SIZE}));

    ResultVector results{std::make_shared<op::v0::Result>(gqa->output(1)),
                         std::make_shared<op::v0::Result>(gqa->output(2))};
    ParameterVector params{q, k, v, past_key, past_value, seqlens_k, query_seqlens};
    auto model = std::make_shared<Model>(results, params);
    decompose(model);
    EXPECT_EQ(model->get_results()[0]->get_input_partial_shape(0),
              (PartialShape{1, KV_NUM_HEADS, total_sequence_length, HEAD_SIZE}));

    bool scatter_into_past_key_directly = false;
    bool found_capacity_concat = false;
    bool found_sanitize_select = false;
    for (const auto& op : model->get_ordered_ops()) {
        if (const auto su = as_type_ptr<op::v3::ScatterUpdate>(op)) {
            scatter_into_past_key_directly |= su->get_input_node_shared_ptr(0) == past_key;
        }
        if (const auto concat = as_type_ptr<op::v0::Concat>(op)) {
            found_capacity_concat |= concat->get_output_partial_shape(0).rank() == 4 && concat->get_axis() == 2;
        }
        if (const auto select = as_type_ptr<op::v1::Select>(op)) {
            const auto zero_const = as_type_ptr<op::v0::Constant>(select->get_input_node_shared_ptr(2));
            found_sanitize_select |= zero_const && zero_const->get_shape().empty();
        }
    }
    EXPECT_FALSE(scatter_into_past_key_directly)
        << "scatter must target the capacity-grown buffer, not past_key directly (out-of-bounds indices)";
    EXPECT_TRUE(found_capacity_concat) << "present must grow via Concat to reach total_sequence_length";
    EXPECT_TRUE(found_sanitize_select)
        << "unwritten capacity tail must be zeroed so NaN filler can't leak through softmax";
}

// When the declared capacity already covers a constant total_sequence_length, resize_kv_to_capacity must
// fold away instead of building a Slice/Broadcast/Concat that would just reproduce its input: the scatter
// writes directly into past_key/past_value, same as the no-total_sequence_length fast path.
TEST(GroupQueryAttentionValues, padded_query_static_capacity_already_sufficient_skips_resize) {
    const auto f32 = element::f32;
    constexpr int64_t S = 4;
    constexpr int64_t past_rows = 8;
    constexpr int64_t total_sequence_length = 8;

    auto q = std::make_shared<op::v0::Parameter>(f32, PartialShape{1, NUM_HEADS, S, HEAD_SIZE});
    auto k = std::make_shared<op::v0::Parameter>(f32, PartialShape{1, KV_NUM_HEADS, S, HEAD_SIZE});
    auto v = std::make_shared<op::v0::Parameter>(f32, PartialShape{1, KV_NUM_HEADS, S, HEAD_SIZE});
    auto past_key = std::make_shared<op::v0::Parameter>(f32, PartialShape{1, KV_NUM_HEADS, past_rows, HEAD_SIZE});
    auto past_value = std::make_shared<op::v0::Parameter>(f32, PartialShape{1, KV_NUM_HEADS, past_rows, HEAD_SIZE});
    auto seqlens_k = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{1});
    auto total_seq = op::v0::Constant::create(element::i32, Shape{}, {total_sequence_length});
    const auto empty = op::v0::Constant::create(element::dynamic, Shape{0}, {});
    OutputVector args{q, k, v, past_key, past_value, seqlens_k, total_seq};
    args.resize(16, empty);
    auto query_seqlens = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{1});
    args.push_back(query_seqlens);

    auto gqa = std::make_shared<GroupQueryAttention>(args, NUM_HEADS, KV_NUM_HEADS, 0.0f, false, false);
    ASSERT_TRUE(gqa->has_query_seqlens());
    ASSERT_TRUE(gqa->has_static_kv_inputs());
    ASSERT_EQ(gqa->get_output_partial_shape(1), (PartialShape{1, KV_NUM_HEADS, past_rows, HEAD_SIZE}));

    ResultVector results{std::make_shared<op::v0::Result>(gqa->output(1)),
                         std::make_shared<op::v0::Result>(gqa->output(2))};
    ParameterVector params{q, k, v, past_key, past_value, seqlens_k, query_seqlens};
    auto model = std::make_shared<Model>(results, params);
    decompose(model);

    bool scatter_into_past_key_directly = false;
    bool found_capacity_concat = false;
    for (const auto& op : model->get_ordered_ops()) {
        if (const auto su = as_type_ptr<op::v3::ScatterUpdate>(op)) {
            scatter_into_past_key_directly |= su->get_input_node_shared_ptr(0) == past_key;
        }
        if (const auto concat = as_type_ptr<op::v0::Concat>(op)) {
            found_capacity_concat |= concat->get_output_partial_shape(0).rank() == 4 && concat->get_axis() == 2;
        }
    }
    EXPECT_TRUE(scatter_into_past_key_directly)
        << "an already-sufficient static capacity should scatter straight into past_key, no resize needed";
    EXPECT_FALSE(found_capacity_concat) << "resize_kv_to_capacity must fold away as a no-op, not build a Concat";
}

// Same hazard as padded_query_static_capacity_grows_and_sanitizes_unwritten_tail, through the batched writer
// (dynamic batch) instead of the scalar one.
TEST(GroupQueryAttentionValues, padded_query_batched_static_capacity_sanitizes_unwritten_tail) {
    const auto f32 = element::f32;
    constexpr int64_t S = 4;
    constexpr int64_t past_rows = 8;

    auto q = std::make_shared<op::v0::Parameter>(f32, PartialShape{Dimension::dynamic(), NUM_HEADS, S, HEAD_SIZE});
    auto k = std::make_shared<op::v0::Parameter>(f32, PartialShape{Dimension::dynamic(), KV_NUM_HEADS, S, HEAD_SIZE});
    auto v = std::make_shared<op::v0::Parameter>(f32, PartialShape{Dimension::dynamic(), KV_NUM_HEADS, S, HEAD_SIZE});
    auto past_key =
        std::make_shared<op::v0::Parameter>(f32,
                                            PartialShape{Dimension::dynamic(), KV_NUM_HEADS, past_rows, HEAD_SIZE});
    auto past_value =
        std::make_shared<op::v0::Parameter>(f32,
                                            PartialShape{Dimension::dynamic(), KV_NUM_HEADS, past_rows, HEAD_SIZE});
    auto seqlens_k = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{Dimension::dynamic()});
    auto total_seq = op::v0::Constant::create(element::i32, Shape{}, {past_rows});
    const auto empty = op::v0::Constant::create(element::dynamic, Shape{0}, {});
    OutputVector args{q, k, v, past_key, past_value, seqlens_k, total_seq};
    args.resize(16, empty);
    auto query_seqlens = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{Dimension::dynamic()});
    args.push_back(query_seqlens);

    auto gqa = std::make_shared<GroupQueryAttention>(args, NUM_HEADS, KV_NUM_HEADS, 0.0f, false, false);
    ASSERT_TRUE(gqa->has_query_seqlens());
    ASSERT_TRUE(gqa->has_static_kv_inputs());

    ResultVector results{std::make_shared<op::v0::Result>(gqa->output(1)),
                         std::make_shared<op::v0::Result>(gqa->output(2))};
    ParameterVector params{q, k, v, past_key, past_value, seqlens_k, query_seqlens};
    auto model = std::make_shared<Model>(results, params);
    decompose(model);

    bool found_sanitize_select = false;
    for (const auto& op : model->get_ordered_ops()) {
        if (const auto select = as_type_ptr<op::v1::Select>(op)) {
            const auto zero_const = as_type_ptr<op::v0::Constant>(select->get_input_node_shared_ptr(2));
            found_sanitize_select |= zero_const && zero_const->get_shape().empty();
        }
    }
    EXPECT_TRUE(found_sanitize_select)
        << "batched writer must also zero the unwritten capacity tail so NaN filler can't leak through softmax";
}

// Batched growth without query_seqlens: unused past rows of a shorter batch must not reach attention, while
// present keeps the buffer as written.
TEST(GroupQueryAttentionValues, batched_present_growth_sanitizes_attention_inputs_only) {
    using op::internal::GroupQueryAttentionPresentKV;
    const auto f32 = element::f32;
    constexpr int64_t past_rows = 4;

    auto q = std::make_shared<op::v0::Parameter>(f32, PartialShape{Dimension::dynamic(), NUM_HEADS, 1, HEAD_SIZE});
    auto k = std::make_shared<op::v0::Parameter>(f32, PartialShape{Dimension::dynamic(), KV_NUM_HEADS, 1, HEAD_SIZE});
    auto v = std::make_shared<op::v0::Parameter>(f32, PartialShape{Dimension::dynamic(), KV_NUM_HEADS, 1, HEAD_SIZE});
    auto past_key =
        std::make_shared<op::v0::Parameter>(f32,
                                            PartialShape{Dimension::dynamic(), KV_NUM_HEADS, past_rows, HEAD_SIZE});
    auto past_value =
        std::make_shared<op::v0::Parameter>(f32,
                                            PartialShape{Dimension::dynamic(), KV_NUM_HEADS, past_rows, HEAD_SIZE});
    auto seqlens_k = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{Dimension::dynamic()});
    auto total_seq = std::make_shared<op::v0::Parameter>(element::i32, Shape{});
    const auto empty = op::v0::Constant::create(element::dynamic, Shape{0}, {});
    OutputVector args{q, k, v, past_key, past_value, seqlens_k, total_seq};
    args.resize(16, empty);

    auto gqa = std::make_shared<GroupQueryAttention>(args,
                                                     NUM_HEADS,
                                                     KV_NUM_HEADS,
                                                     0.0f,
                                                     false,
                                                     false,
                                                     0,
                                                     op::internal::GroupQueryAttentionQuantType::NONE,
                                                     op::internal::GroupQueryAttentionQuantType::NONE,
                                                     -1,
                                                     false,
                                                     false,
                                                     true,
                                                     0.0f,
                                                     1e-6f,
                                                     op::internal::GroupQueryAttentionQKOutput::NONE,
                                                     GroupQueryAttentionPresentKV::RUNTIME);
    ASSERT_FALSE(gqa->has_query_seqlens());
    ASSERT_EQ(gqa->get_present_kv(), GroupQueryAttentionPresentKV::RUNTIME);

    ResultVector results{std::make_shared<op::v0::Result>(gqa->output(0)),
                         std::make_shared<op::v0::Result>(gqa->output(1)),
                         std::make_shared<op::v0::Result>(gqa->output(2))};
    auto model = std::make_shared<Model>(results, ParameterVector{q, k, v, past_key, past_value, seqlens_k, total_seq});
    decompose(model);

    const auto is_sanitize_select = [](const std::shared_ptr<Node>& node) {
        const auto select = as_type_ptr<op::v1::Select>(node);
        if (!select) {
            return false;
        }
        const auto zero_const = as_type_ptr<op::v0::Constant>(select->get_input_node_shared_ptr(2));
        return zero_const && zero_const->get_shape().empty();
    };
    bool found_sanitize_select = false;
    for (const auto& op : model->get_ordered_ops()) {
        found_sanitize_select |= is_sanitize_select(op);
    }
    EXPECT_TRUE(found_sanitize_select) << "unused cache rows of a shorter batch must be zeroed before attention";
    EXPECT_FALSE(is_sanitize_select(model->get_results()[1]->get_input_node_shared_ptr(0)));
    EXPECT_FALSE(is_sanitize_select(model->get_results()[2]->get_input_node_shared_ptr(0)));
}

TEST(GroupQueryAttentionValues, padded_query_batched_dynamic_capacity_sanitizes_unwritten_tail) {
    const auto f32 = element::f32;
    constexpr int64_t S = 4;

    auto q = std::make_shared<op::v0::Parameter>(f32, PartialShape{Dimension::dynamic(), NUM_HEADS, S, HEAD_SIZE});
    auto k = std::make_shared<op::v0::Parameter>(f32, PartialShape{Dimension::dynamic(), KV_NUM_HEADS, S, HEAD_SIZE});
    auto v = std::make_shared<op::v0::Parameter>(f32, PartialShape{Dimension::dynamic(), KV_NUM_HEADS, S, HEAD_SIZE});
    auto past_key = std::make_shared<op::v0::Parameter>(
        f32,
        PartialShape{Dimension::dynamic(), KV_NUM_HEADS, Dimension::dynamic(), HEAD_SIZE});
    auto past_value = std::make_shared<op::v0::Parameter>(
        f32,
        PartialShape{Dimension::dynamic(), KV_NUM_HEADS, Dimension::dynamic(), HEAD_SIZE});
    auto seqlens_k = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{Dimension::dynamic()});
    auto total_seq = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{});
    const auto empty = op::v0::Constant::create(element::dynamic, Shape{0}, {});
    OutputVector args{q, k, v, past_key, past_value, seqlens_k, total_seq};
    args.resize(16, empty);
    auto query_seqlens = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{Dimension::dynamic()});
    args.push_back(query_seqlens);

    auto gqa = std::make_shared<GroupQueryAttention>(args, NUM_HEADS, KV_NUM_HEADS, 0.0f, false, false);
    ASSERT_TRUE(gqa->has_query_seqlens());
    ASSERT_FALSE(gqa->has_static_kv_inputs());

    ResultVector results{std::make_shared<op::v0::Result>(gqa->output(1)),
                         std::make_shared<op::v0::Result>(gqa->output(2))};
    ParameterVector params{q, k, v, past_key, past_value, seqlens_k, total_seq, query_seqlens};
    auto model = std::make_shared<Model>(results, params);
    decompose(model);

    bool found_sanitize_select = false;
    for (const auto& op : model->get_ordered_ops()) {
        if (const auto select = as_type_ptr<op::v1::Select>(op)) {
            const auto zero_const = as_type_ptr<op::v0::Constant>(select->get_input_node_shared_ptr(2));
            found_sanitize_select |= zero_const && zero_const->get_shape().empty();
        }
    }
    EXPECT_TRUE(found_sanitize_select) << "batched writer's dynamic-capacity (Concat-grown) buffer must also zero "
                                          "the unwritten tail so a garbage past Parameter can't leak NaN through "
                                          "softmax";
}

// resize_kv_to_capacity's no-op fold must trim an OVERSIZED buffer down to capacity, not just skip when the
// buffer already covers it: batch 2 (triggers the batched writer) with a dynamic query sequence_length
// (has_static_kv_inputs() is false even though K/V/past rows are all static) builds a 12-row Concat-grown
// buffer (8 past + 4 current) against a constant total_sequence_length=8, so present must still come out at
// exactly 8 rows, not the unsliced 12.
TEST(GroupQueryAttentionValues, padded_query_batched_oversized_buffer_still_trims_to_capacity) {
    const auto f32 = element::f32;
    constexpr int64_t S = 4;
    constexpr int64_t past_rows = 8;
    constexpr int64_t total_sequence_length = 8;

    auto q = std::make_shared<op::v0::Parameter>(f32, PartialShape{2, NUM_HEADS, Dimension::dynamic(), HEAD_SIZE});
    auto k = std::make_shared<op::v0::Parameter>(f32, PartialShape{2, KV_NUM_HEADS, S, HEAD_SIZE});
    auto v = std::make_shared<op::v0::Parameter>(f32, PartialShape{2, KV_NUM_HEADS, S, HEAD_SIZE});
    auto past_key = std::make_shared<op::v0::Parameter>(f32, PartialShape{2, KV_NUM_HEADS, past_rows, HEAD_SIZE});
    auto past_value = std::make_shared<op::v0::Parameter>(f32, PartialShape{2, KV_NUM_HEADS, past_rows, HEAD_SIZE});
    auto seqlens_k = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{2});
    auto total_seq = op::v0::Constant::create(element::i32, Shape{}, {total_sequence_length});
    const auto empty = op::v0::Constant::create(element::dynamic, Shape{0}, {});
    OutputVector args{q, k, v, past_key, past_value, seqlens_k, total_seq};
    args.resize(16, empty);
    auto query_seqlens = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{2});
    args.push_back(query_seqlens);

    auto gqa = std::make_shared<GroupQueryAttention>(args, NUM_HEADS, KV_NUM_HEADS, 0.0f, false, false);
    ASSERT_TRUE(gqa->has_query_seqlens());
    ASSERT_FALSE(gqa->has_static_kv_inputs());

    ResultVector results{std::make_shared<op::v0::Result>(gqa->output(1)),
                         std::make_shared<op::v0::Result>(gqa->output(2))};
    ParameterVector params{q, k, v, past_key, past_value, seqlens_k, query_seqlens};
    auto model = std::make_shared<Model>(results, params);
    decompose(model);

    EXPECT_EQ(model->get_results()[0]->get_input_partial_shape(0),
              (PartialShape{2, KV_NUM_HEADS, total_sequence_length, HEAD_SIZE}))
        << "an oversized Concat-grown buffer (12 rows) must still be trimmed to capacity (8), not returned as-is";
}
