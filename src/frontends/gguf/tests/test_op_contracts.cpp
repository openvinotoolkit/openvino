// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Conversion contracts that must come from the decoder rather than from operand shapes:
//   - GET_ROWS broadcasts one table slice only for a declared "shared_table";
//   - SET_ROWS writes whole tokens in place only for a declared "whole_token_write";
//   - a ranged FILL (recurrent-state reset) updates its storage in place like a ranged SCALE;
//   - IM2COL_3D rejects invalid parameters before its size arithmetic.

#include <memory>
#include <string>
#include <vector>

#include "common_test_utils/test_assertions.hpp"
#include "op_test_utils.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/scatter_update.hpp"

using namespace ov_gguf_test;

namespace {

// A decoder that visits several op nodes, with the model inputs of the first node's builder.
class GraphDecoder : public SingleOpDecoder {
public:
    GraphDecoder(const std::shared_ptr<GgufDecoder>& inputs,
                 std::vector<std::shared_ptr<GgufDecoder>> nodes,
                 std::vector<std::string> outputs)
        : SingleOpDecoder(*std::dynamic_pointer_cast<SingleOpDecoder>(inputs)),
          m_nodes(std::move(nodes)),
          m_outputs(std::move(outputs)) {}

    void visit_subgraph(std::function<void(std::shared_ptr<GgufDecoder>)> visitor) const override {
        for (const auto& node : m_nodes)
            visitor(node);
    }

    std::vector<std::string> get_model_output_names() const override {
        return m_outputs;
    }

private:
    std::vector<std::shared_ptr<GgufDecoder>> m_nodes;
    std::vector<std::string> m_outputs;
};

bool writes_parameter_in_place(const std::shared_ptr<ov::Model>& model) {
    for (const auto& node : model->get_ops()) {
        if (ov::is_type<ov::op::v3::ScatterUpdate>(node) &&
            ov::is_type<ov::op::v0::Parameter>(node->get_input_node_shared_ptr(0)))
            return true;
    }
    return false;
}

}  // namespace

// A static data batch with a dynamic index batch does not make the data slices identical: each index
// batch still gathers from its own slice.
TEST(GGUFOpContracts, GetRowsDynamicIndexBatchKeepsBatchedGather) {
    auto model = SingleOpBuilder()
                     .op("GGML_OP_GET_ROWS")
                     .input("data", ov::element::f32, {1, 2, 4, 1})
                     .input("ind", ov::element::i32, {1, 1, -1, 2})
                     .output("out", ov::element::f32, {1, 2, 2, 1})
                     .build();
    ov::Tensor ind(ov::element::i32, ov::Shape{1, 1, 2, 2});
    const std::vector<int32_t> rows{3, 1, 0, 2};
    std::copy(rows.begin(), rows.end(), ind.data<int32_t>());
    auto out = run_on_cpu(model, {{"data", make_f32_tensor({1, 2, 4, 1}, {1, 2, 3, 4, 5, 6, 7, 8})}, {"ind", ind}});
    ASSERT_EQ(out.get_shape(), (ov::Shape{1, 2, 2, 1}));
    expect_near(out, {4, 2, 5, 7}, 0.0f);
}

// A table the decoder declares repeated across the batch (ggml_repeat_4d to the captured token count)
// is gathered from one slice broadcast to the runtime index batch, which differs from the data batch.
TEST(GGUFOpContracts, GetRowsSharedTableBroadcastsToIndexBatch) {
    auto model = SingleOpBuilder()
                     .op("GGML_OP_GET_ROWS")
                     .input("data", ov::element::f32, {1, 3, 4, 1})
                     .input("ind", ov::element::i32, {1, 1, -1, 2})
                     .output("out", ov::element::f32, {1, -1, 2, 1})
                     .attr("shared_table", true)
                     .build();
    ov::Tensor ind(ov::element::i32, ov::Shape{1, 1, 2, 2});
    const std::vector<int32_t> rows{3, 1, 0, 2};
    std::copy(rows.begin(), rows.end(), ind.data<int32_t>());
    const std::vector<float> table{1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4};
    auto out = run_on_cpu(model, {{"data", make_f32_tensor({1, 3, 4, 1}, table)}, {"ind", ind}});
    ASSERT_EQ(out.get_shape(), (ov::Shape{1, 2, 2, 1}));
    expect_near(out, {4, 2, 1, 3}, 0.0f);
}

// A dynamic context axis alone does not make SET_ROWS indices per token: without the decoder's
// "whole_token_write" the indices still address flattened context/head rows.
TEST(GGUFOpContracts, SetRowsDynamicCacheKeepsFlattenedRowIndices) {
    auto model = SingleOpBuilder()
                     .op("GGML_OP_SET_ROWS")
                     .input("data", ov::element::f32, {1, 1, 2, 2})
                     .input("ind", ov::element::i64, {1, 1, 1, 2})
                     .input("dst", ov::element::f32, {1, -1, 2, 2})
                     .output("out", ov::element::f32, {1, -1, 2, 2})
                     .build();
    EXPECT_FALSE(writes_parameter_in_place(model));
    auto out = run_on_cpu(model,
                          {{"data", make_f32_tensor({1, 1, 2, 2}, {10, 11, 20, 21})},
                           {"ind", make_i64_tensor({1, 1, 1, 2}, {2, 3})},
                           {"dst", make_f32_tensor({1, 2, 2, 2}, {1, 2, 3, 4, -1, -1, -1, -1})}});
    ASSERT_EQ(out.get_shape(), (ov::Shape{1, 2, 2, 2}));
    expect_near(out, {1, 2, 3, 4, 10, 11, 20, 21}, 0.0f);
}

// With "whole_token_write" the indices are per token and the tokens are written in place on axis 1.
TEST(GGUFOpContracts, SetRowsWholeTokenWriteScattersTokensInPlace) {
    auto model = SingleOpBuilder()
                     .op("GGML_OP_SET_ROWS")
                     .input("data", ov::element::f32, {1, -1, 2, 2})
                     .input("ind", ov::element::i64, {1, 1, 1, -1})
                     .input("dst", ov::element::f32, {1, -1, 2, 2})
                     .output("out", ov::element::f32, {1, -1, 2, 2})
                     .attr("whole_token_write", true)
                     .build();
    EXPECT_TRUE(writes_parameter_in_place(model));
    auto out = run_on_cpu(model,
                          {{"data", make_f32_tensor({1, 1, 2, 2}, {10, 11, 20, 21})},
                           {"ind", make_i64_tensor({1, 1, 1, 1}, {1})},
                           {"dst", make_f32_tensor({1, 2, 2, 2}, {1, 2, 3, 4, -1, -1, -1, -1})}});
    ASSERT_EQ(out.get_shape(), (ov::Shape{1, 2, 2, 2}));
    expect_near(out, {1, 2, 3, 4, 10, 11, 20, 21}, 0.0f);
}

// A ranged FILL resets recurrent-state slots of the cache in place: a later read of the cache's own
// name, a read through a RESHAPE alias taken before the reset, and the model output named after the
// cache all observe the cleared slots.
TEST(GGUFOpContracts, RangedFillRebindsCacheStorage) {
    const ov::Shape cache_shape{1, 1, 4, 2};
    const ov::Shape alias_shape{1, 1, 1, 8};
    auto fill = [&] {
        return SingleOpBuilder()
            .op("GGML_OP_FILL")
            .input("cache", ov::element::f32, cache_shape)
            .input("reset_idx", ov::element::i64, {1})
            .input("reset_len", ov::element::i64, {1})
            .output("cache_reset", ov::element::f32, cache_shape)
            .attr<float>("fill_value", 0.0f)
            .attr<int64_t>("axis", 2)
            .decoder();
    };
    auto alias = SingleOpBuilder()
                     .op("GGML_OP_RESHAPE")
                     .input("cache", ov::element::f32, cache_shape)
                     .output("cache_alias", ov::element::f32, alias_shape)
                     .attr("reshape_target", std::vector<int64_t>{1, 1, 1, 8})
                     .decoder();
    auto read = SingleOpBuilder()
                    .op("GGML_OP_SCALE")
                    .input("cache", ov::element::f32, cache_shape)
                    .output("read", ov::element::f32, cache_shape)
                    .attr("scale", 2.0f)
                    .decoder();
    auto alias_read = SingleOpBuilder()
                          .op("GGML_OP_SCALE")
                          .input("cache_alias", ov::element::f32, alias_shape)
                          .output("alias_read", ov::element::f32, alias_shape)
                          .attr("scale", 3.0f)
                          .decoder();
    std::shared_ptr<GgufDecoder> decoder =
        std::make_shared<GraphDecoder>(fill(),
                                       std::vector<std::shared_ptr<GgufDecoder>>{alias, fill(), read, alias_read},
                                       std::vector<std::string>{"cache", "read", "alias_read"});
    FrontEnd fe;
    auto model = fe.convert(fe.load(decoder));
    ov::Core core;
    auto compiled = core.compile_model(model, "CPU", ov::hint::inference_precision(ov::element::f32));
    auto request = compiled.create_infer_request();
    request.set_tensor("cache", make_f32_tensor(cache_shape, {1, 2, 3, 4, 5, 6, 7, 8}));
    request.set_tensor("reset_idx", make_i64_tensor({1}, {1}));
    request.set_tensor("reset_len", make_i64_tensor({1}, {2}));
    request.infer();
    const std::vector<float> reset{1, 2, 0, 0, 0, 0, 7, 8};
    std::vector<float> doubled, tripled;
    for (float value : reset) {
        doubled.push_back(2 * value);
        tripled.push_back(3 * value);
    }
    // Outputs follow get_model_output_names(): the written-back cache, then the two later reads.
    expect_near(request.get_output_tensor(0), reset, 0.0f, 0.0f);
    expect_near(request.get_output_tensor(1), doubled, 0.0f, 0.0f);
    expect_near(request.get_output_tensor(2), tripled, 0.0f, 0.0f);
}

namespace {

std::shared_ptr<ov::Model> convert_im2col_3d(const std::vector<int32_t>& params,
                                             const ov::Shape& kernel = {1, 2, 2, 2},
                                             const ov::Shape& image = {1, 2, 2, 2}) {
    return SingleOpBuilder()
        .op("GGML_OP_IM2COL_3D")
        .input("w", ov::element::f32, kernel)
        .input("x", ov::element::f32, image)
        .output("out", ov::element::f32, {1, 1, 1, 8})
        .attr<std::vector<int32_t>>("im2col_params", params)
        .build();
}

}  // namespace

// Parameters a decoder supplies are validated before the size arithmetic divides by them or wraps an
// unsigned size: {s0, s1, s2, p0, p1, p2, d0, d1, d2, IC}.
TEST(GGUFOpContracts, Im2Col3dRejectsInvalidParameters) {
    OV_EXPECT_THROW(convert_im2col_3d({1, 1, 1, 0, 0, 0, 1, 1, 1, 0}),
                    ov::Exception,
                    testing::HasSubstr("positive channel count"));
    OV_EXPECT_THROW(convert_im2col_3d({1, 0, 1, 0, 0, 0, 1, 1, 1, 1}),
                    ov::Exception,
                    testing::HasSubstr("positive strides"));
    OV_EXPECT_THROW(convert_im2col_3d({1, 1, 1, 0, 0, 0, 1, 1, 0, 1}),
                    ov::Exception,
                    testing::HasSubstr("positive dilations"));
    OV_EXPECT_THROW(convert_im2col_3d({1, 1, 1, -1, 0, 0, 1, 1, 1, 1}),
                    ov::Exception,
                    testing::HasSubstr("non-negative padding"));
    OV_EXPECT_THROW(convert_im2col_3d({1, 1, 1, 0, 0, 0, 1, 1, 1, 2}, {1, 2, 2, 2}, {3, 2, 2, 2}),
                    ov::Exception,
                    testing::HasSubstr("not a multiple of the channel count"));
}

// An effective kernel larger than the padded input has no valid output size.
TEST(GGUFOpContracts, Im2Col3dRejectsKernelLargerThanPaddedInput) {
    // Kernel width 3 over an unpadded input width 2.
    OV_EXPECT_THROW(convert_im2col_3d({1, 1, 1, 0, 0, 0, 1, 1, 1, 1}, {1, 2, 2, 3}),
                    ov::Exception,
                    testing::HasSubstr("effective kernel exceeds the padded input along width"));
    // Dilation 2 makes the effective depth kernel 3 over an input depth 2.
    OV_EXPECT_THROW(convert_im2col_3d({1, 1, 1, 0, 0, 0, 1, 1, 2, 1}),
                    ov::Exception,
                    testing::HasSubstr("effective kernel exceeds the padded input along depth"));
    // One unit of width padding makes the same kernel fit: (2 + 2 - 3) / 1 + 1 = 2 output columns,
    // giving [N * OD, OH, OW, IC * KD * KH * KW] = [1, 1, 2, 12].
    auto model = convert_im2col_3d({1, 1, 1, 1, 0, 0, 1, 1, 1, 1}, {1, 2, 2, 3});
    ASSERT_EQ(model->get_results().size(), 1u);
    EXPECT_EQ(model->get_results()[0]->get_output_partial_shape(0), (ov::PartialShape{1, 1, 2, 12}));
}
