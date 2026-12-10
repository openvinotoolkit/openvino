// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/multi_head_latent_attention.hpp"

#include <gtest/gtest.h>

#include "base_reference_test.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"

using namespace reference_tests;
using namespace ov;
using ov::op::internal::MultiHeadLatentAttention;

namespace {

struct MlaParams {
    std::string test_name;
    MultiHeadLatentAttention::Config config;
    Shape query_shape;
    Shape key_shape;
    Shape past_shape;  // empty when past_kv is absent
    Shape out_shape;
    Shape present_shape;
    std::vector<float> query;
    std::vector<float> key;
    std::vector<float> past;
    std::vector<int32_t> seqlens_k;
    int32_t total;
    std::vector<float> expected_out;
    std::vector<float> expected_present;
};

class ReferenceMlaTest : public testing::TestWithParam<MlaParams>, public CommonReferenceTest {
public:
    void SetUp() override {
        const auto& p = GetParam();
        const auto& c = p.config;
        auto query = std::make_shared<op::v0::Parameter>(element::f32, p.query_shape);
        auto key = std::make_shared<op::v0::Parameter>(element::f32, p.key_shape);
        ParameterVector params{query, key};
        Output<Node> past = op::v0::Constant::create(element::f32, Shape{0}, {});
        inputData = {CreateTensor(p.query_shape, element::f32, p.query),
                     CreateTensor(p.key_shape, element::f32, p.key)};
        if (!p.past_shape.empty()) {
            auto past_param = std::make_shared<op::v0::Parameter>(element::f32, p.past_shape);
            past = past_param;
            params.push_back(past_param);
            inputData.push_back(CreateTensor(p.past_shape, element::f32, p.past));
        }
        auto seqlens = std::make_shared<op::v0::Parameter>(element::i32, Shape{p.seqlens_k.size()});
        auto total = std::make_shared<op::v0::Parameter>(element::i32, Shape{1});
        params.push_back(seqlens);
        params.push_back(total);
        inputData.push_back(CreateTensor(Shape{p.seqlens_k.size()}, element::i32, p.seqlens_k));
        inputData.push_back(CreateTensor(Shape{1}, element::i32, std::vector<int32_t>{p.total}));

        auto mla = std::make_shared<MultiHeadLatentAttention>(OutputVector{query, key, past, seqlens, total}, c);
        function = std::make_shared<Model>(OutputVector{mla->output(0), mla->output(1)}, params);
        refOutData = {CreateTensor(p.out_shape, element::f32, p.expected_out),
                      CreateTensor(p.present_shape, element::f32, p.expected_present)};
    }

    static std::string getTestCaseName(const testing::TestParamInfo<MlaParams>& obj) {
        return obj.param.test_name;
    }
};

TEST_P(ReferenceMlaTest, CompareWithRefs) {
    Exec();
}

// Hand-computed: the decode case softmaxes scores {1, 0} over two latent rows; a single row has softmax weight 1.
const std::vector<MlaParams> kParams = {
    {"first_prompt_single_token",
     {1, 2, 0, 1.0f},
     Shape{1, 1, 2},
     Shape{1, 1, 2},
     Shape{},
     Shape{1, 1, 2},
     Shape{1, 1, 1, 2},
     {1.0f, 2.0f},
     {3.0f, 4.0f},
     {},
     {0},
     1,
     {3.0f, 4.0f},
     {3.0f, 4.0f}},
    {"decode_with_past_softmax_over_two_rows",
     {1, 2, 0, 1.0f},
     Shape{1, 1, 2},
     Shape{1, 1, 2},
     Shape{1, 1, 1, 2},
     Shape{1, 1, 2},
     Shape{1, 1, 2, 2},
     {1.0f, 0.0f},
     {0.0f, 1.0f},
     {1.0f, 0.0f},
     {1},
     2,
     {0.7310585786f, 0.2689414214f},
     {1.0f, 0.0f, 0.0f, 1.0f}},
    {"first_prompt_value_offset_two_heads",
     {2, 1, 1, 1.0f},
     Shape{1, 1, 4},
     Shape{1, 1, 2},
     Shape{},
     Shape{1, 1, 2},
     Shape{1, 1, 1, 2},
     {1.0f, 2.0f, 3.0f, 4.0f},
     {3.0f, 4.0f},
     {},
     {0},
     1,
     {4.0f, 4.0f},
     {3.0f, 4.0f}},
};

INSTANTIATE_TEST_SUITE_P(smoke_MultiHeadLatentAttention_With_Hardcoded_Refs,
                         ReferenceMlaTest,
                         testing::ValuesIn(kParams),
                         ReferenceMlaTest::getTestCaseName);

}  // namespace
