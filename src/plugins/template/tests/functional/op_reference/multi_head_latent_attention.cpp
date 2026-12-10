// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/multi_head_latent_attention.hpp"

#include <gtest/gtest.h>

#include "base_reference_test.hpp"
#include "openvino/core/type/bfloat16.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"

using namespace reference_tests;
using namespace ov;
using ov::op::internal::MultiHeadLatentAttention;

namespace {

struct MlaParams {
    std::string test_name;
    element::Type type;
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

// Float data rounded into `type`; expected values go through the same rounding as the inputs.
ov::Tensor make_tensor(const element::Type& type, const Shape& shape, const std::vector<float>& data) {
    ov::Tensor tensor(type, shape);
    for (size_t i = 0; i < data.size(); ++i) {
        if (type == element::f16)
            tensor.data<ov::float16>()[i] = ov::float16(data[i]);
        else if (type == element::bf16)
            tensor.data<ov::bfloat16>()[i] = ov::bfloat16(data[i]);
        else
            tensor.data<float>()[i] = data[i];
    }
    return tensor;
}

class ReferenceMlaTest : public testing::TestWithParam<MlaParams>, public CommonReferenceTest {
public:
    void SetUp() override {
        const auto& p = GetParam();
        const auto& c = p.config;
        auto query = std::make_shared<op::v0::Parameter>(p.type, p.query_shape);
        auto key = std::make_shared<op::v0::Parameter>(p.type, p.key_shape);
        ParameterVector params{query, key};
        Output<Node> past = op::v0::Constant::create(p.type, Shape{0}, {});
        inputData = {make_tensor(p.type, p.query_shape, p.query), make_tensor(p.type, p.key_shape, p.key)};
        if (!p.past_shape.empty()) {
            auto past_param = std::make_shared<op::v0::Parameter>(p.type, p.past_shape);
            past = past_param;
            params.push_back(past_param);
            inputData.push_back(make_tensor(p.type, p.past_shape, p.past));
        }
        auto seqlens = std::make_shared<op::v0::Parameter>(element::i32, Shape{p.seqlens_k.size()});
        auto total = std::make_shared<op::v0::Parameter>(element::i32, Shape{1});
        params.push_back(seqlens);
        params.push_back(total);
        inputData.push_back(CreateTensor(Shape{p.seqlens_k.size()}, element::i32, p.seqlens_k));
        inputData.push_back(CreateTensor(Shape{1}, element::i32, std::vector<int32_t>{p.total}));

        auto mla = std::make_shared<MultiHeadLatentAttention>(OutputVector{query, key, past, seqlens, total}, c);
        function = std::make_shared<Model>(OutputVector{mla->output(0), mla->output(1)}, params);
        refOutData = {make_tensor(p.type, p.out_shape, p.expected_out),
                      make_tensor(p.type, p.present_shape, p.expected_present)};
    }

    static std::string getTestCaseName(const testing::TestParamInfo<MlaParams>& obj) {
        return obj.param.test_name;
    }
};

TEST_P(ReferenceMlaTest, CompareWithRefs) {
    Exec();
}

// Hand-computed: the decode case softmaxes scores {1, 0} over two latent rows; a single row has softmax weight 1.
std::vector<MlaParams> base_cases() {
    return {
        {"first_prompt_single_token",
         element::f32,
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
         element::f32,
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
         element::f32,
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
}

std::vector<MlaParams> all_cases() {
    std::vector<MlaParams> cases;
    for (const auto& type : {element::f32, element::f16, element::bf16}) {
        for (auto c : base_cases()) {
            c.test_name += "_" + type.get_type_name();
            c.type = type;
            cases.push_back(std::move(c));
        }
    }
    return cases;
}

INSTANTIATE_TEST_SUITE_P(smoke_MultiHeadLatentAttention_With_Hardcoded_Refs,
                         ReferenceMlaTest,
                         testing::ValuesIn(all_cases()),
                         ReferenceMlaTest::getTestCaseName);

}  // namespace
