// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "common_test_utils/ov_plugin_cache.hpp"
#include "common_test_utils/ov_tensor_utils.hpp"
#include "common_test_utils/test_constants.hpp"
#include "functional_test_utils/skip_tests_config.hpp"
#include "internal_properties.hpp"
#include "openvino/core/dimension.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/partial_shape.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/softmax.hpp"
#include "openvino/runtime/compiled_model.hpp"
#include "openvino/runtime/properties.hpp"
#include "openvino/runtime/tensor.hpp"
#include "subgraph_mha.hpp"

namespace ov::test::snippets {

namespace {

struct Attention {
    int64_t queries = 0;
    int64_t keys = 0;
    int64_t heads = 0;
    bool dynamic_rows = false;

    std::vector<ov::Shape> shapes() const {
        const auto q = static_cast<size_t>(queries);
        const auto k = static_cast<size_t>(keys);
        const auto h = static_cast<size_t>(heads);
        return {{1, q, h, 64}, {1, k, h, 64}, {1, h, 1, 1}, {1, k, h, 64}};
    }
};

// The int8 MHA with its Softmax quantized on [0, 1], the form DeferSoftmaxNormalization applies to. With dynamic rows,
// the batch and the queries are only known at inference.
std::shared_ptr<ov::Model> make_model(const Attention& attention, bool quantize_softmax) {
    std::vector<ov::PartialShape> shapes;
    for (const auto& shape : attention.shapes()) {
        shapes.emplace_back(shape);
    }
    if (attention.dynamic_rows) {
        for (auto& shape : shapes) {
            shape[0] = ov::Dimension::dynamic();
        }
        shapes[0][1] = ov::Dimension::dynamic();
    }
    auto model = MHAINT8MatMulFunction(shapes, 1.F).getOriginal();
    if (!quantize_softmax) {
        for (const auto& op : model->get_ordered_ops()) {
            if (ov::is_type<ov::op::v0::FakeQuantize>(op) &&
                ov::is_type<ov::op::v8::Softmax>(op->get_input_node_ptr(0))) {
                op->output(0).replace(op->input_value(0));
            }
        }
    }
    return model;
}

std::vector<float> infer(const Attention& attention, bool quantize_softmax, const ov::AnyMap& properties) {
    ov::AnyMap config{{"SNIPPETS_MODE", "IGNORE_CALLBACK"}, ov::hint::inference_precision(ov::element::f32)};
    config.insert(properties.begin(), properties.end());
    auto compiled_model =
        ov::test::utils::PluginCache::get().core()->compile_model(make_model(attention, quantize_softmax),
                                                                  ov::test::utils::DEVICE_CPU,
                                                                  config);
    const auto shapes = attention.shapes();
    auto request = compiled_model.create_infer_request();
    for (size_t i = 0; i < compiled_model.inputs().size(); ++i) {
        const auto& input = compiled_model.inputs()[i];
        request.set_tensor(input,
                           ov::test::utils::create_and_fill_tensor(
                               input.get_element_type(),
                               shapes[i],
                               ov::test::utils::InputGenerateData(-1, 2, 256, static_cast<int32_t>(i) + 1)));
    }
    request.infer();
    const auto output = request.get_output_tensor(0);
    const auto* data = output.data<float>();
    return {data, data + output.get_size()};
}

// Each softmax row gives `head_size` contiguous outputs: one value of V's width per query and head.
constexpr size_t head_size = 64;

struct Error {
    double mean = 0;
    double worst_row_mean = 0;
    double max = 0;
};

Error error(const std::vector<float>& actual, const std::vector<float>& expected) {
    EXPECT_EQ(actual.size(), expected.size());
    Error result;
    for (size_t row = 0; row < actual.size() / head_size; ++row) {
        double row_sum = 0;
        for (size_t i = row * head_size; i < (row + 1) * head_size; ++i) {
            const double diff = std::abs(actual[i] - expected[i]);
            row_sum += diff;
            result.max = std::max(result.max, diff);
        }
        result.mean += row_sum / static_cast<double>(actual.size());
        result.worst_row_mean = std::max(result.worst_row_mean, row_sum / head_size);
    }
    return result;
}

const auto defer = ov::intel_cpu::snippets_defer_softmax_normalization.name();

// Compared with the same graph without the Softmax quantizer. 16 rows of 2048 keys: the row sums of a whole block of
// rows have to stay in a buffer while the Brgemm runs, next to a per-row buffer that is larger than they are. A row
// divided by another row's sum is several times further from the reference than the rounding of the probabilities.
void expect_closer_to_exact_softmax(const Attention& attention) {
    const auto exact = infer(attention, false, {});
    const auto normalized = error(infer(attention, true, {{defer, false}}), exact);
    const auto deferred = error(infer(attention, true, {{defer, true}}), exact);

    // The output quantizer of MHAINT8MatMulFunction covers [-35.0172004, 34.7436294] in 255 steps.
    constexpr double output_step = (34.7436294 + 35.0172004) / 255;
    EXPECT_LE(deferred.max, 2 * output_step);
    EXPECT_LT(deferred.worst_row_mean, normalized.mean / 10);
}

}  // namespace

// The names match the skip patterns of the other int8 snippets MHA tests (no int8 Brgemm on the CPU, TPP builds).
TEST(smoke_Snippets_MHAINT8MatMulDeferSoftmaxNormalization, OffByDefault) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    const Attention attention{128, 512, 16};
    EXPECT_EQ(infer(attention, true, {}), infer(attention, true, {{defer, false}}));
}

TEST(smoke_Snippets_MHAINT8MatMulDeferSoftmaxNormalization, CloserToExactSoftmax) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    expect_closer_to_exact_softmax({16, 2048, 1});
}

TEST(smoke_Snippets_MHAINT8MatMulDeferSoftmaxNormalization, CloserToExactSoftmaxWithDynamicRows) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    expect_closer_to_exact_softmax({16, 2048, 1, true});
}

}  // namespace ov::test::snippets
