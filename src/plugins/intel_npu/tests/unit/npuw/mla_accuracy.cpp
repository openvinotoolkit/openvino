// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <random>
#include <sstream>
#include <vector>

#include "openvino/op/constant.hpp"
#include "openvino/op/group_query_attention.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multi_head_latent_attention.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/properties.hpp"

namespace {
using ov::op::internal::MultiHeadLatentAttention;
using ov::op::v0::Parameter;

constexpr int64_t heads = 2, width = 8, value_width = 5, capacity = 8;

std::shared_ptr<Parameter> param(const char* name, ov::element::Type type, const ov::PartialShape& shape) {
    auto p = std::make_shared<Parameter>(type, shape);
    p->set_friendly_name(name);
    p->output(0).set_names({name});
    return p;
}

std::shared_ptr<ov::Model> make_model(size_t batch, size_t seq, int64_t past_length) {
    const auto b = static_cast<int64_t>(batch), s = static_cast<int64_t>(seq);
    auto query = param("query", ov::element::f32, {b, s, heads * width});
    auto key = param("key", ov::element::f32, {b, s, width});
    auto past = param("history", ov::element::f32, {b, 1, past_length, width});
    auto lengths = param("last_row", ov::element::i32, {b});
    auto total = param("total", ov::element::i32, {});
    auto mla =
        std::make_shared<MultiHeadLatentAttention>(ov::OutputVector{query, key, past, lengths, total},
                                                   MultiHeadLatentAttention::Config{heads, value_width, 2, 0.25f});
    std::array<float, heads * value_width * 3> weights;
    for (size_t i = 0; i < weights.size(); ++i) {
        weights[i] = static_cast<float>(static_cast<int>(i % 7) - 3) / 8;
    }
    auto projection =
        std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{heads * value_width, 3}, weights.data());
    auto logits = std::make_shared<ov::op::v0::MatMul>(mla->output(0), projection);
    mla->output(1).set_names({"updated_history"});
    logits->output(0).set_names({"logits"});
    return std::make_shared<ov::Model>(ov::OutputVector{logits, mla->output(1)},
                                       ov::ParameterVector{query, key, past, lengths, total});
}

ov::Tensor random_tensor(const ov::Shape& shape, uint32_t seed) {
    ov::Tensor t(ov::element::f32, shape);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> sample(-32, 32);
    std::generate_n(t.data<float>(), t.get_size(), [&] {
        return static_cast<float>(sample(rng)) / 32;
    });
    return t;
}

ov::Tensor prefix(const ov::Tensor& cache, size_t rows) {
    auto shape = cache.get_shape();
    shape.at(2) = rows;
    ov::Tensor result(cache.get_element_type(), shape);
    if (rows != 0) {
        ov::Tensor(cache, ov::Coordinate(shape.size(), 0), shape).copy_to(result);
    }
    return result;
}

struct Requests {
    ov::InferRequest cpu, npuw;
};

Requests make_requests(ov::Core& core, const std::shared_ptr<ov::Model>& model, bool round_trip = false) {
    auto cpu = core.compile_model(model, "CPU");
    const ov::AnyMap config{{"NPU_USE_NPUW", "YES"},
                            {"NPUW_DEVICES", "CPU"},
                            {"NPUW_LLM_MAX_CONTEXT_LEN", static_cast<uint32_t>(capacity)}};
    auto npuw = core.compile_model(model->clone(), "NPU", config);
    if (round_trip) {
        std::stringstream blob;
        npuw.export_model(blob);
        npuw = core.import_model(blob, "NPU", config);
    }
    return {cpu.create_infer_request(), npuw.create_infer_request()};
}

struct History {
    ov::Tensor cpu, npuw;

    History truncate(size_t rows) const {
        return {prefix(cpu, rows), prefix(npuw, rows)};
    }
};

class NPUWMlaAccuracy : public ::testing::TestWithParam<size_t> {
protected:
    void SetUp() override {
        core.set_property("CPU", ov::hint::inference_precision(ov::element::f32));
    }

    Requests compile(size_t seq, bool fixed_past = false, bool round_trip = false) {
        return make_requests(core, make_model(GetParam(), seq, fixed_past ? capacity : -1), round_trip);
    }

    void step(Requests& requests, History& history, size_t seq, std::vector<int32_t> last, int32_t total) {
        const auto batch = GetParam();
        SCOPED_TRACE(::testing::Message() << "B=" << batch << ", S=" << seq << ", total=" << total);
        auto query = random_tensor({batch, seq, heads * width}, ++seed);
        auto key = random_tensor({batch, seq, width}, ++seed);
        if (static_cast<size_t>(total) == seq) {
            for (size_t b = 0; b < batch; ++b) {
                std::fill(key.data<float>() + (b * seq + std::min<size_t>(last[b] + 1, seq)) * width,
                          key.data<float>() + (b + 1) * seq * width,
                          std::numeric_limits<float>::quiet_NaN());
            }
        }
        ov::Tensor lengths(ov::element::i32, {batch}, last.data());
        ov::Tensor total_length(ov::element::i32, {}, &total);
        const auto run = [&](ov::InferRequest& req, const ov::Tensor& past) {
            req.set_input_tensor(0, query);
            req.set_input_tensor(1, key);
            req.set_input_tensor(2, past);
            req.set_input_tensor(3, lengths);
            req.set_input_tensor(4, total_length);
            req.infer();
        };
        run(requests.cpu, history.cpu);
        run(requests.npuw, history.npuw);

        const auto expected = requests.cpu.get_output_tensor(0), actual = requests.npuw.get_output_tensor(0);
        ASSERT_EQ(actual.get_shape(), expected.get_shape());
        for (size_t i = 0; i < expected.get_size(); ++i) {
            ASSERT_NEAR(actual.data<const float>()[i], expected.data<const float>()[i], 1e-4) << "logit " << i;
        }
        const auto cpu = requests.cpu.get_output_tensor(1), npuw = requests.npuw.get_output_tensor(1);
        const auto rows = std::max<size_t>(history.cpu.get_shape()[2], total);
        ASSERT_EQ(cpu.get_shape(), (ov::Shape{batch, 1, rows, width}));
        ASSERT_EQ(npuw.get_shape(), cpu.get_shape());
        for (size_t b = 0; b < batch; ++b) {
            const auto reported = static_cast<size_t>(last[b] + 1);
            const auto written = static_cast<size_t>(total) == seq ? std::min(seq, reported) : reported;
            for (size_t i = 0; i < written * width; ++i) {
                const auto index = b * rows * width + i;
                ASSERT_EQ(npuw.data<const float>()[index], cpu.data<const float>()[index]) << "cache element " << index;
            }
        }
        // A request owns its outputs; keep each backend's own feedback independent of subsequent inference.
        history = {prefix(cpu, rows), prefix(npuw, rows)};
    }

    ov::Core core;
    uint32_t seed = 41;
};

TEST_P(NPUWMlaAccuracy, GrowingCacheDecodeAcrossExportAndImport) {
    const auto batch = GetParam();
    auto prompt = compile(3);
    auto decode = compile(1, false, true);
    History cache{ov::Tensor(ov::element::f32, {batch, 1, 0, width}),
                  ov::Tensor(ov::element::f32, {batch, 1, 0, width})};
    std::vector<int32_t> last(batch, 1);
    if (batch > 1) {
        last[0] = 2;
    }
    ASSERT_NO_FATAL_FAILURE(step(prompt, cache, 3, last, 3));
    if (batch == 1) {
        auto chunk = compile(2);
        cache = cache.truncate(2);
        last[0] += 2;
        ASSERT_NO_FATAL_FAILURE(step(chunk, cache, 2, last, 4));
    }
    while (cache.cpu.get_shape()[2] < capacity) {
        const auto total = static_cast<int32_t>(cache.cpu.get_shape()[2] + 1);
        for (auto& index : last) {
            ++index;
        }
        ASSERT_NO_FATAL_FAILURE(step(decode, cache, 1, last, total));
    }

    decode.npuw.set_input_tensor(2, cache.npuw);
    int32_t overflow = capacity + 1;
    std::vector<int32_t> overflow_last(batch, capacity);
    decode.npuw.set_input_tensor(3, ov::Tensor(ov::element::i32, {batch}, overflow_last.data()));
    decode.npuw.set_input_tensor(4, ov::Tensor(ov::element::i32, {}, &overflow));
    EXPECT_THROW(decode.npuw.infer(), ov::Exception);

    // Reuse the full request with a shorter past, then grow it again. Its previous tail is no longer history.
    cache = cache.truncate(1);
    decode.npuw.set_input_tensor(2, cache.npuw);
    int32_t missing_row_total = 3;
    std::vector<int32_t> missing_row_last(batch, 2);
    decode.npuw.set_input_tensor(3, ov::Tensor(ov::element::i32, {batch}, missing_row_last.data()));
    decode.npuw.set_input_tensor(4, ov::Tensor(ov::element::i32, {}, &missing_row_total));
    EXPECT_THROW(decode.npuw.infer(), ov::Exception);
    ASSERT_NO_FATAL_FAILURE(step(decode, cache, 1, std::vector<int32_t>(batch, 1), 2));
    ASSERT_NO_FATAL_FAILURE(step(decode, cache, 1, std::vector<int32_t>(batch, 2), 3));
}

TEST_P(NPUWMlaAccuracy, PreallocatedCacheMasksUnwrittenRows) {
    const auto batch = GetParam();
    auto prompt = compile(3, true);
    auto decode = compile(1, true);
    ov::Tensor past(ov::element::f32, {batch, 1, capacity, width});
    std::fill_n(past.data<float>(), past.get_size(), std::numeric_limits<float>::quiet_NaN());
    History cache{prefix(past, capacity), prefix(past, capacity)};
    std::vector<int32_t> last(batch, 1);
    if (batch > 1) {
        last[0] = 2;
    }
    ASSERT_NO_FATAL_FAILURE(step(prompt, cache, 3, last, 3));
    for (auto& index : last) {
        ++index;
    }
    ASSERT_NO_FATAL_FAILURE(step(decode, cache, 1, last, *std::max_element(last.begin(), last.end()) + 1));

    // ORT bounds the last row by the allocation, not total. A new prompt must ignore all previous rows.
    ASSERT_NO_FATAL_FAILURE(step(prompt, cache, 3, std::vector<int32_t>(batch, 4), 3));
    ASSERT_NO_FATAL_FAILURE(step(decode, cache, 1, std::vector<int32_t>(batch, 3), 2));
}

TEST_P(NPUWMlaAccuracy, FirstPromptWithStaticallyEmptyPast) {
    const auto batch = GetParam();
    auto prompt = make_requests(core, make_model(batch, 3, 0), true);
    History history{ov::Tensor(ov::element::f32, {batch, 1, 0, width}),
                    ov::Tensor(ov::element::f32, {batch, 1, 0, width})};
    step(prompt, history, 3, std::vector<int32_t>(batch, 1), 3);
}

TEST_P(NPUWMlaAccuracy, ReadsStridedPast) {
    const auto batch = GetParam();
    const ov::Shape shape{batch, 1, 2, width};
    auto storage = random_tensor({batch, 1, 2, 2 * width}, 81);
    auto strides = storage.get_strides();
    strides.back() *= 2;
    ov::Tensor strided(ov::element::f32, shape, storage.data(), strides);
    ov::Tensor dense(ov::element::f32, shape);
    strided.copy_to(dense);
    auto decode = compile(1);
    History history{dense, strided};
    step(decode, history, 1, std::vector<int32_t>(batch, 2), 3);
}

TEST_P(NPUWMlaAccuracy, CallerOwnedPresentUsesRuntimeShape) {
    const auto batch = GetParam();
    auto prompt = compile(3);
    auto cpu_out = random_tensor({batch, 1, capacity, width}, 82);
    auto npuw_out = prefix(cpu_out, capacity);
    prompt.cpu.set_output_tensor(1, cpu_out);
    prompt.npuw.set_output_tensor(1, npuw_out);
    History history{ov::Tensor(ov::element::f32, {batch, 1, 0, width}),
                    ov::Tensor(ov::element::f32, {batch, 1, 0, width})};
    ASSERT_NO_FATAL_FAILURE(step(prompt, history, 3, std::vector<int32_t>(batch, 2), 3));
    ASSERT_EQ(npuw_out.get_shape(), cpu_out.get_shape());
    EXPECT_TRUE(std::equal(cpu_out.data<float>(), cpu_out.data<float>() + cpu_out.get_size(), npuw_out.data<float>()));
}

INSTANTIATE_TEST_SUITE_P(smoke, NPUWMlaAccuracy, ::testing::Values(1u, 2u));

TEST(NPUWMlaCacheShape, StaticInputCanGrowAndGraphConsumersSeeLogicalRows) {
    auto model = make_model(1, 1, 4);
    auto present = model->get_results().at(1)->input_value(0);
    model->add_results({std::make_shared<ov::op::v0::Result>(std::make_shared<ov::op::v3::ShapeOf>(present))});
    ov::Core core;
    core.set_property("CPU", ov::hint::inference_precision(ov::element::f32));
    auto requests = make_requests(core, model);
    int32_t last = 0, total = 0;
    const ov::TensorVector inputs{random_tensor({1, 1, heads * width}, 1),
                                  random_tensor({1, 1, width}, 2),
                                  random_tensor({1, 1, 4, width}, 3),
                                  ov::Tensor(ov::element::i32, {1}, &last),
                                  ov::Tensor(ov::element::i32, {}, &total)};
    for (const int32_t length : {3, 5}) {
        total = length;
        last = length - 1;
        for (auto* req : {&requests.cpu, &requests.npuw}) {
            for (size_t i = 0; i < inputs.size(); ++i) {
                req->set_input_tensor(i, inputs[i]);
            }
            req->infer();
            auto cache = req->get_output_tensor(1);
            ASSERT_EQ(cache.get_shape()[2], static_cast<size_t>(std::max(4, length)));
            EXPECT_EQ(req->get_output_tensor(2).data<int64_t>()[2], std::max(4, length));
        }
        auto expected = requests.cpu.get_output_tensor(0), actual = requests.npuw.get_output_tensor(0);
        ASSERT_EQ(actual.get_shape(), expected.get_shape());
        for (size_t i = 0; i < expected.get_size(); ++i) {
            EXPECT_NEAR(actual.data<float>()[i], expected.data<float>()[i], 1e-4);
        }
    }
}

TEST(NPUWMlaHybrid, IndependentLayerLengthsSurviveImport) {
    const auto fp = ov::element::f32;
    auto q = param("q", fp, {1, heads, 1, width});
    auto k = param("k", fp, {1, 1, 1, width});
    auto past_k = param("past_key", fp, {1, 1, -1, width});
    auto past_v = param("past_value", fp, {1, 1, -1, width});
    auto latent = param("latent_history", fp, {1, 1, -1, width});
    auto gl = param("gqa_lengths", ov::element::i32, {1});
    auto gt = param("gqa_total", ov::element::i32, {});
    auto ml = param("mla_lengths", ov::element::i32, {1});
    auto mt = param("mla_total", ov::element::i32, {});
    auto gqa =
        std::make_shared<ov::op::internal::GroupQueryAttention>(ov::OutputVector{q, k, k, past_k, past_v, gl, gt},
                                                                heads,
                                                                1,
                                                                0.25f,
                                                                false,
                                                                false);
    auto key = std::make_shared<ov::op::v1::Reshape>(
        k,
        ov::op::v0::Constant::create<int64_t>(ov::element::i64, ov::Shape{3}, {1, 1, width}),
        false);
    auto mla =
        std::make_shared<MultiHeadLatentAttention>(ov::OutputVector{gqa->output(0), key, latent, ml, mt},
                                                   MultiHeadLatentAttention::Config{heads, value_width, 2, 0.25f});
    gqa->output(1).set_names({"present_key"});
    gqa->output(2).set_names({"present_value"});
    mla->output(1).set_names({"updated_latent"});
    auto model =
        std::make_shared<ov::Model>(ov::OutputVector{mla->output(0), mla->output(1), gqa->output(1), gqa->output(2)},
                                    ov::ParameterVector{q, k, past_k, past_v, latent, gl, gt, ml, mt});
    ov::Core core;
    core.set_property("CPU", ov::hint::inference_precision(ov::element::f32));
    auto requests = make_requests(core, model, true);
    int32_t gqa_last = 2, gqa_total = 3, mla_last = 5, mla_total = 6;
    ov::TensorVector inputs{random_tensor({1, heads, 1, width}, 11),
                            random_tensor({1, 1, 1, width}, 12),
                            random_tensor({1, 1, 2, width}, 13),
                            random_tensor({1, 1, 2, width}, 14),
                            random_tensor({1, 1, 5, width}, 15),
                            ov::Tensor(ov::element::i32, {1}, &gqa_last),
                            ov::Tensor(ov::element::i32, {}, &gqa_total),
                            ov::Tensor(ov::element::i32, {1}, &mla_last),
                            ov::Tensor(ov::element::i32, {}, &mla_total)};
    for (auto* req : {&requests.cpu, &requests.npuw}) {
        for (size_t i = 0; i < inputs.size(); ++i) {
            req->set_input_tensor(i, inputs[i]);
        }
        req->infer();
    }
    for (size_t i = 0; i < model->get_output_size(); ++i) {
        auto ref = requests.cpu.get_output_tensor(i), actual = requests.npuw.get_output_tensor(i);
        ASSERT_EQ(actual.get_shape(), ref.get_shape()) << "output " << i;
        for (size_t j = 0; j < ref.get_size(); ++j) {
            ASSERT_NEAR(actual.data<float>()[j], ref.data<float>()[j], 1e-4) << "output " << i << " element " << j;
        }
    }
}
}  // namespace
