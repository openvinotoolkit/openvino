// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sstream>

#include <gtest/gtest.h>
#include "openvino/openvino.hpp"
#include "openvino/op/paged_gated_delta_net.hpp"
#include "openvino/opsets/opset13.hpp"
#include "openvino/pass/manager.hpp"
#include "transformations/fuse_recurrent_gated_delta_net.hpp"

namespace {

class GDNEnvironment {
public:
    GDNEnvironment() {
        for (const auto* name : {"OV_GPU_ENABLE_RECURRENT_GDN_FUSION", "OV_GPU_ALLOW_NEW_SHAPE_INFER"}) {
            const auto* value = std::getenv(name);
            previous.push_back({name, value != nullptr, value ? value : ""});
            set(name, nullptr);
        }
    }

    ~GDNEnvironment() {
        for (const auto& value : previous)
            set(value.name, value.was_set ? value.value.c_str() : nullptr);
    }

    static void set(const char* name, const char* value) {
#ifdef _WIN32
        ASSERT_EQ(_putenv_s(name, value ? value : ""), 0);
#else
        ASSERT_EQ(value ? ::setenv(name, value, 1) : ::unsetenv(name), 0);
#endif
    }

private:
    struct Previous { const char* name; bool was_set; std::string value; };
    std::vector<Previous> previous;
};

size_t gdn_count(const ov::Model& model) {
    size_t count = 0;
    for (const auto& node : model.get_ordered_ops())
        count += ov::is_type<ov::op::internal::PagedGatedDeltaNet>(node);
    return count;
}

void check_profile(ov::InferRequest& request, size_t expected_count = 1) {
    size_t count = 0;
    for (const auto& item : request.get_profiling_info()) {
        if (item.status == ov::ProfilingInfo::Status::EXECUTED && item.node_type == "PagedGatedDeltaNet") {
            ++count;
            EXPECT_NE(item.exec_type.find("::opt"), std::string::npos);
        }
    }
    EXPECT_EQ(count, expected_count);
}

struct RecurrentOptions {
    bool wrong_delta = false;
    bool nonzero_state = false;
    bool short_trip_count = false;
    bool wrong_output_index = false;
    bool expose_state = false;
};

std::shared_ptr<ov::Model> recurrent_model(const RecurrentOptions& options = {},
                                          ov::element::Type type = ov::element::f32) {
    using namespace ov::opset13;
    using Value = ov::Output<ov::Node>;
    constexpr int64_t tokens = 16, heads = 2, key_width = 32, value_width = 32;
    const ov::Shape q_shape{1, tokens, heads, key_width}, v_shape{1, tokens, heads, value_width};
    const ov::Shape state_shape{1, heads, key_width, value_width}, scalar_shape{1, tokens, heads};
    auto integer = [](std::initializer_list<int64_t> values) {
        return Constant::create(ov::element::i64, {values.size()}, values);
    };
    auto scalar = [type](float value) { return Constant::create(type, {}, {value}); };
    auto normalize = [&](const Value& input) -> Value {
        auto sum = std::make_shared<ReduceSum>(std::make_shared<Power>(input, scalar(2)), integer({-1}), true);
        auto denominator = std::make_shared<Sqrt>(std::make_shared<Add>(sum, scalar(1e-6f)));
        return std::make_shared<Multiply>(input, std::make_shared<Divide>(scalar(1), denominator));
    };
    auto q = std::make_shared<Parameter>(type, q_shape);
    auto k = std::make_shared<Parameter>(type, q_shape);
    auto v = std::make_shared<Parameter>(type, v_shape);
    auto g = std::make_shared<Parameter>(type, scalar_shape);
    auto beta = std::make_shared<Parameter>(type, scalar_shape);
    auto normalized_q = std::make_shared<Multiply>(normalize(q), scalar(1.f / std::sqrt(float(key_width))));
    auto normalized_k = normalize(k);
    auto gate = std::make_shared<Multiply>(scalar(-1), std::make_shared<SoftPlus>(g));

    auto iteration = std::make_shared<Parameter>(ov::element::i64, ov::Shape{});
    auto state = std::make_shared<Parameter>(type, state_shape);
    auto decay = std::make_shared<Parameter>(type, scalar_shape);
    auto body_k = std::make_shared<Parameter>(type, q_shape);
    auto body_v = std::make_shared<Parameter>(type, v_shape);
    auto body_beta = std::make_shared<Parameter>(type, scalar_shape);
    auto body_q = std::make_shared<Parameter>(type, q_shape);
    auto buffer = std::make_shared<Parameter>(type, v_shape);
    auto at = [&](const Value& data) -> Value {
        return std::make_shared<Gather>(data, iteration, Constant::create(ov::element::i64, {}, {1}));
    };
    auto unsqueeze = [&](const Value& data, int64_t axis) -> Value {
        return std::make_shared<Unsqueeze>(data, Constant::create(ov::element::i64, {}, {axis}));
    };
    auto reshape = [&](const Value& data, const Value& shape, bool special_zero = false) -> Value {
        return std::make_shared<Reshape>(data, shape, special_zero);
    };
    auto gated_state = std::make_shared<Multiply>(state, unsqueeze(unsqueeze(at(decay), 2), 3));
    auto key = unsqueeze(at(body_k), 3);
    auto projected = std::make_shared<ReduceSum>(
        std::make_shared<Multiply>(gated_state, key), integer({-2}), false);
    Value delta = options.wrong_delta ? Value(std::make_shared<Add>(at(body_v), projected))
                                    : Value(std::make_shared<Subtract>(at(body_v), projected));
    auto scaled_delta = std::make_shared<Multiply>(delta, unsqueeze(at(body_beta), 2));
    auto updated = std::make_shared<Add>(gated_state, std::make_shared<Multiply>(key, unsqueeze(scaled_delta, 2)));
    auto output = std::make_shared<ReduceSum>(
        std::make_shared<Multiply>(updated, unsqueeze(at(body_q), 3)), integer({-2}), false);
    auto flat_buffer = reshape(buffer, integer({-1}));
    auto flat_size = std::make_shared<ReduceProd>(
        std::make_shared<ShapeOf>(buffer, ov::element::i64), Constant::create(ov::element::i64, {}, {0}), false);
    auto range = std::make_shared<Range>(Constant::create(ov::element::i64, {}, {0}), flat_size,
                                         Constant::create(ov::element::i64, {}, {1}), ov::element::i64);
    auto output_shape = integer({1, tokens, heads, value_width});
    Value output_index = options.wrong_output_index
        ? Value(std::make_shared<Add>(iteration, Constant::create(ov::element::i64, {}, {1})))
        : Value(iteration);
    auto indices = std::make_shared<Gather>(
        reshape(range, output_shape, true), output_index, Constant::create(ov::element::i64, {}, {1}));
    auto scatter = std::make_shared<ScatterNDUpdate>(flat_buffer, reshape(indices, integer({-1, 1})),
                                                    reshape(output, integer({-1})));
    auto updated_buffer = reshape(scatter, output_shape, true);
    auto condition = Constant::create(ov::element::boolean, {}, {true});
    auto body = std::make_shared<ov::Model>(
        ov::OutputVector{condition, updated, updated_buffer},
        ov::ParameterVector{iteration, state, decay, body_k, body_v, body_beta, body_q, buffer});
    auto loop = std::make_shared<Loop>(
        Constant::create(ov::element::i64, {}, {options.short_trip_count ? tokens - 1 : tokens}), condition);
    loop->set_function(body);
    loop->set_special_body_ports({0, 0});
    loop->set_merged_input(state, std::make_shared<Broadcast>(scalar(options.nonzero_state ? 1 : 0),
                                  integer({1, heads, key_width, value_width})), updated);
    loop->set_invariant_input(decay, std::make_shared<Exp>(gate));
    loop->set_invariant_input(body_k, normalized_k);
    loop->set_invariant_input(body_v, v);
    loop->set_invariant_input(body_beta, std::make_shared<Sigmoid>(beta));
    loop->set_invariant_input(body_q, normalized_q);
    loop->set_merged_input(buffer, std::make_shared<Broadcast>(scalar(0),
                                   integer({1, tokens, heads, value_width})), updated_buffer);
    auto loop_output = loop->get_iter_value(updated_buffer, -1);
    ov::OutputVector results{loop_output};
    if (options.expose_state)
        results.push_back(loop->get_iter_value(updated, -1));
    return std::make_shared<ov::Model>(results, ov::ParameterVector{q, k, v, g, beta});
}

TEST(RecurrentGatedDeltaNetGPU, MatchesStatelessExportedLoop) {
    for (const auto type : {ov::element::f32, ov::element::f16}) {
        auto model = recurrent_model({}, type);
        ov::pass::Manager manager;
        manager.register_pass<ov::intel_gpu::FuseRecurrentGatedDeltaNet>();
        manager.run_passes(model);
        EXPECT_EQ(gdn_count(*model), 1);
        for (const auto& node : model->get_ordered_ops())
            EXPECT_NE(node->get_type_name(), std::string("Loop"));
    }
}

TEST(RecurrentGatedDeltaNetGPU, RejectsChangedRecurrenceAndLoopSemantics) {
    for (int variant = 0; variant < 5; ++variant) {
        RecurrentOptions options;
        options.wrong_delta = variant == 0;
        options.nonzero_state = variant == 1;
        options.short_trip_count = variant == 2;
        options.wrong_output_index = variant == 3;
        options.expose_state = variant == 4;
        auto model = recurrent_model(options);
        ov::pass::Manager manager;
        manager.register_pass<ov::intel_gpu::FuseRecurrentGatedDeltaNet>();
        manager.run_passes(model);
        EXPECT_EQ(gdn_count(*model), 0) << "variant=" << variant;
    }
}

TEST(RecurrentGatedDeltaNetGPU, MatchesRealPrefillWhenProvided) {
    const auto* path = std::getenv("KAIROS_PREFILL_IR");
    if (!path)
        GTEST_SKIP() << "Set KAIROS_PREFILL_IR to check the original action prefill IR";
    ov::Core core;
    auto model = core.read_model(path);
    const auto inputs = model->inputs();
    const auto outputs = model->outputs();
    ov::pass::Manager manager;
    manager.register_pass<ov::intel_gpu::FuseRecurrentGatedDeltaNet>();
    manager.run_passes(model);
    EXPECT_EQ(gdn_count(*model), 7);
    for (const auto& node : model->get_ordered_ops())
        EXPECT_NE(node->get_type_name(), std::string("Loop"));
    ASSERT_EQ(model->inputs().size(), inputs.size());
    ASSERT_EQ(model->outputs().size(), outputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) {
        EXPECT_EQ(model->input(i).get_names(), inputs[i].get_names());
        EXPECT_EQ(model->input(i).get_partial_shape(), inputs[i].get_partial_shape());
        EXPECT_EQ(model->input(i).get_element_type(), inputs[i].get_element_type());
    }
    for (size_t i = 0; i < outputs.size(); ++i) {
        EXPECT_EQ(model->output(i).get_names(), outputs[i].get_names());
        EXPECT_EQ(model->output(i).get_partial_shape(), outputs[i].get_partial_shape());
        EXPECT_EQ(model->output(i).get_element_type(), outputs[i].get_element_type());
    }
}

TEST(RecurrentGatedDeltaNetGPU, CompilesUnrelatedModelWithoutFlags) {
    GDNEnvironment environment;
    auto input = std::make_shared<ov::opset13::Parameter>(ov::element::f32, ov::Shape{1, 16});
    auto model = std::make_shared<ov::Model>(
        ov::OutputVector{std::make_shared<ov::opset13::Relu>(input)}, ov::ParameterVector{input});
    ov::Core core;
    auto request = core.compile_model(model, "GPU", {ov::enable_profiling(true)}).create_infer_request();
    auto tensor = request.get_input_tensor();
    for (size_t i = 0; i < tensor.get_size(); ++i)
        tensor.data<float>()[i] = static_cast<float>(i) - 8.f;
    request.infer();
    check_profile(request, 0);
}

TEST(RecurrentGatedDeltaNetGPU, CompilesUnmatchedLoopWithoutFlags) {
    GDNEnvironment environment;
    RecurrentOptions options;
    options.wrong_delta = true;
    ov::Core core;
    auto request = core.compile_model(recurrent_model(options), "GPU",
                                      {ov::hint::inference_precision(ov::element::f32),
                                       ov::enable_profiling(true)}).create_infer_request();
    for (size_t i = 0; i < 5; ++i) {
        auto tensor = request.get_input_tensor(i);
        for (size_t j = 0; j < tensor.get_size(); ++j)
            tensor.data<float>()[j] = 0.1f;
    }
    request.infer();
    check_profile(request, 0);
}

TEST(RecurrentGatedDeltaNetGPU, QueriesSupportedLoopWithoutFlags) {
    GDNEnvironment environment;
    auto model = recurrent_model();
    ov::Core core;
    const auto supported = core.query_model(model, "GPU");
    for (const auto& node : model->get_ordered_ops()) {
        if (ov::is_type<ov::opset13::Loop>(node)) {
            EXPECT_EQ(supported.count(node->get_friendly_name()), 1);
        }
    }
}

TEST(RecurrentGatedDeltaNetGPU, DefaultFusionNumericalParityRepeatAndExportImport) {
    GDNEnvironment environment;
    for (const auto type : {ov::element::f32, ov::element::f16}) {
        auto model = recurrent_model({}, type);
        ov::Core core;
        const ov::AnyMap properties{ov::hint::inference_precision(type), ov::num_streams(1),
                                    ov::enable_profiling(true)};
        GDNEnvironment::set("OV_GPU_ENABLE_RECURRENT_GDN_FUSION", "NO");
        auto baseline = core.compile_model(model, "GPU", properties).create_infer_request();
        std::mt19937 generator(17);
        std::uniform_real_distribution<float> random(-0.5f, 0.5f);
        ov::TensorVector inputs;
        for (size_t i = 0; i < model->get_parameters().size(); ++i) {
            ov::Tensor tensor(type, model->get_parameters()[i]->get_shape());
            for (size_t j = 0; j < tensor.get_size(); ++j) {
                const float value = random(generator) + (i == 4 ? 0.5f : 0.f);
                if (type == ov::element::f16)
                    tensor.data<ov::float16>()[j] = ov::float16(value);
                else
                    tensor.data<float>()[j] = value;
            }
            baseline.set_input_tensor(i, tensor);
            inputs.push_back(tensor);
        }
        baseline.infer();
        check_profile(baseline, 0);
        const auto expected = baseline.get_output_tensor();
        GDNEnvironment::set("OV_GPU_ENABLE_RECURRENT_GDN_FUSION", nullptr);
        auto compiled = core.compile_model(model, "GPU", properties);
        auto request = compiled.create_infer_request();
        auto compare = [&](ov::InferRequest& candidate) {
            for (size_t i = 0; i < inputs.size(); ++i)
                candidate.set_input_tensor(i, inputs[i]);
            candidate.infer();
            const auto output = candidate.get_output_tensor();
            double error = 0, norm = 0;
            for (size_t i = 0; i < expected.get_size(); ++i) {
                const float a = type == ov::element::f16 ? float(expected.data<const ov::float16>()[i]) : expected.data<const float>()[i];
                const float b = type == ov::element::f16 ? float(output.data<const ov::float16>()[i]) : output.data<const float>()[i];
                ASSERT_TRUE(std::isfinite(a) && std::isfinite(b));
                error += double(a - b) * (a - b);
                norm += double(a) * a;
            }
            ASSERT_GT(norm, 0);
            EXPECT_LE(std::sqrt(error / norm), type == ov::element::f16 ? 0.005 : 0.0001);
            check_profile(candidate);
        };
        compare(request);
        ov::Tensor first(type, request.get_output_tensor().get_shape());
        request.get_output_tensor().copy_to(first);
        compare(request);
        const auto repeated = request.get_output_tensor();
        EXPECT_EQ(std::memcmp(first.data(), repeated.data(), first.get_byte_size()), 0);
        std::stringstream stream;
        compiled.export_model(stream);
        auto restored = core.import_model(stream, "GPU", properties).create_infer_request();
        compare(restored);
    }
}

}  // namespace
