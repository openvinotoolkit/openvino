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
#include "recurrent_gated_delta_net.hpp"

namespace {

using tests::RecurrentOptions;
using tests::recurrent_model;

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
