// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/gated_delta_net.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <sstream>

#include "common_test_utils/common_utils.hpp"
#include "common_test_utils/ov_tensor_utils.hpp"
#include "common_test_utils/ov_test_utils.hpp"
#include "common_test_utils/test_common.hpp"
#include "openvino/op/bitwise_and.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/properties.hpp"

namespace {

using GatedDeltaNetParams = std::tuple<std::vector<ov::Shape>,  // Input shapes: query, key, value, state, gate, beta
                                       ov::element::Type,       // Input precision
                                       bool>;                   // fuse_qk_l2norm

class GatedDeltaNetStaticTest : public testing::WithParamInterface<GatedDeltaNetParams>, public ov::test::TestsCommon {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<GatedDeltaNetParams>& obj) {
        const auto& [input_shapes, precision, fuse_qk_l2norm] = obj.param;

        std::ostringstream result;
        result << "IS=";
        for (size_t i = 0; i < input_shapes.size(); i++) {
            result << ov::test::utils::vec2str(input_shapes[i]);
            if (i < input_shapes.size() - 1)
                result << "_";
        }
        result << "_prec=" << precision;
        result << "_fuse_l2norm=" << fuse_qk_l2norm;
        return result.str();
    }

protected:
    void SetUp() override {
        const auto& [input_shapes, precision, fuse_qk_l2norm] = GetParam();

        auto query = std::make_shared<ov::op::v0::Parameter>(precision, input_shapes[0]);
        auto key = std::make_shared<ov::op::v0::Parameter>(precision, input_shapes[1]);
        auto value = std::make_shared<ov::op::v0::Parameter>(precision, input_shapes[2]);
        auto state = std::make_shared<ov::op::v0::Parameter>(precision, input_shapes[3]);
        auto gate = std::make_shared<ov::op::v0::Parameter>(precision, input_shapes[4]);
        auto beta = std::make_shared<ov::op::v0::Parameter>(precision, input_shapes[5]);

        auto gdn = std::make_shared<ov::op::internal::GatedDeltaNet>(query, key, value, state, gate, beta, fuse_qk_l2norm);

        auto result0 = std::make_shared<ov::op::v0::Result>(gdn->output(0));
        auto result1 = std::make_shared<ov::op::v0::Result>(gdn->output(1));

        model = std::make_shared<ov::Model>(ov::ResultVector{result0, result1}, ov::ParameterVector{query, key, value, state, gate, beta}, "GatedDeltaNetTest");
    }

    std::map<std::shared_ptr<ov::op::v0::Parameter>, ov::Tensor> generate_inputs() {
        std::map<std::shared_ptr<ov::op::v0::Parameter>, ov::Tensor> inputs;
        const auto& params = model->get_parameters();
        for (size_t i = 0; i < params.size(); ++i) {
            ov::test::utils::InputGenerateData in_data(0.0, 1, 1000, 1);
            if (i == 4) {
                in_data = ov::test::utils::InputGenerateData(-1, 1, 1000, 1);
            }
            inputs[params[i]] = ov::test::utils::create_and_fill_tensor(params[i]->get_element_type(), params[i]->get_shape(), in_data);
        }
        return inputs;
    }

    std::shared_ptr<ov::Model> model;
};

TEST_P(GatedDeltaNetStaticTest, CompareWithTemplate) {
    auto inputs = generate_inputs();

    // Build input tensor vector for infer_on_template
    ov::TensorVector input_tensors;
    for (const auto& param : model->get_parameters()) {
        input_tensors.push_back(inputs.at(param));
    }

    // Run on TEMPLATE (reference)
    auto ref_outputs = ov::test::utils::infer_on_template(model, input_tensors);

    // Run on GPU
    ov::Core core;
    auto compiled_gpu = core.compile_model(model, "GPU");
    auto req_gpu = compiled_gpu.create_infer_request();
    for (const auto& [param, tensor] : inputs) {
        req_gpu.set_tensor(param->output(0), tensor);
    }
    req_gpu.infer();

    // Compare outputs
    for (size_t i = 0; i < model->get_output_size(); i++) {
        auto out_gpu = req_gpu.get_output_tensor(i);
        ov::test::utils::compare(ref_outputs[i], out_gpu, 1e-2, 1e-2);
    }
}

// Shapes: query[B,S,qk_H,D], key[B,S,qk_H,D], value[B,S,v_H,Dv], state[B,v_H,D,Dv], gate[B,S,v_H], beta[B,S,v_H]
const std::vector<std::vector<ov::Shape>> static_shapes = {
    // B=1, S=1, qk_H=4, v_H=4, D=16, Dv=16 (minimal)
    {{1, 1, 4, 16}, {1, 1, 4, 16}, {1, 1, 4, 16}, {1, 4, 16, 16}, {1, 1, 4}, {1, 1, 4}},
    // B=1, S=1, qk_H=32, v_H=32, D=128, Dv=128 (typical LLM decode)
    {{1, 1, 32, 128}, {1, 1, 32, 128}, {1, 1, 32, 128}, {1, 32, 128, 128}, {1, 1, 32}, {1, 1, 32}},
    // B=1, S=16, qk_H=2, v_H=2, D=16, Dv=32 (seq_len > 1, different D and Dv)
    {{1, 16, 2, 16}, {1, 16, 2, 16}, {1, 16, 2, 32}, {1, 2, 16, 32}, {1, 16, 2}, {1, 16, 2}},
    // B=2, S=1, qk_H=8, v_H=8, D=64, Dv=64 (batch > 1)
    {{2, 1, 8, 64}, {2, 1, 8, 64}, {2, 1, 8, 64}, {2, 8, 64, 64}, {2, 1, 8}, {2, 1, 8}},
    // B=1, S=4, qk_H=2, v_H=8, D=16, Dv=16 (GQA: v_H is multiple of qk_H)
    {{1, 4, 2, 16}, {1, 4, 2, 16}, {1, 4, 8, 16}, {1, 8, 16, 16}, {1, 4, 8}, {1, 4, 8}},
};

INSTANTIATE_TEST_SUITE_P(smoke_GatedDeltaNetStatic,
                         GatedDeltaNetStaticTest,
                         ::testing::Combine(::testing::ValuesIn(static_shapes), ::testing::Values(ov::element::f32), ::testing::Values(false, true)),
                         GatedDeltaNetStaticTest::getTestCaseName);

using HeadMapping = ov::op::internal::GatedDeltaNet::HeadMapping;

struct GatedDeltaNetReplayParams {
    ov::element::Type precision;
    size_t dk;
    size_t dv;
    bool per_key_gate;
    HeadMapping mapping;
    bool dynamic;
};

class GatedDeltaNetReplayTest : public testing::WithParamInterface<GatedDeltaNetReplayParams>, public ov::test::TestsCommon {
public:
    static std::string get_test_case_name(const testing::TestParamInfo<GatedDeltaNetReplayParams>& info) {
        const auto& [precision, dk, dv, per_key_gate, mapping, dynamic] = info.param;
        std::ostringstream name;
        name << precision << "_Dk" << dk << "_Dv" << dv << (per_key_gate ? "_PerKeyGate" : "_ScalarGate")
             << (mapping == HeadMapping::GROUPED ? "_Grouped" : "_Interleaved") << (dynamic ? "_Dynamic" : "_Static");
        return name.str();
    }

protected:
    std::vector<ov::Shape> input_shapes(size_t batch, size_t tokens, size_t capacity) const {
        const auto& cfg = GetParam();
        const auto gate_width = cfg.per_key_gate ? cfg.dk : 1;
        return {{batch, tokens, 2, cfg.dk},
                {batch, tokens, 2, cfg.dk},
                {batch, tokens, 4, cfg.dv},
                {batch, 4, cfg.dv, cfg.dk},
                {batch, tokens, 4, gate_width},
                {batch, tokens, 4, 1},
                {batch, capacity, 2, cfg.dk},
                {batch, capacity, 4, cfg.dv},
                {batch, capacity, 4, gate_width},
                {batch, capacity, 4, 1},
                {batch},
                {}};
    }

    ov::element::Type input_type(size_t port) const {
        const auto precision = GetParam().precision;
        if (port == 10) {
            return precision == ov::element::f32 ? ov::element::i64 : ov::element::i32;
        }
        return port == 11 ? ov::element::boolean : precision;
    }

    std::shared_ptr<ov::Model> build_model(size_t tokens) const {
        const auto& cfg = GetParam();
        const auto shapes = input_shapes(4, tokens, 3);
        ov::ParameterVector parameters;
        ov::OutputVector args;
        for (size_t i = 0; i < shapes.size(); ++i) {
            ov::PartialShape shape(shapes[i]);
            if (cfg.dynamic && i < 11) {
                shape[0] = ov::Dimension::dynamic();
                if (i < 10 && i != 3) {
                    shape[1] = ov::Dimension::dynamic();
                }
            }
            auto param = std::make_shared<ov::op::v0::Parameter>(input_type(i), shape);
            parameters.push_back(param);
            args.push_back(param);
        }
        auto gdn = std::make_shared<ov::op::internal::GatedDeltaNet>(args, cfg.mapping);
        auto outputs = gdn->outputs();
        if (input_type(10) == ov::element::i64) {
            // Exercise a shared count input. The low bit is the same after integer lowering.
            const auto mask = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {1});
            outputs.push_back(std::make_shared<ov::op::v13::BitwiseAnd>(args[10], mask));
        }
        return std::make_shared<ov::Model>(outputs, parameters);
    }

    void check(const std::shared_ptr<ov::Model>& model, ov::InferRequest& request, size_t batch, size_t tokens, size_t capacity) const {
        const auto shapes = input_shapes(batch, tokens, capacity);
        ov::TensorVector inputs;
        for (size_t port = 0; port < shapes.size(); ++port) {
            inputs.emplace_back(input_type(port), shapes[port]);
            auto& tensor = inputs.back();
            if (port < 10) {
                for (size_t i = 0; i < tensor.get_size(); ++i) {
                    const auto value = 0.2f * std::sin(static_cast<float>(i % 97) * 0.17f + static_cast<float>(port));
                    if (tensor.get_element_type() == ov::element::f32) {
                        tensor.data<float>()[i] = value;
                    } else {
                        tensor.data<ov::float16>()[i] = ov::float16(value);
                    }
                }
            }
        }
        const auto p = static_cast<int32_t>(capacity);
        const std::array<int32_t, 4> counts{0, p, -1, p + 1};
        const std::array<int64_t, 4> wide_counts{0, p, std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::max()};
        for (size_t i = 0; i < batch; ++i) {
            if (input_type(10) == ov::element::i64) {
                inputs[10].data<int64_t>()[i] = wide_counts[i];
            } else {
                inputs[10].data<int32_t>()[i] = counts[i];
            }
        }
        for (const bool commit_live : {false, true}) {
            SCOPED_TRACE(::testing::Message() << "B=" << batch << " T=" << tokens << " P=" << capacity << " commit_live=" << commit_live);
            inputs[11].data<char>()[0] = commit_live;
            const auto reference = ov::test::utils::infer_on_template(model, inputs);
            for (size_t i = 0; i < inputs.size(); ++i) {
                request.set_input_tensor(i, inputs[i]);
            }
            request.infer();
            const auto tol = GetParam().precision == ov::element::f32 ? 1e-4 : 2e-3;
            for (size_t i = 0; i < reference.size(); ++i) {
                ov::test::utils::compare(reference[i], request.get_output_tensor(i), tol, tol);
            }
        }
    }
};

TEST_P(GatedDeltaNetReplayTest, CompareWithTemplate) {
    const auto& cfg = GetParam();
    const size_t tokens = cfg.dynamic ? 3 : 1;
    const auto model = build_model(tokens);
    ov::Core core;
    auto compiled = core.compile_model(model, "GPU", ov::hint::inference_precision(cfg.precision));
    auto request = compiled.create_infer_request();
    check(model, request, 4, tokens, 3);
    if (cfg.dynamic) {
        check(model, request, 1, 1, 0);
        check(model, request, 4, tokens, 3);
        std::stringstream blob;
        compiled.export_model(blob);
        auto imported = core.import_model(blob, "GPU").create_infer_request();
        check(model, imported, 4, tokens, 3);
    }
}

INSTANTIATE_TEST_SUITE_P(smoke_GatedDeltaNetReplay,
                         GatedDeltaNetReplayTest,
                         ::testing::Values(GatedDeltaNetReplayParams{ov::element::f32, 128, 128, false, HeadMapping::GROUPED, false},
                                           GatedDeltaNetReplayParams{ov::element::f16, 128, 8, true, HeadMapping::INTERLEAVED, true},
                                           GatedDeltaNetReplayParams{ov::element::f32, 7, 8, true, HeadMapping::INTERLEAVED, true},
                                           GatedDeltaNetReplayParams{ov::element::f16, 128, 5, false, HeadMapping::GROUPED, true}),
                         GatedDeltaNetReplayTest::get_test_case_name);

}  // namespace
