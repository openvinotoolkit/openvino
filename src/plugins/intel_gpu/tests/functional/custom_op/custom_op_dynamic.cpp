// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "openvino/core/op_extension.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/if.hpp"
#include "openvino/op/loop.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/negative.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/pass/serialize.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "openvino/runtime/properties.hpp"
#include "shared_test_classes/base/ov_behavior_test_utils.hpp"

using namespace ::testing;

namespace ov {
namespace test {
namespace intel_gpu {

namespace {

enum class CacheCase { Path, Precision, Axis, If, Loop, LoopInvariant, LoopTripProducer, Extension };

class CacheConcat : public ov::op::Op {
public:
    OPENVINO_OP("CacheConcat", "cache_test_extension");

    CacheConcat() = default;
    CacheConcat(const ov::OutputVector& inputs, int64_t axis) : Op(inputs), m_axis(axis) {
        constructor_validate_and_infer_types();
    }

    bool visit_attributes(ov::AttributeVisitor& visitor) override {
        visitor.on_attribute("axis", m_axis);
        return true;
    }

    void validate_and_infer_types() override {
        ov::op::v0::Concat concat(input_values(), m_axis);
        set_output_type(0, concat.get_output_element_type(0), concat.get_output_partial_shape(0));
    }

    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& inputs) const override {
        return std::make_shared<CacheConcat>(inputs, m_axis);
    }

private:
    int64_t m_axis = 1;
};

class StaticInputWorkSize : public ov::op::Op {
public:
    OPENVINO_OP("StaticInputWorkSize", "cache_test_extension");

    StaticInputWorkSize() = default;
    explicit StaticInputWorkSize(const ov::Output<ov::Node>& input) : Op({input}) {
        constructor_validate_and_infer_types();
    }

    void validate_and_infer_types() override {
        set_output_type(0, get_input_element_type(0), ov::Shape{1, 1, 1, 4});
    }

    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& inputs) const override {
        return std::make_shared<StaticInputWorkSize>(inputs.at(0));
    }
};

class CustomCacheFiles : public ::testing::Test {
protected:
    void SetUp() override {
        auto path = ov::test::utils::generateTestFilePrefix() + "_dynamic_custom_cache";
        ASSERT_TRUE(std::filesystem::create_directory(path));
        directory = std::move(path);
    }

    void TearDown() override {
        if (!directory.empty()) {
            std::error_code error;
            std::filesystem::remove_all(directory, error);
            EXPECT_FALSE(error);
        }
    }

    std::filesystem::path directory;
};

TEST_F(CustomCacheFiles, smoke_StaticInputWorkSizesKeepLogicalAxis) {
    {
        std::ofstream kernel(directory / "custom.cl");
        kernel << R"(
__kernel void copy_input(__global const float* input, __global float* output) {
    const size_t index = get_global_id(0);
    output[index] = input[index];
})";
        ASSERT_TRUE(kernel.good());
        std::ofstream xml(directory / "custom.xml");
        xml << R"(
<CustomLayer name="StaticInputWorkSize" type="SimpleGPU" version="1">
    <Kernel entry="copy_input"><Source filename="custom.cl"/></Kernel>
    <Buffers>
        <Tensor arg-index="0" type="input" port-index="0" format="BFYX"/>
        <Tensor arg-index="1" type="output" port-index="0" format="BFYX"/>
    </Buffers>
    <WorkSizes dim="input" global="X,1,1" local="X,1,1"/>
</CustomLayer>)";
        ASSERT_TRUE(xml.good());
    }

    const ov::Shape input_shape{1, 4};
    const auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, input_shape);
    const auto custom = std::make_shared<StaticInputWorkSize>(parameter);
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{custom}, ov::ParameterVector{parameter});
    ov::Core core;
    auto compiled = core.compile_model(model,
                                       ov::test::utils::DEVICE_GPU,
                                       {{"CONFIG_FILE", (directory / "custom.xml").string()}});
    auto request = compiled.create_infer_request();
    ov::Tensor input(ov::element::f32, input_shape);
    const std::vector<float> expected{1.f, 2.f, 3.f, 4.f};
    std::copy(expected.begin(), expected.end(), input.data<float>());
    request.set_input_tensor(input);
    request.infer();

    const auto output = request.get_output_tensor();
    ASSERT_EQ(output.get_shape(), (ov::Shape{1, 1, 1, 4}));
    const auto* data = output.data<const float>();
    EXPECT_EQ(std::vector<float>(data, data + output.get_size()), expected);
}

class DynamicCustomCache : public CustomCacheFiles, public ::testing::WithParamInterface<CacheCase> {
protected:
    void write_kernel_config(const char* layer, bool concat, bool half) {
        std::ofstream kernel(directory / "custom.cl");
        if (concat) {
            kernel << R"(
__kernel void custom(__global const float* x, __global const float* y, __global float* z) {
    const size_t index = get_global_id(0);
    const size_t width = get_global_size(0) / 2;
    z[index] = index < width ? x[index] : y[index - width];
})";
        } else {
            if (half) {
                kernel << "#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n";
            }
            const char* type = half ? "half" : "float";
            kernel << "__kernel void custom(__global const " << type << "* x, __global " << type
                   << "* y) { size_t i = get_global_id(0); y[i] = fmax(x[i], (" << type << ")0); }\n";
        }
        ASSERT_TRUE(kernel.good());
        std::ofstream xml(directory / "custom.xml");
        xml << "<CustomLayer name=\"" << layer
            << R"(" type="SimpleGPU" version="1">
    <Kernel entry="custom"><Source filename="custom.cl"/></Kernel>
    <Buffers><Tensor arg-index="0" type="input" port-index="0" format="BFYX"/>)";
        if (concat) {
            xml << R"(<Tensor arg-index="1" type="input" port-index="1" format="BFYX"/>
             <Tensor arg-index="2" type="output" port-index="0" format="BFYX"/>)";
        } else {
            xml << R"(<Tensor arg-index="1" type="output" port-index="0" format="BFYX"/>)";
        }
        xml << R"(</Buffers>
    <WorkSizes global="B*F*Y*X,1,1" local="1,1,1"/>
</CustomLayer>)";
        ASSERT_TRUE(xml.good());
    }
};

TEST_P(DynamicCustomCache, RestoresCachedAndExportedPrograms) {
    const auto mode = GetParam();
    const bool concat = mode == CacheCase::Axis || mode == CacheCase::Extension;
    const bool half = mode == CacheCase::Precision;
    const bool loop = mode == CacheCase::Loop || mode == CacheCase::LoopInvariant || mode == CacheCase::LoopTripProducer;
    const auto* device = ov::test::utils::DEVICE_GPU;
    ov::Core core;
    if (half) {
        const auto capabilities = core.get_property(device, ov::device::capabilities);
        if (std::find(capabilities.begin(), capabilities.end(), "FP16") == capabilities.end()) {
            GTEST_SKIP() << "The precision cache case requires FP16 support";
        }
    }
    const char* layer = mode == CacheCase::Extension ? "CacheConcat" : (concat ? "Concat" : "Relu");
    ASSERT_NO_FATAL_FAILURE(write_kernel_config(layer, concat, half));

    const ov::PartialShape shape{-1, concat ? -1 : 4};
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
    ov::ParameterVector parameters{input};
    ov::Output<ov::Node> result;
    const auto one = ov::op::v0::Constant::create(ov::element::f32, {}, {1.0f});
    const auto relu = [](const ov::Output<ov::Node>& value) {
        auto node = std::make_shared<ov::op::v0::Relu>(value);
        node->set_friendly_name("custom_op");
        return node;
    };
    const auto concat_op = [&](int64_t axis) -> std::shared_ptr<ov::Node> {
        ov::OutputVector values{parameters[0], parameters[1]};
        std::shared_ptr<ov::Node> node;
        if (mode == CacheCase::Extension) {
            node = std::make_shared<CacheConcat>(values, axis);
        } else {
            node = std::make_shared<ov::op::v0::Concat>(values, axis);
        }
        node->set_friendly_name("custom_op");
        return node;
    };

    if (concat) {
        parameters.push_back(std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape));
        result = concat_op(0);
    } else if (mode == CacheCase::If) {
        auto condition = std::make_shared<ov::op::v0::Parameter>(ov::element::boolean, ov::Shape{});
        parameters.push_back(condition);
        auto then_input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
        auto else_input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
        auto then_body = std::make_shared<ov::Model>(ov::OutputVector{relu(then_input)}, ov::ParameterVector{then_input});
        auto else_body = std::make_shared<ov::Model>(ov::OutputVector{std::make_shared<ov::op::v0::Negative>(else_input)},
                                                    ov::ParameterVector{else_input});
        auto branch = std::make_shared<ov::op::v8::If>(condition);
        branch->set_then_body(then_body);
        branch->set_else_body(else_body);
        branch->set_input(input, then_input, else_input);
        result = branch->set_output(then_body->get_results().at(0), else_body->get_results().at(0));
        branch->validate_and_infer_types();
    } else if (loop) {
        auto trip = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{});
        parameters.push_back(trip);
        auto body_input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
        ov::Output<ov::Node> activation = relu(body_input);
        ov::Output<ov::Node> trip_count = trip;
        if (mode == CacheCase::LoopTripProducer) {
            activation = std::make_shared<ov::op::v1::Add>(activation, one);
            auto increment = ov::op::v0::Constant::create(ov::element::i64, {}, {int64_t{1}});
            trip_count = std::make_shared<ov::op::v1::Add>(trip_count, increment);
        }
        auto condition = ov::op::v0::Constant::create(ov::element::boolean, {}, {true});
        auto body = std::make_shared<ov::Model>(ov::OutputVector{condition, activation}, ov::ParameterVector{body_input});
        auto operation = std::make_shared<ov::op::v5::Loop>(trip_count, condition);
        operation->set_function(body);
        if (mode == CacheCase::LoopInvariant) {
            operation->set_invariant_input(body_input, input);
        } else {
            operation->set_merged_input(body_input, input, activation);
        }
        operation->set_special_body_ports({-1, 0});
        result = operation->get_iter_value(activation, -1);
        operation->validate_and_infer_types();
    } else if (half) {
        auto shifted = std::make_shared<ov::op::v1::Add>(input, one);
        auto two = ov::op::v0::Constant::create(ov::element::f32, {}, {2.0f});
        result = std::make_shared<ov::op::v1::Multiply>(relu(shifted), two);
    } else {
        result = relu(input);
    }

    const auto model = std::make_shared<ov::Model>(ov::OutputVector{result}, parameters, "CustomLayerCacheRestoration");
    const auto xml = directory / "model.xml";
    ov::pass::Serialize(xml, directory / "model.bin").run_on_model(model);
    ov::AnyMap config{ov::cache_dir((directory / "cache").string()),
                      ov::hint::inference_precision(half ? ov::element::f16 : ov::element::f32),
                      ov::num_streams(1),
                      {"CONFIG_FILE", (directory / "custom.xml").string()}};
    const auto compile = [&](ov::Core& compiler) {
        if (mode == CacheCase::Extension) {
            compiler.add_extension(std::make_shared<ov::OpExtension<CacheConcat>>());
        }
        return mode == CacheCase::Path ? compiler.compile_model(xml, device, config)
                                       : compiler.compile_model(model, device, config);
    };

    std::stringstream blob(std::ios::in | std::ios::out | std::ios::binary);
    {
        ov::Core cold_core;
        auto cold = compile(cold_core);
        ASSERT_FALSE(cold.get_property(ov::loaded_from_cache));
        cold.export_model(blob);
    }
    const auto warm = compile(core);
    ASSERT_TRUE(warm.get_property(ov::loaded_from_cache));
    config.erase(ov::cache_dir.name());
    if (concat) {
        const auto conflicting_model = std::make_shared<ov::Model>(ov::OutputVector{concat_op(1)}, parameters);
        config.insert(ov::hint::model(conflicting_model));
    }
    blob.seekg(0);
    const auto imported = core.import_model(blob, device, config);

    for (auto compiled : {warm, imported}) {
        auto request = compiled.create_infer_request();
        for (const size_t batch : {1, 3, 2}) {
            const size_t width = concat ? 3 : 4;
            ov::Tensor values(ov::element::f32, {batch, width});
            for (size_t i = 0; i < values.get_size(); ++i) {
                values.data<float>()[i] = static_cast<float>(i) - 4.0f;
            }
            request.set_input_tensor(0, values);
            if (concat) {
                ov::Tensor second(ov::element::f32, {batch, width});
                for (size_t i = 0; i < values.get_size(); ++i) {
                    second.data<float>()[i] = values.data<const float>()[i] + 20.0f;
                }
                request.set_input_tensor(1, second);
            } else if (loop) {
                ov::Tensor trip(ov::element::i64, {});
                *trip.data<int64_t>() = 3;
                request.set_input_tensor(1, trip);
            }
            const auto check = [&](bool then_branch) {
                if (mode == CacheCase::If) {
                    ov::Tensor condition(ov::element::boolean, {});
                    *condition.data<bool>() = then_branch;
                    request.set_input_tensor(1, condition);
                }
                request.infer();
                const auto output = request.get_output_tensor();
                ASSERT_EQ(output.get_shape(), (ov::Shape{concat ? batch * 2 : batch, width}));
                ASSERT_EQ(output.get_element_type(), ov::element::f32);
                for (size_t i = 0; i < output.get_size(); ++i) {
                    const float value = values.data<const float>()[i % values.get_size()];
                    float expected = std::max(value, 0.0f);
                    if (concat) {
                        expected = value + (i < values.get_size() ? 0.0f : 20.0f);
                    } else if (!then_branch) {
                        expected = -value;
                    } else if (half) {
                        expected = std::max(value + 1.0f, 0.0f) * 2.0f;
                    } else if (mode == CacheCase::LoopTripProducer) {
                        expected += 4.0f;
                    }
                    EXPECT_EQ(std::memcmp(output.data<const float>() + i, &expected, sizeof(float)), 0)
                        << "batch=" << batch << ", i=" << i;
                }
            };
            ASSERT_NO_FATAL_FAILURE(check(true));
            if (mode == CacheCase::If) {
                ASSERT_NO_FATAL_FAILURE(check(false));
            }
        }
    }
}

INSTANTIATE_TEST_SUITE_P(smoke_GPU,
                         DynamicCustomCache,
                         ::testing::Values(CacheCase::Path,
                                           CacheCase::Precision,
                                           CacheCase::Axis,
                                           CacheCase::If,
                                           CacheCase::Loop,
                                           CacheCase::LoopInvariant,
                                           CacheCase::LoopTripProducer,
                                           CacheCase::Extension));

}  // namespace

class CustomAddOp : public ov::op::Op {
private:
    float m_alpha;
    float m_beta;

public:
    OPENVINO_OP("CustomAddOp", "gpu_opset");

    CustomAddOp() = default;

    CustomAddOp(const ov::Output<ov::Node>& input, float alpha, float beta) : Op({input}), m_alpha(alpha), m_beta(beta) {
        constructor_validate_and_infer_types();
    }

    void validate_and_infer_types() override {
        set_output_size(1);
        set_output_type(0, get_input_element_type(0), get_input_partial_shape(0));
    }

    bool visit_attributes(ov::AttributeVisitor& visitor) override {
        visitor.on_attribute("alpha", m_alpha);
        visitor.on_attribute("beta", m_beta);
        return true;
    }

    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override {
        OPENVINO_ASSERT(new_args.size() == 1, "Incorrect number of new arguments");
        return std::make_shared<CustomAddOp>(new_args[0], m_alpha, m_beta);
    }

    bool has_evaluate() const override {
        return true;
    }

    bool evaluate(ov::TensorVector& outputs, const ov::TensorVector& inputs) const override {
        auto in = inputs[0];
        auto out = outputs[0];
        out.set_shape(in.get_shape());
        for (size_t i = 0; i < out.get_size(); i++) {
            out.data<float>()[i] = in.data<float>()[i] * m_alpha + m_beta;
        }
        return true;
    }
};

class CustomAdd2OutputsOp : public ov::op::Op {
public:
    OPENVINO_OP("CustomAdd2OutputsOp", "gpu_opset");

    CustomAdd2OutputsOp() = default;

    CustomAdd2OutputsOp(const ov::OutputVector& inputs) : Op(inputs) {
        constructor_validate_and_infer_types();
    }

    void validate_and_infer_types() override {
        set_output_size(2);
        set_output_type(0, get_input_element_type(0), get_input_partial_shape(0));
        set_output_type(1, get_input_element_type(0), get_input_partial_shape(0));
    }

    bool visit_attributes(ov::AttributeVisitor& visitor) override {
        return true;
    }

    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override {
        OPENVINO_ASSERT(new_args.size() == 3, "Incorrect number of new arguments");
        return std::make_shared<CustomAdd2OutputsOp>(new_args);
    }

    bool has_evaluate() const override {
        return true;
    }

    bool evaluate(ov::TensorVector& outputs, const ov::TensorVector& inputs) const override {
        const float* pBias0 = inputs[1].data<float>();
        const float* pBias1 = inputs[2].data<float>();

        const auto& in = inputs[0];
        auto& out0 = outputs[0];
        auto& out1 = outputs[1];

        out0.set_shape(in.get_shape());
        out1.set_shape(in.get_shape());

        auto total = in.get_size();
        if (in.get_element_type() == ov::element::f32) {
            auto* ptr_in = in.data<float>();
            auto* ptr_out1 = out0.data<float>();
            auto* ptr_out2 = out1.data<float>();
            for (size_t i = 0; i < total; i++) {
                ptr_out1[i] = ptr_in[i] + pBias0[0];
                ptr_out2[i] = ptr_in[i] + pBias1[0];
            }
        }

        return true;
    }
};

const float CONST_BIAS[2] = {0.1f, 0.2f};

using CustomOpDynamicTestParams = std::tuple<std::vector<ov::Shape>,            // input shape
                                             std::vector<std::vector<float>>>;  // input data
class CustomOpDynamic : public ov::test::TestsCommon, public testing::WithParamInterface<CustomOpDynamicTestParams> {
    void SetUp() override {
        generate_config_files();
    };

    void TearDown() override {
        ov::test::utils::removeFile(config_cl);
        ov::test::utils::removeFile(config_cl_2);
        ov::test::utils::removeFile(config_xml);
    }

public:
    static std::string getTestCaseName(const testing::TestParamInfo<CustomOpDynamicTestParams>& obj) {
        std::vector<ov::Shape> input_shapes;
        std::vector<std::vector<float>> input_datas;
        std::tie(input_shapes, input_datas) = obj.param;

        std::ostringstream result;
        result << "input_shape=";
        for (auto shape : input_shapes) {
            result << shape;
        }
        return result.str();
    }

    static const size_t dim1 = 1;
    void run() {
        std::vector<ov::Shape> input_shapes;
        std::vector<std::vector<float>> input_datas;
        std::tie(input_shapes, input_datas) = GetParam();
        ASSERT_TRUE(input_shapes.size() == input_datas.size());

        ov::Core core;
        float alpha = 1.0, beta = 0.1;
        const size_t output_num = 2; // dynamic model has 2 outputs.
        auto model = generate_model_with_custom_add_op(alpha, beta, ov::PartialShape{-1, dim1, -1}, "dynamic");

        ov::AnyMap config = {ov::hint::inference_precision(ov::element::f32), {"CONFIG_FILE", config_xml}};
        auto compiled_model = core.compile_model(model, ov::test::utils::DEVICE_GPU, config);

        check_custom_op_num(compiled_model, output_num);

        auto ireq = compiled_model.create_infer_request();
        for (size_t i = 0; i < input_datas.size(); i++) {
            auto input = ov::Tensor({ov::element::f32}, input_shapes[i], input_datas[i].data());
            ireq.set_input_tensor(0, input);
            ireq.infer();
            check_output(ireq, input, alpha, beta, output_num);
        }
    }

    void check_custom_op_num(ov::CompiledModel& compiled_model, int expected_output_num) {
        auto runtime_graph = compiled_model.get_runtime_model();
        auto ops = runtime_graph->get_ordered_ops();

        int found_custom_op_num = 0;
        for (auto op : ops) {
            if (op->get_rt_info()[ov::exec_model_info::LAYER_TYPE].as<std::string>() == "CustomGPUPrimitive") {
                found_custom_op_num++;
            }
        }
        ASSERT_EQ(found_custom_op_num, expected_output_num);
    }

    void check_output(ov::InferRequest ireq, ov::Tensor& input, float alpha, float beta, size_t output_num) {
        for (size_t j = 0; j < output_num; j++) {
            auto output = ireq.get_output_tensor(j);
            std::vector<float> actual(output.data<float>(), output.data<float>() + output.get_size());

            ASSERT_EQ(output.get_element_type(), element::f32);

            float* inp_data = input.data<float>();
            for (size_t i = 0; i < output.get_size(); i++) {
                ASSERT_FLOAT_EQ(actual[i], inp_data[i] * alpha + beta + (output_num == 1u ? 0 : CONST_BIAS[j]));
            }
        }
    }

protected:
    std::string config_cl;
    std::string config_cl_2;
    std::string config_xml;

    void generate_config_files() {
        config_cl = ov::test::utils::generateTestFilePrefix() + "_custom_op_dynamic.cl";
        config_cl_2 = ov::test::utils::generateTestFilePrefix() + "_custom_op_dynamic_2.cl";
        config_xml = ov::test::utils::generateTestFilePrefix() + "_custom_op_dynamic.xml";

        std::string content_cl = R"(
        __kernel void custom_add_kernel(
            __global const INPUT0_TYPE* inp0,
            __global OUTPUT0_TYPE* outp) {
            const uint b = (uint)get_global_id(0);
            const uint f = (uint)get_global_id(1);
            const uint y = (uint)get_global_id(2);
            #if INPUT0_DIMS_SIZE == 4
                const uint x = 0;
            #endif
    
            const unsigned src_index = b*INPUT0_DIMS[1]*INPUT0_DIMS[2]*INPUT0_DIMS[3] + f*INPUT0_DIMS[2]*INPUT0_DIMS[3] + y*INPUT0_DIMS[3] + x;
            const unsigned dst_index = src_index;
    
            outp[dst_index] = inp0[src_index] * alpha + beta;
        })";

        std::string content_cl_2 = R"(
        __kernel void custom_add_with_2_outputs_kernel(
            __global const INPUT0_TYPE* inp0,
            __global const INPUT1_TYPE* inp1,
            __global const INPUT2_TYPE* inp2,
            __global OUTPUT0_TYPE* outp0,
            __global OUTPUT1_TYPE* outp1) {
            int b = get_global_id(0);
            int f = get_global_id(1);
            int y = get_global_id(2);
            const unsigned id = b*INPUT0_DIMS[1]*INPUT0_DIMS[2]*INPUT0_DIMS[3] + f*INPUT0_DIMS[2]*INPUT0_DIMS[3] + y*INPUT0_DIMS[3];
            outp0[id] = inp0[id] + inp1[0];
            outp1[id] = inp0[id] + inp2[0];
        })";

        std::string content_xml = R"(
            <CustomLayer name="CustomAddOp" type="SimpleGPU" version="1">
                <Kernel entry="custom_add_kernel">
                    <Source filename=")" + config_cl + R"("/>
                    <Define name="alpha" type="float" param="alpha" default="1.0"/>
                    <Define name="beta" type="float" param="beta" default="0.1"/>
                </Kernel>
                <Buffers>
                    <Tensor arg-index="0" type="input" port-index="0" format="BFYX"/>
                    <Tensor arg-index="1" type="output" port-index="0" format="BFYX"/>
                </Buffers>
                <CompilerOptions options="-cl-mad-enable"/>
                <WorkSizes global="B,F,Y"/>
            </CustomLayer>)";

        std::string content_xml_2 = R"(
            <CustomLayer name="CustomAdd2OutputsOp" type="SimpleGPU" version="1">
            <Kernel entry="custom_add_with_2_outputs_kernel">
                <Source filename=")" + config_cl_2 + R"("/>
            </Kernel>
            <Buffers>
                <Tensor arg-index="0" type="input" port-index="0" format="BFYX"/>
                <Tensor arg-index="1" type="input" port-index="1" format="BFYX"/>
                <Tensor arg-index="2" type="input" port-index="2" format="BFYX"/>
                <Tensor arg-index="3" type="output" port-index="0" format="BFYX"/>
                <Tensor arg-index="4" type="output" port-index="1" format="BFYX"/>
            </Buffers>
            <CompilerOptions options="-cl-mad-enable"/>
            <WorkSizes global="B,F,Y"/>
            </CustomLayer>
        )";

        ov::test::utils::createFile(config_cl, content_cl);
        ov::test::utils::createFile(config_cl_2, content_cl_2);
        ov::test::utils::createFile(config_xml, content_xml + content_xml_2);
    }

    std::shared_ptr<ov::Model> generate_model_with_custom_add_op(float alpha, float beta, ov::PartialShape inp_shape, const std::string& model_name_suffix ) {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, inp_shape);
        auto op_custom_1 = std::make_shared<CustomAddOp>(input, alpha, beta);

        if (model_name_suffix == "static") {
            auto result = std::make_shared<ov::op::v0::Result>(op_custom_1->output(0));
            return std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input}, "model_with_custom_op_" + model_name_suffix);
        }

        auto const1 = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{1}, std::vector<size_t>{1});
        const1->set_friendly_name("Const_1");
        const1->fill_data(ov::element::f32, CONST_BIAS[0]);
        auto const2 = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{1}, std::vector<size_t>{1});
        const2->set_friendly_name("Const_2");
        const2->fill_data(ov::element::f32, CONST_BIAS[1]);

        auto op_custom_2 = std::make_shared<CustomAdd2OutputsOp>(ov::OutputVector{op_custom_1->output(0), const1->output(0), const2->output(0)});

        auto result_1 = std::make_shared<ov::op::v0::Result>(op_custom_2->output(0));
        auto result_2 = std::make_shared<ov::op::v0::Result>(op_custom_2->output(1));
        return std::make_shared<ov::Model>(ov::ResultVector{result_1, result_2}, ov::ParameterVector{input}, "model_with_custom_op_" + model_name_suffix);
    }
};

class CustomOpStatic : public CustomOpDynamic {
public:
    void run() {
        std::vector<ov::Shape> input_shapes;
        std::vector<std::vector<float>> input_datas;
        std::tie(input_shapes, input_datas) = GetParam();
        ASSERT_EQ(input_shapes.size(), input_datas.size());
        ASSERT_EQ(input_shapes.size(), 1u);

        ov::Core core;
        float alpha = 1.0, beta = 0.1;
        const size_t output_num = 1; // static model has 1 outputs.
        auto model = generate_model_with_custom_add_op(alpha, beta, ov::PartialShape(input_shapes[0]), "static");

        ov::AnyMap config = {ov::hint::inference_precision(ov::element::f32), {"CONFIG_FILE", config_xml}};
        auto compiled_model = core.compile_model(model, ov::test::utils::DEVICE_GPU, config);

        check_custom_op_num(compiled_model, output_num);

        auto ireq = compiled_model.create_infer_request();
        auto input = ov::Tensor({ov::element::f32}, input_shapes[0], input_datas[0].data());
        ireq.set_input_tensor(0, input);
        ireq.infer();

        check_output(ireq, input, alpha, beta, output_num);
    }
};

TEST_P(CustomOpDynamic, Accuracy) {
    run();
}

TEST_P(CustomOpStatic, Accuracy) {
    run();
}

const std::vector<ov::Shape> input_shapes{{1, CustomOpDynamic::dim1, 2}, {2, CustomOpDynamic::dim1, 3}};
const std::vector<std::vector<float>> input_datas{{0.2, 0.4}, {0.2, 0.4, 0.3, 0.5, 0.7, 0.9}};

INSTANTIATE_TEST_SUITE_P(smoke_GPU_Accuracy,
                         CustomOpDynamic,
                         ::testing::Combine(::testing::Values(input_shapes), ::testing::Values(input_datas)),
                         CustomOpDynamic::getTestCaseName);

const std::vector<ov::Shape> input_static_shapes{{2, 2, 3}};
const std::vector<std::vector<float>> input_static_datas{{0.2, 0.4, 0.3, 0.5, 0.7, 0.9, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6}};

INSTANTIATE_TEST_SUITE_P(smoke_GPU_Accuracy,
                         CustomOpStatic,
                         ::testing::Combine(::testing::Values(input_static_shapes), ::testing::Values(input_static_datas)),
                         CustomOpStatic::getTestCaseName);

}  // namespace intel_gpu
}  // namespace test
}  // namespace ov
