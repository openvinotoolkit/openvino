// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "common/utils.hpp"
#include "common_test_utils/ov_tensor_utils.hpp"
#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/runtime/intel_npu/properties.hpp"
#include "shared_test_classes/base/ov_behavior_test_utils.hpp"

namespace {

// Minimal protobuf wire-format encoder for building a genuine ONNX QDQ ModelProto in memory
// without requiring a runtime ONNX or protobuf library dependency in the test target.
class ProtoWriter {
public:
    void writeVarint(uint64_t v) {
        while (v >= 0x80) {
            m_buf.push_back(static_cast<char>((v & 0x7F) | 0x80));
            v >>= 7;
        }
        m_buf.push_back(static_cast<char>(v));
    }

    void writeTag(uint32_t fieldNumber, uint32_t wireType) {
        writeVarint((static_cast<uint64_t>(fieldNumber) << 3) | wireType);
    }

    void writeInt64(uint32_t fieldNumber, int64_t v) {
        writeTag(fieldNumber, 0);
        writeVarint(static_cast<uint64_t>(v));
    }

    void writeInt32(uint32_t fieldNumber, int32_t v) {
        writeTag(fieldNumber, 0);
        writeVarint(static_cast<uint64_t>(static_cast<int64_t>(v)));
    }

    void writeBytes(uint32_t fieldNumber, const void* data, size_t size) {
        writeTag(fieldNumber, 2);
        writeVarint(size);
        m_buf.append(static_cast<const char*>(data), size);
    }

    void writeString(uint32_t fieldNumber, const std::string& s) {
        writeBytes(fieldNumber, s.data(), s.size());
    }

    void writeMessage(uint32_t fieldNumber, const std::string& msg) {
        writeBytes(fieldNumber, msg.data(), msg.size());
    }

    std::string take() {
        return std::move(m_buf);
    }

private:
    std::string m_buf;
};

enum OnnxElemType : int32_t {
    ONNX_FLOAT = 1,
    ONNX_UINT8 = 2,
    ONNX_INT8 = 3,
};

enum OnnxAttrType : int32_t {
    ONNX_ATTR_INT = 2,
    ONNX_ATTR_INTS = 7,
};

std::string makeValueInfo(const std::string& name, int32_t elemType, const std::vector<int64_t>& shape) {
    ProtoWriter shapeProto;
    for (int64_t d : shape) {
        ProtoWriter dim;
        dim.writeInt64(1, d);                    // TensorShapeProto.Dimension.dim_value = 1
        shapeProto.writeMessage(1, dim.take());  // TensorShapeProto.dim = 1
    }

    ProtoWriter tensorType;
    tensorType.writeInt32(1, elemType);             // TypeProto.Tensor.elem_type = 1
    tensorType.writeMessage(2, shapeProto.take());  // TypeProto.Tensor.shape = 2

    ProtoWriter typeProto;
    typeProto.writeMessage(1, tensorType.take());  // TypeProto.tensor_type = 1

    ProtoWriter valueInfo;
    valueInfo.writeString(1, name);               // ValueInfoProto.name = 1
    valueInfo.writeMessage(2, typeProto.take());  // ValueInfoProto.type = 2
    return valueInfo.take();
}

std::string makeScalarTensorFloat(const std::string& name, float value) {
    ProtoWriter t;
    t.writeInt32(2, ONNX_FLOAT);             // TensorProto.data_type = 2
    t.writeString(8, name);                  // TensorProto.name = 8
    t.writeBytes(9, &value, sizeof(value));  // TensorProto.raw_data = 9
    return t.take();
}

std::string makeScalarTensorUint8(const std::string& name, uint8_t value) {
    ProtoWriter t;
    t.writeInt32(2, ONNX_UINT8);             // TensorProto.data_type = 2
    t.writeString(8, name);                  // TensorProto.name = 8
    t.writeBytes(9, &value, sizeof(value));  // TensorProto.raw_data = 9
    return t.take();
}

std::string makeScalarTensorInt8(const std::string& name, int8_t value) {
    ProtoWriter t;
    t.writeInt32(2, ONNX_INT8);              // TensorProto.data_type = 2
    t.writeString(8, name);                  // TensorProto.name = 8
    t.writeBytes(9, &value, sizeof(value));  // TensorProto.raw_data = 9
    return t.take();
}

std::string makeInt8WeightTensor(const std::string& name, const std::vector<int64_t>& dims, uint32_t seed) {
    size_t count = 1;
    for (int64_t d : dims) {
        count *= static_cast<size_t>(d);
    }
    std::vector<int8_t> weights(count);
    uint32_t state = seed ? seed : 1u;
    for (size_t i = 0; i < count; ++i) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        // Small signed weights in [-15, 15] to avoid saturating uint8 intermediate activations.
        weights[i] = static_cast<int8_t>(static_cast<int32_t>(state % 31u) - 15);
    }

    ProtoWriter t;
    for (int64_t d : dims) {
        t.writeInt64(1, d);  // TensorProto.dims = 1
    }
    t.writeInt32(2, ONNX_INT8);                       // TensorProto.data_type = 2
    t.writeString(8, name);                           // TensorProto.name = 8
    t.writeBytes(9, weights.data(), weights.size());  // TensorProto.raw_data = 9
    return t.take();
}

std::string makeAttrInt(const std::string& name, int64_t value) {
    ProtoWriter a;
    a.writeString(1, name);           // AttributeProto.name = 1
    a.writeInt64(3, value);           // AttributeProto.i = 3
    a.writeInt32(20, ONNX_ATTR_INT);  // AttributeProto.type = 20
    return a.take();
}

std::string makeAttrInts(const std::string& name, const std::vector<int64_t>& values) {
    ProtoWriter a;
    a.writeString(1, name);  // AttributeProto.name = 1
    for (int64_t v : values) {
        a.writeInt64(8, v);  // AttributeProto.ints = 8
    }
    a.writeInt32(20, ONNX_ATTR_INTS);  // AttributeProto.type = 20
    return a.take();
}

std::string makeNode(const std::string& opType,
                     const std::string& name,
                     const std::vector<std::string>& inputs,
                     const std::vector<std::string>& outputs,
                     const std::vector<std::string>& attrs = {}) {
    ProtoWriter n;
    for (const auto& in : inputs) {
        n.writeString(1, in);  // NodeProto.input = 1
    }
    for (const auto& out : outputs) {
        n.writeString(2, out);  // NodeProto.output = 2
    }
    n.writeString(3, name);    // NodeProto.name = 3
    n.writeString(4, opType);  // NodeProto.op_type = 4
    for (const auto& attr : attrs) {
        n.writeMessage(5, attr);  // NodeProto.attribute = 5
    }
    return n.take();
}

// Builds an ONNX QDQ model reproducing OpenVINO issue #41299:
//   x -> Q/DQ -> Add(x_dq, Conv1x1(x_dq)) -> QuantizeLinear -> add_q (uint8 graph output)
//   add_q -> DequantizeLinear -> Conv1x1(C->6C) -> DWConv3x3(s=2) -> Conv1x1(6C->32)
//         -> Conv1x1(32->192) -> DWConv3x3(s=1) -> y (float32 graph output)
std::string buildQdqAddOutputBranchOnnx(int64_t channels, int64_t height, int64_t width) {
    ProtoWriter graph;
    graph.writeString(2, "qdq_add_output_branch");

    auto addQParamsU8 = [&](const std::string& prefix, float scale, uint8_t zp) {
        graph.writeMessage(5, makeScalarTensorFloat(prefix + "_scale", scale));
        graph.writeMessage(5, makeScalarTensorUint8(prefix + "_zp", zp));
    };
    auto addQParamsI8 = [&](const std::string& prefix, float scale, int8_t zp) {
        graph.writeMessage(5, makeScalarTensorFloat(prefix + "_scale", scale));
        graph.writeMessage(5, makeScalarTensorInt8(prefix + "_zp", zp));
    };

    // Quantize/Dequantize input x
    addQParamsU8("x", 0.05f, 128);
    graph.writeMessage(1, makeNode("QuantizeLinear", "Q_x", {"x", "x_scale", "x_zp"}, {"x_q"}));
    graph.writeMessage(1, makeNode("DequantizeLinear", "DQ_x", {"x_q", "x_scale", "x_zp"}, {"x_dq"}));

    // Residual branch: Conv1x1(C -> C)
    graph.writeMessage(5, makeInt8WeightTensor("w0", {channels, channels, 1, 1}, 101));
    addQParamsI8("w0", 0.02f, 0);
    addQParamsU8("conv0", 0.05f, 128);
    graph.writeMessage(1, makeNode("DequantizeLinear", "DQ_w0", {"w0", "w0_scale", "w0_zp"}, {"w0_dq"}));
    graph.writeMessage(1,
                       makeNode("Conv",
                                "Conv_0",
                                {"x_dq", "w0_dq"},
                                {"conv0_out"},
                                {makeAttrInts("kernel_shape", {1, 1}),
                                 makeAttrInts("strides", {1, 1}),
                                 makeAttrInts("pads", {0, 0, 0, 0})}));
    graph.writeMessage(1, makeNode("QuantizeLinear", "Q_conv0", {"conv0_out", "conv0_scale", "conv0_zp"}, {"conv0_q"}));
    graph.writeMessage(1,
                       makeNode("DequantizeLinear", "DQ_conv0", {"conv0_q", "conv0_scale", "conv0_zp"}, {"conv0_dq"}));

    // Add + QuantizeLinear -> exposed uint8 output `add_q`
    addQParamsU8("add", 0.08f, 128);
    graph.writeMessage(1, makeNode("Add", "Add_0", {"x_dq", "conv0_dq"}, {"add_out"}));
    graph.writeMessage(1, makeNode("QuantizeLinear", "Q_add", {"add_out", "add_scale", "add_zp"}, {"add_q"}));

    // Downstream consumer chain fed by `add_q`
    graph.writeMessage(1, makeNode("DequantizeLinear", "DQ_add", {"add_q", "add_scale", "add_zp"}, {"add_dq"}));

    auto addQConv = [&](const std::string& tag,
                        const std::string& inputName,
                        const std::string& outputName,
                        const std::vector<int64_t>& wDims,
                        int64_t kernel,
                        int64_t stride,
                        int64_t pad,
                        int64_t group,
                        uint32_t seed) {
        const std::string wName = "w_" + tag;
        const std::string wDq = wName + "_dq";
        const std::string convOut = tag + "_conv_out";
        const std::string qOut = tag + "_q";

        graph.writeMessage(5, makeInt8WeightTensor(wName, wDims, seed));
        addQParamsI8(wName, 0.02f, 0);
        addQParamsU8(tag, 0.08f, 128);

        graph.writeMessage(
            1,
            makeNode("DequantizeLinear", "DQ_" + wName, {wName, wName + "_scale", wName + "_zp"}, {wDq}));
        graph.writeMessage(1,
                           makeNode("Conv",
                                    "Conv_" + tag,
                                    {inputName, wDq},
                                    {convOut},
                                    {makeAttrInts("kernel_shape", {kernel, kernel}),
                                     makeAttrInts("strides", {stride, stride}),
                                     makeAttrInts("pads", {pad, pad, pad, pad}),
                                     makeAttrInt("group", group)}));
        graph.writeMessage(1, makeNode("QuantizeLinear", "Q_" + tag, {convOut, tag + "_scale", tag + "_zp"}, {qOut}));
        graph.writeMessage(
            1,
            makeNode("DequantizeLinear", "DQ_" + tag, {qOut, tag + "_scale", tag + "_zp"}, {outputName}));
    };

    const int64_t expandedC = 6 * channels;
    addQConv("c1", "add_dq", "c1_dq", {expandedC, channels, 1, 1}, 1, 1, 0, 1, 202);
    addQConv("c2", "c1_dq", "c2_dq", {expandedC, 1, 3, 3}, 3, 2, 1, expandedC, 303);
    addQConv("c3", "c2_dq", "c3_dq", {32, expandedC, 1, 1}, 1, 1, 0, 1, 404);
    addQConv("c4", "c3_dq", "c4_dq", {192, 32, 1, 1}, 1, 1, 0, 1, 505);
    addQConv("c5", "c4_dq", "y", {192, 1, 3, 3}, 3, 1, 1, 192, 606);

    graph.writeMessage(11, makeValueInfo("x", ONNX_FLOAT, {1, channels, height, width}));
    graph.writeMessage(12, makeValueInfo("add_q", ONNX_UINT8, {1, channels, height, width}));
    graph.writeMessage(12, makeValueInfo("y", ONNX_FLOAT, {1, 192, height / 2, width / 2}));

    ProtoWriter opset;
    opset.writeString(1, "");
    opset.writeInt64(2, 13);

    ProtoWriter model;
    model.writeInt64(1, 7);               // ModelProto.ir_version = 7
    model.writeMessage(7, graph.take());  // ModelProto.graph = 7
    model.writeMessage(8, opset.take());  // ModelProto.opset_import = 8
    return model.take();
}

struct QdqAddShape {
    int64_t channels;
    int64_t height;
    int64_t width;
};

using QdqAddOutputParams = std::tuple<QdqAddShape, std::string, ov::AnyMap>;

}  // namespace

namespace ov::test::behavior {

class QdqAddOutputBufferTests : public testing::WithParamInterface<QdqAddOutputParams>, public OVInferRequestTestBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<QdqAddOutputParams>& obj) {
        const auto& [shape, targetDevice, configuration] = obj.param;
        std::string sanitizedDevice = targetDevice;
        std::replace(sanitizedDevice.begin(), sanitizedDevice.end(), ':', '_');
        std::ostringstream result;
        result << "C=" << shape.channels << "_H=" << shape.height << "_W=" << shape.width
               << "_targetDevice=" << sanitizedDevice;
        for (const auto& configItem : configuration) {
            result << "_configItem=" << configItem.first << "_";
            configItem.second.print(result);
        }
        return result.str();
    }

    void SetUp() override {
        SKIP_IF_CURRENT_TEST_IS_DISABLED();
        std::tie(m_shape, target_device, m_configuration) = this->GetParam();
        APIBaseTest::SetUp();
    }

protected:
    QdqAddShape m_shape{};
    ov::AnyMap m_configuration;
    std::shared_ptr<ov::Core> m_core = utils::PluginCache::get().core();
};

TEST_P(QdqAddOutputBufferTests, IntermediateUint8AddOutputMatchesReference) {
    const std::string onnxBytes = buildQdqAddOutputBranchOnnx(m_shape.channels, m_shape.height, m_shape.width);
    std::shared_ptr<ov::Model> model;
    OV_ASSERT_NO_THROW(model = m_core->read_model(onnxBytes, ov::Tensor()));
    ASSERT_NE(model, nullptr);
    ASSERT_EQ(model->outputs().size(), 2u);
    ASSERT_EQ(model->output(0).get_element_type(), ov::element::u8);
    ASSERT_EQ(model->output(0).get_shape(),
              (ov::Shape{1,
                         static_cast<size_t>(m_shape.channels),
                         static_cast<size_t>(m_shape.height),
                         static_cast<size_t>(m_shape.width)}));

    // Spatially non-uniform deterministic input so left/right halves of `add_q` are distinct.
    const ov::Shape inputShape{1,
                               static_cast<size_t>(m_shape.channels),
                               static_cast<size_t>(m_shape.height),
                               static_cast<size_t>(m_shape.width)};
    ov::Tensor inputTensor(ov::element::f32, inputShape);
    float* inputData = inputTensor.data<float>();
    const size_t H = static_cast<size_t>(m_shape.height);
    const size_t W = static_cast<size_t>(m_shape.width);
    const size_t C = static_cast<size_t>(m_shape.channels);
    for (size_t c = 0; c < C; ++c) {
        for (size_t h = 0; h < H; ++h) {
            for (size_t w = 0; w < W; ++w) {
                const size_t idx = (c * H + h) * W + w;
                const float xNorm = static_cast<float>(w) / static_cast<float>(W) - 0.5f;
                const float yNorm = static_cast<float>(h) / static_cast<float>(H) - 0.5f;
                const float cPhase = static_cast<float>(c % 7) * 0.25f;
                inputData[idx] = 2.5f * xNorm + 0.75f * yNorm + std::sin(cPhase + xNorm * 3.0f);
            }
        }
    }

    const ov::TensorVector refOutputs = ov::test::utils::infer_on_template(model, {inputTensor});
    ASSERT_EQ(refOutputs.size(), 2u);
    ASSERT_EQ(refOutputs[0].get_element_type(), ov::element::u8);

    ov::CompiledModel compiledModel;
    OV_ASSERT_NO_THROW(compiledModel = m_core->compile_model(model, target_device, m_configuration));
    ov::InferRequest inferRequest;
    OV_ASSERT_NO_THROW(inferRequest = compiledModel.create_infer_request());
    OV_ASSERT_NO_THROW(inferRequest.set_input_tensor(inputTensor));
    OV_ASSERT_NO_THROW(inferRequest.infer());

    const ov::Tensor npuAddOutput = inferRequest.get_tensor(model->output(0));
    ASSERT_EQ(npuAddOutput.get_element_type(), ov::element::u8);
    ASSERT_EQ(npuAddOutput.get_shape(), refOutputs[0].get_shape());
    // Allow up to 2 LSB for fp16/QDQ rounding differences while still catching large buffer corruption.
    OV_ASSERT_NO_THROW(ov::test::utils::compare(refOutputs[0], npuAddOutput, ov::element::u8, 2.0, 0.0));

    // Explicitly guard against the reported failure mode where the right half duplicates the left half.
    const uint8_t* addData = npuAddOutput.data<const uint8_t>();
    const size_t halfW = W / 2;
    size_t halfMismatchCount = 0;
    for (size_t c = 0; c < C; ++c) {
        for (size_t h = 0; h < H; ++h) {
            const size_t rowOffset = (c * H + h) * W;
            for (size_t w = 0; w < halfW; ++w) {
                if (addData[rowOffset + w] != addData[rowOffset + halfW + w]) {
                    ++halfMismatchCount;
                }
            }
        }
    }
    ASSERT_GT(halfMismatchCount, 0u) << "Right half of add_q duplicates the left half";

    const ov::Tensor npuFinalOutput = inferRequest.get_tensor(model->output(1));
    ASSERT_EQ(npuFinalOutput.get_element_type(), ov::element::f32);
    ASSERT_EQ(npuFinalOutput.get_shape(), refOutputs[1].get_shape());
    const float* finalData = npuFinalOutput.data<const float>();
    for (size_t i = 0; i < npuFinalOutput.get_size(); ++i) {
        ASSERT_TRUE(std::isfinite(finalData[i])) << "Non-finite value at final output index " << i;
    }
}

}  // namespace ov::test::behavior

namespace {

using namespace ov::test::behavior;

const std::vector<QdqAddShape> reproducerShapes = {
    {24, 56, 56},
    {8, 56, 56},
    {24, 28, 28},
};

const std::vector<ov::AnyMap> npuConfigs = {
    {ov::intel_npu::qdq_optimization(false)},
    {ov::intel_npu::qdq_optimization(true)},
};

INSTANTIATE_TEST_SUITE_P(smoke_BehaviorTests,
                         QdqAddOutputBufferTests,
                         ::testing::Combine(::testing::ValuesIn(reproducerShapes),
                                            ::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::ValuesIn(npuConfigs)),
                         ov::test::utils::appendPlatformTypeTestName<QdqAddOutputBufferTests>);

}  // namespace
