// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>

#include "custom_kernels.hpp"
#include "intel_npu/ops/npu_custom_op.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/op.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/pass/manager.hpp"

using intel_npu::ConvertToNPUCustomOp;
using intel_npu::CustomKernelConfig;
using ov::intel_npu::op::NPUCustomOp;

namespace {

// A user custom op with one attribute of every scalar C++ type, visited in a fixed order.
class TestKernelOp : public ov::op::Op {
public:
    OPENVINO_OP("TestKernelOp", "test_opset");

    TestKernelOp() = default;
    explicit TestKernelOp(const ov::OutputVector& inputs) : Op(inputs) {
        constructor_validate_and_infer_types();
    }

    void validate_and_infer_types() override {
        set_output_type(0, get_input_element_type(0), get_input_partial_shape(0));
        set_output_type(1, ov::element::i32, ov::PartialShape{2});
    }

    bool visit_attributes(ov::AttributeVisitor& visitor) override {
        visitor.on_attribute("b", m_b);
        visitor.on_attribute("i8", m_i8);
        visitor.on_attribute("i16", m_i16);
        visitor.on_attribute("i32", m_i32);
        visitor.on_attribute("i64", m_i64);
        visitor.on_attribute("u8", m_u8);
        visitor.on_attribute("u16", m_u16);
        visitor.on_attribute("u32", m_u32);
        visitor.on_attribute("u64", m_u64);
        visitor.on_attribute("f32", m_f32);
        visitor.on_attribute("f64", m_f64);
        return true;
    }

    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& inputs) const override {
        return std::make_shared<TestKernelOp>(inputs);
    }

private:
    bool m_b = true;
    int8_t m_i8 = -8;
    int16_t m_i16 = -16;
    int32_t m_i32 = -32;
    int64_t m_i64 = -64;
    uint8_t m_u8 = 8;
    uint16_t m_u16 = 16;
    uint32_t m_u32 = 32;
    uint64_t m_u64 = 64;
    float m_f32 = 0.5f;
    double m_f64 = 0.25;
};

class StringAttrOp : public ov::op::Op {
public:
    OPENVINO_OP("StringAttrOp", "test_opset");

    StringAttrOp() = default;
    explicit StringAttrOp(const ov::OutputVector& inputs) : Op(inputs) {
        constructor_validate_and_infer_types();
    }
    void validate_and_infer_types() override {
        set_output_type(0, get_input_element_type(0), get_input_partial_shape(0));
    }
    bool visit_attributes(ov::AttributeVisitor& visitor) override {
        visitor.on_attribute("mode", m_mode);
        return true;
    }
    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& inputs) const override {
        return std::make_shared<StringAttrOp>(inputs);
    }

private:
    std::string m_mode = "fast";
};

class ConvertToNPUCustomOpTest : public ::testing::Test {
protected:
    void SetUp() override {
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        _dir = std::filesystem::temp_directory_path() / (std::string("npu_custom_op_") + info->name());
        std::filesystem::create_directories(_dir);
        write_file(_dir / "kernel_4000.elf", {0x7F, 'E', 'L', 'F', 4, 0, 0, 0});
        write_file(_dir / "kernel_5000.elf", {0x7F, 'E', 'L', 'F', 5, 0, 0, 0});
        write_file(_dir / "kernel_any.elf", {0x7F, 'E', 'L', 'F', 0xA, 0, 0, 0});
        write_file(_dir / "not_an.elf", {'J', 'U', 'N', 'K'});
    }

    void TearDown() override {
        std::error_code ec;
        std::filesystem::remove_all(_dir, ec);
    }

    static void write_file(const std::filesystem::path& path, const std::vector<uint8_t>& data) {
        std::ofstream file(path, std::ios::binary);
        file.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    }

    std::shared_ptr<CustomKernelConfig> config(const std::string& layers) const {
        return CustomKernelConfig::parse("<CustomLayerCollection target=\"NPU\">" + layers + "</CustomLayerCollection>",
                                         _dir);
    }

    static std::string layer(const std::string& name, const std::string& sources) {
        return "<CustomLayer name=\"" + name + "\"><Kernel type=\"PREBUILT\">" + sources + "</Kernel></CustomLayer>";
    }

    static void run(const std::shared_ptr<ov::Model>& model,
                    std::shared_ptr<CustomKernelConfig> config,
                    const std::string& platform = "4000") {
        ov::pass::Manager manager;
        manager.register_pass<ConvertToNPUCustomOp>(std::move(config), platform);
        manager.run_passes(model);
    }

    template <typename Op>
    static std::shared_ptr<ov::Model> make_model(ov::PartialShape shape = ov::PartialShape{1, 3, 8, 8}) {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, shape);
        auto op = std::make_shared<Op>(ov::OutputVector{input});
        op->set_friendly_name("user_op");
        op->get_rt_info()["user_key"] = std::string("user_value");
        op->output(0).set_names({"out0"});
        ov::ResultVector results;
        for (const auto& output : op->outputs()) {
            results.push_back(std::make_shared<ov::op::v0::Result>(output));
        }
        return std::make_shared<ov::Model>(results, ov::ParameterVector{input});
    }

    static std::shared_ptr<NPUCustomOp> find_custom_op(const std::shared_ptr<ov::Model>& model) {
        for (const auto& node : model->get_ops()) {
            if (auto op = ov::as_type_ptr<NPUCustomOp>(node)) {
                return op;
            }
        }
        return nullptr;
    }

    std::filesystem::path _dir;
};

}  // namespace

TEST_F(ConvertToNPUCustomOpTest, ReplacesMatchingOpWithAllAttributes) {
    auto model = make_model<TestKernelOp>();
    run(model, config(layer("TestKernelOp", "<Source path=\"kernel_any.elf\"/>")));

    const auto op = find_custom_op(model);
    ASSERT_NE(op, nullptr);
    EXPECT_EQ(op->get_friendly_name(), "user_op");
    EXPECT_EQ(op->get_rt_info().at("user_key").as<std::string>(), "user_value");
    EXPECT_EQ(op->output(0).get_names(), std::unordered_set<std::string>{"out0"});

    const auto& attributes = op->get_attributes();
    EXPECT_EQ(attributes.kernel_id, "TestKernelOp");
    EXPECT_EQ(attributes.original_type, "test_opset::TestKernelOp");
    const auto resources = NPUCustomOp::get_kernel_resources(*model, "TestKernelOp");
    EXPECT_NE(resources.config.find("<CustomLayer name=\"TestKernelOp\">"), std::string::npos);
    EXPECT_EQ(resources.elf, (std::vector<uint8_t>{0x7F, 'E', 'L', 'F', 0xA, 0, 0, 0}));
    EXPECT_EQ(resources.platform, "");

    // OpenVINO attribute adapters widen all integer types to int64 and float to double, so these are the only types a
    // visitor can observe; the order is the visit order.
    using T = NPUCustomOp::ParamType;
    const std::vector<NPUCustomOp::Param> expected{
        NPUCustomOp::make_param("b", true),
        NPUCustomOp::make_param("i8", T::i64, int64_t{-8}),
        NPUCustomOp::make_param("i16", T::i64, int64_t{-16}),
        NPUCustomOp::make_param("i32", T::i64, int64_t{-32}),
        NPUCustomOp::make_param("i64", T::i64, int64_t{-64}),
        NPUCustomOp::make_param("u8", T::i64, int64_t{8}),
        NPUCustomOp::make_param("u16", T::i64, int64_t{16}),
        NPUCustomOp::make_param("u32", T::i64, int64_t{32}),
        NPUCustomOp::make_param("u64", T::i64, int64_t{64}),
        NPUCustomOp::make_param("f32", 0.5),
        NPUCustomOp::make_param("f64", 0.25),
    };
    EXPECT_EQ(attributes.params, expected);

    const std::vector<NPUCustomOp::Output> outputs{{ov::element::f16, {1, 3, 8, 8}}, {ov::element::i32, {2}}};
    EXPECT_EQ(attributes.outputs, outputs);
}

TEST_F(ConvertToNPUCustomOpTest, LeavesUnmatchedOpsAlone) {
    auto model = make_model<TestKernelOp>();
    run(model, config(layer("OtherOp", "<Source path=\"kernel_any.elf\"/>")));
    EXPECT_EQ(find_custom_op(model), nullptr);
}

TEST_F(ConvertToNPUCustomOpTest, SelectsKernelBinaryForPlatform) {
    const auto sources = std::string("<Source path=\"kernel_any.elf\"/>") +
                         "<Source path=\"kernel_4000.elf\" platform=\"4000\"/>" +
                         "<Source path=\"kernel_5000.elf\" platform=\"5000\"/>";
    for (const auto& [platform, marker] : std::vector<std::pair<std::string, uint8_t>>{{"4000", 4},
                                                                                      {"5000", 5},
                                                                                      {"5010", 5},
                                                                                      {"6000", 0xA}}) {
        auto model = make_model<TestKernelOp>();
        run(model, config(layer("TestKernelOp", sources)), platform);
        const auto op = find_custom_op(model);
        ASSERT_NE(op, nullptr) << platform;
        EXPECT_EQ(NPUCustomOp::get_kernel_resources(*model, "TestKernelOp").elf.at(4), marker) << platform;
    }
}

TEST_F(ConvertToNPUCustomOpTest, FailsWithoutBinaryForPlatform) {
    auto model = make_model<TestKernelOp>();
    EXPECT_THROW(run(model, config(layer("TestKernelOp", "<Source path=\"kernel_5000.elf\" platform=\"5000\"/>")), "4000"),
                 ov::Exception);
}

TEST_F(ConvertToNPUCustomOpTest, RejectsNonElfBinary) {
    auto model = make_model<TestKernelOp>();
    EXPECT_THROW(run(model, config(layer("TestKernelOp", "<Source path=\"not_an.elf\"/>"))), ov::Exception);
}

TEST_F(ConvertToNPUCustomOpTest, RejectsStringAttribute) {
    auto model = make_model<StringAttrOp>();
    try {
        run(model, config(layer("StringAttrOp", "<Source path=\"kernel_any.elf\"/>")));
        FAIL() << "expected an exception";
    } catch (const ov::Exception& e) {
        EXPECT_NE(std::string(e.what()).find("attribute 'mode'"), std::string::npos) << e.what();
    }
}

TEST_F(ConvertToNPUCustomOpTest, RejectsDynamicOutputShape) {
    auto model = make_model<TestKernelOp>(ov::PartialShape{-1, 3, 8, 8});
    EXPECT_THROW(run(model, config(layer("TestKernelOp", "<Source path=\"kernel_any.elf\"/>"))), ov::Exception);
}

TEST_F(ConvertToNPUCustomOpTest, ConfigParsingErrors) {
    EXPECT_THROW(CustomKernelConfig::parse("<NotACollection/>", _dir), ov::Exception);
    EXPECT_THROW(config("<CustomLayer><Kernel><Source path=\"a.elf\"/></Kernel></CustomLayer>"), ov::Exception);
    EXPECT_THROW(config(layer("A", "")), ov::Exception);
    EXPECT_THROW(config(layer("A", "<Source path=\"a.elf\"/>") + layer("A", "<Source path=\"b.elf\"/>")),
                 ov::Exception);
}

TEST_F(ConvertToNPUCustomOpTest, StoresKernelOncePerModel) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, 3, 8, 8});
    auto first = std::make_shared<TestKernelOp>(ov::OutputVector{input});
    auto second = std::make_shared<TestKernelOp>(ov::OutputVector{first->output(0)});
    auto model = std::make_shared<ov::Model>(ov::OutputVector{second->output(0), first->output(1), second->output(1)},
                                             ov::ParameterVector{input});
    run(model, config(layer("TestKernelOp", "<Source path=\"kernel_4000.elf\" platform=\"4000\"/>")));

    size_t converted = 0;
    for (const auto& node : model->get_ops()) {
        converted += ov::is_type<NPUCustomOp>(node) ? 1 : 0;
    }
    EXPECT_EQ(converted, 2);

    const auto& table = model->get_rt_info().at(NPUCustomOp::KERNELS_RT_INFO_KEY).as<ov::AnyMap>();
    EXPECT_EQ(table.size(), 1);
    EXPECT_EQ(NPUCustomOp::get_kernel_resources(*model, "TestKernelOp").platform, "4000");
}
