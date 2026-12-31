// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "common_test_utils/test_assertions.hpp"
#include "openvino/core/model.hpp"
#include "openvino/frontend/exception.hpp"
#include "openvino/frontend/extension/conversion.hpp"
#include "openvino/frontend/tensorflow_lite/decoder.hpp"
#include "openvino/frontend/tensorflow_lite/frontend.hpp"
#include "openvino/frontend/tensorflow_lite/graph_iterator.hpp"
#include "openvino/op/abs.hpp"
#include "openvino/op/gated_delta_net.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/sigmoid.hpp"
#include "openvino/op/softplus.hpp"
#include "openvino/op/swish.hpp"

using namespace ov::frontend::tensorflow_lite;

namespace {

constexpr char kCompositeOp[] = "STABLEHLO_COMPOSITE";
constexpr char kCompositeName[] = "odml.gated_delta_block";

TensorMetaInfo tensor_info(const std::string& name, const ov::PartialShape& shape, ov::element::Type type) {
    TensorMetaInfo info;
    info.m_partial_shape = shape;
    info.m_element_type = type;
    info.m_tensor_data = nullptr;
    info.m_tensor_name = name;
    return info;
}

class TensorDecoder : public DecoderBaseTensor {
public:
    TensorDecoder(TensorMetaInfo info, int64_t input_idx, int64_t output_idx)
        : m_info(std::move(info)),
          m_input_idx(input_idx),
          m_output_idx(output_idx) {}
    TensorMetaInfo get_tensor_info() const override {
        return m_info;
    }
    int64_t get_input_idx() const override {
        return m_input_idx;
    }
    int64_t get_output_idx() const override {
        return m_output_idx;
    }
    ov::Any get_attribute(const std::string&) const override {
        return {};
    }
    size_t get_input_size() const override {
        return 0;
    }
    void get_input_node(size_t, std::string&, std::string&, size_t&) const override {}
    const std::string& get_op_type() const override {
        return m_empty;
    }
    const std::string& get_op_name() const override {
        return m_empty;
    }

private:
    TensorMetaInfo m_info;
    int64_t m_input_idx;
    int64_t m_output_idx;
    std::string m_empty;
};

class CompositeDecoder : public DecoderBaseOperation {
public:
    CompositeDecoder(std::map<std::string, ov::Any> attributes,
                     std::vector<TensorMetaInfo> inputs,
                     std::vector<TensorMetaInfo> outputs)
        : m_attributes(std::move(attributes)),
          m_inputs(std::move(inputs)),
          m_outputs(std::move(outputs)) {}
    std::string get_input_tensor_name(size_t idx) const override {
        return m_inputs.at(idx).m_tensor_name;
    }
    ov::element::Type get_input_tensor_type(size_t idx) const override {
        return m_inputs.at(idx).m_element_type;
    }
    std::string get_output_tensor_name(size_t idx) const override {
        return m_outputs.at(idx).m_tensor_name;
    }
    ov::element::Type get_output_tensor_type(size_t idx) const override {
        return m_outputs.at(idx).m_element_type;
    }
    TensorMetaInfo get_input_tensor_info(size_t idx) const override {
        return m_inputs.at(idx);
    }
    TensorMetaInfo get_output_tensor_info(size_t idx) const override {
        return m_outputs.at(idx);
    }
    size_t get_output_size() const override {
        return m_outputs.size();
    }
    ov::Any get_attribute(const std::string& name) const override {
        const auto it = m_attributes.find(name);
        return it == m_attributes.end() ? ov::Any{} : it->second;
    }
    size_t get_input_size() const override {
        return m_inputs.size();
    }
    void get_input_node(size_t, std::string&, std::string&, size_t&) const override {}
    const std::string& get_op_type() const override {
        return m_op_type;
    }
    const std::string& get_op_name() const override {
        return m_op_name;
    }

private:
    std::map<std::string, ov::Any> m_attributes;
    std::vector<TensorMetaInfo> m_inputs;
    std::vector<TensorMetaInfo> m_outputs;
    std::string m_op_type = kCompositeOp;
    std::string m_op_name = "gated_delta_block_0";
};

class SingleOpGraphIterator : public GraphIterator {
public:
    explicit SingleOpGraphIterator(std::vector<std::shared_ptr<DecoderBase>> decoders)
        : m_decoders(std::move(decoders)) {}
    size_t size() const override {
        return m_decoders.size();
    }
    void reset() override {
        m_index = 0;
    }
    void next() override {
        ++m_index;
    }
    bool is_end() const override {
        return m_index >= m_decoders.size();
    }
    std::shared_ptr<DecoderBase> get_decoder() const override {
        return m_decoders.at(m_index);
    }
    size_t get_subgraph_size() const override {
        return 0;
    }
    std::shared_ptr<GraphIterator> get_subgraph(size_t) const override {
        return nullptr;
    }

private:
    std::vector<std::shared_ptr<DecoderBase>> m_decoders;
    size_t m_index = 0;
};

struct BlockDims {
    int64_t b, t, hk, hv, dk, dv;
};

struct BlockConfig {
    BlockDims dims;
    bool with_valid_mask;
    std::string output_gate_type;  // empty: attribute absent (defaults to silu)
};

struct ModelOptions {
    size_t input_count = 0;  // 0: keep all inputs
    std::string composite_name = kCompositeName;
    std::map<std::string, ov::PartialShape> shape_overrides;  // input name -> shape
};

GraphIterator::Ptr make_block_model(const BlockConfig& cfg, const ModelOptions& options = {}) {
    const auto& d = cfg.dims;
    const auto f32 = ov::element::f32;
    const int64_t key_dim = d.hk * d.dk;
    const int64_t value_dim = d.hv * d.dv;
    std::vector<TensorMetaInfo> inputs{
        tensor_info("conv_out", {d.b, d.t, 2 * key_dim + value_dim}, f32),
        tensor_info("zba", {d.b, d.t, value_dim + 2 * d.hv}, f32),
        tensor_info("a_log", {d.hv}, f32),
        tensor_info("dt_bias", {d.hv}, f32),
        tensor_info("norm_weight", {d.dv}, f32),
        tensor_info("state", {d.b, d.hv, d.dk, d.dv}, f32),
    };
    if (cfg.with_valid_mask) {
        inputs.push_back(tensor_info("valid_mask", {d.b, d.t}, f32));
    }
    if (options.input_count != 0) {
        inputs.resize(options.input_count);
    }
    for (auto& input : inputs) {
        const auto it = options.shape_overrides.find(input.m_tensor_name);
        if (it != options.shape_overrides.end()) {
            input.m_partial_shape = it->second;
        }
    }
    const std::vector<TensorMetaInfo> outputs{
        tensor_info("out", {d.b, d.t, value_dim}, f32),
        tensor_info("new_state", {d.b, d.hv, d.dk, d.dv}, f32),
    };

    std::map<std::string, ov::Any> attributes{{"composite_name", options.composite_name},
                                              {"mode", 0},
                                              {"eps", 1e-6f},
                                              {"norm_eps", 1e-5f}};
    if (!cfg.output_gate_type.empty()) {
        attributes["output_gate_type"] = cfg.output_gate_type;
    }

    // Same order as GraphIteratorFlatBuffer: model inputs, model outputs, then operations. A model output
    // decoder that comes after its producer would not be registered as a model output.
    std::vector<std::shared_ptr<DecoderBase>> decoders;
    for (size_t i = 0; i < inputs.size(); ++i) {
        decoders.push_back(std::make_shared<TensorDecoder>(inputs[i], static_cast<int64_t>(i), -1));
    }
    for (size_t i = 0; i < outputs.size(); ++i) {
        decoders.push_back(std::make_shared<TensorDecoder>(outputs[i], -1, static_cast<int64_t>(i)));
    }
    decoders.push_back(std::make_shared<CompositeDecoder>(attributes, inputs, outputs));
    return GraphIterator::Ptr{std::make_shared<SingleOpGraphIterator>(decoders)};
}

size_t count_ops_of_type(const std::shared_ptr<ov::Model>& model, const ov::DiscreteTypeInfo& type) {
    size_t count = 0;
    for (const auto& op : model->get_ordered_ops()) {
        count += op->get_type_info() == type ? 1 : 0;
    }
    return count;
}

/// \brief Counts operations left unconverted by the frontend.
size_t count_framework_nodes(const std::shared_ptr<ov::Model>& model) {
    size_t count = 0;
    for (const auto& op : model->get_ordered_ops()) {
        count += std::string(op->get_type_name()) == "TFFrameworkNode" ? 1 : 0;
    }
    return count;
}

const BlockConfig kPrefillMasked{{1, 8, 4, 4, 16, 16}, true, ""};
const BlockConfig kSmallBlock{{1, 4, 2, 2, 16, 16}, false, ""};

void expect_rejected(const BlockConfig& cfg, const ModelOptions& options, const std::string& message) {
    FrontEnd fe;
    const auto input_model = fe.load(make_block_model(cfg, options));
    OV_EXPECT_THROW(fe.convert(input_model), ov::frontend::OpConversionFailure, testing::HasSubstr(message));
}

}  // namespace

class TFLiteGatedDeltaBlockTest : public ::testing::TestWithParam<BlockConfig> {
public:
    static std::string getTestCaseName(const ::testing::TestParamInfo<BlockConfig>& obj) {
        const auto& cfg = obj.param;
        const auto& d = cfg.dims;
        std::ostringstream result;
        result << "B" << d.b << "_T" << d.t << "_Hk" << d.hk << "_Hv" << d.hv << "_Dk" << d.dk << "_Dv" << d.dv
               << (cfg.with_valid_mask ? "_masked" : "_unmasked") << "_gate_"
               << (cfg.output_gate_type.empty() ? "default" : cfg.output_gate_type);
        return result.str();
    }
};

TEST_P(TFLiteGatedDeltaBlockTest, TranslatesWithoutInliningDecomposition) {
    const auto& cfg = GetParam();
    const auto& d = cfg.dims;
    FrontEnd fe;
    // Translated by the STABLEHLO_COMPOSITE dispatcher like odml.rms_norm: no load option is involved.
    const auto model = fe.convert(fe.load(make_block_model(cfg)));

    EXPECT_EQ(count_ops_of_type(model, ov::op::internal::GatedDeltaNet::get_type_info_static()), 1u);
    EXPECT_EQ(count_framework_nodes(model), 0u);

    const auto gdn_node = [&] {
        for (const auto& op : model->get_ordered_ops()) {
            if (auto gdn = ov::as_type_ptr<ov::op::internal::GatedDeltaNet>(op)) {
                return gdn;
            }
        }
        return std::shared_ptr<ov::op::internal::GatedDeltaNet>{};
    }();
    ASSERT_NE(gdn_node, nullptr);
    // L2 normalization is emitted explicitly as in the decomposition (mean-based RMS form), not fused into the op.
    EXPECT_FALSE(gdn_node->get_fuse_qk_l2norm());
    EXPECT_EQ(gdn_node->get_input_partial_shape(0), (ov::PartialShape{d.b, d.t, d.hk, d.dk}));
    EXPECT_EQ(gdn_node->get_input_partial_shape(1), (ov::PartialShape{d.b, d.t, d.hk, d.dk}));
    EXPECT_EQ(gdn_node->get_input_partial_shape(2), (ov::PartialShape{d.b, d.t, d.hv, d.dv}));
    EXPECT_EQ(gdn_node->get_input_partial_shape(3), (ov::PartialShape{d.b, d.hv, d.dk, d.dv}));
    EXPECT_EQ(gdn_node->get_input_partial_shape(4), (ov::PartialShape{d.b, d.t, d.hv}));
    EXPECT_EQ(gdn_node->get_input_partial_shape(5), (ov::PartialShape{d.b, d.t, d.hv}));

    // beta uses a Sigmoid; silu(z) is z * Sigmoid(z) and a sigmoid output gate is a Sigmoid: two in both cases.
    EXPECT_EQ(count_ops_of_type(model, ov::op::v0::Sigmoid::get_type_info_static()), 2u);
    EXPECT_EQ(count_ops_of_type(model, ov::op::v4::Swish::get_type_info_static()), 0u);
    // softplus is the overflow-free relu(x) + log(1 + exp(-|x|)), not the SoftPlus op.
    EXPECT_EQ(count_ops_of_type(model, ov::op::v4::SoftPlus::get_type_info_static()), 0u);
    EXPECT_EQ(count_ops_of_type(model, ov::op::v0::Relu::get_type_info_static()), 1u);
    EXPECT_EQ(count_ops_of_type(model, ov::op::v0::Abs::get_type_info_static()), 1u);
    // Sentinel clamps of the recurrence: gate <= 0 and beta >= 0.
    EXPECT_EQ(count_ops_of_type(model, ov::op::v1::Minimum::get_type_info_static()), 1u);
    EXPECT_EQ(count_ops_of_type(model, ov::op::v1::Maximum::get_type_info_static()), 1u);
    // valid_mask masks gate, beta, key, value and the GatedDeltaNet output; without it nothing is masked.
    EXPECT_EQ(count_ops_of_type(model, ov::op::v1::Select::get_type_info_static()), cfg.with_valid_mask ? 5u : 0u);

    ASSERT_EQ(model->get_output_size(), 2u);
    EXPECT_EQ(model->get_output_partial_shape(0), (ov::PartialShape{d.b, d.t, d.hv * d.dv}));
    EXPECT_EQ(model->get_output_partial_shape(1), (ov::PartialShape{d.b, d.hv, d.dk, d.dv}));
    // The new state is produced by GatedDeltaNet directly.
    EXPECT_EQ(model->output(1).get_node_shared_ptr()->get_input_node_shared_ptr(0), gdn_node);
    EXPECT_EQ(model->get_parameters().size(), cfg.with_valid_mask ? 7u : 6u);
}

INSTANTIATE_TEST_SUITE_P(TFLiteGatedDeltaBlock,
                         TFLiteGatedDeltaBlockTest,
                         ::testing::Values(BlockConfig{{1, 1, 4, 4, 16, 16}, false, ""},        // decode
                                           BlockConfig{{1, 8, 4, 4, 16, 16}, true, ""},         // prefill, masked
                                           BlockConfig{{1, 8, 2, 4, 16, 32}, true, "sigmoid"},  // GQA, sigmoid gate
                                           BlockConfig{{2, 5, 2, 4, 32, 16}, false, "silu"}),   // batch 2
                         TFLiteGatedDeltaBlockTest::getTestCaseName);

TEST(TFLiteGatedDeltaBlockShapeTest, TranslatesDynamicBatchAndSequence) {
    ModelOptions options;
    options.shape_overrides = {{"conv_out", {-1, -1, 2 * 2 * 16 + 4 * 16}},
                               {"zba", {-1, -1, 4 * 16 + 2 * 4}},
                               {"state", {-1, 4, 16, 16}},
                               {"valid_mask", {-1, -1}}};
    FrontEnd fe;
    const auto model = fe.convert(fe.load(make_block_model({{1, 8, 2, 4, 16, 16}, true, ""}, options)));
    EXPECT_EQ(count_ops_of_type(model, ov::op::internal::GatedDeltaNet::get_type_info_static()), 1u);
    ASSERT_EQ(model->get_output_size(), 2u);
    EXPECT_EQ(model->get_output_partial_shape(0), (ov::PartialShape{-1, -1, 4 * 16}));
    EXPECT_EQ(model->get_output_partial_shape(1), (ov::PartialShape{-1, 4, 16, 16}));
}

// Other composites keep going to the decomposition fallback. The test model has no decomposition
// subgraph, so such a composite is left unconverted.
TEST(TFLiteGatedDeltaBlockDispatchTest, OtherCompositesStillInlineDecomposition) {
    ModelOptions options;
    options.composite_name = "odml.some_other_block";
    FrontEnd fe;
    const auto model = fe.convert_partially(fe.load(make_block_model(kPrefillMasked, options)));
    ASSERT_EQ(model->get_output_size(), 2u);
    EXPECT_EQ(count_ops_of_type(model, ov::op::internal::GatedDeltaNet::get_type_info_static()), 0u);
    EXPECT_EQ(count_framework_nodes(model), 1u);
}

// As for odml.rms_norm, a STABLEHLO_COMPOSITE translator registered through add_extension() replaces the
// built-in dispatcher.
TEST(TFLiteGatedDeltaBlockDispatchTest, CompositeExtensionTakesPrecedence) {
    FrontEnd fe;
    fe.add_extension(std::make_shared<ov::frontend::ConversionExtension>(
        kCompositeOp,
        [](const ov::frontend::NodeContext& context) -> ov::OutputVector {
            return {context.get_input(0), context.get_input(5)};
        }));
    const auto model = fe.convert(fe.load(make_block_model(kPrefillMasked)));
    EXPECT_EQ(count_ops_of_type(model, ov::op::internal::GatedDeltaNet::get_type_info_static()), 0u);
    // The model outputs are wired to what the extension returned: the conv_out and state Parameters.
    ASSERT_EQ(model->get_output_size(), 2u);
    for (size_t i = 0; i < 2; ++i) {
        EXPECT_TRUE(ov::is_type<ov::op::v0::Parameter>(model->output(i).get_node_shared_ptr()->get_input_node_ptr(0)))
            << "output " << i;
    }
}

TEST(TFLiteGatedDeltaBlockUnsupportedTest, RejectsWrongInputCount) {
    ModelOptions options;
    options.input_count = 5;
    expect_rejected(kSmallBlock, options, "expects 6 or 7 inputs");
}

TEST(TFLiteGatedDeltaBlockUnsupportedTest, RejectsUnknownOutputGateType) {
    expect_rejected({{1, 4, 2, 2, 16, 16}, false, "gelu"}, {}, "unsupported output_gate_type");
}

TEST(TFLiteGatedDeltaBlockUnsupportedTest, RejectsDynamicHeadCount) {
    ModelOptions options;
    options.shape_overrides = {{"state", {1, -1, 16, 16}}};
    expect_rejected(kSmallBlock, options, "recurrent_state must be [B, Hv, Dk, Dv]");
}

TEST(TFLiteGatedDeltaBlockUnsupportedTest, RejectsZeroHeadDim) {
    ModelOptions options;
    options.shape_overrides = {{"state", {1, 2, 0, 16}}};
    expect_rejected(kSmallBlock, options, "must be positive");
}

TEST(TFLiteGatedDeltaBlockUnsupportedTest, RejectsConvOutChannelMismatch) {
    ModelOptions options;
    options.shape_overrides = {{"conv_out", {1, 4, 2 * 2 * 16 + 2 * 16 + 1}}};
    expect_rejected(kSmallBlock, options, "conv_out channels");
}

TEST(TFLiteGatedDeltaBlockUnsupportedTest, RejectsValueHeadsNotMultipleOfKeyHeads) {
    // Hk=3 key heads with Hv=4 value heads.
    expect_rejected({{1, 4, 3, 4, 16, 16}, false, ""}, {}, "is not a multiple of Hk=");
}

TEST(TFLiteGatedDeltaBlockUnsupportedTest, RejectsZbaChannelMismatch) {
    ModelOptions options;
    options.shape_overrides = {{"zba", {1, 4, 2 * 16 + 2 * 2 + 1}}};
    expect_rejected(kSmallBlock, options, "zba must be");
}

TEST(TFLiteGatedDeltaBlockUnsupportedTest, RejectsNormWeightMismatch) {
    ModelOptions options;
    options.shape_overrides = {{"norm_weight", {1}}};
    expect_rejected(kSmallBlock, options, "norm_weight must be");
}

// GatedDeltaNet does not check that its inputs agree on batch and sequence length, and broadcasting would
// accept a size-1 dimension, so the translator must reject inconsistent inputs.
TEST(TFLiteGatedDeltaBlockUnsupportedTest, RejectsZbaSequenceMismatch) {
    ModelOptions options;
    options.shape_overrides = {{"zba", {1, 1, 2 * 16 + 2 * 2}}};
    expect_rejected(kSmallBlock, options, "zba must be");
}

TEST(TFLiteGatedDeltaBlockUnsupportedTest, RejectsStateBatchMismatch) {
    ModelOptions options;
    options.shape_overrides = {{"state", {2, 2, 16, 16}}};
    expect_rejected(kSmallBlock, options, "recurrent_state batch");
}

TEST(TFLiteGatedDeltaBlockUnsupportedTest, RejectsValidMaskShapeMismatch) {
    ModelOptions options;
    options.shape_overrides = {{"valid_mask", {1, 1}}};
    expect_rejected({{1, 4, 2, 2, 16, 16}, true, ""}, options, "valid_mask must be");
}
