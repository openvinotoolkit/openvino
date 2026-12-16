// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "openvino/core/model.hpp"
#include "openvino/frontend/exception.hpp"
#include "openvino/frontend/extension/conversion.hpp"
#include "openvino/frontend/tensorflow_lite/decoder.hpp"
#include "openvino/frontend/tensorflow_lite/frontend.hpp"
#include "openvino/frontend/tensorflow_lite/graph_iterator.hpp"
#include "openvino/op/gated_delta_net.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/sigmoid.hpp"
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

GraphIterator::Ptr make_block_model(const BlockConfig& cfg,
                                    size_t input_count_override = 0,
                                    const std::string& composite_name = kCompositeName) {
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
    if (input_count_override != 0) {
        inputs.resize(input_count_override);
    }
    const std::vector<TensorMetaInfo> outputs{
        tensor_info("out", {d.b, d.t, value_dim}, f32),
        tensor_info("new_state", {d.b, d.hv, d.dk, d.dv}, f32),
    };

    std::map<std::string, ov::Any> attributes{{"composite_name", composite_name},
                                              {"mode", 0},
                                              {"eps", 1e-6f},
                                              {"norm_eps", 1e-5f}};
    if (!cfg.output_gate_type.empty()) {
        attributes["output_gate_type"] = cfg.output_gate_type;
    }

    std::vector<std::shared_ptr<DecoderBase>> decoders;
    for (size_t i = 0; i < inputs.size(); ++i) {
        decoders.push_back(std::make_shared<TensorDecoder>(inputs[i], static_cast<int64_t>(i), -1));
    }
    decoders.push_back(std::make_shared<CompositeDecoder>(attributes, inputs, outputs));
    for (size_t i = 0; i < outputs.size(); ++i) {
        decoders.push_back(std::make_shared<TensorDecoder>(outputs[i], -1, static_cast<int64_t>(i)));
    }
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

}  // namespace

class TFLiteGatedDeltaBlockTest : public ::testing::TestWithParam<BlockConfig> {};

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
    // L2 normalization is emitted explicitly (fused later by FuseL2NormIntoGDN where supported).
    EXPECT_FALSE(gdn_node->get_fuse_qk_l2norm());
    EXPECT_EQ(gdn_node->get_input_partial_shape(0), (ov::PartialShape{d.b, d.t, d.hk, d.dk}));
    EXPECT_EQ(gdn_node->get_input_partial_shape(1), (ov::PartialShape{d.b, d.t, d.hk, d.dk}));
    EXPECT_EQ(gdn_node->get_input_partial_shape(2), (ov::PartialShape{d.b, d.t, d.hv, d.dv}));
    EXPECT_EQ(gdn_node->get_input_partial_shape(3), (ov::PartialShape{d.b, d.hv, d.dk, d.dv}));
    EXPECT_EQ(gdn_node->get_input_partial_shape(4), (ov::PartialShape{d.b, d.t, d.hv}));
    EXPECT_EQ(gdn_node->get_input_partial_shape(5), (ov::PartialShape{d.b, d.t, d.hv}));

    const bool sigmoid_gate = cfg.output_gate_type == "sigmoid";
    // Sigmoid is always used for beta; a sigmoid output gate adds a second one instead of a Swish.
    EXPECT_EQ(count_ops_of_type(model, ov::op::v0::Sigmoid::get_type_info_static()), sigmoid_gate ? 2u : 1u);
    EXPECT_EQ(count_ops_of_type(model, ov::op::v4::Swish::get_type_info_static()), sigmoid_gate ? 0u : 1u);
    // valid_mask masks gate, beta, key, value and the padded outputs; without it nothing is masked.
    EXPECT_EQ(count_ops_of_type(model, ov::op::v1::Select::get_type_info_static()), cfg.with_valid_mask ? 5u : 0u);

    ASSERT_EQ(model->get_output_size(), 2u);
    EXPECT_EQ(model->get_output_partial_shape(0), (ov::PartialShape{d.b, d.t, d.hv * d.dv}));
    EXPECT_EQ(model->get_output_partial_shape(1), (ov::PartialShape{d.b, d.hv, d.dk, d.dv}));
    EXPECT_EQ(model->get_parameters().size(), cfg.with_valid_mask ? 7u : 6u);
}

INSTANTIATE_TEST_SUITE_P(TFLiteGatedDeltaBlock,
                         TFLiteGatedDeltaBlockTest,
                         ::testing::Values(BlockConfig{{1, 1, 4, 4, 16, 16}, false, ""},          // decode
                                           BlockConfig{{1, 8, 4, 4, 16, 16}, true, ""},            // prefill, masked
                                           BlockConfig{{1, 8, 2, 4, 16, 32}, true, "sigmoid"},     // GQA, sigmoid gate
                                           BlockConfig{{2, 5, 2, 4, 32, 16}, false, "silu"}));     // batch 2

// Other composites keep going to the decomposition fallback. The test model has no decomposition
// subgraph, so such a composite is left unconverted.
TEST(TFLiteGatedDeltaBlockDispatchTest, OtherCompositesStillInlineDecomposition) {
    FrontEnd fe;
    const auto model = fe.convert_partially(fe.load(make_block_model(kPrefillMasked, 0, "odml.some_other_block")));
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
}

TEST(TFLiteGatedDeltaBlockUnsupportedTest, RejectsWrongInputCount) {
    FrontEnd fe;
    const auto input_model = fe.load(make_block_model({{1, 4, 2, 2, 16, 16}, false, ""}, 5));
    EXPECT_THROW(fe.convert(input_model), ov::frontend::OpConversionFailure);
}

TEST(TFLiteGatedDeltaBlockUnsupportedTest, RejectsUnknownOutputGateType) {
    FrontEnd fe;
    const auto input_model = fe.load(make_block_model({{1, 4, 2, 2, 16, 16}, false, "gelu"}));
    EXPECT_THROW(fe.convert(input_model), ov::frontend::OpConversionFailure);
}
