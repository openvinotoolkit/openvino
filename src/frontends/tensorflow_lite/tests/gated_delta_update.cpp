// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <vector>

#include "openvino/core/model.hpp"
#include "openvino/frontend/exception.hpp"
#include "openvino/frontend/extension/conversion.hpp"
#include "openvino/frontend/extension/decoder_transformation.hpp"
#include "openvino/frontend/tensorflow_lite/decoder.hpp"
#include "openvino/frontend/tensorflow_lite/frontend.hpp"
#include "openvino/frontend/tensorflow_lite/graph_iterator.hpp"
#include "openvino/op/gated_delta_net.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/select.hpp"

using namespace ov::frontend::tensorflow_lite;

namespace {

constexpr char kCustomCode[] = "gated_delta_update";
constexpr char kOption[] = "enable_gated_delta_update";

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

class OperationDecoder : public DecoderBaseOperation {
public:
    OperationDecoder(std::string op_type, std::vector<TensorMetaInfo> inputs, std::vector<TensorMetaInfo> outputs)
        : m_op_type(std::move(op_type)),
          m_op_name(m_op_type + "_0"),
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
    ov::Any get_attribute(const std::string&) const override {
        return {};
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
    std::string m_op_type;
    std::string m_op_name;
    std::vector<TensorMetaInfo> m_inputs;
    std::vector<TensorMetaInfo> m_outputs;
};

/// \brief In-memory model: graph inputs, one custom op, graph outputs.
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

struct GdnDims {
    int64_t b, hk, hv, t, dk, dv;
};

/// \brief Builds a model with a single litert-torch `gated_delta_update` custom op (BHTD layouts).
GraphIterator::Ptr make_gdn_model(const GdnDims& d,
                                  bool with_valid_len,
                                  const std::string& op_type = kCustomCode,
                                  ov::element::Type beta_type = ov::element::f32) {
    const auto f32 = ov::element::f32;
    std::vector<TensorMetaInfo> inputs{
        tensor_info("q", {d.b, d.hk, d.t, d.dk}, f32),
        tensor_info("k", {d.b, d.hk, d.t, d.dk}, f32),
        tensor_info("v", {d.b, d.hv, d.t, d.dv}, f32),
        tensor_info("beta", {d.b, d.hv, d.t}, beta_type),
        tensor_info("g", {d.b, d.hv, d.t}, f32),
        tensor_info("state", {d.b, d.hv, d.dk, d.dv}, f32),
    };
    if (with_valid_len) {
        inputs.push_back(tensor_info("valid_len", {d.b}, ov::element::i32));
    }
    const std::vector<TensorMetaInfo> outputs{
        tensor_info("attn", {d.b, d.hv, d.t, d.dv}, f32),
        tensor_info("new_state", {d.b, d.hv, d.dk, d.dv}, f32),
    };

    std::vector<std::shared_ptr<DecoderBase>> decoders;
    for (size_t i = 0; i < inputs.size(); ++i) {
        decoders.push_back(std::make_shared<TensorDecoder>(inputs[i], static_cast<int64_t>(i), -1));
    }
    decoders.push_back(std::make_shared<OperationDecoder>(op_type, inputs, outputs));
    for (size_t i = 0; i < outputs.size(); ++i) {
        decoders.push_back(std::make_shared<TensorDecoder>(outputs[i], -1, static_cast<int64_t>(i)));
    }
    return GraphIterator::Ptr{std::make_shared<SingleOpGraphIterator>(decoders)};
}

std::shared_ptr<ov::op::internal::GatedDeltaNet> find_single_gdn(const std::shared_ptr<ov::Model>& model) {
    std::shared_ptr<ov::op::internal::GatedDeltaNet> gdn;
    size_t count = 0;
    for (const auto& op : model->get_ordered_ops()) {
        if (auto candidate = ov::as_type_ptr<ov::op::internal::GatedDeltaNet>(op)) {
            gdn = candidate;
            ++count;
        }
    }
    EXPECT_EQ(count, 1u);
    return gdn;
}

size_t count_ops_of_type(const std::shared_ptr<ov::Model>& model, const ov::DiscreteTypeInfo& type) {
    size_t count = 0;
    for (const auto& op : model->get_ordered_ops()) {
        count += op->get_type_info() == type ? 1 : 0;
    }
    return count;
}

const GdnDims kPrefill{1, 4, 4, 8, 16, 16};

}  // namespace

TEST(TFLiteGatedDeltaUpdateTest, NotTranslatedByDefault) {
    FrontEnd fe;
    const auto input_model = fe.load(make_gdn_model(kPrefill, true));
    EXPECT_THROW(fe.convert(input_model), ov::frontend::OpConversionFailure);
}

TEST(TFLiteGatedDeltaUpdateTest, NotTranslatedWhenOptionFalse) {
    FrontEnd fe;
    const auto input_model = fe.load(make_gdn_model(kPrefill, true), ov::AnyMap{{kOption, false}});
    EXPECT_THROW(fe.convert(input_model), ov::frontend::OpConversionFailure);
}

TEST(TFLiteGatedDeltaUpdateTest, OptionIsScopedToLoadedModel) {
    FrontEnd fe;
    const auto enabled = fe.load(make_gdn_model(kPrefill, true), ov::AnyMap{{kOption, true}});
    const auto disabled = fe.load(make_gdn_model(kPrefill, true));
    EXPECT_NO_THROW(fe.convert(enabled));
    EXPECT_THROW(fe.convert(disabled), ov::frontend::OpConversionFailure);
}

TEST(TFLiteGatedDeltaUpdateTest, OtherCustomOpsStayUnsupported) {
    FrontEnd fe;
    const auto input_model =
        fe.load(make_gdn_model(kPrefill, true, "some_other_custom_op"), ov::AnyMap{{kOption, true}});
    EXPECT_THROW(fe.convert(input_model), ov::frontend::OpConversionFailure);
}

TEST(TFLiteGatedDeltaUpdateTest, SupportedAcceptsValidOptionsOnly) {
    FrontEnd fe;
    const auto model = make_gdn_model(kPrefill, true);
    EXPECT_TRUE(fe.supported(model));
    EXPECT_TRUE(fe.supported(model, ov::AnyMap{{kOption, true}}));
    EXPECT_FALSE(fe.supported(model, ov::AnyMap{{"unknown_option", true}}));
    EXPECT_FALSE(fe.supported(model, ov::AnyMap{{kOption, std::string("yes")}}));
}

TEST(TFLiteGatedDeltaUpdateTest, LoadRejectsInvalidOptions) {
    FrontEnd fe;
    EXPECT_THROW(fe.load(make_gdn_model(kPrefill, true), ov::AnyMap{{"unknown_option", true}}),
                 ov::frontend::GeneralFailure);
    EXPECT_THROW(fe.load(make_gdn_model(kPrefill, true), ov::AnyMap{{kOption, 1}}), ov::frontend::GeneralFailure);
}

TEST(TFLiteGatedDeltaUpdateTest, RejectsWrongInputCount) {
    FrontEnd fe;
    // A 5-input op: drop recurrent_state and valid_len from a decode-shaped op.
    const auto f32 = ov::element::f32;
    const std::vector<TensorMetaInfo> inputs{
        tensor_info("q", {1, 4, 1, 16}, f32),
        tensor_info("k", {1, 4, 1, 16}, f32),
        tensor_info("v", {1, 4, 1, 16}, f32),
        tensor_info("beta", {1, 4, 1}, f32),
        tensor_info("g", {1, 4, 1}, f32),
    };
    const std::vector<TensorMetaInfo> outputs{tensor_info("attn", {1, 4, 1, 16}, f32)};
    std::vector<std::shared_ptr<DecoderBase>> decoders;
    for (size_t i = 0; i < inputs.size(); ++i) {
        decoders.push_back(std::make_shared<TensorDecoder>(inputs[i], static_cast<int64_t>(i), -1));
    }
    decoders.push_back(std::make_shared<OperationDecoder>(kCustomCode, inputs, outputs));
    decoders.push_back(std::make_shared<TensorDecoder>(outputs[0], -1, 0));
    const GraphIterator::Ptr graph = std::make_shared<SingleOpGraphIterator>(decoders);
    const auto input_model = fe.load(graph, ov::AnyMap{{kOption, true}});
    EXPECT_THROW(fe.convert(input_model), ov::frontend::OpConversionFailure);
}

TEST(TFLiteGatedDeltaUpdateTest, RejectsMixedActivationTypes) {
    FrontEnd fe;
    const auto input_model =
        fe.load(make_gdn_model(kPrefill, true, kCustomCode, ov::element::f16), ov::AnyMap{{kOption, true}});
    EXPECT_THROW(fe.convert(input_model), ov::frontend::OpConversionFailure);
}

// With a decoder transformation extension registered, convert() and convert_partially() go through
// decode(); the load option must still apply.
TEST(TFLiteGatedDeltaUpdateTest, OptionAppliesWithTransformationExtension) {
    FrontEnd fe;
    fe.add_extension(std::make_shared<ov::frontend::DecoderTransformationExtension>([](std::shared_ptr<ov::Model>) {
        return false;
    }));
    const auto converted = fe.convert(fe.load(make_gdn_model(kPrefill, true), ov::AnyMap{{kOption, true}}));
    EXPECT_EQ(count_ops_of_type(converted, ov::op::internal::GatedDeltaNet::get_type_info_static()), 1u);
    const auto partial = fe.convert_partially(fe.load(make_gdn_model(kPrefill, true), ov::AnyMap{{kOption, true}}));
    EXPECT_EQ(count_ops_of_type(partial, ov::op::internal::GatedDeltaNet::get_type_info_static()), 1u);
}

TEST(TFLiteGatedDeltaUpdateTest, OptionAppliesToConvertPartially) {
    FrontEnd fe;
    const auto model = fe.convert_partially(fe.load(make_gdn_model(kPrefill, true), ov::AnyMap{{kOption, true}}));
    EXPECT_EQ(count_ops_of_type(model, ov::op::internal::GatedDeltaNet::get_type_info_static()), 1u);
}

// A translator registered through add_extension() for the same op type takes precedence.
TEST(TFLiteGatedDeltaUpdateTest, ConversionExtensionTakesPrecedence) {
    FrontEnd fe;
    fe.add_extension(std::make_shared<ov::frontend::ConversionExtension>(
        kCustomCode,
        [](const ov::frontend::NodeContext& context) -> ov::OutputVector {
            return {context.get_input(2), context.get_input(5)};  // value, recurrent_state
        }));
    const auto model = fe.convert(fe.load(make_gdn_model(kPrefill, true), ov::AnyMap{{kOption, true}}));
    EXPECT_EQ(count_ops_of_type(model, ov::op::internal::GatedDeltaNet::get_type_info_static()), 0u);
}

class TFLiteGatedDeltaUpdateShapeTest : public ::testing::TestWithParam<std::tuple<GdnDims, bool>> {};

TEST_P(TFLiteGatedDeltaUpdateShapeTest, TranslatesToSingleGatedDeltaNet) {
    const auto& [d, with_valid_len] = GetParam();
    FrontEnd fe;
    const auto model = fe.convert(fe.load(make_gdn_model(d, with_valid_len), ov::AnyMap{{kOption, true}}));

    const auto gdn = find_single_gdn(model);
    ASSERT_NE(gdn, nullptr);
    EXPECT_FALSE(gdn->get_fuse_qk_l2norm());
    // GatedDeltaNet consumes BTHD / BTH; the recurrent state is passed through.
    EXPECT_EQ(gdn->get_input_partial_shape(0), (ov::PartialShape{d.b, d.t, d.hk, d.dk}));
    EXPECT_EQ(gdn->get_input_partial_shape(1), (ov::PartialShape{d.b, d.t, d.hk, d.dk}));
    EXPECT_EQ(gdn->get_input_partial_shape(2), (ov::PartialShape{d.b, d.t, d.hv, d.dv}));
    EXPECT_EQ(gdn->get_input_partial_shape(3), (ov::PartialShape{d.b, d.hv, d.dk, d.dv}));
    EXPECT_EQ(gdn->get_input_partial_shape(4), (ov::PartialShape{d.b, d.t, d.hv}));
    EXPECT_EQ(gdn->get_input_partial_shape(5), (ov::PartialShape{d.b, d.t, d.hv}));

    // Sentinel clamps of the reference kernel and the sqrt(Dk) query rescale are always present.
    EXPECT_EQ(count_ops_of_type(model, ov::op::v1::Minimum::get_type_info_static()), 1u);
    EXPECT_EQ(count_ops_of_type(model, ov::op::v1::Maximum::get_type_info_static()), 1u);
    EXPECT_GE(count_ops_of_type(model, ov::op::v1::Multiply::get_type_info_static()), 1u);
    // valid_len masks gate, beta, key, value and the padded attention outputs; without it nothing is masked.
    EXPECT_EQ(count_ops_of_type(model, ov::op::v1::Select::get_type_info_static()), with_valid_len ? 5u : 0u);

    ASSERT_EQ(model->get_output_size(), 2u);
    EXPECT_EQ(model->get_output_partial_shape(0), (ov::PartialShape{d.b, d.hv, d.t, d.dv}));
    EXPECT_EQ(model->get_output_partial_shape(1), (ov::PartialShape{d.b, d.hv, d.dk, d.dv}));
}

INSTANTIATE_TEST_SUITE_P(TFLiteGatedDeltaUpdate,
                         TFLiteGatedDeltaUpdateShapeTest,
                         ::testing::Values(std::make_tuple(GdnDims{1, 4, 4, 1, 16, 16}, false),   // decode
                                           std::make_tuple(GdnDims{1, 4, 4, 8, 16, 16}, true),    // prefill
                                           std::make_tuple(GdnDims{1, 2, 4, 8, 16, 32}, true),    // GQA
                                           std::make_tuple(GdnDims{2, 2, 4, 5, 32, 16}, true)));  // batch 2
